from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForCTC

from alignment import AlignmentStep, align_phonemes
from ctc_utils import collapse_ctc_ids, ctc_frame_segments
from phonemizer import PhonemeVocab, text_to_phonemes
from prosody import compare_prosody, phoneme_level_prosody
from scoring import build_error_list, classify_error, weighted_pronunciation_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanskrit pronunciation-aware inference")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--audio_path", type=str, required=True)
    parser.add_argument("--reference_text", type=str, default=None)
    parser.add_argument("--reference_text_path", type=str, default=None)
    parser.add_argument("--reference_audio", type=str, default=None)
    parser.add_argument("--attempt_number", type=int, default=1)
    parser.add_argument("--consecutive_failures", type=int, default=0)
    parser.add_argument("--score_skip_threshold", type=float, default=55.0)
    parser.add_argument("--failures_to_allow_skip", type=int, default=2)
    parser.add_argument("--next_shloka_id", type=str, default="")
    parser.add_argument("--output_json", type=str, default=None)
    return parser.parse_args()


def load_audio(path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav.squeeze(0).numpy(), sr


def run_ctc(model, feature_extractor, audio: np.ndarray, sr: int, blank_id: int) -> Tuple[List[int], List[Dict[str, float | int]], np.ndarray]:
    inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
    device = next(model.parameters()).device
    model_inputs = {"input_values": inputs["input_values"].to(device)}
    if "attention_mask" in inputs:
        model_inputs["attention_mask"] = inputs["attention_mask"].to(device)
    with torch.no_grad():
        out = model(**model_inputs)

    logits = out.logits[0].detach().cpu().numpy()
    frame_ids = np.argmax(logits, axis=-1)
    pred_ids = collapse_ctc_ids(frame_ids.tolist(), blank_id)

    ratio = getattr(model.config, "inputs_to_logits_ratio", 320)
    sec_per_frame = float(ratio) / float(sr)
    segments = ctc_frame_segments(frame_ids.tolist(), blank_id, sec_per_frame)
    return pred_ids, segments, logits


def _get_reference_text(args: argparse.Namespace) -> Optional[str]:
    if args.reference_text:
        return args.reference_text.strip()
    if args.reference_text_path:
        return Path(args.reference_text_path).read_text(encoding="utf-8").strip()
    return None


def _alignment_with_time(
    alignment,
    hyp_segments: Sequence[Dict[str, float | int]],
    vocab: PhonemeVocab,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for step in alignment:
        start = None
        end = None
        if step.hyp_index is not None and 0 <= step.hyp_index < len(hyp_segments):
            start = float(hyp_segments[step.hyp_index]["start"])
            end = float(hyp_segments[step.hyp_index]["end"])

        score = 1.0 if step.operation == "correct" else (0.4 if step.operation == "substitution" else 0.0)
        rows.append(
            {
                "expected": step.expected,
                "predicted": step.predicted,
                "operation": step.operation,
                "start": start,
                "end": end,
                "correctness_score": score,
            }
        )
    return rows


def _index_time_map(segments: Sequence[Dict[str, float]]) -> Dict[int, Tuple[float, float]]:
    out: Dict[int, Tuple[float, float]] = {}
    for i, seg in enumerate(segments):
        out[i] = (float(seg["start"]), float(seg["end"]))
    return out


def _build_ref_index_to_time(
    reference_alignment: Sequence[AlignmentStep],
    ref_audio_idx_to_time: Dict[int, Tuple[float, float]],
) -> Dict[int, Tuple[float, float]]:
    ref_idx_to_time: Dict[int, Tuple[float, float]] = {}
    for step in reference_alignment:
        if step.ref_index is None or step.hyp_index is None:
            continue
        if step.hyp_index not in ref_audio_idx_to_time:
            continue
        ref_idx_to_time[step.ref_index] = ref_audio_idx_to_time[step.hyp_index]
    return ref_idx_to_time


def _marker_hint(step: AlignmentStep) -> str:
    if step.operation == "substitution":
        if step.expected and step.predicted:
            return f"Expected '{step.expected}', but heard '{step.predicted}'."
        return "Substitution detected."
    if step.operation == "deletion":
        return f"Missing expected phoneme '{step.expected or ''}'."
    if step.operation == "insertion":
        return f"Extra phoneme '{step.predicted or ''}' detected."
    return "Good pronunciation."


def _build_correction_markers(
    alignment: Sequence[AlignmentStep],
    reference_text: str | None,
    ref_idx_to_time: Dict[int, Tuple[float, float]],
    user_idx_to_time: Dict[int, Tuple[float, float]],
    padding_sec: float = 0.12,
) -> List[Dict[str, object]]:
    markers: List[Dict[str, object]] = []
    m_id = 1

    for step in alignment:
        if step.operation == "correct":
            continue

        tag = classify_error(step)

        ref_start = None
        ref_end = None
        if step.ref_index is not None and step.ref_index in ref_idx_to_time:
            rs, re = ref_idx_to_time[step.ref_index]
            ref_start = max(0.0, rs - padding_sec)
            ref_end = re + padding_sec

        user_start = None
        user_end = None
        if step.hyp_index is not None and step.hyp_index in user_idx_to_time:
            us, ue = user_idx_to_time[step.hyp_index]
            user_start = max(0.0, us - padding_sec)
            user_end = ue + padding_sec

        markers.append(
            {
                "id": f"m{m_id}",
                "type": tag["type"],
                "severity": tag["severity"],
                "expected": step.expected or "",
                "predicted": step.predicted or "",
                "hint": _marker_hint(step),
                "ref_start": ref_start,
                "ref_end": ref_end,
                "user_start": user_start,
                "user_end": user_end,
                "reference_text_chunk": reference_text or "",
            }
        )
        m_id += 1

    return markers


def _next_action(
    score: float,
    attempt_number: int,
    consecutive_failures: int,
    score_skip_threshold: float,
    failures_to_allow_skip: int,
    next_shloka_id: str,
) -> Dict[str, object]:
    allow_skip = (
        consecutive_failures >= failures_to_allow_skip
        or (attempt_number >= 3 and score < score_skip_threshold)
    )
    if allow_skip:
        return {
            "can_skip": True,
            "recommended_action": "next_shloka",
            "message": "You can move to the next shloka and revisit this one later.",
            "next_shloka_id": next_shloka_id,
            "show_try_again": True,
            "show_practice_later": True,
        }
    return {
        "can_skip": False,
        "recommended_action": "try_again",
        "message": "Try one more time with the correction markers.",
        "next_shloka_id": next_shloka_id,
        "show_try_again": True,
        "show_practice_later": True,
    }


def main() -> None:
    args = parse_args()

    model_dir = Path(args.model_dir)
    vocab = PhonemeVocab.load(model_dir / "vocab.json")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    model = AutoModelForCTC.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    audio, sr = load_audio(args.audio_path)
    pred_ids, pred_segments_raw, _ = run_ctc(model, feature_extractor, audio, sr, vocab.pad_token_id)
    pred_phonemes = vocab.decode(pred_ids)

    pred_segments = []
    for s in pred_segments_raw:
        pred_segments.append(
            {
                "phoneme": vocab.decode([int(s["token_id"])])[0],
                "start": float(s["start"]),
                "end": float(s["end"]),
            }
        )

    reference_text = _get_reference_text(args)
    if reference_text:
        ref_phonemes = text_to_phonemes(reference_text)
    else:
        ref_phonemes = pred_phonemes

    alignment = align_phonemes(ref_phonemes, pred_phonemes)
    errors = build_error_list(alignment)

    base_score, score_details = weighted_pronunciation_score(alignment)

    pred_prosody = phoneme_level_prosody(audio, sr, pred_segments)
    prosody_comparison = None

    ref_idx_to_time: Dict[int, Tuple[float, float]] = {}
    user_idx_to_time = _index_time_map(pred_segments)
    if args.reference_audio:
        ref_audio, ref_sr = load_audio(args.reference_audio)
        _, ref_segments_raw, _ = run_ctc(model, feature_extractor, ref_audio, ref_sr, vocab.pad_token_id)
        ref_segments = [
            {
                "phoneme": vocab.decode([int(s["token_id"])])[0],
                "start": float(s["start"]),
                "end": float(s["end"]),
            }
            for s in ref_segments_raw
        ]
        ref_audio_phonemes = [x["phoneme"] for x in ref_segments]
        ref_text_to_ref_audio = align_phonemes(ref_phonemes, ref_audio_phonemes)
        ref_audio_idx_to_time = _index_time_map(ref_segments)
        ref_idx_to_time = _build_ref_index_to_time(ref_text_to_ref_audio, ref_audio_idx_to_time)
        ref_prosody = phoneme_level_prosody(ref_audio, ref_sr, ref_segments)
        prosody_comparison = compare_prosody(pred_prosody, ref_prosody)

    final_score = base_score
    if prosody_comparison is not None:
        prosody_penalty = min(
            15.0,
            0.02 * prosody_comparison["pitch_diff"]
            + 40.0 * prosody_comparison["energy_diff"]
            + 25.0 * prosody_comparison["duration_diff"],
        )
        final_score = max(0.0, base_score - prosody_penalty)

    correction_markers = _build_correction_markers(
        alignment=alignment,
        reference_text=reference_text,
        ref_idx_to_time=ref_idx_to_time,
        user_idx_to_time=user_idx_to_time,
    )

    next_action = _next_action(
        score=float(final_score),
        attempt_number=max(1, args.attempt_number),
        consecutive_failures=max(0, args.consecutive_failures),
        score_skip_threshold=float(args.score_skip_threshold),
        failures_to_allow_skip=max(1, args.failures_to_allow_skip),
        next_shloka_id=args.next_shloka_id,
    )

    result = {
        "transcription": " ".join(pred_phonemes),
        "phoneme_alignment": _alignment_with_time(alignment, pred_segments, vocab),
        "errors": errors,
        "correction_markers": correction_markers,
        "next_action": next_action,
        "score": round(float(final_score), 2),
        "metrics": {
            "base_score": round(float(base_score), 2),
            "score_details": score_details,
        },
        "prosody": {
            "predicted": pred_prosody,
            "comparison": prosody_comparison,
        },
    }

    as_json = json.dumps(result, ensure_ascii=False, indent=2)
    print(as_json)

    if args.output_json:
        Path(args.output_json).write_text(as_json, encoding="utf-8")


if __name__ == "__main__":
    main()
