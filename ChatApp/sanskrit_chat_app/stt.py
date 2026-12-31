from __future__ import annotations

from statistics import mean
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForCTC

from alignment import AlignmentStep, align_phonemes
from ctc_utils import collapse_ctc_ids, ctc_frame_segments
from phonemizer import PhonemeVocab, text_to_phonemes
from scoring import build_error_list, weighted_pronunciation_score

from .models import TranscriptionPassResult, TranscriptionSegment


class GroqSpeechToTextClient:
    def __init__(self, api_key: str | None, model: str, fallback_model: str = "whisper-large-v3"):
        self.api_key = api_key
        self.model = model
        self.fallback_model = fallback_model
        self.endpoint = "https://api.groq.com/openai/v1/audio/transcriptions"

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def transcribe(
        self,
        audio_path: Path,
        language: str = "sa",
        reference_text: str | None = None,
        reference_audio_path: Path | None = None,
    ) -> TranscriptionPassResult:
        if not self.api_key:
            raise RuntimeError("Missing GROQ_API_KEY")

        primary = self._transcribe_once(audio_path, self.model, language)
        if self._needs_fallback(primary):
            fallback = self._transcribe_once(audio_path, self.fallback_model, language)
            fallback.used_fallback = True
            fallback.feedback = (
                "Turbo confidence was low, so the transcription was re-checked with the larger model."
            )
            return fallback

        primary.feedback = "Turbo transcription confidence was strong enough to score directly."
        return primary

    def _transcribe_once(self, audio_path: Path, model: str, language: str) -> TranscriptionPassResult:
        with audio_path.open("rb") as audio_file:
            response = requests.post(
                self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}"},
                data={"model": model, "language": language, "response_format": "verbose_json"},
                files={"file": (audio_path.name, audio_file, "audio/wav")},
                timeout=120,
            )
        response.raise_for_status()
        payload = response.json()
        segments = self._parse_segments(payload)
        confidences = [segment.confidence for segment in segments if segment.confidence is not None]
        average_confidence = mean(confidences) if confidences else 0.0
        return TranscriptionPassResult(
            model=model,
            transcript=(payload.get("text") or "").strip(),
            segments=segments,
            average_confidence=round(average_confidence, 3),
            raw_payload=payload,
        )

    @staticmethod
    def _parse_segments(payload: dict) -> list[TranscriptionSegment]:
        parsed: list[TranscriptionSegment] = []
        for segment in payload.get("segments", []) or []:
            text = (segment.get("text") or "").strip()
            if not text:
                continue
            parsed.append(
                TranscriptionSegment(
                    text=text,
                    start=float(segment.get("start") or 0.0),
                    end=float(segment.get("end") or 0.0),
                    confidence=float(segment.get("avg_logprob") or 0.0),
                )
            )
        return parsed

    @staticmethod
    def _needs_fallback(result: TranscriptionPassResult) -> bool:
        transcript = result.transcript.strip()
        if not transcript:
            return True
        if len(transcript.replace(" ", "")) < 12:
            return True
        if result.segments and result.average_confidence < -0.55:
            return True
        return False


class LocalWav2Vec2STTClient:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        self.vocab = PhonemeVocab.load(self.model_dir / "vocab.json")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_dir)
        self.model = AutoModelForCTC.from_pretrained(self.model_dir)
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        self.model.to(self.device)
        self.model.eval()
        self.model_name = f"wav2vec2-local:{self.model_dir.name}"

    def is_configured(self) -> bool:
        return self.model_dir.exists()

    def transcribe(
        self,
        audio_path: Path,
        language: str = "sa",
        reference_text: str | None = None,
        reference_audio_path: Path | None = None,
    ) -> TranscriptionPassResult:
        del language  # Kept for interface compatibility.

        audio, sr = self._load_audio(audio_path)
        pred_ids, pred_segments_raw, _ = self._run_ctc(audio, sr)
        pred_phonemes = self.vocab.decode(pred_ids)
        transcript = " ".join(pred_phonemes)
        stt_segments = self._to_stt_segments(pred_segments_raw)

        payload: dict[str, Any] = {
            "transcription": transcript,
            "phoneme_segments": pred_segments_raw,
            "reference_text": reference_text or "",
        }

        if reference_text:
            ref_phonemes = text_to_phonemes(reference_text)
            alignment = align_phonemes(ref_phonemes, pred_phonemes)
            base_score, score_details = weighted_pronunciation_score(alignment)
            payload["phoneme_alignment"] = self._alignment_rows(alignment, pred_segments_raw)
            payload["errors"] = build_error_list(alignment)
            payload["metrics"] = {
                "base_score": round(float(base_score), 2),
                "score_details": score_details,
            }
            payload["correction_markers"] = self._build_correction_markers(
                alignment=alignment,
                reference_text=reference_text,
                reference_audio_path=reference_audio_path,
                pred_segments=pred_segments_raw,
                ref_phonemes=ref_phonemes,
            )

        return TranscriptionPassResult(
            model=self.model_name,
            transcript=transcript,
            segments=stt_segments,
            average_confidence=0.0,
            raw_payload=payload,
            feedback="Local wav2vec2 phoneme transcription generated.",
        )

    def _run_ctc(self, audio: np.ndarray, sr: int) -> tuple[list[int], list[dict[str, float | int]], np.ndarray]:
        inputs = self.feature_extractor(audio, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
        model_inputs: dict[str, torch.Tensor] = {"input_values": inputs["input_values"].to(self.device)}
        if "attention_mask" in inputs:
            model_inputs["attention_mask"] = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            out = self.model(**model_inputs)

        logits = out.logits[0].detach().cpu().numpy()
        frame_ids = np.argmax(logits, axis=-1)
        pred_ids = collapse_ctc_ids(frame_ids.tolist(), self.vocab.pad_token_id)

        ratio = getattr(self.model.config, "inputs_to_logits_ratio", 320)
        sec_per_frame = float(ratio) / float(sr)
        raw_segments = ctc_frame_segments(frame_ids.tolist(), self.vocab.pad_token_id, sec_per_frame)
        segments: list[dict[str, float | int]] = []
        for seg in raw_segments:
            token_id = int(seg["token_id"])
            phoneme = self.vocab.decode([token_id])[0]
            segments.append(
                {
                    "phoneme": phoneme,
                    "token_id": token_id,
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                }
            )
        return pred_ids, segments, logits

    @staticmethod
    def _to_stt_segments(pred_segments_raw: list[dict[str, float | int]]) -> list[TranscriptionSegment]:
        segments: list[TranscriptionSegment] = []
        for seg in pred_segments_raw:
            text = str(seg.get("phoneme") or "").strip()
            if not text:
                continue
            segments.append(
                TranscriptionSegment(
                    text=text,
                    start=float(seg.get("start") or 0.0),
                    end=float(seg.get("end") or 0.0),
                    confidence=0.0,
                )
            )
        return segments

    @staticmethod
    def _index_time_map(segments: list[dict[str, float | int]]) -> dict[int, tuple[float, float]]:
        out: dict[int, tuple[float, float]] = {}
        for idx, seg in enumerate(segments):
            out[idx] = (float(seg["start"]), float(seg["end"]))
        return out

    def _build_ref_index_to_time(
        self,
        reference_audio_path: Path | None,
        ref_phonemes: list[str],
        ref_text: str,
    ) -> dict[int, tuple[float, float]]:
        if reference_audio_path is None or not reference_audio_path.exists():
            return {}

        try:
            ref_audio, ref_sr = self._load_audio(reference_audio_path)
            _, ref_segments_raw, _ = self._run_ctc(ref_audio, ref_sr)
        except Exception:
            return {}

        ref_audio_phonemes = [str(seg.get("phoneme") or "") for seg in ref_segments_raw]
        ref_text_to_audio = align_phonemes(ref_phonemes, ref_audio_phonemes)
        ref_audio_time = self._index_time_map(ref_segments_raw)
        ref_idx_to_time: dict[int, tuple[float, float]] = {}
        for step in ref_text_to_audio:
            if step.ref_index is None or step.hyp_index is None:
                continue
            if step.hyp_index not in ref_audio_time:
                continue
            ref_idx_to_time[step.ref_index] = ref_audio_time[step.hyp_index]
        return ref_idx_to_time

    def _build_correction_markers(
        self,
        alignment: list[AlignmentStep],
        reference_text: str,
        reference_audio_path: Path | None,
        pred_segments: list[dict[str, float | int]],
        ref_phonemes: list[str],
    ) -> list[dict[str, object]]:
        user_idx_to_time = self._index_time_map(pred_segments)
        ref_idx_to_time = self._build_ref_index_to_time(reference_audio_path, ref_phonemes, reference_text)

        markers: list[dict[str, object]] = []
        marker_id = 1
        for step in alignment:
            if step.operation == "correct":
                continue

            ref_start = None
            ref_end = None
            if step.ref_index is not None and step.ref_index in ref_idx_to_time:
                rs, re = ref_idx_to_time[step.ref_index]
                ref_start = rs
                ref_end = re

            user_start = None
            user_end = None
            if step.hyp_index is not None and step.hyp_index in user_idx_to_time:
                us, ue = user_idx_to_time[step.hyp_index]
                user_start = us
                user_end = ue

            markers.append(
                {
                    "id": f"m{marker_id}",
                    "type": step.operation,
                    "severity": "medium",
                    "expected": step.expected or "",
                    "predicted": step.predicted or "",
                    "hint": self._marker_hint(step),
                    "ref_start": ref_start,
                    "ref_end": ref_end,
                    "user_start": user_start,
                    "user_end": user_end,
                    "reference_text_chunk": reference_text,
                }
            )
            marker_id += 1
            if marker_id > 12:
                break
        return markers

    @staticmethod
    def _alignment_rows(
        alignment: list[AlignmentStep],
        pred_segments: list[dict[str, float | int]],
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for step in alignment:
            start = None
            end = None
            if step.hyp_index is not None and 0 <= step.hyp_index < len(pred_segments):
                start = float(pred_segments[step.hyp_index]["start"])
                end = float(pred_segments[step.hyp_index]["end"])

            rows.append(
                {
                    "expected": step.expected,
                    "predicted": step.predicted,
                    "operation": step.operation,
                    "start": start,
                    "end": end,
                }
            )
        return rows

    @staticmethod
    def _marker_hint(step: AlignmentStep) -> str:
        if step.operation == "substitution":
            return f"Expected '{step.expected or ''}', heard '{step.predicted or ''}'."
        if step.operation == "deletion":
            return f"Missing expected phoneme '{step.expected or ''}'."
        if step.operation == "insertion":
            return f"Extra phoneme '{step.predicted or ''}' detected."
        return "Pronunciation mismatch detected."

    @staticmethod
    def _load_audio(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
        wav, sr = torchaudio.load(str(path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
            sr = target_sr
        return wav.squeeze(0).numpy(), sr
