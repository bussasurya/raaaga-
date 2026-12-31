from __future__ import annotations

import difflib
import re
from datetime import datetime
from pathlib import Path
from statistics import mean

import librosa
import numpy as np
import soundfile as sf

from anushtup_chandas import AnushtupAnalyzer
from phonemizer import text_to_phonemes

from .models import (
    ChallengeAssessment,
    PhonemeIssue,
    ReplaySegment,
    ShlokaEntry,
    TranscriptionPassResult,
    TranscriptionSegment,
)
from .rag import CorpusRetriever


PHONEME_CATEGORIES = {
    "aspirated-stop": list("खघछझठढथधफभ"),
    "retroflex": list("टठडढणष"),
    "dental": list("तथदधनस"),
    "palatal": list("चछजझञश"),
    "labial": list("पफबभम"),
    "long-vowel": list("आईऊॠएऐओऔ"),
    "short-vowel": list("अइउऋ"),
    "anusvara-visarga": list("ंःँ"),
}


class AssessmentEngine:
    def __init__(self, retriever: CorpusRetriever, replay_dir: Path):
        self.retriever = retriever
        self.analyzer = AnushtupAnalyzer()
        self.replay_dir = replay_dir
        self.replay_dir.mkdir(parents=True, exist_ok=True)

    def assess(
        self,
        transcription: str | TranscriptionPassResult,
        chosen_shloka: ShlokaEntry,
        audio_path: Path | None = None,
        include_meter_for_short_phrases: bool = False,
    ) -> ChallengeAssessment:
        stt_result = self._coerce_transcription(transcription)
        transcript = stt_result.transcript.strip()
        comparison = _build_comparison_payload(transcript, chosen_shloka)
        normalized_user = _normalize(comparison["user_text"])
        normalized_ref = _normalize(comparison["reference_text"])

        pronunciation_score = difflib.SequenceMatcher(None, normalized_user, normalized_ref).ratio() * 100
        meter_applied = self._should_apply_meter(
            chosen_shloka,
            include_meter_for_short_phrases,
            compare_in_phoneme_space=bool(comparison["phoneme_mode"]),
        )
        meter_score = self._meter_score(transcript, chosen_shloka.devanagari) if meter_applied else 0.0
        confidence_score = self._word_match_score(
            comparison["user_text"],
            comparison["reference_text"],
        )
        overall = round(self._overall_score(pronunciation_score, meter_score, confidence_score, meter_applied), 1)
        level = self._level(overall)

        phoneme_issues = self._collect_phoneme_issues(
            comparison["user_text"],
            comparison["reference_text"],
            stt_result.segments,
        )
        feedback = self._feedback(level, pronunciation_score, meter_score, phoneme_issues)
        mispronunciations = [issue.message for issue in phoneme_issues[:3]] or self._collect_mispronunciations(
            comparison["user_text"],
            comparison["reference_text"],
        )
        replay_segments = self._build_replay_segments(
            user_audio_path=audio_path,
            reference_audio_path=Path(chosen_shloka.audio_path) if chosen_shloka.audio_path else None,
            phoneme_issues=phoneme_issues,
            stt_result=stt_result,
            reference_text=str(comparison["reference_text"]),
            user_text=transcript,
            display_reference_text=chosen_shloka.devanagari,
        )

        return ChallengeAssessment(
            transcript=transcript,
            reference_transcript=str(comparison["reference_text"]),
            transcript_mode="phoneme" if bool(comparison["phoneme_mode"]) else "text",
            pronunciation_score=round(pronunciation_score, 1),
            meter_score=round(meter_score, 1),
            confidence_score=round(confidence_score, 1),
            overall_score=overall,
            level=level,
            feedback=feedback,
            matched_shloka=chosen_shloka,
            meter_applied=meter_applied,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            stt_feedback=stt_result.feedback,
            stt_model_used=stt_result.model,
            stt_average_confidence=round(stt_result.average_confidence, 3),
            stt_segments=stt_result.segments,
            phoneme_issues=phoneme_issues,
            replay_segments=replay_segments,
            mispronunciations=mispronunciations,
            learning_path=self._learning_path(level),
        )

    def build_learning_queue(
        self,
        level: str,
        exclude_record_id: str | None = None,
        size: int = 4,
    ) -> list[ShlokaEntry]:
        desired = {
            "Beginner": {"beginner"},
            "Intermediate": {"beginner", "intermediate"},
            "Pro": {"intermediate", "pro"},
        }.get(level, {"beginner", "intermediate"})
        queue = [
            entry
            for entry in self.retriever.entries
            if entry.difficulty in desired and entry.record_id != exclude_record_id
        ]
        queue.sort(key=lambda item: (item.difficulty, item.token_count, item.record_id))
        return queue[:size]

    def _meter_score(self, user_text: str, reference_text: str) -> float:
        try:
            user_report = self.analyzer.analyze_shloka(user_text).get_validation_report()
            ref_report = self.analyzer.analyze_shloka(reference_text).get_validation_report()
            user_patterns = [item["lg_pattern"] for item in user_report["padas"]]
            ref_patterns = [item["lg_pattern"] for item in ref_report["padas"]]
            similarities = [
                difflib.SequenceMatcher(None, user_pattern, ref_pattern).ratio()
                for user_pattern, ref_pattern in zip(user_patterns, ref_patterns, strict=False)
                if ref_pattern
            ]
            if not similarities:
                return 40.0
            return mean(similarities) * 100
        except Exception:
            return 50.0

    def _word_match_score(self, user_text: str, reference_text: str) -> float:
        """
        Calculate word match score as a direct comparison between user transcript and reference.
        
        This measures how well the user's spoken words match the expected words,
        based on exact word matching and sequence similarity.
        
        Args:
            user_text: What the user said (phoneme transcript or raw text)
            reference_text: What they should have said (phoneme transcript or Devanagari)
        
        Returns:
            Score 0-100 representing word match accuracy
        """
        # Split into words
        user_words = user_text.split()
        ref_words = reference_text.split()
        
        if not ref_words:
            return 0.0
        
        # Count exact word matches
        exact_matches = sum(1 for i, ref_word in enumerate(ref_words) if i < len(user_words) and user_words[i] == ref_word)
        
        # Calculate sequence similarity (handles word order and partial matches)
        sequence_similarity = difflib.SequenceMatcher(None, user_words, ref_words).ratio()
        
        # Combine: 50% exact match rate + 50% sequence similarity
        # This penalizes both wrong words AND wrong order
        exact_match_rate = exact_matches / len(ref_words)
        word_match = (0.5 * exact_match_rate + 0.5 * sequence_similarity) * 100.0
        
        return round(word_match, 1)

    def _retrieval_confidence(
        self,
        retrieval_text: str,
        chosen_shloka: ShlokaEntry,
        stt_result: TranscriptionPassResult,
        user_text: str = "",
    ) -> float:
        """
        Calculate word match confidence based on:
        1. Direct similarity: How well does user's transcript match reference? (70%)
        2. STT confidence: How confident is the STT model? (30%)
        
        This prevents inflated scores from:
        - Retriever finding reference text (it always will)
        - STT being confident in wrong transcriptions
        """
        # Direct similarity: Compare user transcript to reference
        # This is the main measure - did the user actually say the right thing?
        direct_similarity = 0.0
        if user_text:
            direct_similarity = difflib.SequenceMatcher(
                None, 
                _normalize(user_text), 
                _normalize(retrieval_text)
            ).ratio() * 100.0
        
        # STT confidence component: How sure was the STT model?
        # Scale 0-100 from confidence range 0-1
        stt_component = (stt_result.average_confidence * 100.0) if stt_result.average_confidence else 0.0
        
        # Bonus for fallback recovery
        if stt_result.used_fallback and stt_result.average_confidence:
            stt_component = min(100.0, stt_component + 5.0)
        
        # Final score: 70% direct transcript match, 30% STT confidence
        # Both need to be good - can't compensate for bad transcript with high confidence
        return min(100.0, (0.7 * direct_similarity) + (0.3 * stt_component))

    def _collect_phoneme_issues(
        self,
        user_text: str,
        reference_text: str,
        segments: list[TranscriptionSegment],
    ) -> list[PhonemeIssue]:
        user_words = user_text.split()
        ref_words = reference_text.split()
        issues: list[PhonemeIssue] = []
        for index, ref_word in enumerate(ref_words):
            user_word = user_words[index] if index < len(user_words) else ""
            similarity = difflib.SequenceMatcher(None, _normalize(user_word), _normalize(ref_word)).ratio()
            if similarity >= 0.82:
                continue

            category = self._infer_category(ref_word)
            segment = self._segment_for_word_index(index, len(ref_words), segments)
            issues.append(
                PhonemeIssue(
                    expected=ref_word,
                    heard=user_word or "unclear",
                    category=category,
                    message=self._issue_message(category, ref_word, user_word, segment is not None and len(segments) <= len(ref_words)),
                    severity=round(1.0 - similarity, 3),
                    start=segment.start if segment else None,
                    end=segment.end if segment else None,
                )
            )
            if len(issues) == 4:
                break
        return sorted(issues, key=lambda item: item.severity, reverse=True)

    @staticmethod
    def _infer_category(text: str) -> str:
        for category, chars in PHONEME_CATEGORIES.items():
            if any(char in text for char in chars):
                return category
        return "consonant-cluster"

    @staticmethod
    def _issue_message(category: str, expected: str, heard: str, approximate_timing: bool) -> str:
        heard_text = heard or "an unclear form"
        prefix = "Likely issue. " if approximate_timing else ""
        messages = {
            "aspirated-stop": f"{prefix}Keep the breath release clear in `{expected}`. It was heard closer to `{heard_text}`.",
            "retroflex": f"{prefix}Curl the tongue back for the retroflex sound in `{expected}`. It came back closer to `{heard_text}`.",
            "dental": f"{prefix}Touch the teeth lightly for the dental sound in `{expected}` instead of the heavier sound in `{heard_text}`.",
            "palatal": f"{prefix}Sharpen the palatal sound in `{expected}`. The system heard `{heard_text}`.",
            "labial": f"{prefix}Close the lips cleanly for `{expected}`. It came back closer to `{heard_text}`.",
            "long-vowel": f"{prefix}Hold the long vowel in `{expected}` a little longer. It was heard closer to `{heard_text}`.",
            "short-vowel": f"{prefix}Keep the vowel in `{expected}` shorter and lighter. It came back closer to `{heard_text}`.",
            "anusvara-visarga": f"{prefix}Make the nasal or visarga ending clear in `{expected}`. It sounded closer to `{heard_text}`.",
            "consonant-cluster": f"{prefix}Separate the consonant cluster in `{expected}` more clearly. It came back closer to `{heard_text}`.",
        }
        return messages[category]

    @staticmethod
    def _collect_mispronunciations(user_text: str, reference_text: str) -> list[str]:
        user_words = user_text.split()
        ref_words = reference_text.split()
        issues: list[str] = []
        for index, ref_word in enumerate(ref_words):
            user_word = user_words[index] if index < len(user_words) else ""
            similarity = difflib.SequenceMatcher(None, _normalize(user_word), _normalize(ref_word)).ratio()
            if similarity < 0.75:
                if user_word:
                    issues.append(f"Try `{ref_word}` again. It came back closer to `{user_word}`.")
                else:
                    issues.append(f"`{ref_word}` was missing or unclear in the chant.")
            if len(issues) == 3:
                break
        return issues

    def _build_replay_segments(
        self,
        user_audio_path: Path | None,
        reference_audio_path: Path | None,
        phoneme_issues: list[PhonemeIssue],
        stt_result: TranscriptionPassResult,
        reference_text: str,
        user_text: str,
        display_reference_text: str,
    ) -> list[ReplaySegment]:
        replays: list[ReplaySegment] = []
        word_targets = self._collect_reference_word_targets(user_text, display_reference_text)
        replays.extend(self._build_user_replay_segments(user_audio_path, phoneme_issues))
        replays.extend(
            self._build_reference_replay_segments(
                reference_audio_path,
                stt_result,
                phoneme_issues,
                reference_text,
                word_targets,
                display_reference_text,
            )
        )
        return replays

    def _build_user_replay_segments(
        self,
        audio_path: Path | None,
        phoneme_issues: list[PhonemeIssue],
    ) -> list[ReplaySegment]:
        if audio_path is None or not audio_path.exists():
            return []

        windows = [issue for issue in phoneme_issues if issue.start is not None and issue.end is not None][:3]
        if not windows:
            return []

        try:
            samples, sample_rate = librosa.load(audio_path, sr=None, mono=True)
        except Exception:
            return []

        replays: list[ReplaySegment] = []
        for index, issue in enumerate(windows, start=1):
            start = max(0.0, float(issue.start) - 0.35)
            end = min(len(samples) / sample_rate, float(issue.end) + 0.35)
            start_idx = int(start * sample_rate)
            end_idx = max(start_idx + 1, int(end * sample_rate))
            clip = samples[start_idx:end_idx]
            target = self.replay_dir / f"replay_user_{audio_path.stem}_{index}.wav"
            try:
                sf.write(target, np.asarray(clip), sample_rate)
            except Exception:
                continue
            replays.append(
                ReplaySegment(
                    label=f"Your attempt marker {index}",
                    audio_path=str(target),
                    start=round(start, 2),
                    end=round(end, 2),
                    marker_text=f"Approximate {issue.category}: {issue.expected} vs {issue.heard}",
                )
            )
        return replays

    def _build_reference_replay_segments(
        self,
        reference_audio_path: Path | None,
        stt_result: TranscriptionPassResult,
        phoneme_issues: list[PhonemeIssue],
        reference_text: str,
        word_targets: list[tuple[int, str]],
        display_reference_text: str,
    ) -> list[ReplaySegment]:
        if reference_audio_path is None or not reference_audio_path.exists():
            return []

        try:
            samples, sample_rate = librosa.load(reference_audio_path, sr=None, mono=True)
        except Exception:
            return []

        duration = len(samples) / sample_rate
        marker_windows = self._build_word_reference_marker_windows_from_targets(word_targets, display_reference_text, duration)
        if not marker_windows:
            marker_windows = self._build_word_reference_marker_windows(
                reference_text=reference_text,
                phoneme_issues=phoneme_issues,
                duration=duration,
            )
        if not marker_windows:
            marker_windows = self._extract_reference_marker_windows(stt_result.raw_payload)
        if not marker_windows:
            return []

        replays: list[ReplaySegment] = []
        for index, marker in enumerate(marker_windows[:3], start=1):
            raw_start = float(marker.get("start", 0.0))
            raw_end = float(marker.get("end", raw_start + 0.12))
            start = max(0.0, raw_start - 0.2)
            end = min(duration, max(start + 0.05, raw_end + 0.2))
            start_idx = int(start * sample_rate)
            end_idx = max(start_idx + 1, int(end * sample_rate))
            clip = samples[start_idx:end_idx]
            target = self.replay_dir / f"replay_ref_{reference_audio_path.stem}_{index}.wav"
            try:
                sf.write(target, np.asarray(clip), sample_rate)
            except Exception:
                continue
            replays.append(
                ReplaySegment(
                    label=f"Reference word marker {index}",
                    audio_path=str(target),
                    start=round(start, 2),
                    end=round(end, 2),
                    marker_text=str(marker.get("marker_text") or "Reference full-word pronunciation segment"),
                )
            )
        return replays

    @staticmethod
    def _extract_reference_marker_windows(raw_payload: dict) -> list[dict[str, object]]:
        if not isinstance(raw_payload, dict):
            return []

        markers = raw_payload.get("correction_markers")
        if not isinstance(markers, list):
            return []

        extracted: list[dict[str, object]] = []
        for marker in markers:
            if not isinstance(marker, dict):
                continue
            ref_start = marker.get("ref_start")
            ref_end = marker.get("ref_end")
            if ref_start is None or ref_end is None:
                continue
            try:
                start = float(ref_start)
                end = float(ref_end)
            except (TypeError, ValueError):
                continue
            if end <= start:
                continue
            expected = str(marker.get("expected") or "")
            predicted = str(marker.get("predicted") or "")
            hint = str(marker.get("hint") or "")
            marker_text = hint or f"Reference {expected} vs heard {predicted}"
            extracted.append(
                {
                    "start": start,
                    "end": end,
                    "marker_text": marker_text,
                }
            )
        return extracted

    @staticmethod
    def _build_word_reference_marker_windows(
        reference_text: str,
        phoneme_issues: list[PhonemeIssue],
        duration: float,
    ) -> list[dict[str, object]]:
        ref_words = [word for word in reference_text.split() if word.strip()]
        if not ref_words or duration <= 0:
            return []

        expected_targets: list[str] = []
        for issue in phoneme_issues:
            cleaned = AssessmentEngine._clean_word(issue.expected)
            if cleaned and cleaned not in expected_targets:
                expected_targets.append(cleaned)
            if len(expected_targets) == 3:
                break
        if not expected_targets:
            return []

        cleaned_ref_words = [AssessmentEngine._clean_word(word) for word in ref_words]
        word_duration = duration / len(ref_words)

        used_indexes: set[int] = set()
        windows: list[dict[str, object]] = []
        for target in expected_targets:
            match_index = None
            for index, cleaned_word in enumerate(cleaned_ref_words):
                if index in used_indexes:
                    continue
                if cleaned_word == target:
                    match_index = index
                    break
            if match_index is None:
                for index, cleaned_word in enumerate(cleaned_ref_words):
                    if index in used_indexes:
                        continue
                    if target and target in cleaned_word:
                        match_index = index
                        break
            if match_index is None:
                continue

            used_indexes.add(match_index)
            start = match_index * word_duration
            end = (match_index + 1) * word_duration
            windows.append(
                {
                    "start": max(0.0, start),
                    "end": min(duration, max(start + 0.05, end)),
                    "marker_text": f"Reference full-word pronunciation for `{ref_words[match_index]}`",
                }
            )
        return windows

    @staticmethod
    def _build_word_reference_marker_windows_from_targets(
        word_targets: list[tuple[int, str]],
        display_reference_text: str,
        duration: float,
    ) -> list[dict[str, object]]:
        ref_words = [word for word in display_reference_text.split() if word.strip()]
        if not ref_words or duration <= 0:
            return []

        windows: list[dict[str, object]] = []
        word_duration = duration / len(ref_words)
        used_indexes: set[int] = set()
        for target_index, expected_word in word_targets[:3]:
            if target_index < 0 or target_index >= len(ref_words) or target_index in used_indexes:
                continue
            used_indexes.add(target_index)
            start = target_index * word_duration
            end = (target_index + 1) * word_duration
            label_word = expected_word or ref_words[target_index]
            windows.append(
                {
                    "start": max(0.0, start),
                    "end": min(duration, max(start + 0.05, end)),
                    "marker_text": f"Reference full-word pronunciation for `{label_word}`",
                }
            )
        return windows

    @staticmethod
    def _collect_reference_word_targets(user_text: str, reference_text: str) -> list[tuple[int, str]]:
        user_words = [word for word in user_text.split() if word.strip()]
        ref_words = [word for word in reference_text.split() if word.strip()]
        targets: list[tuple[int, str]] = []
        for index, ref_word in enumerate(ref_words):
            user_word = user_words[index] if index < len(user_words) else ""
            similarity = difflib.SequenceMatcher(None, _normalize(user_word), _normalize(ref_word)).ratio()
            if similarity < 0.82:
                targets.append((index, ref_word))
            if len(targets) == 3:
                break
        return targets

    @staticmethod
    def _clean_word(word: str) -> str:
        return re.sub(r"[^\w\u0900-\u097F]+", "", word or "").lower()

    @staticmethod
    def _should_apply_meter(
        chosen_shloka: ShlokaEntry,
        include_meter_for_short_phrases: bool,
        compare_in_phoneme_space: bool,
    ) -> bool:
        if include_meter_for_short_phrases:
            return True
        if compare_in_phoneme_space:
            return False
        text_length = len(chosen_shloka.devanagari.replace(" ", ""))
        return chosen_shloka.token_count >= 8 and text_length >= 32

    @staticmethod
    def _overall_score(
        pronunciation_score: float,
        meter_score: float,
        confidence_score: float,
        meter_applied: bool,
    ) -> float:
        # Confidence acts as a reliability modifier, not a main performance score.
        base_score = (0.8 * pronunciation_score) + (0.2 * meter_score) if meter_applied else pronunciation_score
        reliability = 0.9 + (0.1 * (confidence_score / 100.0))
        return max(0.0, min(100.0, base_score * reliability))

    @staticmethod
    def _segment_for_word_index(
        word_index: int,
        total_words: int,
        segments: list[TranscriptionSegment],
    ) -> TranscriptionSegment | None:
        if not segments:
            return None
        if len(segments) == total_words:
            return segments[word_index]
        scaled_index = min(len(segments) - 1, int((word_index / max(total_words, 1)) * len(segments)))
        return segments[scaled_index]

    @staticmethod
    def _level(score: float) -> str:
        if score <= 60:
            return "Beginner"
        if score <= 80:
            return "Intermediate"
        return "Pro"

    @staticmethod
    def _feedback(level: str, pronunciation_score: float, meter_score: float, phoneme_issues: list[PhonemeIssue]) -> str:
        lead = ""
        if phoneme_issues:
            lead = f"Main correction area: {phoneme_issues[0].category}. "

        if level == "Beginner":
            return (
                f"{lead}You are at the Beginner stage. Focus on slower chanting, clearer vowel length, "
                f"and repeating one line until it feels steady. Pronunciation is {pronunciation_score:.1f}% and meter is {meter_score:.1f}%."
            )
        if level == "Intermediate":
            return (
                f"{lead}You are in the Intermediate stage. Your base recall is working; now tighten syllable "
                f"length and consistency across the full line. Pronunciation is {pronunciation_score:.1f}% and meter is {meter_score:.1f}%."
            )
        return (
            f"{lead}You are in the Pro stage. The next gains are in refinement: steadier cadence, cleaner sandhi, "
            f"and more confident delivery. Pronunciation is {pronunciation_score:.1f}% and meter is {meter_score:.1f}%."
        )

    @staticmethod
    def _learning_path(level: str) -> list[str]:
        if level == "Beginner":
            return [
                "Start with 1 short shloka per session and listen to the reference twice before chanting.",
                "Practice long and short vowels separately: a, aa, i, ii, u, uu.",
                "Record again after every 3 repetitions and compare changes in the transcript.",
            ]
        if level == "Intermediate":
            return [
                "Work in 2-line chunks and keep one session focused on laghu-guru rhythm.",
                "Ask the tutor follow-up grammar or meaning questions after each chant.",
                "Track 3 difficult words and repeat them in isolation before the full recitation.",
            ]
        return [
            "Move to longer verses and mixed-source passages with fewer pauses.",
            "Use the tutor as a review partner for sandhi, meter, and philosophical context.",
            "Aim for expressive but stable chanting and compare multiple takes per verse.",
        ]

    @staticmethod
    def _coerce_transcription(transcription: str | TranscriptionPassResult) -> TranscriptionPassResult:
        if isinstance(transcription, TranscriptionPassResult):
            return transcription
        return TranscriptionPassResult(model="unknown", transcript=transcription)


def _normalize(text: str) -> str:
    return "".join(text.split()).lower()


PHONEME_TOKEN_SET = {
    "a",
    "aa",
    "i",
    "ii",
    "u",
    "uu",
    "rv",
    "rrv",
    "lv",
    "e",
    "ai",
    "o",
    "au",
    "k",
    "kh",
    "g",
    "gh",
    "ng",
    "c",
    "ch",
    "j",
    "jh",
    "ny",
    "tt",
    "tth",
    "dd",
    "ddh",
    "nn",
    "t",
    "th",
    "d",
    "dh",
    "n",
    "p",
    "ph",
    "b",
    "bh",
    "m",
    "y",
    "r",
    "l",
    "v",
    "sh",
    "ss",
    "s",
    "h",
    "am",
    "ah",
}


def _looks_like_phoneme_transcript(transcript: str) -> bool:
    tokens = [token.strip().lower() for token in transcript.split() if token.strip()]
    if len(tokens) < 4:
        return False
    allowed = sum(1 for token in tokens if token in PHONEME_TOKEN_SET)
    return (allowed / max(len(tokens), 1)) >= 0.8


def _build_comparison_payload(transcript: str, chosen_shloka: ShlokaEntry) -> dict[str, object]:
    if not _looks_like_phoneme_transcript(transcript):
        return {
            "phoneme_mode": False,
            "user_text": transcript,
            "reference_text": chosen_shloka.devanagari,
            "retrieval_text": transcript,
        }

    reference_phonemes = text_to_phonemes(chosen_shloka.devanagari)
    reference_text = " ".join(reference_phonemes)
    return {
        "phoneme_mode": True,
        "user_text": transcript,
        "reference_text": reference_text,
        "retrieval_text": chosen_shloka.devanagari,
    }
