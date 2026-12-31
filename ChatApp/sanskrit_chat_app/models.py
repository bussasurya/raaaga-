from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ShlokaEntry:
    record_id: str
    devanagari: str
    slp1: str
    source_group: str
    speaker_id: str
    audio_path: str | None = None
    token_count: int = 0
    difficulty: str = "beginner"
    intrinsic_difficulty: float | None = None
    pronunciation_difficulty: float | None = None
    meter_difficulty: float | None = None
    grammar_difficulty: float | None = None
    topic_tags: list[str] = field(default_factory=list)
    source_tags: list[str] = field(default_factory=list)


@dataclass
class TranscriptionSegment:
    text: str
    start: float
    end: float
    confidence: float = 0.0


@dataclass
class TranscriptionPassResult:
    model: str
    transcript: str
    segments: list[TranscriptionSegment] = field(default_factory=list)
    average_confidence: float = 0.0
    used_fallback: bool = False
    feedback: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class PhonemeIssue:
    expected: str
    heard: str
    category: str
    message: str
    severity: float
    start: float | None = None
    end: float | None = None


@dataclass
class ReplaySegment:
    label: str
    audio_path: str
    start: float
    end: float
    marker_text: str


@dataclass
class ChallengeAssessment:
    transcript: str
    pronunciation_score: float
    meter_score: float
    confidence_score: float
    overall_score: float
    level: str
    feedback: str
    matched_shloka: ShlokaEntry
    reference_transcript: str = ""
    transcript_mode: str = "text"
    meter_applied: bool = True
    timestamp: str = ""
    stt_feedback: str = ""
    stt_model_used: str = ""
    stt_average_confidence: float = 0.0
    stt_segments: list[TranscriptionSegment] = field(default_factory=list)
    phoneme_issues: list[PhonemeIssue] = field(default_factory=list)
    replay_segments: list[ReplaySegment] = field(default_factory=list)
    mispronunciations: list[str] = field(default_factory=list)
    learning_path: list[str] = field(default_factory=list)


@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class PracticeRecord:
    timestamp: str
    record_id: str
    overall_score: float
    pronunciation_score: float
    meter_score: float
    confidence_score: float
    level: str
    weak_dimension: str
    meter_applied: bool = True
    used_stt_fallback: bool = False


@dataclass
class UserProfile:
    user_id: str
    attempts: list[PracticeRecord] = field(default_factory=list)
    q_values: dict[str, float] = field(default_factory=dict)
    selection_counts: dict[str, int] = field(default_factory=dict)
