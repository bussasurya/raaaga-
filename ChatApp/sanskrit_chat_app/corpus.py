from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Iterable

from .models import ShlokaEntry


def infer_difficulty(text: str, token_count: int) -> str:
    length = len(text.replace(" ", ""))
    if length < 24 and token_count <= 8:
        return "beginner"
    if length < 56 and token_count <= 16:
        return "intermediate"
    return "pro"


def load_corpus(
    data_dir: Path,
    metadata_by_record: dict[str, dict[str, Any]] | None = None,
    allowed_speakers: set[str] | None = None,
) -> list[ShlokaEntry]:
    entries: dict[str, ShlokaEntry] = {}
    devanagari_dir = data_dir / "Transcript" / "Devanagari"
    slp1_dir = data_dir / "Transcript" / "SLP1"
    metadata_by_record = metadata_by_record or {}
    allowed_speakers = {speaker.lower() for speaker in allowed_speakers} if allowed_speakers else None

    for path in sorted(devanagari_dir.glob("sp*.txt")):
        speaker_id = path.stem
        if allowed_speakers is not None and speaker_id.lower() not in allowed_speakers:
            continue
        slp1_path = slp1_dir / path.name
        slp1_map = _load_transcript_map(slp1_path)
        for record_id, text in _load_transcript_map(path).items():
            source_group = "_".join(record_id.split("_")[1:])
            audio_path = next(iter((data_dir / speaker_id).glob(f"{record_id}.mp3")), None)
            token_count = len(text.split())
            llm_meta = metadata_by_record.get(record_id, {})
            entries[record_id] = ShlokaEntry(
                record_id=record_id,
                devanagari=text,
                slp1=slp1_map.get(record_id, ""),
                source_group=source_group,
                speaker_id=speaker_id,
                audio_path=str(audio_path) if audio_path else None,
                token_count=token_count,
                difficulty=infer_difficulty(text, token_count),
                intrinsic_difficulty=_safe_float(llm_meta.get("intrinsic_difficulty")),
                pronunciation_difficulty=_safe_float(llm_meta.get("pronunciation_difficulty")),
                meter_difficulty=_safe_float(llm_meta.get("meter_difficulty")),
                grammar_difficulty=_safe_float(llm_meta.get("grammar_difficulty")),
                topic_tags=_safe_tags(llm_meta.get("topic_tags")),
                source_tags=_safe_tags(llm_meta.get("source_tags")),
            )

    return list(entries.values())


def _load_transcript_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def pick_challenge_shlokas(entries: Iterable[ShlokaEntry]) -> list[ShlokaEntry]:
    preferred = [entry for entry in entries if 16 <= len(entry.devanagari.replace(" ", "")) <= 48]
    preferred.sort(key=lambda item: (item.difficulty, len(item.devanagari)))
    return preferred[:6]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_tags(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]
