from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(dotenv_path=Path(".env"), override=False)


@dataclass(frozen=True)
class Settings:
    app_title: str = "Sanskrit Chat App"
    data_dir: Path = Path("data")
    transcript_dir: Path = Path("data/Transcript")
    temp_dir: Path = Path("tmp")
    user_data_dir: Path = Path("user_data")
    replay_dir: Path = Path("tmp/replays")
    speaker_filter_csv: str = os.getenv("SPEAKER_FILTER", "sp008")
    shloka_metadata_cache: Path = Path("data/shloka_metadata.json")
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    metadata_llm_provider: str = os.getenv("METADATA_LLM_PROVIDER", "cache-only")
    metadata_llm_model: str = os.getenv("METADATA_LLM_MODEL", "llama3.1:8b")
    metadata_llm_endpoint: str = os.getenv("METADATA_LLM_ENDPOINT", "http://127.0.0.1:11434")
    stt_provider: str = os.getenv("STT_PROVIDER", "wav2vec2-local")
    wav2vec2_model_dir: Path = Path(os.getenv("WAV2VEC2_MODEL_DIR", "best_model"))
    groq_stt_model: str = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    groq_stt_fallback_model: str = os.getenv("GROQ_STT_FALLBACK_MODEL", "whisper-large-v3")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    llm_tie_break_top_n: int = int(os.getenv("LLM_TIE_BREAK_TOP_N", "8"))


def get_settings() -> Settings:
    settings = Settings()
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    settings.user_data_dir.mkdir(parents=True, exist_ok=True)
    settings.replay_dir.mkdir(parents=True, exist_ok=True)
    settings.shloka_metadata_cache.parent.mkdir(parents=True, exist_ok=True)
    return settings


def parse_speaker_filter(raw: str) -> set[str]:
    parts = [item.strip().lower() for item in raw.split(",") if item.strip()]
    return set(parts)
