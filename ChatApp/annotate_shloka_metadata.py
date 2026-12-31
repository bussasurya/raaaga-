from __future__ import annotations

import time

from sanskrit_chat_app.config import get_settings, parse_speaker_filter
from sanskrit_chat_app.corpus import load_corpus
from sanskrit_chat_app.llm import GeminiTutorClient, LocalLlamaClient
from sanskrit_chat_app.shloka_metadata import ShlokaMetadataStore


def _build_metadata_llm_client(settings):
    provider = settings.metadata_llm_provider.strip().lower()
    if provider in {"llama", "llama-local", "local-llama", "ollama"}:
        return LocalLlamaClient(settings.metadata_llm_endpoint, settings.metadata_llm_model)
    return GeminiTutorClient(settings.gemini_api_key, settings.gemini_model)


def main() -> None:
    settings = get_settings()
    llm = _build_metadata_llm_client(settings)
    if not llm.is_configured():
        raise RuntimeError("Metadata LLM is not configured. Check METADATA_LLM_PROVIDER and related settings.")

    store = ShlokaMetadataStore(settings.shloka_metadata_cache, llm)
    allowed_speakers = parse_speaker_filter(settings.speaker_filter_csv)
    corpus = load_corpus(
        settings.data_dir,
        metadata_by_record=store.cached_map(),
        allowed_speakers=allowed_speakers,
    )
    before = len(store.cached_map())
    total = len(corpus)
    start_time = time.time()
    cache_hits = 0
    generated = 0

    print(f"Starting metadata annotation for {total} shlokas")
    print(f"Active speaker filter: {settings.speaker_filter_csv}")
    print(f"Cached already: {before}")

    for index, entry in enumerate(corpus, start=1):
        cached = store.get_cached(entry.record_id)
        if cached:
            cache_hits += 1
            status = "cache"
        else:
            result = store.ensure_for_entry(entry)
            if result:
                generated += 1
                status = "llm"
            else:
                status = "skipped"

        if index == 1 or index == total or index % 10 == 0:
            elapsed = max(time.time() - start_time, 0.001)
            rate = index / elapsed
            remaining = max(total - index, 0)
            eta_seconds = remaining / max(rate, 0.001)
            print(
                f"[{index}/{total}] {entry.record_id} | {status} | "
                f"{(index / total) * 100:.1f}% | generated={generated} | cache_hits={cache_hits} | "
                f"elapsed={elapsed:.1f}s | eta={eta_seconds:.1f}s"
            )

    after = len(store.cached_map())
    total_elapsed = time.time() - start_time
    print("-" * 72)
    print(f"Metadata cache updated: {before} -> {after} entries")
    print(f"Generated this run: {generated}")
    print(f"Cache hits this run: {cache_hits}")
    print(f"Total elapsed: {total_elapsed:.1f}s")
    print(f"Cache path: {settings.shloka_metadata_cache}")


if __name__ == "__main__":
    main()
