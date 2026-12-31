from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .llm import LLMTextClient
from .models import ShlokaEntry


class ShlokaMetadataStore:
	def __init__(self, cache_path: Path, llm_client: LLMTextClient | None):
		self.cache_path = cache_path
		self.llm_client = llm_client
		self._cache = self._load()
		self._llm_disabled = False
		self._llm_error: str | None = None

	def _load(self) -> dict[str, dict[str, Any]]:
		if not self.cache_path.exists():
			return {}
		try:
			payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
			if isinstance(payload, dict):
				return {str(k): v for k, v in payload.items() if isinstance(v, dict)}
		except json.JSONDecodeError:
			return {}
		return {}

	def save(self) -> None:
		self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")

	def get_cached(self, record_id: str) -> dict[str, Any] | None:
		value = self._cache.get(record_id)
		if isinstance(value, dict):
			return value
		return None

	def cached_map(self) -> dict[str, dict[str, Any]]:
		return self._cache

	def ensure_for_entry(self, entry: ShlokaEntry) -> dict[str, Any] | None:
		existing = self.get_cached(entry.record_id)
		if existing:
			return existing

		if not self.llm_client or not self.llm_client.is_configured() or self._llm_disabled:
			return None

		generated = self._safe_generate_with_llm(entry)
		if not generated:
			return None

		self._cache[entry.record_id] = generated
		self.save()
		return generated

	def ensure_for_entries(self, entries: list[ShlokaEntry]) -> None:
		updated = False
		for entry in entries:
			if entry.record_id in self._cache:
				continue
			if not self.llm_client or not self.llm_client.is_configured() or self._llm_disabled:
				break
			generated = self._safe_generate_with_llm(entry)
			if generated:
				self._cache[entry.record_id] = generated
				updated = True
		if updated:
			self.save()

	def _safe_generate_with_llm(self, entry: ShlokaEntry) -> dict[str, Any] | None:
		try:
			return self._generate_with_llm(entry)
		except Exception as exc:
			# Fail open: adaptive selection should continue using non-LLM fallbacks.
			self._llm_disabled = True
			self._llm_error = str(exc)
			print(f"[ShlokaMetadataStore] disabling metadata LLM after error: {exc}")
			return None

	def _generate_with_llm(self, entry: ShlokaEntry) -> dict[str, Any] | None:
		system_prompt = (
			"You annotate Sanskrit learning items for an adaptive tutor. "
			"Return strict JSON only with these keys: "
			"intrinsic_difficulty, pronunciation_difficulty, meter_difficulty, grammar_difficulty, topic_tags, source_tags."
		)
		user_prompt = (
			"Given this shloka entry, estimate pedagogical difficulty on a 0-100 scale (0 easiest, 100 hardest). "
			"Keep topic_tags and source_tags concise lists (max 6 items each).\n\n"
			f"record_id: {entry.record_id}\n"
			f"source_group: {entry.source_group}\n"
			f"speaker_id: {entry.speaker_id}\n"
			f"token_count: {entry.token_count}\n"
			f"devanagari: {entry.devanagari}\n"
			f"slp1: {entry.slp1}\n"
		)

		raw = self.llm_client.generate(system_prompt, user_prompt)
		parsed = self._parse_json(raw)
		if not parsed:
			return None

		return {
			"intrinsic_difficulty": _clamp_score(parsed.get("intrinsic_difficulty")),
			"pronunciation_difficulty": _clamp_score(parsed.get("pronunciation_difficulty")),
			"meter_difficulty": _clamp_score(parsed.get("meter_difficulty")),
			"grammar_difficulty": _clamp_score(parsed.get("grammar_difficulty")),
			"topic_tags": _coerce_tags(parsed.get("topic_tags")),
			"source_tags": _coerce_tags(parsed.get("source_tags")),
		}

	@staticmethod
	def _parse_json(raw: str) -> dict[str, Any] | None:
		raw = raw.strip()
		if not raw:
			return None

		try:
			parsed = json.loads(raw)
			return parsed if isinstance(parsed, dict) else None
		except json.JSONDecodeError:
			start = raw.find("{")
			end = raw.rfind("}")
			if start == -1 or end == -1 or start >= end:
				return None
			try:
				parsed = json.loads(raw[start : end + 1])
				return parsed if isinstance(parsed, dict) else None
			except json.JSONDecodeError:
				return None


def _clamp_score(value: Any) -> float | None:
	if value is None:
		return None
	try:
		numeric = float(value)
	except (TypeError, ValueError):
		return None
	return round(max(0.0, min(100.0, numeric)), 2)


def _coerce_tags(value: Any) -> list[str]:
	if not isinstance(value, list):
		return []
	tags: list[str] = []
	for item in value:
		if isinstance(item, str):
			text = item.strip()
			if text:
				tags.append(text)
		if len(tags) >= 6:
			break
	return tags
