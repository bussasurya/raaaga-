from __future__ import annotations

import json
import math
import random
from typing import Any
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .models import PracticeRecord, ShlokaEntry, UserProfile
from .shloka_metadata import ShlokaMetadataStore


class UserHistoryStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def load(self, user_id: str) -> UserProfile:
        path = self._path(user_id)
        if not path.exists():
            return UserProfile(user_id=user_id)

        payload = json.loads(path.read_text(encoding="utf-8"))
        attempts = [PracticeRecord(**record) for record in payload.get("attempts", [])]
        return UserProfile(
            user_id=payload.get("user_id", user_id),
            attempts=attempts,
            q_values={str(k): float(v) for k, v in payload.get("q_values", {}).items()},
            selection_counts={str(k): int(v) for k, v in payload.get("selection_counts", {}).items()},
        )

    def save(self, profile: UserProfile) -> None:
        payload = {
            "user_id": profile.user_id,
            "attempts": [asdict(attempt) for attempt in profile.attempts],
            "q_values": profile.q_values,
            "selection_counts": profile.selection_counts,
        }
        self._path(profile.user_id).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def append_attempt(self, user_id: str, record: PracticeRecord) -> UserProfile:
        profile = self.load(user_id)
        profile.attempts.append(record)
        self.save(profile)
        return profile

    def _path(self, user_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in user_id.strip().lower()) or "guest"
        return self.root / f"{safe_id}.json"


class AdaptiveShlokaSelector:
    def __init__(
        self,
        entries: list[ShlokaEntry],
        metadata_store: ShlokaMetadataStore | None = None,
        llm_tie_break_top_n: int = 8,
    ):
        self.entries = entries
        self.by_id = {entry.record_id: entry for entry in entries}
        self.selection_agent = ShlokaSelectionAgent()
        self.last_selection_debug: dict[str, object] = {}
        self.metadata_store = metadata_store
        self.llm_tie_break_top_n = max(0, llm_tie_break_top_n)

    def select_queue(
        self,
        profile: UserProfile,
        current_level: str,
        weak_dimension: str,
        exclude_record_id: str | None = None,
        size: int = 4,
    ) -> list[ShlokaEntry]:
        allowed = self._allowed_difficulties(current_level, profile)
        candidates = [entry for entry in self.entries if entry.record_id != exclude_record_id and entry.difficulty in allowed]
        if not candidates:
            self.last_selection_debug = {
                "current_level": current_level,
                "weak_dimension": weak_dimension,
                "allowed_difficulties": sorted(allowed),
                "attempts_seen": len(profile.attempts),
                "candidates_considered": 0,
                "selected_ids": [],
                "policy": {"epsilon": 0.0, "temperature": 0.0},
                "candidate_breakdown": [],
            }
            return []

        self._refresh_metadata_for_entries(candidates)
        attempts_seen = len(profile.attempts)
        epsilon, temperature = self.selection_agent.policy_parameters(attempts_seen)
        breakdowns = {
            entry.record_id: self._candidate_breakdown(profile, entry, weak_dimension)
            for entry in candidates
        }
        tie_break_top_n = min(self.llm_tie_break_top_n, len(candidates))
        tie_break_ids: set[str] = set()
        tie_break_adjustments: dict[str, float] = {}
        if tie_break_top_n > 0:
            top_by_rl = sorted(candidates, key=lambda entry: breakdowns[entry.record_id]["total"], reverse=True)[:tie_break_top_n]
            self._refresh_metadata_for_entries(top_by_rl)
            for entry in top_by_rl:
                tie_bonus = self._llm_tie_break_bonus(profile, entry, weak_dimension)
                tie_break_ids.add(entry.record_id)
                tie_break_adjustments[entry.record_id] = tie_bonus
                breakdowns[entry.record_id]["llm_tie_break_bonus"] = round(tie_bonus, 3)
                breakdowns[entry.record_id]["total"] = round(breakdowns[entry.record_id]["total"] + tie_bonus, 3)

        selected = self.selection_agent.select_actions(
            candidates=candidates,
            size=size,
            value_fn=lambda entry: breakdowns[entry.record_id]["total"],
            attempts_seen=attempts_seen,
        )
        selected_ids = {entry.record_id for entry in selected}
        ordered = sorted(candidates, key=lambda entry: breakdowns[entry.record_id]["total"], reverse=True)
        rows: list[dict[str, object]] = []
        for entry in ordered[:40]:
            details = breakdowns[entry.record_id]
            rows.append(
                {
                    "record_id": entry.record_id,
                    "selected": entry.record_id in selected_ids,
                    "difficulty": entry.difficulty,
                    "source_group": entry.source_group,
                    "token_count": entry.token_count,
                    "q_prior": details["q_prior"],
                    "llm_difficulty": details["llm_difficulty"],
                    "novelty_bonus": details["novelty_bonus"],
                    "weakness_bonus": details["weakness_bonus"],
                    "source_diversity_bonus": details["source_diversity_bonus"],
                    "complexity_fit_bonus": details["complexity_fit_bonus"],
                    "source_affinity_bonus": details["source_affinity_bonus"],
                    "recovery_bonus": details["recovery_bonus"],
                    "progression_bonus": details["progression_bonus"],
                    "exploration_bonus": details["exploration_bonus"],
                    "llm_tie_break_bonus": details.get("llm_tie_break_bonus", 0.0),
                    "total_score": details["total"],
                }
            )

        self.last_selection_debug = {
            "current_level": current_level,
            "weak_dimension": weak_dimension,
            "allowed_difficulties": sorted(allowed),
            "attempts_seen": attempts_seen,
            "candidates_considered": len(candidates),
            "selected_ids": [entry.record_id for entry in selected],
            "policy": {"epsilon": round(epsilon, 4), "temperature": round(temperature, 4)},
            "llm_tie_break_top_n": tie_break_top_n,
            "llm_tie_break_applied_ids": sorted(tie_break_ids),
            "candidate_breakdown": rows,
        }
        return selected

    def get_last_selection_debug(self) -> dict[str, object]:
        return self.last_selection_debug

    def _candidate_breakdown(self, profile: UserProfile, entry: ShlokaEntry, weak_dimension: str) -> dict[str, float]:
        llm_prior = self._llm_prior(entry, weak_dimension)
        prior = profile.q_values.get(entry.record_id, llm_prior)
        repetitions = profile.selection_counts.get(entry.record_id, 0)
        llm_difficulty = self._llm_difficulty(entry, weak_dimension)
        novelty_bonus = 10 / (1 + repetitions)
        weakness_bonus = self._weakness_bonus(profile, entry, weak_dimension, llm_difficulty)
        source_diversity_bonus = self._source_diversity_bonus(profile, entry)
        complexity_fit_bonus = self._complexity_fit_bonus(profile, entry, weak_dimension, llm_difficulty)
        source_affinity_bonus = self._source_affinity_bonus(profile, entry)
        recovery_bonus = self._recovery_bonus(profile, entry)
        progression_bonus = self._progression_bonus(profile, entry)

        exploration_bonus = 0.0
        if len(profile.attempts) >= 20:
            exploration_bonus = math.sqrt(math.log(len(profile.attempts) + 1) / (1 + repetitions)) * 6.0

        total = (
            prior
            + novelty_bonus
            + weakness_bonus
            + source_diversity_bonus
            + complexity_fit_bonus
            + source_affinity_bonus
            + recovery_bonus
            + progression_bonus
            + exploration_bonus
        )
        return {
            "q_prior": round(prior, 3),
            "llm_prior": round(llm_prior, 3),
            "llm_difficulty": round(llm_difficulty, 3),
            "novelty_bonus": round(novelty_bonus, 3),
            "weakness_bonus": round(weakness_bonus, 3),
            "source_diversity_bonus": round(source_diversity_bonus, 3),
            "complexity_fit_bonus": round(complexity_fit_bonus, 3),
            "source_affinity_bonus": round(source_affinity_bonus, 3),
            "recovery_bonus": round(recovery_bonus, 3),
            "progression_bonus": round(progression_bonus, 3),
            "exploration_bonus": round(exploration_bonus, 3),
            "total": round(total, 3),
        }

    def _complexity_fit_bonus(
        self,
        profile: UserProfile,
        entry: ShlokaEntry,
        weak_dimension: str,
        llm_difficulty: float | None = None,
    ) -> float:
        difficulty = llm_difficulty if llm_difficulty is not None else self._llm_difficulty(entry, weak_dimension)
        target = self._target_difficulty(profile, weak_dimension)
        distance = abs(difficulty - target)
        return max(-3.0, 4.2 - (0.12 * distance))

    def _weakness_bonus(
        self,
        profile: UserProfile,
        entry: ShlokaEntry,
        weak_dimension: str,
        llm_difficulty: float | None = None,
    ) -> float:
        difficulty = llm_difficulty if llm_difficulty is not None else self._llm_difficulty(entry, weak_dimension)
        target = self._target_difficulty(profile, weak_dimension)
        distance = abs(difficulty - target)
        config = {
            "pronunciation": (10.0, 0.16),
            "meter": (9.0, 0.15),
            "confidence": (8.0, 0.14),
            "articulation": (10.2, 0.16),
            "rhythm": (9.2, 0.15),
        }
        max_bonus, slope = config.get(weak_dimension, (8.0, 0.14))
        return max(0.5, max_bonus - (slope * distance))

    @staticmethod
    def _source_affinity_bonus(profile: UserProfile, entry: ShlokaEntry) -> float:
        history = [
            attempt
            for attempt in profile.attempts[-20:]
            if AdaptiveShlokaSelector._source_group_from_record_id(attempt.record_id) == entry.source_group
        ]
        if not history:
            return 0.0

        avg_score = mean(item.overall_score for item in history)
        if avg_score >= 75:
            return 1.8
        if avg_score < 45:
            return 0.8
        return 0.3

    def _llm_prior(self, entry: ShlokaEntry, weak_dimension: str) -> float:
        difficulty = self._llm_difficulty(entry, weak_dimension)
        # Convert 0-100 difficulty into suitability prior where easier items start with higher prior.
        prior = 92.0 - (0.6 * difficulty)
        return prior

    def _llm_difficulty(self, entry: ShlokaEntry, weak_dimension: str) -> float:
        meta = self._entry_metadata(entry)
        if weak_dimension in {"pronunciation", "articulation"} and meta.get("pronunciation_difficulty") is not None:
            return float(meta["pronunciation_difficulty"])
        if weak_dimension in {"meter", "rhythm"} and meta.get("meter_difficulty") is not None:
            return float(meta["meter_difficulty"])

        intrinsic = meta.get("intrinsic_difficulty")
        grammar = meta.get("grammar_difficulty")
        if intrinsic is not None and grammar is not None:
            return (0.65 * float(intrinsic)) + (0.35 * float(grammar))
        if intrinsic is not None:
            return float(intrinsic)
        if grammar is not None:
            return float(grammar)

        fallback = {"beginner": 35.0, "intermediate": 55.0, "pro": 74.0}
        return fallback.get(entry.difficulty, 52.0)

    def _llm_tie_break_bonus(self, profile: UserProfile, entry: ShlokaEntry, weak_dimension: str) -> float:
        target = self._target_difficulty(profile, weak_dimension)
        delta = abs(self._llm_difficulty(entry, weak_dimension) - target)
        return max(-2.0, 2.4 - (delta / 18.0))

    @staticmethod
    def _target_difficulty(profile: UserProfile, weak_dimension: str) -> float:
        base = {
            "pronunciation": 42.0,
            "articulation": 44.0,
            "meter": 56.0,
            "rhythm": 56.0,
            "confidence": 48.0,
        }.get(weak_dimension, 50.0)
        if not profile.attempts:
            return base
        recent = profile.attempts[-5:]
        recent_mean = mean(item.overall_score for item in recent)
        if recent_mean >= 80:
            return min(80.0, base + 12.0)
        if recent_mean < 45:
            return max(28.0, base - 10.0)
        return base + ((recent_mean - 55.0) * 0.25)

    def _entry_metadata(self, entry: ShlokaEntry) -> dict[str, Any]:
        metadata = {
            "intrinsic_difficulty": entry.intrinsic_difficulty,
            "pronunciation_difficulty": entry.pronunciation_difficulty,
            "meter_difficulty": entry.meter_difficulty,
            "grammar_difficulty": entry.grammar_difficulty,
        }
        cached = self.metadata_store.get_cached(entry.record_id) if self.metadata_store else None
        if not cached:
            return metadata

        for key in metadata:
            if metadata[key] is None and cached.get(key) is not None:
                metadata[key] = cached.get(key)
        return metadata

    def _refresh_metadata_for_entries(self, entries: list[ShlokaEntry]) -> None:
        if not self.metadata_store:
            return

        self.metadata_store.ensure_for_entries(entries)
        for entry in entries:
            cached = self.metadata_store.get_cached(entry.record_id)
            if not cached:
                continue
            entry.intrinsic_difficulty = _safe_float(cached.get("intrinsic_difficulty"), entry.intrinsic_difficulty)
            entry.pronunciation_difficulty = _safe_float(cached.get("pronunciation_difficulty"), entry.pronunciation_difficulty)
            entry.meter_difficulty = _safe_float(cached.get("meter_difficulty"), entry.meter_difficulty)
            entry.grammar_difficulty = _safe_float(cached.get("grammar_difficulty"), entry.grammar_difficulty)
            entry.topic_tags = _safe_tags(cached.get("topic_tags"), entry.topic_tags)
            entry.source_tags = _safe_tags(cached.get("source_tags"), entry.source_tags)

    def record_outcome(self, profile: UserProfile, record: PracticeRecord) -> UserProfile:
        attempts = [attempt for attempt in profile.attempts[:-1] if attempt.record_id == record.record_id]
        previous_score = attempts[-1].overall_score if attempts else max(record.overall_score - 5.0, 0.0)
        reward = (record.overall_score - previous_score) + (12.0 if record.overall_score >= 50 else -4.0)
        if record.weak_dimension in {"pronunciation", "articulation"}:
            reward += 2.5
        if record.used_stt_fallback:
            reward -= 1.5

        count = profile.selection_counts.get(record.record_id, 0) + 1
        previous_q = profile.q_values.get(record.record_id, 55.0)
        learning_rate = 1.0 / math.sqrt(count)
        profile.selection_counts[record.record_id] = count
        profile.q_values[record.record_id] = round(previous_q + (learning_rate * (reward - previous_q)), 3)
        return profile

    def _score_candidate(self, profile: UserProfile, entry: ShlokaEntry, weak_dimension: str) -> float:
        return self._candidate_breakdown(profile, entry, weak_dimension)["total"]

    @staticmethod
    def _source_diversity_bonus(profile: UserProfile, entry: ShlokaEntry) -> float:
        if not profile.attempts:
            return 0.0

        repeats_in_recent = sum(
            1
            for attempt in profile.attempts[-8:]
            if AdaptiveShlokaSelector._source_group_from_record_id(attempt.record_id) == entry.source_group
        )
        return max(0.0, 4.0 - repeats_in_recent)

    @staticmethod
    def _source_group_from_record_id(record_id: str) -> str:
        parts = record_id.split("_", 1)
        if len(parts) == 2:
            return parts[1]
        return record_id

    @staticmethod
    def _recovery_bonus(profile: UserProfile, entry: ShlokaEntry) -> float:
        last_attempt = next((attempt for attempt in reversed(profile.attempts) if attempt.record_id == entry.record_id), None)
        if not last_attempt:
            return 0.0
        if last_attempt.overall_score < 50:
            return 4.5
        if last_attempt.overall_score >= 80:
            return -2.0
        return 0.0

    @staticmethod
    def _progression_bonus(profile: UserProfile, entry: ShlokaEntry) -> float:
        if len(profile.attempts) < 5:
            return 0.0

        recent = profile.attempts[-5:]
        recent_mean = mean(item.overall_score for item in recent)
        if recent_mean >= 75 and entry.difficulty in {"intermediate", "pro"}:
            return 3.0
        if recent_mean < 45 and entry.difficulty == "beginner":
            return 3.0
        return 0.0

    @staticmethod
    def infer_weak_dimension(attempts: list[PracticeRecord]) -> str:
        if not attempts:
            return "pronunciation"

        window = attempts[-5:]
        scores = {
            "pronunciation": mean(item.pronunciation_score for item in window),
            "confidence": mean(item.confidence_score for item in window),
        }
        metrical_attempts = [item.meter_score for item in window if item.meter_applied]
        if metrical_attempts:
            scores["meter"] = mean(metrical_attempts)
        return min(scores, key=scores.get)

    @staticmethod
    def _allowed_difficulties(level: str, profile: UserProfile) -> set[str]:
        base = {
            "Beginner": {"beginner"},
            "Intermediate": {"beginner", "intermediate"},
            "Pro": {"intermediate", "pro"},
        }.get(level, {"beginner", "intermediate"})

        if len(profile.attempts) < 5:
            return base

        recent_mean = mean(item.overall_score for item in profile.attempts[-5:])
        if recent_mean < 45:
            return {"beginner", "intermediate"}
        if recent_mean > 80:
            return {"intermediate", "pro"}
        return base

    @staticmethod
    def _baseline(entry: ShlokaEntry) -> float:
        difficulty_prior = {"beginner": 68.0, "intermediate": 61.0, "pro": 54.0}
        return difficulty_prior.get(entry.difficulty, 58.0)


class ShlokaSelectionAgent:
    """Contextual bandit-style selector for building adaptive practice queues."""

    def select_actions(
        self,
        candidates: list[ShlokaEntry],
        size: int,
        value_fn,
        attempts_seen: int,
    ) -> list[ShlokaEntry]:
        if not candidates:
            return []

        epsilon, temperature = self.policy_parameters(attempts_seen)
        selected: list[ShlokaEntry] = []
        remaining = candidates[:]

        while remaining and len(selected) < size:
            scores = {entry.record_id: value_fn(entry) for entry in remaining}

            if random.random() < epsilon:
                choice = random.choice(remaining)
            else:
                choice = self._softmax_pick(remaining, scores, temperature)

            selected.append(choice)
            remaining = [entry for entry in remaining if entry.record_id != choice.record_id]

        return selected

    @staticmethod
    def policy_parameters(attempts_seen: int) -> tuple[float, float]:
        epsilon = max(0.05, 0.30 / math.sqrt(attempts_seen + 1))
        temperature = max(0.35, 1.2 / math.sqrt(attempts_seen + 1))
        return epsilon, temperature

    @staticmethod
    def _softmax_pick(candidates: list[ShlokaEntry], scores: dict[str, float], temperature: float) -> ShlokaEntry:
        max_score = max(scores[entry.record_id] for entry in candidates)
        weights = [math.exp((scores[entry.record_id] - max_score) / max(temperature, 1e-6)) for entry in candidates]
        return random.choices(candidates, weights=weights, k=1)[0]


def _safe_float(value: Any, fallback: float | None) -> float | None:
    try:
        return float(value) if value is not None else fallback
    except (TypeError, ValueError):
        return fallback


def _safe_tags(value: Any, fallback: list[str]) -> list[str]:
    if not isinstance(value, list):
        return fallback
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]
