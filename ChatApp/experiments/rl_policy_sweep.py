from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Callable

from sanskrit_chat_app.config import get_settings, parse_speaker_filter
from sanskrit_chat_app.corpus import load_corpus
from sanskrit_chat_app.models import PracticeRecord, ShlokaEntry, UserProfile
from sanskrit_chat_app.shloka_metadata import ShlokaMetadataStore
from sanskrit_chat_app.user_history import AdaptiveShlokaSelector


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    epsilon_scale: float
    epsilon_floor: float
    temperature_scale: float
    temperature_floor: float


@dataclass(frozen=True)
class Scenario:
    name: str
    level: str
    weak_dimension: str
    initial_attempts: int
    initial_mean: float
    initial_std: float
    fallback_prob: float
    forced_source: str | None = None


@dataclass
class RunMetrics:
    avg_score: float
    improvement: float
    unique_ratio: float
    avg_target_distance: float
    low_score_rate: float


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def level_from_score(score: float) -> str:
    if score < 50:
        return "Beginner"
    if score < 80:
        return "Intermediate"
    return "Pro"


def policy_fn(config: PolicyConfig) -> Callable[[int], tuple[float, float]]:
    def _inner(attempts_seen: int) -> tuple[float, float]:
        epsilon = max(config.epsilon_floor, config.epsilon_scale / math.sqrt(attempts_seen + 1))
        temperature = max(config.temperature_floor, config.temperature_scale / math.sqrt(attempts_seen + 1))
        return epsilon, temperature

    return _inner


def allowed_for_level(level: str) -> set[str]:
    return {
        "Beginner": {"beginner", "intermediate"},
        "Intermediate": {"beginner", "intermediate", "pro"},
        "Pro": {"intermediate", "pro"},
    }.get(level, {"beginner", "intermediate"})


def pick_entry(entries: list[ShlokaEntry], level: str, forced_source: str | None = None) -> ShlokaEntry:
    allowed = allowed_for_level(level)
    pool = [e for e in entries if e.difficulty in allowed]
    if forced_source:
        forced = [e for e in pool if e.source_group == forced_source]
        if forced:
            pool = forced
    return random.choice(pool)


def build_initial_profile(entries: list[ShlokaEntry], scenario: Scenario) -> UserProfile:
    profile = UserProfile(user_id="sim")
    for idx in range(scenario.initial_attempts):
        entry = pick_entry(entries, scenario.level, scenario.forced_source)
        overall = clamp(random.gauss(scenario.initial_mean, scenario.initial_std), 0.0, 100.0)

        if scenario.weak_dimension == "pronunciation":
            pronunciation = clamp(overall - random.uniform(6, 15), 0.0, 100.0)
            confidence = clamp(overall + random.uniform(0, 8), 0.0, 100.0)
            meter = clamp(overall + random.uniform(-2, 8), 0.0, 100.0)
        elif scenario.weak_dimension == "meter":
            meter = clamp(overall - random.uniform(6, 15), 0.0, 100.0)
            pronunciation = clamp(overall + random.uniform(0, 6), 0.0, 100.0)
            confidence = clamp(overall + random.uniform(-2, 7), 0.0, 100.0)
        else:
            confidence = clamp(overall - random.uniform(6, 15), 0.0, 100.0)
            pronunciation = clamp(overall + random.uniform(0, 6), 0.0, 100.0)
            meter = clamp(overall + random.uniform(-2, 7), 0.0, 100.0)

        record = PracticeRecord(
            timestamp=f"init-{idx}",
            record_id=entry.record_id,
            overall_score=round(overall, 1),
            pronunciation_score=round(pronunciation, 1),
            meter_score=round(meter, 1),
            confidence_score=round(confidence, 1),
            level=level_from_score(overall),
            weak_dimension=scenario.weak_dimension,
            meter_applied=True,
            used_stt_fallback=random.random() < scenario.fallback_prob,
        )
        profile.attempts.append(record)
    return profile


def simulate_attempt(
    selector: AdaptiveShlokaSelector,
    profile: UserProfile,
    chosen: ShlokaEntry,
    weak_dimension: str,
    step: int,
    fallback_prob: float,
) -> tuple[PracticeRecord, float]:
    target = selector._target_difficulty(profile, weak_dimension)
    difficulty = selector._llm_difficulty(chosen, weak_dimension)
    distance = abs(difficulty - target)

    # Synthetic learner response model: closer difficulty to target -> better score.
    base = 84.0 - (1.25 * distance)
    noise = random.gauss(0.0, 7.5)
    overall = clamp(base + noise, 0.0, 100.0)

    if weak_dimension == "pronunciation":
        pronunciation = clamp(overall - random.uniform(4, 12), 0.0, 100.0)
        confidence = clamp(overall + random.uniform(-3, 7), 0.0, 100.0)
        meter = clamp(overall + random.uniform(-2, 8), 0.0, 100.0)
    elif weak_dimension == "meter":
        meter = clamp(overall - random.uniform(4, 12), 0.0, 100.0)
        pronunciation = clamp(overall + random.uniform(-2, 7), 0.0, 100.0)
        confidence = clamp(overall + random.uniform(-3, 7), 0.0, 100.0)
    else:
        confidence = clamp(overall - random.uniform(4, 12), 0.0, 100.0)
        pronunciation = clamp(overall + random.uniform(-2, 7), 0.0, 100.0)
        meter = clamp(overall + random.uniform(-3, 7), 0.0, 100.0)

    record = PracticeRecord(
        timestamp=f"sim-{step}",
        record_id=chosen.record_id,
        overall_score=round(overall, 1),
        pronunciation_score=round(pronunciation, 1),
        meter_score=round(meter, 1),
        confidence_score=round(confidence, 1),
        level=level_from_score(overall),
        weak_dimension=weak_dimension,
        meter_applied=True,
        used_stt_fallback=random.random() < fallback_prob,
    )
    return record, distance


def run_one(
    entries: list[ShlokaEntry],
    selector: AdaptiveShlokaSelector,
    scenario: Scenario,
    policy: PolicyConfig,
    steps: int,
    seed: int,
) -> RunMetrics:
    random.seed(seed)

    selector.selection_agent.policy_parameters = staticmethod(policy_fn(policy))
    profile = build_initial_profile(entries, scenario)

    selected_ids: list[str] = []
    scores: list[float] = []
    distances: list[float] = []
    low_count = 0

    for step in range(steps):
        queue = selector.select_queue(
            profile=profile,
            current_level=scenario.level,
            weak_dimension=scenario.weak_dimension,
            exclude_record_id=None,
            size=4,
        )
        if not queue:
            break

        chosen = queue[0]
        selected_ids.append(chosen.record_id)

        record, distance = simulate_attempt(
            selector=selector,
            profile=profile,
            chosen=chosen,
            weak_dimension=scenario.weak_dimension,
            step=step,
            fallback_prob=scenario.fallback_prob,
        )
        profile.attempts.append(record)
        selector.record_outcome(profile, record)

        scores.append(record.overall_score)
        distances.append(distance)
        if record.overall_score < 30:
            low_count += 1

    if not scores:
        return RunMetrics(0.0, 0.0, 0.0, 0.0, 0.0)

    first = mean(scores[: min(3, len(scores))])
    last = mean(scores[-min(3, len(scores)) :])
    improvement = last - first
    unique_ratio = len(set(selected_ids)) / len(selected_ids)
    avg_distance = mean(distances)
    low_rate = low_count / len(scores)
    return RunMetrics(
        avg_score=mean(scores),
        improvement=improvement,
        unique_ratio=unique_ratio,
        avg_target_distance=avg_distance,
        low_score_rate=low_rate,
    )


def aggregate(metrics: list[RunMetrics]) -> RunMetrics:
    return RunMetrics(
        avg_score=mean(m.avg_score for m in metrics),
        improvement=mean(m.improvement for m in metrics),
        unique_ratio=mean(m.unique_ratio for m in metrics),
        avg_target_distance=mean(m.avg_target_distance for m in metrics),
        low_score_rate=mean(m.low_score_rate for m in metrics),
    )


def format_row(name: str, metric: RunMetrics) -> str:
    return (
        f"{name:<20} | "
        f"avg_score={metric.avg_score:6.2f} | "
        f"improve={metric.improvement:6.2f} | "
        f"unique={metric.unique_ratio:5.2f} | "
        f"dist={metric.avg_target_distance:6.2f} | "
        f"low<30={metric.low_score_rate:5.2%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic RL policy sweep for adaptive shloka selector.")
    parser.add_argument("--runs", type=int, default=30, help="Monte Carlo runs per policy/scenario.")
    parser.add_argument("--steps", type=int, default=10, help="Selection-update steps per run.")
    parser.add_argument("--max-entries", type=int, default=1500, help="Cap corpus size for faster experiments.")
    parser.add_argument("--output-dir", type=str, default="experiments/results", help="Directory for CSV outputs.")
    args = parser.parse_args()

    settings = get_settings()
    metadata_store = ShlokaMetadataStore(settings.shloka_metadata_cache, None)
    entries = load_corpus(
        settings.data_dir,
        metadata_by_record=metadata_store.cached_map(),
        allowed_speakers=parse_speaker_filter(settings.speaker_filter_csv),
    )
    if args.max_entries > 0 and len(entries) > args.max_entries:
        random.seed(1337)
        entries = random.sample(entries, args.max_entries)

    selector = AdaptiveShlokaSelector(entries, metadata_store=metadata_store, llm_tie_break_top_n=settings.llm_tie_break_top_n)

    policies = [
        PolicyConfig("baseline_0.30_1.2", 0.30, 0.05, 1.2, 0.35),
        PolicyConfig("low_explore", 0.15, 0.02, 0.8, 0.20),
        PolicyConfig("high_explore", 0.45, 0.08, 1.8, 0.50),
        PolicyConfig("balanced_mid", 0.24, 0.05, 1.0, 0.35),
    ]

    scenarios = [
        Scenario("cold_beginner_pron", "Beginner", "pronunciation", initial_attempts=0, initial_mean=0.0, initial_std=1.0, fallback_prob=0.10),
        Scenario("struggling_beginner", "Beginner", "pronunciation", initial_attempts=4, initial_mean=36.0, initial_std=8.0, fallback_prob=0.55, forced_source="RV_01_1-17"),
        Scenario("intermediate_meter", "Intermediate", "meter", initial_attempts=8, initial_mean=62.0, initial_std=10.0, fallback_prob=0.25),
        Scenario("pro_confidence", "Pro", "confidence", initial_attempts=15, initial_mean=84.0, initial_std=6.0, fallback_prob=0.08),
    ]

    runs = args.runs
    steps = args.steps
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_csv = output_dir / f"policy_metrics_{stamp}.csv"
    winners_csv = output_dir / f"scenario_winners_{stamp}.csv"

    policy_map = {p.name: p for p in policies}
    metrics_rows: list[dict[str, object]] = []
    winner_rows: list[dict[str, object]] = []

    print("RL policy sweep (synthetic edge-case simulation)")
    print(f"Corpus entries: {len(entries)} | runs/scenario={runs} | steps/run={steps}", flush=True)
    print("=" * 110)

    for scenario in scenarios:
        print(
            f"\nScenario: {scenario.name} | level={scenario.level} | weak={scenario.weak_dimension} | initial_attempts={scenario.initial_attempts}",
            flush=True,
        )
        print("-" * 110)
        results: list[tuple[str, RunMetrics]] = []

        for pidx, policy in enumerate(policies):
            metrics = []
            for ridx in range(runs):
                seed = 50000 + (pidx * 1000) + ridx
                metrics.append(run_one(entries, selector, scenario, policy, steps, seed))
            agg = aggregate(metrics)
            results.append((policy.name, agg))

        # primary ranking: avg score desc, then low-score rate asc
        results.sort(key=lambda item: (item[1].avg_score, -item[1].low_score_rate), reverse=True)
        for rank, (name, metric) in enumerate(results, start=1):
            print(format_row(name, metric))
            p = policy_map[name]
            metrics_rows.append(
                {
                    "scenario": scenario.name,
                    "level": scenario.level,
                    "weak_dimension": scenario.weak_dimension,
                    "rank": rank,
                    "policy": name,
                    "epsilon_scale": p.epsilon_scale,
                    "epsilon_floor": p.epsilon_floor,
                    "temperature_scale": p.temperature_scale,
                    "temperature_floor": p.temperature_floor,
                    "avg_score": round(metric.avg_score, 4),
                    "improvement": round(metric.improvement, 4),
                    "unique_ratio": round(metric.unique_ratio, 4),
                    "avg_target_distance": round(metric.avg_target_distance, 4),
                    "low_score_rate": round(metric.low_score_rate, 6),
                }
            )

        winner_name, winner_metric = results[0]
        winner_rows.append(
            {
                "scenario": scenario.name,
                "level": scenario.level,
                "weak_dimension": scenario.weak_dimension,
                "winner_policy": winner_name,
                "avg_score": round(winner_metric.avg_score, 4),
                "improvement": round(winner_metric.improvement, 4),
                "unique_ratio": round(winner_metric.unique_ratio, 4),
                "avg_target_distance": round(winner_metric.avg_target_distance, 4),
                "low_score_rate": round(winner_metric.low_score_rate, 6),
            }
        )
        print(f"WINNER -> {winner_name}\n")

    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "level",
                "weak_dimension",
                "rank",
                "policy",
                "epsilon_scale",
                "epsilon_floor",
                "temperature_scale",
                "temperature_floor",
                "avg_score",
                "improvement",
                "unique_ratio",
                "avg_target_distance",
                "low_score_rate",
            ],
        )
        writer.writeheader()
        writer.writerows(metrics_rows)

    with winners_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "level",
                "weak_dimension",
                "winner_policy",
                "avg_score",
                "improvement",
                "unique_ratio",
                "avg_target_distance",
                "low_score_rate",
            ],
        )
        writer.writeheader()
        writer.writerows(winner_rows)

    print(f"Saved detailed metrics CSV: {metrics_csv}")
    print(f"Saved scenario winners CSV: {winners_csv}")


if __name__ == "__main__":
    main()
