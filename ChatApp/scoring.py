from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from alignment import AlignmentStep, align_phonemes
from phonemizer import is_aspiration_error, is_vowel_length_error


def phoneme_error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    alignment = align_phonemes(reference, hypothesis)
    errors = sum(1 for s in alignment if not s.operation == "correct")
    return errors / max(1, len(reference))


def phoneme_accuracy(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    alignment = align_phonemes(reference, hypothesis)
    correct = sum(1 for s in alignment if s.operation == "correct")
    return correct / max(1, len(reference))


def weighted_pronunciation_score(alignment: Sequence[AlignmentStep]) -> Tuple[float, Dict[str, float]]:
    total_weight = 0.0
    penalty = 0.0

    details = {
        "substitution_penalty": 0.0,
        "insertion_penalty": 0.0,
        "deletion_penalty": 0.0,
        "vowel_length_penalty": 0.0,
        "aspiration_penalty": 0.0,
    }

    for step in alignment:
        if step.operation == "correct":
            total_weight += 1.0
            continue

        total_weight += 1.0

        if step.operation == "substitution":
            current_penalty = 1.0
            if step.expected and step.predicted and is_vowel_length_error(step.expected, step.predicted):
                current_penalty = 1.5
                details["vowel_length_penalty"] += 1.5
            elif step.expected and step.predicted and is_aspiration_error(step.expected, step.predicted):
                current_penalty = 1.4
                details["aspiration_penalty"] += 1.4
            else:
                details["substitution_penalty"] += current_penalty
            penalty += current_penalty

        elif step.operation == "deletion":
            penalty += 1.2
            details["deletion_penalty"] += 1.2
        elif step.operation == "insertion":
            penalty += 0.8
            details["insertion_penalty"] += 0.8

    normalized_error = penalty / max(1.0, total_weight)
    score_0_100 = max(0.0, min(100.0, 100.0 * (1.0 - normalized_error)))
    return score_0_100, details


def classify_error(step: AlignmentStep) -> Dict[str, str]:
    if step.operation == "correct":
        return {"type": "correct", "severity": "none"}

    if step.operation == "insertion":
        return {"type": "insertion", "severity": "low"}
    if step.operation == "deletion":
        return {"type": "deletion", "severity": "medium"}

    expected = step.expected or ""
    predicted = step.predicted or ""

    if is_vowel_length_error(expected, predicted):
        return {"type": "substitution", "severity": "high"}
    if is_aspiration_error(expected, predicted):
        return {"type": "substitution", "severity": "high"}

    return {"type": "substitution", "severity": "medium"}


def build_error_list(alignment: Sequence[AlignmentStep]) -> List[Dict[str, str]]:
    errors: List[Dict[str, str]] = []
    for step in alignment:
        if step.operation == "correct":
            continue
        tag = classify_error(step)
        errors.append(
            {
                "expected": step.expected or "",
                "predicted": step.predicted or "",
                "type": tag["type"],
                "severity": tag["severity"],
            }
        )
    return errors
