from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class AlignmentStep:
    expected: str | None
    predicted: str | None
    operation: str  # correct | substitution | insertion | deletion
    ref_index: int | None
    hyp_index: int | None


def align_phonemes(reference: Sequence[str], hypothesis: Sequence[str]) -> List[AlignmentStep]:
    n = len(reference)
    m = len(hypothesis)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt: List[List[Tuple[int, int, str] | None]] = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = (i - 1, 0, "deletion")
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = (0, j - 1, "insertion")

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            candidates = [
                (dp[i - 1][j] + 1, (i - 1, j, "deletion")),
                (dp[i][j - 1] + 1, (i, j - 1, "insertion")),
                (
                    dp[i - 1][j - 1] + sub_cost,
                    (i - 1, j - 1, "correct" if sub_cost == 0 else "substitution"),
                ),
            ]
            best = min(candidates, key=lambda x: x[0])
            dp[i][j] = best[0]
            bt[i][j] = best[1]

    i, j = n, m
    steps: List[AlignmentStep] = []
    while i > 0 or j > 0:
        prev = bt[i][j]
        if prev is None:
            break
        pi, pj, op = prev

        expected = reference[i - 1] if op in {"correct", "substitution", "deletion"} and i > 0 else None
        predicted = hypothesis[j - 1] if op in {"correct", "substitution", "insertion"} and j > 0 else None
        ref_idx = i - 1 if expected is not None else None
        hyp_idx = j - 1 if predicted is not None else None

        steps.append(
            AlignmentStep(
                expected=expected,
                predicted=predicted,
                operation=op,
                ref_index=ref_idx,
                hyp_index=hyp_idx,
            )
        )
        i, j = pi, pj

    steps.reverse()
    return steps


def summarize_alignment(alignment: Sequence[AlignmentStep]) -> Dict[str, int]:
    summary = {"correct": 0, "substitution": 0, "deletion": 0, "insertion": 0}
    for step in alignment:
        summary[step.operation] += 1
    return summary
