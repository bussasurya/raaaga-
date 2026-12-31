from __future__ import annotations

from dataclasses import dataclass
from typing import Any


LONG_VOWEL_MARKERS = set("आईऊॠॡएऐओऔाऀीूॄॣेैोौंःँ")


@dataclass
class LaghuGuruTextPredictor:
    available: bool = True
    error: str | None = None
    max_syllables: int = 128

    def predict_for_syllables(self, syllables: list[str]) -> dict[str, Any]:
        rows = []
        for syllable in syllables[: self.max_syllables]:
            is_guru = any(char in LONG_VOWEL_MARKERS for char in syllable) or syllable.endswith(("ं", "ः"))
            rows.append(
                {
                    "is_guru": is_guru,
                    "confidence": 0.7,
                    "label": "G" if is_guru else "L",
                    "hk_syllable": syllable,
                }
            )

        return {
            "available": True,
            "error": None,
            "rows": rows,
            "anushtup_pred": len(rows) == 32,
            "anushtup_confidence": 0.68 if len(rows) == 32 else 0.42,
            "input_syllable_count": len(syllables),
            "processed_syllable_count": len(rows),
            "max_syllables": self.max_syllables,
            "truncated": len(syllables) > self.max_syllables,
        }


def get_lg_text_predictor() -> LaghuGuruTextPredictor:
    return LaghuGuruTextPredictor()
