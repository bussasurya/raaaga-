from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

# Fixed Sanskrit phoneme inventory (ASCII-friendly labels).
# Distinguishes long vowels and aspirated consonants explicitly.
PHONEME_TOKENS: List[str] = [
    "<pad>",
    "<unk>",
    # Vowels
    "a",
    "aa",
    "i",
    "ii",
    "u",
    "uu",
    "rv",   # vocalic r
    "rrv",  # long vocalic r
    "lv",   # vocalic l
    "e",
    "ai",
    "o",
    "au",
    # Consonants
    "k",
    "kh",
    "g",
    "gh",
    "ng",
    "c",
    "ch",
    "j",
    "jh",
    "ny",
    "tt",
    "tth",
    "dd",
    "ddh",
    "nn",
    "t",
    "th",
    "d",
    "dh",
    "n",
    "p",
    "ph",
    "b",
    "bh",
    "m",
    "y",
    "r",
    "l",
    "v",
    "sh",
    "ss",
    "s",
    "h",
    # Markers
    "am",  # anusvara
    "ah",  # visarga
]

DEV_VOWEL_INDEP: Dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu",
    "ऋ": "rv", "ॠ": "rrv", "ऌ": "lv", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}

DEV_MATRA: Dict[str, str] = {
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu", "ृ": "rv", "ॄ": "rrv",
    "ॢ": "lv", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}

DEV_CONS: Dict[str, str] = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "tt", "ठ": "tth", "ड": "dd", "ढ": "ddh", "ण": "nn",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "ss", "स": "s", "ह": "h",
}

IAST_TO_TOKEN: Dict[str, str] = {
    "ā": "aa", "ī": "ii", "ū": "uu", "ṛ": "rv", "ṝ": "rrv", "ḷ": "lv",
    "ṅ": "ng", "ñ": "ny", "ṭ": "tt", "ḍ": "dd", "ṇ": "nn", "ś": "sh", "ṣ": "ss",
    "ṁ": "am", "ṃ": "am", "ḥ": "ah",
    "ai": "ai", "au": "au",
    "kh": "kh", "gh": "gh", "ch": "ch", "jh": "jh", "ṭh": "tth", "ḍh": "ddh",
    "th": "th", "dh": "dh", "ph": "ph", "bh": "bh",
    "a": "a", "i": "i", "u": "u", "e": "e", "o": "o",
    "k": "k", "g": "g", "c": "c", "j": "j", "t": "t", "d": "d", "n": "n",
    "p": "p", "b": "b", "m": "m", "y": "y", "r": "r", "l": "l", "v": "v",
    "s": "s", "h": "h",
}

IAST_MATCH_ORDER = sorted(IAST_TO_TOKEN.keys(), key=len, reverse=True)
VIRAMA = "्"
ANUSVARA = "ं"
VISARGA = "ः"
CHANDRABINDU = "ँ"


@dataclass
class PhonemeVocab:
    tokens: Sequence[str]

    def __post_init__(self) -> None:
        self.id2token = list(self.tokens)
        self.token2id = {t: i for i, t in enumerate(self.id2token)}
        self.pad_token_id = self.token2id["<pad>"]
        self.unk_token_id = self.token2id["<unk>"]

    def encode(self, phonemes: Sequence[str]) -> List[int]:
        return [self.token2id.get(p, self.unk_token_id) for p in phonemes]

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> List[str]:
        out: List[str] = []
        for i in ids:
            token = self.id2token[int(i)] if 0 <= int(i) < len(self.id2token) else "<unk>"
            if skip_special and token in {"<pad>", "<unk>"}:
                continue
            out.append(token)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.id2token, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PhonemeVocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tokens=data)


def get_default_vocab() -> PhonemeVocab:
    return PhonemeVocab(tokens=PHONEME_TOKENS)


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).strip().lower()
    text = text.replace("|", " ").replace("।", " ").replace("॥", " ")
    text = text.replace("'", " ").replace("ऽ", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def _is_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _devanagari_to_phonemes(text: str) -> List[str]:
    text = _normalize_text(text)
    out: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]

        if ch.isspace():
            i += 1
            continue

        if ch in DEV_VOWEL_INDEP:
            out.append(DEV_VOWEL_INDEP[ch])
            i += 1
            continue

        if ch in DEV_CONS:
            cons = DEV_CONS[ch]
            next_ch = text[i + 1] if i + 1 < len(text) else None

            if next_ch == VIRAMA:
                out.append(cons)
                i += 2
                continue
            if next_ch in DEV_MATRA:
                out.extend([cons, DEV_MATRA[next_ch]])
                i += 2
                continue

            out.extend([cons, "a"])
            i += 1
            continue

        if ch in {ANUSVARA, CHANDRABINDU}:
            out.append("am")
            i += 1
            continue

        if ch == VISARGA:
            out.append("ah")
            i += 1
            continue

        i += 1

    return out


def _iast_to_phonemes(text: str) -> List[str]:
    text = _normalize_text(text)
    out: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
            continue

        matched = False
        for token in IAST_MATCH_ORDER:
            if text.startswith(token, i):
                out.append(IAST_TO_TOKEN[token])
                i += len(token)
                matched = True
                break

        if not matched:
            i += 1

    return out


def text_to_phonemes(text: str) -> List[str]:
    if _is_devanagari(text):
        return _devanagari_to_phonemes(text)
    return _iast_to_phonemes(text)


def phoneme_string(text: str) -> str:
    return " ".join(text_to_phonemes(text))


VOWEL_LENGTH_PAIRS = {
    ("a", "aa"), ("i", "ii"), ("u", "uu"), ("rv", "rrv"),
}

ASPIRATION_PAIRS = {
    ("k", "kh"), ("g", "gh"), ("c", "ch"), ("j", "jh"),
    ("tt", "tth"), ("dd", "ddh"), ("t", "th"), ("d", "dh"),
    ("p", "ph"), ("b", "bh"),
}


def is_vowel_length_error(expected: str, predicted: str) -> bool:
    pair = (expected, predicted)
    rev = (predicted, expected)
    return pair in VOWEL_LENGTH_PAIRS or rev in VOWEL_LENGTH_PAIRS


def is_aspiration_error(expected: str, predicted: str) -> bool:
    pair = (expected, predicted)
    rev = (predicted, expected)
    return pair in ASPIRATION_PAIRS or rev in ASPIRATION_PAIRS
