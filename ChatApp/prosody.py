from __future__ import annotations

import os
import tempfile
from typing import Dict, List, Sequence

# Numba caching must point to a writable location in some environments
# (e.g., managed Python/Conda installs), otherwise librosa import can fail.
_numba_cache_dir = os.environ.get("NUMBA_CACHE_DIR")
if not _numba_cache_dir:
    _numba_cache_dir = os.path.join(tempfile.gettempdir(), "numba_cache")
    os.environ["NUMBA_CACHE_DIR"] = _numba_cache_dir
os.makedirs(_numba_cache_dir, exist_ok=True)

import librosa
import numpy as np


def extract_global_prosody(waveform: np.ndarray, sr: int) -> Dict[str, float]:
    f0, _, _ = librosa.pyin(
        waveform.astype(np.float64),
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        frame_length=1024,
        hop_length=256,
    )
    rms = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=256)[0]

    voiced = f0[~np.isnan(f0)]
    return {
        "f0_mean": float(np.mean(voiced)) if voiced.size else 0.0,
        "f0_std": float(np.std(voiced)) if voiced.size else 0.0,
        "energy_mean": float(np.mean(rms)) if rms.size else 0.0,
        "energy_std": float(np.std(rms)) if rms.size else 0.0,
    }


def phoneme_level_prosody(
    waveform: np.ndarray,
    sr: int,
    phoneme_segments: Sequence[Dict[str, float | str]],
) -> List[Dict[str, float | str]]:
    hop = 256
    f0, _, _ = librosa.pyin(
        waveform.astype(np.float64),
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        frame_length=1024,
        hop_length=hop,
    )
    rms = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=hop)[0]

    out: List[Dict[str, float | str]] = []
    for seg in phoneme_segments:
        start = float(seg["start"])
        end = float(seg["end"])

        start_idx = max(0, int(start * sr / hop))
        end_idx = min(len(rms), max(start_idx + 1, int(end * sr / hop)))

        seg_f0 = f0[start_idx:end_idx]
        seg_rms = rms[start_idx:end_idx]
        voiced = seg_f0[~np.isnan(seg_f0)]

        out.append(
            {
                "phoneme": str(seg["phoneme"]),
                "start": start,
                "end": end,
                "duration": max(0.0, end - start),
                "pitch_mean": float(np.mean(voiced)) if voiced.size else 0.0,
                "energy_mean": float(np.mean(seg_rms)) if seg_rms.size else 0.0,
            }
        )

    return out


def compare_prosody(pred: Sequence[Dict[str, float | str]], ref: Sequence[Dict[str, float | str]]) -> Dict[str, float]:
    n = min(len(pred), len(ref))
    if n == 0:
        return {"pitch_diff": 0.0, "energy_diff": 0.0, "duration_diff": 0.0}

    pitch = []
    energy = []
    duration = []

    for i in range(n):
        pitch.append(abs(float(pred[i]["pitch_mean"]) - float(ref[i]["pitch_mean"])))
        energy.append(abs(float(pred[i]["energy_mean"]) - float(ref[i]["energy_mean"])))
        duration.append(abs(float(pred[i]["duration"]) - float(ref[i]["duration"])))

    return {
        "pitch_diff": float(np.mean(pitch)),
        "energy_diff": float(np.mean(energy)),
        "duration_diff": float(np.mean(duration)),
    }
