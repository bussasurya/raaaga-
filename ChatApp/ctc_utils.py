from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def collapse_ctc_ids(frame_ids: Sequence[int], blank_id: int) -> List[int]:
    out: List[int] = []
    prev = None
    for x in frame_ids:
        if x == blank_id:
            prev = x
            continue
        if not x == prev:
            out.append(int(x))
        prev = x
    return out


def ctc_frame_segments(frame_ids: Sequence[int], blank_id: int, sec_per_frame: float) -> List[Dict[str, float | int]]:
    segments: List[Dict[str, float | int]] = []
    current_id = None
    start = 0

    for t, pid in enumerate(frame_ids):
        pid = int(pid)
        if current_id is None:
            current_id = pid
            start = t
            continue

        if pid == current_id:
            continue

        if current_id == blank_id:
            current_id = pid
            start = t
            continue

        segments.append(
            {
                "token_id": int(current_id),
                "start": start * sec_per_frame,
                "end": t * sec_per_frame,
            }
        )
        current_id = pid
        start = t

    if current_id is not None and not current_id == blank_id:
        segments.append(
            {
                "token_id": int(current_id),
                "start": start * sec_per_frame,
                "end": len(frame_ids) * sec_per_frame,
            }
        )

    merged: List[Dict[str, float | int]] = []
    for seg in segments:
        if merged and merged[-1]["token_id"] == seg["token_id"]:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(seg)
    return merged


def greedy_decode_logits(logits: np.ndarray, blank_id: int) -> List[int]:
    frame_ids = np.argmax(logits, axis=-1).tolist()
    return collapse_ctc_ids(frame_ids, blank_id)
