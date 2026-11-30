"""프레임 한 장을 처리하는 전체 흐름을 묶는다.

gray → 분할(segmentation) → 추적(tracker) → 프레임별 측정 누적(measure) → 통과 시 분류·판정(classify)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration
from .logger import Record
from .segmentation import Segmenter, SegResult
from .tracker import Tracker, Track


@dataclass
class FrameOutput:
    seg: SegResult
    tracks: list            # (Track, Blob | None)
    records: list[tuple[Track, Record]]


class Pipeline:
    def __init__(self, calib: Calibration):
        self.cal = calib
        self.seg = Segmenter(calib)
        self.tracker = Tracker(px_per_mm=1.0 / calib.mm_per_px)

    def process(self, frame_idx: int, gray: np.ndarray) -> FrameOutput:
        seg = self.seg(gray)
        crossed, matched = self.tracker.update(seg.blobs)
        records = []
        for t in crossed:
            records.append((t, Record(frame_idx, "UNKNOWN", 0.0, 0.0, "OK", "NONE")))
        return FrameOutput(seg, matched, records)
