"""프레임 한 장을 처리하는 전체 흐름을 묶는다.

gray → 분할(segmentation) → 추적(tracker) → 프레임별 측정 누적(measure) → 통과 시 분류·판정(classify)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration
from .classify import decide
from .logger import Record
from .measure import measure
from .segmentation import Segmenter, SegResult
from .tracker import Tracker, Track


@dataclass
class FrameOutput:
    seg: SegResult
    tracks: list                                 # (Track, Blob | None)
    records: list[tuple[Track, Record]]          # 이번 프레임에 기준선을 지난 부품들


class Pipeline:
    def __init__(self, calib: Calibration):
        self.cal = calib
        self.seg = Segmenter(calib)
        self.tracker = Tracker(px_per_mm=1.0 / calib.mm_per_px)

    def process(self, frame_idx: int, gray: np.ndarray) -> FrameOutput:
        seg = self.seg(gray)
        crossed, matched = self.tracker.update(seg.blobs)

        # 아직 기록 전인 트랙만 측정값을 쌓는다. 화면 끝에 걸려 잘린 덩어리는 측정에서 뺀다.
        for t, b in matched:
            if b is None or b.touches_border:
                continue
            if t.crossed and t not in crossed:
                continue
            smp = measure(gray, b, seg.belt_level, self.cal.mm_per_px, speed=t.last_dx)
            if smp is not None:
                t.samples.append(smp)

        records = []
        for t in crossed:
            typ, length, width, result, defect = decide(t.samples)
            records.append((t, Record(frame_idx, typ, length, width, result, defect)))
        return FrameOutput(seg, matched, records)
