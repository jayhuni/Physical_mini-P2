"""화면 표시. 원본 프레임에는 그리지 않고 copy 위에 그린다.

cv2.putText 는 한글을 그리지 못하므로 화면 글자는 영문·숫자만 쓴다.
색(BGR): OK 초록, NG 빨강, 아직 판정 전 노랑, 기준선 빨강.
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from . import config as C
from .calibration import Calibration

GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
CYAN = (255, 200, 0)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TYPES = ("DISC", "WASHER", "BLOCK", "ROD")


class Display:
    def __init__(self, calib: Calibration):
        self.cal = calib
        self.debug = False
        self.type_count: Counter = Counter()
        self.result_count: Counter = Counter()
        self.labels: dict[int, tuple[str, tuple]] = {}   # track id → (표시 글자, 색)
        self._ms_avg = 0.0

    def toggle_debug(self) -> None:
        self.debug = not self.debug
        if not self.debug:
            cv2.destroyWindow("binary")

    def on_record(self, track, rec) -> None:
        """기록된 부품의 누적 개수와 화면 표시용 라벨을 갱신한다."""
        self.type_count[rec.type] += 1
        self.result_count[rec.result] += 1
        txt = f"{rec.type} {rec.length_mm:.1f}x{rec.width_mm:.1f}"
        if rec.result == "NG":
            txt += f" {rec.defect}"
        self.labels[track.id] = (txt, GREEN if rec.result == "OK" else RED)

    def show(self, frame: np.ndarray, frame_idx: int, res, proc_ms: float) -> None:
        """그린 화면을 창에 띄운다. d 키로 이진화 마스크 디버그 창을 함께 띄운다."""
        cv2.imshow("conveyor", self.render(frame, frame_idx, res, proc_ms))
        if self.debug:
            cv2.imshow("binary", res.seg.binary)

    def render(self, frame: np.ndarray, frame_idx: int, res, proc_ms: float) -> np.ndarray:
        """표시용 화면을 그려서 돌려준다(창에 띄우지 않음 → 캡처 도구에서도 재사용)."""
        view = frame.copy()                     # 원본 보호
        h, w = view.shape[:2]
        cal = self.cal
        # 벨트 ROI 경계, 마커, 기준선
        cv2.rectangle(view, (0, cal.belt_y1), (w - 1, cal.belt_y2 - 1), CYAN, 1)
        mc = (int(round(cal.marker_center[0])), int(round(cal.marker_center[1])))
        cv2.circle(view, mc, int(round(cal.marker_d_px / 2)), CYAN, 1)
        cv2.putText(view, f"{1 / cal.mm_per_px:.2f}px/mm", (mc[0] - 75, mc[1] + 4),
                    FONT, 0.4, CYAN, 1, cv2.LINE_AA)
        cv2.line(view, (C.LINE_X, 0), (C.LINE_X, h - 1), RED, 1)

        # 트랙: 윤곽, ID, 판정 라벨
        for t, b in res.tracks:
            if b is None:
                continue
            txt, color = self.labels.get(t.id, (None, YELLOW))
            cv2.drawContours(view, [b.contour] + b.holes, -1, color, 1)
            x, y, bw, bh = b.bbox
            cv2.putText(view, f"#{t.id}", (x, y - 4), FONT, 0.4, color, 1, cv2.LINE_AA)
            if txt:
                cv2.putText(view, txt, (x, y + bh + 12), FONT, 0.4, color, 1, cv2.LINE_AA)

        # 누적 개수와 상태 (왼쪽 위 회색 영역)
        self._ms_avg = 0.9 * self._ms_avg + 0.1 * proc_ms if self._ms_avg else proc_ms
        y = 14
        line = "  ".join(f"{k}:{self.type_count[k]}" for k in TYPES)
        cv2.putText(view, line, (6, y), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
        y += 16
        cv2.putText(view, f"OK:{self.result_count['OK']}", (6, y), FONT, 0.45, GREEN, 1, cv2.LINE_AA)
        cv2.putText(view, f"NG:{self.result_count['NG']}", (70, y), FONT, 0.45, RED, 1, cv2.LINE_AA)
        y += 16
        st = "EMPTY" if res.seg.empty else f"thr {res.seg.threshold:.0f}"
        cv2.putText(view, f"frame {frame_idx}  {st}  {self._ms_avg:.1f}ms", (6, y),
                    FONT, 0.4, WHITE, 1, cv2.LINE_AA)
        return view
