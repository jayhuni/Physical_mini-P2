"""조명 적응 이진화와 덩어리 추출.

흐름: 벨트 ROI → 가우시안 블러 → Otsu(매 프레임) → 물체 없음 판단 → 열기→닫기 → 윤곽선
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C
from .calibration import Calibration


def otsu_gap(gray: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Otsu 기준과 두 무리(어두운 쪽/밝은 쪽) 평균의 차이를 돌려준다.

    차이(gap)가 작으면 "두 무리"가 실제로는 한 무리(빈 벨트 + 잡음)라는 뜻이다.
    mask 가 주어지면 그 픽셀만 사용한다.
    """
    vals = gray[mask > 0] if mask is not None else gray.ravel()
    if vals.size == 0:
        return 255.0, 0.0
    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist)                     # 기준 이하 픽셀 수
    s0 = np.cumsum(hist * levels)            # 기준 이하 밝기 합
    w1 = total - w0
    s1 = s0[-1] - s0
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = s0 / w0
        m1 = s1 / w1
        between = w0 * w1 * (m0 - m1) ** 2   # 무리 간 분산 (Otsu가 최대화하는 값)
    between = np.nan_to_num(between)
    t = int(np.argmax(between))
    gap = float(m1[t] - m0[t]) if w0[t] > 0 and w1[t] > 0 else 0.0
    return float(t), gap


@dataclass
class Blob:
    """한 프레임에서 찾은 부품 후보 하나. 좌표는 모두 전체 프레임 기준 (x, y)."""

    contour: np.ndarray                 # 바깥 윤곽 (전체 프레임 좌표)
    holes: list[np.ndarray]             # 안쪽 윤곽(구멍)들
    area: float                         # 바깥 윤곽 면적(px²), 구멍 포함
    cx: float                           # 중심 x (모멘트)
    cy: float                           # 중심 y
    bbox: tuple[int, int, int, int]     # x, y, w, h
    touches_border: bool                # 화면 좌우 끝이나 벨트 ROI 끝에 닿았는가
    split: bool = False                 # 맞닿은 덩어리를 나눠서 얻은 것인가
    mask: np.ndarray | None = field(default=None, repr=False)  # bbox 크기의 부품 마스크(구멍 포함)


@dataclass
class SegResult:
    blobs: list[Blob]
    threshold: float          # 이번 프레임 이진화 기준
    gap: float                # Otsu 두 무리 평균 차이
    belt_level: float         # 벨트 밝기 중간값
    empty: bool               # 물체 없음으로 판단했는가
    binary: np.ndarray        # 디버그용 이진 마스크 (벨트 ROI 크기)


class Segmenter:
    def __init__(self, calib: Calibration):
        self.cal = calib
        px_per_mm2 = (1.0 / calib.mm_per_px) ** 2
        self.min_area_px = C.MIN_BLOB_AREA_MM2 * px_per_mm2
        k = C.MORPH_KERNEL_PX
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def __call__(self, gray: np.ndarray) -> SegResult:
        y1, y2 = self.cal.belt_y1, self.cal.belt_y2
        roi = gray[y1:y2]                              # [y, x] 인덱싱: 벨트 행만 자른다
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        t_otsu, gap = otsu_gap(blur)
        belt_level = float(np.median(blur))
        if gap < C.MIN_GAP:
            # 빈 벨트: Otsu가 잡음끼리 억지로 두 무리를 나눈 경우다.
            return SegResult([], t_otsu, gap, belt_level, True, np.zeros_like(roi))
        # 기준 하한: 벨트 밝기 + 두 무리 차이의 일정 비율. 부품이 아주 조금만 보일 때
        # Otsu 기준이 벨트 쪽으로 내려가 잡음이 섞이는 것을 막는다.
        t = max(t_otsu, belt_level + C.THRESH_FLOOR_RATIO * gap)
        bw = (blur > t).astype(np.uint8) * 255
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, self.kernel)   # 작은 반사점·부스러기 제거
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, self.kernel)  # 경계의 작은 틈 메우기

        blobs = self._extract(bw, y1)
        return SegResult(blobs, t, gap, belt_level, False, bw)

    def _extract(self, bw: np.ndarray, y_off: int) -> list[Blob]:
        """이진 마스크에서 바깥 윤곽과 구멍을 묶어 Blob 목록을 만든다."""
        # RETR_CCOMP: 2단계 계층. 바깥 윤곽의 자식이 곧 구멍이다.
        contours, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            return []
        hier = hier[0]
        H, W = bw.shape
        out = []
        for i, c in enumerate(contours):
            if hier[i][3] != -1:           # 부모가 있으면 구멍이므로 건너뛴다
                continue
            area = cv2.contourArea(c)
            if area < self.min_area_px:
                continue
            holes = []
            ch = hier[i][2]                # 첫 자식
            while ch != -1:
                holes.append(contours[ch])
                ch = hier[ch][0]           # 다음 형제
            x, y, w, h = cv2.boundingRect(c)
            touches = x <= 0 or y <= 0 or x + w >= W or y + h >= H
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [c - (x, y)], -1, 255, -1)
            for hc in holes:
                cv2.drawContours(mask, [hc - (x, y)], -1, 0, -1)
            m = cv2.moments(mask, binaryImage=True)
            cx = x + m["m10"] / m["m00"]
            cy = y + m["m01"] / m["m00"]
            off = np.array([0, y_off])
            out.append(Blob(
                contour=c + off,
                holes=[hc + off for hc in holes],
                area=area,
                cx=cx, cy=cy + y_off,
                bbox=(x, y + y_off, w, h),
                touches_border=touches,
                mask=mask,
            ))
        return out
