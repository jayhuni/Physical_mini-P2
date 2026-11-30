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
        self.single_max_area_px = C.SPLIT_AREA_MM2 * px_per_mm2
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
        """이진 마스크에서 바깥 윤곽과 구멍을 묶어 Blob 목록을 만든다. 맞닿은 덩어리는 나눈다."""
        # RETR_CCOMP: 2단계 계층. 바깥 윤곽의 자식이 곧 구멍이다.
        contours, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            return []
        hier = hier[0]
        H, W = bw.shape
        out: list[Blob] = []
        for i, c in enumerate(contours):
            if hier[i][3] != -1:           # 부모가 있으면 구멍이므로 건너뛴다
                continue
            if cv2.contourArea(c) < self.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(c)
            # bbox 크기의 마스크 두 장: filled(구멍까지 채움), mask(구멍은 0)
            filled = np.zeros((h, w), np.uint8)
            cv2.drawContours(filled, [c - (x, y)], -1, 255, -1)
            mask = filled.copy()
            ch = hier[i][2]                # 첫 자식(구멍)
            while ch != -1:
                cv2.drawContours(mask, [contours[ch] - (x, y)], -1, 0, -1)
                ch = hier[ch][0]           # 다음 형제
            parts = split_touching(filled, c, self.single_max_area_px)
            for pm in parts:
                sub = cv2.bitwise_and(mask, pm)   # 나눈 뒤 원래 마스크와 AND → 구멍 정보 복원
                b = _blob_from_mask(sub, x, y, y_off, W, H, split=len(parts) > 1)
                if b is not None and b.area >= self.min_area_px:
                    out.append(b)
        return out


def split_touching(filled: np.ndarray, contour: np.ndarray, single_max_area_px: float) -> list[np.ndarray]:
    """맞닿은 부품 덩어리를 부품별 마스크로 나눈다. 나눌 필요가 없으면 [filled] 를 돌려준다.

    - 분리 시도 조건: 면적이 단일 부품 최대보다 크거나, 꽉 찬 정도(solidity)가 낮다.
    - 덩어리 하나만 칠한 마스크(구멍은 채움)에서 거리 변환 → 그 덩어리 최댓값의 일정 비율로 코어.
      사진 전체가 아니라 덩어리 단위 최댓값을 쓰므로 크기가 다른 부품이 붙어도 작은 쪽 코어가 살아남는다.
    - 코어가 2개 이상이면 코어를 씨앗으로 라벨을 확장해 경계를 나눈다.
    """
    area = cv2.contourArea(contour)
    hull = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull if hull > 0 else 1.0
    if area <= single_max_area_px and solidity >= C.SPLIT_SOLIDITY:
        return [filled]

    # 테두리에서 거리를 재려면 bbox 밖에 0 여백이 있어야 한다.
    pad = 2
    fp = cv2.copyMakeBorder(filled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(fp, cv2.DIST_L2, 5)
    core = (dist > C.SPLIT_CORE_RATIO * dist.max()).astype(np.uint8)
    n, labels = cv2.connectedComponents(core)
    if n - 1 < 2:
        return [filled]

    # 코어를 씨앗으로 라벨 확장: 덩어리 안의 각 픽셀을 "가장 가까운 코어"에 붙인다.
    # (cv2.watershed 는 이웃 픽셀 색 차이로 물을 채우므로 거리 지형을 넣어도 경계가 엉뚱하게 잡혔다.
    #  두 부품이 맞닿은 목 부분은 양쪽 코어에서 거리가 같은 곳이라 이 방식으로 자연스럽게 갈린다.)
    dists = []
    for k in range(1, n):
        seed = np.where(labels == k, 0, 255).astype(np.uint8)
        dists.append(cv2.distanceTransform(seed, cv2.DIST_L2, 5))   # 코어 k 까지의 거리
    owner = np.argmin(np.stack(dists), axis=0)                       # 가장 가까운 코어 번호
    parts = []
    for k in range(n - 1):
        pm = np.where((owner == k) & (fp > 0), 255, 0).astype(np.uint8)
        parts.append(pm[pad:-pad, pad:-pad])
    return parts


def _blob_from_mask(mask: np.ndarray, x: int, y: int, y_off: int, W: int, H: int,
                    split: bool) -> Blob | None:
    """bbox 로컬 마스크(구멍은 0) 하나로 Blob 을 만든다."""
    cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return None
    hier = hier[0]
    outer = [k for k in range(len(cs)) if hier[k][3] == -1]
    k = max(outer, key=lambda k: cv2.contourArea(cs[k]))
    c = cs[k]
    holes = []
    ch = hier[k][2]
    while ch != -1:
        holes.append(cs[ch])
        ch = hier[ch][0]
    bx, by, bw, bh = cv2.boundingRect(c)
    sub = mask[by:by + bh, bx:bx + bw]
    m = cv2.moments(sub, binaryImage=True)
    if m["m00"] == 0:
        return None
    gx, gy = x + bx, y + by                    # ROI 기준 bbox 왼쪽 위
    touches = gx <= 0 or gy <= 0 or gx + bw >= W or gy + bh >= H
    off = np.array([x, y + y_off])
    return Blob(
        contour=c + off,
        holes=[hc + off for hc in holes],
        area=cv2.contourArea(c),
        cx=gx + m["m10"] / m["m00"],
        cy=gy + y_off + m["m01"] / m["m00"],
        bbox=(gx, gy + y_off, bw, bh),
        touches_border=touches,
        split=split,
        mask=sub.copy(),
    )
