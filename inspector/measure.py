"""프레임별 치수·모양 지표 측정.

정밀도 포인트
- 이진화 기준이 치수를 좌우한다(1px ≈ 0.25mm). 그래서 측정할 때는 덩어리마다
  "부품 밝기와 벨트 밝기의 가운데(50% 지점)"로 경계를 다시 잡는다.
  검출용 Otsu 기준은 프레임 전체 분포로 정해져 경계가 안쪽/바깥쪽으로 치우칠 수 있다.
- 모션 블러는 x 방향으로 밝기를 번지게 하지만, 번짐 폭보다 넓은 물체라면
  50% 지점의 위치는 원래 경계 그대로다(대칭 번짐). 그래서 50% 경계는 블러에 덜 민감하다.
  그래도 빠를 때는 모서리가 둥글어지고 좁은 방향 치수가 흔들리므로, 트랙의 여러 프레임 중
  느린 프레임을 골라 중간값을 쓴다(classify.py).
- 윤곽점은 경계 픽셀의 "중심"이라 실제 경계보다 반 픽셀 안쪽에 있다. 마커 지름도 같은
  방식(+1px)으로 재므로 부품 치수에도 +1px 을 더해 기준을 맞춘다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C
from .segmentation import Blob


@dataclass
class Sample:
    """트랙 하나의 한 프레임 측정값 (길이는 mm)."""

    speed: float          # 이번 프레임 x 이동량(px/프레임). 블러 정도의 대리 지표
    d_enclose: float      # minEnclosingCircle 지름
    d_ellipse_x: float    # 맞춘 타원의 축 (x에 가까운 축)
    d_ellipse_y: float
    width_x: float        # x 방향 폭 (bbox)
    height_y: float       # y 방향 높이 (bbox) — 블러가 없는 방향
    rect_long: float      # minAreaRect 긴 변
    rect_short: float     # minAreaRect 짧은 변
    area: float           # 바깥 윤곽 면적(mm², 구멍 포함)
    circularity: float    # 4πA/P²
    rect_fill: float      # A / minAreaRect 넓이
    solidity: float       # A / 볼록 껍질 넓이
    hole_d: float         # 가장 큰 구멍의 등가 지름(mm), 없으면 0
    hole_offset: float    # 구멍 중심과 부품 중심 거리(mm)
    split: bool


def measure(gray: np.ndarray, blob: Blob, belt_level: float, mm_per_px: float,
            speed: float) -> Sample | None:
    """덩어리 하나를 50% 경계로 다시 잡아 치수와 모양 지표를 잰다."""
    x, y, w, h = blob.bbox
    H, W = gray.shape
    pad = C.MEASURE_PAD_PX
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    crop = gray[y0:y1, x0:x1]

    # 검출 마스크를 crop 좌표로 옮긴다. ([y, x] 인덱싱 주의)
    det = np.zeros(crop.shape, np.uint8)
    det[y - y0:y - y0 + h, x - x0:x - x0 + w] = blob.mask

    # 부품 밝기: 경계 번짐을 피해 안쪽으로 깎은 영역의 중간값
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * C.MEASURE_INNER_PX + 1,) * 2)
    inner = cv2.erode(det, k)
    if cv2.countNonZero(inner) < 20:
        return None
    part_level = float(np.median(crop[inner > 0]))
    t_mid = (part_level + belt_level) / 2.0

    # 탐색 범위: 검출 마스크(구멍 채움)를 조금 넓힌 영역. 이웃 부품이 섞이지 않게 한다.
    # 맞닿아서 나눈 부품은 이웃과 붙어 있으므로 넓히지 않고 검출 마스크 안에서만 잰다.
    filled = det.copy()
    cs, _ = cv2.findContours(det, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, cs, -1, 255, -1)
    region = filled if blob.split else cv2.dilate(filled, k)
    bw = ((crop > t_mid) & (region > 0)).astype(np.uint8) * 255
    # 부품에 붙은 부스러기 제거: 부스러기보다 크고 가장 가는 부품(ROD 폭 10mm)보다 훨씬 작은 판으로 열기.
    # 사각형 모서리가 조금 둥글어지지만 면적 손실은 0.5% 안팎(치수 약 0.05mm)이다.
    ok_ = max(3, int(round(C.MEASURE_OPEN_MM / mm_per_px)) | 1)   # 홀수 크기
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok_, ok_)))

    cs, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return None
    hier = hier[0]
    outer = [i for i in range(len(cs)) if hier[i][3] == -1]
    oi = max(outer, key=lambda i: cv2.contourArea(cs[i]))
    c = cs[oi]
    a_px = cv2.contourArea(c)
    if a_px < 50:
        return None

    s = mm_per_px
    (_, _), r = cv2.minEnclosingCircle(c)
    (ecx, ecy), (ea, eb), eang = cv2.fitEllipse(c) if len(c) >= 5 else ((0, 0), (0, 0), 0)
    # fitEllipse 각도: 첫 번째 축(ea)이 x축에서 eang 만큼 돌아간 방향. x에 가까운 축을 고른다.
    ang = np.deg2rad(eang)
    if abs(np.cos(ang)) >= abs(np.sin(ang)):
        ex, ey = ea, eb
    else:
        ex, ey = eb, ea
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    bx, by, bw_, bh_ = cv2.boundingRect(c)
    per = cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))

    # 구멍: 바깥 윤곽의 자식 중 가장 큰 것
    hole_d, hole_off = 0.0, 0.0
    ch = hier[oi][2]
    best = 0.0
    m = cv2.moments(c)
    pcx, pcy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    while ch != -1:
        ha = cv2.contourArea(cs[ch])
        if ha > best:
            best = ha
            hm = cv2.moments(cs[ch])
            if hm["m00"] > 0:
                hole_off = float(np.hypot(hm["m10"] / hm["m00"] - pcx, hm["m01"] / hm["m00"] - pcy)) * s
            # 구멍 윤곽은 부품 쪽 픽셀 중심을 지나므로 실제 구멍보다 반 픽셀 작다 → +1px
            hole_d = (2.0 * np.sqrt(ha / np.pi) + 1.0) * s
        ch = hier[ch][0]

    return Sample(
        speed=speed,
        d_enclose=(2 * r + 1) * s,
        d_ellipse_x=(ex + 1) * s,
        d_ellipse_y=(ey + 1) * s,
        width_x=bw_ * s,                    # boundingRect 폭은 픽셀 개수라 이미 경계 포함
        height_y=bh_ * s,
        rect_long=(max(rw, rh) + 1) * s,
        rect_short=(min(rw, rh) + 1) * s,
        area=a_px * s * s,
        circularity=float(4 * np.pi * a_px / (per * per)) if per > 0 else 0.0,
        rect_fill=float(a_px / (rw * rh)) if rw * rh > 0 else 0.0,
        solidity=float(a_px / hull) if hull > 0 else 0.0,
        hole_d=hole_d,
        hole_offset=hole_off,
        split=blob.split,
    )
