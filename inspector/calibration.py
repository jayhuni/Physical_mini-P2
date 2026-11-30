"""시작 시 보정: 벨트 영역 자동 검출, 기준 마커로 mm_per_px 계산.

숫자로 된 좌표나 px/mm 비율은 쓰지 않는다. 모두 영상에서 측정한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C


@dataclass
class Calibration:
    belt_y1: int            # 벨트 ROI 위쪽 행(포함)
    belt_y2: int            # 벨트 ROI 아래쪽 행(제외) → gray[belt_y1:belt_y2]
    mm_per_px: float
    marker_center: tuple[float, float]
    marker_d_px: float
    marker_level: float     # 정상 조명일 때 마커 밝기(중간값). 조명 게인 참고용


def find_belt_band(grays: list[np.ndarray]) -> tuple[int, int]:
    """여러 프레임의 행별 밝기 프로파일에서 가장 긴 '어두운 띠'를 벨트로 본다.

    프로파일은 "벨트(약 40)" 무리와 "벨트 밖 회색·레일(약 100~140)" 무리로 나뉜다.
    두 무리의 가운데(실측 약 85)를 기준으로 삼아 조명 수준이 바뀌어도 기준이 함께 움직이게 한다.
    (값 400개짜리 1열 데이터에서 OpenCV Otsu 는 벨트 무리 안쪽(38~40)을 골라 실패했다.)
    """
    stack = np.stack(grays)
    # 행마다 "어두운 쪽 분위수"를 쓴다. 밝은 부품이 한 행에 여러 개 늘어서 행의 절반 이상을
    # 덮어도(앞부분을 자른 영상에서 실제로 발생), 벨트가 조금이라도 보이면 그 행은 어둡게 잡힌다.
    # 시간 방향으로는 중간값을 써서 조명이 어두워진 프레임 몇 장에 흔들리지 않게 한다.
    per_frame = np.percentile(stack, C.BELT_ROW_PERCENTILE, axis=2)   # (프레임, 행)
    prof = np.median(per_frame, axis=0)                               # 길이 = 영상 높이
    # 어두움 기준 = 프로파일 하위 10%(벨트)와 상위 10%(벨트 밖·레일) 밝기의 가운데.
    # 벨트가 화면 높이의 30% 이상이고 벨트 밖도 10% 이상이므로 두 분위수가 각 무리를 대표한다.
    thr = (np.percentile(prof, 10) + np.percentile(prof, 90)) / 2.0
    dark = prof < thr
    best = (0, 0)
    start = None
    for y, d in enumerate(list(dark) + [False]):
        if d and start is None:
            start = y
        elif not d and start is not None:
            if y - start > best[1] - best[0]:
                best = (start, y)
            start = None
    y1, y2 = best
    if y2 - y1 < C.BELT_MIN_HEIGHT_RATIO * len(prof):
        raise RuntimeError(f"벨트 영역을 찾지 못했습니다 (가장 긴 어두운 띠 {y1}~{y2}).")
    # 레일 경계의 번짐을 피하려고 안쪽으로 조금 줄인다.
    return y1 + C.BELT_EDGE_MARGIN_PX, y2 - C.BELT_EDGE_MARGIN_PX


def _measure_marker(gray: np.ndarray, belt: tuple[int, int]):
    """벨트 밖 영역에서 가장 원형에 가까운 밝은 덩어리를 찾아 (중심, 지름, 원형도, 밝기)를 돌려준다."""
    h = gray.shape[0]
    # 벨트 밖 = 벨트 위쪽 + 아래쪽. 레일(밝은 띠)이 섞이지 않게 여유를 둔다.
    outside = np.zeros_like(gray)
    m = C.MARKER_RAIL_MARGIN_PX
    outside[: max(0, belt[0] - m)] = 255
    outside[min(h, belt[1] + m):] = 255
    # 영역 안 픽셀만으로 Otsu 기준을 잡는다 → 조명이 어두워도 기준이 따라간다.
    vals = gray[outside > 0].reshape(-1, 1)
    t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = ((gray > t) & (outside > 0)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best_c, best_circ = None, 0.0
    for c in contours:
        a = cv2.contourArea(c)
        if a < C.MARKER_MIN_AREA_PX:
            continue
        p = cv2.arcLength(c, True)
        circ = 4 * np.pi * a / (p * p) if p > 0 else 0
        # 연습 영상의 마커는 화면 위 테두리에 1~2px 잘려 있어 원형도가 약간 낮아진다(실측 약 0.89).
        if circ >= C.MARKER_MIN_CIRCULARITY and circ > best_circ:
            best_c, best_circ = c, circ
    if best_c is None:
        return None

    # 경계를 "마커 밝기와 주변 밝기의 가운데(50% 지점)"에서 다시 잡는다.
    # Otsu 기준은 영역 전체 분포로 정해져 경계 위치가 1px 정도 치우칠 수 있고,
    # 1px 차이가 지름 80px에서 1.25%(부품 25mm 기준 약 0.3mm) 오차가 된다.
    inner = np.zeros_like(gray)
    cv2.drawContours(inner, [best_c], -1, 255, -1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * C.MARKER_RING_PX + 1,) * 2)
    core = cv2.erode(inner, k)                       # 마커 안쪽(경계 번짐 제외)
    ring = cv2.subtract(cv2.dilate(inner, k, iterations=2), cv2.dilate(inner, k))  # 바깥 고리
    ring &= outside
    level = float(np.median(gray[core > 0]))
    bg = float(np.median(gray[ring > 0]))
    t_mid = (level + bg) / 2.0
    region = cv2.dilate(inner, k, iterations=2) & outside
    bw2 = ((gray > t_mid) & (region > 0)).astype(np.uint8) * 255
    cs2, _ = cv2.findContours(bw2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs2:
        return None
    c2 = max(cs2, key=cv2.contourArea)

    # 화면 테두리에 닿은 윤곽점은 잘린 경계라서 원 맞춤에서 뺀다.
    pts = c2.reshape(-1, 2)
    H, W = gray.shape
    keep = (pts[:, 0] > 0) & (pts[:, 0] < W - 1) & (pts[:, 1] > 0) & (pts[:, 1] < H - 1)
    pts = pts[keep].astype(np.float32)
    if len(pts) < 20:
        return None
    (cx, cy), (ax1, ax2), _ = cv2.fitEllipse(pts)
    # 윤곽점은 경계 픽셀의 중심이라 실제 경계보다 반 픽셀 안쪽에 있다 → 지름 +1px 보정.
    d = (ax1 + ax2) / 2.0 + 1.0
    return (cx, cy), d, best_circ, level


def calibrate(grays: list[np.ndarray]) -> Calibration:
    """앞쪽 프레임들로 벨트 영역과 mm_per_px 를 구한다."""
    y1, y2 = find_belt_band(grays)
    found = [r for r in (_measure_marker(g, (y1, y2)) for g in grays) if r is not None]
    if not found:
        raise RuntimeError("기준 마커(벨트 밖의 흰 원)를 찾지 못했습니다. 영상을 확인하세요.")
    levels = np.array([r[3] for r in found])
    # 조명이 정상인 프레임만 쓴다: 마커 밝기가 최고 수준의 일정 비율 이상인 프레임.
    good = [r for r in found if r[3] >= C.MARKER_GOOD_LIGHT_RATIO * np.percentile(levels, 90)]
    d = float(np.median([r[1] for r in good]))
    cx = float(np.median([r[0][0] for r in good]))
    cy = float(np.median([r[0][1] for r in good]))
    return Calibration(y1, y2, C.MARKER_MM / d, (cx, cy), d, float(np.median([r[3] for r in good])))
