"""조명 적응 이진화와 덩어리 추출."""
from __future__ import annotations

import cv2
import numpy as np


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
