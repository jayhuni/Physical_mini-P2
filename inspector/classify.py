"""종류 분류와 OK/NG·불량 판정, 최종 치수 결정.

트랙이 기준선을 지나기 전까지 모은 프레임별 측정값(Sample) 중 "느린 절반"(블러가 적은 프레임)의
중간값으로 판단한다. 한 프레임의 잡음·블러에 휘둘리지 않게 하려는 것이다(노트 13-4 베스트 프레임).

판단 순서 — 크기를 먼저, 모양을 나중에 본다(깨진 원판을 사각형으로 오판하지 않도록).
1) 가로세로비(minAreaRect 긴 변/짧은 변) > ROD_ASPECT → ROD. 길이 > 42mm 이면 OVERSIZE.
2) 그 밖에는 크기(minAreaRect 긴 변)로 나눈다: BLOCK < 22.5mm ≤ DISC < 27.5mm ≤ WASHER.
   구멍 유무로 종류를 정하지 않는다(NO_HOLE WASHER 는 지름 30이라 WASHER 로 분류된다).
3) WASHER: 중심 근처에 충분히 큰 구멍이 없으면 NO_HOLE.
   DISC·BLOCK: solidity 가 낮거나 면적이 규격보다 많이 작으면 BROKEN.
"""
from __future__ import annotations

import math

import numpy as np

from . import config as C
from .measure import Sample


def rect_sides_by_area(long_: float, short_: float, area: float) -> tuple[float, float]:
    """minAreaRect 변 길이에서 경계 잡음으로 생긴 일정한 과대값 δ를 빼서 면적과 맞춘다.

    (long - δ)(short - δ) = area 를 δ에 대해 푼다(2차 방정식의 작은 근).
    실측: minAreaRect 변은 길이와 상관없이 약 +0.4~0.5mm 크게 나오고(BLOCK·ROD 공통),
    50% 경계 면적은 편향이 거의 없다. 그래서 변의 "비율"이 아니라 "덧셈 오차"를 보정한다.
    """
    s = long_ + short_
    disc = s * s - 4.0 * (long_ * short_ - area)
    if disc < 0:
        return long_, short_
    delta = (s - math.sqrt(disc)) / 2.0
    return long_ - delta, short_ - delta


def _robust(samples: list[Sample]) -> dict[str, float]:
    """느린 절반 프레임의 특징 중간값."""
    sp = np.array([s.speed for s in samples])
    sel = [s for s in samples if s.speed <= np.median(sp)] or samples
    keys = [k for k in Sample.__dataclass_fields__ if k != "split"]
    return {k: float(np.median([getattr(s, k) for s in sel])) for k in keys}


def decide(samples: list[Sample]) -> tuple[str, float, float, str, str]:
    """(type, length_mm, width_mm, result, defect) 를 돌려준다."""
    if not samples:
        # 측정값을 하나도 못 모은 경우(예: 화면 끝에 걸린 채로만 보임). 개수는 세되 판정은 보수적으로.
        return "DISC", C.DISC_D_MM, C.DISC_D_MM, "OK", "NONE"
    f = _robust(samples)
    long_, short_ = f["rect_long"], max(f["rect_short"], 1e-6)
    area = f["area"]
    # 면적 기반 등가 치수: 50% 경계 윤곽 면적은 경계 잡음에 가장 덜 흔들린다
    # (연습 영상 실측 평균 오차 ≤ 0.14mm, minAreaRect 변 길이는 사각형에서 약 +0.5mm 과대).
    d_area = 2.0 * math.sqrt(area / math.pi)

    if long_ / short_ > C.ROD_ASPECT:
        length, width = rect_sides_by_area(long_, short_, area)
        if length > C.ROD_OVERSIZE_MM:
            return "ROD", length, width, "NG", "OVERSIZE"
        return "ROD", length, width, "OK", "NONE"

    if long_ < C.BLOCK_DISC_SPLIT_MM:
        spec_area = C.BLOCK_MM ** 2
        broken = f["solidity"] < C.BLOCK_BROKEN_SOLIDITY or area / spec_area < C.BROKEN_AREA_RATIO
        if broken:
            # 깨진 BLOCK 은 면적이 줄었으므로 minAreaRect 변으로 원래 크기를 잰다.
            return "BLOCK", long_, short_, "NG", "BROKEN"
        length, width = rect_sides_by_area(long_, short_, area)
        return "BLOCK", length, width, "OK", "NONE"

    if long_ < C.DISC_WASHER_SPLIT_MM:
        spec_area = math.pi * (C.DISC_D_MM / 2) ** 2
        broken = f["solidity"] < C.DISC_BROKEN_SOLIDITY or area / spec_area < C.BROKEN_AREA_RATIO
        if broken:
            # 깨진 원판은 면적이 줄었으므로 외접원 지름(깨짐에 강함)을 쓴다.
            d = f["d_enclose"]
            return "DISC", d, d, "NG", "BROKEN"
        return "DISC", d_area, d_area, "OK", "NONE"

    has_hole = f["hole_d"] >= C.HOLE_MIN_RATIO * C.WASHER_HOLE_MM and f["hole_offset"] <= C.HOLE_MAX_OFFSET_MM
    if has_hole:
        return "WASHER", d_area, d_area, "OK", "NONE"
    return "WASHER", d_area, d_area, "NG", "NO_HOLE"
