"""중심 추적과 기준선 통과 판정.

핵심 규칙
- "상태"가 아니라 "변화"를 센다: 이전 위치 x < LINE_X 이고 이번 위치 x ≥ LINE_X 인 순간에만 기록.
- 한 번 기록한 트랙(crossed=True)은 절대 다시 기록하지 않는다.
  → 벨트가 멈추거나 중심이 기준선 근처에서 흔들려도 중복이 생기지 않는다.
- 검출이 잠깐 끊겨도(깜빡임·어두운 프레임) MAX_MISSED 프레임 동안 예측 위치로 트랙을 유지한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config as C
from .segmentation import Blob


@dataclass
class Track:
    id: int
    cx: float
    cy: float
    vx: float = 0.0                      # 최근 x 속도(px/프레임), 0 이상
    missed: int = 0                      # 연속으로 검출되지 않은 프레임 수
    crossed: bool = False                # 기준선을 이미 통과(기록)했는가
    born_x: float = 0.0                  # 처음 나타난 x
    age: int = 0                         # 검출된 프레임 수
    samples: list = field(default_factory=list)   # 프레임별 측정값 (measure.py 가 채움)
    last_blob: Blob | None = None
    last_dx: float = 0.0                 # 직전 프레임 대비 실제 이동량(블러 추정용)


class Tracker:
    def __init__(self, px_per_mm: float):
        self.tracks: list[Track] = []
        self._next = 1
        # 매칭 허용 거리는 mm 단위로 정해 두고 px로 바꾼다(해상도가 달라도 같은 의미).
        self.max_dy = C.MATCH_MAX_DY_MM * px_per_mm
        self.max_back = C.MATCH_MAX_BACK_MM * px_per_mm
        self.max_fwd = C.MATCH_MAX_FWD_MM * px_per_mm

    def update(self, blobs: list[Blob]) -> tuple[list[Track], list[tuple[Track, Blob | None]]]:
        """이번 프레임 검출로 트랙을 갱신한다.

        반환: (이번 프레임에 기준선을 통과한 트랙 목록, (트랙, 매칭된 blob) 쌍 목록)
        """
        # 1) 모든 (트랙, 덩어리) 쌍의 비용을 계산하고 허용 범위 밖은 버린다.
        cands = []
        for ti, t in enumerate(self.tracks):
            # 놓친 프레임만큼 앞으로 진행했다고 예측한다(멈췄다면 vx=0이라 제자리).
            steps = t.missed + 1
            px = t.cx + t.vx * steps
            for bi, b in enumerate(blobs):
                dx = b.cx - px
                dy = b.cy - t.cy
                fwd = self.max_fwd * steps
                if abs(dy) > self.max_dy or dx < -self.max_back or dx > fwd:
                    continue
                cands.append((abs(dx) + 2.0 * abs(dy), ti, bi))
        # 2) 비용이 작은 쌍부터 탐욕 매칭(트랙·덩어리 각각 한 번씩만).
        cands.sort()
        used_t, used_b = set(), set()
        pairs: dict[int, int] = {}
        for _, ti, bi in cands:
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            pairs[ti] = bi

        crossed_now: list[Track] = []
        matched: list[tuple[Track, Blob | None]] = []
        alive: list[Track] = []
        for ti, t in enumerate(self.tracks):
            if ti in pairs:
                b = blobs[pairs[ti]]
                prev_x = t.cx
                steps = t.missed + 1
                dx = (b.cx - prev_x) / steps
                # 속도는 지수 평균으로 부드럽게, 뒤로 가는 속도는 0으로 자른다.
                t.vx = max(0.0, (1 - C.VEL_ALPHA) * t.vx + C.VEL_ALPHA * dx)
                t.last_dx = dx
                t.cx, t.cy = b.cx, b.cy
                t.missed = 0
                t.age += 1
                t.last_blob = b
                # 왼→오 통과 순간 (이전 < 기준선 ≤ 지금)
                if not t.crossed and prev_x < C.LINE_X <= t.cx:
                    t.crossed = True
                    crossed_now.append(t)
                matched.append((t, b))
                alive.append(t)
            else:
                t.missed += 1
                t.last_blob = None
                if t.missed <= C.MAX_MISSED:
                    matched.append((t, None))
                    alive.append(t)
                # MAX_MISSED 를 넘으면 트랙을 버린다(화면 밖으로 나갔거나 사라짐).

        # 3) 매칭되지 않은 덩어리는 새 트랙.
        for bi, b in enumerate(blobs):
            if bi in used_b:
                continue
            t = Track(self._next, b.cx, b.cy, born_x=b.cx, age=1, last_blob=b)
            self._next += 1
            # 기준선 오른쪽에서 처음 나타난 트랙은 왼→오 통과가 아니므로 기록 대상이 아니다.
            if b.cx >= C.LINE_X:
                t.crossed = True
            alive.append(t)
            matched.append((t, b))
        self.tracks = alive
        # 같은 프레임에 여러 개가 통과하면 y가 작은 쪽부터 기록한다.
        crossed_now.sort(key=lambda t: t.cy)
        return crossed_now, matched
