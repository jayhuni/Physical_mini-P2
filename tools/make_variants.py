"""견고성 점검용 변형 영상 만들기 (채점 영상의 다른 조건을 흉내 낸다).

만드는 것 (data/variants/)
- dark50   : 밝기 0.5배 (조명이 전체적으로 어두운 현장)
- bright130: 밝기 1.3배 (밝은 현장, 255에서 포화)
- speed2x  : 2프레임마다 1장만 남김 (벨트 속도 2배)
- trim3s   : 앞 3초를 자름 (처음부터 부품이 벨트 위에 있음 → 보정 중에 부품이 보임)
- noise    : 가우시안 잡음 σ=6 추가

채점: 변형에 맞춰 정답 시각을 바꾸는 옵션을 evaluate.py 에 준다.
    speed2x → --time-scale 0.5,  trim3s → --time-offset -3
사용:
    python tools/make_variants.py data/conveyor_practice.mp4
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np


def main() -> None:
    src = sys.argv[1]
    out_dir = os.path.join(os.path.dirname(src), "variants")
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    w, h = int(cap.get(3)), int(cap.get(4))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    names = ["dark50", "bright130", "speed2x", "trim3s", "noise"]
    writers = {n: cv2.VideoWriter(os.path.join(out_dir, f"{n}.mp4"), fourcc, fps, (w, h)) for n in names}
    rng = np.random.default_rng(0)
    i = -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        fl = f.astype(np.float32)
        writers["dark50"].write(np.clip(fl * 0.5, 0, 255).astype(np.uint8))
        writers["bright130"].write(np.clip(fl * 1.3, 0, 255).astype(np.uint8))
        if i % 2 == 0:
            writers["speed2x"].write(f)
        if i >= int(round(3 * fps)):
            writers["trim3s"].write(f)
        noisy = fl + rng.normal(0, 6, fl.shape[:2])[..., None]
        writers["noise"].write(np.clip(noisy, 0, 255).astype(np.uint8))
    for wr in writers.values():
        wr.release()
    print(f"→ {out_dir}: " + ", ".join(names))


if __name__ == "__main__":
    main()
