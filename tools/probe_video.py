"""영상 실측 도구 (기준값을 정하기 위한 조사용, 본 프로그램은 이 파일을 쓰지 않는다).

출력
1) 앞쪽 프레임들의 행별 중간값 밝기 프로파일 → 벨트(어두운 띠) 위치 확인
2) 프레임별: 전체 평균 밝기, 벨트 중간값, Otsu 기준과 두 무리 평균 차이
   → 조명 어두워짐·깜빡임 구간과 MIN_GAP 근거 확인

사용:
    python tools/probe_video.py data/conveyor_practice.mp4 [--every 1] [--rows]
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from inspector.segmentation import otsu_gap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=int, default=1, help="몇 프레임마다 출력할지")
    ap.add_argument("--rows", action="store_true", help="행별 밝기 프로파일만 출력")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    print(f"# size={int(cap.get(3))}x{int(cap.get(4))} fps={cap.get(5):.2f} "
          f"frames={int(cap.get(7))}")

    if args.rows:
        grays = []
        for _ in range(30):
            ok, f = cap.read()
            if not ok:
                break
            grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        prof = np.median(np.median(np.stack(grays), axis=0), axis=1)  # 행별 중간값
        for y, v in enumerate(prof):
            print(f"{y:4d} {v:6.1f} " + "#" * int(v / 4))
        return

    # 벨트 띠는 calibration 으로 찾은 값을 쓴다.
    from inspector.calibration import find_belt_band
    grays = []
    for _ in range(30):
        ok, f = cap.read()
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    y1, y2 = find_belt_band(grays)
    print(f"# belt y1={y1} y2={y2}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("frame  mean  belt_med  otsu  gap  fg_px")
    i = -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % args.every:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        belt = g[y1:y2]
        t, gap = otsu_gap(cv2.GaussianBlur(belt, (5, 5), 0))
        fg = int((belt > t).sum())
        print(f"{i:5d} {g.mean():6.1f} {np.median(belt):6.1f} {t:6.1f} {gap:6.1f} {fg:6d}")


if __name__ == "__main__":
    main()
