"""기록된 부품마다 특징값을 덤프한다 → 분류·판정 기준값을 정하는 근거 자료.

출력 1 (--out): 부품당 한 줄. 프레임, 표본 수, 각 특징의 중간값(전체 / 느린 프레임만)
출력 2 (--samples): 프레임별 표본 전체(블러와 치수의 관계 분석용)

※ 정답 CSV는 읽지 않는다. 정답과의 비교는 frame 열로 사람이 맞춰 본다.

사용:
    python tools/dump_features.py data/conveyor_practice.mp4 --out results/features.csv --samples results/samples.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict, fields

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from inspector import config as C  # noqa: E402
from inspector.calibration import calibrate  # noqa: E402
from inspector.measure import Sample  # noqa: E402
from inspector.pipeline import Pipeline  # noqa: E402

FEATS = [f.name for f in fields(Sample) if f.name not in ("split",)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="results/features.csv")
    ap.add_argument("--samples", default=None)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    frames = []
    for _ in range(C.CALIB_FRAMES):
        ok, f = cap.read()
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cal = calibrate(frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    pipe = Pipeline(cal)

    fo = open(args.out, "w", newline="", encoding="utf-8")
    w = csv.writer(fo)
    w.writerow(["n", "frame", "cy", "n_samples", "n_slow"] + [f"{k}" for k in FEATS]
               + [f"slow_{k}" for k in FEATS] + ["type", "length", "width", "result", "defect"])
    so = sw = None
    if args.samples:
        so = open(args.samples, "w", newline="", encoding="utf-8")
        sw = csv.writer(so)
        sw.writerow(["n", "frame"] + FEATS + ["split"])
    i, n = -1, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        out = pipe.process(i, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        for t, rec in out.records:
            n += 1
            ss = t.samples
            arr = np.array([[getattr(s, k) for k in FEATS] for s in ss]) if ss else np.zeros((0, len(FEATS)))
            sp = arr[:, FEATS.index("speed")] if len(arr) else np.zeros(0)
            slow = arr[sp <= np.percentile(sp, 30)] if len(arr) else arr
            med = np.median(arr, axis=0) if len(arr) else [np.nan] * len(FEATS)
            smed = np.median(slow, axis=0) if len(slow) else [np.nan] * len(FEATS)
            w.writerow([n, rec.frame, f"{t.cy:.0f}", len(ss), len(slow)]
                       + [f"{v:.3f}" for v in med] + [f"{v:.3f}" for v in smed]
                       + [rec.type, rec.length_mm, rec.width_mm, rec.result, rec.defect])
            if sw:
                for s in ss:
                    d = asdict(s)
                    sw.writerow([n, rec.frame] + [f"{d[k]:.3f}" for k in FEATS] + [int(s.split)])
    fo.close()
    if so:
        so.close()
    print(f"부품 {n}개 → {args.out}")


if __name__ == "__main__":
    main()
