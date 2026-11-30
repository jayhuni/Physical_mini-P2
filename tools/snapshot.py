"""화면 표시 결과를 이미지로 저장한다(README·포트폴리오용 캡처).

본 프로그램과 같은 파이프라인을 처음부터 순서대로 돌리면서, 지정한 프레임의 표시 화면을 저장한다.
사용:
    python tools/snapshot.py data/conveyor_practice.mp4 --frames 600 1240 --out docs
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from inspector import config as C  # noqa: E402
from inspector.calibration import calibrate  # noqa: E402
from inspector.display import Display  # noqa: E402
from inspector.pipeline import Pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    grays = []
    for _ in range(C.CALIB_FRAMES):
        grays.append(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY))
    cal = calibrate(grays)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    pipe, disp = Pipeline(cal), Display(cal)
    want = set(args.frames)
    i = -1
    while want:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        res = pipe.process(i, g)
        for t, rec in res.records:
            disp.on_record(t, rec)
        if i in want:
            want.discard(i)
            path = os.path.join(args.out, f"view_{i:05d}.png")
            cv2.imwrite(path, disp.render(f, i, res, 0.0))
            cv2.imwrite(os.path.join(args.out, f"binary_{i:05d}.png"), res.seg.binary)
            print(path)


if __name__ == "__main__":
    main()
