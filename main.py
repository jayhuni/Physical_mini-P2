"""컨베이어 실시간 검사·계수 프로그램 진입점.

실행 예:
    python main.py --video data/conveyor_practice.mp4 --out results/practice_log.csv

한 프레임을 읽으면 바로 처리하고 화면에 보여 준다(영상 전체를 먼저 분석하지 않는다).
q 로 끝내거나 영상이 끝나도 CSV는 finally 에서 닫히고, 줄마다 flush 되어 있다.
"""
from __future__ import annotations

import argparse
import os
import time

import cv2

from inspector import config as C
from inspector.logger import CsvLogger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="컨베이어 실시간 검사·계수")
    p.add_argument("--video", required=True, help="입력 영상 경로")
    p.add_argument("--out", default=None, help="출력 CSV 경로 (기본: results/<영상이름>_log.csv)")
    p.add_argument("--headless", action="store_true", help="화면 표시 없이 실행 (테스트용)")
    p.add_argument("--speed", type=float, default=1.0, help="재생 배속 (화면 표시할 때만 의미 있음)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out or os.path.join(
        "results", os.path.splitext(os.path.basename(args.video))[0] + "_log.csv")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"[에러] 영상을 열 수 없습니다: {args.video}")

    # 재생 간격 계산용 FPS. 0이나 이상한 값이면 명세 기준 60으로 둔다.
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= fps <= 240.0):
        fps = C.SPEC_FPS
    frame_period = 1.0 / (fps * max(args.speed, 1e-3))

    logger = CsvLogger(out, time_base_fps=C.SPEC_FPS)
    frame_idx = -1
    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            if not args.headless:
                view = frame.copy()          # 원본에는 그리지 않는다
                h = view.shape[0]
                cv2.line(view, (C.LINE_X, 0), (C.LINE_X, h - 1), (0, 0, 255), 1)
                cv2.imshow("conveyor", view)
                # 처리에 쓴 시간을 빼고 남은 만큼만 기다려 실시간 속도를 맞춘다.
                wait_ms = max(1, int((frame_period - (time.perf_counter() - t0)) * 1000))
                if (cv2.waitKey(wait_ms) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        logger.close()
        cv2.destroyAllWindows()
        print(f"[종료] 처리 프레임 {frame_idx + 1}, 기록 {logger.count}개 → {out}")


if __name__ == "__main__":
    main()
