"""컨베이어 실시간 검사·계수 프로그램 진입점.

실행 예:
    python main.py --video data/conveyor_practice.mp4 --out results/practice_log.csv

처리 방식
- 시작할 때 앞쪽 CALIB_FRAMES 프레임(0.5초)만 모아 벨트 영역과 px/mm 를 보정한다.
  그 프레임들도 버리지 않고 이어서 차례대로 처리한다.
- 그 뒤로는 한 프레임을 읽으면 바로 처리하고 화면에 보여 준다(영상 전체를 먼저 분석하지 않는다).
- q 로 끝내거나 영상이 끝나도 CSV는 finally 에서 닫히고, 줄마다 flush 되어 있다.
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from inspector import config as C
from inspector.calibration import calibrate
from inspector.display import Display
from inspector.logger import CsvLogger
from inspector.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="컨베이어 실시간 검사·계수")
    p.add_argument("--video", required=True, help="입력 영상 경로")
    p.add_argument("--out", default=None, help="출력 CSV 경로 (기본: results/<영상이름>_log.csv)")
    p.add_argument("--headless", action="store_true", help="화면 표시 없이 실행 (테스트용)")
    p.add_argument("--speed", type=float, default=1.0, help="재생 배속 (화면 표시할 때만 의미 있음)")
    p.add_argument("--quiet", action="store_true", help="기록할 때마다 콘솔에 출력하지 않음")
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

    # ---- 시작 시 보정: 앞쪽 몇 프레임만 버퍼에 모은다 ----
    buffered: list[np.ndarray] = []
    while len(buffered) < C.CALIB_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        buffered.append(f)
    if not buffered:
        raise SystemExit("[에러] 영상에서 프레임을 읽지 못했습니다.")
    try:
        cal = calibrate([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in buffered])
    except RuntimeError as e:
        raise SystemExit(f"[에러] 보정 실패: {e}")
    print(f"[보정] 벨트 y={cal.belt_y1}~{cal.belt_y2}, 마커 지름 {cal.marker_d_px:.2f}px "
          f"→ {1 / cal.mm_per_px:.3f} px/mm ({cal.mm_per_px:.4f} mm/px)")

    pipe = Pipeline(cal)
    disp = None if args.headless else Display(cal)
    logger = CsvLogger(out, time_base_fps=C.SPEC_FPS)
    frame_idx = -1
    times: list[float] = []
    paused = False
    try:
        while True:
            t0 = time.perf_counter()
            if buffered:
                frame = buffered.pop(0)
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            frame_idx += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            res = pipe.process(frame_idx, gray)
            for t, rec in res.records:
                oid = logger.write(rec)
                if disp is not None:
                    disp.on_record(t, rec)
                if not args.quiet:
                    print(f"  #{oid:3d} frame {rec.frame:5d} ({rec.frame / C.SPEC_FPS:6.2f}s) "
                          f"{rec.type:6s} {rec.length_mm:5.1f} x {rec.width_mm:5.1f} "
                          f"{rec.result} {rec.defect}")
            proc_ms = (time.perf_counter() - t0) * 1000
            times.append(proc_ms)

            if disp is not None:
                disp.show(frame, frame_idx, res, proc_ms)
                # 처리에 쓴 시간을 빼고 남은 만큼만 기다려 실시간 속도를 맞춘다.
                while True:
                    wait_ms = max(1, int((frame_period - (time.perf_counter() - t0)) * 1000))
                    key = cv2.waitKey(0 if paused else wait_ms) & 0xFF
                    if key == ord("q"):
                        raise KeyboardInterrupt
                    if key == ord(" "):
                        paused = not paused
                    elif key == ord("d"):
                        disp.toggle_debug()
                    if not paused:
                        break
    except KeyboardInterrupt:
        print("[종료] q 입력")
    finally:
        cap.release()
        logger.close()
        cv2.destroyAllWindows()
        if times:
            print(f"[종료] 처리 프레임 {frame_idx + 1}, 기록 {logger.count}개 → {out}")
            print(f"[시간] 프레임당 평균 {np.mean(times):.1f}ms, 최대 {np.max(times):.1f}ms "
                  f"(60fps 예산 16.7ms)")


if __name__ == "__main__":
    main()
