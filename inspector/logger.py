"""CSV 로그 기록기.

명세 형식을 그대로 지킨다.
- 머리글: object_id,frame,time_s,type,length_mm,width_mm,result,defect
- time_s 는 소수 둘째 자리, length_mm·width_mm 는 소수 첫째 자리
- UTF-8 (BOM 없음)

부품 하나를 기록할 때마다 바로 flush 해서, q 로 끝내거나 예외로 죽어도
그때까지 기록한 줄이 파일에 남도록 한다.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass

HEADER = ["object_id", "frame", "time_s", "type", "length_mm", "width_mm", "result", "defect"]


@dataclass
class Record:
    """CSV 한 줄에 해당하는 판정 결과."""

    frame: int
    type: str
    length_mm: float
    width_mm: float
    result: str
    defect: str


class CsvLogger:
    """부품 기록을 한 줄씩 CSV에 쓰는 클래스. with 문으로 쓰거나 close()를 꼭 부른다."""

    def __init__(self, path: str, time_base_fps: float):
        # 출력 폴더가 없으면 만든다.
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        # newline="" : csv 모듈이 줄바꿈을 직접 처리하게 한다 (윈도우에서 빈 줄 방지).
        self._f = open(path, "w", encoding="utf-8", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(HEADER)
        self._f.flush()
        self._fps = time_base_fps
        self._next_id = 1
        self.path = path
        self.count = 0

    def write(self, rec: Record) -> int:
        """한 줄을 쓰고 즉시 flush 한다. 부여한 object_id를 돌려준다."""
        oid = self._next_id
        self._next_id += 1
        time_s = rec.frame / self._fps
        self._w.writerow([
            oid,
            rec.frame,
            f"{time_s:.2f}",
            rec.type,
            f"{rec.length_mm:.1f}",
            f"{rec.width_mm:.1f}",
            rec.result,
            rec.defect,
        ])
        self._f.flush()
        self.count += 1
        return oid

    def close(self) -> None:
        if not self._f.closed:
            self._f.flush()
            self._f.close()

    def __enter__(self) -> "CsvLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
