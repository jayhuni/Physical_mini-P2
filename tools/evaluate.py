"""자기 점검용 채점기. 결과 CSV를 정답 CSV와 비교한다.

※ 정답 CSV를 읽는 곳은 이 파일뿐이다. 본 프로그램(main.py, inspector/)은 정답을 읽지 않는다.

채점 방식(명세 재현)
- time_s 차이가 0.5초 이내인 쌍을 같은 부품으로 본다. 차이가 작은 쌍부터 1:1로 짝짓는다
  (시각이 같으면 type이 같은 쌍을 먼저).
- 검출 30, 종류 20, OK/NG 25, 불량 종류 10, 치수 15점.
- 치수: BROKEN을 뺀 부품의 length/width 평균 절대 오차. 0.5mm 이하 만점, 3mm 이상 0점, 사이는 선형.

사용:
    python tools/evaluate.py results/practice_log.csv data/conveyor_practice_answer.csv
    # 변형 영상(tools/make_variants.py) 채점: 정답 시각을 t' = t × scale + offset 으로 바꾼다
    python tools/evaluate.py res.csv answer.csv --time-scale 0.5
    python tools/evaluate.py res.csv answer.csv --time-offset -3
"""
from __future__ import annotations

import argparse
import csv

MATCH_S = 0.5


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["time_s"] = float(r["time_s"])
        r["length_mm"] = float(r["length_mm"])
        r["width_mm"] = float(r["width_mm"])
    return rows


def match(ans: list[dict], res: list[dict]) -> list[tuple[int, int]]:
    """시간 차이가 작은 쌍부터 탐욕적으로 1:1 매칭한다."""
    cands = []
    for i, a in enumerate(ans):
        for j, r in enumerate(res):
            dt = abs(a["time_s"] - r["time_s"])
            if dt <= MATCH_S:
                cands.append((dt, a["type"] != r["type"], i, j))
    cands.sort()
    used_a, used_r, pairs = set(), set(), []
    for _, _, i, j in cands:
        if i not in used_a and j not in used_r:
            used_a.add(i)
            used_r.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("result")
    ap.add_argument("answer")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--time-offset", type=float, default=0.0)
    args = ap.parse_args()
    res, ans = load(args.result), load(args.answer)
    for a in ans:
        a["time_s"] = a["time_s"] * args.time_scale + args.time_offset
    # 잘라 낸 구간(시각이 0 이전)에 지나간 부품은 정답에서 뺀다
    ans = [a for a in ans if a["time_s"] >= 0.0]
    pairs = match(ans, res)
    n = len(ans)
    tp = len(pairs)
    fn = n - tp
    fp = len(res) - tp

    ok_type = ok_res = ok_def = 0
    dim_err, dim_n = 0.0, 0
    wrong = []
    for i, j in pairs:
        a, r = ans[i], res[j]
        bad = []
        if a["type"] == r["type"]:
            ok_type += 1
        else:
            bad.append(f"type {a['type']}→{r['type']}")
        if a["result"] == r["result"]:
            ok_res += 1
        else:
            bad.append(f"result {a['result']}→{r['result']}")
        if a["defect"] == r["defect"]:
            ok_def += 1
        else:
            bad.append(f"defect {a['defect']}→{r['defect']}")
        if a["defect"] != "BROKEN":
            el = abs(a["length_mm"] - r["length_mm"])
            ew = abs(a["width_mm"] - r["width_mm"])
            dim_err += el + ew
            dim_n += 2
            if max(el, ew) > 1.0:
                bad.append(f"dim {a['length_mm']}x{a['width_mm']}→{r['length_mm']}x{r['width_mm']}")
        if bad:
            wrong.append((a["object_id"], a["time_s"], r["time_s"], a["type"], "; ".join(bad)))

    mae = dim_err / dim_n if dim_n else float("nan")
    det = max(0.0, 30.0 * tp / n - fp)
    s_type = 20.0 * ok_type / n
    s_res = 25.0 * ok_res / n
    s_def = 10.0 * ok_def / n
    s_dim = 15.0 * min(1.0, max(0.0, (3.0 - mae) / 2.5)) if dim_n else 0.0

    print(f"정답 {n}개, 결과 {len(res)}개, 매칭 {tp}개  (FN {fn}, FP {fp})")
    print(f"검출   {det:5.1f}/30")
    print(f"종류   {s_type:5.1f}/20  ({ok_type}/{n})")
    print(f"OK/NG  {s_res:5.1f}/25  ({ok_res}/{n})")
    print(f"불량   {s_def:5.1f}/10  ({ok_def}/{n})")
    print(f"치수   {s_dim:5.1f}/15  (평균 절대 오차 {mae:.3f} mm, BROKEN 제외)")
    print(f"합계   {det + s_type + s_res + s_def + s_dim:5.1f}/100")

    if wrong:
        print("\n[틀린 항목] 정답id  정답t  결과t  정답type  내용")
        for w in wrong:
            print(f"  {w[0]:>4} {w[1]:6.2f} {w[2]:6.2f} {w[3]:7s} {w[4]}")
    matched_a = {i for i, _ in pairs}
    matched_r = {j for _, j in pairs}
    for i, a in enumerate(ans):
        if i not in matched_a:
            print(f"  [FN] 정답 id {a['object_id']} t={a['time_s']:.2f} {a['type']}")
    for j, r in enumerate(res):
        if j not in matched_r:
            print(f"  [FP] 결과 id {r['object_id']} t={r['time_s']:.2f} {r['type']}")


if __name__ == "__main__":
    main()
