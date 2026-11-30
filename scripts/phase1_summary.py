"""Phase 1 summary and gate G1 (automatic): mean ± sd over seeds per configuration.

Reads results/sweeps/A_ablation.csv (run names <config>_s<seed>) and writes
results/phase1/summary.md and results/gates/G1.md.

G1: the wavelet stays a main contribution only if A2 or A3 beats A1 (P2 only) by at
least one seed standard deviation in mAP50-95 or AP_small.

    python scripts/phase1_summary.py
"""

import csv
import os
import re
import statistics
from collections import defaultdict

import _bootstrap  # noqa: F401

ROOT = _bootstrap.ROOT
NAMES = {"A0": "YOLOv8n", "A1": "+P2 헤드", "A2": "+WTC 전체 영역", "A3": "+WTC 가로 0.4 + 램프 (개별연구)",
         "A4": "+카메라별 ratio", "A5": "A3, mosaic 끔"}
METRICS = ("mAP50", "mAP50_95", "AP_small", "AP_medium", "AP_large")


def main():
    os.chdir(ROOT)
    with open("results/sweeps/A_ablation.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(list)
    for r in rows:
        m = re.match(r"(A\d)_s\d+$", r["run"])
        if m:
            by[m.group(1)].append(r)

    def agg(cfg, k):
        v = [float(r[k]) for r in by[cfg]]
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

    lines = ["# Phase 1 · 구성 요소별 기여 (screen 분할, hold-out 카메라 제외 공식 val)", "",
             "| 구성 | 설명 | seed | " + " | ".join(METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    for cfg in sorted(by):
        cells = []
        for k in METRICS:
            m, s = agg(cfg, k)
            cells.append(f"{m:.4f} ± {s:.4f}" if len(by[cfg]) > 1 else f"{m:.4f}")
        lines.append(f"| {cfg} | {NAMES.get(cfg, '')} | {len(by[cfg])} | " + " | ".join(cells) + " |")
    os.makedirs("results/phase1", exist_ok=True)
    with open("results/phase1/summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    if "A1" not in by:
        return
    verdict, notes = False, []
    for cfg in ("A2", "A3"):
        if cfg not in by:
            continue
        for k in ("mAP50_95", "AP_small"):
            (m1, s1), (m2, s2) = agg("A1", k), agg(cfg, k)
            sd = max(s1, s2)
            ok = (m2 - m1) >= sd and m2 > m1
            verdict |= ok
            notes.append(f"| {cfg} − A1 | {k} | {(m2 - m1) * 100:+.2f}%p | {sd * 100:.2f}%p | {'넘음' if ok else '못 넘음'} |")
    g = ["# 게이트 G1 판단 (자동, scripts/phase1_summary.py)", "",
         "결론: " + ("**통과**. 웨이블릿(WTC)이 P2 헤드만 넣은 것보다 seed 표준편차 이상 좋습니다. Phase 4에서 후보 영역 안 추가 "
                     "연산의 주 후보로 씁니다." if verdict else
                     "**기준 미달**. 웨이블릿의 기여가 seed 차이 안에 있습니다. 웨이블릿은 주 기여에서 빼고, Phase 4에서는 P2 헤드·"
                     "고해상도 특징을 후보 영역에 집중하는 방식을 주 후보로 둡니다."), "",
         "| 비교 | 지표 | 차이 | 기준 (seed sd) | 판단 |", "|---|---|---|---|---|", *notes, "",
         "상세 표: results/phase1/summary.md"]
    with open("results/gates/G1.md", "w", encoding="utf-8") as f:
        f.write("\n".join(g) + "\n")
    print("\n".join(g))


if __name__ == "__main__":
    main()
