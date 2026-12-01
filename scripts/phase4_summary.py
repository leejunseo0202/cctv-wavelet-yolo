"""Phase 4 summary and gate G4 (automatic): extra computation in the YOLO-found small-object region.

Reads results/sweeps/B_region.csv (B2 hard, B3 soft, B4 soft not following augmentation) and the
Phase 1 references from results/sweeps/A_ablation.csv (A1 = no extra computation, A3 = B1 = the
horizontal band of the course project). Writes results/phase4/summary.md and results/gates/G4.md.

G4: a region mask is adopted if it beats A1 on AP_small by at least one seed standard deviation;
whether it also beats the band (A3) decides if the 2D region is a contribution of its own.

    python scripts/phase4_summary.py
"""

import csv
import json
import os
import re
import statistics
from collections import defaultdict

import _bootstrap  # noqa: F401

ROOT = _bootstrap.ROOT
NAMES = {"A1": "추가 연산 없음 (YOLOv8n-P2)", "A3": "가로 띠 0.4 + 램프 (개별연구, mosaic 캔버스 기준)",
         "A4": "장면별 기록 띠 (mosaic 캔버스 기준, 위치 어긋남)",
         "B1": "장면별 기록 띠, 증강을 따라감",
         "B2": "YOLO 소형 영역 hard 마스크", "B3": "YOLO 소형 영역 soft 마스크",
         "B4": "soft 마스크, 증강을 따라가지 않음", "B3p64": "B3과 같고, 영역을 ≤64px 객체로 만듦"}
METRICS = ("mAP50", "mAP50_95", "AP_small", "AP_medium", "AP_large")


def groups(path, pattern):
    by = defaultdict(list)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m = re.match(pattern, r["run"])
                if m:
                    by[m.group(1)].append(r)
    return by


def main():
    os.chdir(ROOT)
    by = {**groups("results/sweeps/A_ablation.csv", r"(A[134])_s\d+$"),
          **groups("results/sweeps/B_region.csv", r"(B\d(?:p\d+)?)_s\d+$")}

    def agg(cfg, k):
        v = [float(r[k]) for r in by[cfg]]
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

    area = ""
    if os.path.exists("results/phase4/masks.json"):
        with open("results/phase4/masks.json", encoding="utf-8") as f:
            cams = json.load(f)["cameras"]
        area = (f"마스크 면적(카메라 평균): hard {statistics.mean(c['area_hard'] for c in cams.values()) * 100:.1f}%, "
                f"soft {statistics.mean(c['area_soft'] for c in cams.values()) * 100:.1f}% (가로 띠 40%). "
                "상세: results/phase4/masks.md")
    lines = ["# Phase 4 · 후보 영역 안 소형 객체 보강 (screen 분할, hold-out 카메라 제외 공식 val)", "",
             "추가 연산(웨이블릿 고주파 분기)을 가로 띠 대신 YOLO가 찾은 카메라별 소형 객체 영역에만 넣었습니다. "
             "네트워크·레시피·평가는 Phase 1과 같습니다.", ""]
    if area:
        lines += [area, ""]
    lines += ["| 구성 | 설명 | seed | " + " | ".join(METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    for cfg in ("A1", "A3", "A4", "B1", "B2", "B3", "B4", "B3p64"):
        if cfg not in by:
            continue
        cells = []
        for k in METRICS:
            m, s = agg(cfg, k)
            cells.append(f"{m:.4f} ± {s:.4f}" if len(by[cfg]) > 1 else f"{m:.4f}")
        lines.append(f"| {cfg} | {NAMES[cfg]} | {len(by[cfg])} | " + " | ".join(cells) + " |")
    os.makedirs("results/phase4", exist_ok=True)
    with open("results/phase4/summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n![마스크](masks.png)\n")
    print("\n".join(lines))

    if "A1" not in by or not any(c in by for c in ("B2", "B3")):
        return
    rows, passed, over_band = [], [], []
    for cfg in ("B1", "B2", "B3", "B4", "B3p64"):
        if cfg not in by:
            continue
        for ref in ("A1", "A3"):
            if ref not in by:
                continue
            for k in ("AP_small", "mAP50_95"):
                (m1, s1), (m2, s2) = agg(ref, k), agg(cfg, k)
                sd = max(s1, s2)
                ok = (m2 - m1) >= sd and m2 > m1
                rows.append(f"| {cfg} − {ref} | {k} | {(m2 - m1) * 100:+.2f}%p | {sd * 100:.2f}%p | {'넘음' if ok else '못 넘음'} |")
                if k == "AP_small" and ok and cfg in ("B2", "B3"):
                    (passed if ref == "A1" else over_band).append(cfg)
    if "B4" in by and "B3" in by:
        for k in ("AP_small", "mAP50_95"):
            (m1, s1), (m2, s2) = agg("B3", k), agg("B4", k)
            rows.append(f"| B4 − B3 | {k} | {(m2 - m1) * 100:+.2f}%p | {max(s1, s2) * 100:.2f}%p | "
                        f"{'따라가지 않아도 됨' if m2 >= m1 - max(s1, s2) else '따라가야 함'} |")
    for new, old, what in (("B1", "A4", "같은 기록을 증강과 함께 움직이면"), ("B3", "B1", "띠 대신 2D 영역이면")):
        if new in by and old in by:
            (m1, s1), (m2, s2) = agg(old, "AP_small"), agg(new, "AP_small")
            sd = max(s1, s2, agg("A1", "AP_small")[1])
            rows.append(f"| {new} − {old} | AP_small | {(m2 - m1) * 100:+.2f}%p | {sd * 100:.2f}%p | "
                        f"{what}: {'나아짐' if m2 - m1 >= sd and m2 > m1 else '차이 없음'} |")
    if "B3p64" in by and "B3" in by:
        for k in ("AP_small", "mAP50_95"):
            (m1, s1), (m2, s2) = agg("B3", k), agg("B3p64", k)
            rows.append(f"| B3p64 − B3 | {k} | {(m2 - m1) * 100:+.2f}%p | {max(s1, s2) * 100:.2f}%p | "
                        f"{'64px 영역이 나음' if m2 - m1 >= max(s1, s2) and m2 > m1 else '차이 없음/40px 유지'} |")
    if passed:
        head = (f"**통과**. {', '.join(sorted(set(passed)))}이(가) 추가 연산 없는 A1보다 AP_small에서 seed 표준편차 이상 높습니다. "
                + (f"가로 띠(A3)보다도 높아({', '.join(sorted(set(over_band)))}) 2D 영역 자체를 기여로 주장할 수 있습니다."
                   if over_band else "다만 가로 띠(A3)와의 차이는 seed 차이 안이라, 2D 영역의 장점은 정확도보다 연산 면적 쪽에서 주장해야 합니다."))
    else:
        head = ("**기준 미달**. 영역 마스크를 쓴 웨이블릿 분기가 A1보다 AP_small에서 seed 표준편차 이상 높지 않습니다. "
                "웨이블릿 대신 P2 헤드·고해상도 특징을 소형 영역에 집중하는 방식(Phase 3의 casc·zoom 구성)을 주 후보로 둡니다.")
    g = ["# 게이트 G4 판단 (자동, scripts/phase4_summary.py)", "", "결론: " + head, "",
         "| 비교 | 지표 | 차이 | 기준 (seed sd) | 판단 |", "|---|---|---|---|---|", *rows, "",
         "B1은 개별연구의 장면별 기록을 증강과 함께 움직인 띠로, A4(같은 기록, 위치 어긋남)와 비교하면 정렬의 효과, B3과 비교하면 띠와 2D 영역의 차이를 봅니다. B4는 마스크를 증강과 함께 움직이는 것이 필요한지 보는 대조군입니다(B3과 비교). B3p64는 영역을 만드는 객체 기준을 "
         "40px 대신 64px로 넓힌 비교입니다(E0-8: P2 이득이 92px까지 남음, seed 1개라 B3 seed 표준편차로 판단). "
         "상세 표: results/phase4/summary.md"]
    os.makedirs("results/gates", exist_ok=True)
    with open("results/gates/G4.md", "w", encoding="utf-8") as f:
        f.write("\n".join(g) + "\n")
    print("\n".join(g))


if __name__ == "__main__":
    main()
