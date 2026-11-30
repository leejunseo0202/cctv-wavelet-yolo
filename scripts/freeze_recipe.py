"""Phase 0.5 gate G0.5: fix the shared training recipe from H1 and H4 (no training).

  * recipe: A or B from H4_confirm, by the mean mAP50-95 of the three YOLOv8n-P2
    seeds (tie within 0.1%p -> higher mean AP_small). The YOLOv8n and proposed
    runs are reported to show whether the order holds for other architectures.
  * epochs: the shortest of --epoch-choices whose tune-val mAP50-95 in the H1
    80-epoch run is within --epoch-tol of the final value.

Writes configs/recipe_final.yaml (configs/recipe.yaml + the chosen keys) and
results/gates/G0.5.md. Later sweeps use configs/recipe_final.yaml.

    python scripts/freeze_recipe.py
"""

import argparse
import csv
import json
import os
import statistics

import _bootstrap  # noqa: F401
import yaml

ROOT = _bootstrap.ROOT


def rows(name):
    with open(os.path.join(ROOT, "results", "sweeps", f"{name}.csv"), encoding="utf-8") as f:
        return {r["run"]: r for r in csv.DictReader(f)}


def h1_epochs(run_dir, choices, tol):
    with open(os.path.join(run_dir, "results.csv")) as f:
        r = list(csv.DictReader(f))
    key = [c for c in r[0] if "mAP50-95" in c][0]
    curve = [float(x[key]) for x in r]
    final = max(curve[-5:])
    best_so_far = [max(curve[:e]) for e in choices if e <= len(curve)]
    for e, v in zip(choices, best_so_far):
        if v >= final - tol:
            return e, {e: v for e, v in zip(choices, best_so_far)}, final
    return choices[-1], {e: v for e, v in zip(choices, best_so_far)}, final


def main(args):
    os.chdir(ROOT)
    with open("results/sweeps/H4_confirm.picks.json", encoding="utf-8") as f:
        picks = json.load(f)
    h4 = rows("H4_confirm")

    stats = {}
    for key in ("A", "B"):
        seeds = [h4.get(f"{key}_p2_seed{s}") for s in (0, 1, 2)]
        seeds = [r for r in seeds if r]
        if not seeds:
            raise SystemExit(f"H4_confirm has no scored YOLOv8n-P2 run of recipe {key}")
        m = [float(r["mAP50_95"]) for r in seeds]
        s = [float(r["AP_small"]) for r in seeds]
        stats[key] = {"n": len(m), "map": statistics.mean(m), "map_sd": statistics.stdev(m) if len(m) > 1 else 0.0,
                      "small": statistics.mean(s),
                      "v8n": float(h4[f"{key}_v8n"]["mAP50_95"]) if f"{key}_v8n" in h4 else None,
                      "proposed": float(h4[f"{key}_proposed"]["mAP50_95"]) if f"{key}_proposed" in h4 else None}
    a, b = stats["A"], stats["B"]
    if abs(a["map"] - b["map"]) < 0.001:
        win = "A" if a["small"] >= b["small"] else "B"
        why = "mAP50-95 평균 차이가 0.1%p 미만이라 AP_small 평균이 높은 쪽"
    else:
        win = "A" if a["map"] > b["map"] else "B"
        why = "YOLOv8n-P2 seed 3개의 mAP50-95 평균이 높은 쪽"
    other = "B" if win == "A" else "A"
    consistent = all(stats[win][k] is None or stats[other][k] is None or stats[win][k] >= stats[other][k]
                     for k in ("v8n", "proposed"))

    epochs, at, final = h1_epochs("runs/sweeps/H1_epochs/e80", args.epoch_choices, args.epoch_tol)

    with open(args.base, encoding="utf-8") as f:
        recipe = yaml.safe_load(f)
    recipe.update(picks[win]["set"])
    recipe["epochs"] = epochs
    header = (f"# Shared training recipe for EVERY model, frozen by scripts/freeze_recipe.py (gate G0.5).\n"
              f"# = {args.base} + H4 recipe {win} {picks[win]['set']} + epochs {epochs} from H1.\n"
              f"# Do not change it: every later experiment depends on it. See results/gates/G0.5.md.\n")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(header + yaml.safe_dump(recipe, sort_keys=False, allow_unicode=True))

    def pct(v):
        return "-" if v is None else f"{v:.4f}"

    lines = [
        "# 게이트 G0.5 판단 (자동, scripts/freeze_recipe.py)", "",
        f"결론: 레시피 **{win}** `{picks[win]['set']}`, **{epochs} epoch**으로 고정했습니다 → `{args.out}`.", "",
        "| 레시피 | 설정 | P2 mAP50-95 (seed 평균 ± sd) | P2 AP_small | YOLOv8n | 개별연구 방식 |",
        "|---|---|---|---|---|---|",
    ]
    for k in ("A", "B"):
        s = stats[k]
        lines.append(f"| {k} | `{picks[k]['set']}` | {s['map']:.4f} ± {s['map_sd']:.4f} (n={s['n']}) | {s['small']:.4f} | "
                     f"{pct(s['v8n'])} | {pct(s['proposed'])} |")
    lines += [
        "",
        f"- 선택 기준: {why}.",
        f"- 다른 구조(YOLOv8n, 개별연구 방식)에서도 같은 순위인가: {'예' if consistent else '아니오 — 레시피가 특정 구조에 유리할 수 있으니 Phase 1 해석 때 주의'}.",
        f"- epoch: H1 80 epoch 학습의 tune-val mAP50-95 최종값 {final:.4f}. "
        + " · ".join(f"{e} epoch까지 최고 {v:.4f}" for e, v in at.items())
        + f". 최종값과 {args.epoch_tol * 100:.1f}%p 이내인 가장 짧은 길이를 골랐습니다.",
        "- optimizer `auto`는 이 데이터 규모(반복 1만 회 초과)에서 Ultralytics가 SGD(lr 0.01, momentum 0.9)를 고릅니다.",
        "- 사람이 검토해 바꾸려면 configs/recipe_final.yaml을 고친 뒤 Phase 1을 다시 돌려야 합니다.",
    ]
    os.makedirs("results/gates", exist_ok=True)
    with open("results/gates/G0.5.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="configs/recipe.yaml")
    p.add_argument("--out", default="configs/recipe_final.yaml")
    p.add_argument("--epoch-choices", type=int, nargs="+", default=[30, 50, 80])
    p.add_argument("--epoch-tol", type=float, default=0.005)
    main(p.parse_args())
