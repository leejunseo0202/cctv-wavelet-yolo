"""Phase 0.5 (T11): run a list of training configurations and score them on S-tune.

    python scripts/sweep.py configs/sweeps/H2_optim.yaml --device 0
    python scripts/sweep.py configs/sweeps/H2_optim.yaml --only sgd_0.02 --device 1   # one run on another GPU
    python scripts/sweep.py configs/sweeps/H2_optim.yaml --eval-only                 # re-score finished runs
    python scripts/sweep.py configs/sweeps/H2_optim.yaml --dry-run                   # print the commands

Sweep yaml:
    name: H2_optim
    model: configs/yolov8n-p2.yaml          # default model for every run
    data: data/splits/data_tune.yaml        # S-tune (never the official val)
    eval_split: val
    recipe: configs/recipe.yaml             # shared base recipe (optional)
    common: {epochs: 30, seed: 0}           # applied to every run
    wavelet: {split_ratio: 0.4}             # optional: split_ratio, no_ramp, scene_priors, region_masks, static_mask
    runs:
      - name: sgd_0.01
        set: {optimizer: SGD, lr0: 0.01}    # per-run Ultralytics args
      - name: proposed
        model: configs/yolov8n-p2-wavelet.yaml
        wavelet: {split_ratio: 0.4}

Each run trains in its own process (scripts/train.py), so interrupted runs can
be resumed by simply running the sweep again. Finished runs are skipped.
Results: results/sweeps/<name>.csv and .md (sorted by mAP50-95, then AP_small).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import _bootstrap  # noqa: F401
import yaml

ROOT = _bootstrap.ROOT
FIELDS = ["run", "model", "params", "epochs_done", "hours", "P", "R", "mAP50", "mAP50_95",
          "AP", "AP50", "AP_small", "AP_medium", "AP_large", "AR100", "AR_small"]


def read_yaml(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def ranked(name):
    return sorted(read_rows(name), key=lambda r: (r.get("mAP50_95", 0), r.get("AP_small", 0)), reverse=True)


def _norm(d):
    return {k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v for k, v in d.items()}


def effective(cfg, run_set):
    """Full training arguments of a run: recipe < common < run set."""
    base = read_yaml(cfg["recipe"]) if cfg.get("recipe") else {}
    return _norm({**base, **(cfg.get("common") or {}), **run_set})


def pick_candidates(cfg, freeze=True):
    """Recipes A and B for a confirmation sweep (H4) from two finished sweeps.

        candidates:
          from: [configs/sweeps/H2_optim.yaml, configs/sweeps/H3_aug.yaml]

    A = best run of the first sweep + best run of the second (their `set` keys).
    B swaps in the runner-up of the less certain choice, i.e. the sweep whose #1 and
    #2 are closer in mAP50-95. For each recipe the already trained seed-0 run with
    exactly the same arguments is remembered (`tested`), so `reuse_if_tested` runs
    take its scores instead of training it again. The picks are frozen in
    results/sweeps/<name>.picks.json (+ .md), so a resumed sweep keeps them.
    """
    out_dir = os.path.join(ROOT, "results", "sweeps")
    frozen = os.path.join(out_dir, f"{cfg['name']}.picks.json")
    if os.path.exists(frozen):
        with open(frozen, encoding="utf-8") as f:
            return json.load(f)

    srcs = []
    for path in cfg["candidates"]["from"]:
        scfg = read_yaml(path)
        rows = ranked(scfg["name"])
        if len(rows) < 2:
            raise SystemExit(f"{scfg['name']}: need at least 2 scored runs to pick recipes, found {len(rows)}")
        sets = {r["name"]: dict(r.get("set") or {}) for r in scfg["runs"]}
        srcs.append({"cfg": scfg, "rows": rows, "sets": sets,
                     "gap": rows[0]["mAP50_95"] - rows[1]["mAP50_95"]})
    (s1, s2) = srcs

    def combo(i, j):
        return {**s1["sets"][s1["rows"][i]["run"]], **s2["sets"][s2["rows"][j]["run"]]}

    unsure = 0 if s1["gap"] <= s2["gap"] else 1
    picks = {
        "A": {"set": combo(0, 0), "parts": [s1["rows"][0]["run"], s2["rows"][0]["run"]]},
        "B": {"set": combo(1, 0) if unsure == 0 else combo(0, 1),
              "parts": [s1["rows"][1 if unsure == 0 else 0]["run"], s2["rows"][1 if unsure == 1 else 0]["run"]]},
        "unsure": srcs[unsure]["cfg"]["name"],
        "gaps": {s["cfg"]["name"]: s["gap"] for s in srcs},
    }
    # seed-0 run that already trained exactly this recipe (same model, epochs, every argument)
    h4_common = {k: v for k, v in (cfg.get("common") or {}).items()}
    for key in ("A", "B"):
        want = effective({"recipe": cfg.get("recipe"), "common": {**h4_common, "seed": 0}}, picks[key]["set"])
        picks[key]["tested"] = None
        for s in srcs:
            for r in s["rows"]:
                if effective(s["cfg"], s["sets"][r["run"]]) == want:
                    picks[key]["tested"] = [s["cfg"]["name"], r["run"]]
                    break
            if picks[key]["tested"]:
                break

    if freeze:
        os.makedirs(out_dir, exist_ok=True)
        with open(frozen, "w", encoding="utf-8") as f:
            json.dump(picks, f, ensure_ascii=False, indent=1)
        write_picks_md(cfg["name"], picks, srcs)
    return picks


def write_picks_md(name, picks, srcs):
    s1, s2 = (s["cfg"]["name"] for s in srcs)
    lines = [f"# {name} 레시피 자동 선택", "",
             f"{s1}·{s2} 결과(S-tune, mAP50-95 순위)로 {name}에서 확인할 레시피 2개를 골랐습니다.", "",
             "| 레시피 | 설정 | 조합 | seed 0 결과 |", "|---|---|---|---|"]
    for key in ("A", "B"):
        p = picks[key]
        tested = "/".join(p["tested"]) + " 재사용" if p["tested"] else "새로 학습"
        lines.append(f"| {key} | `{p['set']}` | {p['parts'][0]} + {p['parts'][1]} | {tested} |")
    gaps = " · ".join(f"{k} {v * 100:.2f}%p" for k, v in picks["gaps"].items())
    lines += ["", f"1·2위 차이: {gaps}. 차이가 더 작은 {picks['unsure']} 쪽이 덜 확실하므로, "
                  f"B는 A에서 그 선택만 2위로 바꾼 레시피입니다."]
    with open(os.path.join(ROOT, "results", "sweeps", f"{name}.picks.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def load_sweep(path, freeze=True):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    picks = pick_candidates(cfg, freeze) if cfg.get("candidates") else {}
    runs = []
    for r in cfg["runs"]:
        cand = picks[r["candidate"]] if r.get("candidate") else None
        params = {**(cfg.get("common") or {}), **(cand["set"] if cand else {}), **(r.get("set") or {})}
        runs.append({
            "name": r["name"],
            "model": r.get("model", cfg.get("model")),
            "recipe": r.get("recipe", cfg.get("recipe")),
            "params": params,
            "wavelet": {**(cfg.get("wavelet") or {}), **(r.get("wavelet") or {})},
            "reuse": cand["tested"] if cand and r.get("reuse_if_tested") else None,
        })
    return cfg, runs


def wavelet_flags(w):
    flags = []
    if "split_ratio" in w:
        flags += ["--split-ratio", str(w["split_ratio"])]
    if w.get("no_ramp"):
        flags.append("--no-ramp")
    if w.get("scene_priors"):
        flags += ["--scene-priors", w["scene_priors"]]
    if w.get("region_masks"):
        flags += ["--region-masks", w["region_masks"]]
    if w.get("static_mask"):
        flags.append("--static-mask")
    return flags


def train_cmd(cfg, run, project, device, resume_from=None):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--model", run["model"],
           "--name", run["name"], "--project", project, "--device", str(device)]
    cmd += wavelet_flags(run["wavelet"])
    if resume_from:
        return cmd + ["--resume", resume_from]
    cmd += ["--data", cfg["data"]]
    if run["recipe"]:
        cmd += ["--recipe", run["recipe"]]
    sets = [f"{k}={v}" for k, v in run["params"].items()] + ["exist_ok=true"]
    return cmd + ["--set", *sets]


def epochs_done(run_dir):
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        return 0, 0.0
    with open(p) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0, 0.0
    t = rows[-1].get("time") or rows[-1].get("                time") or 0
    return len(rows), float(t) / 3600


def evaluate_run(cfg, run, run_dir, device):
    import wavelet_yolo
    from wavelet_yolo.coco_eval import evaluate
    from wavelet_yolo.scene import load_scene_priors, make_scene_validator

    w = run["wavelet"]
    ratio = float(w.get("split_ratio", wavelet_yolo.DEFAULT_SPLIT_RATIO))
    wavelet_yolo.configure(split_ratio=ratio, channel_order="train", ramp=not w.get("no_ramp", False))
    validator = make_scene_validator(load_scene_priors(w["scene_priors"]), ratio) if w.get("scene_priors") else None
    if w.get("region_masks"):
        from wavelet_yolo.region_mask import load_masks, make_region_validator

        validator = make_region_validator(load_masks(w["region_masks"]))
    return evaluate(
        os.path.join(run_dir, "weights", "best.pt"), cfg["data"], split=cfg.get("eval_split", "val"),
        imgsz=int(run["params"].get("imgsz", 640)), device=device, validator=validator,
        workdir=os.path.join(run_dir, "coco_eval"),
    )


def read_rows(name):
    path = os.path.join(ROOT, "results", "sweeps", f"{name}.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        text_cols = ("run", "model", "params")
        return [{k: (v if k in text_cols or v in ("", None) else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def upsert_result(name, row):
    """Re-read the results file and replace this run's row (several GPUs may share one sweep via --only)."""
    rows = [r for r in read_rows(name) if r["run"] != row["run"]] + [row]
    write_results(name, rows)


def write_results(name, rows):
    out_dir = os.path.join(ROOT, "results", "sweeps")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ranked = sorted(rows, key=lambda r: (r.get("mAP50_95", 0), r.get("AP_small", 0)), reverse=True)
    lines = [f"# {name} (ranked by mAP50-95 then AP_small)", "",
             "| # | run | params | epochs | h | mAP50 | mAP50-95 | AP_small | AP_medium | AP_large |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranked, 1):
        lines.append(
            f"| {i} | {r['run']} | `{r['params']}` | {r['epochs_done']} | {r['hours']:.1f} | {r.get('mAP50', 0):.4f} | "
            f"{r.get('mAP50_95', 0):.4f} | {r.get('AP_small', 0):.4f} | {r.get('AP_medium', 0):.4f} | {r.get('AP_large', 0):.4f} |"
        )
    with open(os.path.join(out_dir, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(args):
    os.chdir(ROOT)
    cfg, runs = load_sweep(args.config, freeze=not args.dry_run)
    if args.only:
        runs = [r for r in runs if r["name"] in args.only]
    name = cfg["name"]
    project = os.path.join("runs", "sweeps", name)
    log_dir = os.path.join("logs", "sweeps", name)
    os.makedirs(log_dir, exist_ok=True)

    n_scored = 0
    scored_before = {r["run"] for r in read_rows(name)}  # a later sweep call (e.g. the remaining seeds) skips these
    for run in runs:
        if run["reuse"]:  # same recipe already trained at seed 0 in an earlier sweep: take its scores
            src_name, src_run = run["reuse"]
            src = [r for r in read_rows(src_name) if r["run"] == src_run]
            print(f"\n[{name}/{run['name']}] reuse {src_name}/{src_run}" + ("" if src else " (not found)"))
            if src and not args.dry_run:
                upsert_result(name, {**src[0], "run": run["name"], "model": run["model"], "params": str(run["params"])})
                n_scored += 1
            continue
        run_dir = os.path.join(project, run["name"])
        marker = os.path.join(run_dir, ".train_done")
        last = os.path.join(run_dir, "weights", "last.pt")
        if os.path.exists(marker) and not args.eval_only and run["name"] in scored_before:
            print(f"[{name}/{run['name']}] already trained and scored, skipped (--eval-only re-scores)")
            n_scored += 1
            continue

        if not args.eval_only and not os.path.exists(marker):
            cmd = train_cmd(cfg, run, project, args.device, resume_from=last if os.path.exists(last) else None)
            print(f"\n[{name}/{run['name']}] {'resume' if os.path.exists(last) else 'train'}: {' '.join(cmd)}")
            if args.dry_run:
                continue
            t0 = time.time()
            with open(os.path.join(log_dir, f"{run['name']}.log"), "a", encoding="utf-8") as log:
                code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            if code != 0:
                print(f"[{name}/{run['name']}] training FAILED (exit {code}), see {log_dir}/{run['name']}.log")
                continue
            open(marker, "w").write(f"{time.time() - t0:.0f}s\n")
        if args.dry_run or not os.path.exists(os.path.join(run_dir, "weights", "best.pt")):
            continue

        n_ep, hours = epochs_done(run_dir)
        print(f"[{name}/{run['name']}] evaluating on {cfg['data']}:{cfg.get('eval_split', 'val')} ...")
        metrics = evaluate_run(cfg, run, run_dir, args.device)
        row = {"run": run["name"], "model": run["model"], "params": str(run["params"]),
               "epochs_done": n_ep, "hours": hours, **{k: metrics.get(k, 0.0) for k in FIELDS[5:]}}
        upsert_result(name, row)  # after every run, so partial sweeps keep their results
        n_scored += 1

    if not n_scored and not args.dry_run:
        print("no finished runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--device", default="0")
    p.add_argument("--only", nargs="*", help="run names to (re)run")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    main(p.parse_args())
