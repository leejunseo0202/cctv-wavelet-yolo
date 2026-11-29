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
    wavelet: {split_ratio: 0.4}             # optional: split_ratio, no_ramp, scene_priors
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
import os
import subprocess
import sys
import time

import _bootstrap  # noqa: F401
import yaml

ROOT = _bootstrap.ROOT
FIELDS = ["run", "model", "params", "epochs_done", "hours", "P", "R", "mAP50", "mAP50_95",
          "AP", "AP50", "AP_small", "AP_medium", "AP_large", "AR100", "AR_small"]


def load_sweep(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    runs = []
    for r in cfg["runs"]:
        params = {**(cfg.get("common") or {}), **(r.get("set") or {})}
        runs.append({
            "name": r["name"],
            "model": r.get("model", cfg.get("model")),
            "recipe": r.get("recipe", cfg.get("recipe")),
            "params": params,
            "wavelet": {**(cfg.get("wavelet") or {}), **(r.get("wavelet") or {})},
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
    lines = [f"# {name} (S-tune, ranked by mAP50-95 then AP_small)", "",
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
    cfg, runs = load_sweep(args.config)
    if args.only:
        runs = [r for r in runs if r["name"] in args.only]
    name = cfg["name"]
    project = os.path.join("runs", "sweeps", name)
    log_dir = os.path.join("logs", "sweeps", name)
    os.makedirs(log_dir, exist_ok=True)

    n_scored = 0
    for run in runs:
        run_dir = os.path.join(project, run["name"])
        marker = os.path.join(run_dir, ".train_done")
        last = os.path.join(run_dir, "weights", "last.pt")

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
