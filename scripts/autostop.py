"""Stop (never destroy) this vast.ai instance when it sits idle outside working hours.

    nohup python scripts/autostop.py > logs/autostop.log 2>&1 &
    python scripts/autostop.py --dry-run --once      # just print the decision

The instance counts as busy while any experiment script runs, while the GPU is
in use, or while a dataset upload is in progress. When it has been idle for
--grace-min minutes and the current time (KST) is outside --window (the hours
in which someone is around to start the next job), the instance is stopped
through the vast.ai API with the instance's own key (CONTAINER_API_KEY).
A stopped instance keeps its disk; only storage is billed.

Create logs/autostop.off to disable it temporarily. The state is written to
logs/autostop.json (shown by scripts/status_page.py).
"""

import argparse
import json
import os
import shutil
import subprocess
import time
import urllib.request
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KST = timezone(timedelta(hours=9))
BUSY_PATTERN = (r"scripts/(train|sweep|phase0_probe|run_phase0|run_queue|scene_heatmaps|check_views|evaluate|make_splits"
                r"|compute_scene_priors|setup_server|prepare_dataset|benchmark_fps|size_recall|pseudo_prior|region_detect"
                r"|build_region_masks|size_threshold|freeze_recipe|phase\d_summary)")


def gpu_util():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return max(int(x) for x in out.split())
    except Exception:
        return 0


def busy_reason(upload_grace_s=900):
    procs = subprocess.run(["pgrep", "-af", BUSY_PATTERN], capture_output=True, text=True).stdout.strip()
    procs = [l for l in procs.splitlines() if "autostop" not in l]
    if procs:
        return "experiment running: " + procs[0].split(None, 1)[-1][:80]
    util = gpu_util()
    if util >= 10:
        return f"GPU busy ({util}%)"
    prog = os.path.join(ROOT, "data", ".upload", "progress")
    if os.path.exists(prog) and time.time() - os.path.getmtime(prog) < upload_grace_s:
        return "dataset upload in progress"
    return None


def stop_instance():
    """`vastai stop instance` with the instance's own key (documented in /etc/vast-agents-guide.md)."""
    cid, key = os.environ.get("CONTAINER_ID"), os.environ.get("CONTAINER_API_KEY")
    if not cid or not key:
        raise RuntimeError("CONTAINER_ID / CONTAINER_API_KEY not set")
    cli = shutil.which("vastai")
    if cli:
        r = subprocess.run([cli, "stop", "instance", cid, "--api-key", key], capture_output=True, text=True,
                           timeout=60)
        if r.returncode == 0:
            return "vastai", r.stdout.strip()[:200]
    req = urllib.request.Request(
        f"https://console.vast.ai/api/v0/instances/{cid}/", method="PUT",
        data=json.dumps({"state": "stopped"}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode()[:200]


def write_state(**s):
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "autostop.json"), "w") as f:
        json.dump({**s, "time": datetime.now(KST).isoformat(timespec="seconds")}, f)


def main(a):
    start_h, end_h = (int(x) for x in a.window.split("-"))
    idle_since = None
    while True:
        now = datetime.now(KST)
        in_window = start_h <= now.hour < end_h
        reason = busy_reason()
        off = os.path.exists(os.path.join(ROOT, "logs", "autostop.off"))
        if reason:
            idle_since = None
            write_state(message=f"busy: {reason}", will_stop_in_min=None)
        else:
            idle_since = idle_since or time.time()
            idle_min = (time.time() - idle_since) / 60
            if off:
                write_state(message=f"idle {idle_min:.0f} min, auto-stop disabled (logs/autostop.off)",
                            will_stop_in_min=None)
            elif in_window:
                write_state(message=f"idle {idle_min:.0f} min; {a.window} KST is working time, not stopping",
                            will_stop_in_min=None)
            elif idle_min < a.grace_min:
                left = a.grace_min - idle_min
                write_state(message=f"idle {idle_min:.0f} min outside {a.window} KST: stopping in {left:.0f} min",
                            will_stop_in_min=round(left))
            else:
                msg = f"idle {idle_min:.0f} min outside {a.window} KST: stopping the instance"
                print(now.isoformat(timespec="seconds"), msg, flush=True)
                write_state(message=msg + (" (dry run)" if a.dry_run else ""), will_stop_in_min=0)
                if not a.dry_run:
                    try:
                        print("stop:", stop_instance(), flush=True)
                    except Exception as e:
                        print("stop failed:", e, flush=True)
                        write_state(message=f"stop FAILED: {e}", will_stop_in_min=None)
        if a.once:
            print(open(os.path.join(ROOT, "logs", "autostop.json")).read())
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--window", default="19-23", help="KST hours [start-end) in which the instance is never stopped")
    p.add_argument("--grace-min", type=float, default=30, help="idle minutes before stopping")
    p.add_argument("--interval", type=int, default=120, help="seconds between checks")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--once", action="store_true")
    main(p.parse_args())
