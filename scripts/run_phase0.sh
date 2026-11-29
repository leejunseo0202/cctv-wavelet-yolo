#!/usr/bin/env bash
# Phase 0 of the experiment plan. Run inside tmux on the GPU server after setup_server.sh.
#
#   bash scripts/run_phase0.sh            # E0-1..E0-4, E0-6 (no training, ~1 h)
#   bash scripts/run_phase0.sh --train    # + E0-5: YOLOv8n on subset vs. full data (~1-2 days)
#
# Expected checkpoints (copy from the course-project server / your PC):
#   weights/proposed_ratio0.4.pt     <- checkpoints/wavelet_v3_P5/weights/best.pt
#   weights/proposed_scene_run.pt    <- results/wavelet_v4_scene_based/weights/best.pt
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
DEVICE="${DEVICE:-0}"
TRAIN=0
[ "${1:-}" = "--train" ] && TRAIN=1
mkdir -p logs results/phase0

run() {  # run <log name> <command...>; keep going if one step fails
    local name="$1"; shift
    printf '\n\033[1;34m==> %s\033[0m  (log: logs/%s.log)\n' "$name" "$name"
    if "$@" 2>&1 | tee "logs/$name.log"; then echo "[ok] $name"; else echo "[FAILED] $name"; fi
}

# E0-1, E0-2: test-time probes of the trained wavelet models
weights=()
[ -f weights/proposed_ratio0.4.pt ] && weights+=("proposed=weights/proposed_ratio0.4.pt")
[ -f weights/proposed_scene_run.pt ] && weights+=("scene_run=weights/proposed_scene_run.pt")
if ((${#weights[@]})); then
    run E0-1_2_probe python scripts/phase0_probe.py --weights "${weights[@]}" \
        --scene-priors configs/scene_priors_course.json --device "$DEVICE" --out results/phase0
else
    echo "[skip] E0-1/E0-2: no checkpoints in weights/"
fi

# E0-3: 2D heatmaps vs. horizontal split (small objects, then all objects for comparison)
run E0-3_heatmaps python scripts/scene_heatmaps.py --out results/phase0/heatmaps
run E0-3_heatmaps_all python scripts/scene_heatmaps.py --all-objects \
    --prior-out data/priors/heatmap_all.npz --out results/phase0/heatmaps_all --overlay-dir ""

# E0-4: view changes per camera and date
run E0-4_views python scripts/check_views.py

# E0-6: split statistics (splits were created by setup_server.sh; re-running is cheap)
run E0-6_splits python scripts/make_splits.py

# E0-5: does the 1/5 subset rank models like the full data? (same recipe, 30 epochs)
if ((TRAIN)); then
    run E0-5_subset python scripts/train.py --model yolov8n.pt --name E0-5_v8n_subset \
        --data data/splits/data_subset.yaml --epochs 30 --batch 32 --device "$DEVICE" --project runs/phase0
    run E0-5_full python scripts/train.py --model yolov8n.pt --name E0-5_v8n_full \
        --data data/data.yaml --epochs 30 --batch 32 --device "$DEVICE" --project runs/phase0
    for r in E0-5_v8n_subset E0-5_v8n_full; do
        cp "runs/phase0/$r/results.csv" "results/phase0/$r.csv" 2>/dev/null || true
    done
fi

printf '\nPhase 0 done. Commit results/phase0/ and configs/splits/ (not outputs/: it contains dataset images).\n'
