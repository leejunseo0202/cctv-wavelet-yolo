#!/usr/bin/env bash
# One-time setup of a GPU server (tested target: vast.ai PyTorch template, CUDA 12.x).
# Safe to re-run: finished steps are skipped.
#
#   bash scripts/setup_server.sh                      # environment only
#   python scripts/extract_aihub.py <zips> --dest /workspace/raw --delete   # AI Hub zips -> raw/
#   AIHUB_IMAGES=/workspace/raw/images AIHUB_LABELS=/workspace/raw/labels \
#       bash scripts/setup_server.sh                  # + conversion, scene priors, splits
#
# Environment variables
#   DATA_DIR      converted dataset root            (default: <repo>/data)
#   AIHUB_IMAGES  extracted AI Hub image folder     (needed once, for conversion; keep it:
#                 the converted dataset symlinks into it unless COPY_IMAGES=1)
#   AIHUB_LABELS  extracted AI Hub JSON label folder
#   COPY_IMAGES=1 copy images instead of symlinking (if the raw folder will be deleted)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$(realpath -m "${DATA_DIR:-$REPO/data}")"
cd "$REPO"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn] %s\033[0m\n' "$*"; }

step "1/6 System check"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
else
    warn "nvidia-smi not found: no GPU visible"
fi
python --version
df -h "$REPO" | tail -1 | awk '{print "disk free: " $4 " of " $2}'

step "2/6 System packages (tmux, unzip)"
missing=()
for p in tmux unzip; do command -v "$p" >/dev/null || missing+=("$p"); done
if ((${#missing[@]})); then
    if [ "$(id -u)" = 0 ]; then
        apt-get update -qq && apt-get install -y -qq "${missing[@]}"
    else
        warn "please install: ${missing[*]}"
    fi
else
    echo "ok"
fi

step "3/6 Python packages"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, 'cuda ok')" \
    || warn "torch without CUDA: install a CUDA build of torch first (see README)"
pip install -q -r requirements.txt
python - <<'EOF'
import torch, ultralytics, wavelet_yolo
from ultralytics.nn.tasks import DetectionModel
m = DetectionModel("configs/yolov8n-p2-wavelet.yaml", verbose=False)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m.to(dev).eval()
with torch.no_grad():
    m(torch.zeros(1, 3, 384, 640, device=dev))
print(f"ultralytics {ultralytics.__version__}: wavelet model forward ok on {dev} "
      f"({sum(p.numel() for p in m.parameters()) / 1e6:.3f}M params)")
EOF

step "4/6 Dataset conversion"
if [ -d "$DATA_DIR/images/train" ] && [ -n "$(ls -A "$DATA_DIR/images/train" 2>/dev/null | head -1)" ]; then
    echo "found $DATA_DIR/images/train, skipping conversion"
elif [ -n "${AIHUB_IMAGES:-}" ] && [ -n "${AIHUB_LABELS:-}" ]; then
    python scripts/prepare_dataset.py --images "$AIHUB_IMAGES" --labels "$AIHUB_LABELS" --out "$DATA_DIR" \
        ${COPY_IMAGES:+--copy}
else
    warn "no converted dataset and AIHUB_IMAGES / AIHUB_LABELS not set."
    cat <<'EOF'
    Download the AI Hub dataset (교통문제 해결을 위한 CCTV 교통 영상(시내도로), 교통안전(Bbox):
    images + labels, Training + Validation), extract the zips with
      python scripts/extract_aihub.py <zips> --dest /workspace/raw --delete
    then re-run:
      AIHUB_IMAGES=/workspace/raw/images AIHUB_LABELS=/workspace/raw/labels bash scripts/setup_server.sh
EOF
    exit 0
fi

step "5/6 data/data.yaml (absolute path)"
python - "$DATA_DIR" <<'EOF'
import sys, yaml
root = sys.argv[1]
names = yaml.safe_load(open("configs/data.yaml", encoding="utf-8"))["names"]
cfg = {"path": root, "train": f"{root}/images/train", "val": f"{root}/images/val", "names": names}
yaml.safe_dump(cfg, open(f"{root}/data.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
print(f"wrote {root}/data.yaml")
EOF
[ "$DATA_DIR" = "$REPO/data" ] || ln -sfn "$DATA_DIR" "$REPO/data"

step "6/6 Scene priors and splits (subset, camera hold-out, S-tune)"
# configs/scene_priors_course.json (course project) was computed from mis-scaled 720p labels.
if [ -f configs/scene_priors.json ]; then
    echo "found configs/scene_priors.json, keeping it"
else
    python scripts/compute_scene_priors.py --labels "$DATA_DIR/labels/train" --out configs/scene_priors.json
fi
python scripts/make_splits.py --data-root "$DATA_DIR" --out "$DATA_DIR/splits"

cat <<EOF

Setup done.
  - Commit configs/scene_priors.json and configs/splits/*.json (they define the experiments).
  - Put the course-project checkpoints in $REPO/weights/ (see README "Phase 0").
  - Run Phase 0 inside tmux:   tmux new -s p0   then   bash scripts/run_phase0.sh
  - One training process per GPU (--device 0 / --device 1 ...); DDP is not supported.
EOF
