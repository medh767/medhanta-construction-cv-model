#!/usr/bin/env bash
# One-time setup of the GPU machine (Hostinger GPU plain Ubuntu 24.04, RunPod, any Ubuntu + NVIDIA).
#
# Checks first (review R8): NVIDIA driver >= 570 (Blackwell cards such as the RTX PRO 6000 need it
# with the CUDA 12.8 torch build); stops otherwise, before anything is installed or paid for.
# Adds a 16 GB swap file when the machine has no swap: 12 data workers with 1184 px batches can
# touch the 32 GB RAM limit, and one OOM-killed worker ends the run.
#
# Keys: create /workspace/.env first (the web terminal: `nano /workspace/.env`),
# then `chmod 600 /workspace/.env`. Lines like:
#   GITHUB_TOKEN=...        (fine-grained token, read access to the private repo)
#   ROBOFLOW_API_KEY=...
#   KAGGLE_API_TOKEN=...    (Kaggle > Settings > API Tokens > Generate New Token)
#   HF_TOKEN=...            (optional)
# This script never prints them.
#
# Run:  bash setup.sh   (setup only; the data is downloaded by runpod/run_large.sh; --no-data is accepted)
set -euo pipefail

WS=/workspace
REPO_URL="${REPO_URL:-https://github.com/medh767/medhanta-construction-cv-model.git}"
REPO_DIR="$WS/eaacs-ppe"
VENV="$WS/venv"
MIN_DRIVER=570
SWAP_GB=16

echo "== NVIDIA driver (need >= $MIN_DRIVER)"
command -v nvidia-smi >/dev/null || { echo "!! no NVIDIA driver (nvidia-smi missing): pick an OS image with NVIDIA drivers"; exit 1; }
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [[ -z "$drv" || "${drv%%.*}" -lt "$MIN_DRIVER" ]]; then
  echo "!! NVIDIA driver ${drv:-unknown} is older than $MIN_DRIVER: install a newer driver (or pick another image) first"
  exit 1
fi

echo "== swap"
if [[ -z "$(swapon --show --noheadings 2>/dev/null)" ]]; then
  if [[ ! -f /swapfile ]]; then
    fallocate -l "${SWAP_GB}G" /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=$((SWAP_GB * 1024)) status=none
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
  fi
  if swapon /swapfile 2>/dev/null; then
    grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
    echo "swap on: $(swapon --show --noheadings)"
  else
    echo "!! could not turn on swap (container?): the run continues without it; keep --num-workers at 12"
  fi
else
  echo "swap already on: $(swapon --show --noheadings | tr '\n' ' ')"
fi

if [[ -f "$WS/.env" ]]; then
  chmod 600 "$WS/.env"
  set -a; . "$WS/.env"; set +a
fi

echo "== system packages"
if command -v apt-get >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq git p7zip-full libarchive-tools unzip libgl1 libglib2.0-0 tmux rsync \
    python3-venv python3-pip python3-dev build-essential >/dev/null
  apt-get install -y -qq unrar >/dev/null 2>&1 || apt-get install -y -qq unrar-free >/dev/null 2>&1 || true
fi

echo "== code"
if [[ ! -d "$REPO_DIR/.git" ]]; then
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    # token is read by the credential helper at run time; it is not on the command line
    git -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' \
      clone "$REPO_URL" "$REPO_DIR"
  else
    git clone "$REPO_URL" "$REPO_DIR"   # works if the repo is public or an SSH key is set up
  fi
else
  git -C "$REPO_DIR" pull --ff-only || true
fi

echo "== python env ($VENV)"
if [[ ! -d "$VENV" ]]; then
  python3 -m venv --system-site-packages "$VENV"   # reuse the image's torch + CUDA
fi
. "$VENV/bin/activate"
pip install -q --upgrade pip
if ! python -c "import torch" 2>/dev/null; then
  # plain Ubuntu (e.g. Hostinger GPU): CUDA 12.8 build, needed for Blackwell cards (RTX PRO 6000, RTX 5090, B200)
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi
pip install -q -r "$REPO_DIR/requirements.txt"
python - <<'EOF'
import sys
from importlib.metadata import version
import torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda", ok, torch.cuda.get_device_name(0) if ok else "", "| rfdetr", version("rfdetr"))
if not ok:
    sys.exit("!! torch cannot see the GPU: check the driver and the CUDA 12.8 torch build")
EOF

echo "== data folders on the volume"
mkdir -p "$WS/data/raw" "$WS/data/coco" "$WS/runs"
ln -sfn "$WS/data" "$REPO_DIR/data"
ln -sfn "$WS/runs" "$REPO_DIR/runs"

cat <<EOF

Setup done. Next (README "Run on the GPU box"):
  tmux new -s work
  bash $REPO_DIR/runpod/run_large.sh
EOF
