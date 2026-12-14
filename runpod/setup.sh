#!/usr/bin/env bash
# One-time setup of a RunPod GPU pod (also fine on any Ubuntu + NVIDIA machine).
#
# Pod: template "RunPod PyTorch 2.x" (Python 3.10+, CUDA 12), a Network Volume
# mounted at /workspace (150 GB) so data and runs survive pod restarts.
#
# Keys: create /workspace/.env first (the web terminal: `nano /workspace/.env`),
# then `chmod 600 /workspace/.env`. Lines like:
#   GITHUB_TOKEN=...        (fine-grained token, read access to the private repo)
#   ROBOFLOW_API_KEY=...
#   KAGGLE_API_TOKEN=...    (Kaggle > Settings > API Tokens > Generate New Token)
#   HF_TOKEN=...            (optional)
# This script never prints them.
#
# Run:  bash setup.sh            (setup + download no-account and keyed sources)
#       bash setup.sh --no-data  (setup only)
set -euo pipefail

WS=/workspace
REPO_URL="${REPO_URL:-https://github.com/medh767/medhanta-construction-cv-model.git}"
REPO_DIR="$WS/eaacs-ppe"
VENV="$WS/venv"
GET_DATA=1
[[ "${1:-}" == "--no-data" ]] && GET_DATA=0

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
command -v nvidia-smi >/dev/null || { echo "!! no NVIDIA driver (nvidia-smi missing): pick an OS image with NVIDIA drivers"; exit 1; }
if ! python -c "import torch" 2>/dev/null; then
  # plain Ubuntu (e.g. Hostinger GPU): CUDA 12.8 build, needed for Blackwell cards (RTX PRO 6000, RTX 5090, B200)
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi
pip install -q -r "$REPO_DIR/requirements.txt"
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF

echo "== data folders on the volume"
mkdir -p "$WS/data/raw" "$WS/data/coco" "$WS/runs"
ln -sfn "$WS/data" "$REPO_DIR/data"
ln -sfn "$WS/runs" "$REPO_DIR/runs"

if [[ "$GET_DATA" == "1" ]]; then
  echo "== downloads (product sources; keyed ones are skipped if the key is missing)"
  cd "$REPO_DIR"
  python scripts/download_all.py --use product
fi

cat <<EOF

Setup done. Next (see README "Run on RunPod"):
  . $VENV/bin/activate && cd $REPO_DIR
  python scripts/convert_to_coco.py --all
  python scripts/merge_and_split.py --out data/merged --commercial-only
  python train/train_rfdetr.py --data data/merged --output runs/smoke --epochs 1 --variant small --resolution 512
EOF
