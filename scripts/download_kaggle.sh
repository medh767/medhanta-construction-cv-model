#!/usr/bin/env bash
# Download a Kaggle dataset source into data/raw/<id>/ and unzip it.
# Needs the owner's Kaggle account: export KAGGLE_USERNAME and KAGGLE_KEY
# (from kaggle.com > Settings > API > Create New Token). Never type the key
# on the command line; put it in /workspace/.env (see runpod/setup.sh).
#
#   scripts/download_kaggle.sh hard_hat_kaggle_andrewmvd andrewmvd/hard-hat-detection
#   (scripts/download_all.py calls this with the slug from sources.yaml)
set -euo pipefail

id="${1:?usage: download_kaggle.sh <source_id> <owner/dataset-slug> [raw_root]}"
slug="${2:?usage: download_kaggle.sh <source_id> <owner/dataset-slug> [raw_root]}"
raw_root="${3:-data/raw}"

if [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
  echo "missing KAGGLE_USERNAME / KAGGLE_KEY (see README 'Accounts and keys')" >&2
  exit 2
fi
command -v kaggle >/dev/null || { echo "pip install kaggle" >&2; exit 2; }

dest="${raw_root}/${id}"
mkdir -p "${dest}"
kaggle datasets download -d "${slug}" -p "${dest}" --unzip
printf '{"id": "%s", "kaggle": "%s", "downloaded_utc": "%s"}\n' \
  "${id}" "${slug}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${dest}/SOURCE.json"
echo "${id}: done -> ${dest}"
