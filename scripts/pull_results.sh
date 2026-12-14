#!/usr/bin/env bash
# Copy the small results of a GPU run to this (training-control) server, and raise an alert
# when the run needs a person (review R8). Never copies images or datasets.
#
#   scripts/pull_results.sh <host> <port> <run-name> [dest-root]
#     host       GPU box, e.g. root@<gpu-ip> (an ssh key must already work: no passwords here)
#     port       its ssh port
#     run-name   folder name under dest-root, e.g. poc-2026-12
#     dest-root  default /root/eaacs-ppe-results
#
# Cron (every 15 min; flock keeps runs from piling up):
#   */15 * * * * flock -n /tmp/eaacs-pull.lock /root/eaacs-ppe/scripts/pull_results.sh root@<gpu-ip> <port> <run> >> /root/eaacs-ppe-results/<run>.pull.log 2>&1
#
# What it copies (from /workspace on the GPU box):
#   runs/: log, markers (HEARTBEAT STAGE PREFLIGHT_READY NOISE_DECISION_NEEDED RUN_DONE RUN_FAILED),
#          .stages/, preflight/, audit/ (class list + contact sheets), smoke/ reports, select_*/,
#          final/ (reports, thresholds, model.pth, model.onnx), teacher thresholds, epoch_times,
#          eaacs_run.json, pip_freeze.txt, gpu.txt, code_version.txt, crops_*/best.pt + history
#   last.ckpt of the two long trainings (rfdetr_l_1024, rfdetr_l_1024_refine) once an hour only,
#   and only while this server has > MIN_FREE_GB (default 25) free; each file is ~1-2 GB and is
#   overwritten in place
#   data/: split_map.json, class_map_overrides.yaml, coco/*.json (annotations, pseudo-labels),
#          coco_reports/, base|clean|refine/*/_annotations.coco.json + split_report.json,
#          noise/*/report.json, flagged.json, decision.json
#
# Alerts: <dest>/ALERT (text) is written when the run failed, finished, waits at a gate, or the
# heartbeat / log is older than 30 min. If ALERT_CMD is set, it runs once per new alert with the
# text on stdin (e.g. a mail or chat command; keep secrets out of the crontab line).
set -uo pipefail

HOST=${1:?usage: pull_results.sh <host> <port> <run-name> [dest-root]}
PORT=${2:?port}
RUN=${3:?run-name}
ROOT=${4:-/root/eaacs-ppe-results}
DEST=$ROOT/$RUN
REMOTE=${REMOTE_WS:-/workspace}
STALE_MIN=${STALE_MIN:-30}
MIN_FREE_GB=${MIN_FREE_GB:-25}
mkdir -p "$DEST"
SSH="ssh -p $PORT -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30"
now() { date -u +%FT%TZ; }
SRC="$HOST:$REMOTE"
[[ "$HOST" == "--local" ]] && SRC=$REMOTE   # tests only: REMOTE_WS is a local folder

rs() {  # rs <rsync args...>: small files only, keep going on vanished files
  rsync -a --prune-empty-dirs --partial -e "$SSH" "$@"
  local rc=$?
  [[ $rc -eq 0 || $rc -eq 24 ]] || echo "$(now) rsync exit $rc"
  return 0
}

echo "$(now) pull $HOST:$PORT -> $DEST"
if [[ "$HOST" != "--local" ]] && ! $SSH "$HOST" true 2>/dev/null; then
  echo "$(now) GPU box not reachable"
  echo "$(now) GPU box $HOST port $PORT not reachable (stopped, deleted, or network)" > "$DEST/UNREACHABLE"
  exit 0
fi
rm -f "$DEST/UNREACHABLE"

# ---- markers: delete the local copies first (rsync has no --delete here), so a marker the box
# removed (PREFLIGHT_READY after GO, RUN_FAILED after a restart) cannot mask newer alerts (re-check B1);
# the ones that still exist on the box come straight back with the next rsync
rm -f "$DEST/runs/"{PREFLIGHT_READY,NOISE_DECISION_NEEDED,RUN_DONE,RUN_FAILED,GO,RECHECK,ABORT,NOISE_ACCEPT,NOISE_IGNORE}

# ---- runs/ (no images except the audit contact sheets; no checkpoints except below)
rs --include='*/' \
   --include='run_large.log' --include='HEARTBEAT' --include='STAGE' --include='PREFLIGHT_READY' \
   --include='NOISE_DECISION_NEEDED' --include='RUN_DONE' --include='RUN_FAILED' \
   --include='pip_freeze.txt' --include='gpu.txt' --include='code_version.txt' \
   --include='.stages/**' --include='preflight/**' --include='audit/**' \
   --include='*.json' --include='*.txt' --include='*.csv' --include='*.yaml' \
   --include='final/model.pth' --include='final/*.onnx' --include='final/*.onnx.data' \
   --include='crops_*/best.pt' \
   --exclude='*' "$SRC/runs/" "$DEST/runs/"

# ---- resume points of the long trainings, hourly (large files), only with room on this disk
stamp=$DEST/.last_ckpt_pull
free_gb=$(df -BG --output=avail "$DEST" | tail -1 | tr -dc 0-9)
if [[ ! -f "$stamp" || -n "$(find "$stamp" -mmin +55 2>/dev/null)" ]]; then
  if (( free_gb > MIN_FREE_GB )); then
    rs --include='rfdetr_l_1024/' --include='rfdetr_l_1024_refine/' --include='rfdetr_l_1024*/last.ckpt' \
       --exclude='*' "$SRC/runs/" "$DEST/runs/"
  else
    echo "$(now) only ${free_gb} GB free here: last.ckpt not pulled"
  fi
  touch "$stamp"
fi

# ---- data/: annotations, split map, noise data; never images
rs --include='*/' \
   --include='split_map.json' --include='class_map_overrides.yaml' \
   --include='coco/*.json' --include='coco_refine/*.json' --include='coco_reports/*.json' \
   --include='base/**/_annotations.coco.json' --include='clean/**/_annotations.coco.json' \
   --include='refine/**/_annotations.coco.json' --include='*/split_report.json' \
   --include='noise/*/report.json' --include='noise/*/flagged.json' --include='noise/decision.json' \
   --exclude='*' "$SRC/eaacs-ppe/data/" "$DEST/data/"

# ---- alerts
R=$DEST/runs
msg=""
if [[ -f "$R/RUN_FAILED" ]]; then
  msg="RUN FAILED: $(cat "$R/RUN_FAILED"). Last log lines:
$(tail -n 30 "$R/run_large.log" 2>/dev/null)"
elif [[ -f "$R/RUN_DONE" ]]; then
  msg="RUN DONE: $(cat "$R/RUN_DONE"). Results in $DEST/runs/final. Delete the GPU instance now (idle GPUs still cost)."
elif [[ -f "$R/PREFLIGHT_READY" ]]; then
  msg="WAITING AT THE GO GATE (no GPU work, box still paid):
$(cat "$R/PREFLIGHT_READY")"
elif [[ -f "$R/NOISE_DECISION_NEEDED" ]]; then
  msg="WAITING: the noise check would remove > 15% of a class. See $R/NOISE_DECISION_NEEDED; then on the box: touch /workspace/runs/NOISE_ACCEPT or NOISE_IGNORE"
else
  for f in HEARTBEAT run_large.log; do
    if [[ -f "$R/$f" && -n "$(find "$R/$f" -mmin +"$STALE_MIN" 2>/dev/null)" ]]; then
      msg="${msg}STALE: runs/$f not updated for > $STALE_MIN min (stage $(cat "$R/STAGE" 2>/dev/null)).
"
    fi
  done
fi
if [[ -n "$msg" ]]; then
  if [[ ! -f "$DEST/ALERT" ]] || ! diff -q <(printf '%s\n' "$msg") "$DEST/ALERT" >/dev/null; then
    printf '%s\n' "$msg" > "$DEST/ALERT"
    echo "$(now) NEW ALERT: $(head -n 1 "$DEST/ALERT")"
    if [[ -n "${ALERT_CMD:-}" ]]; then bash -c "$ALERT_CMD" < "$DEST/ALERT" || echo "$(now) ALERT_CMD failed"; fi
  fi
else
  rm -f "$DEST/ALERT"
fi
echo "$(now) pull done; stage $(cat "$R/STAGE" 2>/dev/null); $(du -sh "$DEST" | cut -f1) on disk"
