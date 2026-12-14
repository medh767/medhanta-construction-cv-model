#!/usr/bin/env bash
# The whole max-accuracy round on one GPU box, unattended except for ONE planned stop (the GO gate).
# Recipe and reasons: docs/REVIEW-plan-2026-12-14.md (R1-R9, O1-O6, O8).
#
#   bash runpod/run_large.sh              # run every stage not done yet (rerun = continue)
#   RECHECK=1 bash runpod/run_large.sh    # after a preflight failure was fixed: redo convert..preflight
#   LINK_DIST=8 RECHECK=1 bash ...        # if preflight says cross-source linking moved too much to test
#   POC=0 bash runpod/run_large.sh        # all classes instead of the 4-item entry-gate POC
#   WITH_YOLO=1 bash runpod/run_large.sh  # YOLO26-L comparison at the end (owner 14 Dec 2026: left out)
#
# POC (owner 14 Dec 2026): entry-gate items helmet, vest, footwear (closed vs open / bare feet),
# gloves (+ bare hands, + person). Sources fixed below; one may leave only by a written decision.
#
# Stages (each writes runs/.stages/<stage>.done)
#   download     POC sources; a failed or key-less download STOPS the run (R5)
#   licences     licence inside each download; the Ultralytics zip is re-read too (R5)
#   convert      data/coco/<id>.json + data/coco_reports/<id>.json (raw class list)
#   audit        helmet-box check SHEL5K vs Hard Hat Workers, automatic remap (R4); footwear / gloves
#                class list + 100-box contact sheets per source x class (R3)    [CPU]
#   split        first merge, human labels only -> data/base + data/split_map.json (R6)
#   preflight    hard failures: missing / non-commercial source, unmapped classes, Ultralytics
#                licence text, too few train boxes, train share < 70% after linking (R5, B3)
#   smoke        Large@1024, 300 images, 1 epoch, batch 16, predict, evaluate, ONNX export;
#                measured speed -> runs/smoke/estimate.txt (R9); then, on small inputs, every
#                later script once: pseudo-labels, clean merge, select / thresholds / report,
#                crops (re-check S2)
#   go           PAUSE: writes runs/PREFLIGHT_READY and waits for runs/GO (no GPU work meanwhile)
#   noise        footwear + gloves noise check, 2-fold CV, Medium@1024 (R5)
#   noise_gate   stop and wait if the verdicts would remove > 15% of any POC class (R5, S3)
#   teacher_*    helmet, vest, footwear, gloves teachers (Medium@1024, 15 epochs) + calibrate + apply;
#                person from the stock COCO RF-DETR Large (R1); a teacher that finds almost
#                nothing at precision 0.95 stops the run (S1)
#   clean        data/clean: pseudo-labels, same split map, --blank-ignore, rare-class repeats (R1, O3)
#   large        RF-DETR Large@1024, 50 epochs, cosine, batch 16, EMA, mild aug, no early stop (R2, O4)
#   select_main  best of best_total / best_ema / last_ema on valid by evaluate.py (R7)
#   refine       student relabels, 15 epochs at low LR, same split map (O5); select again
#   final        thresholds on valid (precision >= 0.95), test report with 95% CI, flip-TTA check (R7, O6)
#   export       ONNX at 1024, ONNX-vs-torch AP check (report only), CPU latency (R7, B4)
#   crops        feet / hands crop classifiers (eva02_small, MIT) + per-person scores (O2)
#   yolo         only with WITH_YOLO=1 (comparison, AGPL; scored by evaluate.py)
#
# Markers for the puller (scripts/pull_results.sh on the training server): runs/HEARTBEAT (every
# 5 min), runs/STAGE, runs/PREFLIGHT_READY, runs/NOISE_DECISION_NEEDED, and at the end
# runs/RUN_DONE or runs/RUN_FAILED ("stage=<name> code=<exit code>").
# Gate files a person creates (ssh): runs/GO, runs/RECHECK, runs/NOISE_ACCEPT, runs/NOISE_IGNORE, runs/ABORT.
set -euo pipefail

main() {  # the whole file is read before it runs, so a `git pull` at the gate cannot change a running copy
WS=${WS:-/workspace}
REPO=$WS/eaacs-ppe
RUNS=$WS/runs
STAGES=$RUNS/.stages
LOG=$RUNS/run_large.log
POC=${POC:-1}
WITH_YOLO=${WITH_YOLO:-0}
PRICE=${PRICE:-0.78}
LINK_DIST=${LINK_DIST:-6}   # pHash distance that links images across sources into one split (B3)
MAX_NOISE_DROP=${MAX_NOISE_DROP:-0.15}
# Plan knobs (owner 14 Dec 2026 chose "B + helmet trim" after the smoke stage measured 4.3 img/s on an
# RTX 5090): defaults below are the full reviewed plan; the README shows the B values.
SKIP_NOISE=${SKIP_NOISE:-0}            # 1 = no noise check (labels checked by eye on the audit sheets)
TEACHER_RES=${TEACHER_RES:-1024}
TEACHER_EPOCHS=${TEACHER_EPOCHS:-15}
LARGE_EPOCHS=${LARGE_EPOCHS:-50}
REFINE_EPOCHS=${REFINE_EPOCHS:-15}     # 0 = no refinement pass
TRAIN_CAP=${TRAIN_CAP:-}               # e.g. hf_keremberke_hardhat:4000 (train images per source)

# ---- dataset choice (owner 14 Dec 2026; configs/sources.yaml) ----
CORE_SOURCES="ultralytics_construction_ppe,hard_hat_workers,hf_keremberke_hardhat,kaggle_css_snehilsanyal"
OPTIONAL_SOURCES="shel5k"   # manual Mendeley download: used if present in data/raw/shel5k, else reported
PROBATION="rf_shoes_barefoot,rf_safety_shoes_ljsov,rf_glove_6wnaj,hf_keremberke_ppe"
POC_SOURCES="$CORE_SOURCES,$OPTIONAL_SOURCES,$PROBATION"
SOURCE_CLASSES="rf_shoes_barefoot:safety_shoes+improper_footwear;rf_safety_shoes_ljsov:safety_shoes+improper_footwear;rf_glove_6wnaj:gloves+no_gloves;hf_keremberke_ppe:safety_shoes+improper_footwear+gloves+no_gloves"
KEEP="helmet,no_helmet,vest,safety_shoes,improper_footwear,gloves,no_gloves,person"
TEACHER_GROUPS="helmet vest footwear gloves"
CV_GROUPS="footwear gloves"
REPEAT="improper_footwear,gloves,no_gloves"
MIN_BOXES="improper_footwear=1500,gloves=2000"
if [[ "$POC" != "1" ]]; then
  SOURCE_CLASSES=""; KEEP=""; PROBATION=""
  TEACHER_GROUPS="helmet vest footwear gloves eye ear mask harness"
  CV_GROUPS="helmet vest footwear gloves eye harness ear mask"
fi
ALL_CLASSES="helmet,no_helmet,safety_shoes,improper_footwear,vest,harness,eye_protection,ear_protection,mask,gloves,no_gloves,person"
EVAL_CLASSES=${KEEP:-$ALL_CLASSES}

mkdir -p "$STAGES"
cd "$REPO"
exec > >(tee -a "$LOG") 2>&1
exec 9>"$RUNS/.lock"
flock -n 9 || { echo "!! another run_large.sh is running on this box"; exit 1; }
CURRENT=start
HB_PID=""
rm -f "$RUNS/RUN_DONE" "$RUNS/RUN_FAILED"
trap on_exit EXIT
[[ -f "$WS/.env" ]] && { set -a; . "$WS/.env"; set +a; }
. "$WS/venv/bin/activate"
MAIN_PID=$$
( exec 9>&-
  while kill -0 "$MAIN_PID" 2>/dev/null; do   # stops when the run dies, so a stale HEARTBEAT means trouble
    { date -u +%FT%TZ; echo "stage=$(cat "$RUNS/STAGE" 2>/dev/null)";
      nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true; } > "$RUNS/HEARTBEAT.tmp"
    mv "$RUNS/HEARTBEAT.tmp" "$RUNS/HEARTBEAT"
    sleep 300
  done ) &
HB_PID=$!

echo "== run_large.sh start $(date -u +%F' '%H:%M) UTC, code $(git rev-parse --short HEAD), POC=$POC, LINK_DIST=$LINK_DIST"
git rev-parse HEAD > "$RUNS/code_version.txt"
pip freeze > "$RUNS/pip_freeze.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUNS/gpu.txt" || true

if [[ "${RECHECK:-0}" == "1" ]]; then
  [[ -f "$STAGES/go.done" ]] && { echo "!! RECHECK after GO is not allowed (the split map is in use)"; exit 1; }
  rm -f "$STAGES"/{convert,audit,split,preflight}.done
fi

MERGE_COMMON=(--commercial-only --split-map data/split_map.json --link-dist "$LINK_DIST")
[[ -n "$TRAIN_CAP" ]] && MERGE_COMMON+=(--max-train "$TRAIN_CAP")
[[ "$POC" == "1" ]] && MERGE_COMMON+=(--sources "$POC_SOURCES" --keep-classes "$KEEP" --source-classes "$SOURCE_CLASSES")

stage download   do_download
stage licences   do_licences
stage convert    do_convert
stage audit      do_audit
stage split      do_split
stage preflight  do_preflight
stage smoke      do_smoke
stage go         do_gate
if [[ "$SKIP_NOISE" != "1" ]]; then
  stage noise      do_noise
  stage noise_gate do_noise_gate
fi
load_noise_decision
for g in $TEACHER_GROUPS; do stage "teacher_$g" teacher_one "$g"; done
stage teacher_person teacher_person
stage clean       do_clean
stage large       do_large
stage select_main do_select_main
if [[ "$REFINE_EPOCHS" != "0" ]]; then stage refine do_refine; fi
stage final       do_final
stage export      do_export
stage crops       do_crops
stage yolo        do_yolo
CURRENT=all
echo "== ALL DONE. Model: $RUNS/final/model.pth (+ model.onnx, thresholds.json, operating_point.json)"
}

# ------------------------------------------------------------------ plumbing
on_exit() {
  local rc=$?
  [[ -n "${HB_PID:-}" ]] && kill "$HB_PID" 2>/dev/null || true
  local utc; utc=$(date -u +%FT%TZ)
  if [[ $rc -eq 0 && "$CURRENT" == "all" ]]; then
    printf 'stage=all code=0 utc=%s\n' "$utc" > "$RUNS/RUN_DONE"
    echo "== RUN_DONE $utc. After the last pull: DELETE THE INSTANCE in the panel (idle GPUs still cost)."
  else
    printf 'stage=%s code=%s utc=%s\n' "$CURRENT" "$rc" "$utc" > "$RUNS/RUN_FAILED"
    echo "== RUN_FAILED in stage $CURRENT (exit $rc) at $utc. Fix, then rerun the same command: done stages are skipped."
  fi
  if command -v runpodctl >/dev/null && [[ -n "${RUNPOD_POD_ID:-}" && "${NO_AUTOSTOP:-0}" != "1" ]]; then
    runpodctl stop pod "$RUNPOD_POD_ID" || true
  fi
}

stage() {  # stage <name> <command...>
  local name=$1; shift
  if [[ -f "$STAGES/$name.done" ]]; then echo "== $name: already done"; return; fi
  CURRENT=$name
  echo "$name" > "$RUNS/STAGE"
  echo "== $name: start $(date -u +%H:%M) UTC"
  "$@"
  touch "$STAGES/$name.done"
  echo "== $name: done $(date -u +%H:%M) UTC"
}

best_ckpt() {  # best_ckpt <run dir>: the trainer's own pick, for intermediate models (teachers, folds, smoke)
  local d=$1 f
  for f in checkpoint_best_total.pth checkpoint_best_ema.pth last_ema.pth last.ckpt; do
    [[ -f "$d/$f" ]] && { echo "$d/$f"; return 0; }
  done
  echo "!! no checkpoint in $d" >&2
  return 1
}

train() {  # train <data> <out> [args]: fixed batch 16, 12 workers, no early stopping; resumes from last.ckpt
  local data=$1 out=$2; shift 2
  local resume=()
  [[ -f "$out/last.ckpt" ]] && resume=(--resume "$out/last.ckpt")
  python train/train_rfdetr.py --data "$data" --output "$out" --batch-size "${BATCH:-16}" --grad-accum "${ACCUM:-1}" \
    --num-workers 12 --no-early-stopping "$@" "${resume[@]}"
}

selected() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['weights'])" "$1"; }

wait_for() {  # wait_for <message> <file...>: print the message every 10 min until one file exists (-> GOT)
  local msg=$1; shift
  local n=0 f
  while true; do
    for f in "$@"; do [[ -f "$RUNS/$f" ]] && { echo "== found runs/$f"; GOT=$f; return 0; }; done
    [[ -f "$RUNS/ABORT" ]] && { echo "== runs/ABORT found: stopping (remove it before a rerun)"; exit 10; }
    if (( n % 10 == 0 )); then
      echo "== WAITING $(date -u +%H:%M) UTC (no GPU work; the idle box still costs about \$$PRICE/h): $msg"
    fi
    n=$((n + 1))
    sleep 60
  done
}

source_list() {  # every converted source (POC=0)
  ls data/coco/*.json | grep -v '\.pseudo\.json$' | xargs -n1 basename | sed 's/\.json$//' | paste -sd,
}

# ------------------------------------------------------------------ data stages
do_download() {
  if [[ "$POC" == "1" ]]; then
    python scripts/download_all.py --only ${POC_SOURCES//,/ }
  else
    python scripts/download_all.py --use product
  fi
}

do_licences() { python scripts/check_licences.py --ids ultralytics_construction_ppe; }

do_convert() { python scripts/convert_to_coco.py --all; }

do_audit() {
  python scripts/audit_labels.py helmet-iou --a shel5k --b hard_hat_workers
  if python -c "import json,sys; sys.exit(0 if json.load(open('runs/audit/helmet_iou.json')).get('remap') else 1)"; then
    echo "helmet boxes: SHEL5K remapped (data/class_map_overrides.yaml); converting shel5k again"
    python scripts/convert_to_coco.py --source shel5k
  fi
  local srcs=$POC_SOURCES
  [[ "$POC" == "1" ]] || srcs=$(source_list)
  python scripts/audit_labels.py footwear --sources "$srcs"
}

do_split() {
  [[ -f "$STAGES/go.done" ]] && { echo "!! the split map is in use after GO; not rebuilding it"; return 1; }
  rm -f data/split_map.json
  rm -rf data/base
  python scripts/merge_and_split.py --out data/base --no-pseudo "${MERGE_COMMON[@]}"
}

do_preflight() {
  local srcs=$POC_SOURCES opt=$OPTIONAL_SOURCES
  [[ "$POC" == "1" ]] || { srcs=$(source_list); opt=""; }
  python scripts/preflight.py --sources "$srcs" --optional "$opt" --source-classes "$SOURCE_CLASSES" \
    --keep-classes "$KEEP" --min-boxes "$MIN_BOXES" --licence-ids ultralytics_construction_ppe
}

do_smoke() {
  rm -rf data/smoke runs/smoke
  python scripts/make_subset.py --src data/base --out data/smoke --n 300
  python train/train_rfdetr.py --data data/smoke --output runs/smoke/train --variant large --resolution 1024 \
    --epochs 1 --batch-size "${BATCH:-16}" --grad-accum "${ACCUM:-1}" --num-workers 12 --no-early-stopping
  local w; w=$(best_ckpt runs/smoke/train)
  python eval/evaluate.py detector --gt data/smoke/test/_annotations.coco.json --weights "$w" \
    --out runs/smoke/eval --slice-by
  python train/export_onnx.py --weights "$w" --out runs/smoke/onnx --resolution 1024
  python eval/evaluate.py detector --gt data/smoke/test/_annotations.coco.json \
    --weights "$(cat runs/smoke/onnx/onnx_path.txt)" --out runs/smoke/eval_onnx --slice-by
  smoke_later_stages "$w"
  python scripts/estimate_hours.py --smoke runs/smoke --base data/base --price "$PRICE" --probation "$PROBATION" \
    --repeat-classes "$REPEAT"
}

smoke_later_stages() {  # re-check S2: every script that only runs after GO, once, on small inputs (~5 min)
  local w=$1 S=runs/smoke r
  rm -rf data/smoke_teacher data/smoke_coco data/smoke_merge data/smoke_crops
  echo "-- smoke: pseudo-labels (gloves group, 50 valid / 10 target images per source)"
  python scripts/pseudo_label.py teacher-data --group gloves --split-map data/split_map.json --work-dir data/smoke_teacher
  python scripts/pseudo_label.py calibrate --group gloves --work-dir data/smoke_teacher --weights "$w" \
    --thresholds "$S/pseudo/thresholds.json" --max-images 50
  python scripts/pseudo_label.py apply --group gloves --weights "$w" --thresholds "$S/pseudo/thresholds.json" \
    --source-classes "$SOURCE_CLASSES" --out-dir data/smoke_coco --max-images 10
  echo "-- smoke: clean merge (pseudo-dir, blank-ignore, repeats)"
  python scripts/merge_and_split.py --out data/smoke_merge --pseudo-dir data/smoke_coco --blank-ignore \
    --repeat-classes "$REPEAT" "${MERGE_COMMON[@]}"
  cp data/smoke_merge/split_report.json "$S/merge_split_report.json"
  echo "-- smoke: select, thresholds, report"
  python eval/evaluate.py select --gt data/smoke/valid/_annotations.coco.json --classes "$EVAL_CLASSES" \
    --out "$S/select" --weights "$w"
  python eval/evaluate.py thresholds --gt data/smoke/valid/_annotations.coco.json \
    --pred "$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['dir'])" "$S/select/selection.json")/results.json" \
    --classes "$EVAL_CLASSES" --out "$S/thresholds.json"
  python eval/evaluate.py report --gt data/smoke/test/_annotations.coco.json --pred "$S/eval/results.json" \
    --thresholds "$S/thresholds.json" --classes "$EVAL_CLASSES" --boot 100 --out "$S/operating_point.json"
  echo "-- smoke: crops (feet, hands; 1 epoch)"
  python scripts/make_crops.py --merged data/smoke --mode box --regions feet hands --out data/smoke_crops
  for r in feet hands; do
    python train/train_crop_classifiers.py --region "$r" --crops data/smoke_crops --output "$S/crops_$r" \
      --backbone eva02_small_patch14_336.mim_in22k_ft_in1k --epochs 1 --workers 12
    python eval/eval_crops.py --region "$r" --crops data/smoke_crops --weights "$S/crops_$r/best.pt" \
      --gt data/smoke/test/_annotations.coco.json --det "$S/eval/results.json" --out "$S/crops_$r.json"
  done
  rm -rf data/smoke_teacher data/smoke_coco data/smoke_merge data/smoke_crops
}

write_ready() {
  { echo "Preflight passed $(date -u +%F' '%H:%M) UTC. Check, then: touch $RUNS/GO"
    echo "  runs/preflight/preflight.txt   box table, licences, Roboflow versions, warnings"
    echo "  runs/audit/class_list.txt      footwear / gloves raw classes; sheets in runs/audit/sheets/"
    echo "  runs/audit/helmet_iou.json     helmet box convention check"
    echo "  runs/smoke/estimate.txt        measured speed and hours left"
    echo "Other answers: touch $RUNS/RECHECK (after pushing a config fix: git pull + convert..preflight again),"
    echo "               touch $RUNS/ABORT"
    echo
    cat runs/smoke/estimate.txt 2>/dev/null || true; } > "$RUNS/PREFLIGHT_READY"
}

do_gate() {
  write_ready
  cat "$RUNS/PREFLIGHT_READY"
  while true; do
    GOT=""
    wait_for "preflight done; look at runs/preflight, runs/audit, runs/smoke/estimate.txt, then touch $RUNS/GO" \
      GO RECHECK
    if [[ "$GOT" == "GO" ]]; then
      rm -f "$RUNS/PREFLIGHT_READY"
      echo "== GO received $(date -u +%H:%M) UTC"
      return 0
    fi
    rm -f "$RUNS/RECHECK" "$RUNS/PREFLIGHT_READY"
    echo "== RECHECK: pulling code/config and redoing convert, audit, split, preflight"
    git pull --ff-only || echo "!! git pull failed: using the code as it is"
    rm -f "$STAGES"/{convert,audit,split,preflight}.done
    stage convert   do_convert
    stage audit     do_audit
    stage split     do_split
    stage preflight do_preflight
    CURRENT=go
    echo go > "$RUNS/STAGE"
    write_ready
  done
}

# ------------------------------------------------------------------ noise check (R5)
noise_cv() {  # 2-fold cross-validation over every source that labels the group, at 1024
  local g=$1 srcs=$2 i
  python scripts/noise_check.py build --group "$g" --sources "$srcs" --k 2 || return 1
  for i in 0 1; do
    train "data/noise/$g/fold$i" "$RUNS/noise_${g}_$i" --variant medium --resolution 1024 --epochs 12 || return 1
  done
  python scripts/noise_check.py score --group "$g" \
    --run "data/noise/$g/fold0=$(best_ckpt "$RUNS/noise_${g}_0")" \
    --run "data/noise/$g/fold1=$(best_ckpt "$RUNS/noise_${g}_1")" || return 1
}

do_noise() {
  local g srcs
  for g in $CV_GROUPS; do
    srcs=$(python scripts/sources_for_group.py --group "$g")
    if [[ -z "$srcs" ]]; then
      [[ "$POC" == "1" ]] && { echo "!! no source labels the whole $g group"; return 1; }
      echo "noise $g: no sources label it"
      continue
    fi
    if ! noise_cv "$g" "$srcs"; then
      if [[ "$POC" == "1" ]]; then
        echo "!! noise check for $g failed: stopping (POC: no silent loss of the footwear / gloves sets)"
        return 1
      fi
      echo "!! noise check for $g failed; its non-core sources are left out"
      python - "$g" "$srcs" "$CORE_SOURCES" <<'EOF'
import json, pathlib, sys
g, srcs, core = sys.argv[1], sys.argv[2].split(","), set(sys.argv[3].split(","))
out = pathlib.Path("data/noise") / g
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps({s: {"verdict": "drop", "reason": "check failed"}
                                             for s in srcs if s and s not in core}, indent=2))
EOF
    fi
  done
}

do_noise_gate() {
  local rc=0
  python scripts/noise_check.py impact --base data/base --core "$CORE_SOURCES" --classes "$EVAL_CLASSES" \
    --max-drop "$MAX_NOISE_DROP" || rc=$?
  [[ $rc -eq 0 ]] && return 0
  [[ $rc -ne 3 ]] && return $rc
  cp data/noise/decision.json "$RUNS/NOISE_DECISION_NEEDED"
  GOT=""
  wait_for "noise verdicts would remove > ${MAX_NOISE_DROP} of a class (runs/NOISE_DECISION_NEEDED): touch $RUNS/NOISE_ACCEPT (use them) or $RUNS/NOISE_IGNORE (keep all data)" \
    NOISE_ACCEPT NOISE_IGNORE
  if [[ "$GOT" == "NOISE_IGNORE" ]]; then
    python - <<'EOF'
import json, pathlib
p = pathlib.Path("data/noise/decision.json")
d = json.loads(p.read_text())
d.update(exclude_sources=[], drop_lists=[], decision="NOISE_IGNORE: verdicts not applied (person's decision)")
p.write_text(json.dumps(d, indent=2))
EOF
  fi
  rm -f "$RUNS/NOISE_DECISION_NEEDED"
}

load_noise_decision() {  # NOISE_EXCL (comma list) and DROP_ARGS (--drop-list ...) from data/noise/decision.json
  NOISE_EXCL=""
  DROP_ARGS=()
  [[ -f data/noise/decision.json ]] || return 0
  NOISE_EXCL=$(python -c "import json; print(','.join(json.load(open('data/noise/decision.json'))['exclude_sources']))")
  local f
  while read -r f; do
    [[ -n "$f" ]] && DROP_ARGS+=(--drop-list "$f")
  done < <(python -c "import json; print('\n'.join(json.load(open('data/noise/decision.json'))['drop_lists']))")
  echo "noise decision: sources left out: ${NOISE_EXCL:-none}; flagged-image lists: $(( ${#DROP_ARGS[@]} / 2 ))"
}

# ------------------------------------------------------------------ teachers + pseudo-labels (R1)
teacher_alive() {  # S1: stop when no class of the teacher reaches recall 0.2 at precision 0.95
  python - "$2" <<'EOF' || { echo "!! teacher $1 finds almost nothing at precision 0.95 (see $2): stopping"; return 1; }
import json, sys
t = json.load(open(sys.argv[1]))
print("teacher recall at precision 0.95:", {k: v["recall_at_high"] for k, v in t.items()})
sys.exit(0 if any(v["recall_at_high"] >= 0.2 for v in t.values()) else 1)
EOF
}

teacher_one() {
  local g=$1 excl=$NOISE_EXCL w
  if [[ "$g" != "footwear" && "$g" != "gloves" && -n "$PROBATION" ]]; then
    excl=${excl:+$excl,}$PROBATION   # owner rule: probation sets only count for footwear and gloves
  fi
  python scripts/pseudo_label.py teacher-data --group "$g" --split-map data/split_map.json \
    ${excl:+--exclude-sources "$excl"} "${DROP_ARGS[@]}"
  train "data/teacher/$g" "$RUNS/teacher_$g" --variant medium --resolution "$TEACHER_RES" --epochs "$TEACHER_EPOCHS"
  w=$(best_ckpt "$RUNS/teacher_$g")
  python scripts/pseudo_label.py calibrate --group "$g" --weights "$w" --thresholds "$RUNS/teacher_$g/thresholds.json"
  teacher_alive "$g" "$RUNS/teacher_$g/thresholds.json"
  python scripts/pseudo_label.py apply --group "$g" --weights "$w" --thresholds "$RUNS/teacher_$g/thresholds.json" \
    --source-classes "$SOURCE_CLASSES"
}

teacher_person() {  # stock COCO RF-DETR Large (Apache-2.0): no training, calibrated on person-labelled valid images
  python scripts/pseudo_label.py teacher-data --group person --split-map data/split_map.json \
    ${NOISE_EXCL:+--exclude-sources "$NOISE_EXCL"} "${DROP_ARGS[@]}"
  python scripts/pseudo_label.py calibrate --group person --weights coco:large \
    --thresholds "$RUNS/teacher_person/thresholds.json"
  teacher_alive person "$RUNS/teacher_person/thresholds.json"
  python scripts/pseudo_label.py apply --group person --weights coco:large \
    --thresholds "$RUNS/teacher_person/thresholds.json" --source-classes "$SOURCE_CLASSES"
}

do_clean() {
  rm -rf data/clean
  python scripts/merge_and_split.py --out data/clean --pseudo-dir data/coco --blank-ignore --repeat-classes "$REPEAT" \
    "${MERGE_COMMON[@]}" ${NOISE_EXCL:+--exclude-sources "$NOISE_EXCL"} "${DROP_ARGS[@]}"
  cat data/clean/split_report.json
}

# ------------------------------------------------------------------ main model (R2, O4, O5, R7)
do_large() { train data/clean "$RUNS/rfdetr_l_1024" --variant large --resolution 1024 --epochs "$LARGE_EPOCHS"; }

candidates() { echo "$1/checkpoint_best_total.pth $1/checkpoint_best_ema.pth $1/last_ema.pth"; }

do_select_main() {
  python eval/evaluate.py select --gt data/clean/valid/_annotations.coco.json --classes "$EVAL_CLASSES" \
    --out "$RUNS/select_main" --weights $(candidates "$RUNS/rfdetr_l_1024")
}

do_refine() {  # O5: the student relabels the unlabelled classes, then 15 epochs at low LR on the same split map
  local w g
  w=$(selected "$RUNS/select_main/selection.json")
  rm -rf data/coco_refine data/refine
  for g in $TEACHER_GROUPS person; do
    python scripts/pseudo_label.py calibrate --group "$g" --weights "$w" \
      --thresholds "$RUNS/refine_labels/thresholds_$g.json"
    python scripts/pseudo_label.py apply --group "$g" --weights "$w" \
      --thresholds "$RUNS/refine_labels/thresholds_$g.json" --source-classes "$SOURCE_CLASSES" --out-dir data/coco_refine
  done
  python scripts/merge_and_split.py --out data/refine --pseudo-dir data/coco_refine --blank-ignore \
    --repeat-classes "$REPEAT" "${MERGE_COMMON[@]}" ${NOISE_EXCL:+--exclude-sources "$NOISE_EXCL"} "${DROP_ARGS[@]}"
  train data/refine "$RUNS/rfdetr_l_1024_refine" --variant large --resolution 1024 --epochs "$REFINE_EPOCHS" \
    --lr 2e-5 --lr-encoder 3e-5 --warmup-epochs 0 --pretrain-weights "$w"
  # final choice on the same valid images (data/clean/valid): the main pick vs the refined checkpoints
  python eval/evaluate.py select --gt data/clean/valid/_annotations.coco.json --classes "$EVAL_CLASSES" \
    --out "$RUNS/select_final" --weights "$w" $(candidates "$RUNS/rfdetr_l_1024_refine")
}

do_final() {
  local F=$RUNS/final w sel valid_pred
  mkdir -p "$F"
  sel=$RUNS/select_final/selection.json
  [[ -f "$sel" ]] || sel=$RUNS/select_main/selection.json
  w=$(selected "$sel")
  valid_pred=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['dir'])" "$sel")/results.json
  cp "$w" "$F/model.pth"
  echo "$w" > "$F/model_source.txt"
  python eval/evaluate.py thresholds --gt data/clean/valid/_annotations.coco.json --pred "$valid_pred" \
    --classes "$EVAL_CLASSES" --out "$F/thresholds.json"
  python eval/evaluate.py detector --gt data/clean/test/_annotations.coco.json --weights "$F/model.pth" --out "$F/test"
  python eval/evaluate.py report --gt data/clean/test/_annotations.coco.json --pred "$F/test/results.json" \
    --thresholds "$F/thresholds.json" --classes "$EVAL_CLASSES" --out "$F/operating_point.json"
  # O6: flip TTA only if recall at the fixed precision improves on valid
  python eval/evaluate.py detector --gt data/clean/valid/_annotations.coco.json --weights "$F/model.pth" \
    --tta-flip --out "$F/valid_tta" --slice-by
  python eval/evaluate.py thresholds --gt data/clean/valid/_annotations.coco.json --pred "$F/valid_tta/results.json" \
    --classes "$EVAL_CLASSES" --out "$F/thresholds_tta.json"
  if python - "$F" <<'EOF'
import json, sys
F = sys.argv[1]
a = json.load(open(f"{F}/thresholds.json"))["mean_recall"] or 0
b = json.load(open(f"{F}/thresholds_tta.json"))["mean_recall"] or 0
use = b > a + 0.005
json.dump({"mean_recall_valid": a, "mean_recall_valid_tta": b, "use_flip_tta": use,
           "note": "flip TTA doubles CPU time; kept only if mean recall at precision >= 0.95 improves by > 0.5 point"},
          open(f"{F}/tta_decision.json", "w"), indent=1)
print(f"flip TTA on valid: mean recall {a:.4f} -> {b:.4f}: " + ("KEEP" if use else "not worth it"))
sys.exit(0 if use else 1)
EOF
  then
    python eval/evaluate.py detector --gt data/clean/test/_annotations.coco.json --weights "$F/model.pth" \
      --tta-flip --out "$F/test_tta"
    python eval/evaluate.py report --gt data/clean/test/_annotations.coco.json --pred "$F/test_tta/results.json" \
      --thresholds "$F/thresholds_tta.json" --classes "$EVAL_CLASSES" --out "$F/operating_point_tta.json"
  fi
}

do_export() {
  local F=$RUNS/final onnx
  python train/export_onnx.py --weights "$F/model.pth" --out "$F" --resolution 1024
  onnx=$(cat "$F/onnx_path.txt")
  python eval/evaluate.py detector --gt data/clean/test/_annotations.coco.json --weights "$onnx" \
    --out "$F/test_onnx" --slice-by
  python eval/evaluate.py compare --a "$F/test/detector_report.json" --b "$F/test_onnx/detector_report.json" \
    --classes "$EVAL_CLASSES" --tol 0.005 --out "$F/onnx_check.json" \
    || echo "!! ONNX and torch differ by more than 0.5 point: see $F/onnx_check.json (report only)"
  python eval/evaluate.py latency --weights "$onnx" --gt data/clean/test/_annotations.coco.json --n 50 --threads 8 \
    --out "$F/cpu_latency.json" || echo "!! CPU latency measurement failed (report only)"
}

# ------------------------------------------------------------------ O2 crop classifiers
do_crops() {
  local F=$RUNS/final r
  rm -rf data/crops
  python scripts/make_crops.py --merged data/clean --mode box --regions feet hands --out data/crops
  for r in feet hands; do
    python train/train_crop_classifiers.py --region "$r" --crops data/crops --output "$RUNS/crops_$r" \
      --backbone eva02_small_patch14_336.mim_in22k_ft_in1k --epochs 15 --workers 12
    python eval/eval_crops.py --region "$r" --crops data/crops --weights "$RUNS/crops_$r/best.pt" \
      --gt data/clean/test/_annotations.coco.json --det "$F/test/results.json" --out "$F/crops_$r.json"
  done
}

# ------------------------------------------------------------------ optional comparison (off by default)
do_yolo() {
  [[ "$WITH_YOLO" == "1" ]] || { echo "yolo: skipped (owner 14 Dec 2026: left out; WITH_YOLO=1 runs it)"; return 0; }
  [[ -d "$WS/venv-yolo" ]] || python3 -m venv --system-site-packages "$WS/venv-yolo"
  ( . "$WS/venv-yolo/bin/activate"
    pip install -q "ultralytics>=8.4" pycocotools
    python compare/coco_to_yolo.py --coco data/clean --out "$WS/data/yolo_clean"
    yolo detect train model=yolo26l.pt data="$WS/data/yolo_clean/data.yaml" imgsz=1024 epochs=50 batch=16 \
      project="$RUNS" name=yolo26l_1024 exist_ok=True
    python compare/yolo_coco_eval.py --weights "$RUNS/yolo26l_1024/weights/best.pt" --coco data/clean \
      --split test --imgsz 1024 | tee "$RUNS/yolo26l_1024_eval.txt" )
  python eval/evaluate.py detector --gt data/clean/test/_annotations.coco.json \
    --pred "$RUNS/yolo26l_1024/weights/coco_dets_test.json" --out "$RUNS/eval_yolo26l"
}

main "$@"
