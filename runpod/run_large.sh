#!/usr/bin/env bash
# Whole first "clean data + Large model" round, unattended, on one RunPod pod.
#
#   bash runpod/run_large.sh            # run every stage not done yet
#   NO_AUTOSTOP=1 bash runpod/run_large.sh
#   WITH_YOLO=0 bash runpod/run_large.sh  # skip the YOLO26 comparison at the end
#   POC=0 bash runpod/run_large.sh        # all 10 PPE classes instead of the 4-item POC
#
# POC (default, owner 14 Dec 2026): entry-gate items: helmet, vest, safety shoes vs chappal/bare feet,
# gloves (+ person). Harness is put on at height, not at the gate: full model only. Only sources
# labelling these are downloaded and checked.
#
# Needs: runpod/setup.sh done once (venv, code), /workspace/.env with the keys,
# and a NETWORK VOLUME at /workspace (results must survive the pod stopping).
# Each stage writes runs/.stages/<stage>.done, so a rerun continues where it stopped.
# At the end (or on any error) the pod STOPS ITSELF, so no idle GPU cost.
#
# Stages
#   download   all product sources (Roboflow + Kaggle need keys; Mendeley sets
#              are used if copied into data/raw/<id>/ by hand)
#   licences   read the licence inside each Roboflow download (check_licences.py)
#   convert    every downloaded source -> data/coco/<id>.json
#   core       merge the 4 trusted clean sets -> data/core, train a Medium judge
#   noise      check every candidate source image by image (noise_check.py):
#              helmet/vest/person against the core judge; the other groups by
#              2-fold cross-validation. Bad sources dropped, bad images listed.
#   merge      clean merge -> data/clean (drops + class-aware split)
#   large      RF-DETR Large @1024 on data/clean (the product candidate)
#   eval       test-split scores + per-person pipeline scores
#   yolo       optional: YOLO26-L @1024 on the same split (AGPL, comparison only)
set -euo pipefail

WS=/workspace
REPO=$WS/eaacs-ppe
RUNS=$WS/runs
STAGES=$RUNS/.stages
# trusted clean sets: the judge is trained on them; they are never dropped whole
CORE_SOURCES="ultralytics_construction_ppe,hard_hat_workers,hf_keremberke_hardhat,kaggle_css_snehilsanyal"
# POC dataset choice (owner 14 Dec 2026): trusted sets, plus probation sets ONLY for
# shoes/chappal and gloves (in only if licence + noise check pass); no vest probation sets.
#   trusted : Ultralytics PPE, Hard Hat Workers, Hard-hat (Roboflow team), Construction Site
#             Safety (Roboflow team, Kaggle copy), SHEL5K (if downloaded by hand)
#   probation, limited to these classes (SOURCE_CLASSES):
#             rf_shoes_barefoot, rf_safety_shoes_ljsov -> safety_shoes, improper_footwear
#             rf_glove_6wnaj -> gloves;  hf_keremberke_ppe -> footwear + gloves only
POC_SOURCES="$CORE_SOURCES,shel5k,rf_shoes_barefoot,rf_safety_shoes_ljsov,rf_glove_6wnaj,hf_keremberke_ppe"
SOURCE_CLASSES="rf_shoes_barefoot:safety_shoes+improper_footwear;rf_safety_shoes_ljsov:safety_shoes+improper_footwear;rf_glove_6wnaj:gloves;hf_keremberke_ppe:safety_shoes+improper_footwear+gloves"
LOG=$RUNS/run_large.log
POC=${POC:-1}
[[ "$POC" == "1" ]] || SOURCE_CLASSES=""
POC_PROBATION_EXCL=""
[[ "$POC" == "1" ]] && POC_PROBATION_EXCL="rf_shoes_barefoot,rf_safety_shoes_ljsov,rf_glove_6wnaj,hf_keremberke_ppe"
if [[ "$POC" == "1" ]]; then
  KEEP="helmet,no_helmet,vest,safety_shoes,improper_footwear,gloves,person"
  TEACHER_GROUPS="helmet vest person"; CV_GROUPS="footwear gloves"
else
  KEEP=""
  TEACHER_GROUPS="helmet vest person"; CV_GROUPS="footwear gloves eye harness ear mask"
fi
mkdir -p "$STAGES"
cd "$REPO"
set -a; . "$WS/.env"; set +a
. "$WS/venv/bin/activate"
exec > >(tee -a "$LOG") 2>&1

autostop() {
  rc=$?
  echo "== finished with exit code $rc at $(date -u +%F' '%H:%M) UTC"
  if [[ "${NO_AUTOSTOP:-0}" != "1" ]]; then
    echo "== stopping this pod (results stay on the network volume)"
    if command -v runpodctl >/dev/null && [[ -n "${RUNPOD_POD_ID:-}" ]]; then
      runpodctl stop pod "$RUNPOD_POD_ID" || echo "!! could not stop the pod: stop it in the RunPod console"
    else
      # other hosts (e.g. Hostinger GPU): no self-stop API; results are pulled off by the
      # server (see runpod/README-hostinger.md). Delete the instance in the panel after the pull.
      touch "$RUNS/ALL_STAGES_ENDED"
      echo "== no self-stop on this host: DELETE THE INSTANCE in the panel once results are copied"
    fi
  fi
}
trap autostop EXIT

stage() {  # stage <name> <command...>
  local name=$1; shift
  if [[ -f "$STAGES/$name.done" ]]; then echo "== $name: already done"; return; fi
  echo "== $name: start $(date -u +%H:%M) UTC"
  "$@"
  touch "$STAGES/$name.done"
  echo "== $name: done $(date -u +%H:%M) UTC"
}

do_download() {
  if [[ "$POC" == "1" ]]; then
    echo "POC sources: $POC_SOURCES"
    python scripts/download_all.py --only ${POC_SOURCES//,/ } || true
  else
    python scripts/download_all.py --use product || true
  fi
}
do_licences() { python scripts/check_licences.py; }
do_convert()  { python scripts/convert_to_coco.py --all; }

do_core() {
  local inputs=()
  for s in ${CORE_SOURCES//,/ }; do inputs+=("data/coco/$s.json"); done
  [[ -f data/coco/shel5k.json ]] && inputs+=("data/coco/shel5k.json")
  python scripts/merge_and_split.py --out data/core --commercial-only ${KEEP:+--keep-classes "$KEEP"} \
    --inputs "${inputs[@]}"
  python train/train_rfdetr.py --data data/core --output "$RUNS/core_m640" --variant medium --resolution 640 --epochs 15
}

noise_failed() {  # noise_failed <group> <sources>: unchecked sources stay out (clean-data rule)
  echo "!! noise check for $1 failed; its non-core sources are left out"
  python - "$1" "$2" "$CORE_SOURCES" <<'EOF'
import json, pathlib, sys
g, srcs, core = sys.argv[1], sys.argv[2].split(","), set(sys.argv[3].split(","))
out = pathlib.Path("data/noise") / g
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps({s: {"verdict": "drop", "reason": "check failed"}
                                             for s in srcs if s and s not in core}, indent=2))
EOF
}

noise_teacher() {  # groups the clean core covers well: score other sources with the core judge
  local g=$1 srcs=$2 judge="$RUNS/core_m640/checkpoint_best_total.pth"
  python scripts/noise_check.py build --group "$g" --sources "$srcs" --k 1 || return 1
  python scripts/noise_check.py score --group "$g" --run "data/noise/$g/all=$judge" || return 1
}

noise_cv() {  # other groups: 2-fold cross-validation over every source that labels them
  local g=$1 srcs=$2 i
  python scripts/noise_check.py build --group "$g" --sources "$srcs" --k 2 || return 1
  for i in 0 1; do
    python train/train_rfdetr.py --data "data/noise/$g/fold$i" --output "$RUNS/noise_${g}_$i" \
      --variant medium --resolution 640 --epochs 12 || return 1
  done
  python scripts/noise_check.py score --group "$g" \
    --run "data/noise/$g/fold0=$RUNS/noise_${g}_0/checkpoint_best_total.pth" \
    --run "data/noise/$g/fold1=$RUNS/noise_${g}_1/checkpoint_best_total.pth" || return 1
}

do_noise() {
  local g srcs
  for g in $TEACHER_GROUPS; do
    srcs=$(python scripts/sources_for_group.py --group "$g" --exclude "$CORE_SOURCES${POC_PROBATION_EXCL:+,$POC_PROBATION_EXCL}")
    [[ -z "$srcs" ]] && { echo "noise $g: no candidate sources"; continue; }
    noise_teacher "$g" "$srcs" || noise_failed "$g" "$srcs"
  done
  for g in $CV_GROUPS; do
    srcs=$(python scripts/sources_for_group.py --group "$g")
    [[ -z "$srcs" ]] && { echo "noise $g: no sources label it"; continue; }
    noise_cv "$g" "$srcs" || noise_failed "$g" "$srcs"
  done
}

do_merge() {
  # a source dropped for one group is dropped everywhere (the 4 trusted core sets only lose
  # their flagged images); flagged images of every group are left out
  local excl drops=()
  excl=$(python - "$CORE_SOURCES" <<'EOF'
import json, pathlib, sys
core = set(sys.argv[1].split(","))
bad = set()
for r in pathlib.Path("data/noise").glob("*/report.json"):
    bad |= {s for s, v in json.loads(r.read_text()).items() if v["verdict"] == "drop"}
print(",".join(sorted(bad - core)))
EOF
)
  for f in data/noise/*/flagged.json; do [[ -f "$f" ]] && drops+=(--drop-list "$f"); done
  echo "sources dropped as noisy: ${excl:-none}"
  python scripts/merge_and_split.py --out data/clean --commercial-only ${KEEP:+--keep-classes "$KEEP"} \
    ${SOURCE_CLASSES:+--source-classes "$SOURCE_CLASSES"} \
    ${excl:+--exclude-sources "$excl"} "${drops[@]}"
  cat data/clean/split_report.json
}

do_large() {
  local resume=()
  [[ -f "$RUNS/rfdetr_l_1024/last.ckpt" ]] && resume=(--resume "$RUNS/rfdetr_l_1024/last.ckpt")
  python train/train_rfdetr.py --data data/clean --output "$RUNS/rfdetr_l_1024" \
    --variant large --resolution 1024 --epochs 40 "${resume[@]}"
}

do_eval() {
  python eval/evaluate.py detector --gt data/clean/test/_annotations.coco.json \
    --weights "$RUNS/rfdetr_l_1024/checkpoint_best_total.pth" --out "$RUNS/eval_rfdetr_l"
}

do_yolo() {
  [[ "${WITH_YOLO:-1}" == "1" ]] || { echo "yolo: skipped (WITH_YOLO=0)"; return; }
  [[ -d "$WS/venv-yolo" ]] || python3 -m venv --system-site-packages "$WS/venv-yolo"
  ( . "$WS/venv-yolo/bin/activate"
    pip install -q "ultralytics>=8.4" pycocotools
    python compare/coco_to_yolo.py --coco data/clean --out "$WS/data/yolo_clean"
    yolo detect train model=yolo26l.pt data="$WS/data/yolo_clean/data.yaml" imgsz=1024 epochs=40 batch=-1 \
      project="$RUNS" name=yolo26l_1024 exist_ok=True
    python compare/yolo_coco_eval.py --weights "$RUNS/yolo26l_1024/weights/best.pt" --coco data/clean \
      --split test --imgsz 1024 | tee "$RUNS/yolo26l_1024_eval.txt" )
}

stage download do_download
stage licences do_licences
stage convert  do_convert
stage core     do_core
stage noise    do_noise
stage merge    do_merge
stage large    do_large
stage eval     do_eval
stage yolo     do_yolo
echo "== ALL DONE. Main weights: $RUNS/rfdetr_l_1024/checkpoint_best_total.pth"
