# medhanta-construction-cv-model

Camera model for **eAACS**. It checks whether every worker on an Indian construction
site wears the PPE the site requires: helmet, safety footwear, hi-vis vest, harness, eye
protection, ear protection, mask and gloves.

For each worker and each item the answer is **worn**, **not_worn** or **not_visible**.
For each worker the decision is **compliant**, **non_compliant** or **needs_check**,
depending on the zone (for example, a harness is required at height).

- Dataset plan and schema: [`docs/DATASET-SCHEMA.md`](docs/DATASET-SCHEMA.md)
- Model plan: [`docs/MODEL-PLAN.md`](docs/MODEL-PLAN.md)
- Public datasets checked, and what the owner must download: [`docs/DATASETS.md`](docs/DATASETS.md)

## The plan in short

1. **PPE detector (trained):** RF-DETR Large at 1024 px (Apache-2.0). D-FINE-L is
   trained too for comparison, and we keep the better one on our validation split
   (optionally both, fused with Weighted Boxes Fusion). Big CCTV frames are cut into
   tiles so far-away workers are seen.
2. **Body points (ready-made, not trained):** RTMDet person + RTMPose-l give 17 body
   points per worker, so we know where the head, hands and feet are and whether each
   part is visible.
3. **Crop classifiers (trained):** sharp crops of head, torso, hands and feet go to small
   classifiers (EVA-02, MIT weights). This helps most for small items: goggles,
   earmuffs, gloves, masks.
4. **Fusion + tracking + zone rules:** detector + crop classifier + visibility give one
   status per item. Votes over 2 seconds per tracked worker (ByteTrack) remove flicker.
   The zone table then decides compliant / non_compliant / needs_check.

**Most important number:** the share of real violations caught (`not_worn` recall).
Target ≥ 90% for helmet and vest. Results are always reported by distance, lighting
and clothing (saree, dhoti ...) to find weak spots.

**Mixing datasets:** each public dataset labels only some items. If we merge them as
they are, the model learns "a vest is background" from helmet-only datasets. The code
fixes this with:
- a per-source table of labelled classes
- teacher models that fill in missing labels (pseudo-labels)
- ignore regions for unsure boxes

See `docs/MODEL-PLAN.md`.

## Repo layout

```
configs/   classes.yaml (11 PPE classes incl. no_gloves + person, mapping), sources.yaml (every dataset), zones.yaml
docs/      MODEL-PLAN.md, DATASET-SCHEMA.md, DATASETS.md
eaacs_ppe/ shared code: config, COCO helpers, keypoint crops, fusion/tracking/zone rules, crop model
scripts/   download_all.py (+ download_hf.py, download_roboflow.py, download_kaggle.sh, download_url.py),
           convert_to_coco.py, merge_and_split.py, pseudo_label.py, make_crops.py, noise_check.py,
           check_licences.py, audit_labels.py, preflight.py, make_subset.py, estimate_hours.py,
           pull_results.sh (training server side)
train/     train_rfdetr.py, export_onnx.py, train_dfine.md, train_crop_classifiers.py
infer/     pipeline.py  (frame/video -> per-worker JSON)
eval/      evaluate.py  (detector mAP, thresholds at precision >= 0.95, test report with 95% CI,
                         checkpoint choice, ONNX check, CPU latency), eval_crops.py
compare/   YOLO26 comparison (not in the default run; WITH_YOLO=1)
runpod/    setup.sh, run_large.sh (the whole round), README-hostinger.md
tests/     unit tests for mapping, fusion, crops, split, dedupe (no GPU needed)
```

## Accounts and keys

Keys go in `/workspace/.env` on the pod (`chmod 600`), **never** on the command line
or in git:

| Variable | Needed for | Where to get it |
|---|---|---|
| `GITHUB_TOKEN` | cloning this private repo on the pod | GitHub > Settings > Developer settings > Fine-grained token (read-only, this repo) |
| `ROBOFLOW_API_KEY` | Roboflow Universe sets (harness, footwear, earmuffs, gloves ...) | app.roboflow.com > Settings > API Keys |
| `KAGGLE_API_TOKEN` (or legacy `KAGGLE_USERNAME` + `KAGGLE_KEY`) | Kaggle sets | kaggle.com > Settings > API Tokens > Generate New Token |
| `HF_TOKEN` | optional (no gated sets) | huggingface.co > Settings > Access Tokens |

The list of things the owner must download by hand (Mendeley sets, own photos) is in
`docs/DATASETS.md` > "What the owner must download himself".

## Run on the GPU box (one script, one planned stop)

Owner decisions (Dec 2026): **RF-DETR Large @1024** for the product, **maximum accuracy from the
sources fixed in `configs/sources.yaml`**, commercial licences only, YOLO26 left out (14 Dec).
The recipe and its reasons: [`docs/REVIEW-plan-2026-12-14.md`](docs/REVIEW-plan-2026-12-14.md).
The box: Hostinger GPU (RTX PRO 6000, 16 cores, 32 GB, 300 GB, Ubuntu 24.04), see
[`runpod/README-hostinger.md`](runpod/README-hostinger.md); a RunPod pod works the same way.

1. **Keys** (on the box, as root; hidden while you paste):
   ```bash
   mkdir -p /workspace && cd /workspace
   read -rsp "GitHub token: " a; echo; read -rsp "Roboflow key: " b; echo; read -rsp "Kaggle token: " c; echo; read -rsp "HF token (or Enter): " d; echo
   printf 'GITHUB_TOKEN=%s\nROBOFLOW_API_KEY=%s\nKAGGLE_API_TOKEN=%s\nHF_TOKEN=%s\n' "$a" "$b" "$c" "$d" > /workspace/.env; chmod 600 /workspace/.env; unset a b c d
   ```
2. **Code + setup** (once; stops if the NVIDIA driver is older than 570; adds 16 GB swap):
   ```bash
   set -a; . /workspace/.env; set +a
   git -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' \
     clone https://github.com/medh767/medhanta-construction-cv-model.git /workspace/eaacs-ppe
   bash /workspace/eaacs-ppe/runpod/setup.sh
   ```
3. **Manual set**: SHEL5K from Mendeley (see `docs/DATASETS.md`) into `/workspace/data/raw/shel5k/`.
   Without it the run continues and the preflight report says it is missing.
4. **Pull cron on the training server** (copies small results every 15 min, writes `ALERT`):
   ```bash
   */15 * * * * flock -n /tmp/eaacs-pull.lock /root/eaacs-ppe/scripts/pull_results.sh root@<gpu-ip> <port> <run> >> /root/eaacs-ppe-results/<run>.pull.log 2>&1
   ```
5. **Run** inside tmux, then close the laptop:
   ```bash
   tmux new -s work
   bash /workspace/eaacs-ppe/runpod/run_large.sh
   ```
   Default is the **4-item entry-gate POC** (helmet, vest, safety shoes vs open shoes / bare feet,
   gloves vs bare hands, + person; `POC=0` for all classes). Stages: download > licences > convert >
   audits (helmet boxes, footwear / gloves contact sheets) > split > preflight > smoke >
   **GO gate** > noise check > teachers + pseudo-labels > clean merge > Large 50 epochs >
   checkpoint choice > refinement > thresholds + test report > ONNX export + check > feet / hands
   crop classifiers. Each stage is remembered; rerun the same command to continue after any stop.
   Log: `/workspace/runs/run_large.log`; at the end `runs/RUN_DONE` or `runs/RUN_FAILED`
   (stage + exit code).
6. **GO gate** (about 1-2 h after the start): the run writes `runs/PREFLIGHT_READY` and waits
   without GPU work. Look at `runs/preflight/preflight.txt`, `runs/audit/` (class list, contact
   sheets, helmet check) and `runs/smoke/estimate.txt` (measured hours), then on the box:
   `touch /workspace/runs/GO`. After a config fix pushed to git: `touch /workspace/runs/RECHECK`
   (pulls the code, redoes convert..preflight). To stop: `touch /workspace/runs/ABORT`.
   A preflight failure ends the run with `RUN_FAILED stage=preflight`; fix it, then
   `RECHECK=1 bash /workspace/eaacs-ppe/runpod/run_large.sh`. If it says the train share is under
   70% (cross-source near-duplicate linking moved too much to test), rerun with a smaller link
   distance: `LINK_DIST=8 RECHECK=1 bash /workspace/eaacs-ppe/runpod/run_large.sh` (then 6);
   every merge of the run uses the same `LINK_DIST`.
7. **Noise gate** (only if needed): if the noise verdicts would remove > 15% of a POC class (`MAX_NOISE_DROP`), the
   run writes `runs/NOISE_DECISION_NEEDED` and waits for `runs/NOISE_ACCEPT` or `runs/NOISE_IGNORE`.
8. When `RUN_DONE` appears and the last pull is done: **delete the instance** (idle GPUs cost).

## Cost (estimate; the smoke stage measures it)

RTX PRO 6000 at $0.78/h. Assumes about 25-30 images/s for Large@1024 with 12 workers and a clean
train set of about 25k images; both unmeasured. The smoke stage measures the real speed and
writes the corrected total to `runs/smoke/estimate.txt` before the GO gate.

| Stage | Hours (estimate) |
|---|---|
| Download to smoke (setup, licences, convert, audits, preflight, smoke incl. later-stage checks) | 1.5 |
| Noise check: footwear + gloves, 2 folds each, Medium@1024, 12 epochs | 3 |
| Teachers: helmet, vest, footwear, gloves (Medium@1024, 15 epochs) + pseudo-labels; person = stock COCO model | 7-8 |
| Clean merge | 0.3 |
| **RF-DETR Large@1024, 50 epochs, cosine** | **14** (10-20) |
| Select, refinement (the student relabels, 15 epochs at low LR), select | 6 |
| Thresholds, test report, TTA check, ONNX | 1 |
| Feet / hands crop classifiers (O2) | 3 |
| **Total** | **about 37 h (28-50), about $29 ($22-39)** |

Add the time the box waits at the GO gate (and the noise gate, if it triggers): $0.78 per hour
of waiting. Keep credit for about 65 hours (about $50): when the balance runs out, the instance
is deleted.

## Licences

**Our code:** proprietary, see `LICENSE`.

**Models.** Every model used is allowed for commercial use:

| Model | Licence | Note |
|---|---|---|
| RF-DETR Nano/Small/Medium/Large | Apache-2.0 | **Do not use XL/2XL**: they are PML-1.0 and need a Roboflow Enterprise licence |
| D-FINE / DEIM | Apache-2.0 | for the product, start from the COCO checkpoint (Objects365 weights may carry Objects365 terms) |
| RTMDet / RTMPose via rtmlib | Apache-2.0 | RTMPose body7 weights were trained partly on research datasets: open check before shipping |
| timm EVA-02 weights | MIT | ConvNeXt-V2 weights are CC-BY-NC: not used |
| timm ConvNeXt (v1, fb_in22k) | Apache-2.0 | |
| supervision (MIT), trackers / ByteTrack (Apache-2.0 / MIT), ensemble-boxes (MIT) | | |

**Data.** Only sources with `commercial_use_ok: true` go into the product model
(`merge_and_split.py --commercial-only`). SH17 (CC BY-NC-SA) and the sets with no
licence are for trials and comparisons only. CC BY sources need credit; keep this list
in the product's "About / Credits":
- Ultralytics Construction-PPE (CC BY 4.0)
- Roboflow Universe projects as listed in `configs/sources.yaml` (CC BY 4.0)
- keremberke HF mirrors (CC BY 4.0)
- SHEL5K (CC BY 4.0)
- Mendeley PPE sets (CC BY 4.0)
- Hard Hat Workers (CC0)
- vikasaarna fruwx (MIT)

Own site photos need workers' written consent (DPDP Act). Store them securely and
delete them on request.

## Development

```bash
python -m unittest discover -s tests -v     # pure-Python tests, no GPU or big libraries
```

### Smaller GPU memory (e.g. RTX 5090, 32 GB)

Keep the effective batch at 16 (the learning rate is set for it):
`BATCH=8 ACCUM=2 bash /workspace/eaacs-ppe/runpod/run_large.sh` (or `BATCH=4 ACCUM=4`).
The smoke stage shows whether it fits before any long run.

### Plan B + helmet trim (owner choice, 14 Dec 2026)

The smoke stage measured 4.3 img/s for Large@1024 on an RTX 5090 (full plan ~130 h). The run uses:
`BATCH=8 ACCUM=2 SKIP_NOISE=1 TEACHER_RES=640 TEACHER_EPOCHS=10 LARGE_EPOCHS=30 REFINE_EPOCHS=8 TRAIN_CAP=hf_keremberke_hardhat:4000 bash runpod/run_large.sh`
(~45 h estimate). Method unchanged except: no noise check (labels checked by eye on the audit sheets),
lighter teachers, 30 + 8 epochs, and at most 4,000 train images from the helmet-only source.
