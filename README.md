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
configs/   classes.yaml (10 PPE classes + person, mapping), sources.yaml (every dataset), zones.yaml
docs/      MODEL-PLAN.md, DATASET-SCHEMA.md, DATASETS.md
eaacs_ppe/ shared code: config, COCO helpers, keypoint crops, fusion/tracking/zone rules, crop model
scripts/   download_all.py (+ download_hf.py, download_roboflow.py, download_kaggle.sh, download_url.py),
           convert_to_coco.py, merge_and_split.py, pseudo_label.py, make_crops.py
train/     train_rfdetr.py, train_dfine.md, train_crop_classifiers.py
infer/     pipeline.py  (frame/video -> per-worker JSON)
eval/      evaluate.py  (detector mAP per class + per-person not_worn recall, sliced)
runpod/    setup.sh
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

## Run on RunPod (one script, unattended)

Owner decisions (Dec 2026): **RF-DETR Large @1024** for the product, and **only clean data**:
every dataset is checked image by image (`scripts/noise_check.py`) and noisy images or
whole noisy sources are left out. Roboflow licences are read from the download itself
(`scripts/check_licences.py`); no licence line means the set stays out.

1. **Network Volume** (Storage > New Network Volume): 150 GB, a data centre with RTX 4090.
   Results must live on it: a pod's container disk is wiped when the pod stops.
2. **Pod**: 1x RTX 4090, **16+ vCPU if offered** (8 vCPU kept the GPU only ~40% busy),
   template RunPod PyTorch (not "Deprecated"), volume at `/workspace`, container disk 30 GB.
   Add your Mac's SSH public key under Settings > SSH Public Keys first.
3. **Keys** (in the pod terminal; hidden while you paste):
   ```bash
   read -rsp "GitHub token: " a; echo; read -rsp "Roboflow key: " b; echo; read -rsp "Kaggle token: " c; echo; read -rsp "HF token (or Enter): " d; echo
   printf 'GITHUB_TOKEN=%s\nROBOFLOW_API_KEY=%s\nKAGGLE_API_TOKEN=%s\nHF_TOKEN=%s\n' "$a" "$b" "$c" "$d" > /workspace/.env; chmod 600 /workspace/.env; unset a b c d
   ```
4. **Code + setup** (once):
   ```bash
   set -a; . /workspace/.env; set +a
   git -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' \
     clone https://github.com/medh767/medhanta-construction-cv-model.git /workspace/eaacs-ppe
   bash /workspace/eaacs-ppe/runpod/setup.sh --no-data
   ```
5. **Optional manual sets**: Mendeley (SHEL5K etc., see `docs/DATASETS.md`) into
   `/workspace/data/raw/<source id>/`.
6. **Run everything** inside tmux, then close the laptop:
   ```bash
   tmux new -s work
   bash /workspace/eaacs-ppe/runpod/run_large.sh
   ```
   Default is the **4-item entry-gate POC** (helmet, vest, safety shoes vs chappal/bare feet, gloves;
   `POC=0` for all 10 classes). Stages: download > licences > convert > core judge > noise check > clean merge >
   Large training > eval > YOLO26 comparison (`WITH_YOLO=0` skips it). Each stage
   is remembered; rerun the same command to continue after any stop. **The pod stops
   itself at the end or on an error**, so there is no idle GPU cost. Log:
   `/workspace/runs/run_large.log`.

## Cost (measured on an RTX 4090, $0.91/h, 11 Dec 2026)

Measured: RF-DETR Small @512 = 4 min per epoch, Medium @640 = 6 min per epoch on
13.5k images (8 vCPU, GPU ~40% busy). Large @1024 is an estimate from those.

| Stage | Hours (estimate) | Cost |
|---|---|---|
| Download + licences + convert | 1-1.5 | ~$1.5 |
| Core judge (Medium @640, 15 epochs) | 1.5 | ~$1.5 |
| Noise check (6 groups x 2 small folds) | 2-3 | ~$2.5 |
| **RF-DETR Large @1024, 40 epochs** | **10-15** | **~$9-14** |
| Eval | 0.5 | ~$0.5 |
| YOLO26-L @1024 comparison (optional) | 6-8 | ~$6-7 |
| **Whole round** | **~22-30 h** | **~$20-27** + volume ~$10/month |

Keep the credit above the whole round plus a margin: when the balance runs out,
RunPod stops the pod.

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
