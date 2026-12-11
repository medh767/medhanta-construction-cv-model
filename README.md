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

## Run on RunPod, step by step

1. **Create a Network Volume:** RunPod > Storage > New Network Volume, 150 GB, in a
   data centre that has A100 or H100. It costs about $10 per month and keeps data and
   results between pods.
2. **Start a pod:** Pods > Deploy:
   - GPU: **1x H100 80GB** (or A100 80GB)
   - template: **RunPod PyTorch 2.x**
   - attach the volume at `/workspace`
   - container disk: 30 GB
3. **Open the web terminal** and create the key file:
   ```bash
   nano /workspace/.env      # paste the lines from "Accounts and keys", save
   chmod 600 /workspace/.env
   ```
4. **Install and download** (about 20 to 40 minutes; about 5 GB without keys, more
   with keys):
   ```bash
   set -a; . /workspace/.env; set +a
   # the token is read by git's credential helper, not typed on the command line
   git -c credential.helper='!f() { echo username=x-access-token; echo "password=${GITHUB_TOKEN}"; }; f' \
     clone https://github.com/medh767/medhanta-construction-cv-model.git /workspace/eaacs-ppe
   bash /workspace/eaacs-ppe/runpod/setup.sh
   ```
5. **Copy in the manual downloads** (Mendeley sets, own photos) to
   `/workspace/data/raw/<source id>/`. The source ids are in `configs/sources.yaml`.
6. **Convert, clean, split:**
   ```bash
   . /workspace/venv/bin/activate && cd /workspace/eaacs-ppe
   python scripts/convert_to_coco.py --all
   python scripts/merge_and_split.py --out data/merged --commercial-only
   cat data/merged/split_report.json      # boxes per class: compare with the plan's targets
   ```
7. **Smoke test** (about 15 minutes; it checks everything works and prints images per second):
   ```bash
   python train/train_rfdetr.py --data data/merged --output runs/smoke --epochs 1 --variant small --resolution 512
   ```
8. **Teachers and pseudo-labels.** Repeat for each group: helmet, vest, footwear,
   person, gloves, eye, mask, ear, harness.
   ```bash
   python scripts/pseudo_label.py teacher-data --group vest
   python train/train_rfdetr.py --data data/teacher/vest --output runs/teacher_vest --variant medium --resolution 1024 --epochs 20
   python scripts/pseudo_label.py calibrate --group vest --weights runs/teacher_vest/checkpoint_best_total.pth
   python scripts/pseudo_label.py apply --group vest --weights runs/teacher_vest/checkpoint_best_total.pth
   ```
   Then merge again:
   ```bash
   python scripts/merge_and_split.py --out data/merged --commercial-only --blank-ignore
   ```
9. **Main detector** (run inside `tmux` so it survives a closed browser):
   ```bash
   tmux new -s train
   python train/train_rfdetr.py --data data/merged --output runs/rfdetr_l_1024 --epochs 40
   ```
   If the pod stops, resume with `--resume runs/rfdetr_l_1024/last.ckpt`.
10. **Comparison detector:** follow `train/train_dfine.md`.
11. **Crop classifiers:**
    ```bash
    python scripts/make_crops.py --merged data/merged
    for r in head torso hands feet; do python train/train_crop_classifiers.py --region $r; done
    ```
12. **Evaluate:**
    ```bash
    python eval/evaluate.py detector --gt data/merged/test/_annotations.coco.json \
        --weights runs/rfdetr_l_1024/checkpoint_best_total.pth --out runs/eval_rfdetr
    python infer/pipeline.py --source data/merged/test --detector runs/rfdetr_l_1024/checkpoint_best_total.pth \
        --crops-dir runs --tile --out runs/test_workers.jsonl
    python eval/evaluate.py persons --gt data/merged/test/_annotations.coco.json \
        --pred runs/test_workers.jsonl --out runs/eval_persons
    ```
13. **Stop the pod** when a run ends: Pods > Stop. Results stay on the volume. Copy
    the weights home with `runpodctl send` or the file browser.

Colab works for the smoke test and the crop classifiers. It is not good for the
30-hour detector run, because sessions end after about 24 hours at most.

## Cost estimate per run

Prices are RunPod per hour, read on 11 Dec 2026:
- A100 SXM 80GB: $2.19 Secure / $1.39 Community
- H100 SXM 80GB: $4.39 Secure / $2.69 Community
- H100 PCIe: $2.89 / $1.99

Network volumes need Secure Cloud.

Hours are **estimates (±50%)** for about 50,000 training images. The smoke test prints
the real images per second; correct the table after it.

| Run | A100 80GB hours | H100 SXM hours | A100 cost (Secure) | H100 cost (Secure) |
|---|---|---|---|---|
| Smoke test (1 epoch, small model) | 0.5 | 0.3 | $1 | $1 |
| Teachers, about 6 groups (Medium @1024, 20 epochs) | 10 | 5.5 | $22 | $24 |
| Pseudo-label inference | 3.5 | 2 | $8 | $9 |
| **RF-DETR-L @1024, 40 epochs (main)** | **56** | **29** | **$123** | **$127** |
| D-FINE-L @1024, 50 epochs (comparison) | 45 | 24 | $99 | $105 |
| Pose + crops + 4 crop classifiers (EVA-02-B, 15 epochs) | 12 | 6.5 | $26 | $29 |
| Evaluation + pipeline on test | 1 | 0.5 | $2 | $2 |
| **Whole first round** | **about 128 h** | **about 68 h** | **about $280** | **about $300** |

- Community Cloud is about 35% cheaper (about $180 for the round), but pods can be
  taken back, so use `--resume`.
- The H100 costs about the same per run but finishes in about half the time: about
  3 days of compute for the whole round, versus about 5.5 on A100.
- **Cheaper first look** (about $60): skip D-FINE, train RF-DETR-L at 704 px for 25
  epochs, and train only the helmet, vest and footwear teachers.
- Volume: 150 GB x $0.07 = about $10.50 per month.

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
