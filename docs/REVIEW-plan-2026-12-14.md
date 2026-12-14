# Review of the training plan (14 Dec 2026)

Reviewed: repo at `b58dc70` (configs, scripts, `train/train_rfdetr.py`, `runpod/setup.sh`,
`runpod/run_large.sh`, `eval/`, `compare/`, tests) and the source of `rfdetr 1.13.2` (the version
`requirements.txt` would install today; wheel unpacked and read, not run).
Unit tests: 43 pass. Nothing was run on a GPU, no dataset was downloaded, nothing was committed.

> **Later owner decision (14 Dec 2026): YOLO26 is left out** of the default run (`WITH_YOLO=0`), the
> run steps and the cost table. The changes R1-R9 and O1-O6, O8 are implemented in the commits after
> `b58dc70`; see README "Run on the GPU box".

Owner goals used for judging: **maximum accuracy given the datasets already chosen in
`configs/sources.yaml`** (no new sources), commercial licences only, cost secondary, pure waste flagged.

## Verdict

**APPROVED WITH REQUIRED CHANGES.** Do not start `run_large.sh` as it is at `b58dc70`.

The model choice (RF-DETR Large, 1024 px) is sound. The pipeline around it has faults that would
cost accuracy no amount of GPU time buys back: the partial-label fix described in the docs is
not in the run script, two footwear sources are mapped with opposite meanings, the learning rate
never decays, and several failures are silent, so the 15-hour training can run on the wrong data.

Estimated cost of the recommended max-accuracy recipe on the RTX PRO 6000 box ($0.78/h):
**about 32 GPU hours (range 24-45), about $25 (range $19-35)**; with the YOLO26 comparison
**about 38 hours (range 28-52), about $30 (range $22-41)**. Keep credit for 60 hours (about $50).
These are estimates scaled from the two measured 4090 numbers; the smoke stage (R9) replaces them
with a measured figure in the first 10 minutes.

What I could not verify from here: the contents of the datasets (class meanings, box
conventions, image sizes), the licence file inside the Ultralytics zip, drivers on the Hostinger
image, real speed on Blackwell, and CPU latency. Each is turned into a check below.

---

## 1. Datasets (the chosen list, no additions)

POC list in `run_large.sh` lines 36-44: core = `ultralytics_construction_ppe`, `hard_hat_workers`,
`hf_keremberke_hardhat`, `kaggle_css_snehilsanyal`; plus `shel5k` (manual); probation =
`rf_shoes_barefoot`, `rf_safety_shoes_ljsov`, `rf_glove_6wnaj`, `hf_keremberke_ppe`.

| Source | Finding |
|---|---|
| `hard_hat_workers`, `hf_keremberke_hardhat`, `shel5k` | Largely the same web photos three times (the 9,327 duplicates removed confirm it). Fine for helmet / no_helmet. Two problems: (a) **box convention**: SHEL5K has a separate `head_with_helmet` class and its `helmet` box is the hat only; in Hard Hat Workers the `helmet` box is, as far as I know, the helmeted head. `sources.yaml` line 179 drops `head_with_helmet` and keeps hat-only boxes. If that is right, the same photos carry two helmet box sizes depending on which copy the dedupe keeps. Not verified on the data: check R4. (b) `hf_keremberke_hardhat` is resized to 640x640 (registry note), and the dedupe may keep that copy over the original. |
| `kaggle_css_snehilsanyal` | Fine. Labels helmet, no_helmet, vest, person; not shoes or gloves. |
| `ultralytics_construction_ppe` | The only core set with shoes, gloves and person together. **Licence not verified by me**: the registry says CC BY 4.0 since Nov 2026 (older version AGPL-3.0), read from `LICENSE.txt` in the zip. I could not read the zip from here. `check_licences.py` skips sources already marked `true`, so nothing re-checks it. Make the run check it (R8). `no_boots` -> `improper_footwear` is an approximation (registry note); `no_gloves` (bare hands) is thrown away as a hint. |
| `hf_keremberke_ppe` (12k images) | Marked commercial-OK. `shoes` -> `safety_shoes`, `no_shoes` -> `improper_footwear`. What `shoes` and `no_shoes` look like in this set is not written down anywhere. It is by far the biggest footwear and gloves source, so its meaning decides the class. |
| `rf_shoes_barefoot` (~515) | The only set with barefoot / slipper / sandal labels. Licence unverified. `casual_shoe` -> `improper_footwear` (line 317). |
| `rf_safety_shoes_ljsov` (~1,300) | Licence unverified. `shoe` -> `safety_shoes`, with the registry's own open note "check what shoe means". **Two raw classes are unknown** ("2 more, unverified"); the converter drops unmapped classes silently while the source is declared exhaustive for both footwear classes. If one of the unknown classes is the real safety shoe, the mapping is backwards. |
| `rf_glove_6wnaj` | Licence, size and classes unverified. `no_glove` thrown away as a hint. |

**Label definitions**

- `no_helmet` = a bare-head box in every chosen source (HHW `head`, SHEL5K `head`, `no-hardhat`,
  `NO-Hardhat`). Consistent. Caps, turbans and cloth on the head are rare in this data; expect
  weak behaviour there.
- **Footwear is inconsistent, and this is the main product risk.** An ordinary closed shoe is
  `improper_footwear` in `rf_shoes_barefoot` and `classes.yaml` (subtype `ordinary_shoe`), but
  `safety_shoes` wherever a source just says `shoes` / `shoe` / `boots`. A photo cannot reliably
  tell a steel-toe shoe from a sneaker, and the public sets do not try. With these datasets the
  honest POC definition is **closed footwear vs open footwear or bare feet**. Decide it and map
  every source the same way (R3). Tell the owner plainly: a sneaker will pass.
- Gloves and vest have no negative class, so "not worn" is "no box found", which cannot be told
  from "hands not visible" or "detector missed it". Three chosen sources label bare hands
  (`no_gloves`, `no_glove`). Using them as a detector class is the cheapest accuracy gain for the
  gloves decision inside the fixed dataset (O1).

**Domain match.** These are Chinese site photos, stock photos and industrial scenes, mostly
far-field and many at 416-640 px. None is a single standing worker at an Indian gate. The public
test split therefore cannot tell how the gate will behave (section 5).

**Sources to drop.** None outright before looking. `rf_safety_shoes_ljsov` must stay out unless
its four raw classes are read and mapped (R3). Licence lines in Roboflow exports are the
uploader's statement about the labels; photo rights stay a business risk the registry already notes.

## 2. Data pipeline

**Dedupe** (`merge_and_split.py`, pHash 64-bit, distance <= 4, union-find): sound. Two issues.
`keep_priority` (line 129) ignores image size, so the 640x640 stretched copy can win over the
original. And only near-identical copies are removed; cropped or augmented copies and
neighbouring video frames stay.

**Split and leakage.** Groups come from the file-name stem (`convert_to_coco.py` `site_key`), and
`assign_splits` works per source. So:
- The same scene in two sources (beyond distance 4) can land in train in one and test in the
  other. With three copies of the helmet photos this is likely to matter. Not measured.
- Sources with random file names get one group per image, so video frames spread over splits.
- **The split is not stable between merges.** The class-aware assignment depends on the box
  counts, including pseudo boxes. `data/core`, each teacher set and `data/clean` each get their
  own split, and any later refinement or fine-tune pass can put round-1 test images into
  round-2 training. A fixed split map is needed (R6).

**Partial labels: the largest defect.** RF-DETR has no notion of "class not labelled in this
image". I read `rfdetr/models/criterion.py` (`loss_labels`): every query not matched to a box is
pushed to background for all classes. So in the planned `data/clean`:
- ~17k helmet-only images teach that vests, shoes, gloves and whole persons are background;
- the probation sets are cut down to shoes / gloves (`--source-classes`), so their ~14k images
  teach that helmets, heads, vests and persons are background.

The README and MODEL-PLAN say pseudo-labels fix this. **`run_large.sh` never calls
`pseudo_label.py`** (grep: no match). The measured smoke result (helmet F1 0.90, overall mAP50
0.63) fits this. Two further faults in the fix itself:
- MODEL-PLAN says `iscrowd=1` boxes are "never learned as objects". True, but RF-DETR removes
  them from the targets (`datasets/coco.py` line 906), which makes that region **background**.
  Only `--blank-ignore` protects it, and the run script does not pass it.
- `--blank-ignore` paints every ignore box grey (`merge_and_split.py` line 339). An uncertain
  **person** box would grey out the whole worker, including labelled helmets and shoes.

In-training validation has the same blind spot: best-checkpoint choice and early stopping use
val mAP that counts a correct vest on a helmet-only image as a false positive. `eval/evaluate.py`
handles this correctly; the trainer's own number does not.

**Class imbalance.** Helmet boxes outnumber chappal / barefoot boxes by perhaps 50 to 1 (exact
counts unknown until conversion). `rfdetr 1.13.2` has no class-balanced sampling switch. Repeat
images holding rare classes in the train json (O3).

**Small objects.** RF-DETR Large uses one stride-16 feature map (`RFDETRLargeConfig`:
`projector_scale = ["P4"]`, native 704). At 1024 a shoe in a gate photo is roughly 60-100 px:
fine. In far-field public images a shoe or glove is 10-25 px: hard at any size, and many sources
are 640 px or smaller, so going above 1024 adds no information. 1024 is the right ceiling.

## 3. Noise check

Method (`noise_check.py`): 2-fold cross-validation per group; a label is "confirmed" if a fold
model finds it (IoU >= 0.5, score >= 0.3); a source is dropped if agreement < 0.6 or missing
rate > 0.2; images are flagged at >= 2 bad labels.

What it does well: random label errors, missing boxes, junk sources. What it does not do:

1. **It cannot see systematic errors.** A source that maps every sneaker to `safety_shoes` is
   consistent with itself, the fold model learns the convention, agreement is high, it passes.
   The check answers "random noise?", not "right meaning?". The footwear problem passes straight
   through.
2. **It punishes the minority convention.** Footwear folds mix `hf_keremberke_ppe` (12k) with
   `rf_shoes_barefoot` (~515). Where definitions conflict, the fold model follows the big set and
   the small one scores low. The likely victim is the only barefoot / chappal source.
3. **Agreement measures model weakness as much as label noise.** A Medium model, 640 px, 12
   epochs, on shoes and gloves will miss many correct small boxes. A fixed 0.6 bar can drop a
   clean source, and the image flag removes exactly the hard images (small, occluded) that add
   the most. Judge at 1024.
4. **A failed check is silent.** `noise_failed` (line 112) marks every non-core source of the
   group "drop" and the run goes on to the long training without the footwear or gloves sets.
5. **The core judge (Medium@640, 15 epochs, ~1.5 h) is waste in the POC.** Its only candidate is
   `shel5k` (the probation sets are excluded on line 151), and `shel5k` is in the judge's own
   training data (`do_core` adds it), so the check is not honest. If SHEL5K's helmet boxes are
   hat-only, the judge could even drop it for the wrong reason. Remove the stage; the teachers
   (R1) do useful work with that time.
6. One source dropped for one group is dropped everywhere. Acceptable.

Thresholds: keep 0.6 / 0.2 as report lines, but do not let them remove a rare-class source
unattended (R5).

## 4. Training recipe

**Is RF-DETR Large the right model? (owner question)**

Yes for the detector. Alternatives, from my knowledge of the published models (licences to be
re-read on the repos before use):

| Option | Licence | Judgement for this task |
|---|---|---|
| RF-DETR Large (chosen) | Apache-2.0 code and weights (`config.py` `license`) | Top of the permissive real-time detectors on COCO, and the DINOv2 backbone adapts well to small mixed datasets. Keep. |
| D-FINE-L/X, DEIM, RT-DETRv2 | Apache-2.0 (as I recall) | Within about 1 mAP of RF-DETR on COCO. Switching is not where accuracy is lost here. A second detector fused by WBF may add 0.5-1.5 mAP and doubles CPU time: not now. |
| DEIMv2 (DINOv3 backbones) | code Apache-2.0; DINOv3 weights have their own licence | Needs a legal read. Skip. |
| YOLO family, non-AGPL | YOLOX and RTMDet are Apache-2.0; YOLOv7/v9 GPL, YOLO-NAS weights non-commercial, Ultralytics AGPL | YOLOX / RTMDet are older and weaker than RF-DETR. No reason to switch. |
| RF-DETR Medium @1024 | Apache-2.0 | Same backbone family, faster on CPU. Worth one side run only if CPU latency of Large is a problem (measure first, O7). |
| **Two-stage: person -> body-part crops -> small classifier** | repo's Stage B/C; EVA-02 MIT, ConvNeXt v1 Apache-2.0; RTMPose weights flagged in the repo | **The most useful addition for footwear and gloves**, and already designed in the repo (`make_crops.py`, `train_crop_classifiers.py`), just not in the run. Reasons: the gate decision is a per-item yes/no, the crop is cut from the full-size photo, the `no_gloves` / `no_shoes` hints become real negatives, and rare classes are easy to balance. Expected gain: not measurable from what exists; my estimate is a clear gain on footwear and gloves "not worn" recall at fixed precision, little on helmet and vest. Extra GPU: about 3-5 h (~$3-4). CPU: about 0.15 s per crop for `eva02_small` @336, so roughly +1-2 s per photo with pose; avoid EVA-02 base @448 on CPU. Both figures are estimates. |
| Foundation models (Grounding DINO, OWLv2, Florence-2, SigLIP, DINOv2) | Apache-2.0 / MIT as I recall | Too slow for the CPU gate as the main model. Useful in two cheap roles: (1) **label audit**: zero-shot sort of every footwear box crop into barefoot / sandal / casual shoe / boot per source, which answers "what does `shoes` mean in each set" with numbers (under 1 GPU hour, or CPU); (2) verifier for pseudo boxes. Under the repo's own conservative rule (a teacher carries its training data's licence) use them to filter and audit, not as the source of labels. |
| Stock RF-DETR COCO checkpoint as the **person** teacher | Apache-2.0, the same weights the training starts from | Use it. COCO already has `person`; it will beat a teacher trained on ~4k images and costs no training. |

Does this change the GPU plan? The detector plan stays. Add the audit (R3) before training and,
as the recommended second step in the same session, the feet and hands crop classifiers (O2).

**Settings in `train/train_rfdetr.py` checked against rfdetr 1.13.2**

| Item | Finding |
|---|---|
| LR schedule | **Not set.** The library default is `lr_scheduler="step"` with `lr_drop=100` (`config.py` lines 524, 1551): for 40 epochs the LR never drops. Pass cosine (R2). |
| Batch | `"auto"` on 96 GB picks the largest batch that fits and, per the library comment, "lr stays put": few large steps at an unscaled LR, and different from every earlier run. Pin 16. |
| Early stopping | On by default in the script (patience 12), on non-EMA val mAP50:95 that is biased by partial labels. With a cosine schedule it only cuts the run short. Turn off; pick the checkpoint with `eval/evaluate.py` on valid. |
| Multi-scale | Library default is per-batch with expanded scales: 864-1184 px at a 1024 base. Good. Keep. |
| Augmentation | Library default is horizontal flip only. Add mild colour and small affine (O4). Do not use `AUG_AGGRESSIVE` (vertical flip, 45-degree rotation: wrong for standing people). |
| EMA | On (decay 0.993). Good. |
| Mixed precision | `amp_dtype` auto = bf16 on this card. Good. |
| Gradient checkpointing | Not needed on 96 GB. Leave off. |
| Workers | Script default 8. Use 12 of the 16 vCPU. With 32 GB RAM and 1184 px batches, 16 workers plus prefetch can reach the limit; a fresh box has no swap, and one OOM-killed worker ends the run. Add a 16 GB swap file. |
| Resolution | 1024 is valid (multiple of 32; patch 16 x 2 windows). |
| Epochs | The 4090 run flattened by epoch 9 at constant LR. With cosine decay: 50 epochs, then a short low-LR pass on refined labels. Going from 40 to 60 at fixed labels likely adds well under 1 mAP; the schedule and the labels matter more. |
| Unreadable image | `skip_unreadable_images` is off: one bad file ends the run. Turn on. |
| Version | `rfdetr>=1.13,<2` floats. A new minor release mid-project changes defaults. Pin `==1.13.2`. |
| API use | `RFDETR.from_checkpoint`, `checkpoint_best_total.pth`, `last.ckpt`, `resume`, `log_per_class_metrics`, `run_test`, `gradient_checkpointing` all exist in 1.13.2. |
| Blackwell | torch from the cu128 index supports the card. The NVIDIA driver must be 570 or newer; `setup.sh` only checks that `nvidia-smi` exists. |

## 5. Evaluation

Good: `eval/evaluate.py detector` scores a class only on images whose source labels it, per
class, sliced by source. Missing for a gate decision:

1. **No per-person evaluation runs.** The script header promises "per-person pipeline scores";
   `do_eval` runs the detector part only, and the persons part needs own labelled photos.
2. **No operating point.** mAP averages over all thresholds; a gate needs one threshold per
   class. Add: threshold per class chosen on valid (highest recall at precision >= 0.95), then
   frozen and reported on test as recall, precision and counts with a bootstrap interval.
   `improper_footwear` test counts will be small, so the interval matters.
3. **No item-level decision metric.** Add an image-level "item present / absent" score on images
   that label the class: the nearest thing to pass/fail the public data allows.
4. **The YOLO comparison is not scored the same way.** `yolo_coco_eval.py` is not partial-label
   aware. It already writes `coco_dets_test.json`; feed that to `evaluate.py detector --pred`.
5. **No ONNX check.** The product runs ONNX on CPU. Export at fixed 1024, score the ONNX model
   with the same script, require the same AP within 0.5 point, and record seconds per photo on
   the 8-core server.
6. **The test split is not the product's domain.** The registry already has `own_site` (target
   500 photos). Even 200-300 consented gate photos used only as a test set would decide whether
   the model is fit for the gate. This is not a new public source and not needed to start the
   run, but no accuracy claim about the gate should be made without it.
7. Keep the split files. Last time the results were lost; `data/clean/*/_annotations.coco.json`
   and the split map must be among the pulled files or the test set cannot be rebuilt.

## 6. Run safety and cost

**Will it run unattended on plain Ubuntu 24.04?** Mostly: apt packages, venv, cu128 torch and
`/workspace` paths are handled and stage markers allow a rerun. Gaps:

| Risk | Where | Effect |
|---|---|---|
| Driver missing or too old | `setup.sh` line 61 | Stops with a message (good), but nothing installs it. Confirm `nvidia-smi` shows driver >= 570 before paying for hours. |
| Failed download is silent | `download_all.py` prints "FAILED ... continuing" and exits 0; `do_download` adds `|| true` | A wrong Roboflow or Kaggle key means the probation sets are simply absent and the long training runs without chappal data. **Largest waste risk.** |
| Licence says no | `check_licences.py` | Source silently leaves the merge. Same effect. |
| Noise check crashes | `noise_failed` | Same effect. |
| No test of Large@1024 before hour ~6 | stage order | A fault in the main training shows only after the judge and noise stages are paid for. |
| No resume inside `core` and noise folds | `do_core`, `noise_cv` | A stop repeats the stage. Only `large` resumes. |
| "Ended" marker also written on failure | line 76 | `ALL_STAGES_ENDED` appears on error too; whoever deletes the instance on that file destroys a run that could have continued. Write the exit code into it, use two names. |
| Failed box keeps billing | no alert | The puller must tell someone when the marker says failed or the log is silent for 30 minutes. |
| Pull list too small | README-hostinger | Add `last.ckpt` (hourly), `data/clean/*/_annotations.coco.json`, `data/coco/*.json`, `data/noise/*`, thresholds, `pip freeze`. |
| SHEL5K is manual | Mendeley | Unattended it is skipped: fine, but then say so in the result. |

Disk (300 GB) is ample; raw data is about 6-8 GB.

**Time and cost** (my estimate; assumes about 25-30 images/s for Large@1024 with 12 workers and
a clean train set of about 25k images; both unmeasured):

| Stage | Hours |
|---|---|
| Setup, download, licences, convert, preflight, smoke | 1 |
| Noise check: footwear + gloves, 2 folds each, Medium@1024, 12 epochs | 3 |
| Teachers: helmet, vest, footwear, gloves (Medium@1024, about 15 epochs); person from the COCO checkpoint | 5-6 |
| Pseudo-label, merge | 1 |
| **RF-DETR Large@1024, 50 epochs, cosine** | **14** (10-20) |
| Refinement: relabel with the student, 15 epochs at low LR | 5 |
| Eval, thresholds, ONNX export and check | 1 |
| **Total** | **about 32 h (24-45), about $25 ($19-35)** |
| YOLO26-L comparison (owner kept it; adds nothing to the shipped model) | +6 (4-8), about +$5 |
| Optional: feet / hands crop classifiers (O2) | +3-5, about +$3-4 |

For comparison, the script as written: about 20-28 h, $16-22, of which the core judge (~1.5 h)
is waste and the YOLO run is comparison only.

## 7. Changes

### REQUIRED before running (ranked)

**R1. Put the partial-label fix into the run.** `runpod/run_large.sh`: replace the `core` stage
with a `teachers` + `pseudo` stage and pass `--blank-ignore` in `do_merge`.

```bash
do_teachers() {   # one teacher per POC group, trained only on images that label the whole group
  for g in helmet vest footwear gloves; do
    python scripts/pseudo_label.py teacher-data --group "$g"
    python train/train_rfdetr.py --data "data/teacher/$g" --output "$RUNS/teacher_$g" \
      --variant medium --resolution 1024 --epochs 15 --no-early-stopping
    python scripts/pseudo_label.py calibrate --group "$g" --weights "$RUNS/teacher_$g/checkpoint_best_total.pth"
    python scripts/pseudo_label.py apply     --group "$g" --weights "$RUNS/teacher_$g/checkpoint_best_total.pth"
  done
  # person: stock COCO RF-DETR Large (Apache-2.0), no training; needs a small --stock-coco path in apply
}
```

Also needed:
- `scripts/merge_and_split.py` line 339: do not blank person boxes, and do not blank a box that
  overlaps a kept label:
  ```python
  person_id = cc.name_to_id["person"]
  kept = [a["bbox"] for a in anns if not a.get("iscrowd")]
  ignore_boxes = [a["bbox"] for a in anns if a.get("iscrowd") and a["category_id"] != person_id
                  and not any(_overlap(a["bbox"], k) for k in kept)]
  ```
- `pseudo_label.py teacher-data`: add `--exclude-sources` so the probation sets feed only the
  footwear and gloves teachers (owner rule).
- `docs/MODEL-PLAN.md` "Ignore-region option": correct the sentence; dropped crowd boxes become
  background unless blanked.

A per-image class mask in the loss is the exact alternative and saves the teacher hours. It is
feasible in 1.13.2 (the IA-BCE branch of `loss_labels` sums a query x class matrix; multiply its
columns by a per-image mask looked up by `image_id`). It patches library internals, so treat it
as an experiment after this run, not as the unattended default.

**R2. Fix the training call.** `train/train_rfdetr.py` lines 106-126 and `run_large.sh` line 181:

```python
        lr_scheduler="cosine", lr_scheduler_kwargs={"min_factor": 0.05},
        skip_unreadable_images=True,
```
```bash
  python train/train_rfdetr.py --data data/clean --output "$RUNS/rfdetr_l_1024" \
    --variant large --resolution 1024 --epochs 50 --batch-size 16 --grad-accum 1 \
    --num-workers 12 --no-early-stopping "${resume[@]}"
```
`requirements.txt` line 5: `rfdetr[train,loggers]==1.13.2`.

**R3. Settle footwear before training (CPU work, about an hour).**
- Read the real class list of `rf_safety_shoes_ljsov`, `rf_shoes_barefoot`, `rf_glove_6wnaj`
  from the downloads and fill `class_map`; pin a Roboflow version number instead of `latest`.
- Look at 100 boxes per footwear source and class (contact sheet), or run the zero-shot sort from
  section 4, and write down what `shoes`, `no_shoes`, `no_boots`, `shoe`, `casual_shoe` are.
- Choose one definition and apply it to all. Recommended for the POC: closed footwear vs open
  footwear or bare feet; then `sources.yaml` line 317 becomes `casual_shoe: safety_shoes`.
- If a source's meaning cannot be settled, leave that source out by decision, not by the noise check.

**R4. Check the helmet box convention.** For the duplicate pairs between `shel5k` and
`hard_hat_workers` (same photo, both labelled), compute the mean IoU of `helmet` boxes. If it is
below about 0.8, change `sources.yaml` line 179 to `{helmet: drop, head_with_helmet: helmet, ...}`.
Ten lines of Python on the converted json, no GPU. Add image area to `keep_priority`
(`merge_and_split.py` line 129, before `n_boxes`) so the full-size copy wins.

**R5. No silent data loss: stop instead of training on less.**
- New `preflight` stage after `convert`: fail if any POC source is missing or not commercial-OK,
  if a probation source has unmapped raw classes, or if any POC class has fewer train boxes than
  a floor (suggest 1,500 for `improper_footwear`, 2,000 for `gloves`). Print the per-source,
  per-class box table and read `LICENSE*` inside the Ultralytics download.
- `do_download`: remove `|| true`; make `download_all.py` exit non-zero when a download failed.
- `noise_failed` (line 112): in POC mode exit with an error instead of writing "drop".
- `do_merge`: if the noise verdicts would remove more than 30% of any POC class's boxes, stop
  with a message and wait for a decision. Waiting costs $0.78/h; the wrong run costs all of it.
- `noise_cv` line 135: `--resolution 1024`. Remove `do_core` and the teacher-judged groups in POC.

**R6. One fixed split for every stage.** `merge_and_split.py`: write `split_map.json`
(`site_id` -> split) on the first merge and add `--split-map` to reuse it in every later merge;
stratify on human labels only. Then tie near-copies across sources together: a second pHash pass
at distance <= 10 that only links groups (it deletes nothing); any linked cluster that spans
splits moves whole to test, else valid.

**R7. Decision-grade evaluation.** `eval/evaluate.py`: add `thresholds` (per class, on valid,
precision >= 0.95) and report test recall / precision / counts at those thresholds with a
bootstrap interval, plus image-level item presence. Choose the final checkpoint by
`evaluate.py` on valid among `checkpoint_best_total`, `checkpoint_best_ema` and the last one.
Score YOLO through `evaluate.py detector --pred`. Add an `export` stage: ONNX at 1024 and an
ONNX-vs-torch AP check.

**R8. Safe unattended behaviour.** `run_large.sh` line 76: write `RUN_DONE` or `RUN_FAILED` with
the exit code and stage name. Extend the pull list (section 6). Add a 16 GB swap file and a
driver-version check to `setup.sh`.

**R9. Smoke stage first.** Before anything long: Large@1024, 300 images, 1 epoch, batch 16, then
predict, `evaluate.py`, ONNX export. About 10 minutes. It proves driver, torch, rfdetr, memory
and the whole chain, and gives the real seconds per image so the cost table can be corrected
before the money is spent.

### OPTIONAL improvements (ranked by expected accuracy gain)

- **O1. Bare-hand class.** Append `no_gloves` (id 12) to `classes.yaml` and map `no_gloves` /
  `no_glove` to it instead of a hint. Gives the gloves decision a real negative.
- **O2. Feet and hands crop classifiers** (Stage C, already in the repo) after the detector, in
  the same GPU session. Use `eva02_small` or ConvNeXt for CPU. Settle the RTMPose weights
  licence first, or cut feet and hands from the person box for the single-person gate photo.
- **O3. Rare-class repeat sampling.** In the train json only, repeat images containing
  `improper_footwear` or `gloves` so each reaches roughly 10-15% of images (cap 4x).
- **O4. Mild augmentation**: `aug_config` = horizontal flip, brightness/contrast 0.2, small
  affine (scale 0.8-1.2, rotate +-7), light JPEG / blur. No vertical flip.
- **O5. Refinement pass** (in the recipe below): the trained student relabels the unlabelled
  classes, then 15 epochs at `--lr 2e-5 --lr-encoder 3e-5` from its own weights with the same
  split map. Typical gain is small but real on the partly labelled classes.
- **O6. Horizontal-flip test-time augmentation** (`rfdetr/_prediction/tta.py` exists): measure
  on valid; it doubles CPU time, so keep it only if recall at the fixed precision improves.
- **O7. Medium@1024 side run** only if Large is too slow on the CPU server.
- **O8. `check_licences.py`**: match licence names on word boundaries (`"mit"` matches inside
  "limited" today).

## Recommended max-accuracy recipe (given the datasets)

1. Setup, driver check, swap, **smoke** (R9).
2. Download, licences, convert, **preflight** (R5). Footwear and helmet-box audit, fix maps (R3, R4).
3. First merge with the fixed split map and cross-source linking (R6).
4. Noise check for footwear and gloves at 1024, with stop rules (R5).
5. Teachers for helmet, vest, footwear, gloves; person from the COCO checkpoint; pseudo-labels (R1).
6. Clean merge: `--blank-ignore`, same split map, rare-class repeats (O3).
7. **RF-DETR Large @1024, 50 epochs, cosine, batch 16, EMA, multi-scale, mild augmentation, no early stopping** (R2, O4).
8. Refinement: relabel with the student, 15 epochs at low LR (O5).
9. Thresholds on valid, test report, ONNX export and check (R7).
10. YOLO26-L comparison last (owner decision), scored with the same script.
11. Optional: feet / hands crop classifiers (O2).

**About 32 GPU hours (24-45), about $25 ($19-35); about 38 h and $30 with YOLO; credit for 60 h.**

## Final verdict

**APPROVED WITH REQUIRED CHANGES** (R1-R9). The model and resolution are right. The run script
at `b58dc70` would train the product model on labels that contradict each other (footwear) and
that mark most unlabelled PPE as background, with a flat learning rate, and could do so on less
data than intended without saying so.

---

# Re-check of 4f78aaa (14 Dec 2026)

Reviewed: `b58dc70..4f78aaa` on origin/main (14 commits), exported to a scratch folder and read
there; nothing run on a GPU, nothing pushed. Unit tests at `4f78aaa`: 86 pass. `bash -n` on the
three shell scripts and `compileall` on the Python: clean. Library calls checked against the
`rfdetr 1.13.2` wheel source.

Owner decisions taken as given: no YOLO26 (`WITH_YOLO=0`), max accuracy with the chosen datasets.

## FINAL VERDICT: FIX FIRST

Four small fixes (B1-B4, each 1 to 10 lines), then it is approved to run. None of them would
lose the whole run. Two lose accuracy without any message, one can leave the paid box waiting
unnoticed, one blocks the last stage.

**Updated cost estimate (no YOLO, with refinement and crop classifiers): about 37 GPU hours
(range 28-50), about $29 ($22-39) at $0.78/h.** Add the time the box waits at the GO gate and,
if it triggers, the noise gate ($0.78 per hour of waiting). Keep credit for 65 hours (about $50).
`runs/smoke/estimate.txt` gives the measured figure before GO; trust that over this one.

## What was checked and is correct

- **rfdetr 1.13.2 API.** `train(resolution=1024)` updates the model resolution and positional
  encoding (`detr.py` 586-630). `lr_scheduler="cosine"` with `min_factor`, `skip_unreadable_images`,
  `aug_config`, `trust_checkpoint` on the constructor and on `from_checkpoint`, `RFDETRInference`
  with `runtime_options`, `export(output_dir, format, shape, batch_size, output_name)`,
  `last.ckpt`, `checkpoint_best_total.pth`, `checkpoint_best_ema.pth`, `last_ema.pth`,
  `build_trainer(extra_callbacks=...)` and `data["class_name"]` on predictions all exist as used.
- **Group-only category lists** (teachers, noise folds): the Roboflow-format loader remaps
  sparse category ids from the train split, and our `supercategory` values do not trigger its
  parent-category filter.
- **Refinement start** (`--pretrain-weights` with our 12-class, 1024 px checkpoint): the loader
  takes the class count from the checkpoint and interpolates position embeddings. If refinement
  still came out worse, `select_final` includes the main pick, so the better model is kept.
- **Split map.** Written once in `split`, reused by every later merge; fixed sites never move;
  stratification uses human boxes only; `do_split` refuses to rebuild after GO.
- **Pseudo-label flow.** Teacher data honours probation limits, noise decisions and the split
  map; `apply` accumulates across groups in one file; reruns skip boxes already present; the
  refinement round writes to its own folder; evaluation scores a class only on images that
  human-label it, so pseudo boxes in valid / test never count as ground truth.
- **Thresholds and report.** Threshold = most true positives at precision >= 0.95 on valid,
  frozen for test; bootstrap over images; image-level presence; ties handled.
- **Run script.** Stage order, `set -e` behaviour inside `stage`, the lock, heartbeat, exit
  markers with stage and code, gates, `RECHECK`, resume of every training from `last.ckpt`.
- **setup.sh.** Driver floor check, swap, cu128 torch, GPU-visible check.
- **pull_results.sh on our server.** Read-only towards the GPU box, own folder, no secrets, never
  matches image files except the audit contact sheets, `last.ckpt` only hourly and only with
  more than 25 GB free. Expect roughly 1-2 GB of json and reports plus up to ~4 GB of checkpoints.

Not provable without the GPU box: real memory and speed at batch 16, ONNX export of this model
at 1024, behaviour when a finished training is resumed. The smoke stage covers the first two.

## Bugs to fix first

**B1. Alerts are masked by stale local markers.** `scripts/pull_results.sh:59-67, 94-103`.
rsync runs without `--delete`, so a marker removed on the GPU box stays in the local copy.
After GO, the local `PREFLIGHT_READY` remains, the `elif` chain stops there on every pull, and
neither `NOISE_DECISION_NEEDED` nor the STALE check is ever reached. Same for a local
`RUN_FAILED` after a restart. Effect: the box can wait at the noise gate, or hang, with no new
alert. Fix, before line 59 (the files come back if they still exist on the box):

```bash
rm -f "$DEST/runs/"{PREFLIGHT_READY,NOISE_DECISION_NEEDED,RUN_DONE,RUN_FAILED}
```

**B2. Ignore boxes are almost never blanked.** `scripts/merge_and_split.py:320`. `kept` contains
person boxes. After `teacher_person` nearly every image has a person box covering the worker,
so every uncertain shoe / glove / vest box "touches a kept label" and stays unblanked, which
RF-DETR then trains as background. That is the fault R1 was meant to remove, and the wording in
my own R1 snippet caused it. Fix:

```python
    kept = [a["bbox"] for a in anns if not a.get("iscrowd") and a["category_id"] != person_id]
```
Adjust the matching case in `tests/test_merge_rules.py`.

**B3. No guard on what the cross-source linking does to the split.**
`scripts/merge_and_split.py:501-505`, `scripts/preflight.py`. Links use pHash distance <= 10
with transitive closure, and a linked group moves whole to test if any member is in test. If
unrelated photos chain together at distance 10 (not measured on this data), a large share of
train moves to test and the model trains on less, with only a line in the log. Fix in
`preflight.py` (reads `data/base/split_report.json`, which already holds the counts and
`links`): fail when train has under 70% of the images, and print the link numbers in
`preflight.txt`:

```python
rep = json.loads(Path("data/base/split_report.json").read_text())
n = {s: rep[s]["images"] for s in ("train", "valid", "test")}
share = n["train"] / max(1, sum(n.values()))
lines.append(f"split: {n}, train share {share:.2f}, links {rep.get('links')}")
if share < 0.70:
    fails.append(f"train share {share:.2f} < 0.70: cross-source linking moved too much "
                 f"({rep.get('links')}); rerun the split with --link-dist 8 or 6")
```
(`MERGE_COMMON` then needs a `LINK_DIST` variable so the same value is used in every merge.)

**B4. An ONNX difference stops the run for good.** `runpod/run_large.sh:466-467`.
`evaluate.py compare` exits 1 when ONNX and torch differ by more than 0.5 point. `export` then
never completes, `crops` never runs, the result is `RUN_FAILED`, and every rerun fails the same
way. The model is already final at that point, so report it instead:

```bash
  python eval/evaluate.py compare ... --out "$F/onnx_check.json" \
    || echo "!! ONNX and torch differ by more than 0.5 point: see $F/onnx_check.json (report only)"
```

## Should fix (not blocking)

**S1. A dead teacher is silent.** `runpod/run_large.sh:371`. If a teacher is useless (bad
training, or a class-name mismatch), `calibrate` writes threshold 0.99 with recall 0 and the run
goes on with no pseudo-labels for that group. Stop instead:

```bash
  python -c "import json,sys; t=json.load(open(sys.argv[1])); sys.exit(0 if any(v['recall_at_high']>=0.2 for v in t.values()) else 1)" \
    "$RUNS/teacher_$g/thresholds.json" || { echo "!! teacher $g finds almost nothing at precision 0.95"; return 1; }
```

**S2. The smoke stage does not touch the code that runs after GO.** `run_large.sh:235-248`.
It proves training, predict, evaluate and export. It does not run `pseudo_label.py calibrate /
apply`, the merge with `--pseudo-dir --blank-ignore --repeat-classes`, `evaluate.py select /
thresholds / report`, or the crop scripts; the unit tests cannot import rfdetr either. A fault
there shows hours in. It is recoverable (rerun continues), but adding these calls on the
300-image smoke set costs about five minutes.

**S3. Noise flags can still remove up to 30% of a class unattended.** `run_large.sh:330`. The
per-image flag rule is unchanged and tends to hit hard, small examples. Use `--max-drop 0.15`
so a person decides sooner.

## Notes on the implementer's deviations

- `rfdetr[train,loggers,augment]==1.13.2`: fine. rfdetr logs and skips an augmentation it cannot
  build, so read the smoke log for a "skipped" line before GO.
- `trust_checkpoint=True`: fine, only our own run outputs are loaded that way.
- Crop classifiers from the person box: fine as a measurement. Two limits to state with the
  result: part of the crop labels come from pseudo boxes, so "detector + crop" on those images is
  partly circular; and `infer/pipeline.py` still expects pose crops, so these classifiers are not
  usable in the product pipeline until that is changed. The stage costs about 3 hours.
- Roboflow versions not pinned but recorded at download: acceptable; pin them after this run.
- GO gate: good. Before `touch runs/GO`, read `runs/audit/class_list.txt` and the contact sheets
  (footwear meaning), `runs/audit/helmet_iou.json`, the box table and link numbers in
  `runs/preflight/preflight.txt`, and `runs/smoke/estimate.txt`.

## Hours by stage (estimate)

| Stage | Hours |
|---|---|
| Download to smoke (before GO) | 1.5 |
| Noise check, 4 fold trainings at 1024 | 3 |
| Teachers (helmet, vest, footwear, gloves) + pseudo-labels + person | 7-8 |
| Clean merge | 0.3 |
| RF-DETR Large@1024, 50 epochs | 14 (10-20) |
| Select, refinement (relabel + 15 epochs), select | 6 |
| Thresholds, test report, TTA check, ONNX | 1 |
| Feet / hands crop classifiers | 3 |
| **Total** | **about 37 h (28-50), about $29 ($22-39)** |
