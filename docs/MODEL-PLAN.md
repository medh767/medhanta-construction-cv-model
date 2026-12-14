# Model plan (decided 11 Dec 2026, accuracy first)

```
frame ─► Stage A  PPE detector (RF-DETR-L @1024, + D-FINE-L for comparison / WBF)
      │           tiled inference on big CCTV frames (supervision.InferenceSlicer)
      ├► Stage B  persons + 17 body points (RTMDet-m person + RTMPose-l, rtmlib ONNX)
      ├► Stage C  body-part crops ─► crop classifiers (EVA-02 / ConvNeXt, timm)
      └► Stage D  fusion per worker+item ─► ByteTrack + 2 s vote ─► zone rules ─► JSON
```

## Stage A: PPE detector (trained)

| | Main | Comparison |
|---|---|---|
| Model | **RF-DETR Large** (`RFDETRLarge`) | **D-FINE-L** (or DEIM-D-FINE-L) |
| Licence | Apache-2.0 (code + Large weights) | Apache-2.0 (code); start from the COCO checkpoint for the product |
| Pretraining | Roboflow's COCO checkpoint (DINOv2 backbone; Roboflow states the Apache models are commercially usable) | COCO, or Objects365 then COCO |
| Input | 1024 px (multiple of 32); try 1280 with gradient checkpointing | 1024 px |
| Script | `train/train_rfdetr.py` | `train/train_dfine.md` |

**Licence finding:** RF-DETR **XLarge and 2XLarge are NOT Apache-2.0**. They ship
under PML 1.0 in `rfdetr[plus]`, and commercial self-hosting needs a Roboflow Enterprise
licence. So the main model is **Large at high resolution**, not 2XL.
`train_rfdetr.py` refuses XL/2XL unless `--allow-pml` is given, for a comparison run only.

Pick the better model on **our** validation split (per-class mAP@0.5 and, most of all,
per-person `not_worn` recall after Stage D). Optional: fuse both with Weighted Boxes
Fusion (`ensemble_boxes`, MIT) via `infer/pipeline.py --detector ... --dfine-onnx ...`.
This costs about 2x inference time.

**Small and far workers:** `--tile` runs SAHI-style slicing (tile = training resolution,
20% overlap) plus one full-frame pass, merged with per-class NMS. Use it on CCTV frames
larger than about 1.3x the model input.

Classes: the 11 PPE categories (incl. `no_gloves`, bare hands) plus `person` (12). The detector's person boxes rescue
far workers that the pose model's person detector misses.

## Stage B: body points (not trained at first)

RTMDet-m person (COCO + Objects365) and RTMPose-l (body7, 384x288), both from
OpenMMLab (Apache-2.0). We run them through **rtmlib** (Apache-2.0, ONNX Runtime), so
no mmcv/MMPose build is needed. Output: 17 COCO keypoints + confidence per worker.
The confidence is used as visibility: a part is "visible" when its keypoints score ≥ 0.4
(`eaacs_ppe/keypoints.py`).

Licence note: the RTMPose body7 weights were trained on 7 public pose datasets, some of
them research-only (for example AI Challenger). Before the product ships, check the
model-zoo terms or fine-tune RTMPose on COCO only, which is CC BY 4.0 annotations.
Marked as an open item.

## Stage C: part-crop classifiers (trained)

**First round (POC, review O2): no pose model.** While the RTMPose licence is open,
`scripts/make_crops.py --mode box` (the default) cuts **feet** (bottom ~20% of the person box,
widened) and **hands** (middle band, widened) straight from the person box; feet touching the
image bottom are `not_visible`. Only the feet (footwear) and hands (gloves) classifiers are
trained, with EVA-02 Small (MIT), and `eval/eval_crops.py` scores them alone and inside the
per-person decision. The keypoint crops below (`--mode pose`) are the later full version.

From the keypoints, `eaacs_ppe/keypoints.py` cuts high-resolution crops from the
**original frame**, not the resized detector input:

| Region | Crop | Items (3 classes each: worn / not_worn / not_visible) |
|---|---|---|
| head | 1.6 x shoulder width, around the face keypoints, shifted up for the helmet | helmet, eye, ear, mask |
| torso | shoulders + hips + margin | vest, harness |
| hands | one crop per visible wrist, pushed along the forearm | gloves |
| feet | one crop per visible ankle | footwear |

Backbone via timm. Weights licences were checked on the HF model cards:

| Backbone | Weights licence | Use |
|---|---|---|
| `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | MIT | **default** |
| `convnext_base.fb_in22k_ft_in1k_384` | Apache-2.0 | faster alternative |
| `eva02_small_patch14_336.mim_in22k_ft_in1k` | MIT | edge devices |
| ConvNeXt-**V2** (all FCMAE weights) | **CC-BY-NC-4.0** | **not allowed** |

`eaacs_ppe/crop_model.py` refuses backbones whose weights licence is not permissive.

Labels for crops (`scripts/make_crops.py`), in order of trust:
1. person `<item>_status` (own data)
2. status hints ("NO-Safety Vest" boxes)
3. item box inside the region (positive gives worn, negative gives not_worn)
4. source labels the item exhaustively, the part is clearly visible, the worker is
   ≥ 100 px tall, and there is no box: not_worn (only for items without a negative class)
5. part keypoints invisible: not_visible

Otherwise the label is -1 (ignored by the loss). Rare `not_worn` crops are
over-sampled, and the best epoch is chosen by mean `not_worn` recall.

## Stage D: fusion, tracking, zone rules

Per worker and item (`eaacs_ppe/fusion.py`, unit tested):

- evidence for worn = noisy-OR(0.9 x detector positive score, 0.9 x crop p(worn))
- evidence for not_worn = noisy-OR(0.9 x detector negative score, e.g. `no_helmet`, 0.9 x crop p(not_worn))
- **worn** if worn evidence ≥ 0.5 and it beats the not_worn evidence
- **not_visible** if the body part is not clearly visible (keypoint visibility < 0.4 or crop p(not_visible) ≥ 0.5)
- **not_worn** if not_worn evidence ≥ 0.5, or (absence rule) the part is visible, worn evidence < 0.15, the worker is tall enough for that item (helmet/vest 40 px, mask/footwear 80 px, eye/ear/gloves 100 px) and the item has no negative detector class or a crop was checked
- else **not_visible**

This follows plan rule 3: `not_worn` only when the body part is clearly visible.

Detector item boxes are attached to the worker whose matching region contains ≥ 50%
of the box. A helmet held in the hand is therefore not counted as worn.

**Tracking:** ByteTrack (`trackers` package by Roboflow, Apache-2.0). It replaced
`supervision.ByteTrack`, and the algorithm is MIT. **Decision window 2 s:**
`TrackVoter` keeps the last 2 s per track and item. At least 3 visible frames are needed.
`not_worn` needs ≥ 60% of the confidence-weighted visible votes, and `worn` needs
≤ 50% not_worn. Anything in between is not_visible ("needs check").

**Zones** (`configs/zones.yaml`): per camera, polygons in 0..1 coordinates. The worker's
zone holds the bottom centre of their box. Each zone lists the required items (plan
section 2: helmet + footwear always; vest on roads; harness at height; eye + gloves for
welding, etc.). The decision is:
- `non_compliant`: any required item is not_worn
- `needs_check`: any required item is not_visible
- `compliant`: all required items are worn

### Output (one JSON per worker; `infer/pipeline.py`)

```json
{"camera": "gate1", "frame": 1520, "time_s": 60.8, "utc": "2026-12-11T10:15:00+00:00",
 "track_id": 17, "bbox": [812.0, 240.5, 96.0, 260.0], "zone": "work_at_height",
 "required": ["helmet", "footwear", "harness"],
 "decision": "non_compliant", "missing": ["harness"], "not_visible": [],
 "items": {"helmet": {"status": "worn", "confidence": 0.97,
                      "evidence": {"detector_worn": 0.91, "detector_not_worn": 0.0,
                                   "crop": [0.95, 0.03, 0.02], "visibility": 0.88}},
           "harness": {"status": "not_worn", "confidence": 0.84, "evidence": {...}},
           "...": {}}}
```

## Key data issue: partial labels

Each public dataset labels only some classes (see `docs/DATASETS.md`). If we merge them
naively, an unlabelled vest becomes "background" and the detector learns to miss
vests. The code handles this in three layers.

1. **Per-source "labelled classes" table.** `configs/sources.yaml` `labels:` lists the
   categories each source boxes exhaustively. It is copied into every image as
   `labelled_categories`. It is used by:
   - evaluation (`eval/evaluate.py` scores class *c* only on images that label *c*)
   - crop labels (rule 4 above is used only when the item is labelled)
   - pseudo-labelling (which images need which teacher)
2. **Teacher-student pseudo-labelling** (`scripts/pseudo_label.py`, review R1):
   - Teachers for helmet, vest, footwear and gloves (`configs/classes.yaml` `teacher_groups`),
     each trained only on images whose source labels the whole group, with the same
     `data/split_map.json` as the main model (no test image is ever a teacher's train image).
     RF-DETR Medium @ 1024, 15 epochs, commercial-OK data only; probation sources count for
     footwear and gloves only.
   - The **person** teacher is not trained: the stock COCO RF-DETR Large checkpoint
     (Apache-2.0) already knows `person`; it is only calibrated.
   - Calibrate a per-class score where precision >= 0.95 on the teacher's valid split.
   - Run the teacher on the images that do not label its classes (`--source-classes` limits
     what a probation source is trusted for). Boxes above the threshold are added as
     `pseudo: true` (with score and teacher name).
   - Boxes between 0.3 and the threshold become **ignore boxes** (`iscrowd: 1`).
   - After the main model: a **refinement round** (O5): the student relabels the same images,
     then 15 epochs at a low learning rate on the same split map.
3. **Ignore boxes.** An uncertain box is stored with `iscrowd: 1`.
   - RF-DETR and D-FINE drop `iscrowd=1` boxes from the training targets. Dropping a box
     does **not** make it "don't care": the pixels stay in the image and, with no target
     there, the detector learns them as **background**. So the ignore box only helps if
     the region is also hidden from the loss.
   - That is what `merge_and_split.py --blank-ignore` does (the default run uses it): it
     paints ignore regions grey in a copy of the **train** image (valid and test are never
     changed). It never blanks a person box (that would grey out the worker with his
     labelled helmet and shoes) and never a box that overlaps a kept label.
   - In evaluation pycocotools and `eval/evaluate.py` treat ignore boxes as "don't care".
   - A stronger variant, not implemented, is a per-image class mask in the detection
     loss (federated loss): the classification loss is only computed for
     `labelled_categories ∪ pseudo_labelled_categories`. It needs a patch to RF-DETR's
     `SetCriterion`, so treat it as a later experiment if pseudo-labels are not enough.

## Evaluation (`eval/evaluate.py`)

- **One split for every stage** (review R6): the first merge writes `data/split_map.json`
  (site -> split); teachers, noise folds, the clean merge and the refinement all reuse it.
  The split is stratified on **human** labels only (never pseudo-labels), and near-duplicate
  images across sources (pHash distance <= 10) are kept in one split.
- **Split by site or source**, never by image (`merge_and_split.py`). Use
  `--test-sources` to hold out whole own sites as the final "new site" test.
- **Checkpoint choice** on valid only: best_total, best_ema and last_ema are scored by
  `evaluate.py select`; the test split is used once, for the final report.
- **Operating point** (review R7): per-class score thresholds where precision >= 0.95 on
  valid (`evaluate.py thresholds`); the test report gives recall and precision at those
  thresholds with 95% bootstrap intervals (resampled by image) and image-level presence
  (`evaluate.py report`). Flip TTA is kept only if it raises valid recall at that precision.
- **Detector:** mAP@0.5 and mAP@0.5:0.95 per class, sliced by source, site_type,
  lighting and other image fields.
- **Shipped model check:** ONNX export at 1024, ONNX-vs-torch AP within 0.005 per class, CPU
  latency (report only).
- **Per person (main number):** `not_worn` recall per item. This is the share of real
  violations caught. Target ≥ 0.90 for helmet and vest. The report also gives
  not_worn precision, false alarms on worn, and the full 3x3 confusion. It is sliced
  by **distance** (near/mid/far), **lighting**, **clothing** (saree, dhoti...),
  site_type and source. `eval/eval_crops.py` gives the same per-person numbers for
  footwear and gloves three ways: detector only, crop classifier only, detector + crop.
- Own Indian photos must be in val and test from day one. Public data has no saree,
  chappal or bamboo scaffolding.

## Training order (first round, `runpod/run_large.sh`)

1. Download, licence check, convert; CPU audits (helmet box convention SHEL5K vs Hard Hat
   Workers with automatic remap; footwear / gloves class list and contact sheets).
2. First merge on human labels -> `data/split_map.json`; preflight (hard failures).
3. Smoke stage: Large@1024 on 300 images, 1 epoch, predict, evaluate, ONNX export; it
   measures the speed and corrects the hour estimate. **Then the run waits for GO.**
4. Noise check (footwear, gloves; 2-fold CV at 1024); stop if > 15% of a class would go.
5. Teachers (helmet, vest, footwear, gloves) + stock COCO person teacher; pseudo-labels.
6. Clean merge (same split map, blank-ignore, rare-class repeats), RF-DETR-L @ 1024,
   50 epochs, cosine LR, batch 16, mild augmentation, no early stopping.
7. Checkpoint choice on valid; refinement round; choice again.
8. Thresholds on valid, test report, flip-TTA check, ONNX export + check, CPU latency.
9. Crops (person-box feet / hands), then the feet and hands crop classifiers, scored per person.
10. Report per-item not_worn recall by distance, lighting and clothing. Weak slices tell
    us what own photos to collect next. (D-FINE-L and YOLO26 comparisons are not in the
    default run.)
