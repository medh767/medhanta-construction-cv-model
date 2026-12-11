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

Classes: the 10 PPE categories plus `person` (11). The detector's person boxes rescue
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
2. **Teacher-student pseudo-labelling** (`scripts/pseudo_label.py`):
   - For each class group (`configs/classes.yaml` `teacher_groups`), train a teacher only
     on images whose source labels the whole group. Teachers are RF-DETR Medium @ 1024
     on commercial-OK data only.
   - Calibrate a per-class score where precision ≥ 0.95 on the teacher's val split.
   - Run the teacher on the other sources. Boxes above the threshold are added as
     `pseudo: true` (with score and teacher name).
   - Boxes between 0.3 and the threshold become **ignore regions**. Then train the
     student (the main detector) on the filled data.
   - TODO items in the script: TTA, two-teacher agreement, a 100-box hand audit per
     class, and a second noisy-student round.
3. **Ignore-region option.** An uncertain box is stored with `iscrowd: 1`.
   - RF-DETR and D-FINE both drop `iscrowd=1` boxes from the training targets, so they
     are never learned as objects.
   - `merge_and_split.py --blank-ignore` also paints those regions grey in a copy of
     the image. The detector then never sees the uncertain object as background either.
   - pycocotools treats them as "don't care" in evaluation.
   - A stronger variant, not implemented, is a per-image class mask in the detection
     loss (federated loss): the classification loss is only computed for
     `labelled_categories ∪ pseudo_labelled_categories`. It needs a patch to RF-DETR's
     `SetCriterion`, so treat it as a later experiment if pseudo-labels are not enough.

## Evaluation (`eval/evaluate.py`)

- **Split by site or source**, never by image (`merge_and_split.py`). Use
  `--test-sources` to hold out whole own sites as the final "new site" test.
- **Detector:** mAP@0.5 and mAP@0.5:0.95 per class, sliced by source, site_type,
  lighting and other image fields.
- **Per person (main number):** `not_worn` recall per item. This is the share of real
  violations caught. Target ≥ 0.90 for helmet and vest. The report also gives
  not_worn precision, false alarms on worn, and the full 3x3 confusion. It is sliced
  by **distance** (near/mid/far), **lighting**, **clothing** (saree, dhoti...),
  site_type and source.
- Own Indian photos must be in val and test from day one. Public data has no saree,
  chappal or bamboo scaffolding.

## Training order (first round)

1. Smoke test: 1 epoch on a 2,000-image subset, all scripts end to end (about 30 min).
2. Teachers: helmet, vest, footwear, person first (biggest gaps); then gloves, eye,
   mask, ear, harness.
3. Pseudo-label, merge (commercial-only for the product), then train RF-DETR-L @ 1024 (main).
4. D-FINE-L @ 1024 on the same split (comparison).
5. Crops, then the four crop classifiers.
6. Pipeline on test, then `evaluate.py persons`. Compare: A alone, A+C, A+D-FINE (WBF)+C.
7. Report per-item not_worn recall by distance, lighting and clothing. Weak slices tell
   us what own photos to collect next.
