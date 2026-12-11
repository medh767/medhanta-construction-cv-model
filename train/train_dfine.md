# Train the comparison detector: D-FINE-L (or DEIM-D-FINE-L)

We train a second detector on the same data and keep whichever scores better
on **our** validation split (per-class mAP and per-person `not_worn` recall). We can
also fuse the two with Weighted Boxes Fusion (`infer/pipeline.py --dfine-onnx`).

| | D-FINE | DEIM (D-FINE based) |
|---|---|---|
| Repo | https://github.com/Peterande/D-FINE | https://github.com/Intellindust-AI-Lab/DEIM |
| Code licence | Apache-2.0 | Apache-2.0 |
| Pretrained | COCO and Objects365 to COCO, sizes S/M/L/X | COCO; Objects365 checkpoint only for X |
| Why | strong on small objects, fast | same model family, trains faster to the same mAP |

**Weights licence note.** The D-FINE README says checkpoints trained on Objects365
(`*_obj365`, `*_obj2coco`) "may be subject to the Objects365 dataset terms". For the
**product** model, start from the **COCO-only** checkpoint (`dfine_l_coco.pth`)
unless the owner accepts that risk. The Objects365 start is fine for the comparison run.

## 1. Install (RunPod pod, after `runpod/setup.sh`)

```bash
cd /workspace
git clone https://github.com/Peterande/D-FINE.git
cd D-FINE
python -m venv /workspace/venv-dfine && . /workspace/venv-dfine/bin/activate
pip install -r requirements.txt
pip install onnx onnxsim onnxruntime-gpu      # for the export step
mkdir -p weights
wget -P weights https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_coco.pth
wget -P weights https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_l_obj365.pth
```

Use a separate venv: D-FINE pins its own torch/torchvision versions.

## 2. Point D-FINE at our data

`scripts/merge_and_split.py` already wrote COCO files. D-FINE reads them as-is.
Edit `configs/dataset/custom_detection.yml`:

```yaml
task: detection
evaluator:
  type: CocoEvaluator
  iou_types: ['bbox', ]
num_classes: 11                 # 10 PPE + person (configs/classes.yaml); 10 if you merged with --no-person
remap_mscoco_category: False
train_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: /workspace/eaacs-ppe/data/merged/train/
    ann_file: /workspace/eaacs-ppe/data/merged/train/_annotations.coco.json
    return_masks: False
    transforms:
      type: Compose
      ops: ~
  shuffle: True
  num_workers: 8
  drop_last: True
  collate_fn:
    type: BatchImageCollateFunction
val_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: /workspace/eaacs-ppe/data/merged/valid/
    ann_file: /workspace/eaacs-ppe/data/merged/valid/_annotations.coco.json
    return_masks: False
    transforms:
      type: Compose
      ops: ~
  shuffle: False
  num_workers: 8
  drop_last: False
  collate_fn:
    type: BatchImageCollateFunction
```

Our category ids are 1..11. With `remap_mscoco_category: False`, D-FINE uses the ids
as class indices, so index 0 stays unused. That is harmless. To save the slot, set
`num_classes: 12` and keep the ids as they are. Do not renumber the ids.

Our `iscrowd: 1` boxes (ignore regions from pseudo-labelling) are dropped by D-FINE's
`ConvertCocoPolysToMask`, which is what we want. They are not trained as objects.

## 3. Higher input resolution (accuracy first)

D-FINE trains at 640 by default. For CCTV with small helmets, use 960 or 1024. Make
three edits in the D-FINE repo:

1. `configs/dfine/include/dataloader.yml`: set the `Resize` op `size: [1024, 1024]` for
   train and val, and set the `collate_fn` `base_size: 1024`.
2. `configs/dfine/include/dfine_hgnetv2.yml`: set `eval_spatial_size: [1024, 1024]`.
3. Lower `total_batch_size` (for example 8 on one 80 GB GPU) and keep the learning
   rate scaled to match.

## 4. Train (one GPU; for more GPUs set `--nproc_per_node=N`)

```bash
export model=l
CUDA_VISIBLE_DEVICES=0 torchrun --master_port=7777 --nproc_per_node=1 train.py \
  -c configs/dfine/custom/dfine_hgnetv2_${model}_custom.yml \
  --use-amp --seed=0 -t weights/dfine_l_coco.pth \
  --output-dir /workspace/eaacs-ppe/runs/dfine_l_1024

# Objects365 start (comparison):
#   -c configs/dfine/custom/objects365/dfine_hgnetv2_${model}_obj2custom.yml -t weights/dfine_l_obj365.pth
```

## 5. Test on our split

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --master_port=7777 --nproc_per_node=1 train.py \
  -c configs/dfine/custom/dfine_hgnetv2_${model}_custom.yml \
  --test-only -r /workspace/eaacs-ppe/runs/dfine_l_1024/best_stg2.pth
```

For a like-for-like comparison with RF-DETR, export to ONNX (step 6). Then run
`eval/evaluate.py detector --dfine-onnx ...` on the same `test/_annotations.coco.json`.

## 6. Export to ONNX (used by infer/pipeline.py)

```bash
python tools/deployment/export_onnx.py --check \
  -c configs/dfine/custom/dfine_hgnetv2_${model}_custom.yml \
  -r /workspace/eaacs-ppe/runs/dfine_l_1024/best_stg2.pth
```

The exported model takes `images` (1x3xHxW, RGB, 0..1, resized to the training size)
and `orig_target_sizes` (1x2, [w, h]). It returns `labels`, `boxes` (xyxy, original
pixels) and `scores`. `infer/pipeline.py` reads the input names from the ONNX file
itself.

## DEIM instead of D-FINE

Same steps in the DEIM repo (`configs/deim_dfine/deim_hgnetv2_l_coco.yml` as the base,
then edit `configs/dataset/custom_detection.yml` as above, `-t` with the DEIM-D-FINE-L
COCO checkpoint from the DEIM README). DEIM reaches D-FINE accuracy in about half
the epochs, so it costs less on RunPod.
