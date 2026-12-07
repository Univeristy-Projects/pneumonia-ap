# Pneumonia Detection from Chest X-rays

Binary classification of chest X-rays (**normal** vs **pneumonia**) with a patient-grouped, frozen train / validation / test split. The repository compares from-scratch CNNs (`simple_cnn`, `residual_cnn`, `convnext`, `light_cnn` in [`models.py`](scripts/src/models.py)) against a two-stage fine-tuned ResNet-50 baseline ([`resnet50_2.py`](scripts/src/resnet50_2.py)).

The reference model in this README is the **Residual CNN with 4 blocks** (`residual_cnn --num_blocks 4`), the strongest recorded from-scratch candidate on the validation split.

## Reproduce the main result

Run all commands from `scripts/src`. The environment is pinned in `requirements.txt`; the exact settings are in `config.yaml`.

### 1. Install the environment

```
# from the repository root
pip install -r requirements.txt
cd scripts/src
```

### 2. Get the data

Download the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle:

[https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

Arrange it as:

```
../../../chest_xray/
├── train/{NORMAL,PNEUMONIA}/
├── val/{NORMAL,PNEUMONIA}/
└── test/{NORMAL,PNEUMONIA}/
```

The frozen patient-grouped split is already in `splits.json`. **Do not re-split.**

### 3. Build the image cache

```
python preprocess_cli.py cache \
  --manifest splits.json \
  --data-dir ../../../chest_xray \
  --cache-dir ../../../chest_xray_cache \
  --size 224
```

The training scripts read `x.npy` / `y.npy` per split, so export the cache once:

```
python - <<'PY'
from pathlib import Path
import numpy as np

cache = Path("../../../chest_xray_cache")
for split in ("train", "val", "test"):
    with np.load(cache / "size_224" / f"{split}.npz") as data:
        out = cache / split
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "x.npy", data["x"])
        np.save(out / "y.npy", data["y"])
PY
```

If `../../../chest_xray_cache/{train,val,test}/x.npy` already exists, skip this step.

### 4. Train the five seeds

```
for seed in 42 43 44 45 46; do
  python train.py \
    --model_name residual_cnn \
    --num_blocks 4 \
    --seed "$seed" \
    --epochs 30 \
    --batch_size 64 \
    --optimizer adamw \
    --lr 3e-4 \
    --data_dir ../../../chest_xray_cache
done
```

Each run writes `models/pneumonia_residual_cnn_b4_seed<seed>.keras`, `runs/pneumonia_residual_cnn_b4_seed<seed>.json`, and its learning curves.

### 5. Aggregate the validation result

```
python pilot_table.py --runs_dir runs
```

`pilot_table.py` reports mean ± 95% Student-t margin over the five seeds and writes `runs/pilot_table.txt`.

**Reference validation result** (five seeds, restored best epoch, threshold 0.4):

| Metric | Value |
| --- | --- |
| Recall (pneumonia) | **0.9830 ± 0.0059** |
| Precision (pneumonia) | **0.9561 ± 0.0059** |
| ROC-AUC | **0.9862 ± 0.0035** |
| Accuracy (last seed) | **0.95** |
| Macro-F1 (last seed) | **0.94** |

The validation split has 874 images; one image is about 0.11 recall points. A successful reproduction should land within the reported margin; small differences are expected across GPUs and TensorFlow builds.

### 6. Score the test split once

After the configuration is final, evaluate all five checkpoints on the frozen test split:

```
python eval.py \
  --model_name residual_cnn \
  --num_blocks 4 \
  --data_dir ../../../chest_xray_cache
```

This writes `residual_cnn_b4.txt` and `residual_cnn_b4_confusion_matrix.png`. Report the mean ± 95% CI over the five checkpoints; do not tune anything on the test split.

### 7. ResNet-50 baseline

The baseline uses ImageNet weights, a frozen backbone for two warm-up epochs, then fine-tuning from `conv5` with a 10× smaller learning rate:

```
for seed in 42 43 44 45 46; do
  python resnet50_2.py \
    --seed "$seed" \
    --epochs 30 \
    --batch_size 64 \
    --lr 1e-4 \
    --fine_tune_lr 1e-5 \
    --warmup_epochs 2 \
    --data_dir ../../../chest_xray_cache \
    --tau 0.4
done
```

Each run writes `models/pneumonia_resnet50_seed<seed>.keras` and a validation record in `runs/`. Re-run `pilot_table.py` to put the baseline next to the custom models using the same seeds.

## Data

| Item | Value |
| --- | --- |
| Source | [Kaggle: Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Paul Mooney) |
| Snapshot | 5,856 JPEG files, downloaded from Kaggle (local files dated 27 Oct 2026) |
| Licence | CC BY 4.0 |
| Split manifest | `scripts/src/splits.json` |
| Manifest checksum | `sha256 90b20fbee957d733c6e97689d8995f90a32f76eab4d34a24373d74c6fec71a95` |
| Split rule | patient-grouped, `dataset.py --mode group --seed 42 --ratios 0.70 0.15 0.15` |
| Dropped rows | 32 byte-identical duplicate files (first path kept), 0 mixed-label groups |
| Kept images | 5,824 (4,082 train / 874 val / 868 test) |

Class balance in the frozen split:

| Split | Normal | Pneumonia | Total | Patients |
| --- | ---: | ---: | ---: | ---: |
| train | 1,106 | 2,976 | 4,082 | 1,957 |
| val | 237 | 637 | 874 | 411 |
| test | 236 | 632 | 868 | 421 |

The split is patient-grouped: no patient (filename `person####` or `IM-####`) appears in more than one split. The test split is scored once, for the final configuration, on every seed.

## Configuration

`config.yaml` records the settings used for the reference run: data paths, image size, model, optimizer, learning rate, batch size, epochs, early-stopping rule, augmentation, evaluation threshold, and the seed list. The entry points expose the run choices as command-line flags; the commands above pass the same values explicitly.

| Item | Value |
| --- | --- |
| Model | Residual CNN, 4 residual blocks, sigmoid head |
| Input | 224 × 224, 1 channel, scaled to \[0, 1\] |
| Optimizer · LR | AdamW (weight decay 1e-4, clipnorm 1.0) · 3×10⁻⁴ |
| Loss | binary cross-entropy, label smoothing 0.1 |
| Batch size · epochs | 64 · at most 30 |
| Early stopping | `val_loss`, patience 8, restore best weights |
| LR schedule | ReduceLROnPlateau on `val_auc`, factor 0.5, patience 5 |
| Augmentation | brightness ±25.5, contrast \[0.9, 1.1\] |
| Class weights | balanced, computed from the train split |
| Decision threshold | 0.4 |
| Seeds | 42, 43, 44, 45, 46 (S = 5) |
| Environment | Python 3.12.15, TensorFlow 2.21.0, Keras 3.15.1 |

## Repository layout

```

README.md                    this file
scripts/src/
├──requirements.txt             pinned Python dependencies
├──config.yaml                  recorded settings for the reference run
├── splits.json              frozen train / val / test manifest
├── dataset.py               patient grouping, duplicate removal, split audit
├── preprocess.py            resize/cache, augmentation, class weights
├── preprocess_cli.py        cache, EDA, batch checks
├── models.py                simple / residual / ConvNeXt / light CNNs
├── train.py                 single-seed training, validation record, curves
├── validation.py            multi-seed validation report and confusion matrix
├── eval.py                  multi-seed test report and confusion matrix
├── pilot_table.py           mean ± 95% margin across seeds
├── resnet50_2.py            two-stage ResNet-50 baseline
├── resnet_pilot.py          validation records for saved ResNet-50 checkpoints
├── sanity_ladder.py         five pipeline sanity checks
└── training_loop.sh         five-seed ConvNeXt b3 loop
```

No model weights are committed. Checkpoints, run records, plots, and caches are written locally and are ignored by Git.
