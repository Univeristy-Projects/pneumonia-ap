# Pneumonia Detection — Reproducibility Pack

Binary classification of chest X-rays (**normal** vs **pneumonia**) with
[PneumoniaNet](scripts/src/pneumonianet.py), a 50-layer CNN transcribed from
Alsharif et al., *Electronics* 2021, 10, 2949, and a two-stage fine-tuned
ResNet-50 baseline ([scripts/src/resnet50_2.py](scripts/src/resnet50_2.py)).

Everything needed to rebuild the reported number is in this repository:
`requirements.txt`, `config.yaml`, the frozen split manifest
(`scripts/src/splits.json`), and the training/evaluation scripts.

## Reproduce the main result

≈ 15 min on a GPU; longer on CPU. Tested with Python 3.10.22 and the exact
versions pinned in `requirements.txt`.

Run all commands from `scripts/src`.

### 1. Install the environment

```bash
# from the repository root
pip install -r requirements.txt
cd scripts/src
```

### 2. Get the data

Download the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle:

<https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

Arrange it as:

```text
../../../chest_xray/
├── train/{NORMAL,PNEUMONIA}/
├── val/{NORMAL,PNEUMONIA}/
└── test/{NORMAL,PNEUMONIA}/
```

The frozen split is already stored in `splits.json`. **Do not re-split.**

### 3. Build the image cache

```bash
python preprocess_cli.py cache \
  --manifest splits.json \
  --data-dir ../../../chest_xray \
  --cache-dir ../../../chest_xray_cache \
  --size 224
```

The training scripts read `x.npy` / `y.npy` per split, so export the cache once:

```bash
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

If `../../../chest_xray_cache/{train,val,test}/x.npy` already exists, skip this
step.

### 4. Train the main model

```bash
python train_pneumonianet.py \
  --seed 42 \
  --epochs 40 \
  --batch_size 64 \
  --optimizer adamw \
  --lr 3e-4 \
  --data_dir ../../../chest_xray_cache \
  --threshold 0.4
```

This writes `models/pneumonia_pneumonianet_seed42.keras` and the run record
`runs/pneumonia_pneumonianet_seed42.json`.

### 5. Evaluate on the test split

```bash
python evaluate_pneumonianet.py \
  --model_path models/pneumonia_pneumonianet_seed42.keras \
  --data_dir ../../../chest_xray_cache \
  --threshold 0.4 \
  --runs_dir runs
```

**Expected result (seed 42, threshold 0.4, frozen test split of 868 images):**

| Metric | Value |
| --- | ---: |
| ROC-AUC | **0.9855** |
| F1 (pneumonia) | **0.9702** |
| Precision (pneumonia) | **0.9612** |
| Recall (pneumonia) | **0.9794** |
| Accuracy | **0.9562** |

Reference outputs from the seed-42 run (not committed; regenerate them with the
commands above): `runs/pneumonia_pneumonianet_seed42_test_metrics.json` and
`runs/pneumonia_pneumonianet_seed42_test_report.txt`.

Small differences are expected across GPUs and TensorFlow builds. A successful
reproduction should land within a few hundredths of these values.

### 6. Repeat over the fixed seed list

`config.yaml` fixes the seed list to **42, 43, 44, 45, 46** for every model:

```bash
for seed in 42 43 44 45 46; do
  python train_pneumonianet.py --seed "$seed" \
    --epochs 40 --batch_size 64 --optimizer adamw --lr 3e-4 \
    --data_dir ../../../chest_xray_cache --threshold 0.4
done
```

Evaluate each checkpoint, then report mean ± sd across the seeds. Use the same
seed list for the ResNet-50 baseline; a gain is only meaningful if it is larger
than the seed-to-seed spread.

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

The split is patient-grouped: no patient (filename `person####` or
`IM-####`) appears in more than one split. The test split is scored once, for
the final configuration, on every seed.

## Configuration

`config.yaml` is the single written record of the reported settings: data
paths, image size, model, optimizer, learning rate, batch size, epochs,
early-stopping rule, augmentation, evaluation threshold, and the seed list.
The entry points expose the run choices (seed, epochs, batch size, optimizer,
learning rate, threshold, data path) as command-line flags; architecture and
loss constants live in the code. Both are recorded here and in the commands
above.

The hyperparameter summary for the report is copied from `config.yaml`:

| Item | Value |
| --- | --- |
| Model | PneumoniaNet (binary sigmoid head) |
| Input | 224 × 224, 1 channel, scaled to [0, 1] |
| Optimizer · LR | AdamW (weight decay 1e-4, clipnorm 1.0) · 3×10⁻⁴ |
| Loss | binary cross-entropy, label smoothing 0.1 |
| Batch size · epochs | 64 · at most 40 |
| Early stopping | `val_auc`, patience 10, restore best weights |
| LR schedule | ReduceLROnPlateau on `val_auc`, factor 0.5, patience 5 |
| Augmentation | horizontal flip, brightness ±25.5, contrast [0.9, 1.1] |
| Class weights | balanced, computed from the train split |
| Decision threshold | 0.4 (Youden threshold also reported) |
| Seeds | 42, 43, 44, 45, 46 (S = 5) |
| Environment | Python 3.10.22, TensorFlow 2.21.0, Keras 3.12.4 |

## Baseline

The strongest baseline is a two-stage fine-tuned ResNet-50
(`scripts/src/resnet50_2.py`): ImageNet weights, frozen backbone for 2 warm-up
epochs, then fine-tuning from `conv5` with a 10× smaller learning rate.

```bash
python resnet50_2.py --seed 42 --epochs 30 --batch_size 64 \
  --lr 1e-4 --fine_tune_lr 1e-5 --warmup_epochs 2 \
  --data_dir ../../../chest_xray_cache --tau 0.4
```

It writes `models/pneumonia_resnet50_seed42.keras` and a validation record in
`runs/`. Run it with the same seed list as the main model.

## Repository layout

```text
README.md                    this file
requirements.txt             pinned Python dependencies
config.yaml                  every setting that changes the result
scripts/src/
├── splits.json              frozen train / val / test manifest
├── preprocess_cli.py        build the 224/256 px cache, EDA, batch checks
├── pneumonianet.py          PneumoniaNet architecture
├── train_pneumonianet.py    main-result training entry point
├── evaluate_pneumonianet.py test evaluation, threshold sweep, ROC/CM plots
├── replicate_pneumonianet.py paper-protocol replication (256 px)
├── train.py                 earlier model sweep (simple/residual/light CNN, ConvNeXt)
├── eval.py                  multi-seed evaluation for the sweep
├── resnet50_2.py            two-stage ResNet-50 baseline
└── sanity_ladder.py         five pipeline sanity checks
```

No model weights are committed. Checkpoints, run records, plots, and caches are
written locally and are ignored by Git.
