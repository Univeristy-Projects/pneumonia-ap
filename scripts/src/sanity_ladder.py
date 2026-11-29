"""Run the five pipeline sanity checks using the project's cached train/val data.

Run from scripts/src:
  python3 sanity_ladder.py --data_dir ../../../chest_xray_cache

The baseline check automatically evaluates models/
pneumonia_resnet50_seed*.keras. Override the search with --baseline_glob.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import recall_score, roc_auc_score

from loader import load_split
from models import MODEL_REGISTRY
from preprocess import build_dataset


RESULTS = []


def result(name, passed, detail):
    line = f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}"
    print(line)
    RESULTS.append(line)
    return passed


def build_model(name, input_shape):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; choose from {list(MODEL_REGISTRY)}")
    model = MODEL_REGISTRY[name](input_shape)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
    )
    return model


def balanced_sixteen(images, labels, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        if len(indices) < 8:
            raise ValueError(f"Need at least 8 examples of class {label}")
        chosen.extend(rng.choice(indices, size=8, replace=False))
    rng.shuffle(chosen)
    return images[chosen], labels[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="../../../chest_xray_cache")
    parser.add_argument("--model", default="light_cnn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--baseline_glob",
        default="models/pneumonia_resnet50_seed*.keras",
        help="Glob for the saved ResNet-50 seed checkpoints",
    )
    parser.add_argument("--expected_recall", type=float, default=None)
    parser.add_argument("--output", default="sanity_ladder_results.txt", help="Text file for the check results")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    x_train, y_train = load_split(args.data_dir, "train")
    x_val, y_val = load_split(args.data_dir, "val")
    y_train, y_val = np.asarray(y_train).astype(int), np.asarray(y_val).astype(int)
    input_shape = tuple(x_train.shape[1:]) + (1,)

    # 1. Inspect a real batch after the same preprocessing used by training.
    batch_images, batch_labels = next(iter(build_dataset(
        x_train[:8], y_train[:8], batch_size=8
    )))
    batch_ok = (
        batch_images.shape[0] == 8
        and batch_images.shape[-1] == 1
        and np.isfinite(batch_images.numpy()).all()
        and float(tf.reduce_min(batch_images)) >= 0.0
        and float(tf.reduce_max(batch_images)) <= 1.0
        and set(np.unique(batch_labels.numpy()).tolist()).issubset({0.0, 1.0})
    )
    result(
        "1. Input batch and labels",
        batch_ok,
        f"shape={tuple(batch_images.shape)}, pixel range="
        f"[{float(tf.reduce_min(batch_images)):.3f}, "
        f"{float(tf.reduce_max(batch_images)):.3f}], "
        f"labels={batch_labels.numpy().astype(int).tolist()}",
    )

    # 2. A randomly initialized binary classifier should start near ln(2).
    val_ds = build_dataset(x_val, y_val, batch_size=64)
    untrained = build_model(args.model, input_shape)
    initial_loss = float(untrained.evaluate(val_ds, verbose=0, return_dict=True)["loss"])
    initial_ok = abs(initial_loss - np.log(2.0)) <= 0.25
    result("2. Initial loss", initial_ok, f"{initial_loss:.4f} (reference ln(2) = 0.6931)")

    # 3. Overfit one balanced set of 16 examples.
    x16, y16 = balanced_sixteen(x_train, y_train, args.seed)
    overfit_ds = build_dataset(x16, y16, batch_size=4)  # 4 updates per epoch
    memorizer = build_model(args.model, input_shape)

    before = float(memorizer.evaluate(
        overfit_ds, verbose=0, return_dict=True
    )["loss"])

    memorizer.fit(overfit_ds, epochs=200, verbose=0)

    # Evaluate with dropout disabled, just as for the initial loss.
    after = float(memorizer.evaluate(
        overfit_ds, verbose=0, return_dict=True
    )["loss"])

    overfit_ok = after < 0.10
    result("3. Overfit one batch", overfit_ok,
           f"evaluation loss {before:.4f} -> {after:.4f} (target < 0.10)")

    # 4. Deliberately permuting labels should leave validation discrimination near chance.
    shuffled_labels = np.random.default_rng(args.seed).permutation(y_train)
    shuffled_ds = build_dataset(
        x_train, shuffled_labels, batch_size=64, training=True, seed=args.seed
    )
    shuffled_model = build_model(args.model, input_shape)
    shuffled_model.fit(shuffled_ds, epochs=3, verbose=0)
    val_probs = shuffled_model.predict(val_ds, verbose=0).ravel()
    shuffled_auc = float(roc_auc_score(y_val, val_probs))
    shuffled_ok = 0.35 <= shuffled_auc <= 0.65
    result("4. Shuffled-label control", shuffled_ok, f"validation ROC-AUC={shuffled_auc:.4f} (chance=0.50)")

    # 5. Re-evaluate all saved ResNet-50 seeds with the same validation loader.
    baseline_paths = sorted(glob.glob(args.baseline_glob))
    if len(baseline_paths) < 3:
        result(
            "5. Baseline rerun",
            False,
            f"found {len(baseline_paths)} checkpoint(s); expected at least 3 "
            f"using {args.baseline_glob}",
        )
    else:
        recalls = []
        for baseline_path in baseline_paths:
            baseline = tf.keras.models.load_model(baseline_path)
            probabilities = baseline.predict(val_ds, verbose=0).ravel()
            predictions = (probabilities >= 0.4).astype(int)
            recall = float(recall_score(y_val, predictions, pos_label=1))
            recalls.append(recall)
            print(f"    {Path(baseline_path).name}: validation recall={recall:.4f}")

        mean_recall = float(np.mean(recalls))
        std_recall = float(np.std(recalls, ddof=1))
        matches = (
            args.expected_recall is None
            or abs(mean_recall - args.expected_recall) <= 0.02
        )
        expectation = (
            "no target supplied for comparison"
            if args.expected_recall is None
            else f"target={args.expected_recall:.4f}, tolerance=0.0200"
        )
        result(
            "5. Baseline rerun",
            matches,
            f"n={len(recalls)}, validation recall mean={mean_recall:.4f}, "
            f"std={std_recall:.4f}; {expectation}",
        )

    Path(args.output).write_text("\n".join(RESULTS) + "\n", encoding="utf-8")
    print(f"results saved to {args.output}")


if __name__ == "__main__":
    main()
