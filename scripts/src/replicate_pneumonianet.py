"""Paper-protocol replication run for PneumoniaNet (binary task).

Mirrors the training recipe reported in Electronics 2021, 10, 2949:
Adam with lr 1e-3, 100 epochs, no class weighting, no label smoothing, 256x256
inputs, and the paper's augmentation set (random horizontal/vertical flips,
random horizontal/vertical shear, random rotation, additive noise).

The data split is *not* changed: this keeps the project's patient-grouped
train/val/test split so the result stays directly comparable with the rest of
the repository. Nothing in the shared pipeline is modified.
"""
import argparse
import json
import time
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")                      # write PNGs, no window needed
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from pneumonianet import build_pneumonianet
from preprocess import load_split as load_cached_split
from train import get_flops, latency_ms, save_curves


def parse_args():
    parser = argparse.ArgumentParser(description="Paper-protocol PneumoniaNet replication (binary)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (the paper does not state one; 32 fits the 256px model on 4GB)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Paper uses Adam with lr 0.001")
    parser.add_argument("--size", type=int, default=256, help="Paper input size")
    parser.add_argument("--manifest", default="splits.json")
    parser.add_argument("--cache_dir", default="../../../chest_xray_cache")
    parser.add_argument("--noise", type=float, default=10.0, help="Gaussian noise stddev on the 0-255 scale")
    parser.add_argument("--rotation", type=float, default=0.05, help="Rotation factor (+/- fraction of 2*pi)")
    parser.add_argument("--shear", type=float, default=0.1, help="Shear factor")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold (paper uses argmax == 0.5 for binary)")
    parser.add_argument("--runs_dir", default="runs")
    return parser.parse_args()


def build_augmenter(args):
    """Paper augmentations, applied to a whole batch."""
    layers = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical", seed=args.seed),
            keras.layers.RandomShear(args.shear, args.shear, fill_mode="reflect",
                                     seed=args.seed + 1),
            keras.layers.RandomRotation(args.rotation, fill_mode="reflect",
                                        seed=args.seed + 2),
        ],
        name="paper_augment",
    )

    def augment(images, labels):
        images = layers(images, training=True)
        if args.noise > 0:
            images = images + tf.random.normal(
                tf.shape(images), stddev=args.noise, dtype=tf.float32
            )
        images = tf.clip_by_value(images, 0.0, 255.0)
        return images, labels

    return augment


def build_dataset(images, labels, args, training):
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(len(images), seed=args.seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda x, y: (tf.cast(x[..., tf.newaxis], tf.float32), tf.cast(y, tf.float32)),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).batch(args.batch_size)
    if training:
        augment = build_augmenter(args)
        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(
        lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def metrics_at(y_true, probs, threshold):
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate(model, dataset, y_true, threshold):
    probs = model.predict(dataset, verbose=0).ravel()
    auc = float(roc_auc_score(y_true, probs))
    headline = metrics_at(y_true, probs, threshold)
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    youden_threshold = float(thresholds[int(np.argmax(tpr - fpr))])
    return {
        "roc_auc": auc,
        "headline": headline,
        "youden": metrics_at(y_true, probs, youden_threshold),
    }


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:                              # grow on demand instead of grabbing a fixed block
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"[INFO] TensorFlow {tf.__version__} | GPUs visible: {[g.name for g in gpus] or 'none'}")

    xtr, ytr, _ = load_cached_split(args.cache_dir, args.size, "train", args.manifest)
    xva, yva, _ = load_cached_split(args.cache_dir, args.size, "val", args.manifest)
    xts, yts, _ = load_cached_split(args.cache_dir, args.size, "test", args.manifest)
    print(f"[INFO] {args.size}px cache: train {xtr.shape} val {xva.shape} test {xts.shape}")

    train_ds = build_dataset(xtr, ytr, args, training=True)
    val_ds = build_dataset(xva, yva, args, training=False)
    test_ds = build_dataset(xts, yts, args, training=False)

    input_shape = xtr.shape[1:] + (1,)
    model = build_pneumonianet(input_shape)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.BinaryCrossentropy(),      # paper: plain cross-entropy
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    t0 = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)
    train_minutes = (time.perf_counter() - t0) / 60

    run_name = f"pneumonia_pneumonianet_paperproto_seed{args.seed}"
    Path("models").mkdir(exist_ok=True)
    save_filename = f"models/{run_name}.keras"
    model.save(save_filename)
    print(f"[INFO] Model saved to: {save_filename}")

    h = history.history
    val_metrics = evaluate(model, val_ds, yva.astype(int), args.threshold)
    test_metrics = evaluate(model, test_ds, yts.astype(int), args.threshold)
    flops, flops_method = get_flops(model)
    best_auc_epoch = int(np.argmax(h["val_auc"])) + 1

    record = {
        "run": run_name,
        "protocol": "paper (Adam 1e-3, 100 epochs, no class weights, no label smoothing, "
                    "256px, flip/shear/rotation/noise augmentation)",
        "split": "patient-grouped project split (unchanged)",
        "params": int(model.count_params()),
        "flops": flops,
        "gflops": None if flops is None else round(flops / 1e9, 3),
        "flops_method": flops_method,
        "final_epoch": len(h["loss"]),
        "best_val_auc_epoch": best_auc_epoch,
        "best_val_auc": float(h["val_auc"][best_auc_epoch - 1]),
        "val": val_metrics,
        "test": test_metrics,
        "train_minutes": round(train_minutes, 2),
        "latency_ms_per_img": round(latency_ms(model), 3),
        "history": {k: [float(v) for v in vals] for k, vals in h.items()},
    }

    out = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_name}.json").write_text(json.dumps(record, indent=2))
    save_curves(history, out / f"{run_name}_curves.png", run_name)

    for split, result in (("val", val_metrics), ("test", test_metrics)):
        head = result["headline"]
        print(f"[{split}] AUC {result['roc_auc']:.4f} | acc {head['accuracy']:.4f} | "
              f"recall {head['recall']:.4f} | precision {head['precision']:.4f} | "
              f"f1 {head['f1']:.4f} | specificity {head['specificity']:.4f}")
    print(f"[INFO] best val AUC {record['best_val_auc']:.4f} at epoch {best_auc_epoch}")
    print(f"[INFO] metrics and curves written to {out}/")


if __name__ == "__main__":
    main()
