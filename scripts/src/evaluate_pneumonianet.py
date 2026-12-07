"""Standalone test-split evaluation for PneumoniaNet.

Kept separate from `eval.py` so the shared evaluation pipeline stays untouched.
Reads the cached test split, scores a trained checkpoint and writes its metrics,
classification report, confusion matrix and ROC curve into the runs directory.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write PNGs, no window needed
import matplotlib.pyplot as plt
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

from loader import load_split
from preprocess import build_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PneumoniaNet on the cached test split")
    parser.add_argument("--model_path", default="models/pneumonia_pneumonianet_seed42.keras")
    parser.add_argument("--data_dir", default="../../../chest_xray_cache")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Decision threshold used for the headline metrics")
    parser.add_argument("--bootstrap", type=int, default=1000,
                        help="Bootstrap resamples for the ROC-AUC confidence interval (0 disables)")
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def metrics_at(y_true, probs, threshold):
    """Binary metrics for a fixed decision threshold."""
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


def bootstrap_auc(y_true, probs, n_resamples, seed):
    """Percentile bootstrap CI for ROC-AUC."""
    if n_resamples <= 0:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        index = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[index])) < 2:
            continue
        values.append(roc_auc_score(y_true[index], probs[index]))
    if not values:
        return None
    return {
        "resamples": int(len(values)),
        "lower": float(np.percentile(values, 2.5)),
        "upper": float(np.percentile(values, 97.5)),
    }


def save_confusion_matrix(cm, threshold, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(cm, cmap="Blues")
    labels = ["Normal (0)", "Pneumonia (1)"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"PneumoniaNet test confusion matrix (threshold {threshold:g})")
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value > cm.max() / 2 else "black", fontsize=13)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc_curve(y_true, probs, auc, path):
    fpr, tpr, _ = roc_curve(y_true, probs)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, color="#0E7B81", linewidth=2, label=f"ROC-AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("PneumoniaNet test ROC curve")
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")

    gpus = tf.config.list_physical_devices("GPU")
    print(f"[INFO] TensorFlow {tf.__version__} | GPUs visible: {[g.name for g in gpus] or 'none'}")

    xts, yts = load_split(args.data_dir, "test")
    print(f"[INFO] test split: {xts.shape[0]} images ({int(yts.sum())} pneumonia, "
          f"{int((yts == 0).sum())} normal)")

    test_ds = build_dataset(xts, yts, args.batch_size)
    model = tf.keras.models.load_model(model_path)
    probs = model.predict(test_ds, verbose=0).ravel()
    y_true = yts.astype(int)

    auc = float(roc_auc_score(y_true, probs))
    headline = metrics_at(y_true, probs, args.threshold)

    fpr, tpr, thresholds = roc_curve(y_true, probs)
    youden_index = int(np.argmax(tpr - fpr))
    youden_threshold = float(thresholds[youden_index])
    youden = metrics_at(y_true, probs, youden_threshold)

    sweep = [metrics_at(y_true, probs, t) for t in np.arange(0.30, 0.71, 0.05)]

    record = {
        "model": str(model_path),
        "split": "test",
        "images": int(len(y_true)),
        "roc_auc": auc,
        "roc_auc_ci": bootstrap_auc(y_true, probs, args.bootstrap, args.seed),
        "headline": headline,
        "youden": youden,
        "threshold_sweep": sweep,
    }

    out = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = model_path.stem
    json_path = out / f"{tag}_test_metrics.json"
    report_path = out / f"{tag}_test_report.txt"
    cm_path = out / f"{tag}_test_confusion_matrix.png"
    roc_path = out / f"{tag}_test_roc.png"

    json_path.write_text(json.dumps(record, indent=2))

    lines = [
        f"PneumoniaNet test evaluation: {model_path}",
        f"images: {len(y_true)} | ROC-AUC: {auc:.4f}",
        "",
        f"At threshold {args.threshold:g}:",
        f"  accuracy    {headline['accuracy']:.4f}",
        f"  recall      {headline['recall']:.4f}",
        f"  precision   {headline['precision']:.4f}",
        f"  f1          {headline['f1']:.4f}",
        f"  specificity {headline['specificity']:.4f}",
        f"  confusion   {headline['confusion_matrix']}",
        "",
        f"At Youden threshold {youden_threshold:.4f}:",
        f"  accuracy    {youden['accuracy']:.4f}",
        f"  recall      {youden['recall']:.4f}",
        f"  precision   {youden['precision']:.4f}",
        f"  f1          {youden['f1']:.4f}",
        f"  specificity {youden['specificity']:.4f}",
        "",
        "Threshold sweep:",
    ]
    for row in sweep:
        lines.append(
            f"  {row['threshold']:.2f}  acc {row['accuracy']:.4f}  "
            f"rec {row['recall']:.4f}  prec {row['precision']:.4f}  f1 {row['f1']:.4f}"
        )
    report_path.write_text("\n".join(lines) + "\n")

    save_confusion_matrix(
        np.array([[headline["confusion_matrix"]["tn"], headline["confusion_matrix"]["fp"]],
                  [headline["confusion_matrix"]["fn"], headline["confusion_matrix"]["tp"]]]),
        args.threshold,
        cm_path,
    )
    save_roc_curve(y_true, probs, auc, roc_path)

    print("\n".join(lines))
    if record["roc_auc_ci"]:
        ci = record["roc_auc_ci"]
        print(f"\nROC-AUC bootstrap 95% CI: [{ci['lower']:.4f}, {ci['upper']:.4f}]")
    print(f"\n[INFO] written: {json_path}")
    print(f"[INFO] written: {report_path}")
    print(f"[INFO] written: {cm_path}")
    print(f"[INFO] written: {roc_path}")


if __name__ == "__main__":
    main()
