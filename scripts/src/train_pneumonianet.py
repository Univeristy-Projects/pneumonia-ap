"""Dedicated training entry point for PneumoniaNet.

Architecture: electronics-10-02949, Table 2 / Figure 3 (page 6).
Kept in its own file so the shared `train.py` pipeline stays untouched; only
the reusable, side-effect-free helpers are imported from it.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write PNGs, no window needed
import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from loader import load_split
from preprocess import build_dataset, class_weights
from pneumonianet import build_pneumonianet
from train import get_optimizer, get_flops, latency_ms, save_curves


def parse_args():
    parser = argparse.ArgumentParser(description="Train PneumoniaNet on the cached chest X-ray splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--data_dir", default="../../../chest_xray_cache")
    parser.add_argument("--optimizer", type=str, default="adamw")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--monitor", default="val_auc",
                        help="Validation metric watched by EarlyStopping / ReduceLROnPlateau")
    parser.add_argument("--patience", type=int, default=10, help="EarlyStopping patience in epochs")
    parser.add_argument("--no_hflip", action="store_true",
                        help="Disable random horizontal flips during training")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Decision threshold used for recall / precision reporting")
    parser.add_argument("--runs_dir", default="runs", help="Where curves and metrics are written")
    return parser.parse_args()


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"[INFO] TensorFlow {tf.__version__} | GPUs visible: {[g.name for g in gpus] or 'none'}")

    xtr, ytr = load_split(args.data_dir, "train")
    xva, yva = load_split(args.data_dir, "val")
    print(xtr.dtype, xtr.shape, xtr.min(), xtr.max())   # expect uint8, (N, H, W), 0, 255

    train_ds = build_dataset(xtr, ytr, args.batch_size, training=True,
                             seed=args.seed, hflip=not args.no_hflip)
    val_ds = build_dataset(xva, yva, args.batch_size)

    weights = class_weights(ytr)
    print(f"Class Weights: {weights}")

    input_shape = xtr.shape[1:] + (1,)
    model = build_pneumonianet(input_shape)

    optimizer = get_optimizer(args.optimizer, learning_rate=args.lr)
    loss = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1)
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    monitor_mode = "min" if args.monitor.endswith("loss") else "max"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor=args.monitor, mode=monitor_mode,
                                         patience=args.patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=args.monitor, mode=monitor_mode,
                                             factor=0.5, patience=5),
    ]

    t0 = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, class_weight=weights,
                        epochs=args.epochs, callbacks=callbacks)
    train_minutes = (time.perf_counter() - t0) / 60

    run_name = f"pneumonia_pneumonianet_seed{args.seed}"
    Path("models").mkdir(exist_ok=True)
    save_filename = f"models/{run_name}.keras"
    model.save(save_filename)
    print(f"[INFO] Model successfully saved to: {save_filename}")

    # ---- metrics at the restored best epoch ----
    val_probs = model.predict(val_ds, verbose=0).ravel()
    val_pred = (val_probs >= args.threshold).astype(int)
    h = history.history
    metric_curve = h[args.monitor]
    best_index = int(np.argmin(metric_curve)) if monitor_mode == "min" else int(np.argmax(metric_curve))
    flops, flops_method = get_flops(model)
    record = {
        "run": run_name,
        "params": int(model.count_params()),
        "flops": flops,
        "gflops": None if flops is None else round(flops / 1e9, 3),
        "flops_method": flops_method,
        "threshold": args.threshold,
        "val_recall": float(recall_score(yva, val_pred)),
        "val_precision": float(precision_score(yva, val_pred)),
        "val_roc_auc": float(roc_auc_score(yva, val_probs)),
        "monitor": args.monitor,
        "best_epoch": best_index + 1,
        "best_monitor_value": float(metric_curve[best_index]),
        "hflip": not args.no_hflip,
        "epochs_run": len(h["loss"]),
        "train_minutes": round(train_minutes, 2),
        "latency_ms_per_img": round(latency_ms(model), 3),
        "history": {k: [float(v) for v in vals] for k, vals in h.items()},
    }

    out = Path(args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_name}.json").write_text(json.dumps(record, indent=2))
    save_curves(history, out / f"{run_name}_curves.png", run_name)
    print(f"[INFO] Metrics and learning curves written to {out}/")


if __name__ == "__main__":
    main()
