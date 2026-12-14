import argparse
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from loader import load_split
from models import LayerScale
from preprocess import build_dataset


def probabilities(model, x, y, batch_size):
    ds = build_dataset(x, y, batch_size=batch_size)
    return model.predict(ds, verbose=0).ravel().astype("float64")


def latency_ms(model, runs=100):
    x = np.zeros((1, *model.input_shape[1:]), dtype="float32")
    for _ in range(10):
        model(x, training=False)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        model(x, training=False).numpy()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def groups_for(splits_json, split, labels):
    records = json.load(open(splits_json))["records"]
    records = sorted((r for r in records if r["split"] == split), key=lambda r: r["path"])
    if len(records) != len(labels) or any(r["label"] != int(l) for r, l in zip(records, labels)):
        print(f"[WARN] {split}: splits.json order does not match the cache; groups not saved")
        return None
    return np.array([r["group"] for r in records])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--pattern", required=True)
    p.add_argument("--data_dir", default="../../../chest_xray_cache")
    p.add_argument("--splits_json", default="splits.json")
    p.add_argument("--out", default="preds")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--skip_test", action="store_true")
    a = p.parse_args()

    Path(a.out).mkdir(exist_ok=True)
    xv, yv = load_split(a.data_dir, "val")
    xt, yt = load_split(a.data_dir, "test")
    gv = groups_for(a.splits_json, "val", yv)
    gt = groups_for(a.splits_json, "test", yt)
    paths = sorted(glob.glob(a.pattern))
    if not paths:
        raise FileNotFoundError(a.pattern)
    for path in paths:
        seed = int(re.search(r"seed(\d+)", path).group(1))
        model = tf.keras.models.load_model(path, custom_objects={"LayerScale": LayerScale})
        out = dict(
            y_val=yv.astype(int), p_val=probabilities(model, xv, yv, a.batch_size),
            latency_ms=latency_ms(model), seed=seed, params=int(model.count_params()),
        )
        if gv is not None:
            out["g_val"] = gv
        if not a.skip_test:
            out.update(y_test=yt.astype(int), p_test=probabilities(model, xt, yt, a.batch_size))
            if gt is not None:
                out["g_test"] = gt
        np.savez_compressed(Path(a.out) / f"{a.name}_seed{seed}.npz", **out)
        print(f"saved {a.name} seed {seed}")


if __name__ == "__main__":
    main()
