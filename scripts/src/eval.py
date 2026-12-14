import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, roc_auc_score,roc_curve
import tensorflow as tf
import glob
import json
import re
import time
from scipy import optimize
from config_utils import use_config_defaults
from loader import load_split
from preprocess import build_dataset
from models import LayerScale

def compute_student_t_ci(values, confidence=0.95):
    """Computes mean and Student-t confidence interval for n runs:
    mean ± t_{n-1} * (sigma / sqrt(n))
    """
    n = len(values)
    mean = np.mean(values)
    if n < 2:
        return mean, mean, mean, 0.0

    std_dev = np.std(values, ddof=1)
    std_err = std_dev / np.sqrt(n)


    t_crit = stats.t.ppf((1 + confidence) / 2.0, df=n - 1)
    margin = t_crit * std_err

    return mean, mean - margin, mean + margin, margin


def evaluate_multi_seed(data_dir: str, model_name: str, num_blocks: int = 2, batch_size: int = 32):
    print(f"Loading test data from: {Path(data_dir) / 'test'}")
    xts, yts = load_split(data_dir, "test")
    test_ds = build_dataset(xts, yts, batch_size=batch_size)
    block_based_models = ["residual_cnn", "convnext"]
    if model_name in block_based_models:
        file_pattern = f"models/pneumonia_{model_name}_b{num_blocks}_seed*.keras"
    else:
        file_pattern = f"models/pneumonia_{model_name}_seed*.keras"

    model_paths = sorted(glob.glob(file_pattern))

    if not model_paths:
        raise FileNotFoundError(f"No model files found matching pattern: {file_pattern}")

    print(f"Found {len(model_paths)} models to evaluate for architecture: {model_name}")

    recalls = []
    precisions = []
    aucs = []

    last_y_true = None
    last_y_pred = None
    last_cm = None

    for model_path in model_paths:
        print(f"\nEvaluating {model_path}...")
        model = tf.keras.models.load_model(model_path)

        y_true = []
        y_pred_probs = []

        for images, labels in test_ds:
            preds = model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred_probs.extend(preds.flatten())

        y_true = np.array(y_true, dtype=int)
        y_pred_probs = np.array(y_pred_probs)
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
        youden_j = tpr - fpr
        optimal_idx = np.argmax(youden_j)
        optimal_threshold = thresholds[optimal_idx]
        y_pred = (y_pred_probs >= 0.4).astype(int)


        rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        auc = roc_auc_score(y_true, y_pred_probs)

        recalls.append(rec)
        precisions.append(prec)
        aucs.append(auc)


        last_y_true = y_true
        last_y_pred = y_pred
        last_cm = confusion_matrix(y_true, y_pred)

    # --- Student-t Confidence Intervals across n = 5 runs ---
    print("\n" + "=" * 50)
    print(f"--- Multi-Seed Evaluation Summary (n = {len(model_paths)}) ---")
    print("=" * 50)

    metrics = {
        "Recall (Pneumonia)": recalls,
        "Precision (Pneumonia)": precisions,
        "ROC-AUC": aucs
    }
    report_lines=[]
    ci_results = {}
    for name, vals in metrics.items():
        mean, lower, upper, margin = compute_student_t_ci(vals)
        ci_results[name] = {"mean": mean, "lower": lower, "upper": upper, "margin": margin}
        print(f"{name:<22}: {mean:.4f}  (95% CI: [{lower:.4f}, {upper:.4f}] | ±{margin:.4f})")
        report_lines.append(f"{name:<22}: {mean:.4f}  (95% CI: [{lower:.4f}, {upper:.4f}] | ±{margin:.4f})")

    print("=" * 50)
    if model_name in block_based_models:
        model_tag = f"{model_name}_b{num_blocks}"
    else:
        model_tag = model_name

    target_names = ["Normal (0)", "Pneumonia (1)"]
    print("\nClassification Report (Last Seed Run):")
    report_lines.append("\nClassification Report (Last Seed Run):")
    print(classification_report(last_y_true, last_y_pred, target_names=target_names))
    report_lines.append(classification_report(last_y_true, last_y_pred, target_names=target_names))
    full_report = "\n".join(report_lines)
    txt_path = f"{model_tag}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_report + "\n")
    print(f"Evaluation report saved successfully to {txt_path}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        last_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix - Multi-Seed Test Sample")
    plt.tight_layout()

    plot_path = f"{model_tag}_confusion_matrix.png"
    plt.savefig(plot_path)
    print(f"\nConfusion matrix plot saved successfully to {plot_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Honest-results analysis: calibration (T, tau*), ECE, grouped bootstrap CIs,
# paired difference, reliability plot, test-set ablation variants.
# ---------------------------------------------------------------------------

def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_temperature(z, y):
    def nll(t):
        q = np.clip(sigmoid(z / t), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(optimize.minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def fit_tau(p, y, rule, T=1.0):
    if rule.startswith("fixed:"):
        return float(sigmoid(logit(np.array(float(rule.split(":")[1]))) / T))
    if rule == "youden":
        fpr, tpr, thr = roc_curve(y, p)
        return float(thr[np.argmax(tpr - fpr)])
    target = float(rule.split(":")[1])
    best = None
    for t in np.unique(np.round(p, 4)):
        yhat = p >= t
        rec = yhat[y == 1].mean()
        if rec >= target:
            best = float(t)
    return best if best is not None else float(p.min())


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def metrics(p, y, tau):
    yhat = (p >= tau).astype(int)
    rec = recall_score(y, yhat, pos_label=1, zero_division=0)
    prec = precision_score(y, yhat, pos_label=1, zero_division=0)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return rec, prec, auc


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def pooled_val(runs):
    return np.concatenate([r["p_val"] for r in runs]), np.concatenate([r["y_val"] for r in runs])


def calibrate(runs, rule):
    p, y = pooled_val(runs)
    T = fit_temperature(logit(p), y)
    tau = fit_tau(sigmoid(logit(p) / T), y, rule, T)
    return T, tau


def seed_table(runs, T, tau, key="test"):
    rows = []
    for r in runs:
        p_raw, y = r[f"p_{key}"], r[f"y_{key}"]
        p_cal = sigmoid(logit(p_raw) / T)
        rec, prec, auc = metrics(p_cal, y, tau)
        rows.append(dict(seed=int(r["seed"]), recall=rec, precision=prec, auc=auc,
                         ece_raw=ece(p_raw, y), ece_cal=ece(p_cal, y), latency=float(r["latency_ms"])))
    return rows


def summarize(rows, field):
    v = [r[field] for r in rows]
    return float(np.mean(v)), sd(v)


def bootstrap(runs_a, runs_b, Ta, taua, Tb, taub, B, rng, field="recall"):
    y = runs_a[0]["y_test"]
    g = runs_a[0].get("g_test")
    units = np.unique(g) if g is not None else np.arange(len(y))
    members = {u: np.where(g == u)[0] for u in units} if g is not None else None
    pa = [sigmoid(logit(r["p_test"]) / Ta) for r in runs_a]
    pb = [sigmoid(logit(r["p_test"]) / Tb) for r in runs_b]
    idx_of = {"recall": 0, "precision": 1, "auc": 2}[field]
    A, Bv, D = [], [], []
    for _ in range(B):
        pick = rng.choice(units, len(units), replace=True)
        ix = np.concatenate([members[u] for u in pick]) if members else pick
        yy = y[ix]
        if len(np.unique(yy)) < 2:
            continue
        a = np.mean([metrics(p[ix], yy, taua)[idx_of] for p in pa])
        b = np.mean([metrics(p[ix], yy, taub)[idx_of] for p in pb])
        A.append(a); Bv.append(b); D.append(a - b)
    A, Bv, D = map(np.array, (A, Bv, D))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    p_two = float(min(1.0, 2 * min((D <= 0).mean(), (D >= 0).mean())))
    return dict(main_ci=ci(A), base_ci=ci(Bv), delta_ci=ci(D), delta_mean=float(D.mean()), p=p_two, B=int(len(D)))


def reliability(ax, runs, T, title, bins=10):
    p = np.concatenate([sigmoid(logit(r["p_test"]) / T) for r in runs])
    y = np.concatenate([r["y_test"] for r in runs])
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 5:
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.plot(xs, ys, "o-", ms=4)
    ax.set_xlabel("Mean predicted probability")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)



def collect_runs(pattern, data_dir, splits_json, batch_size, with_test=True):
    xv, yv = load_split(data_dir, "val")
    xt, yt = load_split(data_dir, "test")
    gv = groups_for(splits_json, "val", yv, data_dir)
    gt = groups_for(splits_json, "test", yt, data_dir)
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No model files found matching pattern: {pattern}")
    runs = []
    for path in paths:
        print(f"Predicting with {path}...")
        model = tf.keras.models.load_model(path, custom_objects={"LayerScale": LayerScale})
        run = dict(seed=int(re.search(r"seed(\d+)", path).group(1)), latency_ms=latency_ms(model),
                   params=int(model.count_params()), y_val=yv.astype(int),
                   p_val=predict_probs(model, xv, yv, batch_size))
        if gv is not None:
            run["g_val"] = gv
        if with_test:
            run.update(y_test=yt.astype(int), p_test=predict_probs(model, xt, yt, batch_size))
            if gt is not None:
                run["g_test"] = gt
        runs.append(run)
    runs.sort(key=lambda r: r["seed"])
    return runs


def predict_probs(model, x, y, batch_size):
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


def groups_for(splits_json, split, labels, data_dir="../../../chest_xray_cache", size=224):
    records = json.load(open(splits_json))["records"]
    by_path = {r["path"]: r for r in records if r["split"] == split}
    shared = Path(data_dir) / f"size_{size}" / f"{split}.npz"
    if shared.is_file():
        with np.load(shared) as d:
            paths = [str(p) for p in d["paths"]]
        if len(paths) == len(labels) and all(p in by_path and by_path[p]["label"] == int(l) for p, l in zip(paths, labels)):
            return np.array([by_path[p]["group"] for p in paths])
    ordered = sorted(by_path.values(), key=lambda r: r["path"])
    if len(ordered) != len(labels):
        print(f"[WARN] {split}: the cache has {len(labels)} images but splits.json lists {len(ordered)}; "
              "the cache was not built from this splits.json, so patients cannot be matched. Bootstrap resamples images.")
        return None
    bad = next((i for i, (r, l) in enumerate(zip(ordered, labels)) if r["label"] != int(l)), None)
    if bad is not None:
        print(f"[WARN] {split}: same size ({len(labels)}) but the labels first differ at index {bad}; the cache order is not "
              "the splits.json order. Bootstrap resamples images, not patients.")
        return None
    return np.array([r["group"] for r in ordered])


def honest_analysis(ra, rb, ablation_runs, main_name, base_name, tau_rule, B, seed, out_dir):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    Ta, taua = calibrate(ra, tau_rule)
    Tb, taub = calibrate(rb, tau_rule)
    ta, tb = seed_table(ra, Ta, taua), seed_table(rb, Tb, taub)

    res = dict(seeds=dict(main=[int(r["seed"]) for r in ra], baseline=[int(r["seed"]) for r in rb]),
               calibration=dict(main=dict(T=Ta, tau=taua), baseline=dict(T=Tb, tau=taub), tau_rule=tau_rule),
               grouped_bootstrap=ra[0].get("g_test") is not None)
    for tag, tab, runs in (("main", ta, ra), ("baseline", tb, rb)):
        res[tag] = {f: dict(zip(("mean", "sd"), summarize(tab, f))) for f in
                    ("recall", "precision", "auc", "ece_raw", "ece_cal", "latency")}
        res[tag]["per_seed"] = tab
        res[tag]["params"] = int(runs[0]["params"])
    res["bootstrap"] = {f: bootstrap(ra, rb, Ta, taua, Tb, taub, B, rng, f) for f in ("recall", "precision", "auc")}
    if len(ta) == len(tb):
        res["paired_t_over_seeds_recall"] = float(stats.ttest_rel([r["recall"] for r in ta], [r["recall"] for r in tb]).pvalue)

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    reliability(axs[0], ra, Ta, f"{main_name} (T = {Ta:.2f})")
    reliability(axs[1], rb, Tb, f"{base_name} (T = {Tb:.2f})")
    axs[0].set_ylabel("Observed pneumonia fraction")
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=200)
    plt.close(fig)

    main_recall = [r["recall"] for r in ta]
    variants = []
    for name, rv in ablation_runs.items():
        Tv, tauv = calibrate(rv, tau_rule)
        tv = seed_table(rv, Tv, tauv)
        rec = [r["recall"] for r in tv]
        boot = bootstrap(ra, rv, Ta, taua, Tv, tauv, B, rng, "recall")
        delta = float(np.mean(main_recall) - np.mean(rec))
        variants.append(dict(
            name=name, seeds=len(rv), T=Tv, tau=tauv,
            recall_mean=float(np.mean(rec)), recall_sd=sd(rec),
            ece_cal_mean=summarize(tv, "ece_cal")[0], latency_mean=summarize(tv, "latency")[0], params=int(rv[0]["params"]),
            precision_mean=summarize(tv, "precision")[0], precision_sd=summarize(tv, "precision")[1],
            auc_mean=summarize(tv, "auc")[0], auc_sd=summarize(tv, "auc")[1],
            delta_main_minus_variant=delta, delta_ci=boot["delta_ci"], p=boot["p"],
            reading="smaller than seed spread (noise)" if abs(delta) < max(sd(rec), sd(main_recall)) else "larger than seed spread"))
    res["ablations_test"] = variants
    json.dump(res, open(out / "results.json", "w"), indent=2)

    f = lambda d, k, n=4: f"{d[k]['mean']:.{n}f} ± {d[k]['sd']:.{n}f}"
    lines = ["| Model | Recall | Precision | ROC-AUC | ECE raw | ECE calibrated | Latency ms |", "|---|---|---|---|---|---|---|"]
    for tag, name in (("main", main_name), ("baseline", base_name)):
        d = res[tag]
        lines.append(f"| {name} | {f(d,'recall')} | {f(d,'precision')} | {f(d,'auc')} | {f(d,'ece_raw')} | {f(d,'ece_cal')} | {f(d,'latency',2)} |")
    lines += ["", f"T and tau* fitted on pooled validation predictions ({tau_rule}): {main_name} T={Ta:.3f}, tau*={taua:.3f}; {base_name} T={Tb:.3f}, tau*={taub:.3f}", "",
              "| Metric | Main 95% CI | Baseline 95% CI | Delta* 95% CI | paired p |", "|---|---|---|---|---|"]
    for k, d in res["bootstrap"].items():
        p_txt = ("< " + format(1 / d["B"], ".4f")) if d["p"] == 0 else format(d["p"], ".3f")
        lines.append(f"| {k} | [{d['main_ci'][0]:.4f}, {d['main_ci'][1]:.4f}] | [{d['base_ci'][0]:.4f}, {d['base_ci'][1]:.4f}] | [{d['delta_ci'][0]:.4f}, {d['delta_ci'][1]:.4f}] | {p_txt} |")
    if variants:
        lines += ["", f"Ablations on the test set (each variant calibrated on its own validation predictions; reference {main_name} recall {res['main']['recall']['mean']:.4f} ± {res['main']['recall']['sd']:.4f})", "",
                  "| Variant | Params | Recall | Precision | ROC-AUC | ECE cal. | Latency ms | Delta recall (main - variant) | Delta 95% CI | Reading |", "|---|---|---|---|---|---|---|---|---|---|"]
        for v in variants:
            lines.append(f"| {v['name']} | {v['params']:,} | {v['recall_mean']:.4f} ± {v['recall_sd']:.4f} | {v['precision_mean']:.4f} ± {v['precision_sd']:.4f} | {v['auc_mean']:.4f} ± {v['auc_sd']:.4f} | {v['ece_cal_mean']:.4f} | {v['latency_mean']:.2f} | {v['delta_main_minus_variant']:+.4f} | [{v['delta_ci'][0]:+.4f}, {v['delta_ci'][1]:+.4f}] | {v['reading']} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    return res


def save_runs(runs, name, pred_dir):
    Path(pred_dir).mkdir(exist_ok=True)
    for run in runs:
        np.savez_compressed(Path(pred_dir) / f"{name}_seed{run['seed']}.npz", **run)
    print(f"Saved {len(runs)} prediction files for {name} to {pred_dir}")


def load_runs(name, pred_dir):
    files = sorted(glob.glob(str(Path(pred_dir) / f"{name}_seed*.npz")))
    if not files:
        raise FileNotFoundError(f"No saved predictions for {name} in {pred_dir}")
    runs = []
    for f in files:
        data = np.load(f, allow_pickle=False)
        run = {k: data[k] for k in data.files}
        run["seed"] = int(run["seed"])
        runs.append(run)
    return sorted(runs, key=lambda r: r["seed"])


def discover_models(args):
    names = set()
    if args.load_preds:
        for f in glob.glob(str(Path(args.load_preds) / "*_seed*.npz")):
            names.add(re.sub(r"_seed\d+\.npz$", "", Path(f).name))
    else:
        for f in glob.glob(str(Path(args.models_dir) / "pneumonia_*_seed*.keras")):
            names.add(re.sub(r"^pneumonia_|_seed\d+\.keras$", "", Path(f).name))
    return sorted(names - {args.model_name, args.baseline_name})


def run_honest(args):
    main_pattern = args.main_pattern or f"models/pneumonia_{args.model_name}_seed*.keras"

    def get(name, pattern, with_test=True):
        if args.load_preds:
            return load_runs(name, args.load_preds)
        runs = collect_runs(pattern, args.data_dir, args.splits_json, args.batch_size, with_test)
        if args.save_preds:
            save_runs(runs, name, args.save_preds)
        return runs

    ra = get(args.model_name, main_pattern)
    rb = get(args.baseline_name, args.baseline_pattern)
    abl = {}
    for item in args.ablation or []:
        name, pattern = item.split("=", 1)
        abl[name] = get(name, pattern)
    if args.all_models:
        for name in discover_models(args):
            if name not in abl:
                abl[name] = get(name, f"{args.models_dir}/pneumonia_{name}_seed*.keras")
        print(f"Models evaluated: {args.model_name}, {args.baseline_name}, " + ", ".join(abl))
    honest_analysis(ra, rb, abl, args.model_name, args.baseline_name, args.tau_rule, args.B, args.bootstrap_seed, args.out)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-seed evaluation script with Student-t confidence intervals."
    )
    parser.add_argument("--config", help="YAML config file; the [eval] section supplies defaults")
    parser.add_argument("--model_name", default="simple_cnn", help="Architecture name to evaluate")
    parser.add_argument("--num_blocks", type=int, default=2, help="Number of blocks if evaluating residual_cnn")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../../../chest_xray_cache",
        help="Path to directory containing test split.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for evaluation."
    )
    parser.add_argument("--honest", action="store_true", help="Run the full honest-results analysis (calibration, bootstrap CIs, paired test, ablations)")
    parser.add_argument("--main_pattern", default=None, help="Glob for the main model files (default: models/pneumonia_<model_name>_seed*.keras)")
    parser.add_argument("--baseline_pattern", default="models/pneumonia_resnet50_seed*.keras")
    parser.add_argument("--baseline_name", default="resnet50")
    parser.add_argument("--ablation", action="append", help="NAME=GLOB for an ablation variant, scored on the test set like the main model; repeat for each variant")
    parser.add_argument("--all_models", action="store_true", help="Also evaluate every other model found in --models_dir (or in --load_preds) on the test set")
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--splits_json", default="splits.json")
    parser.add_argument("--tau_rule", default="youden", help="youden, recall:0.98 (highest threshold reaching that validation recall) or fixed:0.4 (raw threshold, as in the old eval)")
    parser.add_argument("--B", type=int, default=2000, help="Bootstrap replicates")
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--save_preds", default=None, help="Directory to save per-seed probabilities (.npz) while predicting")
    parser.add_argument("--load_preds", default=None, help="Directory of saved .npz predictions; skips loading models and predicting")
    parser.add_argument("--out", default="honest_out")
    config_args, _ = parser.parse_known_args()
    use_config_defaults(parser, config_args.config, "eval")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.honest:
        run_honest(args)
        raise SystemExit
    evaluate_multi_seed(
        data_dir=args.data_dir,
        model_name=args.model_name,
        num_blocks=args.num_blocks,
        batch_size=args.batch_size,
    )