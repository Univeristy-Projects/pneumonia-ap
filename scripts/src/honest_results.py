import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score, roc_curve


def load(pred_dir, name):
    runs = []
    for f in sorted(glob.glob(str(Path(pred_dir) / f"{name}_seed*.npz"))):
        d = np.load(f, allow_pickle=False)
        runs.append({k: d[k] for k in d.files})
    if not runs:
        raise FileNotFoundError(f"no predictions for {name} in {pred_dir}")
    runs.sort(key=lambda r: int(r["seed"]))
    return runs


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


def fit_tau(p, y, rule):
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
    yhat = p >= tau
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return rec, prec, auc


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def pooled_val(runs):
    return np.concatenate([r["p_val"] for r in runs]), np.concatenate([r["y_val"] for r in runs])


def calibrate(runs, rule):
    p, y = pooled_val(runs)
    T = fit_temperature(logit(p), y)
    tau = fit_tau(sigmoid(logit(p) / T), y, rule)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--main", default="light_cnn")
    ap.add_argument("--baseline", default="resnet50")
    ap.add_argument("--ablations", nargs="*", default=[])
    ap.add_argument("--tau_rule", default="youden", help="youden or recall:0.98")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="honest_out")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)

    ra, rb = load(a.preds, a.main), load(a.preds, a.baseline)
    Ta, taua = calibrate(ra, a.tau_rule)
    Tb, taub = calibrate(rb, a.tau_rule)
    ta, tb = seed_table(ra, Ta, taua), seed_table(rb, Tb, taub)

    res = dict(seeds=dict(main=[int(r["seed"]) for r in ra], baseline=[int(r["seed"]) for r in rb]),
               calibration=dict(main=dict(T=Ta, tau=taua), baseline=dict(T=Tb, tau=taub), tau_rule=a.tau_rule),
               grouped_bootstrap=ra[0].get("g_test") is not None)
    for tag, tab in (("main", ta), ("baseline", tb)):
        res[tag] = {f: dict(zip(("mean", "sd"), summarize(tab, f))) for f in
                    ("recall", "precision", "auc", "ece_raw", "ece_cal", "latency")}
        res[tag]["per_seed"] = tab
        res[tag]["params"] = int(ra[0]["params"] if tag == "main" else rb[0]["params"])
    res["bootstrap"] = {f: bootstrap(ra, rb, Ta, taua, Tb, taub, a.B, rng, f) for f in ("recall", "precision", "auc")}
    if len(ta) == len(tb):
        res["paired_t_over_seeds_recall"] = float(stats.ttest_rel([r["recall"] for r in ta], [r["recall"] for r in tb]).pvalue)

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    reliability(axs[0], ra, Ta, f"{a.main} (T = {Ta:.2f})")
    reliability(axs[1], rb, Tb, f"{a.baseline} (T = {Tb:.2f})")
    axs[0].set_ylabel("Observed pneumonia fraction")
    fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=200)

    abl = []
    base_v = [metrics(sigmoid(logit(r["p_val"]) / Ta), r["y_val"], taua)[0] for r in ra]
    for name in a.ablations:
        rv = load(a.preds, name)
        v = [metrics(sigmoid(logit(r["p_val"]) / Ta), r["y_val"], taua)[0] for r in rv]
        delta = float(np.mean(v) - np.mean(base_v))
        abl.append(dict(name=name, recall_mean=float(np.mean(v)), recall_sd=sd(v), delta=delta,
                        reading="noise (smaller than seed spread)" if abs(delta) < max(sd(v), sd(base_v)) else "larger than seed spread"))
    res["ablations_validation"] = dict(reference_recall_mean=float(np.mean(base_v)), reference_recall_sd=sd(base_v), variants=abl)
    json.dump(res, open(out / "results.json", "w"), indent=2)

    f = lambda d, k, n=4: f"{d[k]['mean']:.{n}f} ± {d[k]['sd']:.{n}f}"
    lines = ["| Model | Recall | Precision | ROC-AUC | ECE raw | ECE calibrated | Latency ms |", "|---|---|---|---|---|---|---|"]
    for tag, name in (("main", a.main), ("baseline", a.baseline)):
        d = res[tag]
        lines.append(f"| {name} | {f(d,'recall')} | {f(d,'precision')} | {f(d,'auc')} | {f(d,'ece_raw')} | {f(d,'ece_cal')} | {f(d,'latency',2)} |")
    lines += ["", f"T and tau* fitted on pooled validation predictions ({a.tau_rule}): {a.main} T={Ta:.3f}, tau*={taua:.3f}; {a.baseline} T={Tb:.3f}, tau*={taub:.3f}", "",
              "| Metric | Main 95% CI | Baseline 95% CI | Delta* 95% CI | paired p |", "|---|---|---|---|---|"]
    for k, d in res["bootstrap"].items():
        lines.append(f"| {k} | [{d['main_ci'][0]:.4f}, {d['main_ci'][1]:.4f}] | [{d['base_ci'][0]:.4f}, {d['base_ci'][1]:.4f}] | [{d['delta_ci'][0]:.4f}, {d['delta_ci'][1]:.4f}] | {('< ' + format(1 / d['B'], '.4f')) if d['p'] == 0 else format(d['p'], '.3f')} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
