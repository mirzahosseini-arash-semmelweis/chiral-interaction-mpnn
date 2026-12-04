#!/usr/bin/env python
"""
06_aggregate_seeds.py  --  error bars across seeds, and the comparisons that
depend on them.

Non-destructive: reads predictions.parquet from each run directory, writes to
--out-dir.

Why seeds matter here.  Every headline comparison so far is a single training
run per fold, so a difference of 0.02 in Spearman cannot be told from the
scatter of one initialisation.  With S seeds x 5 folds the variance splits into
a fold part (which data you held out) and a seed part (which initialisation),
and only the second is model noise.  The chiral-channel comparison is PAIRED on
(seed, fold), which removes the fold part entirely and is far more sensitive
than comparing pooled numbers.

  python 06_aggregate_seeds.py \
      --chiral   ./outputs/train ./outputs/train_s2 ./outputs/train_s3 \
      --ablation ./outputs/train_nochiral ./outputs/train_nochiral_s2 \
                 ./outputs/train_nochiral_s3 \
      --ladder   ./outputs/ladder/ladder_manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCHEMA_VERSION = "1.0.0"
CEILING_CORR = 0.861
NOISE_SD = 0.106
ACC_CEILING = 0.9485

LINES = []


def log(m=""):
    print(m, flush=True)
    LINES.append(m)


def folded_normal_mean(mu, sigma):
    return (sigma * np.sqrt(2.0 / np.pi) * np.exp(-(mu ** 2) / (2.0 * sigma ** 2))
            + mu * np.vectorize(math.erf)(mu / (sigma * np.sqrt(2.0))))


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def ece(prob, label, n_bins=15):
    order = np.argsort(prob)
    e = 0.0
    for c in np.array_split(order, n_bins):
        if len(c):
            e += len(c) / len(prob) * abs(prob[c].mean() - label[c].mean())
    return float(e)


def fold_metrics(d):
    """One row per (run, fold)."""
    out = []
    yhat = (d.yhat.to_numpy() if "yhat" in d
            else folded_normal_mean(d.mu.to_numpy(), d.sigma.to_numpy()))
    d = d.assign(_yhat=yhat)
    prob_col = "p_cal" if "p_cal" in d and d.p_cal.notna().all() else "p_raw"
    for fold, g in d.groupby("fold"):
        y, z = g.y.to_numpy(), g.z.to_numpy()
        yh, pr = g._yhat.to_numpy(), g[prob_col].to_numpy()
        pred = (pr >= 0.5).astype(float)
        tp = float(((pred == 1) & (z == 1)).sum()); tn = float(((pred == 0) & (z == 0)).sum())
        fp = float(((pred == 1) & (z == 0)).sum()); fn = float(((pred == 0) & (z == 1)).sum())
        den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1.0))
        out.append(dict(
            fold=int(fold), n=len(g), spearman=spearman(y, yh),
            pearson=float(np.corrcoef(y, yh)[0, 1]),
            rmse=float(np.sqrt(((y - yh) ** 2).mean())),
            balanced_accuracy=0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            mcc=float((tp * tn - fp * fn) / den),
            accuracy=float((pred == z).mean()), ece=ece(pr, z)))
    return pd.DataFrame(out)


def load_runs(dirs, label):
    frames = []
    for i, dpath in enumerate(dirs):
        f = Path(dpath) / "predictions.parquet"
        if not f.exists():
            log(f"  WARNING: {f} not found, skipped")
            continue
        m = fold_metrics(pd.read_parquet(f))
        m["seed_run"] = i
        m["config"] = label
        m["source"] = str(dpath)
        frames.append(m)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def variance_split(df, metric):
    """Split variance into a fold part and a seed part.

    The fold part is which rows were held out; the seed part is the model's own
    instability.  Only the second is what an error bar on 'this architecture'
    should carry.
    """
    piv = df.pivot_table(index="fold", columns="seed_run", values=metric)
    if piv.shape[1] < 2:
        return None
    grand = piv.to_numpy().mean()
    fold_means = piv.mean(1).to_numpy()
    seed_means = piv.mean(0).to_numpy()
    nf, ns = piv.shape
    ss_fold = ns * ((fold_means - grand) ** 2).sum()
    ss_seed = nf * ((seed_means - grand) ** 2).sum()
    ss_tot = ((piv.to_numpy() - grand) ** 2).sum()
    ss_res = ss_tot - ss_fold - ss_seed
    return {"grand_mean": float(grand),
            "sd_across_folds": float(np.sqrt(ss_fold / max(nf - 1, 1) / ns)),
            "sd_across_seeds": float(np.sqrt(max(ss_seed, 0) / max(ns - 1, 1) / nf)),
            "residual_sd": float(np.sqrt(max(ss_res, 0) / max((nf - 1) * (ns - 1), 1))),
            "n_folds": int(nf), "n_seeds": int(ns)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chiral", nargs="+", required=True)
    p.add_argument("--ablation", nargs="+", default=[])
    p.add_argument("--ladder", default="")
    p.add_argument("--out-dir", default="./outputs/seeds")
    p.add_argument("--metrics", nargs="+",
                   default=["spearman", "rmse", "balanced_accuracy", "mcc", "ece"])
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 74)
    log(f"06_aggregate_seeds  schema {SCHEMA_VERSION}")
    log("=" * 74)
    a = load_runs(args.chiral, "chiral")
    b = load_runs(args.ablation, "ablation") if args.ablation else pd.DataFrame()
    allm = pd.concat([x for x in (a, b) if len(x)], ignore_index=True)
    if not len(allm):
        log("no runs loaded"); return 2
    log(f"loaded {allm.seed_run.nunique()} seed run(s) x "
        f"{allm.fold.nunique()} folds per config")
    allm.to_csv(out_dir / "per_fold_metrics.csv", index=False, lineterminator="\n")

    results = {}
    log("\n" + "=" * 74)
    log("PER-CONFIG, mean over (seed x fold) with a 95% interval on the mean")
    log("=" * 74)
    for cfg, g in allm.groupby("config"):
        results[cfg] = {}
        log(f"\n{cfg}  ({g.seed_run.nunique()} seeds)")
        for met in args.metrics:
            v = g[met].to_numpy()
            mean, sd = v.mean(), v.std(ddof=1)
            se = sd / np.sqrt(len(v))
            t = stats.t.ppf(0.975, len(v) - 1) if len(v) > 1 else 0.0
            vs = variance_split(g, met)
            extra = ""
            if vs:
                extra = (f"   sd(folds) {vs['sd_across_folds']:.4f}  "
                         f"sd(seeds) {vs['sd_across_seeds']:.4f}")
            results[cfg][met] = {"mean": float(mean), "sd": float(sd),
                                 "ci95": [float(mean - t * se), float(mean + t * se)],
                                 "n": int(len(v)), "variance_split": vs}
            log(f"  {met:18s} {mean:.4f}  95% CI "
                f"[{mean - t*se:.4f}, {mean + t*se:.4f}]{extra}")
        sp = results[cfg].get("spearman", {}).get("mean")
        if sp:
            log(f"  -> {sp/CEILING_CORR*100:.1f}% of the 0.861 reliability ceiling")

    if len(a) and len(b):
        log("\n" + "=" * 74)
        log("CHIRAL CHANNEL vs ABLATION, paired on (seed, fold)")
        log("=" * 74)
        key = ["seed_run", "fold"]
        j = a.merge(b, on=key, suffixes=("_chiral", "_ablation"))
        log(f"matched pairs: {len(j)}")
        results["paired_chiral_vs_ablation"] = {}
        for met in args.metrics:
            d = j[f"{met}_chiral"].to_numpy() - j[f"{met}_ablation"].to_numpy()
            if len(d) < 2:
                continue
            t_, pt = stats.ttest_rel(j[f"{met}_chiral"], j[f"{met}_ablation"])
            try:
                pw = stats.wilcoxon(j[f"{met}_chiral"], j[f"{met}_ablation"]).pvalue
            except ValueError:
                pw = float("nan")
            se = d.std(ddof=1) / np.sqrt(len(d))
            tc = stats.t.ppf(0.975, len(d) - 1)
            results["paired_chiral_vs_ablation"][met] = {
                "mean_diff": float(d.mean()),
                "ci95": [float(d.mean() - tc * se), float(d.mean() + tc * se)],
                "p_paired_t": float(pt), "p_wilcoxon": float(pw), "n_pairs": int(len(d))}
            star = "" if pt > 0.05 else "  <-- significant"
            log(f"  {met:18s} diff {d.mean():+.4f}  95% CI "
                f"[{d.mean()-tc*se:+.4f}, {d.mean()+tc*se:+.4f}]  "
                f"p={pt:.3f}{star}")
        log("\n  Positive favours the chiral channel. An interval spanning zero")
        log("  means the channel's effect is smaller than this design can see.")

    if args.ladder and Path(args.ladder).exists():
        log("\n" + "=" * 74)
        log("AGAINST THE NON-NEURAL LADDER")
        log("=" * 74)
        lad = json.load(open(args.ladder)).get("results", {}).get("baselines", {})
        best_name, best = None, -9
        for k, v in lad.items():
            if isinstance(v, dict) and v.get("spearman", -9) > best:
                best, best_name = v["spearman"], k
        log(f"  best rung: {best_name} at Spearman {best:.4f}")
        for cfg in ("chiral", "ablation"):
            if cfg not in results:
                continue
            m = results[cfg]["spearman"]
            lo, hi = m["ci95"]
            verdict = ("clears it" if lo > best else
                       "overlaps it" if hi > best else "below it")
            log(f"  {cfg:9s} {m['mean']:.4f} CI [{lo:.4f}, {hi:.4f}]  "
                f"vs {best:.4f}: {verdict}")
            results.setdefault("vs_ladder", {})[cfg] = {
                "best_rung": best_name, "best_rung_spearman": float(best),
                "model_mean": m["mean"], "model_ci95": m["ci95"],
                "clears_baseline": bool(lo > best)}
        log("\n  A CI that overlaps the best rung means the architecture is not")
        log("  demonstrably better than a fingerprint and a boosted tree.")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "config": vars(args),
        "constants": {"ceiling_corr": CEILING_CORR, "noise_sd": NOISE_SD,
                      "accuracy_ceiling": ACC_CEILING},
        "results": results,
    }
    (out_dir / "seeds_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="\n")
    (out_dir / "06_report.txt").write_text("\n".join(LINES),
                                           encoding="utf-8", newline="\n")
    log(f"\nwrote {out_dir/'seeds_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
