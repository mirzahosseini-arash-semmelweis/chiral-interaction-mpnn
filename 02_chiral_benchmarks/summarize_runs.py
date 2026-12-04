#!/usr/bin/env python3
"""
summarize_runs.py — ladder table + PAIRED comparison of every run against a reference run on the shared holdout.

Every rung uses the same locked holdout, so "did block X help?" is answered by a paired group-cluster
bootstrap of the metric difference on identical rows, not by eyeballing overlapping CIs.

Usage:  python summarize_runs.py --out-dir runs [--ref-prefix L1] [--n-boot 2000]
Regression runs (--task reg) are grouped by target and paired against L1_<target>.
Writes: runs/ladder_summary.csv  (and prints it)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def load(run_dir):
    p = os.path.join(run_dir, "holdout_predictions.csv")
    m = os.path.join(run_dir, "metrics.json")
    if not (os.path.exists(p) and os.path.exists(m)):
        return None
    with open(m) as fh:
        meta = json.load(fh)
    return pd.read_csv(p, dtype={"combined_record_uid": str}), meta


def _score(task, y, p):
    if task in ("rt", "reg"):
        return {"rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc_neg": average_precision_score(1 - y, -p)}
    return out


def paired(task, a, b, n_boot, seed=0):
    """a, b: holdout frames (uid, y, pred, group) of two runs. Returns delta (b - a) and 95% CI per metric."""
    j = a.merge(b[["combined_record_uid", "pred"]], on="combined_record_uid", suffixes=("_a", "_b"))
    if len(j) < 0.95 * min(len(a), len(b)):
        return None, len(j)                       # different holdouts -> not comparable
    y = j["y"].values
    if task in ("cls", "dt"):
        y = (np.exp(y) > 0.05).astype(int) if task == "dt" else y.astype(int)
    pa, pb = j["pred_a"].values, j["pred_b"].values
    base = {k: _score(task, y, pb)[k] - _score(task, y, pa)[k] for k in _score(task, y, pa)}
    g = j["group"].astype(str)
    idx = [np.asarray(v) for v in g.groupby(g).indices.values()]
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in base}
    for _ in range(n_boot):
        ix = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        try:
            sa, sb = _score(task, y[ix], pa[ix]), _score(task, y[ix], pb[ix])
        except ValueError:
            continue
        for k in base:
            boots[k].append(sb[k] - sa[k])
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boots.items() if len(v) > 50}
    return {k: (float(base[k]), ci.get(k)) for k in base}, len(j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--ref-prefix", default="L1", help="reference run per task: '<prefix>_<task>'")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    runs = sorted(d for d in os.listdir(args.out_dir) if os.path.isdir(os.path.join(args.out_dir, d)))
    data = {r: load(os.path.join(args.out_dir, r)) for r in runs}
    data = {r: v for r, v in data.items() if v is not None}
    reports = {}
    rows = []
    for r, (pred, meta) in data.items():
        task = meta["args"]["task"]
        target = meta["args"].get("target") if task == "reg" else None
        tkey = f"reg:{target}" if task == "reg" else task
        kind = "reg" if task in ("rt", "reg") else task
        h = meta["holdout"]
        row = {"run": r, "task": tkey, "blocks": meta["args"]["blocks"], "group": meta["group_used"],
               "n_holdout": meta["n_holdout"], "n_features": meta["n_features"], "cv_mean": meta["cv_mean"]}
        if kind == "reg":
            row.update(rmse=h["rmse"], r2=h["r2"], spearman=h["spearman"], rmse_ci=meta["holdout_ci95"].get("rmse"),
                       sd_target=h.get("rmse_predict_mean_baseline"))
            if target:
                rp = os.path.splitext(str(meta["args"].get("targets_file", "")))[0] + "_report.json"
                if rp not in reports and os.path.exists(rp):
                    with open(rp) as fh:
                        reports[rp] = json.load(fh)
                rep = reports.get(rp, {}).get("replicates", {}).get(target)
                if rep:   # how well one paper's value predicts another's: a reference, not a hard ceiling
                    row.update(replicate_spearman=rep["replicate_spearman"], replicate_rmse=rep["replicate_rmse"])
        else:
            row.update(roc_auc=h.get("roc_auc"), pr_auc_neg=h.get("pr_auc_neg"), bal_acc=h.get("balanced_accuracy"),
                       auc_ci=meta["holdout_ci95"].get("roc_auc"), neg_prev=round(1 - h["prevalence_pos"], 3))
        ref = f"{args.ref_prefix}_{target}" if task == "reg" else f"{args.ref_prefix}_{task}"
        same_target = True
        if ref in data:
            ra = data[ref][1]["args"]
            if task == "rt":
                same_target = ra.get("rt_target") == meta["args"].get("rt_target")
            if task == "reg":
                same_target = (ra.get("target") == target and
                               os.path.abspath(str(ra.get("targets_file"))) == os.path.abspath(str(meta["args"].get("targets_file"))))
        if ref in data and r != ref and not same_target:
            row["note"] = f"different target definition than {ref}; not paired"
        elif ref in data and r != ref and data[ref][1]["group_used"] == meta["group_used"]:
            d, n = paired(kind, data[ref][0], pred, args.n_boot)
            if d:
                for k, (v, ci) in d.items():
                    row[f"d_{k}_vs_ref"] = round(v, 4)
                    row[f"d_{k}_ci"] = None if ci is None else [round(ci[0], 4), round(ci[1], 4)]
                    row[f"d_{k}_sig"] = bool(ci and (ci[0] > 0 or ci[1] < 0))
            else:
                row["note"] = f"holdout differs from {ref} (only {n} shared rows); not paired"
        bs = meta.get("gain_share_by_block", {})
        row["gain_share"] = ", ".join(f"{k}:{v:.2f}" for k, v in sorted(bs.items(), key=lambda x: -x[1]))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["task", "run"])
    df.to_csv(os.path.join(args.out_dir, "ladder_summary.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    for t, g in df.groupby("task"):
        print(f"\n=== task: {t} ===")
        print(g.dropna(axis=1, how="all").drop(columns=["task"]).to_string(index=False))
    print(f"\nwrote {os.path.join(args.out_dir, 'ladder_summary.csv')}")


if __name__ == "__main__":
    main()
