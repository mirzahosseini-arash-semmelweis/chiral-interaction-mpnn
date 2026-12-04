#!/usr/bin/env python3
"""
diagnose_ceiling.py — how much of Dataset A is predictable at all, and from what.

Answers four questions before any more representation work:
  1. Test–retest ceiling. The same connectivity on the same CSP with the same eluent, measured in DIFFERENT
     papers: how often do the labels agree, and how well does one paper's d_t predict another's label?
     Identical RT pairs across DOIs are treated as copies, not replicates.
  2. Paper effect. How well does the mean label of the OTHER compounds in the same paper predict a record?
     Compare with L0method (conditions only) and L1.
  3. Retention confound. d_t = (k2-k1)/(2+k1+k2) depends on retention k as well as on selectivity alpha,
     and is independent of t0 (so flow and column size should not matter physically).
  4. Estimated selectivity. t0_hat = min(V0/F, 0.95 * earliest peak in the same paper/CSP/flow);
     k_i = (t_i - t0)/t0; alpha_hat = k2/k1. Is log(alpha_hat) more reproducible across papers than log(d_t)?

Diagnostic only: RT-derived quantities are used as scores here and must never be model inputs.

Usage:  python diagnose_ceiling.py --data-dir EXPORT --out diag
Writes: diag/ceiling.json, diag/derived_targets.parquet (uid, t0_hat, k1_hat, k2_hat, log_k_mean_hat,
        log_alpha_hat, t0_capped, k1_ok) for a possible alpha/log-k benchmark later.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

COND = ["SMILES_no_stereo", "CSP_core", "CSP_backbone", "CSP_selector", "CSP_attachment", "Eluent_family", "_mod"]


def icc1(values, groups):
    """One-way random-effects ICC(1) for unbalanced groups."""
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    n_i = df.groupby("g").size()
    df = df[df["g"].isin(n_i[n_i >= 2].index)]
    n_i = df.groupby("g").size()
    g, N = len(n_i), len(df)
    if g < 10:
        return np.nan, g
    grand = df["v"].mean()
    means = df.groupby("g")["v"].mean()
    msb = (n_i * (means - grand) ** 2).sum() / (g - 1)
    msw = ((df["v"] - df["g"].map(means)) ** 2).sum() / (N - g)
    n0 = (N - (n_i ** 2).sum() / N) / (g - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)), int(g)


def replicate_pairs(df, max_pairs_per_key=50, seed=0):
    """Ordered pairs (a, b) of records with identical conditions from different DOIs; copies removed."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["_rt"] = df["RT_lo"].round(3).astype(str) + "|" + df["RT_hi"].round(3).astype(str)
    df["_key"] = df[COND].astype(str).agg("|".join, axis=1)
    multi = df.groupby("_key")["DOI"].nunique()
    df = df[df["_key"].isin(multi[multi >= 2].index)]
    pairs, copies, total = [], 0, 0
    for _, g in df.groupby("_key"):
        g = g.drop_duplicates(["DOI", "_rt"])                     # within-paper duplicates
        idx = g.index.values
        cand = [(i, j) for a, i in enumerate(idx) for j in idx[a + 1:] if g.at[i, "DOI"] != g.at[j, "DOI"]]
        total += len(cand)
        indep = [(i, j) for i, j in cand if g.at[i, "_rt"] != g.at[j, "_rt"]]
        copies += len(cand) - len(indep)
        if len(indep) > max_pairs_per_key:
            indep = [indep[k] for k in rng.choice(len(indep), max_pairs_per_key, replace=False)]
        pairs += indep
    return pairs, df, copies, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="diag")
    ap.add_argument("--v0-ml", type=float, default=2.8, help="hold-up volume of a 250x4.6 mm column (mL)")
    ap.add_argument("--min-k1", type=float, default=0.5, help="alpha_hat is unreliable for early eluters")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = {}

    df = C.load_task(args.data_dir, "cls", log=lambda *a: None)
    df["DOI"] = df["split_group_DOI"].astype(str)
    df["RT_lo"] = df[["RT1", "RT2"]].astype(float).min(axis=1)
    df["RT_hi"] = df[["RT1", "RT2"]].astype(float).max(axis=1)
    df["flow"] = pd.to_numeric(df["flow_rate"], errors="coerce")
    df["_mod"] = pd.to_numeric(df["modifier_pct"], errors="coerce").round(1)
    df["log_dt"] = np.log(np.maximum(df["dt"], C.DT_FLOOR))
    y = df["y_cls"].values
    out["n_rows"] = int(len(df))
    out["negative_prevalence"] = round(float(1 - y.mean()), 4)
    out["share_in_margin_band_0.03_0.08"] = round(float(((df.dt > 0.03) & (df.dt < 0.08)).mean()), 4)

    # ---------------- 1. test-retest ceiling across papers
    pairs, rep, copies, total = replicate_pairs(df)
    r = {"cross_paper_same_condition_pairs": total, "identical_RT_copies": copies,
         "copy_fraction": round(copies / max(total, 1), 4), "independent_pairs_used": len(pairs)}
    if len(pairs) >= 30:
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        ya, yb = df.loc[a, "y_cls"].values, df.loc[b, "y_cls"].values
        r["label_agreement"] = round(float((ya == yb).mean()), 4)
        r["cohen_kappa"] = round(float(cohen_kappa_score(ya, yb)), 4)
        # ordered both ways: one paper's d_t as the score for the other paper's label
        s = np.concatenate([df.loc[a, "dt"].values, df.loc[b, "dt"].values])
        t = np.concatenate([yb, ya])
        if len(np.unique(t)) == 2:
            r["replicate_auc_dt_predicts_other_label"] = round(float(roc_auc_score(t, s)), 4)
        r["spearman_log_dt"] = round(float(spearmanr(df.loc[a, "log_dt"], df.loc[b, "log_dt"])[0]), 4)
        one = rep.drop_duplicates(["_key", "DOI"])
        r["icc_log_dt"], r["icc_groups"] = icc1(one["log_dt"].values, one["_key"].values)
        # RT needs the same flow as well
        same_flow = np.isclose(df.loc[a, "flow"].values, df.loc[b, "flow"].values, atol=1e-6)
        if same_flow.sum() >= 30:
            la, lb = np.log(df.loc[a, "RT_hi"].values[same_flow]), np.log(df.loc[b, "RT_hi"].values[same_flow])
            r["rmse_log_rt_max_same_flow"] = round(float(np.sqrt(np.mean((la - lb) ** 2))), 4)
            r["n_pairs_same_flow"] = int(same_flow.sum())
        one2 = one.assign(_kf=one["_key"] + "|" + one["flow"].astype(str))
        r["icc_log_rt_max_same_flow"], _ = icc1(np.log(one2["RT_hi"].values), one2["_kf"].values)
    out["replicate_ceiling"] = r

    # ---------------- 2. paper effect
    g = df.groupby("DOI")["y_cls"]
    n = g.transform("size")
    loo = (g.transform("sum") - df["y_cls"]) / (n - 1)
    m = (n >= 5).values
    pe = {"n_rows_in_papers_with_5plus": int(m.sum()), "n_papers": int(df.loc[m, "DOI"].nunique())}
    if m.sum() > 100 and len(np.unique(y[m])) == 2:
        pe["auc_loo_paper_mean_label"] = round(float(roc_auc_score(y[m], loo[m])), 4)
        gl = df.groupby("DOI")["log_dt"]
        loo_dt = (gl.transform("sum") - df["log_dt"]) / (n - 1)
        pe["auc_loo_paper_mean_log_dt"] = round(float(roc_auc_score(y[m], loo_dt[m])), 4)
        pe["icc_label_by_paper"], _ = icc1(df.loc[m, "y_cls"].astype(float).values, df.loc[m, "DOI"].values)
    out["paper_effect"] = pe

    # ---------------- 3./4. retention vs selectivity
    t0_nominal = args.v0_ml / df["flow"]
    grp = df["DOI"] + "|" + df["CSP_core"].astype(str) + "|" + df["flow"].astype(str)
    earliest = df.groupby(grp)["RT_lo"].transform("min")
    t0 = np.minimum(t0_nominal, 0.95 * earliest)
    capped = (0.95 * earliest < t0_nominal).values
    k1 = (df["RT_lo"] - t0) / t0
    k2 = (df["RT_hi"] - t0) / t0
    ok = (k1 > args.min_k1).values & np.isfinite(t0).values
    alpha = k2 / k1
    der = pd.DataFrame({"combined_record_uid": df["combined_record_uid"], "t0_hat": t0, "k1_hat": k1, "k2_hat": k2,
                        "log_k_mean_hat": np.log(np.clip((k1 + k2) / 2, 1e-3, None)),
                        "log_alpha_hat": np.where(ok, np.log(np.clip(alpha, 1.0, None)), np.nan),
                        "t0_capped_by_earliest_peak": capped, "k1_ok": ok})
    der.to_parquet(os.path.join(args.out, "derived_targets.parquet"), index=False)
    rv = np.log(df["RT_hi"] * df["flow"])
    fin = np.isfinite(rv.values)
    rc = {"t0_capped_fraction": round(float(np.nanmean(capped)), 4), "k1_ok_fraction": round(float(ok.mean()), 4)}
    if fin.sum() > 100:
        rc["auc_retention_volume_alone"] = round(float(roc_auc_score(y[fin], rv[fin])), 4)
        rc["spearman_dt_vs_retention_volume"] = round(float(spearmanr(df["dt"][fin], rv[fin])[0]), 4)
    if ok.sum() > 100:
        la = np.log(alpha[ok])
        rc["alpha_hat_quantiles_5_25_50_75_95"] = [round(float(x), 3) for x in np.exp(np.percentile(la, [5, 25, 50, 75, 95]))]
        neg, pos = (y == 0) & ok, (y == 1) & ok
        rc["label0_with_alpha_hat_ge_1.10"] = round(float((alpha[neg] >= 1.10).mean()), 4)
        rc["label1_with_alpha_hat_lt_1.10"] = round(float((alpha[pos] < 1.10).mean()), 4)
        rc["spearman_log_alpha_hat_vs_log_dt"] = round(float(spearmanr(la, df["log_dt"][ok])[0]), 4)
    if len(pairs) >= 30:
        one = rep.drop_duplicates(["_key", "DOI"]).join(der.set_index(df.index)[["log_alpha_hat", "log_k_mean_hat"]])
        rc["icc_log_alpha_hat"], _ = icc1(one["log_alpha_hat"].values, one["_key"].values)
        rc["icc_log_dt_same_records"], _ = icc1(one.loc[one["log_alpha_hat"].notna(), "log_dt"].values,
                                                 one.loc[one["log_alpha_hat"].notna(), "_key"].values)
        rc["icc_log_k_mean_hat"], _ = icc1(one["log_k_mean_hat"].values, one["_key"].values)
    out["retention_vs_selectivity"] = rc

    C.dump_json(out, os.path.join(args.out, "ceiling.json"))
    for k, v in out.items():
        print(f"{k}: {v}")
    print(f"\nwrote {args.out}/ceiling.json and {args.out}/derived_targets.parquet")


if __name__ == "__main__":
    main()
