#!/usr/bin/env python3
"""
build_targets.py — reconstructed regression targets for Dataset A (paired A1 records).

  t0_hat     = min(V0 / flow, 0.95 * earliest peak in the same paper + CSP + flow)   (--no-cap: V0 / flow only)
  k_i        = (t_i - t0_hat) / t0_hat
  log_kgm    = (ln k1 + ln k2) / 2        geometric-mean retention factor   -> retention head
  log_alpha  = ln(k2 / k1)  (>= 0)        selectivity                       -> selectivity head
  log_dt     = ln(max(d_t, 1e-3))         reference: the quantity the binary label thresholds
  log_rt_max = ln(RT_max)                 reference: the v1 RT head
  k1_ok      = k1_hat > --min-k1          alpha and k are unreliable for peaks near the hold-up time

(log_kgm, log_alpha) re-parameterise the two peaks exactly:
  ln k1 = log_kgm - log_alpha / 2,   ln k2 = log_kgm + log_alpha / 2
so the two heads together predict both peaks, and resolution follows for any assumed plate count
(compose_resolution.py). Modelling Rs directly would add nothing: without peak widths it is a function of
alpha, k and an assumed N.

V0 = 2.8 mL is a typical hold-up volume for a 250 x 4.6 mm column; run with 2.4 and 3.2 to check sensitivity.
The cap uses other records of the same paper; in a DOI-disjoint split those sit in the same fold.

Also writes <out>_report.json: how reproducible each target is across papers (same connectivity, CSP,
eluent family and modifier %, different DOI, identical-RT copies removed). Spearman between replicate pairs is
transform-invariant, so it compares targets fairly; ICC is on each target's own scale.

Usage:  python build_targets.py --data-dir EXPORT --out targets/targets.parquet [--v0-ml 2.8]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from diagnose_ceiling import icc1, replicate_pairs  # noqa: E402

TARGETS = ["log_kgm", "log_alpha", "log_dt", "log_rt_max"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=os.path.join("targets", "targets.parquet"))
    ap.add_argument("--v0-ml", type=float, default=2.8)
    ap.add_argument("--min-k1", type=float, default=0.5)
    ap.add_argument("--no-cap", action="store_true", help="t0 = V0/flow only (no earliest-peak bound)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    df = C.load_task(args.data_dir, "cls", log=lambda *a: None)
    df["DOI"] = df["split_group_DOI"].astype(str)
    df["RT_lo"] = df[["RT1", "RT2"]].astype(float).min(axis=1)
    df["RT_hi"] = df[["RT1", "RT2"]].astype(float).max(axis=1)
    flow = pd.to_numeric(df["flow_rate"], errors="coerce")
    t0 = args.v0_ml / flow
    if not args.no_cap:
        grp = df["DOI"] + "|" + df["CSP_core"].astype(str) + "|" + flow.astype(str)
        earliest = df.groupby(grp)["RT_lo"].transform("min")
        capped = (0.95 * earliest < t0).values
        t0 = np.minimum(t0, 0.95 * earliest)
    else:
        capped = np.zeros(len(df), bool)
    k1 = (df["RT_lo"] - t0) / t0
    k2 = (df["RT_hi"] - t0) / t0
    valid = np.isfinite(t0).values & (k1 > 0).values & (k2 > 0).values
    k1_ok = valid & (k1 > args.min_k1).values
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "combined_record_uid": df["combined_record_uid"].values,
            "t0_hat": t0.values, "k1_hat": np.where(valid, k1, np.nan), "k2_hat": np.where(valid, k2, np.nan),
            "log_kgm": np.where(valid, 0.5 * (np.log(k1) + np.log(k2)), np.nan),
            "log_alpha": np.where(valid, np.log(np.maximum(k2 / k1, 1.0)), np.nan),
            "log_dt": np.log(np.maximum(df["dt"].values, C.DT_FLOOR)),
            "log_rt_max": np.log(df["RT_hi"].values),
            "k1_ok": k1_ok, "t0_capped": capped, "v0_ml": args.v0_ml})
    out.to_parquet(args.out, index=False)

    # ---- reproducibility across papers, per target, on the same k1_ok rows
    rep_df = df.assign(_mod=pd.to_numeric(df["modifier_pct"], errors="coerce").round(1), flow=flow)
    rep_df = rep_df[k1_ok]
    pairs, rep, copies, total = replicate_pairs(rep_df)
    o = out.set_index(pd.RangeIndex(len(out)))
    rep_report = {"n_independent_pairs": len(pairs), "identical_RT_copies_removed": copies}
    if len(pairs) >= 30:
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        same_flow = np.isclose(flow.values[a], flow.values[b])
        one = rep.drop_duplicates(["_key", "DOI"])
        for t in TARGETS:
            sel = same_flow if t == "log_rt_max" else np.ones(len(a), bool)   # raw RT is only comparable at equal flow
            va, vb = o.loc[a[sel], t].values, o.loc[b[sel], t].values
            keys = one["_key"] + ("|" + one["flow"].astype(str) if t == "log_rt_max" else "")
            icc, g = icc1(o.loc[one.index, t].values, keys.values)
            rep_report[t] = {"n_pairs": int(sel.sum()),
                             "replicate_spearman": round(float(spearmanr(va, vb)[0]), 4),
                             "replicate_rmse": round(float(np.sqrt(np.nanmean((va - vb) ** 2))), 4),
                             "icc": round(float(icc), 4) if np.isfinite(icc) else None, "icc_groups": g}
    report = {"v0_ml": args.v0_ml, "cap": not args.no_cap, "min_k1": args.min_k1, "n_rows": int(len(out)),
              "k1_ok_fraction": round(float(k1_ok.mean()), 4), "t0_capped_fraction": round(float(capped.mean()), 4),
              "target_sd_on_k1_ok_rows": {t: round(float(np.nanstd(out.loc[k1_ok, t])), 4) for t in TARGETS},
              "replicates": rep_report}
    rp = os.path.splitext(args.out)[0] + "_report.json"
    C.dump_json(report, rp)
    print(f"wrote {args.out} ({len(out):,} rows, k1_ok {k1_ok.mean():.1%}, t0 capped {capped.mean():.1%}) and {rp}")
    for t in TARGETS:
        if t in rep_report:
            print(f"  {t:11s} replicate Spearman {rep_report[t]['replicate_spearman']:.3f}  ICC {rep_report[t]['icc']}  "
                  f"(n pairs {rep_report[t]['n_pairs']})")


if __name__ == "__main__":
    main()
