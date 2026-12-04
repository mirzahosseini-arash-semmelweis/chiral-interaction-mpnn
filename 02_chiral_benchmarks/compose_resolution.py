#!/usr/bin/env python3
"""
compose_resolution.py — combine the retention head (log_kgm) and the selectivity head (log_alpha) into a
predicted resolution, Rs, for an assumed plate count N (Purnell equation, k2 = later peak):

    Rs = sqrt(N)/4 * (alpha - 1)/alpha * k2/(1 + k2),     k2 = exp(log_kgm + log_alpha/2)

Without peak widths the data contain no measured Rs, so "observed" Rs is the same formula applied to the
reconstructed alpha and k. N is the user's assumption about the column (try several). The point is to check
that the two heads compose into a useful "will it resolve at N?" prediction, and how much the retention head
adds over ranking by predicted alpha alone.

Usage:
  python compose_resolution.py --runs-dir runs_reg --kgm-run L1_log_kgm --alpha-run L1_log_alpha \
      --plates 2000 5000 10000 --rs 1.5
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def rs(log_kgm, log_alpha, n):
    la = np.maximum(log_alpha, 0.0)
    k2 = np.exp(log_kgm + la / 2)
    return np.sqrt(n) / 4 * (1 - np.exp(-la)) * k2 / (1 + k2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs_reg")
    ap.add_argument("--kgm-run", required=True)
    ap.add_argument("--alpha-run", required=True)
    ap.add_argument("--plates", type=float, nargs="+", default=[2000, 5000, 10000])
    ap.add_argument("--rs", type=float, default=1.5, help="resolution threshold for 'resolved'")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    def load(run):
        p = os.path.join(args.runs_dir, run, "holdout_predictions.csv")
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
        return pd.read_csv(p, dtype={"combined_record_uid": str})

    k, a = load(args.kgm_run), load(args.alpha_run)
    j = k.merge(a[["combined_record_uid", "y", "pred"]], on="combined_record_uid", suffixes=("_k", "_a"))
    if len(j) < 0.99 * min(len(k), len(a)):
        sys.exit(f"the two runs do not share a holdout ({len(j)} common rows of {len(k)} / {len(a)}); "
                 "run both with the same --targets-file, --rows k1_ok and --group")
    out = {"kgm_run": args.kgm_run, "alpha_run": args.alpha_run, "n_holdout": int(len(j)), "rs_threshold": args.rs,
           "by_plates": {}}
    for n in args.plates:
        obs = rs(j["y_k"].values, j["y_a"].values, n)
        pred = rs(j["pred_k"].values, j["pred_a"].values, n)
        yb = (obs >= args.rs).astype(int)
        res = {"observed_resolved_fraction": round(float(yb.mean()), 4),
               "spearman_rs": round(float(spearmanr(pred, obs)[0]), 4)}
        if 0 < yb.mean() < 1:
            res["auc_composed_rs"] = round(float(roc_auc_score(yb, pred)), 4)
            res["auc_alpha_head_only"] = round(float(roc_auc_score(yb, j["pred_a"].values)), 4)
            res["composed_at_threshold"] = C.cls_metrics(yb, pred, args.rs)
            res["ci95"] = C.cluster_bootstrap(yb, pred, j["group"].values,
                                              lambda y_, p_: {"auc": roc_auc_score(y_, p_)}, ["auc"], args.n_boot)
        out["by_plates"][str(int(n))] = res
        print(f"N={int(n):6d}: resolved {res['observed_resolved_fraction']:.1%} | AUC composed Rs "
              f"{res.get('auc_composed_rs')} (CI {res.get('ci95', {}).get('auc')}) vs alpha head alone "
              f"{res.get('auc_alpha_head_only')} | Spearman Rs {res['spearman_rs']}")
    path = os.path.join(args.runs_dir, f"compose_{args.kgm_run}__{args.alpha_run}.json")
    C.dump_json(out, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
