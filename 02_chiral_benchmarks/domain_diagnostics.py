#!/usr/bin/env python3
"""
domain_diagnostics.py — is the target predictable from close analogues? (applicability domain + kNN baseline)

For a finished run (e.g. L1_log_alpha), on its locked holdout:
  * max Tanimoto (export's achiral ECFP4) of each holdout molecule to the DEV molecules measured on the
    same CSP_core, and to dev molecules on any CSP
  * the run's accuracy per similarity bin, and the share of the holdout in each bin
  * kNN analogue baseline: similarity-weighted mean target of the k most similar dev molecules on the same
    CSP_core (molecule-level means): "what did close analogues do on this column?"
The cross-paper replicate Spearman in targets/*_report.json (same molecule, same conditions) is the Tc = 1
end of this curve.

Reading it:
  accuracy rises steeply with similarity -> local structure–selectivity signal exists; the global number is low
      because most holdout molecules have no close analogue on that column (coverage problem)
  flat and low even at high similarity   -> selectivity is not smooth in fingerprint space (cliffs, or an
      interaction the features cannot express): the case for interaction features such as docking

Usage:  python domain_diagnostics.py --data-dir EXPORT --runs-dir runs_reg --run L1_log_alpha [--k 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BINS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001]


def tanimoto_topk(H, D, k, chunk=1000):
    """H (h x b), D (d x b) 0/1 float32 -> (max Tc, top-k indices, top-k Tc) per row of H."""
    nh, nd = H.sum(1), D.sum(1)
    kk = min(k, D.shape[0])
    mx = np.zeros(len(H), np.float32)
    idx = np.zeros((len(H), kk), np.int64)
    val = np.zeros((len(H), kk), np.float32)
    for s in range(0, len(H), chunk):
        inter = H[s:s + chunk] @ D.T
        T = inter / np.maximum(nh[s:s + chunk, None] + nd[None, :] - inter, 1.0)
        part = np.argpartition(-T, kk - 1, axis=1)[:, :kk] if kk < T.shape[1] else np.tile(np.arange(T.shape[1]), (len(T), 1))
        pv = np.take_along_axis(T, part, axis=1)
        idx[s:s + chunk], val[s:s + chunk] = part, pv
        mx[s:s + chunk] = T.max(1)
    return mx, idx, val


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 20:
        return {"n": int(len(y))}
    return {"n": int(len(y)), "spearman": round(float(spearmanr(y, p)[0]), 4),
            "rmse": round(float(np.sqrt(np.mean((y - p) ** 2))), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs-dir", default="runs_reg")
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    rd = os.path.join(args.runs_dir, args.run)
    with open(os.path.join(rd, "metrics.json")) as fh:
        ra = json.load(fh)["args"]

    quiet = lambda *a: None  # noqa: E731
    if ra["task"] == "reg":
        df = C.load_reg_task(args.data_dir, ra["targets_file"], ra["target"], ra.get("rows", "k1_ok"), log=quiet)
    else:
        df = C.load_task(args.data_dir, ra["task"], ra.get("rt_records", "paired"), ra.get("rt_target", "log_rt_max"), log=quiet)
    if ra.get("dedupe", "exact") == "exact":
        df, _ = C.dedupe(df, log=quiet)
    sp = pd.read_csv(os.path.join(rd, "splits.csv"), dtype={"combined_record_uid": str})
    hp = pd.read_csv(os.path.join(rd, "holdout_predictions.csv"), dtype={"combined_record_uid": str})
    df = df.merge(sp[["combined_record_uid", "split"]], on="combined_record_uid", how="inner")
    df = df.merge(hp[["combined_record_uid", "pred"]], on="combined_record_uid", how="left")
    dev, ho = df[df["split"] == "dev"], df[df["split"] == "holdout"].copy()
    if ho["pred"].isna().any():
        sys.exit("holdout rows without predictions: rebuild the run or check --data-dir")
    print(f"{args.run}: {len(dev):,} dev rows, {len(ho):,} holdout rows")

    z = np.load(C.find_file(args.data_dir, "ecfp4_unique_molecules_joined_packed.npz"))
    bits = np.unpackbits(z["packed_bits"], axis=1)[:, :2048].astype(np.float32)

    # dev: molecule-level mean target per CSP_core
    dmol = dev.groupby(["CSP_core", "fingerprint_row_index_0based"])["y"].mean().reset_index()
    ho["maxtc_same_csp"] = 0.0
    ho["knn_pred"] = np.nan
    for csp, g in ho.groupby("CSP_core"):
        dd = dmol[dmol["CSP_core"] == csp]
        if dd.empty:
            continue
        hrows = g["fingerprint_row_index_0based"].astype(int).unique()
        mx, idx, val = tanimoto_topk(bits[hrows], bits[dd["fingerprint_row_index_0based"].astype(int).values], args.k)
        yv = dd["y"].values
        w = np.maximum(val, 1e-6)
        knn = (w * yv[idx]).sum(1) / w.sum(1)
        m_mx, m_knn = dict(zip(hrows, mx)), dict(zip(hrows, knn))
        fr = g["fingerprint_row_index_0based"].astype(int)
        ho.loc[g.index, "maxtc_same_csp"] = fr.map(m_mx).values
        ho.loc[g.index, "knn_pred"] = fr.map(m_knn).values
    no_csp = ho["knn_pred"].isna()
    ho.loc[no_csp, "knn_pred"] = dev["y"].mean()                  # CSP never seen in dev: fall back to the mean

    hrows = ho["fingerprint_row_index_0based"].astype(int).unique()
    drows = dev["fingerprint_row_index_0based"].astype(int).unique()
    mx_any, _, _ = tanimoto_topk(bits[hrows], bits[drows], 1)
    ho["maxtc_any_csp"] = ho["fingerprint_row_index_0based"].astype(int).map(dict(zip(hrows, mx_any))).values

    out = {"run": args.run, "target": ra.get("target") or ra["task"], "k": args.k, "n_holdout": int(len(ho)),
           "holdout_rows_with_no_dev_data_on_their_CSP": int(no_csp.sum()),
           "overall": {"model": scores(ho["y"], ho["pred"]), "knn_same_csp": scores(ho["y"], ho["knn_pred"]),
                       "mean_of_model_and_knn": scores(ho["y"], (ho["pred"] + ho["knn_pred"]) / 2)},
           "by_similarity_same_csp": [], "by_similarity_any_csp": []}
    for col, key in [("maxtc_same_csp", "by_similarity_same_csp"), ("maxtc_any_csp", "by_similarity_any_csp")]:
        b = pd.cut(ho[col], BINS, right=False)
        for iv, g in ho.groupby(b, observed=True):
            out[key].append({"tc_bin": f"[{iv.left:.1f}, {min(iv.right, 1.0):.1f})", "share_of_holdout": round(len(g) / len(ho), 4),
                             "n_molecules": int(g["fingerprint_row_index_0based"].nunique()),
                             "model": scores(g["y"], g["pred"]), "knn": scores(g["y"], g["knn_pred"])})
    C.dump_json(out, os.path.join(rd, "domain_diagnostics.json"))
    ho[["combined_record_uid", "CSP_core", "y", "pred", "knn_pred", "maxtc_same_csp", "maxtc_any_csp"]].to_csv(
        os.path.join(rd, "domain_holdout.csv"), index=False)

    print(f"overall  model {out['overall']['model']}  kNN {out['overall']['knn_same_csp']}  "
          f"mean {out['overall']['mean_of_model_and_knn']}")
    print("\nmax Tanimoto to a dev molecule on the SAME CSP:")
    print(f"  {'bin':12s} {'share':>6s} {'mols':>6s} | {'model rho':>9s} {'rmse':>6s} | {'kNN rho':>8s} {'rmse':>6s}")
    for r in out["by_similarity_same_csp"]:
        m, k = r["model"], r["knn"]
        print(f"  {r['tc_bin']:12s} {r['share_of_holdout']:6.1%} {r['n_molecules']:6d} | {m.get('spearman', float('nan')):9.3f} "
              f"{m.get('rmse', float('nan')):6.3f} | {k.get('spearman', float('nan')):8.3f} {k.get('rmse', float('nan')):6.3f}")
    print(f"\nwrote {rd}/domain_diagnostics.json and domain_holdout.csv")


if __name__ == "__main__":
    main()
