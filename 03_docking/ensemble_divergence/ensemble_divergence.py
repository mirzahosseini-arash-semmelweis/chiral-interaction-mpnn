#!/usr/bin/env python3
"""
ensemble_divergence.py — unsigned features describing HOW DIFFERENTLY the two enantiomers occupy the groove.

Every docking feature tested so far has been a signed difference: DDG, dIFP_* = B - A. The sign is exactly
what fails to reproduce (snapshot split-half 0.026, or 0.135 restricted to site-concordant blocks), and
enantioselectivity is the sign, so those features were doomed by construction. The only target available is
unsigned |log alpha|, because pure enantiomers do not exist for most of these substances.

So this computes features that are unsigned BY CONSTRUCTION. They ask not "which enantiomer binds better"
but "how different are the two pose ensembles", which does not require knowing which is which. Their
reliability is governed by the magnitude of the difference, which reproduces better than its direction.

The features, per (CSP, molecule):

  div_score_w1          Wasserstein-1 distance between the two score distributions
  div_score_ks          Kolmogorov-Smirnov statistic between them
  div_score_logsd       |log(sd_A / sd_B)|: do the two energy landscapes have different spread
  div_ifp_l2            L2 norm of the Boltzmann-weighted mean fingerprint difference
  div_ifp_effect        the same, standardised by within-enantiomer spread per dimension: a two-sample
                        effect size in fingerprint space. This is the one with a principled scale.
  div_ifp_cos           1 - cosine similarity of the two mean fingerprints
  div_ifp_w1            mean per-dimension Wasserstein distance between the fingerprint distributions
  div_best_pose_l2      fingerprint distance between the single best pose of each enantiomer
  div_site_disagree     fraction of blocks where the two enantiomers chose different sites

A PROTOCOL, not a fishing trip. This project has already produced one false positive from a small sample
(rho 0.331 on n=108, BH-significant, which became 0.036 on n=380), so the test is fixed in advance:

  1. molecules are split in half by a hash of their id: DISCOVERY and CONFIRMATION;
  2. on DISCOVERY, every feature is correlated with the ML baseline residual, Benjamini-Hochberg corrected,
     AND partial-correlated controlling for molecular size, because size accounted for the entire apparent
     signal last time (raw 0.109 -> 0.021 partial);
  3. each feature's snapshot split-half reliability is reported beside its correlation, because a feature
     that does not reproduce cannot be real however good its p-value looks;
  4. anything surviving all of that on DISCOVERY is then tested ONCE on CONFIRMATION, uncorrected, as a
     single pre-specified hypothesis. That second number is the result.

The feature table is written out either way, so it can feed the ML pipeline regardless of what the test says.

Usage:
  python ensemble_divergence.py --dock dock_scale1500 --ligands pilot_diag/ligands.csv --out divergence
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reliability import attenuation_abs  # noqa: E402

KT = 0.5924


def ifp_columns(cols):
    return [c for c in cols if c.startswith(("contacts_", "hb_", "pi_", "ch_")) or c == "burial"]


def boltz_weights(scores):
    s = np.asarray(scores, float)
    w = np.exp(-(s - s.min()) / KT)
    t = w.sum()
    return w / t if t > 0 else np.ones(len(s)) / len(s)


def divergence(gA, gB, ifp):
    """Unsigned divergence features between one molecule's two pose ensembles."""
    sA, sB = gA["score"].values, gB["score"].values
    out = {"n_poses_A": len(sA), "n_poses_B": len(sB)}
    if len(sA) < 3 or len(sB) < 3:
        return None
    out["div_score_w1"] = float(stats.wasserstein_distance(sA, sB))
    out["div_score_ks"] = float(stats.ks_2samp(sA, sB).statistic)
    a, b = sA.std(), sB.std()
    out["div_score_logsd"] = float(abs(np.log((a + 1e-9) / (b + 1e-9))))
    if not ifp:
        return out
    XA, XB = gA[ifp].values.astype(float), gB[ifp].values.astype(float)
    wA, wB = boltz_weights(sA), boltz_weights(sB)
    mA, mB = wA @ XA, wB @ XB
    d = mB - mA
    out["div_ifp_l2"] = float(np.linalg.norm(d))
    # standardise each dimension by the within-enantiomer spread: a difference is only large relative to
    # how much that contact varies across poses of the same enantiomer
    sd = np.sqrt((XA.var(0) + XB.var(0)) / 2.0)
    keep = sd > 1e-8
    out["div_ifp_effect"] = (float(np.linalg.norm(d[keep] / sd[keep]) / np.sqrt(keep.sum()))
                             if keep.any() else np.nan)
    nA, nB = np.linalg.norm(mA), np.linalg.norm(mB)
    out["div_ifp_cos"] = float(1 - (mA @ mB) / (nA * nB)) if nA > 1e-9 and nB > 1e-9 else np.nan
    w1 = [stats.wasserstein_distance(XA[:, j], XB[:, j]) for j in np.where(keep)[0]]
    out["div_ifp_w1"] = float(np.mean(w1)) if w1 else np.nan
    out["div_best_pose_l2"] = float(np.linalg.norm(XB[np.argmin(sB)] - XA[np.argmin(sA)]))
    return out


def build(poses, ifp, log):
    """Features per (csp, molecule_id), plus the same on two disjoint snapshot halves for reliability."""
    snaps = sorted(poses["snapshot"].unique())
    h = len(snaps) // 2
    halves = {"h0": set(snaps[:h]), "h1": set(snaps[h:])}
    frames = {}
    for tag, subset in [("full", None)] + list(halves.items()):
        p = poses if subset is None else poses[poses["snapshot"].isin(subset)]
        rows = []
        for (csp, mid), g in p.groupby(["csp", "molecule_id"], sort=False):
            gA, gB = g[g["enantiomer"] == "A"], g[g["enantiomer"] == "B"]
            f = divergence(gA, gB, ifp)
            if f is None:
                continue
            # site disagreement per block, which needs the best pose per (snapshot, seed, enantiomer)
            if "site" in g.columns:
                bb = g.sort_values("score").groupby(["snapshot", "seed_index", "enantiomer"],
                                                    as_index=False).first()
                w = bb.pivot_table(index=["snapshot", "seed_index"], columns="enantiomer",
                                   values="site", aggfunc="first")
                if {"A", "B"} <= set(w.columns):
                    ok = w.dropna()
                    if len(ok):
                        f["div_site_disagree"] = float((ok["A"] != ok["B"]).mean())
            rows.append({"csp": csp, "molecule_id": mid, **f})
        frames[tag] = pd.DataFrame(rows)
        log(f"  {tag:4s}: {len(rows)} molecules")
    return frames


def reliability_table(frames, feats, log):
    a, b = frames["h0"], frames["h1"]
    m = a.merge(b, on=["csp", "molecule_id"], suffixes=("_0", "_1"))
    out = {}
    log(f"\nsnapshot split-half reliability of each feature (n={len(m)} molecules):")
    for f in feats:
        c0, c1 = f + "_0", f + "_1"
        if c0 not in m or c1 not in m:
            continue
        x, y = m[c0].values, m[c1].values
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 30:
            continue
        r = stats.spearmanr(x[ok], y[ok]).statistic
        if not np.isfinite(r):
            continue
        rel = 2 * r / (1 + r) if (1 + r) != 0 else np.nan
        out[f] = {"halves_rho": round(float(r), 4),
                  "reliability": round(float(rel), 4) if np.isfinite(rel) else None,
                  "unsigned_ceiling": round(attenuation_abs(rel), 4) if np.isfinite(rel) and rel > 0 else None}
        log(f"  {f:22s} halves {r:+.4f}  reliability {out[f]['reliability']}  "
            f"ceiling {out[f]['unsigned_ceiling']}")
    return out


def partial_spear(x, y, covars):
    df = pd.DataFrame({"x": x, "y": y})
    for i, c in enumerate(covars):
        df[f"c{i}"] = c
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 30:
        return None, None, len(df)
    R = df.rank()
    C = np.column_stack([np.ones(len(R))] + [R[f"c{i}"].values for i in range(len(covars))])

    def resid(v):
        beta, *_ = np.linalg.lstsq(C, v, rcond=None)
        return v - C @ beta
    r = stats.pearsonr(resid(R["x"].values), resid(R["y"].values))
    return float(r.statistic), float(r.pvalue), len(df)


def bh(pvals, q):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    thr = 0.0
    for rank, i in enumerate(order, start=1):
        if p[i] <= rank / n * q:
            thr = p[i]
    return (p <= thr) & (thr > 0), float(thr)


def half(mid, salt):
    return int(hashlib.sha256((salt + str(mid)).encode()).hexdigest(), 16) % 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dock", required=True)
    ap.add_argument("--summary", default=None, help="default: <dock>/molecule_summary.csv")
    ap.add_argument("--ligands", default=None, help="ligands.csv, for the size covariates")
    ap.add_argument("--out", default="divergence")
    ap.add_argument("--sane-min", type=float, default=-20.0)
    ap.add_argument("--sane-max", type=float, default=0.0)
    ap.add_argument("--concordant-only", action="store_true",
                    help="keep only blocks where both enantiomers chose the same site. That raised signed "
                         "reproducibility fivefold, so it may raise these features' reliability too.")
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--min-reliability", type=float, default=0.10,
                    help="a feature below this does not reproduce across snapshots and is not considered, "
                         "whatever its p-value")
    ap.add_argument("--salt", default="divergence-v1",
                    help="fixes the discovery/confirmation split. Do not tune this.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rep = {"args": vars(args)}

    ppath = os.path.join(args.dock, "poses.parquet")
    # read only what is needed, discovering the fingerprint columns from the schema
    import pyarrow.parquet as pq
    schema = pq.ParquetFile(ppath).schema_arrow
    ifp = ifp_columns(schema.names)
    need = ["csp", "molecule_id", "enantiomer", "snapshot", "seed_index", "variant", "score"]
    need += [c for c in ("site", "conformer") if c in schema.names]
    poses = pd.read_parquet(ppath, columns=need + ifp)
    print(f"{len(poses):,} pose rows, {len(ifp)} fingerprint columns")
    poses = poses[(poses["variant"] == "real") & poses["score"].between(args.sane_min, args.sane_max)]
    print(f"{len(poses):,} after keeping real poses with sane scores")

    if args.concordant_only and "site" in poses.columns:
        bb = poses.sort_values("score").groupby(
            ["csp", "molecule_id", "snapshot", "seed_index", "enantiomer"], as_index=False).first()
        w = bb.pivot_table(index=["csp", "molecule_id", "snapshot", "seed_index"],
                           columns="enantiomer", values="site", aggfunc="first")
        if {"A", "B"} <= set(w.columns):
            keep = w[w["A"] == w["B"]].index
            before = len(poses)
            poses = poses.set_index(["csp", "molecule_id", "snapshot", "seed_index"]).loc[
                poses.set_index(["csp", "molecule_id", "snapshot", "seed_index"]).index.isin(keep)].reset_index()
            print(f"  concordant-only: {len(poses):,} of {before:,} pose rows kept")

    print("\nbuilding features")
    frames = build(poses, ifp, print)
    feats = [c for c in frames["full"].columns if c.startswith("div_")]
    F = frames["full"]
    rel = reliability_table(frames, feats, print)
    rep["reliability"] = rel

    spath = args.summary or os.path.join(args.dock, "molecule_summary.csv")
    s = pd.read_csv(spath)
    m = F.merge(s, on=["csp", "molecule_id"], how="inner")
    covars = []
    if args.ligands and os.path.exists(args.ligands):
        lig = pd.read_csv(args.ligands)
        sc = [c for c in ("n_pdbqt_atoms", "n_rotatable_branches") if c in lig.columns]
        if sc:
            m = m.merge(lig.groupby("molecule_id")[sc].median(), on="molecule_id", how="left")
            covars = sc
    tcol = next((c for c in s.columns if c.endswith("_observed")), None)
    m.to_csv(os.path.join(args.out, "divergence_features.csv"), index=False)
    print(f"\nwrote {args.out}/divergence_features.csv ({len(m)} rows, {len(feats)} features)")

    if "baseline_residual" not in m.columns:
        print("no baseline_residual column: features saved, test skipped")
        json.dump(rep, open(os.path.join(args.out, "divergence.json"), "w"), indent=2, default=str)
        return

    m["_half"] = [half(x, args.salt) for x in m["molecule_id"]]
    disc, conf = m[m["_half"] == 0], m[m["_half"] == 1]
    print(f"\nDISCOVERY n={len(disc)}, CONFIRMATION n={len(conf)}  (hash split, salt {args.salt!r})")

    usable = [f for f in feats
              if rel.get(f, {}).get("reliability") is not None
              and rel[f]["reliability"] >= args.min_reliability]
    dropped = [f for f in feats if f not in usable]
    if dropped:
        print(f"  not considered, reliability < {args.min_reliability}: {', '.join(dropped)}")
    if not usable:
        print("  NO feature reproduces across snapshots. Nothing here can be real; stopping before the test.")
        rep["verdict"] = "no feature reproduces"
        json.dump(rep, open(os.path.join(args.out, "divergence.json"), "w"), indent=2, default=str)
        return

    rows, pv = [], []
    for f in usable:
        r = stats.spearmanr(disc[f], disc["baseline_residual"], nan_policy="omit")
        rho, pval = float(r.statistic), float(r.pvalue)
        pr, pp, pn = partial_spear(disc[f].values, disc["baseline_residual"].values,
                                   [disc[c].values for c in covars]) if covars else (rho, pval, len(disc))
        rows.append({"feature": f, "n": int(disc[f].notna().sum()), "rho": round(rho, 4), "p": pval,
                     "rho_partial_size": None if pr is None else round(pr, 4), "p_partial": pp,
                     "reliability": rel[f]["reliability"]})
        pv.append(pp if pp is not None else pval)
    keep, thr = bh(pv, args.fdr)
    for r_, k in zip(rows, keep):
        r_["survives_bh"] = bool(k)
    rep["discovery"] = rows
    print("\nDISCOVERY: rho vs baseline residual, size-controlled, BH at q=%.2f" % args.fdr)
    for r_ in sorted(rows, key=lambda x: x["p_partial"] if x["p_partial"] is not None else 1):
        flag = "  <<< survives BH" if r_["survives_bh"] else ""
        print(f"  {r_['feature']:22s} n={r_['n']:5d}  raw {r_['rho']:+.4f} (p {r_['p']:.3g})  "
              f"size-controlled {r_['rho_partial_size']:+.4f} (p {r_['p_partial']:.3g})  "
              f"rel {r_['reliability']}{flag}")

    winners = [r_["feature"] for r_ in rows if r_["survives_bh"]]
    if not winners:
        print("\nnothing survives on DISCOVERY. The confirmation half stays unused, so it is still clean if")
        print("you later want to test one pre-specified feature on it.")
        rep["verdict"] = "nothing on discovery"
    else:
        print(f"\nCONFIRMATION: {len(winners)} pre-specified feature(s), tested once, uncorrected")
        cr = []
        for f in winners:
            if covars:
                pr, pp, pn = partial_spear(conf[f].values, conf["baseline_residual"].values,
                                           [conf[c].values for c in covars])
            else:
                rr = stats.spearmanr(conf[f], conf["baseline_residual"], nan_policy="omit")
                pr, pp, pn = float(rr.statistic), float(rr.pvalue), int(conf[f].notna().sum())
            cr.append({"feature": f, "n": pn, "rho_partial_size": None if pr is None else round(pr, 4),
                       "p": pp})
            print(f"  {f:22s} n={pn:5d}  size-controlled {pr:+.4f} (p {pp:.3g})"
                  + ("   HOLDS" if pp is not None and pp < 0.05 and pr > 0 else "   does not hold"))
        rep["confirmation"] = cr
        held = [c for c in cr if c["p"] is not None and c["p"] < 0.05 and c["rho_partial_size"] > 0]
        rep["verdict"] = f"{len(held)} of {len(winners)} confirmed"
        if held:
            print("\n  -> a genuinely unsigned docking feature carries information the baseline lacks.")
            print("     Report the confirmation number, not the discovery one.")

    if tcol:
        print(f"\nfor reference, the same features vs {tcol} on all molecules (not the decision test):")
        for f in usable:
            r = stats.spearmanr(m[f], m[tcol], nan_policy="omit")
            print(f"  {f:22s} rho {float(r.statistic):+.4f} (p {float(r.pvalue):.3g})")
    json.dump(rep, open(os.path.join(args.out, "divergence.json"), "w"), indent=2, default=str)
    print(f"\nwrote {args.out}/divergence.json")


if __name__ == "__main__":
    main()
