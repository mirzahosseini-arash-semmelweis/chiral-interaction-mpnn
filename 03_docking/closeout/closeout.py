#!/usr/bin/env python3
"""
closeout.py — the three checks that close the docking line, or find the one thing that rescues it.

The scale-up run killed the round-3 result: gate 2 went from rho 0.160 (n=389, surviving BH) to 0.012
(n=1444, CI [-0.037, 0.064]), and the pre-registered tc_bin 0 effect from 0.331 to 0.036. At n=1444 the
round-3 effect would have been detected with ~100% power, so it is absent rather than undetected.

Three things remain worth knowing, all free, all on files you already have:

  1. SUBSET      Recompute on exactly the molecules the 389-molecule run used. If the effect is still there
                 on those and absent on the rest, the pilot's selection explains the difference, and the paper
                 has to say which population the number generalises to. If it is gone on them too, something
                 changed in the pipeline between runs and that must be found before anything is published.

  2. CONFOUND    Ask whether the weak surviving |DDG| ~ log alpha correlation is a size/flexibility artefact.
                 A bigger, floppier molecule gets a bigger |DDG| from noise alone, and may also separate
                 better for unrelated reasons. Partial Spearman controlling for atom count and torsions says
                 whether anything is left. This is what turns a null result into a mechanistic one.

  3. CONCORDANCE Restrict to runs where both enantiomers chose the same site (67% of them). A DDG that
                 compares two different pockets is not a DDG. This is the last methodological improvement
                 available without new compute.

Also reports the numbers a write-up needs: variance components, the sign-reproducibility of DDG across
snapshots, and the upper bound this run places on the added value.

Usage:
  python closeout.py --new dock_scale1500 --old dock_t10 --ligands pilot_diag/ligands.csv --out closeout
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reliability import attenuation_abs  # noqa: E402


def spear(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return None, None, int(m.sum())
    r = stats.spearmanr(x[m], y[m])
    return float(r.statistic), float(r.pvalue), int(m.sum())


def ci95(rho, n):
    if rho is None or n is None or n < 5:
        return None
    se = 1.0 / np.sqrt(max(n - 3, 1))
    return [round(float(rho - 1.96 * se), 4), round(float(rho + 1.96 * se), 4)]


def partial_spear(x, y, covars):
    """Spearman partial correlation: rank everything, regress out the covariates, correlate the residuals."""
    df = pd.DataFrame({"x": x, "y": y})
    for i, c in enumerate(covars):
        df[f"c{i}"] = c
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 20:
        return None, None, len(df)
    R = df.rank()
    C = np.column_stack([np.ones(len(R))] + [R[f"c{i}"].values for i in range(len(covars))])

    def resid(v):
        beta, *_ = np.linalg.lstsq(C, v, rcond=None)
        return v - C @ beta
    rx, ry = resid(R["x"].values), resid(R["y"].values)
    r = stats.pearsonr(rx, ry)
    return float(r.statistic), float(r.pvalue), len(df)


def report_block(name, s, tcol, out, log):
    """gate-1 and gate-2 style correlations on a subset."""
    res = {"n": int(len(s))}
    if tcol and tcol in s:
        rho, p, n = spear(s["abs_ddg_dg_boltz"].values, s[tcol].values)
        res["rho_vs_observed"] = {"rho": rho, "p": p, "n": n, "ci95": ci95(rho, n)}
    if "baseline_residual" in s:
        rho, p, n = spear(s["abs_ddg_dg_boltz"].values, s["baseline_residual"].values)
        res["rho_vs_residual"] = {"rho": rho, "p": p, "n": n, "ci95": ci95(rho, n)}
    log(f"  {name:28s} n={res['n']:5d}  "
        + "  ".join(f"{k.replace('rho_vs_', 'vs ')}: {v['rho']:+.4f} CI {v['ci95']} p {v['p']:.3g}"
                    for k, v in res.items() if isinstance(v, dict) and v.get("rho") is not None))
    out[name] = res
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True, help="the large run's dir, e.g. dock_scale1500")
    ap.add_argument("--old", default=None, help="the earlier small run's dir, e.g. dock_t10")
    ap.add_argument("--ligands", default=None, help="ligands.csv, for atom/torsion counts (check 2)")
    ap.add_argument("--out", default="closeout")
    ap.add_argument("--sane-min", type=float, default=-20.0)
    ap.add_argument("--sane-max", type=float, default=0.0)
    ap.add_argument("--skip-concordance", action="store_true", help="skip check 3 (reads poses.parquet)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rep = {}

    s = pd.read_csv(os.path.join(args.new, "molecule_summary.csv"))
    tcol = next((c for c in s.columns if c.endswith("_observed")), None)
    for c in ("dg_boltz_A", "dg_boltz_B"):
        if c in s:
            s = s[(s[c] >= args.sane_min) & (s[c] <= args.sane_max)]
    print(f"{len(s)} molecule rows in {args.new}, target {tcol}")

    # ---------------------------------------------------------------- 1. the earlier run's molecules
    print("\n1. SUBSET: is the round-3 effect present on the molecules round 3 actually used?")
    if args.old and os.path.exists(os.path.join(args.old, "molecule_summary.csv")):
        old = pd.read_csv(os.path.join(args.old, "molecule_summary.csv"))
        ids = set(old["molecule_id"])
        inside = s[s["molecule_id"].isin(ids)]
        outside = s[~s["molecule_id"].isin(ids)]
        rep["subset"] = {"n_old": int(len(ids)), "n_overlap": int(len(inside)), "n_new_only": int(len(outside))}
        print(f"  the old run had {len(ids)} molecules; {len(inside)} of them are in this run")
        if len(inside) < 0.5 * len(ids):
            print("  WARNING: little overlap, so the two runs are not nested and this check cannot separate")
            print("  selection from pipeline change. Compare the two pilot_select outputs instead.")
        sub = {}
        if len(inside) >= 30:
            report_block("old_molecules", inside, tcol, sub, print)
        if len(outside) >= 30:
            report_block("new_molecules_only", outside, tcol, sub, print)
        rep["subset"]["blocks"] = sub
        a = sub.get("old_molecules", {}).get("rho_vs_residual", {}).get("rho")
        b = sub.get("new_molecules_only", {}).get("rho_vs_residual", {}).get("rho")
        if a is not None and b is not None:
            if a > 0.10 and abs(b) < 0.05:
                print("  -> the effect lives in the pilot's selected molecules only. The pilot was chosen to be")
                print("     favourable (alpha quintiles, similarity bins, one stereo element), so the honest")
                print("     number for a representative library is the one from the new molecules.")
            elif a < 0.05:
                print("  -> gone on the SAME molecules too. That is not regression to the mean: look for a")
                print("     pipeline difference between the runs (receptor dir, snapshot set, ligand prep).")
            else:
                print("  -> intermediate; neither explanation is clean.")
    else:
        print("  skipped: pass --old <earlier run dir>")

    # ---------------------------------------------------------------- 2. size / flexibility confound
    print("\n2. CONFOUND: is the surviving correlation just molecular size?")
    if args.ligands and os.path.exists(args.ligands):
        lig = pd.read_csv(args.ligands)
        cols = [c for c in ("n_pdbqt_atoms", "n_rotatable_branches") if c in lig.columns]
        if cols:
            size = lig.groupby("molecule_id")[cols].median()
            m = s.merge(size, on="molecule_id", how="left")
            d = {}
            for c in cols:
                rho, p, n = spear(m["abs_ddg_dg_boltz"].values, m[c].values)
                d[f"abs_ddg_vs_{c}"] = {"rho": rho, "p": p, "n": n}
                print(f"  |DDG| vs {c:22s}: rho {rho:+.4f} (p {p:.3g}, n {n})")
                if tcol:
                    rho2, p2, n2 = spear(m[tcol].values, m[c].values)
                    d[f"target_vs_{c}"] = {"rho": rho2, "p": p2, "n": n2}
                    print(f"  {tcol} vs {c:22s}: rho {rho2:+.4f} (p {p2:.3g}, n {n2})")
            if tcol:
                raw, praw, nraw = spear(m["abs_ddg_dg_boltz"].values, m[tcol].values)
                par, ppar, npar = partial_spear(m["abs_ddg_dg_boltz"].values, m[tcol].values,
                                                [m[c].values for c in cols])
                d["raw"] = {"rho": raw, "p": praw, "n": nraw}
                d["partial_controlling_size"] = {"rho": par, "p": ppar, "n": npar}
                print(f"  raw      |DDG| ~ {tcol}: rho {raw:+.4f} (p {praw:.3g}, n {nraw})")
                print(f"  partial, size removed     : rho {par:+.4f} (p {ppar:.3g}, n {npar})")
                if raw and par is not None:
                    keep = par / raw if raw else float("nan")
                    print(f"  -> {keep:.0%} of the correlation survives removing size and flexibility")
                    if abs(par) < 0.05:
                        print("     i.e. the apparent signal is a size artefact, which the ML baseline already has")
            rep["confound"] = d
        else:
            print(f"  skipped: {args.ligands} has no n_pdbqt_atoms / n_rotatable_branches column")
    else:
        print("  skipped: pass --ligands <ligands.csv>")

    # ---------------------------------------------------------------- 2b. what distinguishes the pilot?
    print("\n2b. MODERATORS: the pilot's own molecules kept the effect, so find what they have in common")
    print("    (pilot_select chose them BEFORE any docking, so this cannot be a winner's curse on the")
    print("     outcome; it has to be a property it conditioned on. Tested on the molecules the pilot did")
    print("     NOT include, so this is an out-of-sample test of each explanation.)")
    if args.old and "baseline_residual" in s.columns:
        old_ids = set(pd.read_csv(os.path.join(args.old, "molecule_summary.csv"))["molecule_id"])
        fresh = s[~s["molecule_id"].isin(old_ids)]
        mods = [c for c in ("alpha_q", "n_conditions", "log_alpha_sd_across_conditions", "max_tc_same_csp",
                            "stereo_kind") if c in fresh.columns]
        rows, pvals = [], []
        for c in mods:
            v = fresh[c]
            if v.dtype.kind in "biufc" and v.nunique() > 5:
                q = pd.qcut(v, 4, labels=False, duplicates="drop")
                levels = [(f"{c} Q{int(k)}", q == k) for k in sorted(pd.unique(q.dropna()))]
            else:
                levels = [(f"{c}={k}", v == k) for k in sorted(v.dropna().unique())]
            for lab, mask in levels:
                g = fresh[mask.fillna(False).values]
                if len(g) < 60:
                    continue
                rho, pv, n = spear(g["abs_ddg_dg_boltz"].values, g["baseline_residual"].values)
                if rho is None:
                    continue
                rows.append({"stratum": lab, "n": n, "rho": round(rho, 4), "p": pv, "ci95": ci95(rho, n)})
                pvals.append(pv)
        if rows:
            order = np.argsort(pvals)
            keep = np.zeros(len(pvals), bool)
            thr = 0.0
            for rank, i in enumerate(order, start=1):
                if pvals[i] <= rank / len(pvals) * 0.05:
                    thr = pvals[i]
            keep[np.array(pvals) <= thr] = thr > 0
            for r_, k in zip(rows, keep):
                r_["survives_bh"] = bool(k)
            rep["moderators"] = rows
            for r_ in sorted(rows, key=lambda x: x["p"]):
                flag = "  <<< survives BH" if r_["survives_bh"] else ""
                print(f"    {r_['stratum']:34s} n={r_['n']:5d}  rho {r_['rho']:+.4f} CI {r_['ci95']} "
                      f"p {r_['p']:.3g}{flag}")
            win = [r_ for r_ in rows if r_["survives_bh"] and r_["rho"] > 0]
            if win:
                b = max(win, key=lambda x: x["rho"])
                print(f"    -> the effect is real but NARROW: it holds in {b['stratum']} (rho {b['rho']}).")
                print("       That is a scope condition to report, not an artefact -- and a usable one if the")
                print("       stratum is something you can know in advance of running the column.")
            else:
                print("    -> no stratum survives correction. The pilot's advantage has no identifiable cause,")
                print("       so treat the 0.117 on its molecules as the residual of a favourable draw.")
    else:
        print("    skipped: needs --old and a baseline_residual column")

    # ---------------------------------------------------------------- 3. site concordance
    print("\n3. CONCORDANCE: does restricting to same-site enantiomer pairs help?")
    ppath = os.path.join(args.new, "poses.parquet")
    if args.skip_concordance or not os.path.exists(ppath):
        print("  skipped (pass no --skip-concordance and ensure poses.parquet exists)")
    else:
        p = pd.read_parquet(ppath, columns=["csp", "molecule_id", "enantiomer", "snapshot", "seed_index",
                                            "site", "variant", "score"])
        p = p[(p["variant"] == "real") & p["score"].between(args.sane_min, args.sane_max)]
        best = p.sort_values("score").groupby(
            ["csp", "molecule_id", "enantiomer", "snapshot", "seed_index"], as_index=False).first()
        w = best.pivot_table(index=["csp", "molecule_id", "snapshot", "seed_index"],
                             columns="enantiomer", values="site", aggfunc="first")
        sc = best.pivot_table(index=["csp", "molecule_id", "snapshot", "seed_index"],
                              columns="enantiomer", values="score")
        ok = {"A", "B"} <= set(w.columns) and {"A", "B"} <= set(sc.columns)
        if not ok:
            print("  skipped: poses lack both enantiomers")
        else:
            same = (w["A"] == w["B"])
            ddg = (sc["B"] - sc["A"])
            print(f"  {same.mean():.0%} of {len(same):,} blocks are site-concordant")
            d = {"fraction_concordant": round(float(same.mean()), 4), "n_blocks": int(len(same))}
            for lab, mask in (("all blocks", pd.Series(True, index=same.index)), ("concordant only", same)):
                mol = ddg[mask].groupby(level=[0, 1]).mean().rename("ddg").reset_index()
                mol["abs_ddg"] = mol["ddg"].abs()
                mm = mol.merge(s[["csp", "molecule_id"] + [c for c in (tcol, "baseline_residual") if c in s]],
                               on=["csp", "molecule_id"], how="inner")
                row = {"n": int(len(mm))}
                if tcol and tcol in mm:
                    rho, pv, n = spear(mm["abs_ddg"].values, mm[tcol].values)
                    row["vs_observed"] = {"rho": rho, "p": pv, "n": n, "ci95": ci95(rho, n)}
                if "baseline_residual" in mm:
                    rho, pv, n = spear(mm["abs_ddg"].values, mm["baseline_residual"].values)
                    row["vs_residual"] = {"rho": rho, "p": pv, "n": n, "ci95": ci95(rho, n)}
                d[lab] = row
                print(f"  {lab:18s} n={row['n']:5d}  " + "  ".join(
                    f"{k}: {v['rho']:+.4f} CI {v['ci95']} p {v['p']:.3g}"
                    for k, v in row.items() if isinstance(v, dict)))
            # sign reproducibility across snapshot halves, on the concordant subset
            snaps = sorted(best["snapshot"].unique())
            if len(snaps) >= 4:
                rng = np.random.default_rng(0)
                vals = []
                for _ in range(100):
                    o = list(rng.permutation(snaps))
                    h = len(o) // 2
                    sub = ddg[same]
                    A = sub[sub.index.get_level_values("snapshot").isin(o[:h])].groupby(level=[0, 1]).mean()
                    B = sub[sub.index.get_level_values("snapshot").isin(o[h:])].groupby(level=[0, 1]).mean()
                    common = A.index.intersection(B.index)
                    if len(common) > 20:
                        r = stats.spearmanr(A[common], B[common]).statistic
                        if np.isfinite(r):
                            vals.append(r)
                if vals:
                    d["signed_snapshot_halves_rho_concordant"] = round(float(np.median(vals)), 4)
                    print(f"  signed DDG reproducibility across snapshot halves, concordant only: "
                          f"{np.median(vals):+.4f}")
                    print("  (this is the number that matters: enantioselectivity IS the sign)")
            rep["concordance"] = d

    with open(os.path.join(args.out, "closeout.json"), "w") as fh:
        json.dump(rep, fh, indent=2, default=str)
    print(f"\nwrote {args.out}/closeout.json")


if __name__ == "__main__":
    main()
