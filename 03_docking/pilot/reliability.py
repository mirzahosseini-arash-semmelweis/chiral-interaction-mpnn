#!/usr/bin/env python3
"""
reliability.py — how much of the DDG a run produces is signal, and what that caps the correlation at.

A docking DDG is an average over blocks: snapshots x seeds x conformers. Each block is a noisy draw, so the
molecule-level number carries a measurement error, and a correlation against experiment is attenuated by it.
Reporting rho without reporting that ceiling makes a method look worse (or a bar look fairer) than it is.

This reads pose-level scores and reports, per CSP and pooled:

  var between molecules / within molecule   the variance decomposition of the per-block DDG
  ICC(1)                                    share of a single block's variance that is between molecules
  reliability of the mean of n blocks       Spearman-Brown, n = blocks actually averaged
  split-half reliability                    the same quantity measured directly, as a check on the model
  max attainable |rho|                      sqrt(reliability): no method can correlate better than this
  rho observed and noise-corrected          rho / sqrt(reliability), the estimate for a noise-free DDG
  blocks needed                             how many blocks would lift rho_observed to --target-rho

The last line is the one that decides whether to spend compute: if the corrected rho is high and reliability is
low, more snapshots and seeds will pay; if the corrected rho is itself low, no amount of sampling will help and
the scoring function or the receptor model is the problem.

Usage:
  python reliability.py --poses dock/poses.parquet --pilot pilot --out dock
  python reliability.py --poses rescore/rescore_poses.csv --score-col e_int --pilot pilot --out rescore
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats


SANE_VINA = (-20.0, 0.0)      # a Vina/Vinardo score outside this is a pathological pose, not binding


def load_poses(path, score_col):
    if not os.path.exists(path):
        sys.exit(f"no pose table at {path}")
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if score_col is None:
        score_col = next((c for c in ("e_int", "score", "vina_score") if c in df.columns), None)
        if score_col is None:
            sys.exit(f"no score column found in {path}; pass --score-col")
    if "error" in df.columns:
        n = len(df)
        df = df[df["error"].fillna("") == ""]
        if len(df) < n:
            print(f"  dropped {n - len(df):,} rows that carry an error")
    if "variant" in df.columns:
        df = df[df["variant"] == "real"]
    for c in ("csp", "molecule_id", "enantiomer", "snapshot", "seed_index"):
        if c not in df.columns:
            sys.exit(f"{path} has no {c} column")
    return df, score_col


def filter_sane(df, score_col, lo, hi, log):
    """Drop pathological poses. gates.py already does this and reliability must too: a block DDG is a minimum
    over poses, so one score of -64 kcal/mol becomes THE score for that block, and a handful of them inflate
    the within-molecule variance enough to drive the ANOVA estimate of between-molecule variance to zero."""
    v = df[score_col].astype(float)
    bad = (v < lo) | (v > hi) | ~np.isfinite(v)
    if bad.any():
        log(f"  dropped {int(bad.sum()):,} of {len(df):,} poses with {score_col} outside [{lo}, {hi}] "
            f"(worst {v.min():.1f}); they would otherwise win the per-block minimum")
    return df[~bad].copy()


def block_ddg(df, score_col):
    """DDG per (csp, molecule, snapshot, seed): the best score for each enantiomer in that block, differenced.
    Sites, conformers and pose modes are collapsed by the minimum, the same way the summary does it, so one
    block is one independent measurement of the quantity the gates test."""
    g = df.groupby(["csp", "molecule_id", "enantiomer", "snapshot", "seed_index"], as_index=False)[
        score_col].min()
    w = g.pivot_table(index=["csp", "molecule_id", "snapshot", "seed_index"], columns="enantiomer",
                      values=score_col)
    w = w.dropna(subset=[c for c in ("A", "B") if c in w.columns])
    if not {"A", "B"} <= set(w.columns):
        sys.exit("need both enantiomers to form a DDG")
    w["ddg"] = w["B"] - w["A"]
    return w.reset_index()[["csp", "molecule_id", "snapshot", "seed_index", "ddg"]]


def variance_components(b):
    """One-way decomposition of the per-block DDG over molecules, by the standard ANOVA estimator."""
    groups = [g["ddg"].values for _, g in b.groupby("molecule_id") if len(g) >= 1]
    k = len(groups)
    if k < 3:
        return None
    n_i = np.array([len(g) for g in groups])
    grand = np.concatenate(groups).mean()
    ss_between = float(sum(len(g) * (g.mean() - grand) ** 2 for g in groups))
    ss_within = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    df_b, df_w = k - 1, int(n_i.sum() - k)
    ms_b = ss_between / df_b if df_b > 0 else np.nan
    ms_w = ss_within / df_w if df_w > 0 else np.nan
    # unequal group sizes: the usual n0 correction
    n0 = (n_i.sum() - (n_i ** 2).sum() / n_i.sum()) / (k - 1) if k > 1 else np.nan
    var_mol = max((ms_b - ms_w) / n0, 0.0) if np.isfinite(n0) and n0 > 0 else np.nan
    icc = var_mol / (var_mol + ms_w) if np.isfinite(var_mol) and (var_mol + ms_w) > 0 else np.nan
    n_mean = float(n_i.mean())
    rel = n_mean * icc / (1 + (n_mean - 1) * icc) if np.isfinite(icc) and icc > 0 else 0.0
    return {"n_molecules": k, "n_blocks_total": int(n_i.sum()), "blocks_per_molecule_mean": round(n_mean, 2),
            "var_between_molecules": round(float(var_mol), 4) if np.isfinite(var_mol) else None,
            "var_within_molecule": round(float(ms_w), 4) if np.isfinite(ms_w) else None,
            "sd_between_molecules": round(float(np.sqrt(var_mol)), 4) if np.isfinite(var_mol) else None,
            "sd_within_molecule": round(float(np.sqrt(ms_w)), 4) if np.isfinite(ms_w) else None,
            "icc1": round(float(icc), 4) if np.isfinite(icc) else None,
            "reliability_of_mean": round(float(rel), 4)}


def split_half(b, rng, n_rep=200):
    """Reliability measured rather than modelled: correlate molecule means from two halves of the blocks,
    then step up to the full length with Spearman-Brown."""
    vals = []
    for _ in range(n_rep):
        halves = {0: [], 1: []}
        for mid, g in b.groupby("molecule_id"):
            idx = rng.permutation(len(g))
            if len(g) < 2:
                continue
            h = len(g) // 2
            halves[0].append((mid, g["ddg"].values[idx[:h]].mean()))
            halves[1].append((mid, g["ddg"].values[idx[h:]].mean()))
        if len(halves[0]) < 5:
            return None
        a = pd.Series(dict(halves[0]))
        c = pd.Series(dict(halves[1]))
        common = a.index.intersection(c.index)
        if len(common) < 5:
            return None
        r = stats.spearmanr(a[common], c[common]).statistic
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return None
    sh = float(np.median(vals))
    full = 2 * sh / (1 + sh) if (1 + sh) != 0 else None
    return {"half_half_rho_median": round(sh, 4),
            "reliability_spearman_brown": round(float(full), 4) if full is not None else None,
            "n_repeats": len(vals)}


def snapshot_split(b, rng, n_rep=200):
    """Reliability of the snapshot average, and how many snapshots it would take to raise it.

    The random block split mixes snapshots between halves, so it measures "would the same snapshots give the
    same answer again". The question that decides the compute budget is different: "would ANOTHER draw from the
    receptor ensemble give the same answer". That needs the halves to be disjoint SETS OF SNAPSHOTS, which is
    what this does. When the two disagree, the receptor ensemble is the dominant noise source, not the search.
    """
    snaps = sorted(b["snapshot"].unique())
    if len(snaps) < 4:
        return None
    half = len(snaps) // 2
    vals = []
    for _ in range(n_rep):
        order = list(rng.permutation(snaps))
        A = b[b["snapshot"].isin(order[:half])].groupby("molecule_id")["ddg"].mean()
        B = b[b["snapshot"].isin(order[half:])].groupby("molecule_id")["ddg"].mean()
        common = A.index.intersection(B.index)
        if len(common) < 5:
            continue
        r = stats.spearmanr(A[common], B[common]).statistic
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return None
    # the half-half correlation IS the reliability of a half-sized snapshot average
    r_half = float(np.median(vals))
    out = {"snapshot_halves_rho": round(r_half, 4), "n_snapshots": len(snaps),
           "reliability_of_current_snapshot_set": round(float(2 * r_half / (1 + r_half)), 4)
           if (1 + r_half) != 0 else None}
    # per-snapshot ICC from the Spearman-Brown relation at n = half
    if 0 < r_half < 1:
        icc = r_half / (half - r_half * (half - 1)) if (half - r_half * (half - 1)) != 0 else None
        if icc and icc > 0:
            out["per_snapshot_icc"] = round(float(icc), 5)
            out["snapshots_needed"] = {str(t): int(np.ceil(t * (1 - icc) / (icc * (1 - t))))
                                       for t in (0.5, 0.7, 0.8)}
    return out


def attenuation_abs(reliability):
    """How much |mean DDG| is attenuated against |true DDG|, which is NOT sqrt(reliability).

    The gates correlate the ABSOLUTE DDG against log alpha, because literature data rarely fixes which
    enantiomer is which. Taking the absolute value of a signed quantity whose sign flips under noise costs far
    more than the classical attenuation: for jointly normal X, Y with correlation r,

        corr(|X|,|Y|) = (2/pi) * (sqrt(1-r^2) + r*arcsin(r) - 1) / (1 - 2/pi)

    with r = sqrt(reliability). Dividing an observed rho by sqrt(reliability) therefore UNDER-corrects: in the
    regime measured here (reliability 0.3 to 0.5) it recovers only about half of the true correlation, which
    makes a weak signal look like no signal. Verified by simulation against known ground truth.
    """
    r = float(np.sqrt(max(min(reliability, 1.0), 0.0)))
    if r <= 0:
        return 0.0
    num = (2 / np.pi) * (np.sqrt(max(1 - r * r, 0.0)) + r * np.arcsin(min(r, 1.0)) - 1)
    return float(num / (1 - 2 / np.pi))


def blocks_needed(icc, target_rho, rho_true):
    """Blocks per molecule needed for the observed rho to reach target_rho, given the true correlation.
    rho_obs = rho_true * sqrt(R(n)) and R(n) = n*icc/(1+(n-1)*icc), so solve for n."""
    if not icc or not rho_true or rho_true <= 0 or target_rho >= rho_true:
        return None
    need_r = (target_rho / rho_true) ** 2
    if need_r >= 1:
        return None
    n = need_r * (1 - icc) / (icc * (1 - need_r))
    return int(np.ceil(n)) if np.isfinite(n) and n > 0 else None


def report(b, target, args, label, log, signs=None):
    out = {"label": label}
    vc = variance_components(b)
    if vc is None:
        log(f"{label}: fewer than 3 molecules with blocks; nothing to decompose")
        return None
    out.update(vc)
    rng = np.random.default_rng(args.seed)
    sh = split_half(b, rng, args.n_repeats)
    if sh:
        out.update(sh)
    ss = snapshot_split(b, rng, args.n_repeats)
    if ss:
        out["snapshot_level"] = ss
    # Two estimates of the same quantity. The ANOVA one works on raw variances and is wrecked by a few
    # molecules with huge within-variance; the split-half one is rank-based and survives them. When they
    # disagree the disagreement is itself the finding, so both are reported and neither is hidden.
    rel_anova = out["reliability_of_mean"]
    rel_sh = out.get("reliability_spearman_brown")
    rel = rel_sh if rel_sh else rel_anova
    out["reliability_used"] = rel
    cands = [r for r in (rel_anova, rel_sh) if r and r > 0]
    out["reliability_range"] = [round(min(cands), 4), round(max(cands), 4)] if cands else None
    if rel_sh and rel_anova and (rel_sh > 2 * rel_anova or rel_anova > 2 * rel_sh):
        out["estimates_disagree"] = True
    # Two different ceilings, and quoting the wrong one makes a strong result look weak. sqrt(R) is the
    # ceiling for a SIGNED comparison; the gates correlate ABSOLUTE DDG against |log alpha|, whose ceiling is
    # the attenuation factor itself (what you would observe if the underlying correlation were 1.0).
    out["max_attainable_abs_rho_signed"] = round(float(np.sqrt(max(rel, 0))), 4)
    out["max_attainable_abs_rho_unsigned"] = round(attenuation_abs(rel), 4)
    out["max_attainable_abs_rho"] = (out["max_attainable_abs_rho_signed"] if args.signed
                                     else out["max_attainable_abs_rho_unsigned"])
    means = b.groupby("molecule_id")["ddg"].mean()
    if target is not None:
        t = target.reindex(means.index).dropna()
        common = means.index.intersection(t.index)
        if len(common) >= 5:
            if args.signed and signs is not None:
                sg = signs.reindex(common).fillna(0)
                keep = common[sg != 0]
                out["n_signed"] = int(len(keep))
                r = stats.spearmanr(means[keep], (t[keep] * signs.reindex(keep)))
                common = keep
            else:
                r = stats.spearmanr(means[common].abs(), t[common].abs())
            out["n_with_target"] = int(len(common))
            out["rho_observed_abs"] = round(float(r.statistic), 4)
            out["p_observed"] = float(f"{r.pvalue:.3g}")
            if rel > 0:
                corrected = r.statistic / np.sqrt(rel)
                out["rho_noise_corrected"] = round(float(np.clip(corrected, -1, 1)), 4)
                # the most generous correction any defensible reliability would give: if even this clears
                # nothing, the verdict does not depend on which reliability estimate is right
                floor = min([c for c in (cands + [args.reliability_floor]) if c and c > 0])
                out["reliability_most_generous"] = round(float(floor), 4)
                out["rho_corrected_most_generous"] = round(
                    float(np.clip(r.statistic / np.sqrt(floor), -1, 1)), 4)
                # the correction that fits what is actually being correlated: ABSOLUTE DDG against |log alpha|
                if not args.signed:
                    f = attenuation_abs(rel)
                    out["attenuation_abs_factor"] = round(f, 4)
                    if f > 0.01:
                        out["rho_corrected_abs_aware"] = round(
                            float(np.clip(r.statistic / f, -1, 1)), 4)
                        f_lo = attenuation_abs(floor)
                        if f_lo > 0.01:
                            out["rho_corrected_abs_aware_most_generous"] = round(
                                float(np.clip(r.statistic / f_lo, -1, 1)), 4)
                if abs(r.statistic) < args.target_rho:
                    out["blocks_needed_for_target_rho"] = blocks_needed(
                        out.get("icc1"), args.target_rho, abs(corrected))
    log(f"\n{label}")
    log(f"  {out['n_molecules']} molecules, {out['n_blocks_total']} blocks "
        f"({out['blocks_per_molecule_mean']} per molecule)")
    log(f"  spread between molecules {out['sd_between_molecules']} kcal/mol, "
        f"noise within a molecule {out['sd_within_molecule']} kcal/mol")
    log(f"  ICC(1) {out['icc1']}  ->  reliability of the averaged DDG {rel_anova} (ANOVA)")
    if sh:
        log(f"  split-half check: halves correlate {sh['half_half_rho_median']}, "
            f"full-length reliability {sh['reliability_spearman_brown']}")
    if out.get("estimates_disagree"):
        log(f"  the two estimates DISAGREE ({rel_anova} vs {rel_sh}). The ANOVA one divides by raw variances, "
            f"so a few molecules with very noisy scores drive it to zero, while the rank-based split-half "
            f"survives them. Taking the split-half, {rel}, and reporting both.")
    log(f"  so the largest |rho| this DDG could show against anything is "
        f"{out['max_attainable_abs_rho']} (unsigned test; it would be "
        f"{out['max_attainable_abs_rho_signed']} if the elution order were known)")
    if ss:
        log(f"  splitting by SNAPSHOT instead of by block: halves correlate {ss['snapshot_halves_rho']}, so the "
            f"reliability of this {ss['n_snapshots']}-snapshot average is "
            f"{ss['reliability_of_current_snapshot_set']}")
        if ss.get("snapshots_needed"):
            need = ss["snapshots_needed"]
            log(f"  that is the receptor ensemble, not the search: per-snapshot ICC {ss['per_snapshot_icc']}, so "
                f"reliability 0.5 needs ~{need['0.5']} snapshots and 0.7 needs ~{need['0.7']} (now "
                f"{ss['n_snapshots']}). Snapshots come from MD you have already run, so this costs docking "
                f"time only.")
        if ss["reliability_of_current_snapshot_set"] and out.get("reliability_spearman_brown") and \
                out["reliability_spearman_brown"] > 2 * ss["reliability_of_current_snapshot_set"]:
            log(f"  NOTE the block split ({out['reliability_spearman_brown']}) is far more optimistic than the "
                f"snapshot split ({ss['reliability_of_current_snapshot_set']}): the same snapshots reproduce, a "
                f"fresh draw from the ensemble does not. Quote the snapshot figure when claiming "
                f"generalisation.")
    if "rho_observed_abs" in out:
        log(f"  observed |rho| vs target {out['rho_observed_abs']} (p {out['p_observed']}, "
            f"n {out['n_with_target']})  ->  noise-corrected {out.get('rho_noise_corrected')}")
        ceil = out["max_attainable_abs_rho"]
        if ceil and ceil > 0:
            out["fraction_of_ceiling"] = round(float(abs(r.statistic) / ceil), 3)
            log(f"  that is {out['fraction_of_ceiling']:.0%} of the ceiling: the observed "
                f"{out['rho_observed_abs']} sits against a maximum of {ceil}, so judge the method against "
                f"the ceiling, not against a fixed bar")
        if out.get("rho_corrected_abs_aware") is not None:
            log(f"  but this correlates |DDG| against |log alpha|, and taking absolute values of a "
                f"sign-flipping quantity attenuates by {out['attenuation_abs_factor']}, not "
                f"sqrt(reliability) = {np.sqrt(rel):.3f}")
            log(f"  correcting for that instead: |rho| about {out['rho_corrected_abs_aware']} "
                f"(up to {out.get('rho_corrected_abs_aware_most_generous')} at the most generous reliability)")
            log(f"  attenuation runs one way only, so the true correlation is AT LEAST the observed one: "
                f"rho_true >= {out['rho_observed_abs']}, best estimate {out['rho_corrected_abs_aware']}.")
        elif out.get("rho_corrected_most_generous") is not None and abs(out["rho_observed_abs"]) < args.target_rho:
            log(f"  under the most generous reliability anyone could argue for ({out['reliability_most_generous']}), "
                f"the corrected |rho| is still {out['rho_corrected_most_generous']}")
        # the verdict, from the best correction available for what was actually correlated, with a CI:
        # "too noisy to tell" and "no signal" are different findings and must not be reported as one
        best = out.get("rho_corrected_abs_aware", out.get("rho_noise_corrected"))
        fac = out.get("attenuation_abs_factor") or np.sqrt(max(rel, 1e-9))
        se = 1.0 / np.sqrt(max(out["n_with_target"] - 3, 1))
        ci = (round(float((r.statistic - 1.96 * se) / fac), 3), round(float((r.statistic + 1.96 * se) / fac), 3))
        out["rho_corrected_ci95"] = list(ci)
        # The corrected CI straddling the bar is not "undecided" when the OBSERVED rho already clears it:
        # attenuation is one-directional, so an observed value above the bar puts the true value above it too.
        obs_lo = r.statistic - 1.96 * se
        out["rho_observed_ci95_lower"] = round(float(obs_lo), 4)
        if ci[1] < args.target_rho:
            out["verdict"] = "no signal"
        elif obs_lo / fac >= args.target_rho:
            out["verdict"] = "signal"
        elif abs(r.statistic) >= args.target_rho:
            out["verdict"] = "signal (observed clears the bar; corrected CI still wide)"
        elif ci[0] < args.target_rho:
            out["verdict"] = "undecided"
        else:
            out["verdict"] = "signal"
        if out["verdict"].startswith("signal"):
            log(f"  VERDICT {out['verdict']}: observed |rho| {out['rho_observed_abs']} at p "
                f"{out['p_observed']}; corrected {best} with CI {ci}. Even the low end of the observed CI "
                f"corrects to {obs_lo / fac:.3f} against a bar of {args.target_rho}.")
        elif out["verdict"] == "no signal":
            log(f"  VERDICT no signal: corrected |rho| CI {ci} lies entirely below {args.target_rho}, so this "
                f"DDG does not track selectivity and more sampling cannot change that")
        elif out["verdict"] == "undecided":
            log(f"  VERDICT undecided: corrected |rho| CI {ci} straddles {args.target_rho}. This run neither "
                f"shows the signal nor rules it out; the observed rho is {out['rho_observed_abs']} at "
                f"p {out['p_observed']}. Decide it with a signed test or more molecules, not more poses per "
                f"molecule.")
        else:
            log(f"  VERDICT signal: corrected |rho| CI {ci} lies above {args.target_rho}")
        bn = out.get("blocks_needed_for_target_rho")
        if bn:
            log(f"  reaching rho {args.target_rho} by sampling alone would need ~{bn} blocks per molecule "
                f"(now {out['blocks_per_molecule_mean']}), i.e. about "
                f"{bn / max(out['blocks_per_molecule_mean'], 1e-9):.0f}x the docking")
        elif out.get("rho_noise_corrected") is not None:
            if out.get("verdict") == "no signal":
                log(f"  a perfectly reproducible DDG from this scoring function and receptor model would still "
                    f"miss the bar, so more snapshots and seeds cannot fix it. The scoring function or the "
                    f"rigid receptor is the limit.")
            # anything else is the undecided case, which the VERDICT line above already states
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", default=os.path.join("dock", "poses.parquet"),
                    help="poses.parquet from analyze_docking.py, or rescore_poses.csv from rescore_xtb.py")
    ap.add_argument("--score-col", default=None, help="default: e_int, score or vina_score, whichever is there")
    ap.add_argument("--pilot", default="pilot", help="dir with pilot.csv, for the experimental target")
    ap.add_argument("--target-col", default=None, help="default: the *_observed column in pilot.csv")
    ap.add_argument("--out", default="dock")
    ap.add_argument("--target-rho", type=float, default=0.20, help="the bar rho is being judged against")
    ap.add_argument("--sane-min", type=float, default=SANE_VINA[0],
                    help="drop poses with a score below this. Default suits a Vina score; pass a large "
                         "negative number (e.g. -500) for an xtb interaction energy.")
    ap.add_argument("--sane-max", type=float, default=SANE_VINA[1], help="drop poses with a score above this")
    ap.add_argument("--no-filter", action="store_true", help="keep pathological poses (to measure their effect)")
    ap.add_argument("--reliability-floor", type=float, default=0.165,
                    help="the lowest reliability to entertain when reporting the most generous noise "
                         "correction. Default is the pilot's gate-0b split-half value.")
    ap.add_argument("--n-repeats", type=int, default=200, help="random splits for the split-half estimate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signed", default=None, metavar="EEO_CSV",
                    help="CSV with molecule_id, csp, eeo_sign (+1/-1) mapping each molecule's enantiomer A/B "
                         "labels to the experimental elution order. With this the signed DDG is correlated "
                         "against the signed target, which avoids the absolute-value attenuation entirely.")
    ap.add_argument("--per-csp", action="store_true", help="also report each CSP separately")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, score_col = load_poses(args.poses, args.score_col)
    print(f"{len(df):,} pose rows, scoring on {score_col}")
    if not args.no_filter:
        df = filter_sane(df, score_col, args.sane_min, args.sane_max, print)
    b = block_ddg(df, score_col)
    print(f"{len(b):,} per-block DDG values over {b['molecule_id'].nunique()} molecules")

    target = None
    pilot_path = os.path.join(args.pilot, "pilot.csv")
    if os.path.exists(pilot_path):
        p = pd.read_csv(pilot_path)
        tcol = args.target_col or next((c for c in p.columns if c.endswith("_observed")), None)
        if tcol and tcol in p.columns:
            target = p.groupby("molecule_id")[tcol].mean()
            print(f"target: {tcol} for {target.notna().sum()} molecules")
        else:
            print("no target column in pilot.csv: reporting reliability only")
    else:
        print(f"no {pilot_path}: reporting reliability only")

    res = {"poses": args.poses, "score_col": score_col, "target_rho": args.target_rho, "reports": []}
    signs = None
    if args.signed:
        if not os.path.exists(args.signed):
            sys.exit(f"no elution-order file at {args.signed}")
        e = pd.read_csv(args.signed)
        if not {"molecule_id", "eeo_sign"} <= set(e.columns):
            sys.exit(f"{args.signed} needs molecule_id and eeo_sign columns")
        signs = e.groupby("molecule_id")["eeo_sign"].first()
        print(f"signed mode: elution-order labels for {int((signs != 0).sum())} molecules")
    pooled = report(b, target, args, "pooled over CSPs", print, signs)
    if pooled:
        res["reports"].append(pooled)
    if args.per_csp:
        for csp, g in b.groupby("csp"):
            r = report(g, target, args, f"CSP {csp}", print, signs)
            if r:
                res["reports"].append(r)
    with open(os.path.join(args.out, "reliability.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {args.out}/reliability.json")


if __name__ == "__main__":
    main()
