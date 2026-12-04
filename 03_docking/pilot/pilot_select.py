#!/usr/bin/env python3
"""
pilot_select.py — choose the docking pilot set from the LOCKED HOLDOUT of a finished regression run.

Why the holdout: the L1 model never saw those rows, so its holdout predictions are a clean out-of-sample
baseline. Gate 2 (does docking explain what the fingerprint model gets wrong?) needs exactly that.

Selection, per CSP core (default AD and OD, coated only — immobilised IA/IB may differ):
  * holdout rows with a usable reconstructed selectivity (k1_ok) and finite log_alpha
  * exactly ONE stereogenic element, so the enantiomer pair is unambiguous (E/Z bonds are not counted);
    molecules whose only element is a hindered axis are kept and flagged as atropisomers
  * MW <= --max-mw, rotatable bonds <= --max-rotbonds, no metal, one fragment after salt stripping
  * ONE row per (molecule, CSP): docking has no eluent model, so the row nearest the median modifier
    percentage for that pair is used and the spread across conditions is recorded
  * stratified over log_alpha quintiles x similarity-to-training bins, with a floor on the share of
    atropisomers (--atrop-share) because that is where the ML baseline is weakest

Writes:
  pilot.csv            one row per (molecule, CSP): ids, SMILES, log_alpha, baseline prediction, strata
  pilot_molecules.csv  unique molecules to prepare (SMILES_no_stereo + chosen isomeric SMILES)
  pilot_select.json    counts per stratum, what was dropped and why

Usage:
  python pilot_select.py --data-dir EXPORT --runs-dir runs_reg --run L1_log_alpha \
      --targets targets/targets.parquet --out pilot --n-per-csp 400
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "_chiral_bench"), os.path.join(HERE, "..", "chiral_bench")):
    if os.path.isdir(p):
        sys.path.insert(0, os.path.abspath(p))
import common as C          # noqa: E402  (from chiral_bench)
import stereo_elements as se  # noqa: E402

METALS = se.METALS
TC_BINS = [0.0, 0.4, 0.5, 0.6, 1.0001]


def tanimoto_max(H, D, chunk=512):
    nh, nd = H.sum(1), D.sum(1)
    out = np.zeros(len(H), np.float32)
    for s in range(0, len(H), chunk):
        inter = H[s:s + chunk] @ D.T
        out[s:s + chunk] = (inter / np.maximum(nh[s:s + chunk, None] + nd[None, :] - inter, 1.0)).max(1)
    return out


def classify(smiles_no_stereo):
    """One stereogenic element? which kind? plus the hindered-axis atom pairs (indices into the heavy mol)."""
    mol = Chem.MolFromSmiles(smiles_no_stereo)
    if mol is None:
        return {"ok": False, "reason": "parse_fail"}
    if any(a.GetSymbol() in METALS for a in mol.GetAtoms()):
        return {"ok": False, "reason": "metal"}
    el = se.detect(mol)
    n = {k: len(v) for k, v in el.items()}
    n_chiral = n["tetra"] + n["axial"] + n["allene"] + n["planar"]      # E/Z is not a chirality element
    if n_chiral != 1:
        return {"ok": False, "reason": f"n_elements={n_chiral}", "n_elements": n_chiral}
    kind = next(k for k in ("tetra", "axial", "allene", "planar") if n[k] == 1)
    return {"ok": True, "kind": kind, "n_elements": 1,
            "axes": [a["atoms"] for a in el["axial"]], "axis_type": el["axial"][0]["type"] if el["axial"] else None,
            "n_potential_EZ": n["ez"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="export root (contains ml_ready/)")
    ap.add_argument("--runs-dir", default="runs_reg")
    ap.add_argument("--run", default="L1_log_alpha", help="finished run whose locked holdout defines the pilot")
    ap.add_argument("--targets", default=os.path.join("targets", "targets.parquet"))
    ap.add_argument("--out", default="pilot")
    ap.add_argument("--csps", default="AD,OD")
    ap.add_argument("--n-per-csp", type=int, default=400)
    ap.add_argument("--max-mw", type=float, default=500.0)
    ap.add_argument("--max-rotbonds", type=int, default=8)
    ap.add_argument("--atrop-share", type=float, default=0.15, help="minimum share of atropisomers per CSP")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rep = {"args": vars(args), "dropped": {}}

    # ---------------- rows: holdout of the chosen run, with target and baseline prediction
    rd = os.path.join(args.runs_dir, args.run)
    with open(os.path.join(rd, "metrics.json")) as fh:
        ra = json.load(fh)["args"]
    target = ra.get("target", "log_alpha")
    # the run records the targets file as it was given then, often a relative path from another directory
    tf = ra.get("targets_file") or args.targets
    if not os.path.exists(tf):
        if not os.path.exists(args.targets):
            sys.exit(f"targets file not found: the run used {tf!r} and --targets is {args.targets!r}; "
                     "pass the right path with --targets")
        if os.path.basename(tf) != os.path.basename(args.targets):
            print(f"NOTE: run used {tf!r}; using --targets {args.targets!r} instead. Target values must match "
                  "the run's, or the baseline predictions will not line up.")
        tf = args.targets
    rep["targets_file"] = os.path.abspath(tf)
    df = C.load_reg_task(args.data_dir, tf, target, ra.get("rows", "k1_ok"), log=lambda *a: None)
    df, _ = C.dedupe(df, log=lambda *a: None)
    sp = pd.read_csv(os.path.join(rd, "splits.csv"), dtype={"combined_record_uid": str})
    hp = pd.read_csv(os.path.join(rd, "holdout_predictions.csv"), dtype={"combined_record_uid": str})
    df = df.merge(sp[["combined_record_uid", "split", "group"]], on="combined_record_uid")
    df = df.merge(hp[["combined_record_uid", "pred"]], on="combined_record_uid", how="left")
    ho = df[df["split"] == "holdout"].copy()
    rep["n_holdout_rows"] = int(len(ho))
    csps = [c.strip() for c in args.csps.split(",")]
    ho = ho[ho["CSP_core"].astype(str).isin(csps)].copy()
    rep["n_rows_on_selected_csps"] = int(len(ho))
    if ho.empty:
        sys.exit(f"no holdout rows on {csps}")

    # ---------------- molecule-level filters
    uniq = ho["SMILES_no_stereo"].drop_duplicates()
    cls = {s: classify(s) for s in uniq}
    drop = Counter()
    keep = set()
    for s, c in cls.items():
        if not c["ok"]:
            drop[c["reason"] if not c["reason"].startswith("n_elements") else "not_exactly_one_stereo_element"] += 1
            continue
        m = Chem.MolFromSmiles(s)
        frags = Chem.GetMolFrags(m, asMols=True)
        main = max(frags, key=lambda f: f.GetNumHeavyAtoms())
        from rdkit.Chem import Descriptors, rdMolDescriptors
        if Descriptors.MolWt(main) > args.max_mw:
            drop["mw"] += 1
            continue
        if rdMolDescriptors.CalcNumRotatableBonds(main) > args.max_rotbonds:
            drop["rotbonds"] += 1
            continue
        keep.add(s)
    rep["dropped"] = dict(drop)
    rep["n_molecules_considered"] = int(len(uniq))
    rep["n_molecules_eligible"] = int(len(keep))
    ho = ho[ho["SMILES_no_stereo"].isin(keep)].copy()
    ho["stereo_kind"] = ho["SMILES_no_stereo"].map(lambda s: cls[s]["kind"])
    ho["is_atropisomer"] = ho["stereo_kind"] == "axial"

    # ---------------- one row per (molecule, CSP): nearest the median modifier for that pair
    ho["modifier_pct"] = pd.to_numeric(ho["modifier_pct"], errors="coerce")
    g = ho.groupby(["SMILES_no_stereo", "CSP_core"])
    ho["_med"] = g["modifier_pct"].transform("median")
    ho["_d"] = (ho["modifier_pct"] - ho["_med"]).abs()
    ho["n_conditions"] = g["y"].transform("size")
    ho["log_alpha_sd_across_conditions"] = g["y"].transform("std")
    sel = ho.sort_values(["_d", "combined_record_uid"]).groupby(["SMILES_no_stereo", "CSP_core"], as_index=False).first()
    rep["n_molecule_csp_pairs"] = int(len(sel))

    # ---------------- similarity of each pilot molecule to the DEV molecules on the same CSP
    z = np.load(C.find_file(args.data_dir, "ecfp4_unique_molecules_joined_packed.npz"))
    bits = np.unpackbits(z["packed_bits"], axis=1)[:, :2048].astype(np.float32)
    dev = df[df["split"] == "dev"]
    sel["max_tc_same_csp"] = np.nan
    for csp, grp in sel.groupby("CSP_core"):
        drows = dev.loc[dev["CSP_core"] == csp, "fingerprint_row_index_0based"].astype(int).unique()
        if len(drows) == 0:
            continue
        hrows = grp["fingerprint_row_index_0based"].astype(int).values
        sel.loc[grp.index, "max_tc_same_csp"] = tanimoto_max(bits[hrows], bits[drows])

    # ---------------- stratified draw: log_alpha quintile x similarity bin, atropisomers given a floor
    sel["abs_err_baseline"] = (sel["y"] - sel["pred"]).abs()
    out = []
    for csp, grp in sel.groupby("CSP_core"):
        grp = grp.copy()
        # rank-percentile quintiles: robust when there are few rows or many ties, unlike qcut
        r = grp["y"].rank(method="first", pct=True)
        grp["alpha_q"] = np.clip((r * 5).astype(int), 0, 4)
        grp["tc_bin"] = pd.cut(grp["max_tc_same_csp"].fillna(0.0), TC_BINS, right=False, labels=False)
        n_target = min(args.n_per_csp, len(grp))
        n_atrop = int(round(args.atrop_share * n_target))
        atrop = grp[grp["is_atropisomer"]]
        take_atrop = atrop.sample(min(n_atrop, len(atrop)), random_state=args.seed) if len(atrop) else atrop
        rest = grp.drop(take_atrop.index)
        # proportional draw across strata, then top up at random
        strata = rest.groupby(["alpha_q", "tc_bin"], observed=True)
        need = n_target - len(take_atrop)
        per = max(1, need // max(strata.ngroups, 1))
        picked = []
        for _, s in strata:
            picked.append(s.sample(min(per, len(s)), random_state=args.seed))
        drawn = pd.concat([take_atrop] + picked) if picked else take_atrop
        if len(drawn) < n_target:
            extra = grp.drop(drawn.index)
            drawn = pd.concat([drawn, extra.sample(min(n_target - len(drawn), len(extra)), random_state=args.seed)])
        drawn = drawn.head(n_target)
        out.append(drawn)
        rep[f"csp_{csp}"] = {
            "n_pairs_available": int(len(grp)), "n_selected": int(len(drawn)),
            "n_atropisomers": int(drawn["is_atropisomer"].sum()),
            "stereo_kinds": {k: int(v) for k, v in drawn["stereo_kind"].value_counts().items()},
            "log_alpha_quintile_counts": {int(k): int(v) for k, v in drawn["alpha_q"].value_counts().sort_index().items()},
            "tc_bin_counts": {int(k): int(v) for k, v in drawn["tc_bin"].value_counts().sort_index().items()},
            "log_alpha_range": [round(float(drawn["y"].min()), 3), round(float(drawn["y"].max()), 3)],
            "alpha_range": [round(float(np.exp(drawn["y"].min())), 3), round(float(np.exp(drawn["y"].max())), 3)],
            "median_max_tc": round(float(drawn["max_tc_same_csp"].median()), 3)}
    pilot = pd.concat(out, ignore_index=True)

    # choose the isomeric SMILES to build from: the most frequent fully-assigned annotation, else the connectivity
    exp = pd.read_csv(C.find_file(args.data_dir, "ml_A_resolved_heuristic_experiments.csv"),
                      usecols=lambda c: c in {"SMILES_canonical", "SMILES_no_stereo"}, dtype=str, low_memory=False)
    exp = exp.dropna(subset=["SMILES_no_stereo"])
    best = {}
    for con, grp in exp[exp["SMILES_no_stereo"].isin(set(pilot["SMILES_no_stereo"]))].groupby("SMILES_no_stereo"):
        cands = [s for s, _ in Counter(grp["SMILES_canonical"].dropna()).most_common()]
        pick = con
        for s in cands:
            m = Chem.MolFromSmiles(s)
            if m is not None and all(x.specified == Chem.StereoSpecified.Specified for x in Chem.FindPotentialStereo(m)):
                pick = s
                break
        best[con] = pick
    pilot["build_SMILES"] = pilot["SMILES_no_stereo"].map(best).fillna(pilot["SMILES_no_stereo"])
    pilot["molecule_id"] = pd.factorize(pilot["SMILES_no_stereo"])[0]
    pilot["molecule_id"] = pilot["molecule_id"].map(lambda i: f"MOL{i:05d}")

    cols = ["molecule_id", "combined_record_uid", "CSP_core", "SMILES_no_stereo", "build_SMILES", "stereo_kind",
            "is_atropisomer", "y", "pred", "abs_err_baseline", "max_tc_same_csp", "alpha_q", "tc_bin",
            "modifier_pct", "flow_rate", "n_conditions", "log_alpha_sd_across_conditions", "group"]
    pilot = pilot[[c for c in cols if c in pilot.columns]].rename(columns={"y": f"{target}_observed", "pred": "baseline_pred"})
    pilot.to_csv(os.path.join(args.out, "pilot.csv"), index=False)
    mols = pilot.drop_duplicates("SMILES_no_stereo")[["molecule_id", "SMILES_no_stereo", "build_SMILES", "stereo_kind", "is_atropisomer"]]
    mols.to_csv(os.path.join(args.out, "pilot_molecules.csv"), index=False)
    rep["n_selected_rows"] = int(len(pilot))
    rep["n_unique_molecules"] = int(len(mols))
    rep["target"] = target
    C.dump_json(rep, os.path.join(args.out, "pilot_select.json"))

    print(f"holdout rows {rep['n_holdout_rows']:,} -> on {csps} {rep['n_rows_on_selected_csps']:,} -> "
          f"eligible molecules {rep['n_molecules_eligible']:,} of {rep['n_molecules_considered']:,}")
    print(f"dropped: {rep['dropped']}")
    for csp in sorted(pilot["CSP_core"].unique()):
        r = rep[f"csp_{csp}"]
        print(f"  {csp}: {r['n_selected']} pairs ({r['n_atropisomers']} atropisomers), kinds {r['stereo_kinds']}, "
              f"alpha {r['alpha_range']}, median max Tc {r['median_max_tc']}")
    print(f"wrote {args.out}/pilot.csv ({len(pilot)} rows, {len(mols)} molecules to prepare)")


if __name__ == "__main__":
    main()
