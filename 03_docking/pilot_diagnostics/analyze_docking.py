#!/usr/bin/env python3
"""
analyze_docking.py — parse every docked pose, add an interaction fingerprint, and aggregate per molecule x CSP.

Everything is kept: one parquet row per pose, so nothing has to be re-docked to ask a new question later.

Interaction fingerprint, computed against the snapshot SDF (all atoms) using the roles in atoms.json, not
against the PDBQT, so no index mapping is needed:
  hb_lig_donor_to_carbonyl   ligand polar H  -> receptor carbamate C=O      (the classic recognition contact)
  hb_lig_donor_to_ring_O     ligand polar H  -> receptor sugar/ring O
  hb_carbamate_NH_to_lig     receptor N-H    -> ligand N/O acceptor
  pi_stack                   ligand aromatic ring centroid within --pi-cut of a receptor aryl centroid
  ch_pi                      ligand C-H near a receptor aryl ring face
  contacts_*                 heavy-atom contacts within --contact-cut, split by receptor role
  burial                     share of ligand heavy atoms with >= 6 receptor heavy atoms within the cut

Aggregation per (molecule, CSP, enantiomer), over snapshots x conformers x seeds:
  dg_min        best score seen
  dg_boltz      -kT ln <exp(-score/kT)>, snapshot-population weighted: a soft minimum, less sensitive to one
                lucky pose than dg_min
  then DDG = dg(B) - dg(A), |DDG|, and a bootstrap spread over (snapshot, seed) blocks

Usage:
  python analyze_docking.py --dock dock --pilot pilot --receptors receptors_dock --out dock
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
KT = 0.5924            # kcal/mol at 298.15 K
HB_CUT = 2.6           # H...acceptor, A
HB_ANGLE = 120.0       # D-H...A, deg


def read_pose_pdbqt(path):
    """-> list of (mode, score, coords (n,3), elements, is_polar_H)."""
    out, cur, score, mode = [], [], None, -1
    el, ph = [], []
    for ln in open(path):
        if ln.startswith("MODEL"):
            cur, el, ph = [], [], []
        elif ln.startswith("REMARK VINA RESULT"):
            try:
                score = float(ln.split()[3])
            except (IndexError, ValueError):
                score = None
        elif ln.startswith(("ATOM", "HETATM")):
            cur.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            t = ln[77:79].strip()
            el.append(t)
            ph.append(t == "HD")
        elif ln.startswith("ENDMDL"):
            mode += 1
            if cur and score is not None:
                out.append((mode, score, np.array(cur), el, np.array(ph, bool)))
            cur, score = [], None
    if cur and score is not None:                     # single-model file with no MODEL/ENDMDL
        out.append((mode + 1, score, np.array(cur), el, np.array(ph, bool)))
    return out


class Receptor:
    """Snapshot geometry plus the atom roles from atoms.json."""

    def __init__(self, sdf, amap):
        mol = Chem.MolFromMolFile(sdf, removeHs=False)
        self.mol = mol
        self.X = mol.GetConformer().GetPositions()
        self.heavy = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1])
        self.res = amap["res"]
        self.carbonyl_O = np.array([c[0] for c in amap["carbonyl_O_C"]])
        self.nh = np.array(amap["carbamate_NH"])                    # (N, H) pairs
        self.ring_O = np.array([i for i in range(mol.GetNumAtoms())
                                if mol.GetAtomWithIdx(i).GetSymbol() == "O" and i not in set(self.carbonyl_O.tolist())])
        self.aryl = [np.array(r) for r in amap["aromatic_rings"]]
        self.aryl_cent = np.array([self.X[r].mean(0) for r in self.aryl]) if self.aryl else np.zeros((0, 3))
        self.aryl_norm = np.array([np.linalg.svd(self.X[r] - self.X[r].mean(0))[2][2] for r in self.aryl]) \
            if self.aryl else np.zeros((0, 3))
        self.backbone = np.array(amap["backbone"])
        self.sel_C = np.array([i for i in self.heavy if mol.GetAtomWithIdx(int(i)).GetSymbol() == "C"
                               and i not in set(self.backbone.tolist())])


def ifp(rec, P, el, polarH, contact_cut, pi_cut):
    """Interaction fingerprint for one pose. P: pose coords, el: AutoDock types, polarH: mask."""
    f = {}
    heavy_lig = np.array([i for i, t in enumerate(el) if t != "HD"])
    Xh = rec.X[rec.heavy]
    d = np.linalg.norm(P[heavy_lig][:, None] - Xh[None], axis=-1) if len(heavy_lig) else np.zeros((0, 0))
    f["contacts_total"] = int((d < contact_cut).sum())
    for name, idx in (("backbone", rec.backbone), ("selector_C", rec.sel_C),
                      ("carbonyl_O", rec.carbonyl_O), ("ring_O", rec.ring_O)):
        if len(idx) and len(heavy_lig):
            dd = np.linalg.norm(P[heavy_lig][:, None] - rec.X[idx][None], axis=-1)
            f[f"contacts_{name}"] = int((dd < contact_cut).sum())
        else:
            f[f"contacts_{name}"] = 0
    f["burial"] = float(((d < contact_cut).sum(1) >= 6).mean()) if len(heavy_lig) else 0.0

    # ligand polar H -> receptor acceptors
    hidx = np.flatnonzero(polarH)
    for name, acc in (("carbonyl", rec.carbonyl_O), ("ring_O", rec.ring_O)):
        n = 0
        if len(hidx) and len(acc):
            dd = np.linalg.norm(P[hidx][:, None] - rec.X[acc][None], axis=-1)
            n = int((dd < HB_CUT).sum())
        f[f"hb_lig_donor_to_{name}"] = n
    # receptor carbamate N-H -> ligand acceptors (N, O types in the pose)
    acc_lig = np.array([i for i, t in enumerate(el) if t in ("OA", "NA", "O", "N", "SA")])
    n = 0
    if len(rec.nh) and len(acc_lig):
        H = rec.X[rec.nh[:, 1]]
        N = rec.X[rec.nh[:, 0]]
        dd = np.linalg.norm(H[:, None] - P[acc_lig][None], axis=-1)
        for i, j in zip(*np.where(dd < HB_CUT)):
            v1, v2 = H[i] - N[i], P[acc_lig[j]] - H[i]
            ang = np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))
            n += ang < (180 - HB_ANGLE)
    f["hb_carbamate_NH_to_lig"] = int(n)

    # aromatic contacts: ligand aromatic carbons (type A) against receptor aryl centroids
    lig_A = np.array([i for i, t in enumerate(el) if t == "A"])
    f["pi_stack"] = 0
    f["ch_pi"] = 0
    if len(rec.aryl_cent) and len(lig_A):
        dd = np.linalg.norm(P[lig_A][:, None] - rec.aryl_cent[None], axis=-1)
        f["pi_stack"] = int((dd < pi_cut).sum())
    lig_C = np.array([i for i, t in enumerate(el) if t in ("C", "A")])
    if len(rec.aryl_cent) and len(lig_C):
        for k, cen in enumerate(rec.aryl_cent):
            v = P[lig_C] - cen
            dist = np.linalg.norm(v, axis=1)
            close = dist < pi_cut
            if close.any():
                cosang = np.abs(v[close] @ rec.aryl_norm[k]) / dist[close]
                f["ch_pi"] += int((cosang > 0.7).sum())
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dock", default="dock")
    ap.add_argument("--pilot", default="pilot")
    ap.add_argument("--receptors", default="receptors_dock")
    ap.add_argument("--out", default=None)
    ap.add_argument("--contact-cut", type=float, default=4.5)
    ap.add_argument("--pi-cut", type=float, default=5.5)
    ap.add_argument("--top-poses", type=int, default=5, help="poses per docking kept for fingerprints")
    ap.add_argument("--ifp-window", type=float, default=None,
                    help="kcal/mol: fingerprints average only poses within this of each ligand's best score. "
                         "Default 2.0 when site boxes were used (so poses from grooves that did not bind are "
                         "left out) and 0.0 (all poses) otherwise.")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out or args.dock
    os.makedirs(out, exist_ok=True)
    lig = pd.read_csv(os.path.join(args.pilot, "ligands.csv")).set_index("ligand_id")

    # receptors, once per (csp, snapshot)
    recs, pops = {}, {}
    for csp_dir in sorted(glob.glob(os.path.join(args.receptors, "*"))):
        csp = os.path.basename(csp_dir)
        bp = os.path.join(csp_dir, "boxes.json")
        if not os.path.exists(bp):
            continue
        boxes = json.load(open(bp))
        md = json.load(open(os.path.join(csp_dir, "receptor_prep.json")))["md"]
        amap = json.load(open(os.path.join(md, "atoms.json")))
        for snap, b in boxes.items():
            recs[(csp, snap)] = Receptor(b["sdf"], amap)
            pops[(csp, snap)] = b.get("population") or 1.0

    # poses/<csp>/<snapshot>/<variant>/seed<k>/ from a whole-region run, with a <site> level inserted when
    # prep_receptor.py --sites was used. The two depths are disjoint globs, so both are read and tagged.
    flat = sorted(glob.glob(os.path.join(args.dock, "poses", "*", "*", "*", "*", "*_out.pdbqt")))
    sited = sorted(glob.glob(os.path.join(args.dock, "poses", "*", "*", "*", "*", "*", "*_out.pdbqt")))
    files = [(p, False) for p in flat] + [(p, True) for p in sited]
    if not files:
        sys.exit(f"no pose files under {args.dock}/poses")
    print(f"parsing {len(files):,} pose files" + (f" ({len(sited):,} from site boxes)" if sited else ""))
    rows = []
    for k, (p, has_site) in enumerate(files):
        parts = p.split(os.sep)
        site = parts[-4] if has_site else "all"
        off = 1 if has_site else 0
        csp, snap, variant, seed = parts[-5 - off], parts[-4 - off], parts[-3], int(parts[-2].replace("seed", ""))
        lid = os.path.basename(p).replace("_out.pdbqt", "")
        rec = recs.get((csp, snap))
        poses = read_pose_pdbqt(p)
        if rec is None or not poses:
            continue
        meta = lig.loc[lid] if lid in lig.index else None
        for mode, score, P, el, ph in poses[: args.top_poses]:
            r = {"csp": csp, "snapshot": snap, "site": site, "variant": variant, "seed_index": seed, "ligand_id": lid,
                 "molecule_id": lid.split("_")[0], "enantiomer": lid.split("_")[1],
                 "conformer": int(lid.split("_c")[-1]), "mode": mode, "score": score,
                 "snapshot_population": pops.get((csp, snap), 1.0)}
            if meta is not None:
                r["stereo_kind"] = meta["stereo_kind"]
                r["n_axes"] = int(meta["n_axes"])
            if variant == "real":
                r.update(ifp(rec, P, el, ph, args.contact_cut, args.pi_cut))
            rows.append(r)
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1:,}/{len(files):,}")
    poses_df = pd.DataFrame(rows)
    poses_df.to_parquet(os.path.join(out, "poses.parquet"), index=False)
    print(f"  {len(poses_df):,} poses -> {out}/poses.parquet")

    # ---------------- per (molecule, csp, enantiomer): dg_min and population-weighted Boltzmann dg
    real = poses_df[poses_df["variant"] == "real"]
    # site is deliberately NOT a grouping key: taking the minimum over sites means each ligand keeps the score
    # of whichever groove bound it best, so a run with site boxes stays comparable with a whole-region run.
    # Sorting first makes "first" the site that produced that minimum, which is recorded for diagnostics.
    best = real.sort_values("score").groupby(
        ["csp", "molecule_id", "enantiomer", "snapshot", "conformer", "seed_index"],
        as_index=False).agg(score=("score", "min"), w=("snapshot_population", "first"), site=("site", "first"))

    def boltz(g):
        w = g["w"].values
        w = w / w.sum() if w.sum() > 0 else np.ones(len(g)) / len(g)
        return float(-KT * np.log((w * np.exp(-g["score"].values / KT)).sum()))
    agg = best.groupby(["csp", "molecule_id", "enantiomer"]).apply(
        lambda g: pd.Series({"dg_min": g["score"].min(), "dg_boltz": boltz(g), "n_runs": len(g)}),
        include_groups=False).reset_index()
    wide = agg.pivot_table(index=["csp", "molecule_id"], columns="enantiomer",
                           values=["dg_min", "dg_boltz", "n_runs"]).reset_index()
    wide.columns = ["_".join(c).rstrip("_") for c in wide.columns]
    for m in ("dg_min", "dg_boltz"):
        if f"{m}_A" in wide and f"{m}_B" in wide:
            wide[f"ddg_{m}"] = wide[f"{m}_B"] - wide[f"{m}_A"]
            wide[f"abs_ddg_{m}"] = wide[f"ddg_{m}"].abs()

    # bootstrap spread of ddg over (snapshot, seed) blocks
    rng = np.random.default_rng(args.seed)
    spread = []
    for (csp, mid), g in best.groupby(["csp", "molecule_id"]):
        blocks = sorted(set(zip(g["snapshot"], g["seed_index"])))
        if len(blocks) < 2 or set(g["enantiomer"]) != {"A", "B"}:
            spread.append({"csp": csp, "molecule_id": mid, "ddg_boot_sd": np.nan, "n_blocks": len(blocks)})
            continue
        vals = []
        for _ in range(args.n_boot):
            pick = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
            sub = pd.concat([g[(g["snapshot"] == s) & (g["seed_index"] == sd)] for s, sd in pick])
            if set(sub["enantiomer"]) != {"A", "B"}:
                continue
            a = sub[sub["enantiomer"] == "A"]
            b = sub[sub["enantiomer"] == "B"]
            vals.append(boltz(b) - boltz(a))
        spread.append({"csp": csp, "molecule_id": mid, "n_blocks": len(blocks),
                       "ddg_boot_sd": float(np.std(vals)) if len(vals) > 20 else np.nan})
    wide = wide.merge(pd.DataFrame(spread), on=["csp", "molecule_id"], how="left")

    # fingerprint difference between the enantiomers (mean over poses)
    ifp_cols = [c for c in real.columns if c.startswith(("contacts_", "hb_", "pi_", "ch_")) or c == "burial"]
    ifp_src = real
    window = args.ifp_window
    if window is None:
        window = 2.0 if real["site"].nunique() > 1 else 0.0
    if ifp_cols and window > 0:
        # with several site boxes most poses come from grooves that did not bind this ligand; averaging their
        # contacts in would describe the polymer, not the complex. Only poses within `window` of the ligand's
        # own best score contribute.
        floor = real.groupby(["csp", "molecule_id", "enantiomer"])["score"].transform("min")
        ifp_src = real[real["score"] <= floor + window]
        print(f"  fingerprints from poses within {window:.1f} kcal/mol of each ligand's best: "
              f"{len(ifp_src):,} of {len(real):,} poses")
    if ifp_cols:
        mi = ifp_src.groupby(["csp", "molecule_id", "enantiomer"])[ifp_cols].mean().reset_index()
        pv = mi.pivot_table(index=["csp", "molecule_id"], columns="enantiomer", values=ifp_cols)
        for c in ifp_cols:
            if (c, "A") in pv and (c, "B") in pv:
                wide = wide.merge((pv[(c, "B")] - pv[(c, "A")]).rename(f"dIFP_{c}").reset_index(),
                                  on=["csp", "molecule_id"], how="left")
                wide = wide.merge(pv[(c, "A")].rename(f"IFP_A_{c}").reset_index(), on=["csp", "molecule_id"], how="left")

    pilot = pd.read_csv(os.path.join(args.pilot, "pilot.csv"))
    tcol = next((c for c in pilot.columns if c.endswith("_observed")), None)
    keep = ["molecule_id", "CSP_core", tcol, "baseline_pred", "abs_err_baseline", "max_tc_same_csp",
            "stereo_kind", "is_atropisomer", "alpha_q", "tc_bin", "n_conditions", "log_alpha_sd_across_conditions"]
    pilot = pilot[[c for c in keep if c and c in pilot.columns]].rename(columns={"CSP_core": "csp"})
    res = wide.merge(pilot, on=["csp", "molecule_id"], how="left")
    if tcol and "baseline_pred" in res:
        res["baseline_residual"] = res[tcol] - res["baseline_pred"]
    res.to_csv(os.path.join(out, "molecule_summary.csv"), index=False)

    # mirror control table (gate 0a)
    mir = poses_df[poses_df["variant"] == "mirror"]
    if len(mir):
        mb = mir.groupby(["csp", "molecule_id", "snapshot", "seed_index"], as_index=False)["score"].min()
        rb = real[real["enantiomer"] == "B"].groupby(["csp", "molecule_id", "snapshot", "seed_index"],
                                                     as_index=False)["score"].min()
        ctrl = mb.merge(rb, on=["csp", "molecule_id", "snapshot", "seed_index"], suffixes=("_A_mirror", "_B_real"))
        ctrl["delta"] = ctrl["score_A_mirror"] - ctrl["score_B_real"]
        ctrl.to_csv(os.path.join(out, "mirror_control.csv"), index=False)
        print(f"  mirror control: {len(ctrl)} paired runs, |delta| median {ctrl['delta'].abs().median():.3f}, "
              f"95th pct {ctrl['delta'].abs().quantile(0.95):.3f} kcal/mol")
    # which site won, when site boxes were used: a site that never wins is wasted compute, and one site
    # winning everything means the others need not be docked in the full run
    if real["site"].nunique() > 1:
        all_sites = sorted(real["site"].unique())
        share = (best["site"].value_counts(normalize=True) * 100).reindex(all_sites, fill_value=0.0).round(1)
        usage = best.groupby(["csp", "site"]).size().rename("n_wins").reset_index()
        usage.to_csv(os.path.join(out, "site_usage.csv"), index=False)
        print("  best-site share: " + ", ".join(f"{s} {float(v):.0f}%" for s, v in share.items())
              + f" -> {out}/site_usage.csv")
        never = [s for s in all_sites if share.get(s, 0) == 0]
        if never:
            print(f"  {len(never)} of {len(all_sites)} sites never won a run ({', '.join(never)}); dropping them "
                  f"with --sites would cut the full run's cost by {len(never) / len(all_sites):.0%}")
        flip = best.pivot_table(index=["csp", "molecule_id", "snapshot", "conformer", "seed_index"],
                                columns="enantiomer", values="site", aggfunc="first")
        if {"A", "B"} <= set(flip.columns):
            agree = float((flip["A"] == flip["B"]).mean())
            print(f"  the two enantiomers picked the same site in {agree:.0%} of runs"
                  + ("" if agree > 0.6 else "  <- mostly different sites, so DDG is comparing two pockets, "
                                            "not two fits in one pocket; treat it with suspicion"))
    print(f"wrote {out}/molecule_summary.csv ({len(res)} molecule x CSP rows)")
    if "abs_ddg_dg_boltz" in res:
        print(f"  |DDG| (Boltzmann): median {res['abs_ddg_dg_boltz'].median():.3f}, "
              f"90th pct {res['abs_ddg_dg_boltz'].quantile(0.9):.3f} kcal/mol")


if __name__ == "__main__":
    main()
