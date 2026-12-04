#!/usr/bin/env python3
"""
rescore_xtb.py — rescore docked poses with GFN-FF / GFN2-xTB interaction energies.

Why: the Vina-family scoring function is a sum of smooth pairwise distance terms with a hydrophobic/polar
split. In a chiral groove it does distinguish enantiomers, but only through shape complementarity; it has no
directional hydrogen bonding, no electrostatics to speak of and no proper dispersion. Enantioselectivity on a
polysaccharide CSP is a 0.1-1 kcal/mol effect built out of exactly those terms, which is one explanation for a
docking DDG whose reliability came out at 0.165. This script tests that explanation: if a semi-empirical
quantum method ranks the same poses better, the ceiling was the scoring function; if it does not, the ceiling
is the pose sampling or the rigid receptor, and no rescoring will rescue it.

  E_int = E(complex) - E(receptor cutout) - E(ligand at its pose geometry)

The cutout is whole residues within --cut-radius of the poses, with broken glycosidic bonds capped by
hydrogen. One cutout is built per (CSP, snapshot, site, molecule) and shared by both enantiomers, so the
receptor term cancels exactly in DDG instead of carrying its own noise into it, and is computed once.

Hydrogens: a docked PDBQT has had its non-polar hydrogens merged away, so a pose on its own is not a molecule.
The full-hydrogen topology comes from the SDF that prep_ligands.py writes, mapped onto the pose through the
pdbqt_atom_order column of ligands.csv. The merged hydrogens are then placed by MMFF with every mapped atom
held fixed, so the docked geometry is untouched.

Needs the xtb binary:  conda install -c conda-forge xtb

Writes under --out:
  rescore_poses.csv         one row per rescored pose: E_int, its three components, cap/pose diagnostics
  molecule_summary_xtb.csv  same shape as analyze_docking.py's summary, so gates.py runs on it unchanged
  rescore_xtb.json          settings, costs, failures

Usage:
  python rescore_xtb.py --dock dock --pilot pilot --receptors receptors_dock --out rescore --dry-run
  python rescore_xtb.py --dock dock --pilot pilot --receptors receptors_dock --out rescore --method gfnff
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_docking import KT, read_pose_pdbqt  # noqa: E402

HARTREE_KCAL = 627.5094740631
# an interaction energy outside this range is a broken geometry, not a measurement
SANE_EINT = (-200.0, 20.0)
E_RE = re.compile(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s*Eh")


# ---------------------------------------------------------------------------------------------- xtb
def write_xyz(path, elements, X):
    with open(path, "w") as fh:
        fh.write(f"{len(elements)}\n\n")
        for e, p in zip(elements, X):
            fh.write(f"{e:2s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f}\n")


def read_xyz(path):
    lines = open(path).read().splitlines()
    n = int(lines[0].split()[0])
    X = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[2:2 + n]])
    return X


def xtb_run(elements, X, charge, cfg, extra=(), n_fixed=0, timeout=None):
    """Run xtb in a scratch dir. -> (energy kcal/mol, relaxed coordinates or None, error)."""
    d = tempfile.mkdtemp(prefix="xtb_")
    try:
        write_xyz(os.path.join(d, "in.xyz"), elements, X)
        cmd = [cfg["exe"], "in.xyz", "--chrg", str(int(charge)), "--acc", str(cfg["accuracy"])]
        cmd += ["--gfnff"] if cfg["method"] == "gfnff" else ["--gfn", "2"]
        if cfg["solvent"]:
            cmd += ["--alpb", cfg["solvent"]]
        if n_fixed:
            # the receptor cutout is held rigid: only the ligand moves, which is the rigid-receptor
            # approximation the docking already made, so the comparison stays like-for-like
            with open(os.path.join(d, "fix.inp"), "w") as fh:
                fh.write(f"$fix\n   atoms: 1-{n_fixed}\n$end\n")
            cmd += ["--input", "fix.inp"]
        cmd += list(extra)
        try:
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                               timeout=timeout or cfg["timeout"])
        except subprocess.TimeoutExpired:
            return None, None, f"timeout after {timeout or cfg['timeout']}s"
        m = E_RE.findall(r.stdout)
        if not m:
            tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
            return None, None, "no energy in output: " + " | ".join(tail)
        opt = os.path.join(d, "xtbopt.xyz")
        Xo = read_xyz(opt) if os.path.exists(opt) else None
        return float(m[-1]) * HARTREE_KCAL, Xo, None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def xtb_energy(elements, X, charge, cfg):
    e, _, err = xtb_run(elements, X, charge, cfg)
    return e, err


def min_contact(X_r, X_l):
    return float(np.linalg.norm(X_l[:, None, :] - X_r[None, :, :], axis=2).min())


# ---------------------------------------------------------------------------------------------- geometry
def pose_with_hydrogens(sdf_path, order, pose_X):
    """The prep-time molecule moved onto the pose: mapped atoms take the pose coordinates exactly, the
    hydrogens Meeko merged away are placed by MMFF with every mapped atom fixed."""
    mol = Chem.MolFromMolFile(sdf_path, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None, "could not read ligand SDF"
    if len(order) != len(pose_X):
        return None, f"pose has {len(pose_X)} atoms, mapping has {len(order)}"
    conf = mol.GetConformer()
    # rigid-body align the prep conformer onto the pose first, so the unmapped hydrogens start near where
    # they belong and MMFF only has to relax them locally
    P = np.array([list(conf.GetAtomPosition(i)) for i in order])
    cp, cq = P.mean(0), pose_X.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (pose_X - cq))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    X0 = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    X0 = (X0 - cp) @ R + cq
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, X0[i].tolist())
    for k, i in enumerate(order):
        conf.SetAtomPosition(int(i), pose_X[k].tolist())
    free = [i for i in range(mol.GetNumAtoms()) if i not in set(int(x) for x in order)]
    if free:
        props = AllChem.MMFFGetMoleculeProperties(mol)
        ff = AllChem.MMFFGetMoleculeForceField(mol, props) if props else AllChem.UFFGetMoleculeForceField(mol)
        if ff is not None:
            for i in order:
                ff.AddFixedPoint(int(i))
            ff.Minimize(maxIts=400)
    X = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    err = float(np.abs(X[order] - pose_X).max())
    return (mol, X, err, len(free)), None


def residue_cutout(rec_mol, res_of_atom, pose_points, cut_radius):
    """Whole residues within cut_radius of any pose atom, with broken bonds capped by hydrogen.

    Returns elements, coordinates, and how close the nearest cap is to the ligand: a cap sitting on top of the
    ligand would be scoring an artefact of the cut rather than the complex.
    """
    X = rec_mol.GetConformer().GetPositions()
    d = np.linalg.norm(X[:, None, :] - pose_points[None, :, :], axis=2).min(1)
    near = {res_of_atom[i] for i in np.where(d <= cut_radius)[0] if i < len(res_of_atom)}
    keep = [i for i in range(rec_mol.GetNumAtoms()) if i < len(res_of_atom) and res_of_atom[i] in near]
    keep_set = set(keep)
    el = [rec_mol.GetAtomWithIdx(i).GetSymbol() for i in keep]
    P = [X[i] for i in keep]
    caps = []
    for i in keep:
        for nb in rec_mol.GetAtomWithIdx(i).GetNeighbors():
            j = nb.GetIdx()
            if j not in keep_set:
                v = X[j] - X[i]
                n = np.linalg.norm(v)
                if n > 1e-6:
                    caps.append(X[i] + 1.09 * v / n)
    el += ["H"] * len(caps)
    P += caps
    cap_d = (float(np.linalg.norm(np.array(caps)[:, None, :] - pose_points[None, :, :], axis=2).min())
             if caps else float("inf"))
    return el, np.array(P), {"n_residues": len(near), "n_atoms": len(el), "n_caps": len(caps),
                             "min_cap_to_ligand_A": round(cap_d, 2) if np.isfinite(cap_d) else None}


# ---------------------------------------------------------------------------------------------- selection
def collect_poses(args):
    """Pose records to rescore: the best pose per (csp, molecule, enantiomer, snapshot, site, seed) block, so
    the block structure the reliability estimate needs survives rescoring."""
    lig = pd.read_csv(os.path.join(args.pilot, "ligands.csv"))
    if "pdbqt_atom_order" not in lig.columns:
        sys.exit("ligands.csv has no pdbqt_atom_order column: re-run prep_ligands.py (it writes the mapping "
                 "and the per-ligand SDF that this script needs to put the hydrogens back)")
    lig = lig.set_index("ligand_id")
    flat = sorted(glob.glob(os.path.join(args.dock, "poses", "*", "*", "*", "*", "*_out.pdbqt")))
    sited = sorted(glob.glob(os.path.join(args.dock, "poses", "*", "*", "*", "*", "*", "*_out.pdbqt")))
    files = [(p, False) for p in flat] + [(p, True) for p in sited]
    rows = []
    for p, has_site in files:
        parts = p.split(os.sep)
        off = 1 if has_site else 0
        csp, snap = parts[-5 - off], parts[-4 - off]
        site = parts[-4] if has_site else "all"
        variant, seed = parts[-3], int(parts[-2].replace("seed", ""))
        if variant != "real":
            continue
        lid = os.path.basename(p).replace("_out.pdbqt", "")
        if lid not in lig.index:
            continue
        poses = read_pose_pdbqt(p)
        for mode, score, X, el, ph in poses[: args.top_poses]:
            rows.append({"csp": csp, "snapshot": snap, "site": site, "seed_index": seed, "ligand_id": lid,
                         "molecule_id": lid.split("_")[0], "enantiomer": lid.split("_")[1],
                         "conformer": int(lid.split("_c")[-1]), "mode": mode, "vina_score": score,
                         "pose_file": p, "n_pose_atoms": len(X)})
    if not rows:
        sys.exit(f"no real-variant poses under {args.dock}/poses")
    df = pd.DataFrame(rows)
    block = ["csp", "molecule_id", "enantiomer", "snapshot", "site", "seed_index"]
    df = df.sort_values("vina_score").groupby(block, as_index=False).head(args.per_block)
    if args.n_molecules:
        keep = sorted(df["molecule_id"].unique())[: args.n_molecules]
        df = df[df["molecule_id"].isin(keep)]
    # a molecule is only useful if both enantiomers survived, since the quantity of interest is the difference
    both = df.groupby(["csp", "molecule_id"])["enantiomer"].nunique()
    ok = both[both == 2].index
    dropped = len(set(zip(df["csp"], df["molecule_id"]))) - len(ok)
    df = df[pd.MultiIndex.from_arrays([df["csp"], df["molecule_id"]]).isin(ok)]
    return df.reset_index(drop=True), lig, dropped


def work_block(payload):
    """One (csp, snapshot, site, molecule) block: build the shared cutout, then every pose in it."""
    key, poses, cfg = payload
    csp, snap, site, mid = key
    out = []
    rec_mol = Chem.MolFromMolFile(cfg["sdf_of"][(csp, snap)], removeHs=False)
    if rec_mol is None:
        return [{**p, "error": "could not read snapshot SDF"} for p in poses]
    res_of_atom = cfg["res_of"][csp]
    built, pts = [], []
    for p in poses:
        pose = read_pose_pdbqt(p["pose_file"])
        rec = next((x for x in pose if x[0] == p["mode"]), None)
        if rec is None:
            out.append({**p, "error": "pose mode missing on re-read"})
            continue
        order = [int(i) for i in cfg["order_of"][p["ligand_id"]].split()]
        res, err = pose_with_hydrogens(cfg["sdf_of_lig"][p["ligand_id"]], order, rec[2])
        if err:
            out.append({**p, "error": err})
            continue
        mol, X, map_err, n_free = res
        built.append(({**p, "_order": order}, mol, X, map_err, n_free))
        pts.append(X)
    if not built:
        return out
    el_r, X_r, cut = residue_cutout(rec_mol, res_of_atom, np.vstack(pts), cfg["cut_radius"])
    if cfg["dry_run"]:
        return out + [{**p, "cutout_atoms": cut["n_atoms"], "cutout_residues": cut["n_residues"],
                       "n_total_atoms": cut["n_atoms"] + mol.GetNumAtoms()} for p, mol, _, _, _ in built]
    e_rec, err_rec = xtb_energy(el_r, X_r, 0, cfg)
    for p, mol, X, map_err, n_free in built:
        # The clash test looks only at the atoms the docking engine actually placed. The non-polar hydrogens
        # were merged away by Meeko and put back here by MMFF, which sees the ligand but not the receptor, so
        # a rebuilt hydrogen can point into the polymer through no fault of the pose. Those are what the
        # constrained relaxation is for, so they are reported, not used to reject.
        mapped = sorted(set(int(i) for i in p["_order"]))
        row = {**p, **{f"cutout_{k}": v for k, v in cut.items()},
               "pose_mapping_error_A": round(map_err, 4), "n_hydrogens_rebuilt": n_free,
               "min_contact_docked_A": round(min_contact(X_r, X[mapped]), 2),
               "min_contact_all_A": round(min_contact(X_r, X), 2)}
        row.pop("_order", None)
        if err_rec:
            out.append({**row, "error": "receptor: " + err_rec})
            continue
        # a hard clash is not a pose. An energy function answers it with hundreds of kcal/mol, which would
        # swamp the 0.1-1 kcal/mol effect being measured, so such poses are reported, not scored.
        if row["min_contact_docked_A"] < cfg["min_contact"]:
            out.append({**row, "error": f"clash: closest docked contact {row['min_contact_docked_A']} A"})
            continue
        el_l = [a.GetSymbol() for a in mol.GetAtoms()]
        chg = Chem.GetFormalCharge(mol)
        Xl = X
        if cfg["relax"]:
            relax_cfg = dict(cfg, method=cfg["relax_method"])
            # relax the ligand inside the frozen cutout before scoring: a docked pose is built by a smooth
            # pairwise function and routinely has contacts a tenth of an angstrom too short, which a real
            # potential turns into tens of kcal/mol of noise. Without this step rescoring adds variance.
            e_cpx, Xo, err_c = xtb_run(el_r + el_l, np.vstack([X_r, X]), chg, relax_cfg,
                                       extra=["--opt", cfg["opt_level"]], n_fixed=len(el_r),
                                       timeout=cfg["opt_timeout"])
            if err_c or Xo is None:
                out.append({**row, "error": "complex opt: " + (err_c or "no xtbopt.xyz written")})
                continue
            Xl = Xo[len(el_r):]
            if cfg["relax_method"] != cfg["method"]:
                # relaxed cheaply, scored properly: a GFN2 optimisation of a 400-atom complex is hours per
                # pose, while a GFN2 single point on a GFN-FF-relaxed geometry is seconds
                e_cpx, _, err_c = xtb_run(el_r + el_l, np.vstack([X_r, Xl]), chg, cfg)
                if err_c:
                    out.append({**row, "error": "complex sp: " + err_c})
                    continue
            row["ligand_shift_A"] = round(float(np.linalg.norm(Xl - X, axis=1).max()), 3)
            row["min_contact_after_A"] = round(min_contact(X_r, Xl), 2)
            row["clash_fixed_by_relaxation"] = bool(row["min_contact_all_A"] < 2.0 <= row["min_contact_after_A"])
            row["receptor_moved_A"] = round(float(np.abs(Xo[:len(el_r)] - X_r).max()), 4)
        else:
            e_cpx, err_c = xtb_energy(el_r + el_l, np.vstack([X_r, X]), chg, cfg)
            if err_c:
                out.append({**row, "error": "complex: " + err_c})
                continue
        e_lig, err_l = xtb_energy(el_l, Xl, chg, cfg)
        if err_l:
            out.append({**row, "error": "ligand: " + err_l})
            continue
        e_int = e_cpx - e_rec - e_lig
        # a relaxation can fail to escape a clash, and then E_int is a report on the geometry rather than on
        # the complex. Both guards below keep such rows out of the summary while leaving them in the CSV.
        bad = ""
        if cfg["relax"] and row.get("min_contact_after_A", 9.9) < cfg["min_contact_after"]:
            bad = f"clash after relaxation: {row.get('min_contact_after_A')} A"
        elif not (SANE_EINT[0] <= e_int <= SANE_EINT[1]):
            bad = f"E_int {e_int:.0f} kcal/mol outside {SANE_EINT}"
        out.append({**row, "e_complex": e_cpx, "e_receptor": e_rec, "e_ligand": e_lig,
                    "e_int": e_int, "ligand_charge": chg, "error": bad})
    return out


# ---------------------------------------------------------------------------------------------- aggregate
def boltz(scores, weights=None):
    s = np.asarray(scores, float)
    w = np.ones(len(s)) / len(s) if weights is None else np.asarray(weights, float) / np.sum(weights)
    s0 = s.min()                                   # shift for numerical stability
    return float(s0 - KT * np.log((w * np.exp(-(s - s0) / KT)).sum()))


def summarize(df, pilot_path, out):
    good = df[df["error"].fillna("") == ""].copy()
    if not len(good):
        return None
    best = good.sort_values("e_int").groupby(
        ["csp", "molecule_id", "enantiomer", "snapshot", "site", "seed_index"], as_index=False).first()
    agg = best.groupby(["csp", "molecule_id", "enantiomer"]).apply(
        lambda g: pd.Series({"dg_min": g["e_int"].min(), "dg_boltz": boltz(g["e_int"]), "n_runs": len(g)}),
        include_groups=False).reset_index()
    wide = agg.pivot_table(index=["csp", "molecule_id"], columns="enantiomer",
                           values=["dg_min", "dg_boltz", "n_runs"]).reset_index()
    wide.columns = ["_".join(c).rstrip("_") for c in wide.columns]
    for m in ("dg_min", "dg_boltz"):
        if f"{m}_A" in wide and f"{m}_B" in wide:
            wide[f"ddg_{m}"] = wide[f"{m}_B"] - wide[f"{m}_A"]
            wide[f"abs_ddg_{m}"] = wide[f"ddg_{m}"].abs()
    # spread over blocks, the same role ddg_boot_sd plays in the docking summary
    sd = []
    for (csp, mid), g in best.groupby(["csp", "molecule_id"]):
        blocks = sorted(set(zip(g["snapshot"], g["seed_index"])))
        vals = []
        for s, k in blocks:
            sub = g[(g["snapshot"] == s) & (g["seed_index"] == k)]
            a, b = sub[sub["enantiomer"] == "A"], sub[sub["enantiomer"] == "B"]
            if len(a) and len(b):
                vals.append(b["e_int"].min() - a["e_int"].min())
        sd.append({"csp": csp, "molecule_id": mid, "n_blocks": len(blocks),
                   "ddg_boot_sd": float(np.std(vals)) if len(vals) > 1 else np.nan})
    wide = wide.merge(pd.DataFrame(sd), on=["csp", "molecule_id"], how="left")
    if os.path.exists(pilot_path):
        pilot = pd.read_csv(pilot_path)
        tcol = next((c for c in pilot.columns if c.endswith("_observed")), None)
        keep = ["molecule_id", "CSP_core", tcol, "baseline_pred", "abs_err_baseline", "max_tc_same_csp",
                "stereo_kind", "is_atropisomer", "alpha_q", "tc_bin", "n_conditions",
                "log_alpha_sd_across_conditions"]
        pilot = pilot[[c for c in keep if c and c in pilot.columns]].rename(columns={"CSP_core": "csp"})
        wide = wide.merge(pilot, on=["csp", "molecule_id"], how="left")
        if tcol and "baseline_pred" in wide:
            wide["baseline_residual"] = wide[tcol] - wide["baseline_pred"]
    wide.to_csv(os.path.join(out, "molecule_summary_xtb.csv"), index=False)
    return wide


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dock", default="dock")
    ap.add_argument("--pilot", default="pilot")
    ap.add_argument("--receptors", default="receptors_dock")
    ap.add_argument("--out", default="rescore")
    ap.add_argument("--method", default="gfnff", choices=["gfnff", "gfn2"],
                    help="gfnff is seconds per structure and carries dispersion and directional H-bonding; "
                         "gfn2 adds real electronics at roughly 10-50x the cost. Sweep with gfnff, confirm on "
                         "a subset with gfn2.")
    ap.add_argument("--solvent", default="hexane",
                    help="ALPB implicit solvent, the closest stand-in for a normal-phase eluent. Use '' for gas "
                         "phase. IPA is not in the ALPB set; methanol or octanol are the nearest polar modifiers.")
    ap.add_argument("--cut-radius", type=float, default=6.0, help="A around the poses; whole residues are kept")
    ap.add_argument("--relax-method", default=None, choices=["gfnff", "gfn2"],
                    help="method for the constrained relaxation. Defaults to --method, except that gfn2 "
                         "relaxes with gfnff and then takes the gfn2 single point: a gfn2 optimisation of a "
                         "400-atom complex is hours per pose, the single point on a relaxed geometry is seconds.")
    ap.add_argument("--no-relax", action="store_true",
                    help="score the docked geometry as it stands. Not advised: a Vina pose is built by a smooth "
                         "pairwise function and its contacts are routinely a little too short, which a real "
                         "potential answers with tens of kcal/mol, so single-point rescoring adds noise instead "
                         "of removing it. Use this only to measure that effect.")
    ap.add_argument("--opt-level", default="loose", choices=["crude", "sloppy", "loose", "normal", "tight"],
                    help="xtb --opt level for the constrained relaxation")
    ap.add_argument("--opt-timeout", type=int, default=3600, help="seconds per constrained relaxation")
    ap.add_argument("--min-contact-after", type=float, default=1.8,
                    help="A: after the constrained relaxation, a pose still closer than this is excluded from "
                         "the summary, because its energy reports on the stuck geometry")
    ap.add_argument("--min-contact", type=float, default=1.6,
                    help="A: poses whose closest ligand-receptor contact is shorter than this are reported as "
                         "clashes rather than scored")
    ap.add_argument("--per-block", type=int, default=1,
                    help="poses rescored per (snapshot, site, seed) block and enantiomer. 1 keeps the block "
                         "structure for the reliability estimate at the lowest cost.")
    ap.add_argument("--top-poses", type=int, default=3, help="poses read per docking before block selection")
    ap.add_argument("--n-molecules", type=int, default=None, help="first N molecules only, for a cost probe")
    ap.add_argument("--accuracy", type=float, default=1.0, help="xtb --acc; raise for speed, lower for care")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per single point")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--xtb", default=None, help="path to the xtb binary (default: found on PATH)")
    ap.add_argument("--dry-run", action="store_true", help="count the work and size the structures, run nothing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    exe = args.xtb or shutil.which("xtb")
    if not exe and not args.dry_run:
        sys.exit("xtb not found. conda install -c conda-forge xtb   (or pass --xtb /path/to/xtb)")

    df, lig, dropped = collect_poses(args)
    print(f"{len(df):,} poses selected from {df['molecule_id'].nunique()} molecules x {df['csp'].nunique()} CSP"
          f"{'s' if df['csp'].nunique() != 1 else ''}"
          + (f"; {dropped} molecule x CSP pairs dropped for missing an enantiomer" if dropped else ""))

    res_of, sdf_of = {}, {}
    for csp_dir in sorted(glob.glob(os.path.join(args.receptors, "*"))):
        csp = os.path.basename(csp_dir)
        bpath = os.path.join(csp_dir, "boxes.json")
        if not os.path.exists(bpath):
            continue
        boxes = json.load(open(bpath))
        for snap, b in boxes.items():
            sdf_of[(csp, snap)] = b["sdf"]
        amap_path = os.path.join(os.path.dirname(next(iter(boxes.values()))["sdf"]), "..", "atoms.json")
        if not os.path.exists(amap_path):
            amap_path = os.path.join(csp_dir, "atoms.json")
        if os.path.exists(amap_path):
            res_of[csp] = json.load(open(amap_path))["res"]
    missing = sorted({c for c in df["csp"].unique() if c not in res_of})
    if missing:
        sys.exit(f"no atoms.json for CSP {missing}: it carries the residue index per atom that the cutout "
                 f"needs. Copy it from the md_receptor output dir into {args.receptors}/<CSP>/atoms.json")

    cfg = {"method": args.method, "solvent": args.solvent, "exe": exe, "accuracy": args.accuracy,
           "timeout": args.timeout, "cut_radius": args.cut_radius, "dry_run": args.dry_run,
           "relax": not args.no_relax, "opt_level": args.opt_level, "opt_timeout": args.opt_timeout,
           "min_contact": args.min_contact, "min_contact_after": args.min_contact_after,
           "relax_method": args.relax_method or ("gfnff" if args.method == "gfn2" else args.method),
           "res_of": res_of, "sdf_of": sdf_of,
           "order_of": lig["pdbqt_atom_order"].to_dict(),
           "sdf_of_lig": lig["sdf_path"].to_dict()}
    if lig["sdf_path"].isna().any():
        sys.exit("ligands.csv has empty sdf_path entries: re-run prep_ligands.py without --no-sdf")

    blocks = [((csp, snap, site, mid), g.to_dict("records"), cfg)
              for (csp, snap, site, mid), g in df.groupby(["csp", "snapshot", "site", "molecule_id"])]
    n_sp = len(df) * 2 + len(blocks)
    print(f"{len(blocks):,} blocks (one receptor cutout each), {n_sp:,} xtb single points "
          f"({len(df):,} complexes + {len(df):,} ligands + {len(blocks):,} receptors), method {args.method}, "
          f"solvent {args.solvent or 'gas phase'}, "
          + ("ligand relaxed in the frozen cutout" if not args.no_relax else "single points on the docked geometry"))

    done_path = os.path.join(args.out, "rescore_poses.csv")
    if os.path.exists(done_path) and not args.dry_run:
        prev = pd.read_csv(done_path)
        key = ["csp", "snapshot", "site", "seed_index", "ligand_id", "mode"]
        have = set(map(tuple, prev[key].values))
        before = len(blocks)
        blocks = [b for b in blocks
                  if any(tuple(p[k] for k in key) not in have for p in b[1])]
        print(f"resuming: {before - len(blocks)} of {before} blocks already done")

    t0, rows = time.time(), []
    if args.n_jobs > 1 and not args.dry_run:
        with Pool(args.n_jobs) as pool:
            for i, out in enumerate(pool.imap_unordered(work_block, blocks)):
                rows += out
                if (i + 1) % 20 == 0 or i + 1 == len(blocks):
                    rate = (i + 1) / max(time.time() - t0, 1e-9)
                    print(f"  [{i + 1}/{len(blocks)}] {rate * 3600:,.0f} blocks/h, "
                          f"{(len(blocks) - i - 1) / max(rate, 1e-9) / 3600:.1f} h left")
    else:
        for i, b in enumerate(blocks):
            rows += work_block(b)
            if not args.dry_run and ((i + 1) % 20 == 0 or i + 1 == len(blocks)):
                print(f"  [{i + 1}/{len(blocks)}]")

    res = pd.DataFrame(rows)
    if args.dry_run:
        rep = {"n_poses": len(df), "n_blocks": len(blocks), "n_single_points": n_sp, "method": args.method}
        if "n_total_atoms" in res.columns and res["n_total_atoms"].notna().any():
            a = res["n_total_atoms"].dropna()
            rep["complex_atoms"] = {"median": float(a.median()), "max": float(a.max())}
            # measured on this code: GFN-FF with constrained relaxation, ~440-atom complex, ~2 s per pose.
            # Cost grows roughly with the square of the atom count, so scale from there.
            relax_method = args.relax_method or ("gfnff" if args.method == "gfn2" else args.method)
            per = 2.0 if not args.no_relax else 0.3
            if relax_method == "gfn2":
                per *= 40.0                                    # a GFN2 optimisation, if you really ask for one
            if args.method == "gfn2":
                per += 20.0 * (a.median() / 440.0) ** 2         # the GFN2 single points on top
            per *= (a.median() / 440.0) ** 2
            rep["seconds_per_pose_estimate"] = round(per, 2)
            rep["rough_hours_1_core"] = round(len(df) * per / 3600, 2)
            rep["rough_hours_n_jobs"] = round(len(df) * per / 3600 / max(args.n_jobs, 1), 2)
            print(f"  complex size: median {a.median():.0f}, max {a.max():.0f} atoms; cutouts "
                  f"{res['cutout_residues'].median():.0f} residues typical")
            print(f"  rough cost: {rep['rough_hours_1_core']} h on one core, "
                  f"{rep['rough_hours_n_jobs']} h on {args.n_jobs} "
                  f"at ~{per:.1f} s/pose (scaled from a measured 2 s/pose for GFN-FF + relaxation on 440 "
                  f"atoms; time a --n-molecules 5 run for a real number)")
        with open(os.path.join(args.out, "rescore_xtb.json"), "w") as fh:
            json.dump(rep, fh, indent=2, default=str)
        print("--dry-run: nothing computed.")
        return

    if os.path.exists(done_path):
        res = pd.concat([pd.read_csv(done_path), res], ignore_index=True)
    res.to_csv(done_path, index=False)
    fails = res[res["error"].fillna("") != ""]
    print(f"{len(res):,} poses rescored, {len(fails)} failed -> {done_path}")
    if len(fails):
        print(f"  failure reasons: {dict(fails['error'].str.slice(0, 40).value_counts().head(5))}")
    wide = summarize(res, os.path.join(args.pilot, "pilot.csv"), args.out)
    rep = {"args": vars(args), "n_poses": len(res), "n_failed": len(fails),
           "seconds": round(time.time() - t0, 1)}
    if wide is not None and "abs_ddg_dg_boltz" in wide:
        rep["abs_ddg_median"] = float(wide["abs_ddg_dg_boltz"].median())
        print(f"  |DDG_xtb| median {wide['abs_ddg_dg_boltz'].median():.3f} kcal/mol over {len(wide)} "
              f"molecule x CSP rows -> {args.out}/molecule_summary_xtb.csv")
        if "min_contact_all_A" in res.columns and "min_contact_after_A" in res.columns:
            g = res[res["error"].fillna("") == ""]
            if len(g) and g["min_contact_after_A"].notna().any():
                print(f"  closest contact: {g['min_contact_docked_A'].median():.2f} A as docked, "
                      f"{g['min_contact_all_A'].median():.2f} A with hydrogens back, "
                      f"{g['min_contact_after_A'].median():.2f} A after relaxation; ligand moved "
                      f"{g['ligand_shift_A'].median():.2f} A (max {g['ligand_shift_A'].max():.2f}); "
                      f"receptor held to {g['receptor_moved_A'].max():.1e} A")
                if g["ligand_shift_A"].median() > 1.5:
                    print(f"  NOTE: the relaxation moves the ligand {g['ligand_shift_A'].median():.1f} A on "
                          f"average, which is re-posing rather than cleaning up: the energy no longer belongs "
                          f"to the pose the search found. Compare with --opt-level crude, and treat the "
                          f"rescored ranking as a local re-dock.")
        if "cutout_min_cap_to_ligand_A" in res.columns:
            close = res["cutout_min_cap_to_ligand_A"].dropna()
            if len(close) and (close < 4.0).mean() > 0.1:
                print(f"  WARNING: {(close < 4.0).mean():.0%} of poses have a capping hydrogen within 4 A of "
                      f"the ligand, so part of E_int is an artefact of where the cut was made. Raise "
                      f"--cut-radius and compare.")
        print(f"\nNext: python gates.py --summary {args.out}/molecule_summary_xtb.csv ... "
              f"(the same gates, on the rescored DDG)")
    with open(os.path.join(args.out, "rescore_xtb.json"), "w") as fh:
        json.dump(rep, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
