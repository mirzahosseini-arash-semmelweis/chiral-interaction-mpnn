#!/usr/bin/env python
"""
03_featurise.py  --  molecular graphs and the pseudoscalar channel.

Non-destructive: reads from --in-dir, writes to --out-dir.

Builds, once, what the model needs per unique structure:
  * a molecular graph with NO chirality in the atom features, so the backbone
    is genuinely reflection-invariant and the parity argument holds
  * the chiral centres, as (atom index, chi_hat) pairs, from script 02

Atom indices.  Script 02 perceived centres on the AddHs molecule.  RDKit's
AddHs appends hydrogens after the existing atoms and leaves heavy-atom indices
untouched, and a stereocentre is never a hydrogen, so a centre's atom_idx is
always a valid index into the heavy-atom graph built here.  The parity and
index self-tests both check this rather than trusting it.

E/Z bond stereo is kept in the bond features.  A C=C geometric isomer is not a
mirror image of its partner, so E/Z is reflection-even and safe; only
tetrahedral and axial chirality are reflection-odd, and those enter solely
through the pseudoscalar channel.

Usage
  python 03_featurise.py --in-dir ./outputs --conformers ./outputs/conformers_fix
  python 03_featurise.py --in-dir ./outputs --conformers ./outputs/conformers_fix --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

SCHEMA_VERSION = "1.1.0"

ATOMS = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I", "Se"]
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-2, -1, 0, 1, 2]
NUM_HS = [0, 1, 2, 3, 4]
HYBRID = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
          Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
          Chem.HybridizationType.SP3D2]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
         Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
BSTEREO = [Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY,
           Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE]

ATOM_DIM = len(ATOMS) + 1 + len(DEGREES) + 1 + len(CHARGES) + 1 + \
    len(NUM_HS) + 1 + len(HYBRID) + 1 + 3
BOND_DIM = len(BONDS) + 1 + 2 + len(BSTEREO) + 1

GLOBALS = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings",
           "AromaticRings", "FractionCSP3", "HeavyAtoms"]
CSP_FEATURES = ["backbone_is_amylose", "attachment_is_immobilized",
                "deriv_is_carbamate", "aryl_on_heteroatom", "n_CH3",
                "sum_sigma", "sum_pi", "sum_MR", "has_ortho_subst",
                "particle_size_um"]
ELUENT_FEATURES = ["elu_pc1", "elu_pc2", "elu_pc3", "elu_log_modifier",
                   "elu_is_pure", "elu_log_flow", "modifier_pct_imputed",
                   "flow_rate_imputed"]


def onehot(value, choices):
    v = [0.0] * (len(choices) + 1)
    try:
        v[choices.index(value)] = 1.0
    except ValueError:
        v[-1] = 1.0
    return v


def atom_features(a):
    """No chiral tag anywhere: the backbone must be reflection-invariant."""
    return (onehot(a.GetSymbol(), ATOMS)
            + onehot(a.GetTotalDegree(), DEGREES)
            + onehot(a.GetFormalCharge(), CHARGES)
            + onehot(a.GetTotalNumHs(), NUM_HS)
            + onehot(a.GetHybridization(), HYBRID)
            + [1.0 if a.GetIsAromatic() else 0.0,
               1.0 if a.IsInRing() else 0.0,
               a.GetMass() * 0.01])


def bond_features(b):
    return (onehot(b.GetBondType(), BONDS)
            + [1.0 if b.GetIsConjugated() else 0.0,
               1.0 if b.IsInRing() else 0.0]
            + onehot(b.GetStereo(), BSTEREO))


def featurise(smiles):
    """Heavy-atom graph, directed edges. Returns (X, E, src, dst, rev) or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    X = np.asarray([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    src, dst, E = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        src += [i, j]
        dst += [j, i]
        E += [f, f]
    if not E:                       # single-atom molecule: no bonds
        E = np.zeros((0, BOND_DIM), dtype=np.float32)
        src = np.zeros((0,), dtype=np.int32)
        dst = np.zeros((0,), dtype=np.int32)
        rev = np.zeros((0,), dtype=np.int32)
    else:
        E = np.asarray(E, dtype=np.float32)
        src = np.asarray(src, dtype=np.int32)
        dst = np.asarray(dst, dtype=np.int32)
        rev = np.arange(len(src), dtype=np.int32) ^ 1   # pairs are adjacent
    return X, E, src, dst, rev, n


def mirror_smiles(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(m)


def run_self_test(smis, n):
    """Two gates the whole architecture rests on.

    1. The graph is reflection-invariant: a molecule and its mirror image must
       featurise to byte-identical atom and bond tensors.  If they differ, the
       backbone can see chirality and the parity bookkeeping is void.
    2. A centre's atom_idx from the AddHs molecule indexes the heavy-atom graph.
    """
    print("=" * 72)
    print(f"SELF-TEST on {n} structures")
    print("=" * 72)
    same = diff = skipped = 0
    for smi in smis[:n]:
        mir = mirror_smiles(smi)
        if not mir or mir == smi:
            skipped += 1
            continue
        a, b = featurise(smi), featurise(mir)
        if a is None or b is None:
            skipped += 1
            continue
        if a[0].shape != b[0].shape or a[1].shape != b[1].shape:
            diff += 1
            continue
        if np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]):
            same += 1
        else:
            diff += 1
    print(f"  enantiomer pairs compared          : {same + diff}")
    print(f"    graphs byte-identical (REQUIRED) : {same}")
    print(f"    graphs differ (VIOLATION)        : {diff}")
    print(f"    skipped (achiral or unparseable) : {skipped}")

    bad_idx = 0
    checked = 0
    for smi in smis[:n]:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        nheavy = m.GetNumAtoms()
        mh = Chem.AddHs(m)
        for i in range(nheavy):
            if mh.GetAtomWithIdx(i).GetSymbol() != m.GetAtomWithIdx(i).GetSymbol():
                bad_idx += 1
                break
        checked += 1
    print(f"  AddHs index alignment checked on   : {checked}")
    print(f"    heavy-atom indices preserved     : {checked - bad_idx}")
    print(f"    misaligned (VIOLATION)           : {bad_idx}")
    ok = diff == 0 and bad_idx == 0 and same > 0
    print(f"\nVERDICT: {'PASS' if ok else 'FAIL -- INVESTIGATE'}")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default="./outputs")
    p.add_argument("--conformers", default="./outputs/conformers_fix")
    p.add_argument("--out-dir", default="./outputs/features")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--self-test-n", type=int, default=400)
    args = p.parse_args()

    in_dir = Path(args.in_dir).resolve()
    conf_dir = Path(args.conformers).resolve()
    out_dir = Path(args.out_dir).resolve()
    ds_path = in_dir / "dataset_clean.parquet"
    if not ds_path.exists():
        print(f"ERROR: {ds_path} not found -- run script 01 first", file=sys.stderr)
        return 2

    cols = ["combined_record_uid", "SMILES_canonical", "set_F", "set_R", "set_C",
            "has_assigned_stereo", "y", "z"] + GLOBALS
    ds = pd.read_parquet(ds_path, columns=cols)
    smis = ds.SMILES_canonical.drop_duplicates().tolist()

    if args.self_test:
        return run_self_test(smis, args.self_test_n)

    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print(f"03_featurise  schema {SCHEMA_VERSION}")
    print(f"rows {len(ds):,}   unique structures {len(smis):,}")
    print(f"atom dim {ATOM_DIM}   bond dim {BOND_DIM}   globals {len(GLOBALS)}")
    print("=" * 72)

    # ---- graphs ----------------------------------------------------------
    index = {s: i for i, s in enumerate(smis)}
    Xs, Es, Ss, Ds, Rs = [], [], [], [], []
    n_off, e_off = [0], [0]
    failed = []
    for i, s in enumerate(smis):
        g = featurise(s)
        if g is None:
            failed.append(s)
            g = (np.zeros((1, ATOM_DIM), np.float32),
                 np.zeros((0, BOND_DIM), np.float32),
                 np.zeros((0,), np.int32), np.zeros((0,), np.int32),
                 np.zeros((0,), np.int32), 1)
        X, E, src, dst, rev, n = g
        Xs.append(X); Es.append(E); Ss.append(src); Ds.append(dst); Rs.append(rev)
        n_off.append(n_off[-1] + n)
        e_off.append(e_off[-1] + len(src))
        if (i + 1) % 20000 == 0:
            print(f"  featurised {i+1:,} / {len(smis):,}")
    print(f"  featurised {len(smis):,}   failures {len(failed)}")

    node_x = np.concatenate(Xs) if Xs else np.zeros((0, ATOM_DIM), np.float32)
    edge_f = np.concatenate(Es) if Es else np.zeros((0, BOND_DIM), np.float32)
    edge_src = np.concatenate(Ss).astype(np.int32)
    edge_dst = np.concatenate(Ds).astype(np.int32)
    edge_rev = np.concatenate(Rs).astype(np.int32)
    n_off = np.asarray(n_off, dtype=np.int64)
    e_off = np.asarray(e_off, dtype=np.int64)
    print(f"  nodes {len(node_x):,}   directed edges {len(edge_src):,}")

    # ---- chiral channel ---------------------------------------------------
    cpath = conf_dir / "chiral_centers.parquet"
    if not cpath.exists():
        print(f"ERROR: {cpath} not found -- run script 02 first", file=sys.stderr)
        return 2
    centres = pd.read_parquet(cpath)
    struct = pd.read_csv(in_dir / "setC_structures.csv",
                         usecols=["structure_id", "SMILES_canonical"])
    centres = centres.merge(struct, on="structure_id", how="left")

    # Sign instability means different things for the two kinds of centre.
    # For a point centre ETKDG enforces the assigned configuration, so a flip
    # is pathological -- a pyramidal N, P or S inverting under MMFF -- and the
    # centre is masked.  For an axis it is the normal state of affairs: the two
    # wells ARE the two atropisomers, the corpus records neither, so sampling
    # visits both.  Script 02 already resolves that into the dominant well's
    # sign with a clean magnitude, so masking here would delete the entire
    # atropisomer channel.
    is_point = centres.center_type.eq("point")
    flip = centres.sign_flips_across_confs.fillna(False).astype(bool)
    n_flip_point = int((is_point & flip).sum())
    n_flip_axial = int((~is_point & flip).sum())
    centres["chi_used"] = centres.chi_hat.astype(float)
    centres.loc[is_point & flip, "chi_used"] = 0.0
    print(f"\n  centres {len(centres):,}  "
          f"({int(is_point.sum()):,} point, {int((~is_point).sum()):,} axial)")
    print(f"  point centres masked for sign instability: {n_flip_point}")
    print(f"  axial centres flagged unstable but KEPT  : {n_flip_axial}  "
          f"(two wells = the two atropisomers; resolved in script 02)")
    ax_used = centres.loc[~is_point, "chi_used"].abs()
    if len(ax_used):
        print(f"  axial |chi| in use: median {ax_used.median():.4f}  "
              f"zero {int((ax_used == 0).sum()):,}")
    n_flip = n_flip_point

    centres["struct_row"] = centres.SMILES_canonical.map(index)
    unmapped = int(centres.struct_row.isna().sum())
    if unmapped:
        print(f"  WARNING: {unmapped:,} centres whose structure is not in the "
              f"cleaned dataset -- dropped")
        centres = centres[centres.struct_row.notna()]
    centres["struct_row"] = centres.struct_row.astype(int)

    nat = pd.Series(np.diff(n_off), index=range(len(smis)))
    oob = centres.atom_idx.to_numpy() >= nat.reindex(centres.struct_row).to_numpy()
    print(f"  centre atom indices outside the heavy-atom graph: {int(oob.sum()):,}"
          f"  (must be 0 -- AddHs appends hydrogens after heavy atoms)")
    if int(oob.sum()):
        centres = centres[~oob]

    centres = centres.sort_values(["struct_row", "center_rank"])
    c_counts = centres.groupby("struct_row").size().reindex(
        range(len(smis)), fill_value=0).to_numpy()
    c_off = np.concatenate([[0], np.cumsum(c_counts)]).astype(np.int64)
    c_atom = centres.atom_idx.to_numpy().astype(np.int32)
    c_chi = centres.chi_used.to_numpy().astype(np.float32)
    c_is_axial = centres.center_type.eq("axial").to_numpy().astype(np.int8)
    print(f"  structures with at least one centre: "
          f"{int((c_counts > 0).sum()):,} of {len(smis):,}")

    # ---- per-structure globals -------------------------------------------
    gl = (ds.drop_duplicates("SMILES_canonical")
            .set_index("SMILES_canonical")[GLOBALS]
            .reindex(smis))
    gmu = gl.mean().to_numpy(dtype=np.float64)
    gsd = gl.std().replace(0, 1.0).to_numpy(dtype=np.float64)
    g_z = ((gl.to_numpy(dtype=np.float64) - gmu) / gsd).astype(np.float32)
    g_z = np.nan_to_num(g_z, nan=0.0)

    np.savez_compressed(
        out_dir / "graphs.npz",
        node_x=node_x, edge_f=edge_f, edge_src=edge_src, edge_dst=edge_dst,
        edge_rev=edge_rev, node_offset=n_off, edge_offset=e_off,
        globals_z=g_z, centre_offset=c_off, centre_atom=c_atom,
        centre_chi=c_chi, centre_is_axial=c_is_axial,
        atom_dim=np.int64(ATOM_DIM), bond_dim=np.int64(BOND_DIM))
    pd.DataFrame({"struct_row": range(len(smis)), "SMILES_canonical": smis}) \
        .to_csv(out_dir / "structure_index.csv", index=False, lineterminator="\n")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "rdkit": Chem.rdBase.rdkitVersion,
        "config": vars(args),
        "atom_dim": ATOM_DIM, "bond_dim": BOND_DIM,
        "globals": GLOBALS, "csp_features": CSP_FEATURES,
        "eluent_features": ELUENT_FEATURES,
        "globals_mean": gmu.tolist(), "globals_sd": gsd.tolist(),
        "counts": {
            "rows": int(len(ds)), "structures": int(len(smis)),
            "featurise_failures": len(failed),
            "nodes": int(len(node_x)), "directed_edges": int(len(edge_src)),
            "centres": int(len(centres)),
            "centres_point": int(centres.center_type.eq("point").sum()),
            "centres_axial": int(centres.center_type.eq("axial").sum()),
            "centres_masked_sign_unstable_point": n_flip_point,
            "centres_axial_flagged_unstable_kept": n_flip_axial,
            "structures_with_centre": int((c_counts > 0).sum()),
        },
    }
    (out_dir / "features_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="\n")
    print(f"\nwrote {out_dir/'graphs.npz'}")
    print(f"wrote {out_dir/'structure_index.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
