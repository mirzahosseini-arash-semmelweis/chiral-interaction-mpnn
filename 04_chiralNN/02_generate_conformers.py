#!/usr/bin/env python
"""
02_generate_conformers.py  --  conformers and signed volumes for Set C.

Reads  setC_structures.csv  (written by script 01) and produces, per structure,
the pseudoscalar inputs the chiral channel needs.

Two tiers, as specified:
  * point-chiral only      ETKDGv3 + MMFF94, N conformers, Boltzmann-weighted
  * atropisomer-flagged    the same, optionally refined with GFN2-xTB

Signed volumes
  point centre c, neighbours r1..r4 ordered by canonical rank
      chi = (r1-r4) . [(r2-r4) x (r3-r4)]            -> sign is used
  biaryl axis a-b, ring neighbours a1,a2 of a and b1,b2 of b
      chi = (a1-a2) . [(b1-b2) x (b-a)]  / (|..||..||..|)   -> value in [-1,1]
  Both are triple products, so both change sign under reflection.  That is the
  only property the parity argument needs.

IMPORTANT -- axial signs are NOT determinate in this corpus.
  n_rdkit_annotated_atrop_axes is 0 for every row, i.e. no SMILES carries an
  axial configuration.  The sign of an axial chi therefore comes from whichever
  well the embedding happened to fall into, not from the data.  For a molecule
  whose only stereo element is that axis the arbitrary sign is harmless, because
  flipping it flips p globally and the quadratic form vv^T is unchanged.  For a
  molecule that also has assigned point centres the RELATIVE sign matters and an
  arbitrary axial sign corrupts it.  Default policy is therefore `mask`.

Usage
  python 02_generate_conformers.py --in-dir ./outputs --out-dir ./outputs/conformers
  python 02_generate_conformers.py --in-dir ./outputs --limit 200 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

SCHEMA_VERSION = "1.2.0"
KCAL_RT_298 = 0.5925  # kcal/mol


# ---------------------------------------------------------------- geometry --
def triple_product(p1, p2, p3, p4):
    """Signed volume of the tetrahedron (p1,p2,p3) about p4."""
    a, b, c = p1 - p4, p2 - p4, p3 - p4
    return float(np.dot(a, np.cross(b, c)))


def point_chi(pos, centre, nbrs):
    """Signed volume for a tetrahedral OR pyramidal stereocentre.

    Four substituents (ordinary carbon): the volume about the lowest-ranked one.
    Three substituents with a lone pair (P(III) phosphines, sulfoxides,
    sulfoximines, aziridine N): the volume about the stereocentre itself, which
    measures pyramidal handedness.  Both are triple products and so both change
    sign under reflection, which is the only property the parity argument uses.
    """
    if len(nbrs) >= 4:
        n1, n2, n3, n4 = nbrs[0], nbrs[1], nbrs[2], nbrs[3]
        return triple_product(pos[n1], pos[n2], pos[n3], pos[n4])
    n1, n2, n3 = nbrs[0], nbrs[1], nbrs[2]
    return triple_product(pos[n1], pos[n2], pos[n3], pos[centre])


def axial_chi(pos, a, b, a1, a2, b1, b2):
    """Normalised handedness of a biaryl axis; |chi| ~ sin(dihedral)."""
    u = pos[a1] - pos[a2]
    v = pos[b1] - pos[b2]
    w = pos[b] - pos[a]
    nu, nv, nw = np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(w)
    if min(nu, nv, nw) < 1e-6:
        return 0.0
    return float(np.dot(u, np.cross(v, w)) / (nu * nv * nw))


# ------------------------------------------------------------ centre finding --
def canonical_ranks(mol):
    return list(Chem.CanonicalRankAtoms(mol, breakTies=True,
                                        includeChirality=False))


def find_point_centres(mol, ranks):
    """Assigned tetrahedral centres only.  Neighbours ordered by canonical rank
    so the sign is reproducible across runs and across the mirrored partner."""
    out = []
    found = Chem.FindMolChiralCenters(mol, includeUnassigned=False,
                                      useLegacyImplementation=False)
    for idx, label in found:
        atom = mol.GetAtomWithIdx(idx)
        nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
        if len(nbrs) not in (3, 4):
            continue          # hypervalent or malformed; recorded as skipped
        nbrs = sorted(nbrs, key=lambda i: ranks[i])
        out.append({"center_type": "point", "atom_idx": int(idx),
                    "cip": str(label), "element": atom.GetSymbol(),
                    "coordination": len(nbrs),
                    "nbrs": [int(i) for i in nbrs]})
    return out


def find_biaryl_axes(mol, ranks, max_axes):
    """Candidate atropisomeric axes, scored by ortho crowding.

    Only called for structures the dataset flagged, so this decides WHERE the
    axis is, never WHETHER the molecule has one.  RDKit's own atropisomer
    perception finds nothing in this corpus and is deliberately not used.
    """
    ri = mol.GetRingInfo()
    cands = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if not (a.GetIsAromatic() and b.GetIsAromatic()):
            continue
        ai, bi = a.GetIdx(), b.GetIdx()
        a_ring = [n.GetIdx() for n in a.GetNeighbors()
                  if n.GetIdx() != bi and ri.NumAtomRings(n.GetIdx())]
        b_ring = [n.GetIdx() for n in b.GetNeighbors()
                  if n.GetIdx() != ai and ri.NumAtomRings(n.GetIdx())]
        if len(a_ring) < 2 or len(b_ring) < 2:
            continue
        ortho = 0
        for ring_atoms, far in ((a_ring, bi), (b_ring, ai)):
            for o in ring_atoms:
                for n in mol.GetAtomWithIdx(o).GetNeighbors():
                    if n.GetAtomicNum() > 1 and n.GetIdx() not in (ai, bi):
                        ortho += 1
        a_ring = sorted(a_ring, key=lambda i: ranks[i])[:2]
        b_ring = sorted(b_ring, key=lambda i: ranks[i])[:2]
        cands.append((ortho, -min(ranks[ai], ranks[bi]),
                      {"center_type": "axial", "atom_idx": int(ai),
                       "cip": "", "element": "axis", "coordination": 2,
                       "nbrs": [int(ai), int(bi),
                                int(a_ring[0]), int(a_ring[1]),
                                int(b_ring[0]), int(b_ring[1])]}))
    cands.sort(key=lambda t: (-t[0], t[1]))
    return [c[2] for c in cands[:max(1, int(max_axes))]]


# ----------------------------------------------------------------- xtb tier --
def xtb_optimise(mol, conf_id, xtb_cmd, charge=0, timeout=300):
    """Optimise one conformer with GFN2-xTB. Returns (ok, energy_kcal)."""
    with tempfile.TemporaryDirectory() as td:
        xyz = Path(td) / "in.xyz"
        Chem.MolToXYZFile(mol, str(xyz), confId=conf_id)
        try:
            r = subprocess.run(
                [xtb_cmd, "in.xyz", "--opt", "tight", "--gfn", "2",
                 "--chrg", str(charge), "--silent"],
                cwd=td, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return False, None
        if r.returncode != 0:
            return False, None
        out = Path(td) / "xtbopt.xyz"
        if not out.exists():
            return False, None
        lines = out.read_text().splitlines()
        try:
            n = int(lines[0].split()[0])
        except (ValueError, IndexError):
            return False, None
        energy = None
        for tok in lines[1].split():
            try:
                energy = float(tok) * 627.5094740631
                break
            except ValueError:
                continue
        conf = mol.GetConformer(conf_id)
        for i in range(n):
            parts = lines[2 + i].split()
            conf.SetAtomPosition(i, Point3D(float(parts[1]), float(parts[2]),
                                            float(parts[3])))
        return True, energy


# --------------------------------------------------------------- one record --
def process_structure(rec, cfg):
    sid = rec["structure_id"]
    res = {"structure_id": sid, "status": "ok", "message": "",
           "n_confs": 0, "n_point": 0, "n_axial": 0, "used_xtb": False}
    centres_out = []
    try:
        mol = Chem.MolFromSmiles(rec["SMILES_canonical"])
        if mol is None:
            res.update(status="parse_failed")
            return res, centres_out
        mol = Chem.AddHs(mol)
        ranks = canonical_ranks(mol)

        # Perceive centres BEFORE embedding.  MMFFGetMoleculeProperties
        # kekulises the molecule in place, clearing the aromatic flags that the
        # biaryl axis test depends on; perceiving afterwards silently loses
        # about a quarter of all axes and leaves no trace in the output.
        # Atom indices are unchanged by embedding, so the indices recorded here
        # stay valid for every conformer.
        is_axial = bool(rec.get("possible_biaryl_atropisomer_flag", 0))
        centres = find_point_centres(mol, ranks)
        if is_axial:
            centres += find_biaryl_axes(
                mol, ranks, rec.get("n_candidate_biaryl_atrop_axes", 1) or 1)
        res["n_point"] = sum(1 for c in centres if c["center_type"] == "point")
        res["n_axial"] = sum(1 for c in centres if c["center_type"] == "axial")

        ps = AllChem.ETKDGv3()
        ps.randomSeed = int(cfg["seed"])
        ps.pruneRmsThresh = float(cfg["prune_rms"])
        ps.useSmallRingTorsions = True
        ps.enforceChirality = True
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=int(cfg["n_confs"]),
                                               params=ps))
        if not cids:
            ps.useRandomCoords = True
            cids = list(AllChem.EmbedMultipleConfs(
                mol, numConfs=int(cfg["n_confs"]), params=ps))
        if not cids:
            res.update(status="embed_failed")
            return res, centres_out

        energies = []
        mp = AllChem.MMFFGetMoleculeProperties(mol)
        if mp is not None:
            for cid in cids:
                ff = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
                if ff is None:
                    energies.append(np.nan)
                    continue
                ff.Minimize(maxIts=int(cfg["mmff_iters"]))
                energies.append(float(ff.CalcEnergy()))
        else:
            AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=int(cfg["mmff_iters"]))
            energies = [np.nan] * len(cids)

        if is_axial and cfg["xtb_cmd"]:
            keep = int(cfg["xtb_max_confs"])
            order = np.argsort(np.nan_to_num(energies, nan=np.inf))[:keep]
            new_e = list(energies)
            any_ok = False
            for j in order:
                ok, e = xtb_optimise(mol, cids[int(j)], cfg["xtb_cmd"])
                if ok:
                    any_ok = True
                    if e is not None:
                        new_e[int(j)] = e
            if any_ok:
                energies = new_e
                res["used_xtb"] = True

        e = np.asarray(energies, dtype=float)
        if np.all(~np.isfinite(e)):
            w = np.ones(len(cids)) / len(cids)
        else:
            e = np.where(np.isfinite(e), e, np.nanmax(e[np.isfinite(e)]))
            w = np.exp(-(e - e.min()) / KCAL_RT_298)
            w = w / w.sum()
        res["n_confs"] = len(cids)

        for k, c in enumerate(centres):
            vals = []
            for cid in cids:
                pos = mol.GetConformer(cid).GetPositions()
                if c["center_type"] == "point":
                    vals.append(point_chi(pos, c["atom_idx"], c["nbrs"]))
                else:
                    a, b, a1, a2, b1, b2 = c["nbrs"]
                    vals.append(axial_chi(pos, a, b, a1, a2, b1, b2))
            vals = np.asarray(vals, dtype=float)
            chi_mean = float(np.sum(w * vals))
            chi_absmean = float(np.sum(w * np.abs(vals)))
            if c["center_type"] == "point":
                chi_hat, determinate = float(np.sign(chi_mean)), True
            else:
                # A biaryl axis has two wells, and they ARE the two
                # atropisomers.  Nothing in this corpus records which one a row
                # is, so ETKDG samples both and a signed Boltzmann average
                # cancels between them -- the magnitude it returns is an
                # artefact of how the sampling happened to split.
                # Take the dominant well's sign with an uncontaminated
                # magnitude.  The sign is then arbitrary but CONSISTENT per
                # structure, which is exactly the global flip that the
                # quadratic form vv^T annihilates.
                dom = int(np.argmax(w))
                s = float(np.sign(vals[dom])) or 1.0
                chi_hat, determinate = float(s * chi_absmean), False
            centres_out.append({
                "structure_id": sid, "center_rank": k,
                "center_type": c["center_type"], "atom_idx": c["atom_idx"],
                "cip": c["cip"], "element": c.get("element", ""),
                "coordination": int(c.get("coordination", 0)),
                "nbrs": json.dumps(c["nbrs"]),
                "chi_mean": chi_mean, "chi_hat": chi_hat,
                "chi_abs": float(abs(chi_mean)),
                "chi_absmean": chi_absmean,
                "chi_sd_over_confs": float(np.sqrt(np.sum(w * (vals - chi_mean) ** 2))),
                "sign_determinate": bool(determinate),
                "sign_flips_across_confs": bool(
                    np.ptp(np.sign(vals[np.abs(vals) > 1e-8])) > 0
                    if np.any(np.abs(vals) > 1e-8) else False),
            })

        exp_pt = rec.get("n_assigned_tetra_centers", None)
        if exp_pt is not None and not pd.isna(exp_pt) and \
                int(exp_pt) != res["n_point"]:
            res["message"] = (f"point-centre count {res['n_point']} != dataset "
                              f"n_assigned_tetra_centers {int(exp_pt)}")
    except Exception as exc:                                   # noqa: BLE001
        res.update(status="error", message=f"{type(exc).__name__}: {exc}")
    return res, centres_out


def mirror_smiles(smi):
    """Invert every tetrahedral tag: the enantiomer of the given structure."""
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


def run_self_test(struct, cfg, n):
    """CI gate for the parity claim: chi must flip sign under mirroring.

    If this fails the symmetry argument behind the whole architecture is false,
    so it is worth failing the build over.
    """
    print("=" * 78)
    print(f"PARITY SELF-TEST on {n} structures")
    print("=" * 78)
    flip = same = other = tested = 0
    for rec in struct.head(n).to_dict("records"):
        mir = mirror_smiles(rec["SMILES_canonical"])
        if not mir or mir == rec["SMILES_canonical"]:
            continue
        a, ca = process_structure(rec, cfg)
        r2 = dict(rec)
        r2["SMILES_canonical"] = mir
        b, cb = process_structure(r2, cfg)
        if a["status"] != "ok" or b["status"] != "ok" or not ca or not cb:
            continue
        ca, cb = pd.DataFrame(ca), pd.DataFrame(cb)
        pa = ca.loc[ca.center_type == "point", "chi_hat"].to_numpy()
        pb = cb.loc[cb.center_type == "point", "chi_hat"].to_numpy()
        if len(pa) == 0 or len(pa) != len(pb):
            continue
        tested += 1
        if np.allclose(pa, -pb):
            flip += 1
        elif np.allclose(pa, pb):
            same += 1
        else:
            other += 1
    print(f"enantiomer pairs tested     : {tested}")
    print(f"  chi flips sign (REQUIRED) : {flip}")
    print(f"  chi unchanged (VIOLATION) : {same}")
    print(f"  neither                   : {other}")
    ok = tested > 0 and flip == tested
    print(f"\nVERDICT: {'PASS -- parity holds' if ok else 'FAIL -- INVESTIGATE'}")
    return 0 if ok else 1


_CFG = {}


def _init(cfg):
    global _CFG
    _CFG = cfg


def _work(rec):
    return process_structure(rec, _CFG)


# --------------------------------------------------------------------- main --
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default="./outputs")
    p.add_argument("--structures", default="setC_structures.csv")
    p.add_argument("--out-dir", default="./outputs/conformers")
    p.add_argument("--n-confs", type=int, default=10)
    p.add_argument("--prune-rms", type=float, default=0.5)
    p.add_argument("--mmff-iters", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--chunk", type=int, default=2000,
                   help="shard size; completed shards are skipped on re-run")
    p.add_argument("--limit", type=int, default=0, help="0 = all")
    p.add_argument("--xtb-cmd", default="",
                   help="e.g. xtb, or: wsl xtb. Empty disables the GFN2 tier.")
    p.add_argument("--xtb-max-confs", type=int, default=3)
    p.add_argument("--axial-sign", choices=["auto", "mask", "raw"],
                   default="auto",
                   help="auto: keep the embedded axial sign when no flagged "
                        "structure also carries an assigned point centre (then "
                        "the arbitrary sign is a global flip of p, which vv^T "
                        "annihilates), otherwise mask. mask: zero the axial "
                        "contribution and keep |chi| as an even feature. "
                        "raw: always keep the sign.")
    p.add_argument("--self-test", type=int, default=0, metavar="N",
                   help="run the parity CI gate on N structures and exit "
                        "non-zero if it fails")
    p.add_argument("--only-flagged", action="store_true",
                   help="process only atropisomer-flagged structures; use with "
                        "--merge-with to repair a run made before the "
                        "perceive-before-embedding fix without redoing it all")
    p.add_argument("--merge-with", default="",
                   help="directory of a previous run. Its rows for structures "
                        "NOT processed now are carried forward; rows for the "
                        "ones processed now are replaced.")
    args = p.parse_args()

    in_dir, out_dir = Path(args.in_dir).resolve(), Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src = in_dir / args.structures
    if not src.exists():
        print(f"ERROR: {src} not found -- run script 01 first", file=sys.stderr)
        return 2

    struct = pd.read_csv(src)

    if args.self_test:
        return run_self_test(struct, {
            "n_confs": max(4, args.n_confs // 2), "prune_rms": args.prune_rms,
            "mmff_iters": args.mmff_iters, "seed": args.seed,
            "xtb_cmd": "", "xtb_max_confs": args.xtb_max_confs},
            args.self_test)

    if args.only_flagged:
        before = len(struct)
        struct = struct[struct.possible_biaryl_atropisomer_flag.fillna(0)
                        .astype(bool)].copy()
        print(f"--only-flagged: {len(struct):,} of {before:,} structures")
    if args.limit:
        struct = struct.head(args.limit).copy()
    n_axial_flagged = int(struct.possible_biaryl_atropisomer_flag.astype(bool).sum())
    both = int(((struct.possible_biaryl_atropisomer_flag.astype(bool)) &
                (struct.n_assigned_tetra_centers.fillna(0) > 0)).sum())

    print("=" * 78)
    print(f"02_generate_conformers  schema {SCHEMA_VERSION}")
    print(f"structures {len(struct):,}   atropisomer-flagged {n_axial_flagged:,}")
    print(f"  of those, also carrying assigned point centres: {both:,}")
    axial_policy = args.axial_sign
    if axial_policy == "auto":
        axial_policy = "raw" if both == 0 else "mask"
    if both == 0:
        print("  -> no overlap, so for every flagged structure the axis is the"
              "\n     only stereo element. Its arbitrary sign is then a GLOBAL"
              "\n     flip of p, which the quadratic form vv^T annihilates, so"
              "\n     the sign can be kept without corrupting anything.")
    else:
        print("  -> for these the RELATIVE sign between the axis and the point"
              "\n     centres is arbitrary, because no axial configuration is"
              "\n     recorded anywhere in the corpus, so it must be masked.")
    print(f"  axial-sign policy: {args.axial_sign} -> {axial_policy}")
    print(f"xtb tier: {args.xtb_cmd or 'disabled (MMFF only)'}   "
          f"workers {args.workers}")
    print("=" * 78)

    cfg = {"n_confs": args.n_confs, "prune_rms": args.prune_rms,
           "mmff_iters": args.mmff_iters, "seed": args.seed,
           "xtb_cmd": args.xtb_cmd, "xtb_max_confs": args.xtb_max_confs}

    records = struct.to_dict("records")
    shards = [(i, records[i:i + args.chunk])
              for i in range(0, len(records), args.chunk)]
    done_meta, done_centres = [], []

    for start, batch in shards:
        tag = f"{start:07d}"
        f_c = out_dir / f"centres_{tag}.parquet"
        f_m = out_dir / f"meta_{tag}.parquet"
        if f_c.exists() and f_m.exists():
            print(f"shard {tag}: already present, skipped")
            done_centres.append(pd.read_parquet(f_c))
            done_meta.append(pd.read_parquet(f_m))
            continue
        metas, centres = [], []
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers,
                                     initializer=_init, initargs=(cfg,)) as ex:
                futs = [ex.submit(_work, r) for r in batch]
                for fu in as_completed(futs):
                    m, c = fu.result()
                    metas.append(m)
                    centres.extend(c)
        else:
            _init(cfg)
            for r in batch:
                m, c = _work(r)
                metas.append(m)
                centres.extend(c)
        dm = pd.DataFrame(metas)
        dc = pd.DataFrame(centres) if centres else pd.DataFrame(
            columns=["structure_id", "center_rank", "center_type", "atom_idx",
                     "cip", "element", "coordination", "nbrs", "chi_mean",
                     "chi_hat", "chi_abs", "chi_absmean", "chi_sd_over_confs",
                     "sign_determinate", "sign_flips_across_confs"])
        dm.to_parquet(f_m, index=False)
        dc.to_parquet(f_c, index=False)
        done_meta.append(dm)
        done_centres.append(dc)
        ok = int((dm.status == "ok").sum())
        print(f"shard {tag}: {len(dm):,} structures, {ok:,} ok, "
              f"{len(dc):,} centres")

    meta = pd.concat(done_meta, ignore_index=True)
    centres = pd.concat(done_centres, ignore_index=True)

    if axial_policy == "mask":
        centres.loc[centres.center_type.eq("axial"), "chi_hat"] = 0.0
    else:
        centres.loc[centres.center_type.eq("axial"), "sign_determinate"] = True

    if args.merge_with:
        prev = Path(args.merge_with).resolve()
        pc, pm = prev / "chiral_centers.parquet", prev / "conformer_meta.parquet"
        if not (pc.exists() and pm.exists()):
            print(f"ERROR: --merge-with {prev} has no previous run to merge",
                  file=sys.stderr)
            return 4
        old_c, old_m = pd.read_parquet(pc), pd.read_parquet(pm)
        done = set(meta.structure_id)
        keep_c = old_c[~old_c.structure_id.isin(done)]
        keep_m = old_m[~old_m.structure_id.isin(done)]
        print(f"\nmerging with {prev}")
        print(f"  previous run: {len(old_m):,} structures, {len(old_c):,} centres")
        print(f"  reprocessed now: {len(meta):,} structures "
              f"({len(old_m) - len(keep_m):,} replaced)")
        print(f"  axial centres: {int(old_c.center_type.eq('axial').sum()):,} "
              f"before -> {int(keep_c.center_type.eq('axial').sum()) + int(centres.center_type.eq('axial').sum()):,} after")
        centres = pd.concat([keep_c, centres], ignore_index=True)
        meta = pd.concat([keep_m, meta], ignore_index=True)
        for col, df_ in (("structure_id", centres), ("structure_id", meta)):
            df_.sort_values(col, inplace=True, kind="stable")
        centres.reset_index(drop=True, inplace=True)
        meta.reset_index(drop=True, inplace=True)
        print(f"  merged total: {len(meta):,} structures, {len(centres):,} centres")

    meta.to_parquet(out_dir / "conformer_meta.parquet", index=False)
    centres.to_parquet(out_dir / "chiral_centers.parquet", index=False)

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(meta.status.value_counts().to_string())
    ok = meta[meta.status == "ok"]
    print(f"\nconformers per structure: median {ok.n_confs.median():.0f}  "
          f"min {ok.n_confs.min():.0f}  max {ok.n_confs.max():.0f}")
    print(f"structures refined with xTB: {int(meta.used_xtb.sum()):,}")
    print(f"centres: {len(centres):,} total, "
          f"{int(centres.center_type.eq('point').sum()):,} point, "
          f"{int(centres.center_type.eq('axial').sum()):,} axial")
    mism = meta[meta.message.str.contains("point-centre count", na=False)]
    print(f"structures whose point-centre count disagrees with the dataset: "
          f"{len(mism):,}")
    pt = centres[centres.center_type.eq("point")]
    if len(pt):
        print(f"point centres whose chi sign flips between conformers: "
              f"{int(pt.sign_flips_across_confs.sum()):,} "
              f"(should be 0 -- ETKDG enforces the assigned configuration)")
    ax = centres[centres.center_type.eq("axial")]
    if len(ax):
        col = "chi_absmean" if "chi_absmean" in ax else "chi_abs"
        print(f"axial |chi| ({col}): median {ax[col].median():.4f}  "
              f"p90 {ax[col].quantile(0.9):.4f}  "
              f"(sign policy: {axial_policy})")
        if "chi_absmean" in ax:
            print(f"  for comparison, |mean of chi| (cancels between wells): "
                  f"median {ax.chi_abs.median():.4f}")
    no_centre = int((ok.n_point + ok.n_axial).eq(0).sum())
    print(f"structures with no usable centre at all: {no_centre:,} "
          f"-- the chiral channel is masked for these")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "rdkit": Chem.rdBase.rdkitVersion,
        "config": vars(args),
        "axial_sign_policy_resolved": axial_policy,
        "counts": {
            "structures": int(len(meta)),
            "ok": int((meta.status == "ok").sum()),
            "atropisomer_flagged": n_axial_flagged,
            "axial_plus_point_centres": both,
            "centres_total": int(len(centres)),
            "centres_point": int(centres.center_type.eq("point").sum()),
            "centres_axial": int(centres.center_type.eq("axial").sum()),
            "xtb_refined": int(meta.used_xtb.sum()),
            "no_usable_centre": no_centre,
        },
        "status_breakdown": meta.status.value_counts().to_dict(),
    }
    (out_dir / "conformers_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out_dir/'chiral_centers.parquet'}")
    print(f"wrote {out_dir/'conformer_meta.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
