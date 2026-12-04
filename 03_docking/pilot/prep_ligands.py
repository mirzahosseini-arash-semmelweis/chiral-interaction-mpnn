#!/usr/bin/env python3
"""
prep_ligands.py — build matched enantiomer pairs as docking-ready PDBQT files.

The central idea: generate conformers for ONE enantiomer, then make the other by mirroring the coordinates
(x, y, z) -> (x, y, -z). That gives

  * the exact enantiomer for EVERY kind of chirality — central, axial, planar, allene — with no enumeration
    logic and no reliance on RDKit perceiving an axis it cannot perceive;
  * conformer ensembles that are exact mirror images of each other, so the two enantiomers are sampled
    identically. Any dG difference after docking then comes from the receptor's handedness, not from one
    enantiomer having been given better conformers. This removes the largest noise source in a docking
    DDG, which is unequal conformer sampling.

Hindered axes (from stereo_elements.py) are frozen in the PDBQT: a docking search knows nothing about
rotation barriers, so an unfrozen biaryl axis would let the engine turn one atropisomer into the other
mid-search. Freezing is verified per molecule by checking that the rotatable-branch count drops.

Writes under --out:
  ligands/<molecule_id>_<A|B>_c<k>.pdbqt    one file per molecule x enantiomer x conformer
  ligands.csv                               manifest: ids, paths, torsion counts, energies, 3D-derived SMILES
  prep_ligands.json                         per-stage counts and every failure reason

Usage:
  python prep_ligands.py --pilot pilot/pilot_molecules.csv --out pilot --n-confs 5 --n-jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "_chiral_bench"), os.path.join(HERE, "..", "chiral_bench")):
    if os.path.isdir(p):
        sys.path.insert(0, os.path.abspath(p))
import stereo_elements as se  # noqa: E402

MIRROR = np.array([1.0, 1.0, -1.0])


# ---------------------------------------------------------------------------------------------- helpers
def axis_smarts(mol, a, b):
    """SMARTS covering the axis bond and its heavy neighbours, plus the positions of a and b in a match.
    Meeko's rigidify_bonds_indices are positions inside the SMARTS match, not molecule indices."""
    frag = {a, b}
    for i in (a, b):
        frag |= {n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() > 1}
    sm = Chem.MolFragmentToSmarts(mol, atomsToUse=sorted(frag))
    patt = Chem.MolFromSmarts(sm)
    if patt is None:
        return None, None
    for m in mol.GetSubstructMatches(patt, uniquify=False):
        if a in m and b in m:
            return sm, [m.index(a), m.index(b)]
    return None, None


def chirality_magnitude(kind, value):
    """How far this descriptor is from its achiral value: volumes are achiral at 0, dihedrals at 0 and 180."""
    if kind in ("axial", "allene"):
        return min(abs(value), abs(180 - abs(value)))
    return abs(value)


MIN_MAGNITUDE = {"tetra": 0.3, "planar": 0.3, "axial": 20.0, "allene": 20.0}   # A^3 for volumes, deg for dihedrals


def configuration(desc):
    """(sign pattern, worst magnitude) for a conformer's descriptor list; sign pattern identifies WHICH
    stereoisomer this conformer is, which for an axis is set by the 3D build, not by the SMILES."""
    if not desc:
        return None, 0.0
    signs = tuple(int(np.sign(v)) for _, _, v in desc)
    worst = min(chirality_magnitude(k, v) / MIN_MAGNITUDE.get(k, 1.0) for k, _, v in desc)
    return signs, worst


def n_branches(pdbqt):
    return sum(1 for ln in pdbqt.splitlines() if ln.startswith("BRANCH"))


def signed_descriptors(heavy_mol, X):
    """Signed chirality descriptors for every stereogenic element, from heavy-atom coordinates X.
    Each flips sign under reflection, so A and B must give opposite values. RDKit cannot perceive axial,
    allene or planar chirality from 3D, so these are what actually prove the two ligands are enantiomers."""
    el = se.detect(heavy_mol)
    out = []

    def vol(o, a, b, c):
        return float(np.dot(X[a] - X[o], np.cross(X[b] - X[o], X[c] - X[o])))

    def dih(a, b, c, d):
        b0, b1, b2 = X[a] - X[b], X[c] - X[b], X[d] - X[c]
        n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
        m = np.cross(n1, b1 / np.linalg.norm(b1))
        return float(np.degrees(np.arctan2(np.dot(m, n2), np.dot(n1, n2))))

    for t in el["tetra"]:
        c = t["atoms"][0]
        nb = [n.GetIdx() for n in heavy_mol.GetAtomWithIdx(c).GetNeighbors()]
        if len(nb) >= 3:
            out.append(("tetra", c, vol(c, nb[0], nb[1], nb[2])))
    for a in el["axial"]:
        i, j = a["atoms"]
        ni = [n.GetIdx() for n in heavy_mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() != j]
        nj = [n.GetIdx() for n in heavy_mol.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != i]
        if ni and nj:
            out.append(("axial", (i, j), dih(min(ni), i, j, min(nj))))
    for a in el["allene"]:
        t1, mid, t2 = a["atoms"]
        n1 = [n.GetIdx() for n in heavy_mol.GetAtomWithIdx(t1).GetNeighbors() if n.GetIdx() != mid]
        n2 = [n.GetIdx() for n in heavy_mol.GetAtomWithIdx(t2).GetNeighbors() if n.GetIdx() != mid]
        if n1 and n2:
            out.append(("allene", (t1, t2), dih(min(n1), t1, t2, min(n2))))
    for p in el["planar"]:
        ring = p["atoms"]
        cen = X[list(ring)].mean(0)
        nrm = np.linalg.svd(X[list(ring)] - cen)[2][2]
        subs = []
        for i in ring:
            subs += [n.GetIdx() for n in heavy_mol.GetAtomWithIdx(i).GetNeighbors()
                     if n.GetIdx() not in ring and n.GetSymbol() not in se.METALS]
        if len(subs) >= 2:
            out.append(("planar", tuple(ring[:2]), float(np.dot(nrm, np.cross(X[subs[0]] - cen, X[subs[1]] - cen)))))
    return out


def proper_rmsd(A, B):
    """RMSD after superposing B onto A with a PROPER rotation only (det = +1), corresponding atoms.
    Near zero means the conformer is superimposable on its mirror image, i.e. not chiral as posed."""
    ac, bc = A - A.mean(0), B - B.mean(0)
    U, S, Vt = np.linalg.svd(ac.T @ bc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((ac - bc @ R.T) ** 2).sum(1).mean()))


def mirror_conf(mol, cid):
    """Return a copy of mol holding only conformer cid, mirrored through the xy plane."""
    m = Chem.Mol(mol, confId=cid) if False else Chem.Mol(mol)
    m.RemoveAllConformers()
    src = mol.GetConformer(cid)
    c = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        p = np.array(src.GetAtomPosition(i)) * MIRROR
        c.SetAtomPosition(i, p.tolist())
    m.AddConformer(c, assignId=True)
    return m


def smiles_from_3d(mol, cid=0):
    m = Chem.Mol(mol, confId=cid) if mol.GetNumConformers() > 1 else Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(m, confId=cid if mol.GetNumConformers() > 1 else 0)
    return Chem.MolToSmiles(Chem.RemoveHs(m))


# ---------------------------------------------------------------------------------------------- worker
def prepare_one(task):
    (mid, build_smi, con_smi, kind, n_confs, n_embed, seed, out_dir, prune) = task
    res = {"molecule_id": mid, "rows": [], "reason": "ok", "n_axes": 0, "frozen_ok": None}
    heavy0 = Chem.MolFromSmiles(build_smi if isinstance(build_smi, str) else con_smi)
    if heavy0 is None:
        heavy0 = Chem.MolFromSmiles(con_smi)
    if heavy0 is None:
        res["reason"] = "parse_fail"
        return res
    frags = Chem.GetMolFrags(heavy0, asMols=True, sanitizeFrags=True)
    heavy = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    res["fragments_dropped"] = len(frags) - 1
    res["charge"] = Chem.GetFormalCharge(heavy)
    # fix any unassigned centres deterministically; the axis (if any) is set by the 3D embedding
    if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(heavy)):
        try:
            iso = list(EnumerateStereoisomers(heavy, options=StereoEnumerationOptions(
                maxIsomers=1, onlyUnassigned=True, tryEmbedding=False, rand=seed)))
            heavy = iso[0] if iso else heavy
        except Exception:
            pass
    heavy = Chem.MolFromSmiles(Chem.MolToSmiles(heavy))
    if heavy is None:
        res["reason"] = "sanitize_fail"
        return res
    axes = [a["atoms"] for a in se.detect(heavy)["axial"]]
    res["n_axes"] = len(axes)

    mol = Chem.AddHs(heavy)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    ps.pruneRmsThresh = prune
    ps.enforceChirality = True
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_embed, params=ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_embed, params=ps))
    if not cids:
        res["reason"] = "embed_fail"
        return res
    try:
        opt = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
        ff = "MMFF" if AllChem.MMFFHasAllMoleculeParams(mol) else "UFF"
        if ff == "UFF":
            opt = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
    except Exception:
        opt = [(0, 0.0)] * len(cids)
        ff = "none"
    res["forcefield"] = ff
    energies = {c: (e if np.isfinite(e) else np.inf) for (conv, e), c in zip(opt, cids)}
    n_heavy = heavy.GetNumAtoms()          # AddHs appends hydrogens, so heavy atoms keep indices 0..n_heavy-1

    # Which stereoisomer is each conformer? For an axis or an allene the SMILES says nothing, so the signed
    # descriptors decide. Conformers of the WRONG configuration are discarded, not mirrored: mixing both into
    # "enantiomer A" would make the pair difference meaningless.
    confs = []
    for c in cids:
        X = np.array([list(mol.GetConformer(c).GetAtomPosition(i)) for i in range(n_heavy)])
        desc = signed_descriptors(heavy, X)
        signs, worst = configuration(desc)
        confs.append({"cid": c, "desc": desc, "signs": signs, "worst": worst, "e": energies[c]})
    res["n_conformers_embedded"] = len(cids)
    if not confs or confs[0]["signs"] is None:
        res["reason"] = "no_stereogenic_element_found_in_3d"
        return res
    usable = [x for x in confs if x["worst"] >= 1.0]
    res["n_conformers_degenerate"] = len(confs) - len(usable)
    if not usable:
        worst_kinds = sorted({k for x in confs for k, _, _ in x["desc"]})
        res["reason"] = f"all_conformers_achiral_at_{'+'.join(worst_kinds) or 'unknown'}"
        return res
    ref = min(usable, key=lambda x: x["e"])
    same = [x for x in usable if x["signs"] == ref["signs"]]
    res["n_conformers_wrong_configuration"] = len(usable) - len(same)
    res["n_conformers_usable"] = len(same)
    chosen_rec = sorted(same, key=lambda x: x["e"])[:n_confs]
    chosen = [x["cid"] for x in chosen_rec]
    res["reference_signs"] = list(ref["signs"])

    # Meeko preparation, axes frozen
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    sm_list, idx_list = [], []
    for a, b in axes:
        sm, pos = axis_smarts(mol, a, b)
        if sm:
            sm_list.append(sm)
            idx_list.append(pos)
    kw = {"rigidify_bonds_smarts": sm_list, "rigidify_bonds_indices": idx_list} if sm_list else {}
    prep_free = MoleculePreparation()
    prep = MoleculePreparation(**kw)
    try:
        s_free, ok, _ = PDBQTWriterLegacy.write_string(prep_free.prepare(mol, conformer_id=chosen[0])[0])
        nb_free = n_branches(s_free) if ok else None
    except Exception:
        nb_free = None

    os.makedirs(out_dir, exist_ok=True)
    emin = min(energies[c] for c in chosen)
    for k, c in enumerate(chosen):
        mirrored = mirror_conf(mol, c)
        for tag, m, cid in (("A", mol, c), ("B", mirrored, 0)):
            try:
                setups = prep.prepare(m, conformer_id=cid)
                txt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
            except Exception as e:
                res.setdefault("write_errors", []).append(f"{tag}c{k}:{type(e).__name__}")
                continue
            if not ok:
                res.setdefault("write_errors", []).append(f"{tag}c{k}:{str(err)[:60]}")
                continue
            path = os.path.join(out_dir, f"{mid}_{tag}_c{k}.pdbqt")
            with open(path, "w") as fh:
                fh.write(txt)
            Xh = np.array([list(m.GetConformer(cid).GetAtomPosition(i)) for i in range(n_heavy)])
            desc = signed_descriptors(heavy, Xh)
            res["rows"].append({
                "signed_descriptors": json.dumps([[d[0], str(d[1]), round(d[2], 4)] for d in desc]),
                "ligand_id": f"{mid}_{tag}_c{k}", "molecule_id": mid, "enantiomer": tag, "conformer": k,
                "path": path, "n_rotatable_branches": n_branches(txt), "n_branches_unfrozen": nb_free,
                "n_axes": len(axes), "stereo_kind": kind, "charge": res["charge"],
                "mmff_energy": round(float(energies[c]), 3), "rel_energy": round(float(energies[c] - emin), 3),
                "smiles_3d": smiles_from_3d(m, cid), "forcefield": ff})
    if sm_list and nb_free is not None and res["rows"]:
        res["frozen_ok"] = res["rows"][0]["n_rotatable_branches"] == nb_free - len(sm_list)
    if not res["rows"]:
        res["reason"] = "pdbqt_write_fail"
    return res


# ---------------------------------------------------------------------------------------------- checks
def verify_pairs(man, log):
    """A and B of the same conformer must be exact mirrors: identical internal distances, identical atom
    order and typing, and opposite 3D-derived stereo descriptors."""
    bad_geom, bad_stereo, checked, rmsds = [], [], 0, []
    for (mid, k), grp in man.groupby(["molecule_id", "conformer"]):
        if set(grp["enantiomer"]) != {"A", "B"}:
            continue
        pa = grp.loc[grp["enantiomer"] == "A", "path"].iloc[0]
        pb = grp.loc[grp["enantiomer"] == "B", "path"].iloc[0]
        A, B = read_pdbqt_xyz(pa), read_pdbqt_xyz(pb)
        checked += 1
        if A[1] != B[1]:
            bad_geom.append((mid, k, "atom types differ"))
            continue
        da = np.linalg.norm(A[0][:, None] - A[0][None], axis=-1)
        db = np.linalg.norm(B[0][:, None] - B[0][None], axis=-1)
        if not np.allclose(da, db, atol=1e-3):
            bad_geom.append((mid, k, f"max |d_A - d_B| = {np.abs(da - db).max():.3f} A"))
        da_ = json.loads(grp.loc[grp["enantiomer"] == "A", "signed_descriptors"].iloc[0])
        db_ = json.loads(grp.loc[grp["enantiomer"] == "B", "signed_descriptors"].iloc[0])
        if not da_:
            bad_stereo.append((mid, k, "no signed descriptor found"))
        elif len(da_) != len(db_):
            bad_stereo.append((mid, k, "descriptor count differs"))
        else:
            for (t, w, va), (_, _, vb) in zip(da_, db_):
                if abs(va) < 1e-3:
                    bad_stereo.append((mid, k, f"{t} descriptor ~0 ({va}): not chiral as posed"))
                elif np.sign(va) == np.sign(vb):
                    bad_stereo.append((mid, k, f"{t} descriptor did not flip sign ({va} vs {vb})"))
        rms = proper_rmsd(A[0], B[0])
        rmsds.append(rms)
        if rms < 0.05:
            bad_stereo.append((mid, k, f"mirror superimposable by proper rotation (RMSD {rms:.3f} A)"))
    log(f"  pair check: {checked} conformer pairs; geometry mismatches {len(bad_geom)}, "
        f"chirality problems {len(bad_stereo)}; median mirror RMSD after proper rotation "
        f"{np.median(rmsds) if rmsds else float('nan'):.2f} A (0 would mean achiral)")
    for x in (bad_geom + bad_stereo)[:5]:
        log(f"    {x}")
    return {"pairs_checked": checked, "geometry_mismatches": len(bad_geom), "chirality_problems": len(bad_stereo),
            "median_mirror_rmsd_proper_rotation_A": round(float(np.median(rmsds)), 3) if rmsds else None,
            "examples": [list(map(str, x)) for x in (bad_geom + bad_stereo)[:10]]}


def read_pdbqt_xyz(path):
    xyz, types = [], []
    for ln in open(path):
        if ln.startswith(("ATOM", "HETATM")):
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            types.append(ln[77:79].strip())
    return np.array(xyz), types


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default=os.path.join("pilot", "pilot_molecules.csv"))
    ap.add_argument("--out", default="pilot")
    ap.add_argument("--n-confs", type=int, default=5, help="conformers kept per enantiomer")
    ap.add_argument("--n-embed", type=int, default=40, help="conformers embedded before selection")
    ap.add_argument("--prune-rms", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--kinds", default="tetra,axial",
                    help="stereo kinds to prepare. Allenes are excluded by default because RDKit builds them "
                         "PLANAR (interplanar angle ~0 deg), which is achiral; planar chirality needs metals or "
                         "strained bridges that this pipeline does not model.")
    args = ap.parse_args()
    lig_dir = os.path.join(args.out, "ligands")
    os.makedirs(lig_dir, exist_ok=True)
    mols = pd.read_csv(args.pilot)
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    n0 = len(mols)
    excluded = mols[~mols["stereo_kind"].isin(kinds)]
    mols = mols[mols["stereo_kind"].isin(kinds)]
    if len(excluded):
        print(f"excluded {len(excluded)} of {n0} molecules by --kinds {kinds}: "
              f"{dict(excluded['stereo_kind'].value_counts())}")
    if args.limit:
        mols = mols.head(args.limit)
    print(f"preparing {len(mols)} molecules -> {lig_dir}")
    tasks = [(r.molecule_id, getattr(r, "build_SMILES", None), r.SMILES_no_stereo, r.stereo_kind,
              args.n_confs, args.n_embed, args.seed, lig_dir, args.prune_rms) for r in mols.itertuples()]
    if args.n_jobs > 1:
        with Pool(args.n_jobs) as p:
            out = p.map(prepare_one, tasks, chunksize=4)
    else:
        out = [prepare_one(t) for t in tasks]

    rows = [r for o in out for r in o["rows"]]
    man = pd.DataFrame(rows)
    reasons = Counter(o["reason"] for o in out)
    rep = {"n_molecules": len(mols), "kinds_prepared": kinds,
           "n_excluded_by_kind": int(len(excluded)), "excluded_by_kind": {k: int(v) for k, v in excluded["stereo_kind"].value_counts().items()},
           "reasons": dict(reasons),
           "n_ligand_files": len(man), "n_molecules_prepared": int(man["molecule_id"].nunique()) if len(man) else 0,
           "forcefields": dict(Counter(o.get("forcefield") for o in out if o["reason"] == "ok")),
           "molecules_with_axes": int(sum(1 for o in out if o["n_axes"])),
           "axis_freeze_verified": int(sum(1 for o in out if o["frozen_ok"] is True)),
           "axis_freeze_failed": int(sum(1 for o in out if o["frozen_ok"] is False)),
           "fragments_dropped_in": int(sum(1 for o in out if o.get("fragments_dropped", 0) > 0)),
           "conformers_discarded_degenerate": int(sum(o.get("n_conformers_degenerate", 0) for o in out)),
           "conformers_discarded_wrong_configuration": int(sum(o.get("n_conformers_wrong_configuration", 0) for o in out)),
           "write_errors": [e for o in out for e in o.get("write_errors", [])][:20]}
    if len(man):
        man = man.sort_values(["molecule_id", "enantiomer", "conformer"])
        man.to_csv(os.path.join(args.out, "ligands.csv"), index=False)
        rep["torsions"] = {"median": float(man["n_rotatable_branches"].median()),
                           "max": int(man["n_rotatable_branches"].max())}
        rep["conformers_per_enantiomer"] = {int(k): int(v) for k, v in
                                            man.groupby(["molecule_id", "enantiomer"]).size().value_counts().items()}
        rep["pair_check"] = verify_pairs(man, print)
    with open(os.path.join(args.out, "prep_ligands.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    print(f"  outcomes: {rep['reasons']}")
    print(f"  {rep['n_ligand_files']} PDBQT files for {rep['n_molecules_prepared']} molecules; "
          f"axes present in {rep['molecules_with_axes']}, freezing verified in {rep['axis_freeze_verified']}, "
          f"failed in {rep['axis_freeze_failed']}")
    if rep.get("write_errors"):
        print(f"  write errors (first few): {rep['write_errors'][:5]}")
    print(f"wrote {args.out}/ligands.csv and prep_ligands.json")


if __name__ == "__main__":
    main()
