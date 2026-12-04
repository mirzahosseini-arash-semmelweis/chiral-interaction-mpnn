#!/usr/bin/env python3
"""
featurize_mol.py — molecule-level feature blocks for the chiral HPLC benchmark.

Writes to --out-dir:
  chiral_ecfp.npz       ECFP4/2048, includeChirality=True, on SMILES_canonical          (ladder step 2, as asked)
  symchiral_ecfp.npz    same generator, but unassigned stereo enumerated and the mirror image OR-ed in
                        -> identical for R and S; identical for annotated and unannotated single-element
                           molecules; still distinguishes diastereomers (relative configuration)
  stereo_env.parquet    stereogenic-element block computed from SMILES_no_stereo ONLY (see stereo_elements.py):
                        counts per element type incl. axial/planar, local asymmetry descriptors,
                        environment-centred Morgan bits per element type
  stereo_concordance.json, stereo_disagreements.csv
                        QA of our detector against the dataset's provisional flags

Keys: the ECFP blocks are keyed by SMILES_canonical (they depend on annotation);
      stereo_env is keyed by SMILES_no_stereo (it does not).

Usage:
  python featurize_mol.py --data-dir /path/to/export --out-dir features --n-jobs 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stereo_elements as se  # noqa: E402
from common import check_rdkit, find_file  # noqa: E402

RDLogger.DisableLog("rdApp.*")
NBITS = 2048
_GEN = None
_ENUM = StereoEnumerationOptions(onlyUnassigned=True, maxIsomers=16, unique=True, tryEmbedding=False)


def _gen():
    global _GEN
    if _GEN is None:
        _GEN = rfg.GetMorganGenerator(radius=2, fpSize=NBITS, includeChirality=True)
    return _GEN


def mirror(mol):
    """Mirror image: invert tetrahedral tags and atropisomer bond stereo; E/Z is reflection-invariant."""
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            a.InvertChirality()
    for b in m.GetBonds():
        s = b.GetStereo()
        if s == Chem.BondStereo.STEREOATROPCW:
            b.SetStereo(Chem.BondStereo.STEREOATROPCCW)
        elif s == Chem.BondStereo.STEREOATROPCCW:
            b.SetStereo(Chem.BondStereo.STEREOATROPCW)
    # InvertChirality() leaves the cached _CIPCode untouched and Morgan reads it, so re-perceive from scratch
    for a in m.GetAtoms():
        if a.HasProp("_CIPCode"):
            a.ClearProp("_CIPCode")
    fresh = Chem.MolFromSmiles(Chem.MolToSmiles(m))
    return fresh if fresh is not None else m


def chiral_fp(smi: str):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return _gen().GetFingerprintAsNumPy(mol).astype(np.uint8)


RELCONF_BITS = 256
RELCONF_MAX_DIST = 6


def _env1_smiles(mol, i):
    atoms = {i} | {nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors()}
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), isomericSmiles=False, canonical=True)


def relconf_bits(mol) -> np.ndarray:
    """Relative configuration of stereocentre pairs as like/unlike (RR/SS vs RS/SR) bits.
    Reflection flips both labels, so like/unlike is mirror-invariant while handedness is not.
    RDKit's Morgan encodes each centre's label independently, so it cannot carry this once R/S are merged."""
    bits = np.zeros(RELCONF_BITS, np.uint8)
    cip = [(a.GetIdx(), a.GetProp("_CIPCode")) for a in mol.GetAtoms() if a.HasProp("_CIPCode")]
    if len(cip) < 2:
        return bits
    dm = Chem.GetDistanceMatrix(mol)
    for x in range(len(cip)):
        for y in range(x + 1, len(cip)):
            (i, ci), (j, cj) = cip[x], cip[y]
            d = dm[i, j]
            if not np.isfinite(d) or d > RELCONF_MAX_DIST:
                continue
            ea, eb = sorted([_env1_smiles(mol, i), _env1_smiles(mol, j)])
            key = f"{ea}|{eb}|{int(d)}|{'like' if ci == cj else 'unlike'}"
            bits[int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % RELCONF_BITS] = 1
    return bits


def symchiral_fp(smi: str):
    """Returns (2048 mirror-symmetrised chiral ECFP bits + 256 relative-configuration bits, n_isomers)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, 0
    try:
        isomers = list(EnumerateStereoisomers(mol, options=_ENUM)) or [mol]
    except Exception:
        isomers = [mol]
    # Enumerated isomers carry no _CIPCode, and Morgan's chirality invariant reads it, so every form is
    # canonicalised through SMILES: an enumerated (R) and a parsed (R) must give the same bits.
    forms = set()
    for iso in isomers:
        forms.add(Chem.MolToSmiles(iso))
        forms.add(Chem.MolToSmiles(mirror(iso)))
    acc = np.zeros(NBITS, np.uint8)
    rel = np.zeros(RELCONF_BITS, np.uint8)
    for s in forms:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            acc |= _gen().GetFingerprintAsNumPy(m).astype(np.uint8)
            rel |= relconf_bits(m)
    return np.concatenate([acc, rel]), len(isomers)


def _work_ecfp(smi):
    return smi, chiral_fp(smi), symchiral_fp(smi)


def _work_env(smi):
    f, fps, qa = se.featurize(smi)
    return smi, f, fps, qa


def _pool_map(fn, items, n_jobs, label):
    t = time.time()
    res = []
    if n_jobs <= 1:
        res = [fn(x) for x in items]
    else:
        with Pool(n_jobs) as p:
            for i, r in enumerate(p.imap(fn, items, chunksize=256)):
                res.append(r)
                if (i + 1) % 20000 == 0:
                    print(f"  {label}: {i + 1}/{len(items)}", flush=True)
    print(f"  {label}: {len(items)} molecules in {time.time() - t:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="export root (contains ml_ready/)")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--skip-ecfp", action="store_true")
    ap.add_argument("--skip-env", action="store_true")
    args = ap.parse_args()
    check_rdkit()
    os.makedirs(args.out_dir, exist_ok=True)

    # union of molecules over A1 (classification) and A2 (retention) experiment files
    want = ["combined_record_uid", "SMILES_canonical", "SMILES_no_stereo", "n_potential_tetra_centers",
            "n_candidate_biaryl_atrop_axes", "n_potential_atrop_axes", "possible_biaryl_atropisomer_flag"]
    frames = []
    for name in ["ml_A_resolved_heuristic_experiments.csv", "ml_A_retention_experiments.csv"]:
        path = find_file(args.data_dir, name, required=False)
        if path:
            df = pd.read_csv(path, usecols=lambda c: c in want, dtype={"SMILES_canonical": str, "SMILES_no_stereo": str},
                             low_memory=False)
            print(f"read {len(df):,} rows from {path}")
            frames.append(df)
    if not frames:
        sys.exit("no experiments file found under --data-dir")
    ex = pd.concat(frames, ignore_index=True)
    ex["SMILES_canonical"] = ex["SMILES_canonical"].fillna(ex["SMILES_no_stereo"])
    iso_keys = sorted(ex["SMILES_canonical"].dropna().unique())
    con_keys = sorted(ex["SMILES_no_stereo"].dropna().unique())
    print(f"{len(iso_keys):,} unique isomeric SMILES, {len(con_keys):,} unique connectivities")

    if not args.skip_ecfp:
        res = _pool_map(_work_ecfp, iso_keys, args.n_jobs, "chiral/symchiral ECFP")
        ok = [r for r in res if r[1] is not None]
        bad = len(res) - len(ok)
        keys = np.array([r[0] for r in ok], dtype=object)
        ch = np.stack([r[1] for r in ok]) if ok else np.zeros((0, NBITS), np.uint8)
        sy = np.stack([r[2][0] for r in ok]) if ok else np.zeros((0, NBITS + RELCONF_BITS), np.uint8)
        n_iso = np.array([r[2][1] for r in ok])
        meta = dict(key_col="SMILES_canonical", n_bits=NBITS, radius=2)
        np.savez_compressed(f"{args.out_dir}/chiral_ecfp.npz", keys=keys, packed_bits=np.packbits(ch, axis=1),
                            meta=json.dumps({**meta, "includeChirality": True, "symmetrized": False}))
        np.savez_compressed(f"{args.out_dir}/symchiral_ecfp.npz", keys=keys, packed_bits=np.packbits(sy, axis=1),
                            meta=json.dumps({**meta, "n_bits": NBITS + RELCONF_BITS, "relconf_bits": RELCONF_BITS,
                                             "includeChirality": True, "symmetrized": True,
                                             "stereo_completion": "onlyUnassigned, maxIsomers=16"}))
        # how often does annotation change the plain chiral FP for the same connectivity?
        m = ex.drop_duplicates("SMILES_canonical")
        per_con = m.groupby("SMILES_no_stereo")["SMILES_canonical"].nunique()
        print(f"  parse failures: {bad}; stereo completion enumerated >1 isomer for {(n_iso > 1).sum():,} keys; "
              f"{(per_con > 1).sum():,} connectivities appear under >1 isomeric SMILES "
              f"(annotated vs unannotated, R vs S) -> these get different plain chiral FPs for the same experiment")

    if not args.skip_env:
        res = _pool_map(_work_env, con_keys, args.n_jobs, "stereo_env")
        keys = [r[0] for r in res]
        scal = pd.DataFrame([r[1] for r in res], columns=se.SCALAR_COLS).astype(np.float32)
        blocks = []
        for k, n in se.ENV_BITS.items():
            mat = np.stack([r[2][k] for r in res]).astype(np.uint8)
            blocks.append(pd.DataFrame(mat, columns=[f"se_env_{k}_{i}" for i in range(n)]))
        env = pd.concat([pd.DataFrame({"SMILES_no_stereo": keys}), scal] + blocks, axis=1)
        qa_rows = [{"SMILES_no_stereo": r[0], **r[3]} for r in res]
        env.to_parquet(f"{args.out_dir}/stereo_env.parquet", index=False)
        print(f"  stereo_env: {len(env):,} molecules x {len(env.columns) - 1} features")
        _concordance(ex, pd.DataFrame(qa_rows), args.out_dir)


def _concordance(ex, qa, out_dir):
    """Compare our detector with the dataset's provisional stereo flags (per unique connectivity)."""
    flags = ex.drop_duplicates("SMILES_no_stereo").set_index("SMILES_no_stereo")
    q = qa.set_index("SMILES_no_stereo").join(flags, how="left")
    rep = {"n_molecules": int(len(q)), "parse_failures": int((~q["parse_ok"]).sum())}
    pairs = [("n_biaryl", "n_candidate_biaryl_atrop_axes"), ("n_axial", "n_potential_atrop_axes"),
             ("n_tetra", "n_potential_tetra_centers")]
    dis = []
    for ours, theirs in pairs:
        if theirs not in q.columns:
            continue
        a = (q[ours].fillna(0) > 0)
        b = (pd.to_numeric(q[theirs], errors="coerce").fillna(0) > 0)
        rep[f"{ours}_vs_{theirs}"] = {
            "both_present": int((a & b).sum()), "ours_only": int((a & ~b).sum()),
            "dataset_only": int((~a & b).sum()), "both_absent": int((~a & ~b).sum()),
            "agreement": round(float((a == b).mean()), 4)}
        d = q[a != b][[ours, theirs]].copy()
        d["check"] = f"{ours} vs {theirs}"
        dis.append(d.reset_index())
    rep["planar_detected"] = int((q["n_planar"].fillna(0) > 0).sum())
    rep["allene_detected"] = int((q["n_allene"].fillna(0) > 0).sum())
    with open(f"{out_dir}/stereo_concordance.json", "w") as fh:
        json.dump(rep, fh, indent=2)
    if dis:
        pd.concat(dis).head(5000).to_csv(f"{out_dir}/stereo_disagreements.csv", index=False)
    print("  concordance vs dataset flags:")
    for k, v in rep.items():
        print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
