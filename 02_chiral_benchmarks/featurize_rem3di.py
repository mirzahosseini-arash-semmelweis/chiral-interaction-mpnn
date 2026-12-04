#!/usr/bin/env python3
"""
featurize_rem3di.py — mirror-symmetrised Rem3Di descriptors, keyed by SMILES_no_stereo (ladder step 3).

Why symmetrised: Dataset A targets (RT_max, resolved_heuristic) are properties of the enantiomer PAIR, so the
representation must be identical for R and S. Rem3Di is chirality-sensitive (pseudoscalar channels), so for
each conformer x we embed x and its mirror image Px (z -> -z) and keep
    even    = (D(x) + D(Px)) / 2      reflection-invariant "what the molecule is"
    oddabs  = |D(x) - D(Px)| / 2      reflection-invariant "how strongly chiral, per channel"
Both are identical for either enantiomer, so it does not matter which one ETKDG happened to build.

Phases (separately resumable):
  conformers  RDKit ETKDGv3 + MMFF/UFF, lowest-energy of --n-confs; CPU-parallel; cached to conformers.pkl
  embed       Rem3Di encoder on GPU; writes rem3di.parquet

Run it in a SEPARATE environment from the benchmark (Rem3Di needs python>=3.12, mace-torch, cuequivariance,
pymatgen>=2026.3, zarr>=3.2 ...). Setup, from the Rem3Di docs/HF card:
  pip install "remedi[cuda]"            # plus their torch-sim fork if the docs still require it
  huggingface-cli download Felixb7/rem3di-polar --local-dir rem3di-polar     (gated: accept terms first)
  MACE backbone: download from ACEsuit/mace-foundations (separate licence) -> --mace-model-path
  The HF card warns the weights need a compatibility branch to load; if loading fails, that is the reason.

Usage:
  python featurize_rem3di.py --data-dir EXPORT --out-dir features --phase conformers --n-jobs 32
  python featurize_rem3di.py --data-dir EXPORT --out-dir features --phase embed \
      --model-dir rem3di-polar --mace-model-path /path/to/mace-polar.model --device cuda
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import find_file  # noqa: E402

RDLogger.DisableLog("rdApp.*")
METALS = {"Fe", "Ru", "Os", "Co", "Rh", "Ir", "Ni", "Pd", "Pt", "Cr", "Mo", "W", "Mn", "Re", "Ti", "Zr", "Hf",
          "V", "Cu", "Ag", "Au", "Zn"}


# ---------------------------------------------------------------------------------------------- inputs
def representative_smiles(data_dir):
    """One isomeric SMILES per connectivity: the most frequent FULLY-assigned annotation if any, else the
    first enumerated stereoisomer (fixes relative configuration deterministically). Enantiomer choice is
    irrelevant after symmetrisation; diastereomer choice is not, and is logged."""
    frames = []
    for name in ["ml_A_resolved_heuristic_experiments.csv", "ml_A_retention_experiments.csv"]:
        p = find_file(data_dir, name, required=False)
        if p:
            frames.append(pd.read_csv(p, usecols=lambda c: c in {"SMILES_canonical", "SMILES_no_stereo"},
                                      dtype=str, low_memory=False))
    ex = pd.concat(frames, ignore_index=True).dropna(subset=["SMILES_no_stereo"])
    ex["SMILES_canonical"] = ex["SMILES_canonical"].fillna(ex["SMILES_no_stereo"])
    out = {}
    for con, grp in ex.groupby("SMILES_no_stereo")["SMILES_canonical"]:
        out[con] = Counter(grp).most_common()
    return out


def _stereo_conflicts(want_mol, mh_3d, conf_id):
    """Count tetrahedral centres whose 3D-perceived CIP label CONTRADICTS the requested one.
    Centres RDKit cannot perceive from 3D (notably 3-coordinate P(III)) are skipped, not counted."""
    w = Chem.Mol(want_mol)
    Chem.AssignStereochemistry(w, cleanIt=True, force=True)
    chk = Chem.Mol(mh_3d, confId=conf_id)
    Chem.AssignStereochemistryFrom3D(chk, confId=conf_id)
    n = 0
    for a in w.GetAtoms():
        if a.HasProp("_CIPCode"):
            b = chk.GetAtomWithIdx(a.GetIdx())
            if b.HasProp("_CIPCode") and b.GetProp("_CIPCode") != a.GetProp("_CIPCode"):
                n += 1
    return n


def _add_boranes(nums, pos, mh, n_b):
    """Re-attach BH3 to P(III) atoms along the lone-pair direction (phosphine-borane adducts are written
    with BH3 as a separate fragment). Built from the embedded geometry, so P configuration is preserved."""
    P = [a.GetIdx() for a in mh.GetAtoms() if a.GetSymbol() == "P" and a.GetDegree() == 3 and a.GetFormalCharge() == 0]
    nums, pos = list(nums), [p for p in pos]
    added = 0
    for p in P[:n_b]:
        nb = [a.GetIdx() for a in mh.GetAtomWithIdx(p).GetNeighbors()]
        v = np.array([pos[i] - pos[p] for i in nb])
        u = -(v / np.linalg.norm(v, axis=1, keepdims=True)).sum(0)
        if np.linalg.norm(u) < 1e-3:
            continue                                     # planar P: no defined lone-pair direction
        u /= np.linalg.norm(u)
        e1 = np.cross(u, v[0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        b = pos[p] + 1.93 * u
        nums.append(5); pos.append(b.astype(np.float32))
        th = np.deg2rad(70.5)                            # H's tilt away from P (tetrahedral at B)
        for k in range(3):
            phi = np.deg2rad(60 + 120 * k)               # staggered against P's first substituent
            h = b + 1.21 * (np.cos(th) * u + np.sin(th) * (np.cos(phi) * e1 + np.sin(phi) * e2))
            nums.append(1); pos.append(h.astype(np.float32))
        added += 1
    return np.array(nums, np.int64), np.stack(pos).astype(np.float32), added


def _fully_assigned(mol):
    si = Chem.FindPotentialStereo(mol)
    return all(s.specified == Chem.StereoSpecified.Specified for s in si)


def _prepare(item):
    """-> (key, dict with numbers, positions, charge, flags) or (key, dict with reason)."""
    con, candidates, n_confs, seed = item
    mol, source = None, ""
    for smi, _ in candidates:
        m = Chem.MolFromSmiles(smi)
        if m is not None and _fully_assigned(m):
            mol, source = m, "annotated"
            break
    if mol is None:
        m = Chem.MolFromSmiles(con)
        if m is None:
            return con, {"reason": "parse_fail"}
        try:
            isos = list(EnumerateStereoisomers(m, options=StereoEnumerationOptions(maxIsomers=1, tryEmbedding=False)))
            mol = isos[0] if isos else m
        except Exception:
            mol = m
        n_unassigned = len(Chem.FindPotentialStereo(m))
        source = "enumerated_first" if n_unassigned > 1 else "single_element"
    if any(a.GetSymbol() in METALS for a in mol.GetAtoms()):
        return con, {"reason": "metal_complex"}          # ionic Cp/metal fragments cannot be embedded sensibly
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    main = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    n_bh3 = sum(1 for f in frags if f.GetNumAtoms() == 1 and f.GetAtomWithIdx(0).GetSymbol() == "B")
    dropped = len(frags) - 1 - n_bh3                      # counter-ions / solvent fragments other than BH3
    mol = main
    charge = Chem.GetFormalCharge(mol)
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    ps.enforceChirality = True
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=n_confs, params=ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=max(2, n_confs // 2), params=ps))
    if not cids:
        return con, {"reason": "embed_fail"}
    try:
        if AllChem.MMFFHasAllMoleculeParams(mh):
            res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
            ff = "MMFF"
        else:
            res = AllChem.UFFOptimizeMoleculeConfs(mh, maxIters=2000)
            ff = "UFF"
        energies = [e if conv == 0 or np.isfinite(e) else np.inf for conv, e in res]
        best = cids[int(np.argmin(energies))]
    except Exception:
        best, ff = cids[0], "none"
    conflicts = _stereo_conflicts(mol, mh, best)
    pos = mh.GetConformer(best).GetPositions().astype(np.float32)
    nums = np.array([a.GetAtomicNum() for a in mh.GetAtoms()], dtype=np.int64)
    rec = {"reason": "ok", "numbers": nums, "positions": pos, "charge": int(charge), "ff": ff,
           "stereo_source": source, "fragments_dropped": dropped, "stereo_conflicts": conflicts, "boranes_added": 0}
    if n_bh3:
        nB, pB, added = _add_boranes(nums, pos, mh, n_bh3)
        rec.update(numbers=nB, positions=pB, boranes_added=added, numbers_noB=nums, positions_noB=pos)
    return con, rec


def phase_conformers(args):
    reps = representative_smiles(args.data_dir)
    keys = sorted(reps)
    if args.limit:
        keys = keys[: args.limit]
    cache = os.path.join(args.out_dir, "conformers.pkl")
    done = {}
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            done = pickle.load(fh)
        print(f"resuming: {len(done):,} cached")
    todo = [(k, reps[k], args.n_confs, args.seed) for k in keys if k not in done]
    print(f"{len(keys):,} connectivities, {len(todo):,} to embed with {args.n_jobs} workers")
    t = time.time()
    with Pool(args.n_jobs) as p:
        for i, (k, r) in enumerate(p.imap_unordered(_prepare, todo, chunksize=16)):
            done[k] = r
            if (i + 1) % 5000 == 0:
                with open(cache, "wb") as fh:
                    pickle.dump(done, fh)
                print(f"  {i + 1:,}/{len(todo):,}  {time.time() - t:.0f}s", flush=True)
    with open(cache, "wb") as fh:
        pickle.dump(done, fh)
    rs = Counter(v["reason"] for v in done.values())
    ok = [v for v in done.values() if v["reason"] == "ok"]
    print(f"conformers: {dict(rs)}")
    if ok:
        print(f"  stereo source: {dict(Counter(v['stereo_source'] for v in ok))}")
        print(f"  force field: {dict(Counter(v['ff'] for v in ok))}; non-BH3 fragments dropped in "
              f"{sum(v['fragments_dropped'] > 0 for v in ok):,}; BH3 re-attached in "
              f"{sum(v['boranes_added'] > 0 for v in ok):,} molecules")
        bad = sum(v["stereo_conflicts"] > 0 for v in ok)
        print(f"  3D structures contradicting the requested configuration: {bad:,} of {len(ok):,} "
              "(centres RDKit cannot perceive from 3D, e.g. P(III), are not counted)")


# ---------------------------------------------------------------------------------------------- embed
class _MockCalculator:
    """TEST ONLY: a deterministic stand-in with a reflection-odd part (signed triple products), used to
    exercise the pipeline without Rem3Di weights. Never use its output for results."""

    def __init__(self, dim=64, seed=0):
        self.W = np.random.default_rng(seed).normal(size=(4, dim)).astype(np.float32)

    def embed_atoms(self, atoms, total_charge=0.0, multiplicity=1.0):
        out = []
        for a in atoms:
            x = a.get_positions() - a.get_positions().mean(0)
            z = a.get_atomic_numbers()
            heavy = x[z > 1]
            d = np.linalg.norm(heavy[:, None] - heavy[None], axis=-1)
            tp = 0.0
            if len(heavy) >= 4:
                idx = np.argsort(d.sum(1))[:4]
                v = heavy[idx[1:]] - heavy[idx[0]]
                tp = float(np.dot(v[0], np.cross(v[1], v[2])))
            f = np.array([d.mean(), d.std(), len(heavy), tp], np.float32)
            out.append(np.tanh(f @ self.W / 10))
        return np.stack(out)


def phase_embed(args):
    with open(os.path.join(args.out_dir, "conformers.pkl"), "rb") as fh:
        confs = pickle.load(fh)
    from ase import Atoms
    if args.mock:
        print("!!! --mock: using a FAKE descriptor to test plumbing. Do not report these numbers. !!!")
        calc = _MockCalculator()
    else:
        from remedi.evaluation.benchmark.descriptors import RemediCalculator
        calc = RemediCalculator(model_dir=args.model_dir, batch_size=args.batch_size, device=args.device,
                                mace_model_path=args.mace_model_path)
    ok = {k: v for k, v in confs.items() if v["reason"] == "ok"}
    by_charge = {}
    for k, v in ok.items():
        by_charge.setdefault(v["charge"], []).append(k)
    feats, fail = {}, Counter()
    t = time.time()
    for q, keys in sorted(by_charge.items()):
        for s in range(0, len(keys), args.chunk):
            kk = keys[s: s + args.chunk]
            A = [Atoms(numbers=ok[k]["numbers"], positions=ok[k]["positions"]) for k in kk]
            M = [Atoms(numbers=ok[k]["numbers"], positions=ok[k]["positions"] * np.array([1, 1, -1], np.float32))
                 for k in kk]
            try:
                D = calc.embed_atoms(A, total_charge=float(q))
                Dm = calc.embed_atoms(M, total_charge=float(q))
                for k, d, dm in zip(kk, D, Dm):
                    feats[k] = (d, dm)
            except Exception as e:  # isolate the offending molecules (e.g. element outside the backbone)
                print(f"  chunk failed ({type(e).__name__}: {str(e)[:120]}) -> per-molecule fallback")
                for k, a, m in zip(kk, A, M):
                    try:
                        feats[k] = (calc.embed_atoms([a], total_charge=float(q))[0],
                                    calc.embed_atoms([m], total_charge=float(q))[0])
                        continue
                    except Exception as e2:
                        err = type(e2).__name__
                    if "positions_noB" in ok[k]:          # boron outside the backbone? retry without BH3
                        try:
                            p0 = ok[k]["positions_noB"]
                            a0 = Atoms(numbers=ok[k]["numbers_noB"], positions=p0)
                            m0 = Atoms(numbers=ok[k]["numbers_noB"], positions=p0 * np.array([1, 1, -1], np.float32))
                            feats[k] = (calc.embed_atoms([a0], total_charge=float(q))[0],
                                        calc.embed_atoms([m0], total_charge=float(q))[0])
                            confs[k]["reason"] = "ok_boranes_dropped"
                            continue
                        except Exception as e3:
                            err = type(e3).__name__
                    fail[err] += 1
                    confs[k] = {"reason": f"rem3di_fail:{err}"}
            print(f"  charge {q:+d}: {min(s + args.chunk, len(keys)):,}/{len(keys):,}  {time.time() - t:.0f}s", flush=True)
    if not feats:
        sys.exit("no molecules embedded")
    dim = len(next(iter(feats.values()))[0])
    keys = list(feats)
    D = np.stack([feats[k][0] for k in keys]).astype(np.float32)
    Dm = np.stack([feats[k][1] for k in keys]).astype(np.float32)
    even, oddabs = (D + Dm) / 2, np.abs(D - Dm) / 2
    cols = {"SMILES_no_stereo": keys}
    cols.update({f"r3d_even_{i}": even[:, i] for i in range(dim)})
    if not args.no_odd:
        cols.update({f"r3d_oddabs_{i}": oddabs[:, i] for i in range(dim)})
    df = pd.DataFrame(cols)
    # molecules that failed upstream are written as all-NaN rows so the join is explicit
    missing = [k for k in confs if k not in feats]
    if missing:
        df = pd.concat([df, pd.DataFrame({"SMILES_no_stereo": missing})], ignore_index=True)
    df["_status"] = df["SMILES_no_stereo"].map(lambda k: confs[k]["reason"] if k in confs else "missing")
    df.to_parquet(os.path.join(args.out_dir, "rem3di.parquet"), index=False)
    print(f"rem3di.parquet: {len(keys):,} embedded x {dim} dims ({'even+oddabs' if not args.no_odd else 'even'}); "
          f"status: {dict(Counter(df['_status']))}; failures: {dict(fail)}")
    _odd_sanity(keys, oddabs)


def _odd_sanity(keys, oddabs):
    """The odd part should be larger for molecules with stereogenic elements than for those without."""
    import stereo_elements as se
    has = []
    for k in keys:
        f, _, _ = se.featurize(k)
        has.append(f["se_n_elements_total"] - f["se_n_ez"] > 0 if np.isfinite(f["se_n_elements_total"]) else False)
    has = np.array(has)
    norm = np.linalg.norm(oddabs, axis=1)
    if has.any() and (~has).any():
        print(f"  odd-part norm, median: with stereo elements {np.median(norm[has]):.4g} (n={has.sum():,}) vs "
              f"without {np.median(norm[~has]):.4g} (n={(~has).sum():,}). Achiral molecules are not exactly 0 "
              "because a single conformer can itself be chiral.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--phase", choices=["conformers", "embed", "all"], default="all")
    ap.add_argument("--n-confs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model-dir")
    ap.add_argument("--mace-model-path")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--no-odd", action="store_true", help="write only the reflection-even part")
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.phase in ("conformers", "all"):
        phase_conformers(args)
    if args.phase in ("embed", "all"):
        if not args.mock and not args.model_dir:
            sys.exit("--model-dir is required for the embed phase")
        phase_embed(args)


if __name__ == "__main__":
    main()
