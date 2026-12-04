#!/usr/bin/env python3
"""
check_rem3di_chirality.py — is the Rem3Di chiral (pseudoscalar) path active in this checkpoint + backbone?
Run in the Rem3Di environment (.venv312). Takes a minute or two.

1. Prints the config lines that control the chiral path (pseudoscalars, pseudoscalar_dimension,
   chiral_embedding_dimension) and the MACE model path the checkpoint was trained with.
2. Embeds a rigid chiral molecule ((1R)-camphor) and an achiral control (toluene), each as built, rotated
   (proper rotation) and mirrored (z -> -z). Rotation must not change the descriptor; with an active chiral
   path, mirroring the chiral molecule must change it far more than rotation does.

Usage:
  python check_rem3di_chirality.py --model-dir "rem3di-polar\\exp138\\polar" --mace-model-path "MACE-POLAR-1-M.model"
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np

KEYS = re.compile(r"pseudoscalar|chiral|mace|model_path", re.I)
MOLS = {"(1R)-camphor (chiral, rigid)": "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2", "toluene (achiral control)": "Cc1ccccc1"}



def _allow_slice_in_checkpoints():
    """PyTorch >= 2.6 loads with weights_only=True, and Rem3Di checkpoints contain plain `slice` objects.
    Allowlisting that builtin keeps the restricted loader. Do NOT switch to weights_only=False for a third-party
    checkpoint: that permits arbitrary code execution. If another global is reported, send the message instead."""
    try:
        import torch
        if hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([slice])
    except Exception:
        pass

def scan_config(model_dir):
    print(f"== config files under {model_dir}")
    found = False
    for root, _, files in os.walk(model_dir):
        for f in files:
            if f.lower().endswith((".yaml", ".yml", ".json")):
                path = os.path.join(root, f)
                try:
                    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
                except OSError:
                    continue
                hits = [ln.rstrip() for ln in lines if KEYS.search(ln)]
                if hits:
                    found = True
                    print(f"  {os.path.relpath(path, model_dir)}")
                    for h in hits[:25]:
                        print(f"     {h.strip()[:150]}")
    if not found:
        print("  no matching keys found")


def conformer(smi, seed=7):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    AllChem.EmbedMolecule(m, ps)
    AllChem.MMFFOptimizeMolecule(m)
    return np.array([a.GetAtomicNum() for a in m.GetAtoms()]), m.GetConformer().GetPositions()


def random_rotation(seed=0):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1                      # proper rotation only
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--mace-model-path", default=None)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    scan_config(args.model_dir)

    from ase import Atoms
    if args.mock:
        from featurize_rem3di import _MockCalculator
        calc = _MockCalculator()
    else:
        _allow_slice_in_checkpoints()
        from remedi.evaluation.benchmark.descriptors import RemediCalculator
        calc = RemediCalculator(model_dir=args.model_dir, device=args.device, mace_model_path=args.mace_model_path)
    R = random_rotation()
    res = {}
    print("\n== descriptor change, relative to |D|")
    for name, smi in MOLS.items():
        z, x = conformer(smi)
        x = x - x.mean(0)
        variants = [Atoms(numbers=z, positions=x), Atoms(numbers=z, positions=x @ R.T),
                    Atoms(numbers=z, positions=x * np.array([1, 1, -1]))]
        D = np.asarray(calc.embed_atoms(variants), dtype=np.float64)
        nrm = np.linalg.norm(D[0])
        rot, mir = np.linalg.norm(D[1] - D[0]) / nrm, np.linalg.norm(D[2] - D[0]) / nrm
        res[name] = (rot, mir)
        print(f"  {name:30s} rotated: {rot:.2e}   mirrored: {mir:.2e}")
    rot_c, mir_c = res["(1R)-camphor (chiral, rigid)"]
    noise = max(rot_c, res["toluene (achiral control)"][0], 1e-7)
    print("\n== verdict")
    if mir_c > 100 * noise and mir_c > 1e-4:
        print("  ACTIVE: mirroring a chiral molecule changes the descriptor far more than rotating it.")
    else:
        print("  INACTIVE: mirroring changes the descriptor no more than rotation (numerical noise).\n"
              "  If the config shows pseudoscalars: false or a zero chiral/pseudoscalar dimension, this checkpoint\n"
              "  has no chiral path and no argument will add one: you need a checkpoint trained with it.\n"
              "  If those settings are on, compare the MACE model path in the config with the backbone you passed:\n"
              "  the chiral path needs l>=1 features from the backbone it was trained with.")


if __name__ == "__main__":
    main()
