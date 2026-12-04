#!/usr/bin/env python3
"""
prep_receptor.py — turn MD snapshots into rigid docking receptors, a docking box, and a mirrored control.

For each snapshot from md_receptor.py:
  <name>.pdbqt         rigid receptor (Meeko atom typing, non-polar H merged, polar H kept as HD)
  <name>_mirror.pdbqt  the same receptor reflected through z, for gate 0a

Why the mirror: Vina-family scoring functions are built from distances and atom types, so they are blind to
reflection. Docking enantiomer A into the mirrored receptor is therefore the same physical problem as docking
enantiomer B into the real one, and any score difference between those two runs is pure search noise. That
gives a noise floor to compare the real DDG against, measured with the actual engine and settings.

The docking box is centred on the central residues of the helix (the ends are capped and excluded) and sized
to cover the groove plus --margin. Analysis later uses the snapshot SDF and atoms.json, not the PDBQT, so no
index mapping between them is needed.

Writes under --out/<POLYMER>/: the PDBQT files, boxes.json, receptor_prep.json

Usage:
  python prep_receptor.py --md md/ADMPC --out receptors_dock --name ADMPC
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
MIRROR = np.array([1.0, 1.0, -1.0])


def receptor_pdbqt(mol):
    """Rigid-receptor PDBQT: Meeko's typing, with the torsion tree stripped."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    setups = MoleculePreparation(rigid_macrocycles=True).prepare(mol)
    txt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise RuntimeError(f"Meeko could not write the receptor: {err}")
    out, serial = [], 0
    for ln in txt.splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            serial += 1
            out.append(f"ATOM  {serial:5d}" + ln[11:])
    return "\n".join(out) + "\n", serial


def mirror_pdbqt(txt):
    out = []
    for ln in txt.splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            z = -float(ln[46:54])
            out.append(ln[:46] + f"{z:8.3f}" + ln[54:])
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


def central_atoms(amap, mol):
    n = amap["n_residues"]
    cen = list(range(max(1, n // 2 - 3), min(n - 1, n // 2 + 3)))
    idx = [i for i in range(mol.GetNumAtoms())
           if amap["res"][i] in cen and mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    return cen, idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", required=True, help="md_receptor output dir, e.g. md/ADMPC")
    ap.add_argument("--out", default="receptors_dock")
    ap.add_argument("--name", default=None, help="label (default: basename of --md)")
    ap.add_argument("--margin", type=float, default=6.0, help="A added around the central-residue extent")
    ap.add_argument("--max-box", type=float, default=34.0, help="A, cap on each box edge")
    args = ap.parse_args()
    name = args.name or os.path.basename(os.path.normpath(args.md))
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    amap = json.load(open(os.path.join(args.md, "atoms.json")))
    snaps = sorted(glob.glob(os.path.join(args.md, "snapshots", "*.sdf")))
    if not snaps:
        sys.exit(f"no snapshots in {args.md}/snapshots")
    qc_path = os.path.join(args.md, "qc.json")
    pops = {}
    if os.path.exists(qc_path):
        pops = {s["name"]: s["population"] for s in json.load(open(qc_path)).get("snapshots", [])}

    boxes, rep = {}, {"name": name, "md": args.md, "snapshots": [], "n_residues": amap["n_residues"]}
    for path in snaps:
        sname = os.path.splitext(os.path.basename(path))[0]
        mol = Chem.MolFromMolFile(path, removeHs=False)
        if mol is None:
            rep["snapshots"].append({"name": sname, "error": "could not read SDF"})
            continue
        cen, idx = central_atoms(amap, mol)
        X = mol.GetConformer().GetPositions()
        P = X[idx]
        centre = P.mean(0)
        size = np.minimum(P.max(0) - P.min(0) + args.margin, args.max_box)
        txt, n_at = receptor_pdbqt(mol)
        open(os.path.join(out, sname + ".pdbqt"), "w").write(txt)
        open(os.path.join(out, sname + "_mirror.pdbqt"), "w").write(mirror_pdbqt(txt))
        boxes[sname] = {"center": [round(float(c), 3) for c in centre],
                        "size": [round(float(s), 3) for s in size],
                        "center_mirror": [round(float(centre[0]), 3), round(float(centre[1]), 3), round(float(-centre[2]), 3)],
                        "sdf": os.path.abspath(path), "central_residues": cen,
                        "population": pops.get(sname)}
        rep["snapshots"].append({"name": sname, "n_receptor_atoms_pdbqt": n_at, "n_atoms_sdf": mol.GetNumAtoms(),
                                 "box_volume_A3": round(float(np.prod(size)), 0), "population": pops.get(sname)})
    with open(os.path.join(out, "boxes.json"), "w") as fh:
        json.dump(boxes, fh, indent=2)
    with open(os.path.join(out, "receptor_prep.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    ok = [s for s in rep["snapshots"] if "error" not in s]
    v = [s["box_volume_A3"] for s in ok]
    print(f"{name}: {len(ok)} snapshots -> {out}")
    print(f"  central residues {rep['snapshots'] and boxes[ok[0]['name']]['central_residues']}, "
          f"receptor atoms {ok[0]['n_receptor_atoms_pdbqt']} of {ok[0]['n_atoms_sdf']} (non-polar H merged)")
    print(f"  box volume {min(v):.0f}-{max(v):.0f} A^3; sizes e.g. {boxes[ok[0]['name']]['size']}")
    if max(v) > 30000:
        print("  NOTE: a box this large needs high exhaustiveness; consider a smaller --margin")


if __name__ == "__main__":
    main()
