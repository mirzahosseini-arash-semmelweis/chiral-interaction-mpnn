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


def helix_frame(amap, X):
    """Origin, unit axis and an orthonormal pair across the axis, from the backbone atoms."""
    bb = [i for i in amap.get("backbone", []) if i < len(X)]
    P = X[bb] if len(bb) >= 6 else X
    p0 = P.mean(0)
    u = np.linalg.svd(P - p0, full_matrices=False)[2][0]
    v = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(v) < 1e-6:
        v = np.cross(u, [0.0, 1.0, 0.0])
    v /= np.linalg.norm(v)
    return p0, u, v, np.cross(u, v)


def find_sites(amap, X, central_idx, n_sites, box_edge, clearance, separation, min_contacts):
    """Groove pockets on the polymer surface, found rather than assumed.

    The whole-central-region box spans several grooves at once, so the search starts each run somewhere else
    on the polymer and the scores of two runs are not measuring the same thing. A site box is one pocket.

    Sites are NOT defined as a window of consecutive residues: one helical turn's side chains point in every
    radial direction, so their centroid sits on the helix axis, inside the polymer. Instead, candidate centres
    are sampled on a cylindrical grid over the central band, then kept if a ligand atom could sit there
    (nothing closer than `clearance`) and the spot is enclosed by the polymer (at least `min_contacts` heavy
    atoms within 8 A). Survivors are ranked by enclosure and thinned to one per `separation` A.
    """
    p0, u, v, w = helix_frame(amap, X)
    heavy = X[central_idx]
    t_all = (heavy - p0) @ u
    r_all = np.linalg.norm((heavy - p0) - np.outer(t_all, u), axis=1)
    r_max = float(np.percentile(r_all, 95))
    t_lo, t_hi = float(np.percentile(t_all, 10)), float(np.percentile(t_all, 90))
    cands = []
    for t in np.arange(t_lo, t_hi + 1e-9, 2.5):
        for frac in (0.70, 0.85, 1.00):
            for th in np.arange(0, 2 * np.pi, np.pi / 12):
                cands.append(p0 + t * u + r_max * frac * (np.cos(th) * v + np.sin(th) * w))
    C = np.array(cands)
    d = np.linalg.norm(C[:, None, :] - X[None, :, :], axis=2)      # candidates x receptor atoms
    clear = d.min(1)
    contacts = (d < 8.0).sum(1)
    keep = np.where((clear >= clearance) & (contacts >= min_contacts))[0]
    order = keep[np.argsort(-contacts[keep])]
    chosen = []
    for i in order:
        if all(np.linalg.norm(C[i] - C[j]) >= separation for j in chosen):
            chosen.append(i)
        if len(chosen) >= n_sites:
            break
    sites = []
    for k, i in enumerate(chosen):
        c = C[i]
        t = float((c - p0) @ u)
        # how much of the box a ligand could actually occupy. A box centred in the groove shell also covers
        # polymer, and a box with little open volume starves the search however well placed its centre is.
        g = np.arange(-box_edge / 2 + 0.75, box_edge / 2, 1.5)
        G = c + np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        dg = np.linalg.norm(G[:, None, :] - X[None, :, :], axis=2).min(1)
        open_frac = float((dg >= 2.8).mean())
        sites.append({"site_id": f"s{k}", "open_volume_A3": round(open_frac * box_edge ** 3, 0),
                      "open_fraction": round(open_frac, 3), "center": [round(float(x), 3) for x in c],
                      "size": [round(float(box_edge), 3)] * 3,
                      "center_mirror": [round(float(c[0]), 3), round(float(c[1]), 3), round(float(-c[2]), 3)],
                      "n_atoms_within_8A": int(contacts[i]), "clearance_A": round(float(clear[i]), 2),
                      "radius_A": round(float(np.linalg.norm((c - p0) - t * u)), 2),
                      "axial_position_A": round(t, 2)})
    return sites, {"n_candidates": len(C), "n_passing": int(len(keep)), "n_sites": len(sites),
                   "radius_95pct_A": round(r_max, 2), "axial_band_A": round(t_hi - t_lo, 2),
                   "contacts_range": [int(contacts[keep].min()), int(contacts[keep].max())] if len(keep) else None}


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
    ap.add_argument("--sites", type=int, default=0,
                    help="number of single-groove site boxes to find per snapshot (0 = whole-central-region box "
                         "only, the original behaviour). Try 4: dock.py then runs each site separately, so the "
                         "search samples one pocket at a time instead of wandering the whole polymer.")
    ap.add_argument("--site-box", type=float, default=15.0, help="A, edge of each single-site box")
    ap.add_argument("--site-clearance", type=float, default=3.0,
                    help="A, a site centre must be at least this far from every receptor atom")
    ap.add_argument("--site-separation", type=float, default=7.0, help="A, minimum distance between sites")
    ap.add_argument("--site-min-contacts", type=int, default=60,
                    help="receptor heavy atoms within 8 A for a spot to count as enclosed by the polymer")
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
        srep = {}
        if args.sites > 0:
            sites, srep = find_sites(amap, X, idx, args.sites, args.site_box, args.site_clearance,
                                     args.site_separation, args.site_min_contacts)
            boxes[sname]["sites"] = sites
        rep["snapshots"].append({"name": sname, "n_receptor_atoms_pdbqt": n_at, "n_atoms_sdf": mol.GetNumAtoms(),
                                 "box_volume_A3": round(float(np.prod(size)), 0), "population": pops.get(sname),
                                 **({"site_search": srep} if srep else {})})
    ok = [s for s in rep["snapshots"] if "error" not in s]
    if args.sites > 0:
        rep["site_settings"] = {"n_requested": args.sites, "box_edge_A": args.site_box,
                                "clearance_A": args.site_clearance, "separation_A": args.site_separation,
                                "min_contacts": args.site_min_contacts}
        rep["sites_per_snapshot"] = [len(boxes[s["name"]].get("sites", [])) for s in ok]
    with open(os.path.join(out, "boxes.json"), "w") as fh:
        json.dump(boxes, fh, indent=2)
    with open(os.path.join(out, "receptor_prep.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    v = [s["box_volume_A3"] for s in ok]
    print(f"{name}: {len(ok)} snapshots -> {out}")
    print(f"  central residues {rep['snapshots'] and boxes[ok[0]['name']]['central_residues']}, "
          f"receptor atoms {ok[0]['n_receptor_atoms_pdbqt']} of {ok[0]['n_atoms_sdf']} (non-polar H merged)")
    print(f"  box volume {min(v):.0f}-{max(v):.0f} A^3; sizes e.g. {boxes[ok[0]['name']]['size']}")
    if max(v) > 30000:
        print("  NOTE: a box this large needs high exhaustiveness; consider a smaller --margin")
    if args.sites > 0:
        found = rep["sites_per_snapshot"]
        site_v = args.site_box ** 3
        print(f"  single-site boxes: {min(found)}-{max(found)} per snapshot (asked for {args.sites}), "
              f"{args.site_box:.0f} A cube = {site_v:.0f} A^3, {max(v) / site_v:.1f}x smaller than the "
              f"whole-region box")
        s0 = rep["snapshots"][0].get("site_search", {})
        if s0:
            print(f"  site search on {ok[0]['name']}: {s0['n_passing']} of {s0['n_candidates']} candidate spots "
                  f"were open and enclosed; polymer radius {s0['radius_95pct_A']} A, "
                  f"central band {s0['axial_band_A']} A")
        for st in boxes[ok[0]["name"]].get("sites", []):
            print(f"    {st['site_id']}: r={st['radius_A']} A, axial={st['axial_position_A']} A, "
                  f"{st['n_atoms_within_8A']} atoms within 8 A, clearance {st['clearance_A']} A, "
                  f"open volume {st['open_volume_A3']:.0f} A^3 ({st['open_fraction']:.0%} of the box)")
        thin = [st["site_id"] for s in ok for st in boxes[s["name"]].get("sites", [])
                if st["open_volume_A3"] < 400]
        if thin:
            print(f"  WARNING: {len(thin)} site box(es) have under 400 A^3 of open volume, which is less than a "
                  f"drug-sized ligand needs. Raise --site-box or lower --site-min-contacts so centres sit "
                  f"further out of the polymer.")
        if min(found) < args.sites:
            print(f"  NOTE: fewer sites than asked for on some snapshots; lower --site-min-contacts or "
                  f"--site-separation if you want more")
        if min(found) == 0:
            print("  WARNING: no sites found. The clearance or contact thresholds are too strict for this "
                  "structure; re-run with --site-min-contacts 40")


if __name__ == "__main__":
    main()
