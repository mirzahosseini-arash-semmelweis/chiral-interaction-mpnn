"""
stereo_elements.py — detection and description of stereogenic elements from molecular CONNECTIVITY.

Why this exists
---------------
RDKit's FindPotentialStereo finds tetrahedral centres and stereo double bonds, but finds nothing for
biaryl, C–N or other atropisomeric axes, nothing for planar chirality, and treats allenes only as two
double bonds. Your dataset is rich in axial chirality, so this module adds its own heuristic detectors.

Everything here is computed from the stereo-STRIPPED connectivity, so the output is identical for an
enantiomer, its mirror image, and an unannotated copy of the same molecule. That makes it safe for the
Dataset A targets (which are symmetric in the two enantiomers) and immune to the annotation-status /
provenance shortcut.

Heuristics (deliberately simple, all tunable below):
  tetrahedral : RDKit potential tetrahedral centres (C, P, S, N, Si, B, ...).
  axial       : non-ring single bond between two trigonal (sp2/aromatic) atoms, at least one aromatic,
                with >= MIN_ORTHO_TOTAL ortho-type substituents across both ends AND both ends
                desymmetrised (the two flanking branches on each end are topologically inequivalent).
                Types: biaryl, aryl_N (anilides, N-aryl heterocycles), aryl_C (aryl ketones/amides/alkenes), N_N.
  allene      : C=C=C with both termini carrying two different substituents.
  planar      : (a) metal present + aromatic ring with >= 2 substituents on inequivalent ring atoms
                    (1,2-/1,3-heterodisubstituted ferrocenes, arene-Cr(CO)3 ...);
                (b) cyclophane-type benzene: >= 2 ring atoms in a bridging ring of size >= 8 plus
                    >= 1 non-bridge substituent.
  EZ          : RDKit potential stereo double bonds, excluding cumulated (allene) bonds.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as rfg

METALS = {"Fe", "Ru", "Os", "Co", "Rh", "Ir", "Ni", "Pd", "Pt", "Cr", "Mo", "W", "Mn", "Re",
          "Ti", "Zr", "Hf", "V", "Cu", "Ag", "Au", "Zn"}
MIN_ORTHO_TOTAL = 3          # classic tri-/tetra-ortho rule for stable atropisomers
BRANCH_CAP = 25              # cap for branch-size BFS
ENV_RADIUS = 2
ENV_BITS = {"tetra": 512, "axial": 256, "planar": 128, "ez": 128}

_GENS = {k: rfg.GetMorganGenerator(radius=ENV_RADIUS, fpSize=n) for k, n in ENV_BITS.items()}


# ----------------------------------------------------------------------------------------------
def _branch_size(mol, start: int, blocked: int, cap: int = BRANCH_CAP) -> int:
    """Heavy atoms reachable from `start` without passing through `blocked` (capped)."""
    seen = {blocked, start}
    q = deque([start])
    n = 1
    while q and n < cap:
        a = mol.GetAtomWithIdx(q.popleft())
        for nb in a.GetNeighbors():
            j = nb.GetIdx()
            if j not in seen:
                seen.add(j)
                q.append(j)
                n += 1
    return n


def _radius2_heavy(mol, root: int, exclude: set[int]) -> int:
    """Heavy atoms within 2 bonds of `root`, not entering `exclude` (a crude bulk proxy)."""
    seen = set(exclude) | {root}
    frontier = [root]
    n = 1
    for _ in range(2):
        nxt = []
        for i in frontier:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                j = nb.GetIdx()
                if j not in seen:
                    seen.add(j)
                    nxt.append(j)
                    n += 1
        frontier = nxt
    return n


def _smallest_ring_with(ri, a: int, b: int):
    best = None
    for ring in ri.AtomRings():
        if a in ring and b in ring and (best is None or len(ring) < len(best)):
            best = ring
    return set(best) if best else set()


def _is_carboxyl_like(c) -> bool:
    """C(=O)O– (acid/ester) or C(=O)halide: carbonyl carbon whose other branch is single-bonded O or halogen."""
    has_dO = any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(c).GetSymbol() == "O" for b in c.GetBonds())
    has_sO = any(b.GetBondType() == Chem.BondType.SINGLE and b.GetOtherAtom(c).GetSymbol() in ("O", "F", "Cl", "Br")
                 for b in c.GetBonds())
    return has_dO and has_sO


def _is_trigonal(atom) -> bool:
    return atom.GetIsAromatic() or atom.GetHybridization() == Chem.HybridizationType.SP2


# ----------------------------------------------------------------------------------------------
def detect(mol) -> dict:
    """Return stereogenic elements: lists of dicts per type."""
    ri = mol.GetRingInfo()
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    out = {"tetra": [], "axial": [], "allene": [], "planar": [], "ez": []}

    # --- RDKit potential stereo: tetrahedral + double bonds
    try:
        si = Chem.FindPotentialStereo(mol, cleanIt=True, flagPossible=True)
    except Exception:
        si = []
    cumulated = {a.GetIdx() for a in mol.GetAtoms()
                 if sum(1 for b in a.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE) >= 2}
    for s in si:
        t = str(s.type)
        if "Atom_Tetrahedral" in t:
            out["tetra"].append(_describe_tetra(mol, s.centeredOn))
        elif "Bond_Double" in t:
            b = mol.GetBondWithIdx(s.centeredOn)
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i in cumulated or j in cumulated:
                continue  # allene double bond -> handled as an allene below
            out["ez"].append({"atoms": [i, j]})

    # --- axial: hindered single bonds
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if not (_is_trigonal(a1) and _is_trigonal(a2)):
            continue
        if not (a1.GetIsAromatic() or a2.GetIsAromatic()):
            continue
        ax = _describe_axis(mol, ri, ranks, a1, a2)
        if ax is not None:
            out["axial"].append(ax)

    # --- allenes
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C" or a.GetDegree() != 2:
            continue
        dbs = [b for b in a.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
        if len(dbs) != 2:
            continue
        termini = [b.GetOtherAtom(a) for b in dbs]
        if all(_terminus_desymmetrised(t, a.GetIdx(), ranks) for t in termini):
            out["allene"].append({"atoms": [termini[0].GetIdx(), a.GetIdx(), termini[1].GetIdx()]})

    # --- planar chirality
    has_metal = any(at.GetSymbol() in METALS for at in mol.GetAtoms())
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6) or not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        rs = set(ring)
        subst, bridged = [], []
        for i in ring:
            at = mol.GetAtomWithIdx(i)
            exo = [nb for nb in at.GetNeighbors() if nb.GetIdx() not in rs and nb.GetSymbol() not in METALS]
            if not exo:
                continue
            # a bridge = exocyclic NON-aromatic atom that itself sits in a ring of size >= 8 (cyclophane strap);
            # fused aromatic neighbours (naphthalene etc.) are neither bridges nor substituents
            is_bridge = any((not x.GetIsAromatic()) and any(x.GetIdx() in r2 and len(r2) >= 8 for r2 in ri.AtomRings())
                            for x in exo)
            is_fused = all(x.GetIsAromatic() and x.IsInRing() for x in exo)
            if is_bridge:
                bridged.append(i)
            elif not is_fused:
                subst.append(i)
        kind = None
        if has_metal and len(subst) >= 2 and len({ranks[i] for i in subst}) >= 2:
            kind = "metallocene_arene"
        elif len(bridged) >= 2 and len(subst) >= 1:
            kind = "cyclophane"
        if kind:
            out["planar"].append({"atoms": list(ring), "kind": kind, "n_subst": len(subst)})
    return out


def _terminus_desymmetrised(t, central: int, ranks) -> bool:
    others = [nb.GetIdx() for nb in t.GetNeighbors() if nb.GetIdx() != central]
    nH = t.GetTotalNumHs()
    if nH >= 2:
        return False
    if nH == 1:
        return len(others) == 1
    return len(others) == 2 and ranks[others[0]] != ranks[others[1]]


def _describe_tetra(mol, c: int) -> dict:
    at = mol.GetAtomWithIdx(c)
    nbrs = [nb.GetIdx() for nb in at.GetNeighbors()]
    sizes = sorted((_branch_size(mol, n, c) for n in nbrs), reverse=True)
    sizes = (sizes + [0, 0, 0, 0])[:4]       # implicit H / lone pair -> 0
    hbd = any(mol.GetAtomWithIdx(n).GetSymbol() in ("O", "N") and mol.GetAtomWithIdx(n).GetTotalNumHs() > 0
              for n in nbrs)
    return {"atoms": [c], "elem": at.GetAtomicNum(), "sizes": sizes,
            "n_arom": sum(mol.GetAtomWithIdx(n).GetIsAromatic() for n in nbrs),
            "n_hetero": sum(mol.GetAtomWithIdx(n).GetAtomicNum() not in (1, 6) for n in nbrs),
            "hbd_adjacent": int(hbd), "in_ring": int(at.IsInRing())}


def _end_info(mol, ri, ranks, e, p):
    """Ortho-type substituents and desymmetrisation for one end `e` of axis e–p."""
    branches = [nb for nb in e.GetNeighbors() if nb.GetIdx() != p.GetIdx()]
    nH = e.GetTotalNumHs()
    if len(branches) + nH != 2 or nH >= 2:
        return None            # e.g. Ar–NH2, Ar–CH=: an end with two H cannot carry a stereogenic axis
    if nH == 1:
        desym = True
    else:
        desym = ranks[branches[0].GetIdx()] != ranks[branches[1].GetIdx()]
    n_ortho, bulk, hbd = 0, 0, 0
    if e.GetIsAromatic():
        for o in branches:                       # ring neighbours of the axis atom
            ring = _smallest_ring_with(ri, e.GetIdx(), o.GetIdx())
            ext = [x for x in o.GetNeighbors() if x.GetIdx() != e.GetIdx() and x.GetIdx() not in ring]
            if ext:
                n_ortho += 1
                for x in ext:
                    bulk += _radius2_heavy(mol, x.GetIdx(), ring | {o.GetIdx()})
                    hbd |= int(x.GetSymbol() in ("O", "N") and x.GetTotalNumHs() > 0)
    else:                                         # trigonal non-aromatic end: flanking atoms are "ortho"
        for o in branches:
            n_ortho += 1
            bulk += _radius2_heavy(mol, o.GetIdx(), {e.GetIdx()})
            hbd |= int(o.GetSymbol() in ("O", "N") and o.GetTotalNumHs() > 0)
    fused = int(e.GetIsAromatic() and any(ri.NumAtomRings(o.GetIdx()) > 1 for o in branches))
    return {"desym": desym, "n_ortho": n_ortho, "bulk": bulk, "hbd": hbd, "fused": fused}


def _describe_axis(mol, ri, ranks, a1, a2):
    i1 = _end_info(mol, ri, ranks, a1, a2)
    i2 = _end_info(mol, ri, ranks, a2, a1)
    if i1 is None or i2 is None:
        return None
    n_ortho = i1["n_ortho"] + i2["n_ortho"]
    if n_ortho < MIN_ORTHO_TOTAL or not (i1["desym"] and i2["desym"]):
        return None
    ar1, ar2 = a1.GetIsAromatic(), a2.GetIsAromatic()
    s1, s2 = a1.GetSymbol(), a2.GetSymbol()
    if ar1 and ar2:
        typ = "aryl_N" if "N" in (s1, s2) else "biaryl"     # N-aryl heteroaromatics (quinazolinones…) are C–N axes
    else:
        # one aromatic end (aryl) + one trigonal non-aromatic end (x)
        aryl, x, ia, ix = (a1, a2, i1, i2) if ar1 else (a2, a1, i2, i1)
        heavy_x = [nb for nb in x.GetNeighbors() if nb.GetIdx() != aryl.GetIdx()]
        if len(heavy_x) < 2:
            return None                                   # e.g. aryl–CH=CH2, aryl–NH–R: no hindered axis
        if all(nb.GetDegree() == 1 for nb in heavy_x) and len({nb.GetSymbol() for nb in heavy_x}) == 1:
            return None                                   # NO2, CO2-: the two terminal atoms are resonance-equivalent
        if x.GetSymbol() == "N":
            typ = "aryl_N"
            # N-aryl lactams / quinazolinones can be atropisomeric with ONE ortho group; open anilides need two
            need = 1 if x.IsInRing() else 2
            if ia["n_ortho"] < need:
                return None
        elif x.GetSymbol() == "C":
            typ = "aryl_C"
            if ia["n_ortho"] < 2:
                return None                               # both ortho positions of the aryl must be substituted
            if _is_carboxyl_like(x):
                return None                               # Ar–COOH / Ar–COOR rotate freely
        else:
            typ = "other"
            if ia["n_ortho"] < 2:
                return None
    return {"atoms": [a1.GetIdx(), a2.GetIdx()], "type": typ, "n_ortho": n_ortho,
            "bulk": i1["bulk"] + i2["bulk"], "hbd_ortho": i1["hbd"] | i2["hbd"],
            "fused": i1["fused"] + i2["fused"]}


# ----------------------------------------------------------------------------------------------
SCALAR_COLS = [
    "se_n_tetra", "se_n_tetra_C", "se_n_tetra_hetero", "se_n_tetra_P", "se_n_tetra_S", "se_n_tetra_N",
    "se_tetra_max_branch", "se_tetra_max_gap12", "se_tetra_min_gap12", "se_tetra_mean_gap23",
    "se_tetra_max_arom", "se_tetra_any_hbd", "se_tetra_frac_ring",
    "se_n_axial", "se_n_axial_biaryl", "se_n_axial_arylN", "se_n_axial_arylC", "se_n_axial_other",
    "se_axial_max_ortho", "se_axial_max_bulk", "se_axial_any_hbd", "se_axial_max_fused",
    "se_n_allene", "se_n_planar", "se_n_planar_metal", "se_n_planar_cyclophane",
    "se_n_ez", "se_n_elements_total", "se_n_element_types", "se_has_metal", "se_has_boron", "se_n_fragments",
]


def featurize(smiles_no_stereo: str) -> tuple[dict, dict[str, np.ndarray], dict]:
    """Return (scalar features, env fingerprints per group, raw counts for QA)."""
    mol = Chem.MolFromSmiles(smiles_no_stereo) if isinstance(smiles_no_stereo, str) else None
    if mol is None:
        nan = {c: np.nan for c in SCALAR_COLS}
        return nan, {k: np.zeros(n, np.uint8) for k, n in ENV_BITS.items()}, {"parse_ok": False}
    el = detect(mol)
    T, A = el["tetra"], el["axial"]
    f = dict.fromkeys(SCALAR_COLS, 0.0)
    f["se_n_tetra"] = len(T)
    f["se_n_tetra_C"] = sum(t["elem"] == 6 for t in T)
    f["se_n_tetra_hetero"] = sum(t["elem"] != 6 for t in T)
    f["se_n_tetra_P"] = sum(t["elem"] == 15 for t in T)
    f["se_n_tetra_S"] = sum(t["elem"] == 16 for t in T)
    f["se_n_tetra_N"] = sum(t["elem"] == 7 for t in T)
    if T:
        gaps12 = [t["sizes"][0] - t["sizes"][1] for t in T]
        f["se_tetra_max_branch"] = max(t["sizes"][0] for t in T)
        f["se_tetra_max_gap12"] = max(gaps12)
        f["se_tetra_min_gap12"] = min(gaps12)
        f["se_tetra_mean_gap23"] = float(np.mean([t["sizes"][1] - t["sizes"][2] for t in T]))
        f["se_tetra_max_arom"] = max(t["n_arom"] for t in T)
        f["se_tetra_any_hbd"] = max(t["hbd_adjacent"] for t in T)
        f["se_tetra_frac_ring"] = float(np.mean([t["in_ring"] for t in T]))
    f["se_n_axial"] = len(A)
    for typ, col in [("biaryl", "se_n_axial_biaryl"), ("aryl_N", "se_n_axial_arylN"),
                     ("aryl_C", "se_n_axial_arylC"), ("other", "se_n_axial_other")]:
        f[col] = sum(a["type"] == typ for a in A)
    if A:
        f["se_axial_max_ortho"] = max(a["n_ortho"] for a in A)
        f["se_axial_max_bulk"] = max(a["bulk"] for a in A)
        f["se_axial_any_hbd"] = max(a["hbd_ortho"] for a in A)
        f["se_axial_max_fused"] = max(a["fused"] for a in A)
    f["se_n_allene"] = len(el["allene"])
    f["se_n_planar"] = len(el["planar"])
    f["se_n_planar_metal"] = sum(p["kind"] == "metallocene_arene" for p in el["planar"])
    f["se_n_planar_cyclophane"] = sum(p["kind"] == "cyclophane" for p in el["planar"])
    f["se_n_ez"] = len(el["ez"])
    counts = [len(T), len(A), len(el["allene"]), len(el["planar"]), len(el["ez"])]
    f["se_n_elements_total"] = sum(counts)
    f["se_n_element_types"] = sum(c > 0 for c in counts)
    f["se_has_metal"] = int(any(a.GetSymbol() in METALS for a in mol.GetAtoms()))
    f["se_has_boron"] = int(any(a.GetSymbol() == "B" for a in mol.GetAtoms()))
    f["se_n_fragments"] = len(Chem.GetMolFrags(mol))

    # environment-centred Morgan bits; NOTE: fromAtoms=[] returns the WHOLE-molecule FP, so guard it
    atoms = {"tetra": sorted({i for t in T for i in t["atoms"]}),
             "axial": sorted({i for a in A for i in a["atoms"]} | {i for a in el["allene"] for i in a["atoms"]}),
             "planar": sorted({i for p in el["planar"] for i in p["atoms"]}),
             "ez": sorted({i for e in el["ez"] for i in e["atoms"]})}
    fps = {}
    for k, idx in atoms.items():
        fps[k] = (_GENS[k].GetFingerprintAsNumPy(mol, fromAtoms=idx).astype(np.uint8)
                  if idx else np.zeros(ENV_BITS[k], np.uint8))
    qa = {"parse_ok": True, "n_tetra": len(T), "n_axial": len(A), "n_biaryl": f["se_n_axial_biaryl"],
          "n_allene": len(el["allene"]), "n_planar": len(el["planar"])}
    return f, fps, qa
