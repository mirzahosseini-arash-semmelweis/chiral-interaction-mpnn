#!/usr/bin/env python3
"""
build_helix.py — build fully derivatised polysaccharide CSP oligomers as regular helices.

  ADMPC  amylose tris(3,5-dimethylphenylcarbamate), alpha-(1->4), 12-mer   (AD/AD-H/AD-3, IA)
  CDMPC  cellulose tris(3,5-dimethylphenylcarbamate), beta-(1->4), 9-mer   (OD/OD-H/OD-3, IB)

Method
  1. Residues are assembled with RDKit molzip from a stereo-verified D-glucopyranose template (CIP checked
     against IUPAC alpha/beta-D-glucopyranose), so ring stereochemistry is exact. Caps: O4-methyl at the
     non-reducing end, methyl glycoside at the reducing end (they mimic the next residues).
  2. A derivatised trimer is embedded, the glycosidic dihedrals phi_H = H1-C1-O4'-C4' and psi_H = C1-O4'-C4'-H4'
     are set, and the screw transformation T between consecutive residues is measured. The whole helix is
     generated as T^k applied to one residue, so it is exactly symmetric.
     ADMPC: phi_H = -68.5, psi_H = -42.0 (left-handed 4/3 helix from 2D NOESY + modelling, Yamamoto et al. 2002).
     CDMPC: no published angles; phi_H/psi_H are fitted so that the backbone forms a 3-fold helix with rise
            5.1 A/residue (CTPC SAXS h = 0.51 nm; left-handed 3/2 helix from fibre XRD), with the same reduced
            screw handedness as the ADMPC build (left-handed 4/3 and 3/2 reduce to the same sign).
  3. Carbamate side chains are placed by simulated annealing on torsions of one residue, scored on a
     symmetric 5-residue replicate: steric overlap penalty minus intrachain N-H...O=C hydrogen bonds.
  4. QC: residues per turn, rise, handedness, stereo re-derived from 3D and compared with the topology,
     minimum non-bonded distance, hydrogen bonds.

Outputs (per polymer): <name>.sdf (3D, all H), <name>.pdb (residue-numbered), <name>_build.json (QC).
The structure is a starting model: relax it with md_receptor.py before docking.

Usage:  python build_helix.py --polymer ADMPC --out receptors
        python build_helix.py --polymer CDMPC --out receptors
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdCIPLabeler, rdMolTransforms

RDLogger.DisableLog("rdApp.*")

CARB = "C(=O)Nc9cc(C)cc(C)c9"              # 3,5-dimethylphenylcarbamoyl, attached to a sugar O
CARB_REV = "c9cc(C)cc(C)c9NC(=O)"          # same, written towards the sugar O (for O6, first in the SMILES)
# internal residue: dummy [1*] replaces O1 on C1 (bonds to O4 of the next residue); O4 carries [2*]
TEMPLATE = {
    "alpha": "{O6}[O:16][CH2:6][C@H:5]1[O:15][C@H:1]([1*])[C@H:2]([O:12]{C2})[C@@H:3]([O:13]{C3})[C@@H:4]1[O:14][2*]",
    "beta":  "{O6}[O:16][CH2:6][C@H:5]1[O:15][C@@H:1]([1*])[C@H:2]([O:12]{C2})[C@@H:3]([O:13]{C3})[C@@H:4]1[O:14][2*]",
}
POLYMERS = {
    "ADMPC": {"anomer": "alpha", "n": 12, "phi": -68.5, "psi": -42.0, "fold": 4, "rise": None,
              "resname": "ADM", "note": "left-handed 4/3 helix (2D NOESY + modelling)"},
    "CDMPC": {"anomer": "beta", "n": 9, "phi": None, "psi": None, "fold": 3, "rise": 5.1,
              "resname": "CDM", "note": "left-handed 3/2 helix (CTPC fibre XRD); rise 0.51 nm (CTPC SAXS)"},
}
RADII = {1: 1.10, 6: 1.70, 7: 1.55, 8: 1.52}


# ---------------------------------------------------------------------------------------------- topology
def residue_smiles(anomer, plain=False):
    sub = "" if plain else CARB
    return TEMPLATE[anomer].format(O6="" if plain else CARB_REV, C2=sub, C3=sub)


def build_chain(anomer, n, plain=False):
    """n residues linked C1(r)-O4(r+1), capped; atoms carry props res, tidx (index in the residue template)."""
    frags = []
    for r in range(n):
        m = Chem.MolFromSmiles(residue_smiles(anomer, plain))
        for a in m.GetAtoms():
            a.SetIntProp("res", r)
            a.SetIntProp("tidx", a.GetIdx())
            a.SetIntProp("sug", a.GetAtomMapNum())
            a.SetAtomMapNum(0)
            if a.GetAtomicNum() == 0:          # isotope label per linkage: C1(r) dummy <-> O4(r+1) dummy
                lab = a.GetIsotope()
                a.SetIsotope(10 + r if lab == 1 else 10 + r - 1)
        frags.append(m)
    cap_o4 = Chem.MolFromSmiles("C[9*]")       # non-reducing end: methyl on O4 of residue 0
    cap_c1 = Chem.MolFromSmiles("CO[8*]")      # reducing end: methoxy on C1 of residue n-1
    for cap, res in ((cap_o4, -1), (cap_c1, n)):
        for a in cap.GetAtoms():
            a.SetIntProp("res", res)
            a.SetIntProp("tidx", a.GetIdx())
            a.SetIntProp("sug", 0)
    # relabel the two terminal dummies to match the caps
    for a in frags[0].GetAtoms():
        if a.GetAtomicNum() == 0 and a.GetIsotope() == 9:     # O4 dummy of residue 0 (10 + 0 - 1)
            pass
    combo = frags[0]
    for f in frags[1:] + [cap_o4, cap_c1]:
        combo = Chem.CombineMols(combo, f)
    rw = Chem.RWMol(combo)
    for a in rw.GetAtoms():                    # residue 0's O4 dummy got isotope 9; residue n-1's C1 dummy 10+n-1
        if a.GetAtomicNum() == 0 and a.GetIsotope() == 10 + n - 1 and a.GetIntProp("res") == n - 1:
            a.SetIsotope(8)
    p = Chem.MolzipParams()
    p.label = Chem.MolzipLabel.Isotope
    mol = Chem.molzip(rw.GetMol(), p)
    Chem.SanitizeMol(mol)
    return mol


def atom_lookup(mol):
    return {(a.GetIntProp("res"), a.GetIntProp("tidx")): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}


def sugar_atom(mol, res, sug):
    for a in mol.GetAtoms():
        if a.HasProp("res") and a.GetIntProp("res") == res and a.GetIntProp("sug") == sug and a.GetAtomicNum() > 1:
            return a.GetIdx()
    raise KeyError((res, sug))


def h_on(mol, idx):
    return [n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors() if n.GetAtomicNum() == 1]


RING = (1, 2, 3, 4, 5, 15)                     # C1..C5, O5


# ---------------------------------------------------------------------------------------------- geometry
def kabsch(P, Q):
    """R, t with Q ~ R P + t."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def screw(R, t):
    """Rotation angle (deg, 0..180), unit axis, translation along the axis (signed: + = right-handed)."""
    th = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    u = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    nu = np.linalg.norm(u)
    u = u / nu if nu > 1e-8 else np.array([0, 0, 1.0])
    return th, u, float(t @ u)


def apply(R, t, X, k):
    Y = X.copy()
    if k >= 0:
        for _ in range(k):
            Y = Y @ R.T + t
    else:
        Ri = R.T
        ti = -Ri @ t
        for _ in range(-k):
            Y = Y @ Ri.T + ti
    return Y


CHAIR_SIGNS = (1, -1, 1, -1, 1, -1)                # 4C1 D-gluco ring torsions, O5-C1-C2-C3 ... C5-O5-C1-C2
# (verified: with this pattern beta-D has all five substituents equatorial, alpha-D only O1 axial)
CHAIR_PATH = ((15, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 15), (4, 5, 15, 1), (5, 15, 1, 2))


def ring_torsions(mol, conf, res=0):
    a = {s: sugar_atom(mol, res, s) for s in (1, 2, 3, 4, 5, 15)}
    return [rdMolTransforms.GetDihedralDeg(conf, a[i], a[j], a[k], a[l]) for i, j, k, l in CHAIR_PATH]


def is_4c1(tors, min_abs=35.0):
    return all(np.sign(t) == s and abs(t) >= min_abs for t, s in zip(tors, CHAIR_SIGNS))


def substituent_orientation(mol, conf, res=0):
    """'ax'/'eq' for the C1..C5 substituents (O1, O2, O3, O4, C6) relative to the ring mean plane."""
    X = conf.GetPositions()
    ring = [sugar_atom(mol, res, s) for s in (1, 2, 3, 4, 5, 15)]
    P = X[ring]
    nrm = np.linalg.svd(P - P.mean(0))[2][2]
    o5 = sugar_atom(mol, res, 15)
    out = []
    for s, sub in ((1, None), (2, 12), (3, 13), (4, 14), (5, 6)):
        a = sugar_atom(mol, res, s)
        if sub is None:
            b = [n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors() if n.GetSymbol() == "O" and n.GetIdx() != o5][0]
        else:
            b = sugar_atom(mol, res, sub)
        v = X[b] - X[a]
        out.append("ax" if np.degrees(np.arccos(abs(v @ nrm) / np.linalg.norm(v))) < 35 else "eq")
    return out


EXPECTED_ORIENT = {"alpha": ["ax", "eq", "eq", "eq", "eq"], "beta": ["eq", "eq", "eq", "eq", "eq"]}


def template_monomer(anomer, seed, n_conf=30, plain=False):
    """Capped monomer (methyl 4-O-methyl glycoside) in a verified 4C1 chair, lowest MMFF energy."""
    mh = Chem.AddHs(build_chain(anomer, 1, plain=plain))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=n_conf, params=ps))
    res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
    ok = [(e, c) for (conv, e), c in zip(res, cids) if is_4c1(ring_torsions(mh, mh.GetConformer(c)))
          and substituent_orientation(mh, mh.GetConformer(c)) == EXPECTED_ORIENT[anomer]]
    if not ok:
        raise RuntimeError("no 4C1 chair among the embedded conformers; increase n_conf")
    best = min(ok)[1]
    keep = Chem.Mol(mh, confId=best)
    return keep


def nerf(a, b, c, length, angle_deg, dihedral_deg):
    """Place d such that |cd| = length, angle(b,c,d) = angle, dihedral(a,b,c,d) = dihedral."""
    ang, tor = np.radians(angle_deg), np.radians(dihedral_deg)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-length * np.cos(ang), length * np.sin(ang) * np.cos(tor), length * np.sin(ang) * np.sin(tor)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def helix_transform(mol, X, phi, psi, tau=117.0):
    """Screw (R, t) that maps the template residue onto the next residue for glycosidic phi_H, psi_H, tau.
    The next residue's O4 sits on the template's O1; C4' and H4' are placed by internal coordinates."""
    c1 = sugar_atom(mol, 0, 1)
    o1 = [nb.GetIdx() for nb in mol.GetAtomWithIdx(c1).GetNeighbors()
          if nb.GetSymbol() == "O" and nb.GetIntProp("res") != 0][0]          # methoxy O of the cap = O1
    h1 = h_on(mol, c1)[0]
    o4, c4 = sugar_atom(mol, 0, 14), sugar_atom(mol, 0, 4)
    h4 = h_on(mol, c4)[0]
    L_oc = np.linalg.norm(X[o4] - X[c4])
    L_ch = np.linalg.norm(X[c4] - X[h4])
    v1, v2 = X[o4] - X[c4], X[h4] - X[c4]
    ang_och = np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2)))
    O4n = X[o1]
    C4n = nerf(X[h1], X[c1], O4n, L_oc, tau, phi)
    H4n = nerf(X[c1], O4n, C4n, L_ch, ang_och, psi)
    P = np.array([X[o4], X[c4], X[h4]])
    Q = np.array([O4n, C4n, H4n])
    return kabsch(P, Q)


_DIMER_CACHE = {}


def linkage_energy(anomer, phi, psi, seed=5):
    """Relaxed MMFF energy (kcal/mol) of an underivatised 1->4 dimer at fixed phi_H/psi_H."""
    from rdkit.Chem import rdForceFieldHelpers as FH
    if anomer not in _DIMER_CACHE:
        mh = Chem.AddHs(build_chain(anomer, 2, plain=True))
        ps = AllChem.ETKDGv3()
        ps.randomSeed = seed
        AllChem.EmbedMolecule(mh, ps)
        AllChem.MMFFOptimizeMolecule(mh)
        c1, o4, c4 = sugar_atom(mh, 0, 1), sugar_atom(mh, 1, 14), sugar_atom(mh, 1, 4)
        _DIMER_CACHE[anomer] = (mh, (h_on(mh, c1)[0], c1, o4, c4, h_on(mh, c4)[0]), FH.MMFFGetMoleculeProperties(mh))
    mh, (h1, c1, o4, c4, h4), props = _DIMER_CACHE[anomer]
    m = Chem.Mol(mh)
    conf = m.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, h1, c1, o4, c4, phi)
    rdMolTransforms.SetDihedralDeg(conf, c1, o4, c4, h4, psi)
    ff = FH.MMFFGetMoleculeForceField(m, props)
    ff.MMFFAddTorsionConstraint(h1, c1, o4, c4, False, phi, phi, 500.0)
    ff.MMFFAddTorsionConstraint(c1, o4, c4, h4, False, psi, psi, 500.0)
    ff.Minimize(maxIts=500)
    return FH.MMFFGetMoleculeForceField(m, props).CalcEnergy()


def fit_phi_psi(anomer, fold, rise, sign, seed=7, tau=117.0, tm=None):
    """All (phi_H, psi_H) giving an exact fold-fold helix with the given rise and screw sign (pure geometry on
    the build template), then the one with the lowest relaxed linkage energy is chosen."""
    from scipy.optimize import minimize
    tm = tm if tm is not None else template_monomer(anomer, seed, plain=True)
    X = tm.GetConformer().GetPositions()
    want = 360.0 / fold

    def ev(phi, psi):
        th, u, d = screw(*helix_transform(tm, X, phi, psi, tau))
        return th, d

    def f(x):
        th, d = ev(*x)
        return ((th - want) / 2) ** 2 + (abs(d) - rise) ** 2 * 4 + (100 if np.sign(d) != sign else 0)
    starts = [(p, q) for p in range(-180, 180, 15) for q in range(-180, 180, 15)]
    starts = sorted(starts, key=lambda x: f(x))[:40]
    sols = []
    for st in starts:
        r = minimize(f, st, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-10, "maxiter": 800})
        if r.fun < 1e-4:
            x = ((r.x + 180) % 360) - 180
            if all(np.hypot(*(np.array(x) - np.array(o[:2]))) > 5 for o in sols):
                sols.append((float(x[0]), float(x[1]), float(linkage_energy(anomer, x[0], x[1]))))
    if not sols:
        raise RuntimeError("no exact helix solution found")
    emin = min(e for _, _, e in sols)
    sols = sorted(((a, b, round(e - emin, 2)) for a, b, e in sols), key=lambda z: z[2])
    return sols[0][0], sols[0][1], [list(map(lambda v: round(v, 2), z)) for z in sols]


def refine_to_fold(tm, X, phi0, psi0, fold, tau):
    """Smallest (phi, psi) change that makes the helix exactly fold-fold (our ring geometry differs slightly
    from the original model's, so the published angles give ~3.7 instead of 4.0 residues/turn)."""
    from scipy.optimize import minimize

    def f(x):
        th = screw(*helix_transform(tm, X, x[0], x[1], tau))[0]
        return ((x[0] - phi0) ** 2 + (x[1] - psi0) ** 2) / 100 + 100 * (360 / th - fold) ** 2
    r = minimize(f, [phi0, psi0], method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-10, "maxiter": 800})
    return float(r.x[0]), float(r.x[1])


# ---------------------------------------------------------------------------------------------- side chains
def side_chain_torsions(mol, res):
    """Rotatable substituent torsions of one residue (C-O of carbamates, N-aryl, C5-C6, C6-O6)."""
    tors = []
    idx = {a.GetIntProp("sug"): a.GetIdx() for a in mol.GetAtoms()
           if a.HasProp("res") and a.GetIntProp("res") == res and a.GetIntProp("sug") > 0}
    ring = mol.GetRingInfo()
    for o_sug, c_sug in ((12, 2), (13, 3), (16, 6)):
        o = idx[o_sug]
        c = idx[c_sug]
        carb = [nb.GetIdx() for nb in mol.GetAtomWithIdx(o).GetNeighbors() if nb.GetIdx() != c][0]
        ref = h_on(mol, c)[0] if h_on(mol, c) else [nb.GetIdx() for nb in mol.GetAtomWithIdx(c).GetNeighbors() if nb.GetIdx() != o][0]
        tors.append((ref, c, o, carb))                                   # sugar C - O
        nitro = [nb.GetIdx() for nb in mol.GetAtomWithIdx(carb).GetNeighbors() if nb.GetSymbol() == "N"][0]
        ar = [nb.GetIdx() for nb in mol.GetAtomWithIdx(nitro).GetNeighbors() if nb.GetIsAromatic()][0]
        ar2 = [nb.GetIdx() for nb in mol.GetAtomWithIdx(ar).GetNeighbors() if nb.GetIsAromatic()][0]
        tors.append((carb, nitro, ar, ar2))                              # N - aryl
    tors.append((idx[15], idx[5], idx[6], idx[16]))                      # omega: O5-C5-C6-O6
    return tors


def replicate_graph(mol, res, R, t, ncopy=5):
    """Atoms of residue `res` replicated ncopy times (centre = template) and the excluded (<=3 bonds) pairs."""
    atoms = [a.GetIdx() for a in mol.GetAtoms() if
             (a.HasProp("res") and a.GetIntProp("res") == res) or
             (a.GetAtomicNum() == 1 and a.GetNeighbors()[0].HasProp("res") and a.GetNeighbors()[0].GetIntProp("res") == res)]
    pos = {a: i for i, a in enumerate(atoms)}
    na = len(atoms)
    adj = [[] for _ in range(na * ncopy)]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            for c in range(ncopy):
                adj[c * na + pos[i]].append(c * na + pos[j])
                adj[c * na + pos[j]].append(c * na + pos[i])
    c1, o4 = pos[sugar_atom(mol, res, 1)], pos[sugar_atom(mol, res, 14)]
    for c in range(ncopy - 1):                                           # C1(copy c) - O4(copy c+1)
        adj[c * na + c1].append((c + 1) * na + o4)
        adj[(c + 1) * na + o4].append(c * na + c1)
    excl = set()
    for s in range(na * ncopy):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            if dist[u] == 3:
                continue
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        excl.update((min(s, v), max(s, v)) for v in dist if v != s)
    z = np.array([mol.GetAtomWithIdx(a).GetAtomicNum() for a in atoms] * ncopy)
    return atoms, excl, z


def score_replicate(X1, R, t, z, excl_mask, donors_h, acceptors, ncopy=5):
    """X1: template residue coords (na x 3). Overlap penalty minus N-H...O=C hydrogen bonds."""
    blocks = [apply(R, t, X1, k) for k in range(-(ncopy // 2), ncopy // 2 + 1)]
    X = np.vstack(blocks)
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    rad = np.array([RADII.get(int(a), 1.7) for a in z])
    lim = 0.8 * (rad[:, None] + rad[None, :])
    over = np.clip(lim - d, 0, None) ** 2
    over[excl_mask] = 0
    np.fill_diagonal(over, 0)
    pen = over.sum() / 2
    hb = (d[np.ix_(donors_h, acceptors)] < 2.3).sum()
    return pen, int(hb), float(d[~excl_mask & ~np.eye(len(X), dtype=bool)].min())


def anneal_side_chains(trimer, conf, R, t, steps, seed, log, res=0):
    rng = np.random.default_rng(seed)
    atoms, excl, z = replicate_graph(trimer, res, R, t)
    na = len(atoms)
    N = na * 5
    excl_mask = np.zeros((N, N), bool)
    for i, j in excl:
        excl_mask[i, j] = excl_mask[j, i] = True
    # H-bond donors (H on carbamate N) and acceptors (carbonyl O) over all copies
    dh, ac = [], []
    for k, a in enumerate(atoms):
        at = trimer.GetAtomWithIdx(a)
        if at.GetAtomicNum() == 1 and at.GetNeighbors()[0].GetSymbol() == "N":
            dh.append(k)
        if at.GetSymbol() == "O" and any(b.GetBondType() == Chem.BondType.DOUBLE for b in at.GetBonds()):
            ac.append(k)
    donors = np.array([c * na + k for c in range(5) for k in dh])
    accs = np.array([c * na + k for c in range(5) for k in ac])
    tors = side_chain_torsions(trimer, res)
    X0 = conf.GetPositions()

    def current():
        return conf.GetPositions()[atoms]
    pen, hb, dmin = score_replicate(current(), R, t, z, excl_mask, donors, accs)
    e = pen - 0.5 * hb
    best = (e, conf.GetPositions().copy(), pen, hb, dmin)
    T0, T1 = 2.0, 0.02
    for s in range(steps):
        T = T0 * (T1 / T0) ** (s / max(steps - 1, 1))
        i = rng.integers(len(tors))
        a, b, c, d_ = tors[i]
        old = rdMolTransforms.GetDihedralDeg(conf, a, b, c, d_)
        new = old + rng.choice([rng.normal(0, 30), rng.uniform(-180, 180)])
        rdMolTransforms.SetDihedralDeg(conf, a, b, c, d_, new)
        p2, h2, dm2 = score_replicate(current(), R, t, z, excl_mask, donors, accs)
        e2 = p2 - 0.5 * h2
        if e2 <= e or rng.random() < np.exp(-(e2 - e) / T):
            e, pen, hb, dmin = e2, p2, h2, dm2
            if e < best[0]:
                best = (e, conf.GetPositions().copy(), pen, hb, dmin)
        else:
            rdMolTransforms.SetDihedralDeg(conf, a, b, c, d_, old)
    for i, p in enumerate(best[1]):
        conf.SetAtomPosition(i, p.tolist())
    log(f"  side-chain annealing: overlap penalty {best[2]:.2f}, N-H...O=C bonds in 5-mer replicate {best[3]}, "
        f"min non-bonded distance {best[4]:.2f} A")
    return atoms, best


# ---------------------------------------------------------------------------------------------- assemble
def assemble(anomer, n, tm, R, t):
    """Polymer coordinates: residue k = T^k(template residue); caps sit where the neighbouring residues would."""
    poly = Chem.AddHs(build_chain(anomer, n))
    tX = tm.GetConformer().GetPositions()
    heavy_t, h_t = {}, {}
    for i in range(tm.GetNumAtoms()):
        a = tm.GetAtomWithIdx(i)
        if a.GetAtomicNum() > 1 and a.GetIntProp("res") == 0:
            heavy_t[a.GetIntProp("tidx")] = tX[i]
            for rank, h in enumerate(sorted(h_on(tm, i))):
                h_t[(a.GetIntProp("tidx"), rank)] = tX[h]
    c1 = sugar_atom(tm, 0, 1)
    o1 = [nb.GetIdx() for nb in tm.GetAtomWithIdx(c1).GetNeighbors() if nb.GetSymbol() == "O" and nb.GetIntProp("res") != 0][0]
    c1_t, o1_t, c4_t = tX[c1], tX[o1], tX[sugar_atom(tm, 0, 4)]
    conf = Chem.Conformer(poly.GetNumAtoms())
    for a in poly.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        r = a.GetIntProp("res")
        if 0 <= r < n:
            x = apply(R, t, heavy_t[a.GetIntProp("tidx")][None], r)[0]
        elif r == -1:                                   # methyl on O4 of residue 0 = C1 of virtual residue -1
            x = apply(R, t, c1_t[None], -1)[0]
        elif a.GetSymbol() == "O":                      # methoxy O on C1 of residue n-1 = its O1
            x = apply(R, t, o1_t[None], n - 1)[0]
        else:                                           # methoxy C = C4 of virtual residue n
            x = apply(R, t, c4_t[None], n)[0]
        conf.SetAtomPosition(a.GetIdx(), x.tolist())
    for a in poly.GetAtoms():
        if a.GetAtomicNum() == 1 or not (0 <= a.GetIntProp("res") < n):
            continue
        for rank, h in enumerate(sorted(h_on(poly, a.GetIdx()))):
            conf.SetAtomPosition(h, apply(R, t, h_t[(a.GetIntProp("tidx"), rank)][None], a.GetIntProp("res"))[0].tolist())
    poly.RemoveAllConformers()
    poly.AddConformer(conf, assignId=True)
    return rebuild_cap_h(poly, n)


def rebuild_cap_h(poly, n):
    """Place methyl hydrogens of the caps tetrahedrally (their positions are not in the template)."""
    conf = poly.GetConformer()
    for a in poly.GetAtoms():
        if a.GetAtomicNum() != 6 or (0 <= a.GetIntProp("res") < n):
            continue
        hs = h_on(poly, a.GetIdx())
        heavy = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(hs) != 3 or len(heavy) != 1:
            continue
        c = np.array(conf.GetAtomPosition(a.GetIdx()))
        o = np.array(conf.GetAtomPosition(heavy[0]))
        u = (c - o) / np.linalg.norm(c - o)
        v = np.cross(u, [1, 0, 0])
        if np.linalg.norm(v) < 1e-3:
            v = np.cross(u, [0, 1, 0])
        v /= np.linalg.norm(v)
        w = np.cross(u, v)
        for k, h in enumerate(hs):
            ang = np.deg2rad(120 * k)
            p = c + 1.09 * (np.cos(np.deg2rad(70.5)) * u + np.sin(np.deg2rad(70.5)) * (np.cos(ang) * v + np.sin(ang) * w))
            conf.SetAtomPosition(h, p.tolist())
    return poly


def stereo_check(poly):
    """CIP from the topology vs CIP re-derived from 3D, for every stereocentre."""
    top = Chem.Mol(poly)
    rdCIPLabeler.AssignCIPLabels(top)
    geo = Chem.Mol(poly)
    Chem.AssignStereochemistryFrom3D(geo)
    rdCIPLabeler.AssignCIPLabels(geo)
    n, bad = 0, 0
    for a, b in zip(top.GetAtoms(), geo.GetAtoms()):
        if a.HasProp("_CIPCode"):
            n += 1
            bad += (not b.HasProp("_CIPCode")) or b.GetProp("_CIPCode") != a.GetProp("_CIPCode")
    return n, bad


def write_pdb(poly, path, resname, n):
    conf = poly.GetConformer()
    counters = {}
    lines = []
    serial = 0
    order = sorted(range(poly.GetNumAtoms()), key=lambda i: (owner_res(poly, i), i))
    for i in order:
        a = poly.GetAtomWithIdx(i)
        r = owner_res(poly, i)
        rn = resname if 0 <= r < n else "CAP"
        resi = r + 2 if r >= 0 else 1                   # caps get their own residue numbers at both ends
        el = a.GetSymbol()
        if a.GetAtomicNum() > 1 and a.HasProp("sug") and a.GetIntProp("sug") > 0 and 0 <= r < n:
            sug = a.GetIntProp("sug")
            name = f"C{sug}" if sug < 10 else f"O{sug - 10}"
        else:
            counters[(r, el)] = counters.get((r, el), 0) + 1
            name = f"{el}{counters[(r, el)] + (20 if el in ('C', 'O') else 0)}"
        p = conf.GetAtomPosition(i)
        serial += 1
        lines.append(f"HETATM{serial:5d} {name:<4s} {rn:>3s} A{resi:4d}    {p.x:8.3f}{p.y:8.3f}{p.z:8.3f}  1.00  0.00          {el:>2s}")
        a.SetIntProp("pdb_serial", serial)
    for b in poly.GetBonds():
        lines.append(f"CONECT{poly.GetAtomWithIdx(b.GetBeginAtomIdx()).GetIntProp('pdb_serial'):5d}"
                     f"{poly.GetAtomWithIdx(b.GetEndAtomIdx()).GetIntProp('pdb_serial'):5d}")
    lines.append("END")
    open(path, "w").write("\n".join(lines) + "\n")


def atom_map(poly, n):
    """Indices needed downstream (MD restraints, helix QC, docking box, interaction fingerprints)."""
    res = [owner_res(poly, i) for i in range(poly.GetNumAtoms())]
    sug = [a.GetIntProp("sug") if a.GetAtomicNum() > 1 and a.HasProp("sug") else 0 for a in poly.GetAtoms()]
    backbone = [i for i in range(poly.GetNumAtoms())
                if 0 <= res[i] < n and sug[i] in (1, 2, 3, 4, 5, 6, 14, 15)]
    ring = {r: [sugar_atom(poly, r, s) for s in RING] for r in range(n)}
    links = []
    for r in range(n - 1):
        c1, o4, c4 = sugar_atom(poly, r, 1), sugar_atom(poly, r + 1, 14), sugar_atom(poly, r + 1, 4)
        links.append([h_on(poly, c1)[0], c1, o4, c4, h_on(poly, c4)[0]])
    nh, co = [], []
    for a in poly.GetAtoms():
        if a.GetSymbol() == "N":
            hs = h_on(poly, a.GetIdx())
            if hs:
                nh.append([a.GetIdx(), hs[0]])
        if a.GetSymbol() == "O" and any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds()):
            co.append([a.GetIdx(), a.GetNeighbors()[0].GetIdx()])
    arom = [list(r) for r in poly.GetRingInfo().AtomRings() if all(poly.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    return {"n_residues": n, "res": res, "sug": sug, "backbone": backbone, "ring": ring, "linkages": links,
            "carbamate_NH": nh, "carbonyl_O_C": co, "aromatic_rings": arom}


def owner_res(poly, i):
    a = poly.GetAtomWithIdx(i)
    if a.GetAtomicNum() == 1:
        a = a.GetNeighbors()[0]
    return a.GetIntProp("res")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--polymer", choices=list(POLYMERS), required=True)
    ap.add_argument("--n", type=int, default=None, help="number of residues (default 12 ADMPC, 9 CDMPC)")
    ap.add_argument("--out", default="receptors")
    ap.add_argument("--anneal-steps", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tau", type=float, default=117.0, help="glycosidic bond angle C1-O4'-C4' (deg)")
    ap.add_argument("--no-refine", action="store_true", help="ADMPC: keep the published angles exactly")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    P = dict(POLYMERS[args.polymer])
    n = args.n or P["n"]
    log = print
    qc = {"polymer": args.polymer, "n_residues": n, "anomer": P["anomer"], "reference": P["note"]}

    tau = args.tau
    tm = template_monomer(P["anomer"], args.seed)
    if P["phi"] is None:                                 # CDMPC: fit to a 3-fold helix with the ADMPC screw sign
        ref = POLYMERS["ADMPC"]
        ta = template_monomer("alpha", args.seed, plain=True)
        sign = np.sign(screw(*helix_transform(ta, ta.GetConformer().GetPositions(), ref["phi"], ref["psi"], tau))[2])
        phi, psi, cands = fit_phi_psi(P["anomer"], P["fold"], P["rise"], sign, args.seed, tau, tm=tm)
        qc.update(phi_psi_fitted=True, screw_sign_from_ADMPC=int(sign), exact_solutions_phi_psi_relE=cands)
        log(f"  {len(cands)} exact {P['fold']}-fold / {P['rise']} A solutions; relaxed linkage energies (kcal/mol): "
            + ", ".join(f"({a:.0f},{b:.0f}) {e:.1f}" for a, b, e in cands[:6]))
        log(f"  chosen phi_H {phi:.1f}, psi_H {psi:.1f} (lowest linkage energy)")
    else:
        phi, psi = P["phi"], P["psi"]
        qc["phi_psi_fitted"] = False
    qc.update(phi_H=round(phi, 2), psi_H=round(psi, 2), glycosidic_angle_tau=tau)

    conf = tm.GetConformer()
    if not P["phi"] is None and not args.no_refine:
        phi_r, psi_r = refine_to_fold(tm, conf.GetPositions(), phi, psi, P["fold"], tau)
        qc.update(phi_H_published=phi, psi_H_published=psi, refined_to_exact_fold=True,
                  delta_phi=round(phi_r - phi, 2), delta_psi=round(psi_r - psi, 2))
        log(f"  refined to an exact {P['fold']}-fold helix: phi_H {phi:.1f} -> {phi_r:.2f}, psi_H {psi:.1f} -> {psi_r:.2f}")
        phi, psi = phi_r, psi_r
        qc.update(phi_H=round(phi, 2), psi_H=round(psi, 2))
    qc["template_ring_torsions"] = [round(x, 1) for x in ring_torsions(tm, conf)]
    qc["template_substituents_C1_to_C5"] = substituent_orientation(tm, conf)
    R, t = helix_transform(tm, conf.GetPositions(), phi, psi, tau)
    th, u, d = screw(R, t)
    qc.update(rotation_per_residue_deg=round(th, 2), residues_per_turn=round(360 / th, 3), rise_A=round(abs(d), 3),
              reduced_handedness="right" if d > 0 else "left")
    log(f"{args.polymer}: phi_H {phi:.1f} psi_H {psi:.1f} tau {tau} -> {360 / th:.2f} residues/turn, rise {abs(d):.2f} A, "
        f"reduced screw {'right' if d > 0 else 'left'}-handed")
    _, best = anneal_side_chains(tm, conf, R, t, args.anneal_steps, args.seed, log)
    qc.update(anneal_overlap_penalty=round(best[2], 3), anneal_hbonds_5mer=best[3], anneal_min_dist_A=round(best[4], 3))

    poly = assemble(P["anomer"], n, tm, R, t)
    ns, nbad = stereo_check(poly)
    X = poly.GetConformer().GetPositions()
    dm = Chem.GetDistanceMatrix(poly)
    dd = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    nb = dd[dm > 3]
    qc.update(n_atoms=poly.GetNumAtoms(), n_stereocentres=ns, stereo_mismatches_3d_vs_topology=nbad,
              min_nonbonded_dist_A=round(float(nb.min()), 3), n_contacts_below_1p8A=int((nb < 1.8).sum() // 2),
              formal_charge=Chem.GetFormalCharge(poly))
    log(f"  assembled {poly.GetNumAtoms()} atoms; stereocentres {ns}, 3D/topology mismatches {nbad}; "
        f"min non-bonded distance {nb.min():.2f} A")
    base = os.path.join(args.out, f"{args.polymer}_{n}mer")
    w = Chem.SDWriter(base + ".sdf")
    w.SetForceV3000(True)
    w.write(poly)
    w.close()
    write_pdb(poly, base + ".pdb", P["resname"], n)
    with open(base + "_atoms.json", "w") as fh:
        json.dump(atom_map(poly, n), fh)
    with open(base + "_build.json", "w") as fh:
        json.dump(qc, fh, indent=2)
    log(f"  wrote {base}.sdf/.pdb/_build.json")


if __name__ == "__main__":
    main()
