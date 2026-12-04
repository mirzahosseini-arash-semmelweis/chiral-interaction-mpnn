#!/usr/bin/env python3
"""
md_receptor.py — relax a helix from build_helix.py in explicit n-hexane/2-propanol and cluster it into a
receptor ensemble for docking.

Stages (each resumable; --stage all runs them in order):
  setup    OpenFF Sage 2.2.1 + NAGL AM1-BCC-like charges (openff-gnn-am1bcc-1.0.0) for polymer and solvents;
           helix axis aligned to x; cubic box (polymer length + 2 x padding, so it can rotate freely);
           packmol fill with hexane/IPA at the requested v/v; hydrogen mass repartitioning (4 fs).
  equil    minimise; NVT 100 ps; NPT 1 ns each with backbone restraints 10 -> 1 -> 0.1 kcal/mol/A^2
           (ring atoms, C6, glycosidic O).
  prod     NPT, unrestrained by default (--prod-restraint to keep a weak one if the helix unwinds);
           polymer-only DCD every --save-ps; checkpoints every ns; continues where it stopped.
  analyze  helix QC over production (residues/turn, rise, phi_H/psi_H, N-H...O=C bonds, backbone RMSD);
           discard the first --discard fraction; k-medoids on central-residue heavy-atom RMSD;
           writes the medoids as SDF/PDB snapshots (aligned) for docking.

Usage (GPU picked automatically: CUDA > OpenCL > CPU):
  python md_receptor.py --receptor receptors/ADMPC_12mer --out md/ADMPC --stage all --prod-ns 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# packmol and friends live next to this interpreter in a conda env; make them findable without activation
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

KCAL_A2 = 418.4          # 1 kcal/mol/A^2 in kJ/mol/nm^2
SOLVENT = {"hexane": ("CCCCCC", 0.655, 86.18), "ipa": ("CC(C)O", 0.786, 60.10)}   # SMILES, g/mL, g/mol


def log_to(path):
    fh = open(path, "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()
    return log


def platform(name, log):
    import openmm as mm
    order = [name] if name != "auto" else ["CUDA", "OpenCL", "CPU"]
    for p in order:
        try:
            plat = mm.Platform.getPlatformByName(p)
            props = {"Precision": "mixed"} if p in ("CUDA", "OpenCL") else {}
            log(f"platform: {p}")
            return plat, props
        except Exception:
            continue
    raise RuntimeError("no OpenMM platform available")


# ---------------------------------------------------------------------------------------------- setup
def stage_setup(args, log):
    from openff.interchange import Interchange
    from openff.interchange.components._packmol import pack_box
    from openff.toolkit import ForceField, Molecule
    from openff.units import unit
    from rdkit import Chem
    import openmm as mm
    from openmm import app

    rd = Chem.MolFromMolFile(args.receptor + ".sdf", removeHs=False)
    amap = json.load(open(args.receptor + "_atoms.json"))
    X = rd.GetConformer().GetPositions()
    X = X - X.mean(0)
    ax = np.linalg.svd(X, full_matrices=False)[2]            # rows: principal axes
    Rm = ax if np.linalg.det(ax) > 0 else ax * np.array([[1], [1], [-1]])
    X = X @ Rm.T                                              # helix axis -> x
    conf = rd.GetConformer()
    for i, p in enumerate(X):
        conf.SetAtomPosition(i, p.tolist())
    poly = Molecule.from_rdkit(rd, allow_undefined_stereo=False, hydrogens_are_explicit=True)
    t = time.time()
    poly.assign_partial_charges(args.charges)
    log(f"polymer: {poly.n_atoms} atoms, NAGL charges in {time.time() - t:.1f}s, net {float(poly.partial_charges.m.sum()):.3f} e")
    solv = {}
    for k, (smi, _, _) in SOLVENT.items():
        m = Molecule.from_smiles(smi)
        m.generate_conformers(n_conformers=1)
        m.assign_partial_charges(args.charges)
        solv[k] = m
    extent = X.max(0) - X.min(0)
    edge_nm = (extent.max() / 10.0) + 2 * args.padding
    vol_nm3 = edge_nm ** 3
    poly_mass = sum(a.mass.m for a in poly.atoms)                       # g/mol
    poly_vol = poly_mass / 1.2 / 602.214                                 # nm^3 at ~1.2 g/mL
    free = vol_nm3 - poly_vol
    frac = {"hexane": args.hexane_vv, "ipa": 1 - args.hexane_vv}
    counts = {k: int(round(free * frac[k] * rho / mw * 602.214 / 1000 * 1000)) if False else
              int(round(free * 1e-21 * frac[k] * rho / mw * 6.02214e23)) for k, (_, rho, mw) in SOLVENT.items()}
    log(f"box {edge_nm:.2f} nm cubic; polymer extent {np.round(extent / 10, 2)} nm; "
        f"{counts['hexane']} hexane + {counts['ipa']} IPA ({args.hexane_vv:.0%} v/v hexane)")
    t = time.time()
    top = pack_box(molecules=[solv["hexane"], solv["ipa"]], number_of_copies=[counts["hexane"], counts["ipa"]],
                   solute=poly.to_topology(), box_vectors=edge_nm * np.eye(3) * unit.nanometer,
                   tolerance=0.2 * unit.nanometer, center_solute="BOX_VECS",
                   working_directory=os.path.join(args.out, "packmol"))
    log(f"packmol: {top.n_atoms} atoms in {time.time() - t:.0f}s")
    ff = ForceField(args.forcefield)
    ic = Interchange.from_smirnoff(ff, top, charge_from_molecules=[poly, solv["hexane"], solv["ipa"]])
    system = ic.to_openmm_system(hydrogen_mass=args.hydrogen_mass if args.hmr else 1.007947)
    omm_top = ic.to_openmm_topology()
    pos = ic.positions.to_openmm()
    with open(os.path.join(args.out, "system.xml"), "w") as fh:
        fh.write(mm.XmlSerializer.serialize(system))
    with open(os.path.join(args.out, "start.pdb"), "w") as fh:
        app.PDBFile.writeFile(omm_top, pos, fh, keepIds=True)
    n_poly = poly.n_atoms
    with open(os.path.join(args.out, "polymer_start.pdb"), "w") as fh:     # polymer-only topology for analysis
        sub = app.Modeller(omm_top, pos)
        sub.delete([r for r in omm_top.residues() if r.index > 0 and list(r.atoms())[0].index >= n_poly])
        app.PDBFile.writeFile(sub.topology, sub.positions, fh, keepIds=True)
    meta = {"n_polymer_atoms": n_poly, "edge_nm": edge_nm, "counts": counts, "hmr": args.hmr,
            "rotation_to_x": Rm.tolist(), "forcefield": args.forcefield, "charges": args.charges}
    json.dump(meta, open(os.path.join(args.out, "setup.json"), "w"), indent=2)
    json.dump(amap, open(os.path.join(args.out, "atoms.json"), "w"))
    Chem.MolToMolFile(rd, os.path.join(args.out, "polymer_aligned.sdf"), forceV3000=True)


def load_sim(args, log, restraint_k=None, barostat=True, temperature=None):
    import openmm as mm
    from openmm import app, unit as u
    system = mm.XmlSerializer.deserialize(open(os.path.join(args.out, "system.xml")).read())
    pdb = app.PDBFile(os.path.join(args.out, "start.pdb"))
    amap = json.load(open(os.path.join(args.out, "atoms.json")))
    if restraint_k is not None:
        f = mm.CustomExternalForce("0.5*k_bb*periodicdistance(x, y, z, x0, y0, z0)^2")
        f.addGlobalParameter("k_bb", restraint_k)
        for p in ("x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        for i in amap["backbone"]:
            q = pdb.positions[i].value_in_unit(u.nanometer)
            f.addParticle(i, [q[0], q[1], q[2]])
        system.addForce(f)
    if barostat:
        system.addForce(mm.MonteCarloBarostat(1 * u.bar, args.temperature * u.kelvin, 25))
    dt = (4.0 if args.hmr else 2.0) * u.femtosecond
    integ = mm.LangevinMiddleIntegrator((temperature or args.temperature) * u.kelvin, 1 / u.picosecond, dt)
    plat, props = platform(args.platform, log)
    sim = app.Simulation(pdb.topology, system, integ, plat, props)
    sim.context.setPositions(pdb.positions)
    sim.context.setPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())
    return sim, dt


def steps(ns_or_ps, dt, unit_ps=False):
    from openmm import unit as u
    t = ns_or_ps * (u.picosecond if unit_ps else u.nanosecond)
    return int(round(t / dt))


# ---------------------------------------------------------------------------------------------- equil
def stage_equil(args, log):
    from openmm import app, unit as u
    out = os.path.join(args.out, "equil.chk")
    if os.path.exists(out) and not args.force:
        log("equil: done (equil.chk exists)")
        return
    sim, dt = load_sim(args, log, restraint_k=10 * KCAL_A2, barostat=False)
    sim.minimizeEnergy(maxIterations=5000)
    e = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)
    log(f"minimised: E = {e:.0f} kcal/mol")
    sim.context.setVelocitiesToTemperature(args.temperature * u.kelvin, 1)
    sim.step(steps(args.nvt_ps, dt, unit_ps=True))
    log(f"NVT {args.nvt_ps} ps done")
    state = sim.context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
    sim2, dt = load_sim(args, log, restraint_k=10 * KCAL_A2, barostat=True)
    sim2.context.setState(state)
    rep = app.StateDataReporter(os.path.join(args.out, "equil.log"), 2500, step=True, time=True, potentialEnergy=True,
                                temperature=True, density=True, volume=True, speed=True)
    sim2.reporters.append(rep)
    for k in (10.0, 1.0, 0.1):
        sim2.context.setParameter("k_bb", k * KCAL_A2)
        sim2.step(steps(args.npt_ns_per_stage, dt))
        st = sim2.context.getState(getEnergy=True)
        log(f"NPT {args.npt_ns_per_stage} ns with backbone restraint {k} kcal/mol/A^2; "
            f"box {st.getPeriodicBoxVectors()[0][0].value_in_unit(u.nanometer):.2f} nm")
    sim2.saveCheckpoint(out)
    st = sim2.context.getState(getPositions=True, enforcePeriodicBox=False)
    with open(os.path.join(args.out, "equil_last.pdb"), "w") as fh:
        app.PDBFile.writeFile(sim2.topology, st.getPositions(), fh)


# ---------------------------------------------------------------------------------------------- prod
def stage_prod(args, log):
    from openmm import app, unit as u
    chk = os.path.join(args.out, "prod.chk")
    start = chk if os.path.exists(chk) else os.path.join(args.out, "equil.chk")
    k = args.prod_restraint * KCAL_A2
    sim, dt = load_sim(args, log, restraint_k=k if k > 0 else None, barostat=True)
    sim.loadCheckpoint(start)
    if k > 0:
        sim.context.setParameter("k_bb", k)
    total = steps(args.prod_ns, dt)
    done = sim.currentStep if start == chk else 0
    if start != chk:
        sim.currentStep = 0
    if done >= total:
        log(f"prod: done ({done * dt.value_in_unit(u.nanosecond):.1f} ns)")
        return
    meta = json.load(open(os.path.join(args.out, "setup.json")))
    sub = list(range(meta["n_polymer_atoms"]))
    every = steps(args.save_ps, dt, unit_ps=True)
    dcd = os.path.join(args.out, "prod_polymer.dcd")
    sim.reporters.append(app.DCDReporter(dcd, every, append=os.path.exists(dcd) and start == chk,
                                         enforcePeriodicBox=False, atomSubset=sub))
    sim.reporters.append(app.StateDataReporter(os.path.join(args.out, "prod.log"), every, step=True, time=True,
                                               potentialEnergy=True, temperature=True, density=True, speed=True,
                                               append=start == chk))
    chunk = steps(1.0, dt)
    log(f"prod: {done * dt.value_in_unit(u.nanosecond):.1f} -> {args.prod_ns} ns"
        f"{' (weak backbone restraint %.2f kcal/mol/A^2)' % args.prod_restraint if k > 0 else ''}")
    t0 = time.time()
    while sim.currentStep < total:
        n = min(chunk, total - sim.currentStep)
        sim.step(n)
        sim.saveCheckpoint(chk)
        ns = sim.currentStep * dt.value_in_unit(u.nanosecond)
        rate = (sim.currentStep - done) * dt.value_in_unit(u.nanosecond) / max(time.time() - t0, 1e-9) * 86400
        log(f"  {ns:7.2f} ns  ({rate:.0f} ns/day)")


# ---------------------------------------------------------------------------------------------- analyze
def stage_analyze(args, log):
    import mdtraj as md
    from rdkit import Chem
    import build_helix as B
    amap = json.load(open(os.path.join(args.out, "atoms.json")))
    n = amap["n_residues"]
    traj = md.load(os.path.join(args.out, "prod_polymer.dcd"), top=os.path.join(args.out, "polymer_start.pdb"))
    start = md.load(os.path.join(args.out, "polymer_start.pdb"))
    skip = int(len(traj) * args.discard)
    traj = traj[skip:]
    log(f"analyze: {len(traj)} frames after discarding {skip}")
    cen = list(range(max(1, n // 2 - 3), min(n - 1, n // 2 + 3)))          # central residues, away from ends
    bb_c = [i for i in amap["backbone"] if amap["res"][i] in cen]
    heavy_c = [i for i in range(len(amap["res"])) if amap["res"][i] in cen and traj.topology.atom(i).element.symbol != "H"]
    traj.superpose(start, atom_indices=bb_c, ref_atom_indices=bb_c)
    X = traj.xyz * 10.0                                                       # A
    rows = []
    for f in range(len(traj)):
        per, rises = [], []
        for r in cen[:-1]:
            Rm, t = B.kabsch(X[f][amap["ring"][str(r)]], X[f][amap["ring"][str(r + 1)]])
            th, u_, d = B.screw(Rm, t)
            per.append(360 / th)
            rises.append(abs(d))
        phis, psis = [], []
        for h1, c1, o4, c4, h4 in amap["linkages"]:
            if amap["res"][c1] in cen[:-1]:
                phis.append(md.compute_dihedrals(traj[f], [[h1, c1, o4, c4]])[0, 0])
                psis.append(md.compute_dihedrals(traj[f], [[c1, o4, c4, h4]])[0, 0])
        nh = np.array(amap["carbamate_NH"])
        co = np.array([c[0] for c in amap["carbonyl_O_C"]])
        dd = np.linalg.norm(X[f][nh[:, 1]][:, None] - X[f][co][None], axis=-1)
        vec_nh = X[f][nh[:, 1]] - X[f][nh[:, 0]]
        hb = 0
        for i, j in zip(*np.where(dd < 2.5)):
            if amap["res"][int(nh[i, 0])] == amap["res"][int(co[j])]:
                continue
            v = X[f][co[j]] - X[f][nh[i, 1]]
            ang = np.degrees(np.arccos(np.clip(-vec_nh[i] @ v / np.linalg.norm(vec_nh[i]) / np.linalg.norm(v), -1, 1)))
            hb += ang > 120                                                       # N-H...O angle at H
        rows.append({"frame": f + skip, "res_per_turn": float(np.mean(per)), "rise_A": float(np.mean(rises)),
                     "phi_H": float(np.degrees(np.mean(phis))), "psi_H": float(np.degrees(np.mean(psis))),
                     "interresidue_NH_O_bonds": int(hb)})
    import pandas as pd
    ts = pd.DataFrame(rows)
    ts["backbone_rmsd_A"] = md.rmsd(traj, start, atom_indices=bb_c) * 10
    ts.to_csv(os.path.join(args.out, "qc_timeseries.csv"), index=False)
    build = json.load(open(args.receptor + "_build.json")) if os.path.exists(args.receptor + "_build.json") else {}
    qc = {k: {"mean": round(float(ts[k].mean()), 3), "sd": round(float(ts[k].std()), 3)} for k in ts.columns if k != "frame"}
    qc["build"] = {k: build.get(k) for k in ("residues_per_turn", "rise_A", "phi_H", "psi_H")}
    def circ_delta(a, b):
        return abs((a - b + 180) % 360 - 180)
    warn = []
    if build:
        if abs(qc["res_per_turn"]["mean"] - build["residues_per_turn"]) > 0.4:
            warn.append(f"residues/turn drifted from {build['residues_per_turn']} to "
                        f"{qc['res_per_turn']['mean']} (> 0.4)")
        if abs(qc["rise_A"]["mean"] - build["rise_A"]) > 0.6:
            warn.append(f"rise drifted from {build['rise_A']} to {qc['rise_A']['mean']} A (> 0.6 A)")
        for k in ("phi_H", "psi_H"):
            d = circ_delta(qc[k]["mean"], build[k])
            if d > 25:
                warn.append(f"{k} drifted {d:.0f} deg from the build ({build[k]} -> {qc[k]['mean']})")
    # the RMSD is measured over the central residues only, after superposing on them, so an internal
    # torsion change can stay small here: phi_H/psi_H above are the more direct test of the fold
    if qc["backbone_rmsd_A"]["mean"] > 2.5:
        warn.append("central backbone RMSD > 2.5 A: helix not stable; consider --prod-restraint 0.1")
    if qc["interresidue_NH_O_bonds"]["mean"] < 0.5 * max(n - 1, 1) * 0.3:
        warn.append("few inter-residue N-H...O=C bonds: the model may be losing its secondary structure")
    qc["warnings"] = warn
    qc["note"] = ("res_per_turn, rise, phi_H and psi_H are averaged over the central residues "
                  f"({cen[0]}-{cen[-1]} of 0-{n - 1}); the ends are excluded.")

    # k-medoids on central heavy-atom RMSD (frames already superposed on the central backbone)
    k = min(args.n_snapshots, len(traj))
    D = np.zeros((len(traj), len(traj)), np.float32)
    Y = X[:, heavy_c]
    for i in range(len(traj)):
        D[i] = np.sqrt(((Y - Y[i]) ** 2).sum(-1).mean(-1))
    rng = np.random.default_rng(args.seed)
    best = None
    for _ in range(10):
        med = [int(rng.integers(len(traj)))]
        while len(med) < k:                                                   # k-medoids++ initialisation
            dmin = D[:, med].min(1) ** 2
            med.append(int(rng.choice(len(traj), p=dmin / dmin.sum())) if dmin.sum() > 0 else int(rng.integers(len(traj))))
        for _ in range(100):
            lab = D[:, med].argmin(1)
            new = [int(np.flatnonzero(lab == c)[D[np.ix_(lab == c, lab == c)].sum(1).argmin()]) if (lab == c).any() else med[c]
                   for c in range(k)]
            if new == med:
                break
            med = new
        cost = D[:, med].min(1).sum()
        if best is None or cost < best[0]:
            best = (cost, med, D[:, med].argmin(1))
    _, med, lab = best
    order = np.argsort([-(lab == c).sum() for c in range(k)])
    template = Chem.MolFromMolFile(os.path.join(args.out, "polymer_aligned.sdf"), removeHs=False)
    snap_dir = os.path.join(args.out, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    snaps = []
    for rank, c in enumerate(order):
        f = med[c]
        m = Chem.Mol(template)
        conf = m.GetConformer()
        for i, p in enumerate(X[f]):
            conf.SetAtomPosition(i, p.tolist())
        name = f"snap_{rank:02d}"
        Chem.MolToMolFile(m, os.path.join(snap_dir, name + ".sdf"), forceV3000=True)
        traj[f].save_pdb(os.path.join(snap_dir, name + ".pdb"))
        snaps.append({"name": name, "frame": int(f + skip), "population": round(float((lab == c).mean()), 4)})
    qc["snapshots"] = snaps
    json.dump(qc, open(os.path.join(args.out, "qc.json"), "w"), indent=2)
    log(f"helix over production: {qc['res_per_turn']['mean']:.2f} +- {qc['res_per_turn']['sd']:.2f} residues/turn, "
        f"rise {qc['rise_A']['mean']:.2f} A, backbone RMSD {qc['backbone_rmsd_A']['mean']:.2f} A, "
        f"N-H...O=C bonds {qc['interresidue_NH_O_bonds']['mean']:.1f} (build: {qc['build']})")
    log(f"{k} snapshots -> {snap_dir} (populations {[s['population'] for s in snaps]})")
    for w in warn:
        log(f"WARNING: {w}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receptor", required=True, help="build_helix output prefix, e.g. receptors/ADMPC_12mer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["setup", "equil", "prod", "analyze", "all"], default="all")
    ap.add_argument("--hexane-vv", type=float, default=0.90)
    ap.add_argument("--padding", type=float, default=1.2, help="nm on each side of the longest polymer extent")
    ap.add_argument("--forcefield", default="openff-2.2.1.offxml")
    ap.add_argument("--charges", default="openff-gnn-am1bcc-1.0.0.pt")
    ap.add_argument("--no-hmr", dest="hmr", action="store_false")
    ap.add_argument("--hydrogen-mass", type=float, default=3.0)
    ap.add_argument("--temperature", type=float, default=298.15)
    ap.add_argument("--nvt-ps", type=float, default=100.0)
    ap.add_argument("--npt-ns-per-stage", type=float, default=1.0)
    ap.add_argument("--prod-ns", type=float, default=100.0)
    ap.add_argument("--prod-restraint", type=float, default=0.0, help="kcal/mol/A^2 on the backbone in production")
    ap.add_argument("--save-ps", type=float, default=100.0)
    ap.add_argument("--discard", type=float, default=0.2, help="fraction of production discarded before clustering")
    ap.add_argument("--n-snapshots", type=int, default=10)
    ap.add_argument("--platform", default="auto")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = log_to(os.path.join(args.out, "md_receptor.log"))
    stages = ["setup", "equil", "prod", "analyze"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "setup" and os.path.exists(os.path.join(args.out, "system.xml")) and not args.force:
            log("setup: done (system.xml exists)")
            continue
        {"setup": stage_setup, "equil": stage_equil, "prod": stage_prod, "analyze": stage_analyze}[st](args, log)


if __name__ == "__main__":
    main()
