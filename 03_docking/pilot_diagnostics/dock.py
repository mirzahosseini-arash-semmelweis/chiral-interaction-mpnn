#!/usr/bin/env python3
"""
dock.py — dock the pilot ligands into the snapshot ensembles, batched and resumable.

Jobs are (CSP, snapshot, receptor variant, seed) x all ligand files for that CSP. One batch per group, so
Uni-Dock can keep the GPU fed. Receptor variants:
  real    the snapshot as built
  mirror  the snapshot reflected through z, used only for enantiomer A, as the gate 0a noise control

Engines, picked automatically unless --engine is given:
  unidock  GPU (needs CUDA 12.8+ and driver R570+ for RTX 50-series); batches with --gpu_batch
  vina     CPU fallback, same scoring function, much slower; fine for a timing probe or a small subset

Resumable: every finished job is appended to jobs.csv and skipped on the next run. --dry-run prints the plan
and the job count without running anything, which is what you want before committing a long run.

Writes under --out: poses/<csp>/<snapshot>/<variant>/seed<k>/<ligand>_out.pdbqt, jobs.csv, dock.json

Usage:
  python dock.py --pilot pilot --receptors receptors_dock --out dock --dry-run
  python dock.py --pilot pilot --receptors receptors_dock --out dock --snapshots 5 --seeds 2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

SEARCH_MODES = ("fast", "balance", "detail")


def find_engine(pref):
    for name, exe in (("unidock", "unidock"), ("vina", "vina")):
        if pref in (None, "auto", name):
            p = shutil.which(exe)
            if p:
                return name, p
    if pref and pref not in (None, "auto"):
        sys.exit(f"--engine {pref} requested but '{pref}' is not on PATH")
    sys.exit("neither 'unidock' nor 'vina' found on PATH")


def parse_scores(path):
    """All models in a docked PDBQT -> list of (mode_index, score, rmsd_lb, rmsd_ub)."""
    out, mode = [], 0
    for ln in open(path):
        if ln.startswith("REMARK VINA RESULT"):
            parts = ln.split()
            try:
                out.append((mode, float(parts[3]), float(parts[4]), float(parts[5])))
                mode += 1
            except (IndexError, ValueError):
                pass
    return out


def build_jobs(args):
    lig = pd.read_csv(os.path.join(args.pilot, "ligands.csv"))
    pilot = pd.read_csv(os.path.join(args.pilot, "pilot.csv"))
    mol_csp = pilot.groupby("CSP_core")["molecule_id"].apply(lambda s: sorted(set(s))).to_dict()
    jobs = []
    for csp, mols in mol_csp.items():
        rdir = os.path.join(args.receptors, csp)
        bpath = os.path.join(rdir, "boxes.json")
        if not os.path.exists(bpath):
            print(f"  WARNING: no receptors for CSP {csp} at {rdir}; skipped")
            continue
        boxes = json.load(open(bpath))
        order = sorted(boxes, key=lambda k: -(boxes[k].get("population") or 0))
        snaps = order[: args.snapshots]
        ligs = lig[lig["molecule_id"].isin(mols)]
        if args.limit_molecules:
            keep = sorted(set(ligs["molecule_id"]))[: args.limit_molecules]
            ligs = ligs[ligs["molecule_id"].isin(keep)]
        ligs = ligs[ligs["conformer"] < args.conformers]
        mirror_mols = sorted(set(ligs["molecule_id"]))[:: max(1, int(round(1 / args.mirror_frac)))] if args.mirror_frac > 0 else []
        for snap in snaps:
            # single-groove site boxes if prep_receptor found them, else the one whole-central-region box
            all_sites = boxes[snap].get("sites") or []
            if all_sites and args.sites != 0:
                use = all_sites if args.sites < 0 else all_sites[: args.sites]
            else:
                use = [{"site_id": "all", "center": boxes[snap]["center"], "size": boxes[snap]["size"],
                        "center_mirror": boxes[snap]["center_mirror"]}]
            for site in use:
                for seed_i in range(args.seeds):
                    for variant in ("real", "mirror"):
                        sub = ligs if variant == "real" else ligs[(ligs["enantiomer"] == "A") & (ligs["molecule_id"].isin(mirror_mols))]
                        if not len(sub):
                            continue
                        rec = os.path.join(rdir, snap + (".pdbqt" if variant == "real" else "_mirror.pdbqt"))
                        centre = site["center"] if variant == "real" else site["center_mirror"]
                        jobs.append({"csp": csp, "snapshot": snap, "site": site["site_id"], "variant": variant,
                                     "seed_index": seed_i, "seed": args.seed0 + 1000 * seed_i, "receptor": rec,
                                     "center": centre, "size": site["size"],
                                     "ligands": sub["path"].tolist(), "ligand_ids": sub["ligand_id"].tolist()})
    return jobs, lig


def run_batch(job, args, engine, exe, outdir):
    os.makedirs(outdir, exist_ok=True)
    cx, cy, cz = job["center"]
    sx, sy, sz = job["size"]
    common = ["--receptor", job["receptor"], "--center_x", f"{cx}", "--center_y", f"{cy}", "--center_z", f"{cz}",
              "--size_x", f"{sx}", "--size_y", f"{sy}", "--size_z", f"{sz}", "--seed", str(job["seed"]),
              "--num_modes", str(args.num_modes), "--dir", outdir]
    if engine == "unidock":
        cmd = [exe] + common + ["--scoring", args.scoring, "--search_mode", args.search_mode,
                                "--gpu_batch"] + job["ligands"]
    else:
        cmd = [exe] + common + ["--scoring", args.scoring, "--exhaustiveness", str(args.exhaustiveness),
                                "--cpu", str(args.cpu)]
        for lg in job["ligands"]:
            cmd += ["--batch", lg]
    t = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-500:]
        return None, dt, f"exit {proc.returncode}: {tail}"
    return dt, dt, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default="pilot")
    ap.add_argument("--receptors", default="receptors_dock")
    ap.add_argument("--out", default="dock")
    ap.add_argument("--engine", default="auto", choices=["auto", "unidock", "vina"])
    ap.add_argument("--snapshots", type=int, default=5, help="most populated N snapshots per CSP")
    ap.add_argument("--sites", type=int, default=-1,
                    help="single-groove site boxes to use per snapshot, when prep_receptor.py --sites found "
                         "them: -1 all of them, N the first N, 0 ignore them and use the whole-central-region "
                         "box. Each site is a separate search, so the batch count scales with this.")
    ap.add_argument("--conformers", type=int, default=3, help="conformers per enantiomer to dock")
    ap.add_argument("--seeds", type=int, default=2, help="independent searches; 2 is the minimum for gate 0b")
    ap.add_argument("--seed0", type=int, default=20261122)
    ap.add_argument("--mirror-frac", type=float, default=0.25, help="share of molecules also docked into the mirrored receptor")
    ap.add_argument("--scoring", default="vina", choices=["vina", "vinardo"])
    ap.add_argument("--search-mode", default="balance", choices=list(SEARCH_MODES))
    ap.add_argument("--exhaustiveness", type=int, default=16, help="vina engine only")
    ap.add_argument("--cpu", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="vina engine only")
    ap.add_argument("--num-modes", type=int, default=9)
    ap.add_argument("--limit-molecules", type=int, default=None, help="timing probe: dock only the first N molecules")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs, lig = build_jobs(args)
    n_dock = sum(len(j["ligands"]) for j in jobs)
    nsites = len({(j["csp"], j["snapshot"], j["site"]) for j in jobs}) / max(
        1, len({(j["csp"], j["snapshot"]) for j in jobs}))
    print(f"{len(jobs)} batches, {n_dock:,} individual dockings "
          f"({args.snapshots} snapshots x {nsites:.0f} site(s) x {args.conformers} conformers x "
          f"{args.seeds} seeds, mirror control on {args.mirror_frac:.0%} of molecules)")
    if nsites > 1:
        ex = next(j for j in jobs if j["site"] != "all")
        print(f"  site boxes in use: edge {ex['size'][0]:.0f} A. A pose is scored per site; analyze_docking.py "
              f"takes the best site per ligand, so every molecule still gets one dG per snapshot.")
    by_csp = {}
    for j in jobs:
        by_csp.setdefault(j["csp"], [0, 0])
        by_csp[j["csp"]][0] += 1
        by_csp[j["csp"]][1] += len(j["ligands"])
    for c, (nb, nd) in sorted(by_csp.items()):
        print(f"  {c}: {nb} batches, {nd:,} dockings")
    if args.dry_run:
        print("\n--dry-run: nothing executed. Measure throughput first with e.g. --limit-molecules 10")
        return
    engine, exe = find_engine(args.engine)
    print(f"engine: {engine} ({exe})")

    done_path = os.path.join(args.out, "jobs.csv")
    done = set()
    if os.path.exists(done_path):
        d = pd.read_csv(done_path)
        if "site" not in d.columns:      # jobs.csv from a run before site boxes existed
            d["site"] = "all"
        done = set(zip(d["csp"], d["snapshot"], d["site"].fillna("all"), d["variant"], d["seed_index"]))
        print(f"resuming: {len(done)} batches already finished")
    rows, t0, failures = [], time.time(), []
    for i, j in enumerate(jobs):
        key = (j["csp"], j["snapshot"], j["site"], j["variant"], j["seed_index"])
        if key in done:
            continue
        outdir = os.path.join(args.out, "poses", j["csp"], j["snapshot"], j["site"], j["variant"],
                              f"seed{j['seed_index']}")
        dt, _, err = run_batch(j, args, engine, exe, outdir)
        n_out = len(glob.glob(os.path.join(outdir, "*.pdbqt")))
        row = {**{k: j[k] for k in ("csp", "snapshot", "site", "variant", "seed_index", "seed")},
               "n_ligands": len(j["ligands"]), "n_outputs": n_out, "seconds": round(dt or 0, 1),
               "engine": engine, "scoring": args.scoring,
               "search_mode": args.search_mode if engine == "unidock" else f"exh{args.exhaustiveness}",
               "error": err or ""}
        rows.append(row)
        pd.DataFrame([row]).to_csv(done_path, mode="a", header=not os.path.exists(done_path), index=False)
        if err:
            failures.append((key, err))
            print(f"  [{i + 1}/{len(jobs)}] FAILED {key}: {err[:160]}")
        else:
            rate = sum(r["n_ligands"] for r in rows) / max(time.time() - t0, 1e-9)
            print(f"  [{i + 1}/{len(jobs)}] {j['csp']}/{j['snapshot']}/{j['site']}/{j['variant']}/"
                  f"seed{j['seed_index']}: {n_out}/{len(j['ligands'])} poses in {dt:.0f}s "
                  f"({rate * 3600:,.0f} dockings/h)")
    rep = {"args": vars(args), "engine": engine, "n_batches": len(jobs), "n_dockings": n_dock,
           "n_batches_run": len(rows), "n_failed": len(failures),
           "failures": [[list(map(str, k)), e[:300]] for k, e in failures[:10]]}
    with open(os.path.join(args.out, "dock.json"), "w") as fh:
        json.dump(rep, fh, indent=2, default=str)
    print(f"\n{len(rows)} batches run, {len(failures)} failed. Next: python analyze_docking.py --dock {args.out}")


if __name__ == "__main__":
    main()
