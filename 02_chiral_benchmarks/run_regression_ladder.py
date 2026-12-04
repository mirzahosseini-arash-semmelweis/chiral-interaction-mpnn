#!/usr/bin/env python3
"""
run_regression_ladder.py — v3 ladder on reconstructed targets. Plain Python, so it runs the same from
PowerShell, cmd or bash; paths with spaces are fine.

Heads (all on the same A1 rows with k1 > 0.5, so they are comparable and composable):
  log_kgm     retention (geometric-mean k)          main
  log_alpha   selectivity                           main
  log_dt      reference: what the v1 label thresholded
  log_rt_max  reference: the v1 RT head, on these rows

Rungs per main head:
  L0method   CSP + eluent only                     how much the conditions explain
  L0mol      ECFP + physchem only                  how much the molecule explains
  L1         ECFP + physchem + CSP + eluent        reference
  L2x        L1 with mirror-symmetrised ECFP + stereo block      expected ~L1 on pair targets (check)
  L3e        L1 + Rem3Di reflection-even part      3D descriptor; needs features/rem3di.parquet
Sensitivity: L1 on log_alpha with V0 = 2.4 and 3.2 mL (alpha depends on the assumed hold-up volume).

Resumable: runs whose metrics.json exists are skipped (use --rerun to redo them).

Usage (from the chiral_bench folder, in .venv311):
  python run_regression_ladder.py --data-dir "C:\\path\\to\\lit_databases_outputs"
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="export root: the folder that contains ml_ready/")
    ap.add_argument("--feat-dir", default="features")
    ap.add_argument("--targets-dir", default="targets")
    ap.add_argument("--out-dir", default="runs_reg")
    ap.add_argument("--model", choices=["lgbm", "catboost"], default="lgbm")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--group", default="auto")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-sensitivity", action="store_true")
    ap.add_argument("--no-refresh-stereo", action="store_true",
                    help="keep the existing stereo_env.parquet (v1 had the nitro false positives)")
    ap.add_argument("--only", default=None, help="comma-separated run names to run")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    def call(cmd, label):
        print(f"\n################ {label}\n  {' '.join(cmd)}", flush=True)
        t = time.time()
        r = subprocess.run(cmd)
        if r.returncode != 0:
            sys.exit(f"FAILED: {label} (exit {r.returncode}). Fix and rerun; finished runs will be skipped.")
        print(f"  done in {time.time() - t:.0f}s", flush=True)

    s = lambda name: os.path.join(HERE, name)  # noqa: E731
    os.makedirs(args.targets_dir, exist_ok=True)

    # ---- features
    if not os.path.exists(os.path.join(args.feat_dir, "symchiral_ecfp.npz")):
        call([py, s("featurize_mol.py"), "--data-dir", args.data_dir, "--out-dir", args.feat_dir,
              "--n-jobs", str(args.n_jobs)], "featurize_mol (full)")
    elif not args.no_refresh_stereo:
        call([py, s("featurize_mol.py"), "--data-dir", args.data_dir, "--out-dir", args.feat_dir,
              "--n-jobs", str(args.n_jobs), "--skip-ecfp"], "refresh stereo_env with the fixed detector")
    has_rem3di = os.path.exists(os.path.join(args.feat_dir, "rem3di.parquet"))

    # ---- targets
    main_t = os.path.join(args.targets_dir, "targets.parquet")
    variants = {"": (2.8, main_t)}
    if not args.skip_sensitivity:
        variants["v24"] = (2.4, os.path.join(args.targets_dir, "targets_v0-2.4.parquet"))
        variants["v32"] = (3.2, os.path.join(args.targets_dir, "targets_v0-3.2.parquet"))
    for tag, (v0, path) in variants.items():
        if args.rerun or not os.path.exists(path):
            call([py, s("build_targets.py"), "--data-dir", args.data_dir, "--out", path, "--v0-ml", str(v0)],
                 f"build_targets V0={v0}")

    # ---- runs
    M = "csp,eluent"
    runs = []
    for tgt in ["log_kgm", "log_alpha"]:
        runs += [(f"L0method_{tgt}", tgt, M, main_t), (f"L0mol_{tgt}", tgt, "ecfp,physchem", main_t),
                 (f"L1_{tgt}", tgt, f"ecfp,physchem,{M}", main_t),
                 (f"L2x_{tgt}", tgt, f"symchiral_ecfp,physchem,{M},stereo_flags,stereo_env", main_t)]
        if has_rem3di:
            runs.append((f"L3e_{tgt}", tgt, f"ecfp,physchem,{M},rem3di_even", main_t))
    runs += [("L1_log_dt", "log_dt", f"ecfp,physchem,{M}", main_t),
             ("L1_log_rt_max", "log_rt_max", f"ecfp,physchem,{M}", main_t)]
    for tag in ("v24", "v32"):
        if tag in variants:
            runs.append((f"L1{tag}_log_alpha", "log_alpha", f"ecfp,physchem,{M}", variants[tag][1]))
    if not has_rem3di:
        print("NOTE: features/rem3di.parquet not found -> L3e runs skipped")
    only = set(args.only.split(",")) if args.only else None
    for name, tgt, blocks, tfile in runs:
        if only and name not in only:
            continue
        if not args.rerun and os.path.exists(os.path.join(args.out_dir, name, "metrics.json")):
            print(f"skip {name} (done)")
            continue
        call([py, s("benchmark.py"), "--data-dir", args.data_dir, "--feat-dir", args.feat_dir, "--out-dir", args.out_dir,
              "--run-name", name, "--task", "reg", "--target", tgt, "--targets-file", tfile, "--blocks", blocks,
              "--model", args.model, "--device", args.device, "--group", args.group, "--n-jobs", str(args.n_jobs),
              "--n-boot", str(args.n_boot)], name)

    # ---- summary and composition
    call([py, s("summarize_runs.py"), "--out-dir", args.out_dir, "--n-boot", str(args.n_boot)], "summarize")
    best = "L3e" if has_rem3di else "L2x"
    for rung in ["L1", best]:
        k, a = f"{rung}_log_kgm", f"{rung}_log_alpha"
        if all(os.path.exists(os.path.join(args.out_dir, r, "holdout_predictions.csv")) for r in (k, a)):
            call([py, s("compose_resolution.py"), "--runs-dir", args.out_dir, "--kgm-run", k, "--alpha-run", a,
                  "--n-boot", str(args.n_boot)], f"compose {rung}")
    print(f"\nAll done. Send back: {args.out_dir}/ladder_summary.csv, {args.out_dir}/compose_*.json, "
          f"{args.targets_dir}/*_report.json")


if __name__ == "__main__":
    main()
