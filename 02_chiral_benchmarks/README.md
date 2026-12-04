# Chiral HPLC benchmark ladder — Dataset A

Group-aware GBDT benchmarks for `resolved_heuristic`, `log(RT_max)` and `log(d_t)` on your ml_ready export,
one feature set ("rung") at a time, on a single locked holdout so that rungs can be compared row-for-row.

## Files

| File | What it does |
| --- | --- |
| `run_ladder.sh` | Featurises once, runs every rung for every head, then summarises |
| `benchmark.py` | One run: task × feature blocks × model, with CV, locked holdout, metrics, artifacts |
| `featurize_mol.py` | Chirality-aware ECFP (as asked), mirror-symmetrised ECFP, stereo-element block, concordance QA |
| `stereo_elements.py` | Detectors for tetrahedral (C, P, S, N…), axial (biaryl, C–N, aryl–C), allene, planar, E/Z elements |
| `featurize_rem3di.py` | Rem3Di step: conformers, then mirror-symmetrised embeddings (separate environment) |
| `summarize_runs.py` | Ladder table + paired group-bootstrap Δ of every run against `L1_<task>` |
| `run_regression_ladder.py` | **v3**: regression ladder on reconstructed log k and log α (plain Python, Windows-friendly) |
| `build_targets.py` | Hold-up time estimate → k1, k2, log k_gm, log α (+ log d_t, log RT_max references) and their cross-paper reproducibility |
| `compose_resolution.py` | Combines the k and α heads into predicted Rs at an assumed plate count |
| `check_rem3di_chirality.py` | Rem3Di environment only: is the checkpoint's chiral path active? |
| `diagnose_ceiling.py` | Cross-paper test–retest ceiling, paper effect, retention confound, estimated α (diagnostic only) |
| `common.py` | Loading, leakage guard, dedupe, group splits, metrics |
| `tests/make_synthetic.py` | Builds a tiny fake export with your schema, to smoke-test the environment |

## Setup (benchmark environment)

Your `requirements.txt` has **both** `rdkit==2025.9.1` and `rdkit-pypi==2022.9.5`. They install the same
`rdkit` module over each other, and the 2022 build lacks things these scripts rely on. Fix first:

```bash
pip uninstall -y rdkit-pypi
pip install --force-reinstall --no-deps rdkit==2025.9.1
pip install lightgbm catboost pyarrow
python -c "import rdkit; print(rdkit.__version__)"    # must print 2025.09.x
```

Optional smoke test (about 1 minute):
```bash
python tests/make_synthetic.py /tmp/fake && DATA=/tmp/fake OUT=/tmp/fake_runs FEAT=/tmp/fake_feat bash run_ladder.sh
```

## Run

`DATA` is the export root, the folder that contains `ml_ready/` and the ECFP NPZ.

```bash
DATA=/path/to/export bash run_ladder.sh                     # all heads: cls rt dt
TASKS=cls DATA=/path/to/export bash run_ladder.sh           # classifier only
MODEL=catboost DEVICE=gpu DATA=... bash run_ladder.sh        # CatBoost on GPU
```

LightGBM `DEVICE=gpu` only works with a GPU build of LightGBM; CPU LightGBM is usually fast enough here.
Expect roughly 5–20 min per run at 100k rows and 3–6k features on CPU; RAM use peaks around 6–10 GB.

### Rem3Di (step 3), in its own environment

Rem3Di needs Python ≥ 3.12, `mace-torch`, `cuequivariance`, `pymatgen>=2026.3`, `zarr>=3.2`. Keep it out
of the benchmark environment; it only has to write `features/rem3di.parquet`.

```bash
# conformers can run in either environment (RDKit only)
python featurize_rem3di.py --data-dir $DATA --out-dir features --phase conformers --n-jobs 32
# in the Rem3Di environment
python featurize_rem3di.py --data-dir $DATA --out-dir features --phase embed \
    --model-dir rem3di-polar --mace-model-path /path/to/mace_backbone.model --device cuda
```
Weights: `Felixb7/rem3di-polar` on Hugging Face (gated). The MACE backbone is downloaded separately under its
own licence, which in practice makes the checkpoint academic-use-only. The HF card warns the weights need a
compatibility branch to load; if loading fails, start there. `run_ladder.sh` adds `L3_*` once the parquet exists.

## Rungs

| Run | Blocks | Purpose |
| --- | --- | --- |
| `L0method_*` | CSP + eluent | How much is predictable from conditions alone |
| `L0mol_*` | ECFP + physchem | How much is predictable from the molecule alone |
| `L1_*` | achiral ECFP + physchem + CSP + eluent | Step (1), the reference |
| `L2_*` | chirality-aware ECFP instead of achiral | Step (2), exactly as you specified |
| `L2s_*` | mirror-symmetrised chirality-aware ECFP + relative-configuration bits | Step (2), corrected for pair targets |
| `L2x_*` | L2s + dataset stereo flags + stereo-element block | Axial / planar / heteroatom chirality |
| `L3_*` | L2x + symmetrised Rem3Di | Step (3) |
| `L1margin_cls` | L1, training labels with a 0.03–0.08 exclusion band | "Safe margin" labels |
| `L1vr_rt`, `L1all_rt` | L1, `log(RT_max·flow)` / paired + singletons | Target variants for the RT head |
| `L1scaf_cls`, `L2xscaf_cls` | Murcko-scaffold groups | Harder OOD test; compare only with each other |

## Design decisions

- **Targets are pair properties.** `RT_max` and `resolved_heuristic` are symmetric in the two enantiomers, so the
  representation must be the same for R and S. Raw chirality-aware ECFP of whichever enantiomer the source happened
  to record is not, and its extra bits appear only on annotated records (a source/provenance proxy). `L2s` takes the
  union over the molecule and its mirror image, with unassigned elements enumerated, so R, S and an unannotated copy
  of a one-centre molecule get identical bits. RDKit's Morgan encodes each centre's label independently, so after
  symmetrisation it can no longer tell cis from trans; `L2s` therefore adds 256 like/unlike bits per stereocentre
  pair, which survive reflection.
- **Axial chirality is detected here, not by RDKit.** `FindPotentialStereo` finds nothing for BINOL, tetra-ortho
  biaryls or anilide axes. `stereo_elements.py` detects hindered axes (≥ 3 ortho-type substituents, both ends
  desymmetrised), allenes, metallocene/arene and cyclophane planar chirality, and heteroatom centres. It works from
  `SMILES_no_stereo` only, so it is annotation-independent. `featurize_mol.py` writes `stereo_concordance.json` and
  `stereo_disagreements.csv` against your provisional flags: please look at the disagreements.
- **Leakage guard.** Besides README §4, these are treated as forbidden because they describe how a record was
  annotated, not the molecule: `stereochemistry_class`, `n_assigned/unassigned_tetra_centers`,
  `SMILES_has_explicit_stereo`, `chiral_centers_CIP`, `n_rdkit_annotated_atrop_axes`, `n_assigned/unassigned_EZ_bonds`.
- **Duplicates.** Rows with identical connectivity, CSP, eluent, flow and RT pair are collapsed (e.g. your
  `LIT0000001`/`LIT0000002`, one annotated and one not). Turn off with `--dedupe none`.
- **Groups.** `--group auto` uses the connected DOI+connectivity components unless one component holds more than 10%
  of rows; then it falls back to connectivity groups and says so. Literature DOIs tend to chain molecules into one
  giant component. `metrics.json → group_stats` shows the sizes.
- **Locked holdout.** Groups are assigned by `hash(salt | group)`, so the same groups are held out in every rung and
  task. Change `--holdout-salt` only to draw a new holdout.
- **Fold hygiene.** Categorical vocabularies, the decision threshold (Youden on dev OOF) and the final tree count are
  set on dev only. Trees need no scaling or imputation; missing stays missing.
- **Label margin** affects training labels only. Evaluation is always on the standard label over all holdout rows,
  plus a `holdout_margin_filtered` view.

## Outputs, per run (`runs/<name>/`)

`metrics.json` (all metrics, 95% group-bootstrap CIs, per-source diagnostics, gain share per block, group stats,
versions), `splits.csv`, `oof_dev.csv`, `holdout_predictions.csv`, `holdout_by_csp.csv`,
`reliability_holdout.csv`, `feature_importance.csv`, `feature_schema.json`, `model_final.*`, `log.txt`.
Across runs: `runs/summary.csv` (one line per run) and `runs/ladder_summary.csv` (paired Δ vs `L1_<task>`).

## v3: regression ladder (run this one)

Copy the v3 files over your existing ones, in the folder that holds `features/`. Then, in `.venv311`:

```powershell
python run_regression_ladder.py --data-dir "C:\path\to\lit_databases_outputs"
```

It reuses `features/` (including `rem3di.parquet`; only its reflection-even half is used), refreshes
`stereo_env.parquet` with the fixed detector in seconds, builds `targets/` for V0 = 2.8, 2.4 and 3.2 mL, runs 14
benchmarks into `runs_reg/`, then summarises and composes. It is resumable: finished runs are skipped
(`--rerun` redoes them, `--only L1_log_alpha,L3e_log_alpha` picks runs). Options: `--model catboost --device gpu`.

Optional, in `.venv312` (about a minute):
```powershell
python check_rem3di_chirality.py --model-dir "rem3di-polar\exp138\polar" --mace-model-path "MACE-POLAR-1-M.model"
```

Send back: `runs_reg/ladder_summary.csv`, `runs_reg/compose_*.json`, `targets/*_report.json`, and the
chirality check's output if you run it.

## v4: applicability domain (run before deciding on docking)

In `.venv311`, after the v3 ladder (about a minute per run, ~2 GB RAM):
```powershell
python domain_diagnostics.py --data-dir "C:\path\to\lit_databases_outputs" --runs-dir runs_reg --run L1_log_alpha
python domain_diagnostics.py --data-dir "C:\path\to\lit_databases_outputs" --runs-dir runs_reg --run L1_log_kgm
```
Writes `runs_reg/<run>/domain_diagnostics.json`. Send both back.

## Ceiling diagnostic

```bash
python diagnose_ceiling.py --data-dir $DATA --out diag     # ~1 min; writes diag/ceiling.json
```
Measures how reproducible the labels are across papers for the same compound and conditions, how much the paper
alone predicts, and how much of `d_t` is retention rather than selectivity. Its RT-derived quantities are scores
for diagnosis, never model inputs.

## What to send back

`runs/ladder_summary.csv`, `features/stereo_concordance.json`, the head of `features/stereo_disagreements.csv`,
and the console log of `featurize_mol.py`. If `L2x` helps, also `runs/L2x_cls/feature_importance.csv`.
