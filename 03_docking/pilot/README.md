# Docking pilot

Docks matched enantiomer pairs into the MD snapshot ensembles and answers one question with pre-set
thresholds: **does a docking ΔΔG know anything about enantioselectivity that the fingerprint model does not?**

Nothing here is meant to be a predictor yet. It is a measurement, with the controls needed to tell signal
from search noise.

## What runs

| Step | Script | Output |
| --- | --- | --- |
| 1 | `pilot_select.py` | `pilot/pilot.csv` — molecules from the **locked holdout** of `L1_log_alpha` |
| 2 | `prep_ligands.py` | `pilot/ligands.csv` + PDBQT files — enantiomer pairs, axes frozen |
| 3 | `prep_receptor.py` | `receptors_dock/<CSP>/` — rigid receptors, boxes, mirrored controls |
| 4 | `dock.py` | `dock/poses/...` — every pose kept |
| 5 | `analyze_docking.py` | `dock/poses.parquet`, `dock/molecule_summary.csv` |
| 6 | `gates.py` | `dock/gates.json` — the go/no-go report |

## Prerequisites

1. **Receptor stage finished** — `md/ADMPC/snapshots/` and `md/CDMPC/snapshots/` with `atoms.json` and
   `qc.json`. The ADMPC ensemble serves CSP core **AD**, CDMPC serves **OD**; `run_pilot.sh` maps them.
2. **The regression ladder run** whose holdout defines the pilot, i.e. `runs_reg/L1_log_alpha/` with
   `splits.csv`, `holdout_predictions.csv`, `metrics.json`, plus `targets/targets.parquet`.
3. **The `cspdock` environment** from the receptor stage. It already contains Meeko, Vina and RDKit.
4. **Uni-Dock** for GPU docking (optional but much faster). CPU Vina works and is used automatically if
   `unidock` is not on `PATH`.

### Uni-Dock on an RTX 50-series card

Release 1.2.0 added `sm_120` builds; it needs CUDA 12.8+ and driver R570+.

```bash
micromamba activate cspdock
git clone https://github.com/dptech-corp/Uni-Dock.git && cd Uni-Dock/unidock
cmake -B build -DFETCH_BOOST=ON && cmake --build build -j4
cp build/unidock "$CONDA_PREFIX/bin/"       # anywhere on PATH is fine
unidock --version
```

## Run

```bash
cd pilot
DATA=/path/to/lit_databases_outputs \
RECEPTOR_STAGE=/path/to/receptor_stage \
RUNS=/path/to/runs_reg \
TARGETS=/path/to/targets/targets.parquet \
bash run_pilot.sh --probe 10          # 10 molecules first: measures dockings/hour
```

Read the `dockings/h` figure, then run the full pilot:

```bash
DATA=... RECEPTOR_STAGE=... RUNS=... TARGETS=... bash run_pilot.sh
```

Defaults are 400 molecules per CSP × 2 enantiomers × 3 conformers × 5 snapshots × 2 seeds ≈ 24,000 dockings
per CSP. `dock.py --dry-run` prints the exact count before anything runs. Every step is resumable.

Knobs worth knowing: `SNAPSHOTS`, `CONFORMERS`, `SEEDS`, `N_PER_CSP`, `SEARCH_MODE` (`fast`/`balance`/`detail`),
and `--scoring vinardo` as a second scoring function.

## Reading the gates

Thresholds are fixed in advance so the result cannot be talked into passing.

| Gate | Asks | Passes at |
| --- | --- | --- |
| **0a** noise floor | How large is pure search noise? Enantiomer A in the **mirrored** receptor must score the same as B in the real one, because Vina-family scoring is reflection-blind. | noise SD ≤ ⅓ of the \|ΔΔG\| spread |
| **0b** reproducibility | Does \|ΔΔG\| rank the same way across seeds and across snapshot halves? | ρ ≥ 0.80 |
| **1** signal | Does \|ΔΔG\| track the observed selectivity? | ρ ≥ 0.20, lower CI > 0.05 |
| **2** added value | Do docking features track what the ML baseline got **wrong**? | ρ ≥ 0.10, CI excluding 0, same sign on both CSPs |
| **3** elution order | Does sign(ΔΔG) match the experimental order? | ≥ 65% on the larger-\|ΔΔG\| half |

**Gate 2 is the decision.** Gate 1 can pass simply because large-α molecules are bulky and dock better;
gate 2 asks whether docking adds information the fingerprints already lack.

**Gate 3 will report NOT EVALUABLE**, because ChirSepDB carries no elution order. Supply labels with
`--eeo labels.csv` (`molecule_id, csp, eeo_sign`) if you ever get them; your own lab data is the obvious source.

**If gate 0a fails, raise the search effort, do not conclude anything.** In my integration test at
`--exhaustiveness 4` the noise was 0.056 kcal/mol against a median \|ΔΔG\| of 0.046, so 0a failed exactly as it
should. Use `--search-mode detail` (Uni-Dock) or `--exhaustiveness 32+` (Vina) and re-check before reading
gates 1–3.

## What was verified, and how

- **Enantiomer pairs are exact mirrors.** One enantiomer is built, the other is its reflection, so the two
  conformer ensembles are identical by construction and unequal conformer sampling cannot create a fake ΔΔG.
  Checked per pair: identical internal distance matrices, identical atom typing, and signed chirality
  descriptors that flip sign.
- **The mirror control is exact.** In testing, A-in-mirror matched B-in-real to 0.03–0.04 kcal/mol, which is
  what theory demands and confirms the receptor mirroring, the ligand mirroring and the reflection-blindness
  of the scoring function all at once.
- **Hindered axes are frozen.** A docking search knows nothing about rotation barriers, so an unfrozen biaryl
  axis lets the engine turn one atropisomer into the other mid-search. Freezing is verified per molecule by
  the drop in rotatable-branch count; it worked on BINOL, a tetra-ortho biaryl and an *ortho*-tBu anilide.
- **Enantiomer A has one configuration throughout.** RDKit generates *both* axial isomers when it embeds an
  atropisomer, so conformers are classified by signed descriptor and those of the wrong configuration are
  discarded, not mirrored. Without this, "enantiomer A" is a mixture and ΔΔG is meaningless.
- **The gates detect what is there.** Against planted data, gate 1 gave ρ = 0.94 (PASS) with a real signal and
  ρ = 0.07 (FAIL) without; gate 2 separated a CSP with residual information (ρ = 0.33 PASS) from one without
  (ρ = 0.09 FAIL).

## Known limitations

- **No mobile phase.** Docking sees a bare receptor. The alcohol modifier competes for the same carbamate
  sites, so this is the single largest physical gap, and the reason gate 1's bar is modest.
- **Allenes are excluded** (`--kinds tetra,axial`). RDKit builds allenes **planar** (interplanar angle ≈ 0°),
  which is achiral and therefore unusable; this was measured, not assumed. Planar chirality is excluded too,
  since it needs metals or strained bridges this pipeline does not model.
- **One condition per molecule × CSP.** Docking has no eluent model, so the row nearest the median modifier
  percentage is used and the spread across conditions is recorded in `log_alpha_sd_across_conditions`.
- **The ADMPC receptor is backbone-restrained**, which asserts the NMR 4/3 helix rather than testing it, and
  its intramolecular carbamate hydrogen bonding is lower than the free run's. Dock against both ensembles to
  turn that into a measurement — see below.
- **Scoring functions are not calibrated for ΔΔG at this scale.** Published docking studies separate
  enantiomers by ~0.1–0.2 kcal/mol, which is why gate 0a exists at all.

## Receptor-sensitivity test (recommended)

You have two ADMPC ensembles: the restrained one (correct helix, sparse H-bonding) and the free one
(unwound helix, rich H-bonding). Docking the same pilot into both measures how much the receptor model
matters, which the QM literature says dominates this problem:

```bash
python prep_receptor.py --md /path/to/md/ADMPC_free_100ns --out receptors_dock --name AD_free
python dock.py --pilot pilot --receptors receptors_dock --out dock_free --snapshots 5
python analyze_docking.py --dock dock_free --pilot pilot --receptors receptors_dock
```

Agreement between the two means the receptor model is not the limiting factor. Disagreement quantifies how
much it is — either way it is a reportable result rather than an unresolved modelling choice.

## Send back

`dock/gates.json`, `dock/molecule_summary.csv`, `pilot/pilot_select.json`, `pilot/prep_ligands.json`, and the
`dockings/h` line from the probe run.
