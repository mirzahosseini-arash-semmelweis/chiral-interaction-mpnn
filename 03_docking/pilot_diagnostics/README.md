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

---

# Diagnostics after a failed pilot

The pilot answered its question: **the docking ΔΔG was too noisy to be worth building on, and probably too
weak even if it were quiet.** The numbers, from `dock/gates.json`:

| quantity | value | what it means |
|---|---|---|
| split-half reliability of the snapshot-averaged ΔΔG | 0.165 | the ΔΔG mostly does not reproduce |
| largest \|ρ\| it could show against anything | 0.41 | √reliability — a hard ceiling |
| noise within a (snapshot, seed) block | 0.61 kcal/mol | |
| true spread between molecules | 0.13 kcal/mol | noise is ~5× the signal |
| noise-corrected ρ vs log α | ≈0.18 | against a pre-set bar of 0.20 |

Two different things could cause that, and they need different fixes. These scripts separate them.

## Run this first: `reliability.py` (costs nothing)

```bash
python reliability.py --poses dock/poses.parquet --pilot pilot --out dock --per-csp
```

Decomposes the per-block ΔΔG into between-molecule and within-molecule variance, reports ICC(1), the
reliability of the average, the ceiling √reliability, the observed and noise-corrected ρ, and — the line that
decides whether to spend compute — **how many blocks per molecule would be needed to reach the bar by
sampling alone.** It also measures reliability directly by split-half as a check on the model; on test data
with a known ICC of 0.200 both routes returned 0.23/0.73, and the noise-corrected ρ recovered a built-in
0.55 as 0.48.

If the noise-corrected ρ is itself below the bar, stop: a perfectly reproducible ΔΔG from this scoring
function and this rigid receptor would still fail, and neither diagnostic below will change that.

## Diagnostic 1 — the scoring function (`rescore_xtb.py`, cheap, do this one first)

Vina is a sum of smooth pairwise terms with a hydrophobic/polar split: no directional hydrogen bonding, no
electrostatics to speak of, no proper dispersion — which is precisely where a 0.1–1 kcal/mol
enantiodiscrimination comes from. This rescores **poses you already have**, so there is no re-docking.

```bash
conda install -c conda-forge xtb                    # or micromamba install -p <env> -c conda-forge xtb
python prep_ligands.py --pilot pilot/pilot_molecules.csv --out pilot_diag --require-frozen-axes
python rescore_xtb.py --dock dock --pilot pilot_diag --receptors receptors_dock --out rescore --dry-run
python rescore_xtb.py --dock dock --pilot pilot_diag --receptors receptors_dock --out rescore
```

`E_int = E(complex) − E(cutout) − E(ligand at its pose geometry)`, on whole residues within 6 Å of the poses
with broken glycosidic bonds capped by hydrogen. One cutout is built per (CSP, snapshot, site, molecule) and
**shared by both enantiomers**, so the receptor term cancels exactly in ΔΔG instead of contributing its own
noise. Measured here: ~2 s per pose with GFN-FF on ~440-atom complexes.

Three things in this script exist because testing found they were needed:

- **The ligand is relaxed in the frozen pocket before scoring** (`$fix` on the cutout; verified to hold the
  receptor to 0.0 Å). A docked pose routinely has contacts a tenth of an ångström too short, which a real
  potential answers with tens of kcal/mol. Single-point rescoring of rigid poses *adds* variance; `--no-relax`
  exists only to measure that.
- **Hydrogens are put back from the SDF, not guessed.** A docked PDBQT has had its non-polar hydrogens merged
  away, so a pose alone is not a molecule. `prep_ligands.py` now writes a per-ligand SDF and the
  `pdbqt_atom_order` mapping; the merged hydrogens are placed by MMFF with every docked atom held fixed
  (verified to reproduce pose coordinates to 0.0000 Å). Rerunning `prep_ligands.py` is therefore required.
- **Clash guards, before and after.** A pose whose docked atoms come closer than `--min-contact` is reported,
  not scored; and if the relaxation fails to escape a clash (`--min-contact-after`) the row is excluded from
  the summary but kept in the CSV. Without these, a handful of stuck geometries at +400 kcal/mol set the
  scale for everything.

Watch the note about ligand shift: if the relaxation moves the ligand more than ~1.5 Å on average it is
re-posing rather than cleaning up, and the rescored ranking should be read as a local re-dock.

Output `rescore/molecule_summary_xtb.csv` has the same shape as the docking summary, so `gates.py` runs on it
unchanged — but pass `--sane-dg-min -200 --sane-dg-max 20`, since its default window is calibrated for a Vina
score, not an interaction energy.

## Diagnostic 2 — the search (`prep_receptor.py --sites`, needs a re-dock)

The pilot's box spanned six residues plus margin: ~29,500 Å³ covering several grooves, so two seeds were not
scoring the same site. `--sites N` finds single-groove pockets instead:

```bash
python prep_receptor.py --md ../receptor_stage/md/ADMPC --out receptors_tight --name AD --sites 4
python dock.py --pilot pilot --receptors receptors_tight --out dock_tight --snapshots 5
python analyze_docking.py --dock dock_tight --pilot pilot --receptors receptors_tight
```

Sites are **found, not assumed**: candidate centres on a cylindrical grid over the central band are kept if a
ligand atom could sit there (nothing within 3 Å) and the spot is enclosed (≥60 heavy atoms within 8 Å), then
thinned to one per 7 Å. A window of consecutive residues would not work — one helical turn's side chains point
in every radial direction, so their centroid lands on the helix axis, inside the polymer. Each site reports its
radius, axial position, enclosure, clearance and **open volume**; on a built ADMPC 8-mer the four sites came
out at r = 7.2 Å inside a 10.3 Å polymer with ~1000 Å³ open each, against a 15 Å box, and the script warns
below 400 Å³.

`dock.py --sites` docks each site separately (`-1` all, `N` first N, `0` ignore). `analyze_docking.py` takes
the **minimum over sites** per ligand, so every molecule still gets one ΔG per snapshot and the run stays
comparable with the whole-region one; it also writes `site_usage.csv` saying which site won how often — a site
that never wins is wasted compute in the full run — and warns if the two enantiomers mostly pick *different*
sites, in which case the ΔΔG is comparing two pockets rather than two fits in one. Fingerprints then average
only poses within 2 kcal/mol of each ligand's best (`--ifp-window`), because with several boxes most poses
come from grooves that did not bind.

**The number to watch is reliability, not ρ.** A tighter box should raise reliability. If reliability rises and
ρ does not, the ΔΔG is reproducible and wrong — which points back at the scoring function or the receptor.

## The axis-freeze count, corrected

The pilot reported `axis_freeze_failed: 29` of 147. That check compared one branch count against
`n_free − n_smarts`, which disagrees whenever the arithmetic does not line up even though the bond is rigid:
an axis already non-rotatable (ring-bridged, or amide-like and rigidified by Meeko's defaults) removes no
branch; one SMARTS can match several bonds in a symmetric molecule and remove more than one; a SMARTS that
fails to generate leaves the count short. None of those mean the axis can turn, and the report recorded no
per-molecule detail, so the 29 could not be classified after the fact.

It now checks what matters — **whether the axis appears in the written torsion tree**, which is what the
docking engine reads — per axis, and writes `axis_freeze_report.csv` with one row per axis: `frozen_by_smarts`,
`rigid_already`, or `not_frozen`. Only the last is a failure; `--require-frozen-axes` deletes those molecules'
files and drops them from the manifest so a run can never score a molecule whose atropisomerism the search can
invert.

The SMARTS generator was also wrong in a way that mattered: a one-shell neighbourhood of a biaryl axis reduces
to `[#6]:[#6](:[#6])-[#6](:[#6]):[#6]`, which matches *any* biaryl bond, so in a molecule with a second,
freely rotating biaryl the script was quietly freezing that too. Candidates are now tried from specific to
general and scored by how many bonds each would really freeze, and the number is reported per axis
(`bonds_matched_by_smarts`); over-freezing of non-axis bonds is counted in `prep_ligands.json`.

## Everything at once

```bash
bash run_diagnostics.sh reliability     # free, run first
bash run_diagnostics.sh rescore         # cheap
bash run_diagnostics.sh tightbox        # needs a re-dock
```

## Send back

`dock/reliability.json`, `rescore/gates.json`, `rescore/reliability.json`, `rescore/rescore_xtb.json`,
`dock_tight/gates.json`, `dock_tight/reliability.json`, `pilot_diag/prep_ligands.json`,
`pilot_diag/axis_freeze_report.csv`, `receptors_tight/*/receptor_prep.json`.
