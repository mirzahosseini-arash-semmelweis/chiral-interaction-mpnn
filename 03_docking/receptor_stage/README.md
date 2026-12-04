# Chiral CSP receptor stage

Builds the two polysaccharide chiral selectors as regular helices, relaxes each in explicit *n*-hexane/2-propanol,
and clusters the trajectory into a snapshot ensemble for docking.

| Polymer | Columns | Model |
| --- | --- | --- |
| ADMPC — amylose tris(3,5-dimethylphenylcarbamate) | AD, AD-H, AD-3, IA | 12-mer, left-handed 4-fold helix |
| CDMPC — cellulose tris(3,5-dimethylphenylcarbamate) | OD, OD-H, OD-3, IB | 9-mer, left-handed 3-fold helix |

Docking will use the central residues of these helices, so the ends are deliberately capped and ignored.

## 1. Install (once, in WSL)

```bash
cd receptor_stage
bash setup_env.sh
```

It installs micromamba if you have no conda/mamba, creates the `cspdock` environment from `environment.yml`,
prints the versions, and runs OpenMM's self-test. Expect several minutes. The script writes `.python_path`
so the runner finds the interpreter without activating anything.

Re-run with `bash setup_env.sh --recreate` to rebuild the environment from scratch.

**GPU:** `nvidia-smi` must work *inside* WSL. If it does not, install a current NVIDIA driver on the Windows
side (the Linux side needs no driver) and reopen WSL.

## 2. Run

```bash
bash run_receptor.sh                  # both polymers, 100 ns each
bash run_receptor.sh --prod-ns 5      # do this first: checks throughput end to end
```

Everything is resumable. Each stage writes a checkpoint, and re-running the command continues an interrupted
production run and skips stages that already finished. Interrupt with Ctrl-C whenever you like.

Useful flags (passed through to `md_receptor.py`):

| Flag | Default | Purpose |
| --- | --- | --- |
| `--prod-ns` | 100 | production length per polymer |
| `--only ADMPC` | both | run one polymer |
| `--prod-restraint 0.1` | 0 | weak backbone restraint, in kcal/mol/Å², only if a helix unwinds |
| `--n-snapshots` | 10 | snapshots clustered out of production |
| `--hexane-vv` | 0.90 | hexane fraction of the mobile phase |
| `--platform CPU` | auto | force a platform; `auto` tries CUDA, then OpenCL, then CPU |
| `--discard` | 0.2 | fraction of production dropped before clustering |

Run the two polymers in parallel only if you have the VRAM for it; sequentially is safer and
`run_receptor.sh` does that by default.

## 3. What to check when it finishes

`run_receptor.sh` prints a summary and the numbers live in `md/<POLYMER>/qc.json`:

- **residues per turn** and **rise** — should stay close to the build values (ADMPC 3.98 and 3.80 Å,
  CDMPC 3.00 and 5.10 Å). The script warns past 0.4 residues/turn or 0.6 Å.
- **central backbone RMSD** — under about 2.5 Å means the fold held. Larger means the helix is coming apart.
- **inter-residue N–H···O=C bonds** — the intramolecular hydrogen bonds that stiffen these polymers. A count
  that falls to zero over the run is a sign the model is losing its secondary structure.
- **φ_H, ψ_H** — the glycosidic angles, for comparison with the build and with the literature.
- **snapshot populations** — how the 10 snapshots split the trajectory. One cluster holding almost everything
  means the helix barely moved; an even spread across ten means it is very flexible.

`qc_timeseries.csv` has the per-frame values, which is the file that shows whether a drift is a slow trend or
an early transient.

**Send back:** `md/*/qc.json`, `md/*/qc_timeseries.csv`, `receptors/*_build.json`.

## 4. Troubleshooting

**The CUDA platform is missing** (`CUDA present: False`). The MD still runs on CPU, roughly 10–30× slower.
To fix, check `nvidia-smi` inside WSL, then force a CUDA runtime that matches the driver:

```bash
micromamba install -n cspdock -c conda-forge "cuda-version=12.8"
# then re-verify
micromamba run -n cspdock python -m openmm.testInstallation
```

OpenMM compiles its kernels at runtime, so an RTX 50-series card needs `cuda-nvrtc` ≥ 12.8.

**`OSError: Packmol not found`.** `md_receptor.py` puts its own interpreter's directory on `PATH`, so this
only appears if packmol is genuinely absent: `micromamba install -n cspdock -c conda-forge packmol`.

**Out of GPU memory.** Lower `--padding` (default 1.2 nm each side) to shrink the solvent box, or run with
`--platform CPU`.

**A helix unwinds** (large backbone RMSD, residues/turn drifting). Re-run that polymer with
`--prod-restraint 0.1 --force`. A restrained backbone is a weaker model than a free one, so say so in the
methods if you use it. This outcome is itself a result worth reporting: the published models are built on
case-by-case evidence, and whether a free 9–12-mer holds its fold in hexane/IPA on this force field is an
open question.

**Starting over for one polymer.** Delete `md/<POLYMER>/` and re-run; add `--force` to redo a finished stage.

## 5. Files

| File | Role |
| --- | --- |
| `build_helix.py` | builds the derivatised oligomer as an exact helix; writes `.sdf`, `.pdb`, `_atoms.json`, `_build.json` |
| `md_receptor.py` | setup → equilibration → production → analysis; writes `qc.json`, `qc_timeseries.csv`, `snapshots/` |
| `run_receptor.sh` | runs both polymers and prints the summary |
| `setup_env.sh`, `environment.yml` | environment and verification |

`_atoms.json` carries the atom indices the later stages need: backbone, per-residue rings, glycosidic
linkages, carbamate N–H donors, carbonyl acceptors and aromatic rings. The docking box and the interaction
fingerprints are built from it, so keep it with the snapshots.

Both scripts have `--help` with the full option list.

## 6. Assumptions worth knowing

- **ADMPC** starts from the published NMR angles for the left-handed 4/3 helix (φ_H −68.5°, ψ_H −42.0°),
  refined to the nearest pair giving exactly 4-fold with this ring geometry (−61.0°, −38.1°). Both values are
  recorded in `_build.json`.
- **CDMPC is inferred, not published.** No glycosidic angles exist for it in the literature. The builder fits
  angles that give a 3-fold helix at 5.1 Å rise — from the fibre-XRD 3/2 helix and the CTPC SAXS pitch of
  0.51 nm — with the same screw sense as ADMPC, then picks the lower-energy of the two solutions. This is the
  weakest assumption in the receptor model and the thing an independent build would most usefully test.
- **Rise depends on the ring template** (MMFF chair), so ADMPC's 3.80 Å is approximate.
- The silica support is not modelled, and neither is the immobilisation chemistry of IA/IB.

## Sources

- [Structural analysis of ADMPC by NMR](https://pubs.acs.org/jacsat/article/124/42/12583/3537523/Structural-Analysis-of-Amylose-Tris-3-5) — left-handed 4/3 helix, φ_H/ψ_H (J. Am. Chem. Soc. 2002)
- [MD simulations of amylose- and cellulose-based selectors](https://pmc.ncbi.nlm.nih.gov/articles/PMC10647714/) — helix types, oligomer lengths, force fields, solvent choices (Molecules 2023)
- [Chain stiffness of cellulose tris(phenylcarbamate)](https://link.springer.com/article/10.1007/s00289-017-2094-z) — CTPC helix rise 0.51 nm by SAXS
- [QM simulation of enantioseparation on polysaccharide CSPs](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12258693/) — why cutouts below dimer size fail (Chem. Eur. J. 2025)
