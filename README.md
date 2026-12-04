# Chiral Interaction MPNN (`chiral-interaction-mpnn`)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24827578.svg)](https://doi.org/10.5281/zenodo.24827578)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-00CC00)](https://www.rdkit.org/)

**Parity-equivariant message-passing neural networks (MPNNs), gradient-boosted benchmark ladders, and molecular docking diagnostics for predicting chiral HPLC enantioseparation.**

> **Data & Model Artifacts Availability:** To keep this repository lightweight and respect upstream dataset licensing, **only Python source code (`.py`) is hosted here**. All processed datasets, intermediate features, docking ensembles, and trained model checkpoints are archived on Zenodo at **[https://doi.org/10.5281/zenodo.24827578](https://doi.org/10.5281/zenodo.24827578)**. Raw source databases (ChirSepDB, QGeoGNN) and gated third-party weights (`rem3di` / MACE backbones) are excluded and must be obtained from their original sources.

---

## Overview

Chromatographic separation of enantiomers on chiral stationary phases (CSPs) is a **pair property**: retention maxima ($\text{RT}_{\max}$), retention factors ($\log k$), selectivity ($\log \alpha$), and separation outcomes are symmetric under reflection ($R \leftrightarrow S$). Standard chiral molecular representations either discard stereochemistry entirely or encode whichever arbitrary enantiomer was annotated in the literature—introducing provenance leakage rather than physical chiral discrimination.

This repository implements an end-to-end, leakage-controlled computational framework across four stages:

1. **Data Harmonization & Leakage-Free Splits (`01_data_restructuring/`):** Cleans, standardizes, and deduplicates chiral HPLC records across ChirSepDB and QGeoGNN, constructs group-locked splits (`DOI + connectivity` connected components), and exports ML-ready views.
2. **Feature-Ladder Benchmarks (`02_chiral_benchmarks/`):** Evaluates LightGBM/CatBoost models across progressive feature rungs (`L0` conditions/molecule-only $\rightarrow$ `L1` achiral ECFP4 $\rightarrow$ `L2s` mirror-symmetrized chiral ECFP4 + relative configuration bits $\rightarrow$ `L2x` tetrahedral/axial/planar/helical detectors $\rightarrow$ `L3` symmetrized 3D Rem3Di embeddings) against measured cross-paper reproducibility ceilings.
3. **Physics-Based Docking Pilot & Diagnostics (`03_docking/`):** Builds explicit-solvent MD ensembles of polysaccharide CSPs (ADMPC 4/3 helix and CDMPC 3/2 helix), docks exact mirror-image enantiomer pairs with frozen atropisomeric axes, and evaluates pre-registered statistical gates, GFN-FF (`xTB`) relaxation rescoring, and groove-level pocket localization.
4. **Chiral Interaction MPNN (`04_chiralNN/`):** Trains an $O(3)$-parity-aware message-passing neural network in which an achiral molecular backbone is strictly invariant to reflection, while tetrahedral and axial stereocenters enter exclusively through a **reflection-odd pseudoscalar channel** ($\hat{\chi}$) annihilated by an invariant quadratic interaction form ($v v^\top$).

---

## Repository Structure

```text
chiral-interaction-mpnn/
├── 01_data_restructuring/     # Cleaning, solvent/CSP standardization, cross-DB join, ML exports
│   ├── chirsep_explore.py
│   ├── qgeo_explore_atrop.py
│   └── make_literature_ml_datasets.py
├── 02_chiral_benchmarks/      # GBDT benchmark ladder, stereo-element detection & diagnostics
│   ├── featurize_mol.py
│   ├── stereo_elements.py
│   ├── featurize_rem3di.py
│   ├── benchmark.py
│   ├── run_regression_ladder.py
│   ├── build_targets.py
│   ├── compose_resolution.py
│   ├── domain_diagnostics.py
│   ├── diagnose_ceiling.py
│   ├── summarize_runs.py
│   └── common.py
├── 03_docking/                # MD CSP receptor builders, mirror-controlled docking & xTB rescoring
│   ├── build_helix.py
│   ├── md_receptor.py
│   ├── pilot_select.py
│   ├── prep_ligands.py
│   ├── prep_receptor.py
│   ├── dock.py
│   ├── analyze_docking.py
│   ├── gates.py
│   ├── reliability.py
│   └── rescore_xtb.py
├── 04_chiralNN/               # Conformer signed volumes, parity gates & Chiral MPNN training
│   ├── 01_prepare_data_and_splits.py
│   ├── 02_generate_conformers.py
│   ├── 03_featurise.py
│   ├── 04_train.py
│   ├── 05_baselines_and_holdout.py
│   └── 06_aggregate_seeds.py
├── LICENSE                    # GNU General Public License v3.0
└── README.md
```

---

## Getting Started & Zenodo Data Setup

### 1. Download Archived Data & Artifacts
Download and extract the archived working directory from Zenodo (**[DOI: 10.5281/zenodo.24827578](https://doi.org/10.5281/zenodo.24827578)**). The archive contains the precomputed `lit_databases_outputs/`, `ml_ready/`, `features/`, `runs_reg/`, `receptor_stage/`, and `outputs/` directories referenced by the scripts below.

### 2. Core Python Environment
Create a clean Python 3.11+ environment (note: ensure `rdkit>=2025.09` is installed cleanly without legacy `rdkit-pypi` conflicts):

```bash
conda create -n chiral-mpnn python=3.11 -y
conda activate chiral-mpnn
conda install -c conda-forge rdkit=2025.9.1 numpy pandas scipy scikit-learn lightgbm catboost pyarrow matplotlib umap-learn pytorch -y
```

*Optional specialized environments (only required if regenerating 3D/MD/QM intermediates from scratch):*
* **Rem3Di Embeddings (`02_chiral_benchmarks/featurize_rem3di.py`):** Requires Python $\ge 3.12$, `mace-torch`, `cuequivariance`, `pymatgen>=2026.3`, and gated access to `Felixb7/rem3di-polar` + MACE backbone weights on Hugging Face.
* **MD & Docking (`03_docking/`):** Requires OpenMM, Packmol, Meeko, AutoDock Vina / Uni-Dock, and `xtb` (for GFN-FF rescoring).
* **Atropisomer Refinement (`04_chiralNN/02_generate_conformers.py`):** Optionally calls `xtb` via `--xtb-cmd` for GFN2-xTB axial geometry refinement.

---

## Pipeline Details

### Stage 1: Data Harmonization & Leakage-Free Splits (`01_data_restructuring/`)
* **Cross-Database Reconciliation:** Standardizes CSP chemistries (`CSP_core`, `CSP_backbone`, `CSP_selector`, `CSP_attachment`), mobile-phase compositions (`Eluent_family`, `modifier_pct`, `flow_rate`), and canonical molecular graphs across **ChirSepDB** (~100.2k rows) and **QGeoGNN** (~14.1k reconstructed groups), collapsing only unambiguous one-to-one experimental matches (`Both` provenance).
* **Task Views:**
  * **Dataset A1 (Primary Binary Classification):** Classifies apparent separation via the normalized retention-time difference heuristic $d_t = \frac{|\text{RT}_2 - \text{RT}_1|}{\text{RT}_1 + \text{RT}_2} > 0.05$ (strictly distinguished from chromatographic resolution $R_s$). Excludes records with no detected stereogenic element (`achiral_candidate_flag=True`) from strict binary training.
  * **Dataset A2 (Retention Regression):** Models $\log \text{RT}_{\max}$, $\log k_{\text{gm}}$, and $\log \alpha$ across paired and vetted singleton observations.
  * **Dataset B (Stereoisomer-Specific Retention):** Preserves individual enantiomer/stereoisomer retention assignments from QGeoGNN.
* **Leakage Prevention:** All splits are grouped by connected components of `DOI + molecular connectivity` (`split_group_connected_DOI_and_connectivity`) with a locked holdout set. Annotation metadata (`SMILES_has_explicit_stereo`, `chiral_centers_CIP`, `DOI`, provenance) are strictly quarantined from predictor matrices.

### Stage 2: Feature-Ladder Benchmarks (`02_chiral_benchmarks/`)
Evaluates gradient-boosted decision trees across controlled feature ablations on a single locked holdout:
* `L0method` / `L0mol`: Chromatographic conditions alone vs. molecular structure alone.
* `L1`: Achiral ECFP4 + physicochemical descriptors + CSP + mobile phase (baseline reference).
* `L2s`: Mirror-symmetrized chirality-aware ECFP4 (union over molecule and its reflection) + 256 reflection-invariant relative-configuration (`like`/`unlike`) bit pairs.
* `L2x`: Adds custom SMARTS/graph detectors (`stereo_elements.py`) for tetrahedral (C, P, S, N), hindered axial (biaryl, C–N, aryl–C), allene, planar (metallocene/cyclophane), and $E/Z$ elements.
* `L3`: Adds reflection-even 3D geometric embeddings from Rem3Di.
* **Reproducibility Ceiling (`diagnose_ceiling.py`):** Quantifies inter-laboratory test–retest ceilings across repeated literature measurements so model performance is evaluated against physical measurement noise.

```bash
python 02_chiral_benchmarks/run_regression_ladder.py --data-dir /path/to/lit_databases_outputs
python 02_chiral_benchmarks/diagnose_ceiling.py --data-dir /path/to/lit_databases_outputs --out diag
```

### Stage 3: MD Receptor Ensembles & Docking Pilot (`03_docking/`)
Tests whether physics-based docking of matched enantiomer pairs into explicit-solvent MD ensembles of **ADMPC** (amylose tris(3,5-dimethylphenylcarbamate), 12-mer left-handed 4/3 helix) and **CDMPC** (cellulose tris(3,5-dimethylphenylcarbamate), 9-mer left-handed 3/2 helix) captures residual selectivity ($\Delta\Delta G$) missed by 2D/3D ML baselines:
* **Strict Symmetry Controls:** Enantiomer B is constructed as the exact spatial reflection of Enantiomer A; hindered biaryl/anilide axes are frozen in the torsion tree (`axis_freeze_report.csv`) to prevent mid-search atropisomer inversion; and **Gate 0a** verifies reflection-blindness by comparing Enantiomer A in the mirrored receptor against Enantiomer B in the real receptor.
* **Post-Pilot Diagnostics:** Includes variance-component reliability analysis (`reliability.py`), groove-level pocket localization (`prep_receptor.py --sites`), and constrained GFN-FF interaction energy rescoring (`rescore_xtb.py`) on shared receptor cutouts.

### Stage 4: Chiral Interaction MPNN (`04_chiralNN/`)
Trains a parity-equivariant neural network built on formal reflection symmetry:
* **Invariance by Construction:** The graph backbone encodes only achiral atom/bond attributes and reflection-even $E/Z$ bond geometry. Tetrahedral centers (including pyramidal P(III) and sulfoxides) and axial bonds (evaluated from the dominant conformational energy well) enter exclusively via a reflection-odd pseudoscalar channel $\hat{\chi} \in [-1, 1]$.
* **Built-In Parity Gates (`--self-test`):**
  1. Verifies that a molecule and its mirror image produce **byte-identical** backbone graphs (`03_featurise.py --self-test`).
  2. Verifies exact global parity invariance ($\hat{\chi} \rightarrow -\hat{\chi} \implies \Delta \mu = 0, \Delta \sigma = 0$) while confirming the chiral channel is active (`04_train.py --self-test`).
* **Paired Multi-Seed Evaluation:** Evaluates paired `(seed, fold)` differences between the full chiral model and its `--no-chiral` ablation (`06_aggregate_seeds.py`) to isolate architectural variance from data-split variance.

```bash
# 1. Prepare splits and lock split hash
python 04_chiralNN/01_prepare_data_and_splits.py --data-dir /path/to/ml_ready --out-dir ./outputs

# 2. Generate conformers & compute signed volumes (with parity self-test)
python 04_chiralNN/02_generate_conformers.py --in-dir ./outputs --self-test 40
python 04_chiralNN/02_generate_conformers.py --in-dir ./outputs --out-dir ./outputs/conformers --workers 16

# 3. Featurize graphs & verify mirror-image byte identity
python 04_chiralNN/03_featurise.py --in-dir ./outputs --conformers ./outputs/conformers --self-test
python 04_chiralNN/03_featurise.py --in-dir ./outputs --conformers ./outputs/conformers

# 4. Run parity gate & train full model + achiral ablation
python 04_chiralNN/04_train.py --self-test
python 04_chiralNN/04_train.py --all-folds
python 04_chiralNN/04_train.py --all-folds --no-chiral --out-dir ./outputs/train_nochiral
```

---

## Acknowledgments & Upstream Data Citations

This work builds upon publicly available academic chiral chromatography resources. If you use this code or the associated Zenodo archive, please cite both our work and the underlying data sources:

* **ChirSepDB (NovaChrom):** Developed by the Yin Guoyin Group, Wuhan University ([https://github.com/flyben97/NovaChrom](https://github.com/flyben97/NovaChrom)). Used under its academic and research use terms.
* **QGeoGNN:** Chiral chromatographic retention dataset (`All_column_chirality.csv`).

---

## Citation

If you use this code or the archived datasets/models in your research, please cite:

```bibtex
@software{Mirzahosseini_Chiral_Interaction_MPNN_2026,
  author       = {Mirzahosseini, Arash},
  title        = {{chiral-interaction-mpnn: Parity-Equivariant Message-Passing Neural Networks and Benchmark Diagnostics for Chiral HPLC Separation}},
  year         = {2026},
  publisher    = {GitHub / Zenodo},
  doi          = {10.5281/zenodo.24827578},
  url          = {https://github.com/mirzahosseini-arash-semmelweis/chiral-interaction-mpnn}
}
```

---

## License

The source code in this repository is licensed under the **GNU General Public License v3.0** (`GPL-3.0`)—see the [LICENSE](LICENSE) file for details.
