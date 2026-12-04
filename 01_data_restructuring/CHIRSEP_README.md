# ChirSepDB cleaning and EDA

Place `chirsep_explore.py` beside `ChirSepDB.csv` in `chiralGNN/literature_databases/`.
If present, `fda_drugs.csv` is read from `chiralGNN/` (or, as fallback, beside the script).

With your existing `.venv` activated, navigate to `literature_databases` and run:

```powershell
python .\chirsep_explore.py
```

No additional dependencies are needed if your installed environment has
`numpy`, `pandas`, `matplotlib`, `rdkit`, `scikit-learn`, and `umap-learn`.

## Verify the one key input assumption

At the top of the script:

```python
RATIO_MEANS = "solvent1_percent"
```

This means `Solvent_Ratio = 90` with `Solvent1 = hexane`, `Solvent2 = 2-propanol`
is interpreted as **90% hexane + 10% 2-propanol**. If your database stores the
percentage of `Solvent2`, set `RATIO_MEANS = "solvent2_percent"`. The user should
confirm this with the database documentation or inspection of representative
entries. Incorrect interpretation changes all composition-based results.

## Outputs

Results are placed under `literature_databases/chirsep_outputs/`:

- `ChirSepDB_cleaned.csv`: original columns, normalized identifiers, validation
  and duplication flags, derived retention measures, structural and molecular
  descriptors; no original records are deleted or modified in the source file.
- `run_summary.txt`: concise audit plus assumptions and limits.
- `audit_columns.csv`, `audit_numeric_summary.csv`, `audit_issues.csv`,
  `audit_issue_counts.csv`: missingness, types, numeric ranges, anomalies.
- `duplicate_records_exact.csv`, `duplicate_experimental_conditions.csv`,
  `duplicate_structures.csv`, `same_connectivity_different_stereo.csv`: distinct
  definitions of repeated records and repeated chemistry.
- `csp_mapping_observed.csv`, `solvent_vocabulary.csv`,
  `stereochemistry_counts.csv`: controlled vocabularies and mapping coverage.
- `unique_molecules.csv`, `molecule_level_success.csv`: one record per canonical
  isomeric structure, with descriptors and success summaries.
- `ecfp4_unique_molecules_packed.npz`: compressed **Morgan radius-2** (ECFP4)
  fingerprints, 2048 bits per molecule, keyed by `molecule_id`.
- `performance_*.csv`: successful separation fraction with 95% Wilson
  descriptive intervals, stratified by CSP, eluent, composition, flow etc.
- `chemical_space_overlap_summary.csv`, `fda_unique_molecules.csv`,
  `chirsep_nearest_FDA.csv`, `fda_nearest_ChirSep.csv`,
  `chemical_space_UMAP.csv`: chemical-space comparison (only when FDA input is
  available; UMAP also requires umap-learn).
- `figures/*.png`: visual summaries of separations, interactions, molecular
  descriptors, and chemical space.

To restore the fingerprint bit matrix for ML:

```python
import numpy as np
z = np.load('chirsep_outputs/ecfp4_unique_molecules_packed.npz')
X = np.unpackbits(z['packed_bits'], axis=1, count=int(z['n_bits']))
molecule_ids = z['molecule_id']
```

## Chemical and chromatographic interpretation

`normalized_ret_diff = |RT2-RT1|/(RT1+RT2)`, only for positive, finite
retention times. `log_normalized_ret_diff` is undefined (stored as blank) if
there is zero time difference. `resolved_heuristic = normalized_ret_diff > 0.05`
is **not** experimental chromatographic resolution `Rs`, and the source lacks
peak widths, dead time and other metadata needed for `Rs`, `alpha`, or `k`.

`achiral_candidate_flag` means RDKit did not find a potential chirality-bearing
stereogenic element. It does **not** prove achirality; meso compounds, axial,
planar, conformational, and other unusual cases may need manual inspection.
A non-isomeric canonical SMILES is also produced to locate stereo variants of
one connectivity. Multicomponent structures (salts, mixtures) are preserved.

CSP abbreviations are mapped to broad selector chemistry, polymer backbone and
attachment (coated vs immobilized) when supported by the mapping. Unknown CSPs
are retained but flagged. `CSP_core` groups different column variants
(e.g., OD and OD-H), but `Column_std` retains their variant identifiers.
For formal inference, do not assume these variants are chromatographically
identical, and do not infer effects from the observational success rates.

Nearest-neighbor Tanimoto comparisons and UMAP are run on deterministic samples
if the unique-compound count exceeds the bounds set at the top of the script.
Exact overlap of canonical/connectivity structures and scaffolds uses the full
datasets. ECFP4 uses chirality-independent Morgan fingerprints by default;
set `ECFP_INCLUDE_CHIRALITY=True` for a chirality-aware variant. No charge,
tautomer or parent-salt standardization is performed.

## CSP reference sources

- Daicel Chiral Technologies: <https://chiraltech.com/>
- Chiral selectors and coating/immobilization: <https://www.crawfordscientific.com/uk/daicel-normal-phase-coated-polysaccharide>
- Official RDKit stereochemistry notes: <https://www.rdkit.org/docs/RDKit_Book.html>
- Official RDKit Morgan generator: <https://www.rdkit.org/docs/source/rdkit.Chem.rdFingerprintGenerator.html>
