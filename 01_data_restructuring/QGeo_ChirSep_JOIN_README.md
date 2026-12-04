# QGeoGNN + ChirSepDB — solvent-normalization repair

**Updated script:** `qgeo_explore_atrop_v2.py` (save next to the unchanged `chirsep_explore_atrop.py`).

**Reason for update:** ChirSepDB's earlier `normalize_solvent` could retain `i-proh` instead of `2-propanol`. The original code sorted solvent families, so reversing their order alone was not the source of mismatches; solvent spelling was. Moreover, the unrecognized `i-proh` could make `modifier_pct` missing. This revision re-standardizes ChirSepDB solvents in memory **from the original raw solvent names and Solvent_Ratio** before comparing to QGeoGNN's hexane + i-PrOH composition. It does not change the ChirSepDB source CSV or previous outputs.

**Important:** `CHIRSEP_RATIO_MEANS = "solvent1_percent"` near the top of the new script must be consistent with the earlier ChirSepDB run summary. In the uploaded run it is `solvent1_percent`.

**Run:** `python .\qgeo_explore_atrop.py`

**Additional diagnostic outputs in `lit_databases_outputs/`:**

- `chirsep_mobile_phase_restandardization_summary.csv` — numbers of labels and modifier percentages repaired.
- `chirsep_mobile_phase_restandardization_changes.csv` — affected ChirSepDB records and before/after values.
- `crossdb_matching_diagnostics.csv` — number of DOI+connectivity+CSP candidate *pairs* passing each method and RT check. A candidate pair is not a unique experiment.
- `qgeo_incremental_value_summary.csv` — QGeo experimental groups classified as unique chemical structures, high-confidence duplicates, same-method RT conflicts, possible ambiguous matches, or different-method records; includes valid RT-pair counts and stereoisomer coverage.
- `qgeo_experimental_incremental_value.csv` — the above classifications at QGeo experiment level.

**Matching behavior:** Matching still requires compatible DOI, stereochemistry-stripped connectivity, CSP, *exact mobile-phase family*, modifier percentage (within 0.6 percentage points), flow rate, and both retention times. Mere sharing of DOI/structure/CSP is not sufficient to merge experimental records. Remaining review cases should be inspected using the new diagnostics; many can be true different-condition experiments or RT disagreements.

**Validation:** A smoke test with the supplied 11-row QGeo sample and synthetic ChirSep records representing both `hexane / i-proh` and reversed `i-PrOH / hexane` passed, preserving the raw records. The full 26k-row QGeo database was not available locally for this v2 re-run.

---

# QGeoGNN + ChirSepDB: unified cleaning, structural screening and EDA

`qgeo_explore_atrop.py` is a new pipeline that **reads** your existing ChirSepDB output and QGeoGNN original table, and **writes only** to a fresh `lit_databases_outputs/` directory.

## 1. Directory layout and invocation

Place `qgeo_explore_atrop.py` beside your existing `chirsep_explore_atrop.py`, not inside the QGeoGNN folder:

```text
chiralGNN/
├── fda_drugs.csv                      # optional FDA reference
└── literature_databases/
    ├── chirsep_explore_atrop.py       # your revised existing code; not run by this script
    ├── qgeo_explore_atrop.py          # NEW file
    ├── QGeoGNN/
    │   └── All_column_chirality.csv   # original QGeo (~26,000 rows)
    ├── ChirSepDB/
    │   └── chirsep_outputs_v2_withaxial/
    │       ├── ChirSepDB_cleaned.csv
    │       ├── unique_molecules.csv
    │       ├── ecfp4_unique_molecules_packed.npz
    │       └── figures/
    └── lit_databases_outputs/         # created by the new script
```

In PowerShell, after activating your existing Python `.venv`:

```powershell
cd "C:\Users\mirza\OneDrive - Semmelweis Egyetem\Dokumentumok\01_Research\03_Statistics\chiralGNN\literature_databases"
python .\qgeo_explore_atrop.py
```

Existing ChirSepDB outputs are **never modified**. If you later rerun the join script, its *own* outputs in `lit_databases_outputs/` are replaced.

## 2. QGeoGNN interpretation

The attached sample has the fields `Unnamed: 0`, `index`, `SMILES`, `RT`, `Speed`, `i-PrOH_proportion`, `Literature`, and `Column`.

- `index` groups related stereoisomer entries. It is **not** the same thing as `Unnamed: 0`, a row counter.
- Each original QGeo row is saved in `QGeoGNN_cleaned_rows.csv`; all original raw columns remain available.
- Rows sharing `index`, DOI, stereochemistry-stripped connectivity, original CSP label, flow and modifier concentration are grouped into a single experimental record.
- Exactly two valid RT rows (same connectivity) produce a two-peak experimental record with `RT1=min(RT)` and `RT2=max(RT)`. Original SMILES ↔ RT associations and the original raw rows are **also stored as JSON**, so stereochemical retention assignments are not lost.
- One-row groups and groups of more than two rows are retained with `RT1`, `RT2` and the pair-derived metrics missing. Inspect `qgeo_groups_needing_review.csv`.
- The common source `Literature` is normalized into `DOI_normalized`, `Speed` is treated as `flow_rate`, and `RT` as time in minutes. **The latter two unit assumptions should be checked against the QGeo metadata/publication.**
- `i-PrOH_proportion=0.05` means 5% 2-propanol + 95% hexane, **not** 0.05%. The original fraction is retained; derived `Solvent_Ratio` is the percentage of hexane.
- CSP chemical classifications and the biaryl-axial heuristic are inherited **directly from the user's current `chirsep_explore_atrop.py`** to stay consistent with ChirSepDB.

## 3. Cross-database comparison and join

DOI by itself does not uniquely identify an experiment. Candidate duplicate records must have matching:

1. Normalized DOI
2. Molecular connectivity (canonical SMILES with stereochemistry removed)
3. Core CSP chemistry
4. Solvent-family identity and 2-propanol modifier fraction (within 0.60 percentage points)
5. Flow rate (within 0.02 of the original unit, assumed mL/min)
6. **Both** sorted retention times (each within max(0.10 min, 2.5% relative difference))

Only **unambiguous one-to-one** pairs are collapsed into a single combined record, with provenance `Both`. If the criteria fail or an overlap is ambiguous, all source records are retained separately for manual review. These tolerances are configurable at the beginning of the file; they are **matching heuristics**, not formal analytical identity criteria.

`combined_experiments.csv` contains:

- Harmonized names (`SMILES_no_stereo`, `CSP_core`, `Eluent`, `RT1`, `RT2`, `normalized_ret_diff`, axial chirality and descriptors, etc.).
- `source_provenance`: `ChirSepDB`, `QGeoGNN`, or `Both`.
- Every ChirSep source field prefixed `chirsep__`, and every QGeo group field prefixed `qgeo__`, including the original source columns and JSON arrays when source columns varied over paired rows.
- For a matched record, the harmonized field values come from ChirSepDB, but both source datasets' original values remain present in prefixed fields. Unavailable source fields are blank/NaN/NA.

`source_experiments_harmonized_long.csv` retains **all** pre-join source experiments and is useful for comparing source distributions without double-counting the merged experimental rows.

An explicit `crossdb_candidates.csv` lists every pair sharing DOI + connectivity + CSP, along with its eluent/flow/RT differences and reasons for matches or rejections. `crossdb_matches.csv` contains only accepted unique strict matches. `crossdb_candidates_for_review.csv` contains all other candidates.

`DOI_overlap_between_sources.csv` is a DOI-level inventory, **not** a list of duplicate experiments.

## 4. Important outputs

| Output | Purpose |
|---|---|
| `run_summary_joined.txt` | Full pipeline summary, pairing and caveats |
| `QGeoGNN_cleaned_rows.csv` | All original isomer rows plus structural classification |
| `QGeoGNN_paired_experiments.csv` | Reconstructed QGeo experimental units |
| `qgeo_groups_needing_review.csv` | Singleton, non-paired and incomplete groups |
| `qgeo_split_index_groups.csv` | Index values that split across inconsistent conditions |
| `qgeo_audit_*.csv`, `qgeo_duplicate_exact_observations.csv` | Quality checks |
| `crossdb_candidates.csv` | Auditable DOI+compound+CSP record candidates |
| `crossdb_matches.csv` | Accepted one-to-one matches |
| `crossdb_candidates_for_review.csv` | Ambiguous/mismatched candidates |
| `combined_experiments.csv` | Main joined, retained-columns, provenance-aware table |
| `source_experiments_harmonized_long.csv` | Both sources without deduplication |
| `unique_molecules_joined.csv` | One row per molecular connectivity, provenance and stereo metadata |
| `ecfp4_unique_molecules_joined_packed.npz` | Packed radius-2 ECFP, 2,048 bits, indexed to `unique_molecules_joined.csv` |
| `performance_by_source_*.csv`, `raw_retention_time_summary_by_source.csv` | EDA statistics with sources |
| `chemical_space_UMAP_source_provenance.csv` | UMAP coordinates and provenance labels |
| `chemical_space_FDA_overlap_by_provenance.csv` | Exact connectivity overlap against FDA reference |
| `sampled_nearest_FDA_by_provenance.csv` | Sampled ECFP4 nearest neighbor against sampled FDA reference |
| `figures/*.png` | Retention-time, CSP, eluent, separation and chemical-space figures |
| `ChirSepDB_reference_v2/` | Optional *copies* of existing figures, source summaries and ECFP (not altered) |

### Figures

The file names are prefixed `00_` through `11_` and include:

- Histograms of **all original RT observations**, including single QGeo entries.
- Raw `RT1` vs `RT2` scatter and separate RT distributions by source.
- Raw RT means by source and by CSP.
- Apparent-separation success by source, CSP and eluent.
- Modifier percentage vs normalized RT difference.
- Candidate biaryl axial-chirality rates by source provenance.
- UMAP showing `ChirSepDB`, `QGeoGNN`, `Both`, optionally against FDA drugs.

## 5. Chemical descriptors and fingerprints

The structural screen is the same provisional biaryl-axial screen used in your updated ChirSepDB script. `n_potential_atrop_axes` is **not** a confirmation of a sufficiently hindered rotational barrier. Both `n_candidate_biaryl_atrop_axes` and `n_rdkit_annotated_atrop_axes` are retained separately.

`unique_molecules_joined.csv` and packed ECFP4 are **connectivity-level**, with chirality removed from SMILES for source comparison. This intentionally collapses isomeric representations of the same molecular connectivity; it does not discard the original stereoisomer-specific SMILES or their RT assignments in the QGeo source exports. This is appropriate for visualizing the underlying chemical space, but enantiomer-specific RT prediction will require a different feature/label layout.

The script reuses existing packed ChirSepDB fingerprints when metadata are compatible, regenerates fingerprints for unseen connectivities, and saves a new packed NPZ in the joined directory.

UMAP is jointly fit using binary ECFP4 with Jaccard distance. Sampling is limited separately for each literature provenance class plus FDA to avoid overwhelming a minority source. UMAP coordinates are not mechanistic distances and may vary with sampling and installed versions. FDA overlap statistics are based on the **full** unique-connectivity sets; nearest-neighbor comparisons are **sampled** and explicitly labeled as such.

## 6. Limitations and checks before model training

1. The `resolved_heuristic` threshold, normalized retention-time difference > 0.05, is **not chromatographic resolution Rs**. Raw RT pairs alone cannot establish Rs without peak widths.
2. The two source databases may have different inclusion criteria or analytic preprocessing. Do not causally interpret differences in apparent separation success.
3. Chemically identical connectivity and two different encoded stereoisomers do not automatically establish that the pair are **enantiomers** rather than diastereomers. The `QGeo_stereo_relation` field is intentionally conservative.
4. Source-specific salts, isotopes, stereochemical assignments and protonation states are **not** force-collapsed. Only stereochemical labels are removed in the connectivity comparison.
5. The three-tier provenance (`ChirSepDB`, `QGeoGNN`, `Both`) in `combined_experiments.csv` means **record-level** overlap. In `unique_molecules_joined.csv`, the same labels mean **molecular-connectivity-level** overlap. These differ by design.
6. The sample provided was 11 rows; the complete 26,000-row QGeo table is **not included here**, so real joining results must be checked on your machine. Examine `run_summary_joined.txt`, `qgeo_group_status_counts.csv` and `crossdb_candidates_for_review.csv` before modeling.
