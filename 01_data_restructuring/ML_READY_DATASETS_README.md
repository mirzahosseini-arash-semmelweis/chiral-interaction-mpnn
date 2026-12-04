# Literature ML dataset exporter — revised Dataset A (singletons + RT)

## Run

Save `make_literature_ml_datasets.py` to `chiralGNN/literature_databases/` (replace the earlier version) and, with your existing virtual environment activated, run:

```powershell
python .\make_literature_ml_datasets.py
```

Input files are read from `literature_databases/lit_databases_outputs/`; all exports go to `literature_databases/lit_databases_outputs/ml_ready/`. Neither original ChirSepDB data/output files nor harmonized inputs are modified. It **will replace prior files** inside `ml_ready/` with the same names.

## Dataset A now has two compatible modeling views

### A1: strict binary classification (existing filenames)

The existing files remain strict *labeled* binary training sets:

- `ml_A_resolved_heuristic_experiments.csv`
- `ml_A_features_no_target_leakage.csv`
- `ml_A_labels_and_split_groups.csv`
- `ml_A_fingerprint_lookup.csv`
- `ml_A_complete_case_experiments.csv`
- `ml_A_complete_case_features.csv`

Requires two valid positive retention times, known structure/CSP/eluent, and the existing duplicate/quarantine checks. **New default:** `EXCLUDE_POTENTIALLY_ACHIRAL_FROM_BINARY = True`, so structures flagged `achiral_candidate_flag` are removed from this *binary* training set. Because the atropisomer screen is heuristic, the flag denotes *no detected stereogenic element*, not proven achirality. The binary target remains `abs(RT2-RT1)/(RT1+RT2) > 0.05`; it is **not** chromatographic resolution Rs.

### A2: inclusive retention regression (new filenames)

- `ml_A_retention_experiments.csv` — all vetted two-RT records **including** structurally suspect ChirSep compounds, plus independently vetted QGeo singleton experiments with one valid RT.
- `ml_A_retention_features_no_target_leakage.csv` — feature-only input; **no RT values, RT-dependent features, target or source identifiers**, other than `combined_record_uid` for joining.
- `ml_A_retention_labels_and_split_groups.csv` — outcomes (`ml_A_RT_observed_max`, `ml_A_log_RT_observed_max`, `ml_A_RT_observed_min`), number of measured retention times, binary label where scientifically usable, and train/test grouping IDs.
- `ml_A_retention_complete_case_experiments.csv` and `ml_A_retention_complete_case_features.csv` — optional filtered methods with known positive flow and valid modifier percentage.
- `ml_A_retention_fingerprint_lookup.csv` — connects each experiment to the existing joined ECFP4 NPZ index; no extra fingerprints are computed.
- `ml_A_retention_selection_audit.csv`, `ml_A_retention_excluded_or_quarantined.csv` — keep/exclude decisions for the original combined rows.
- `ml_A_QGeo_all_valid_singletons_inventory.csv` — **ALL** QGeo singleton groups with a valid original RT (including those excluded from primary regression because a distinct experiment cannot be confirmed), with the precise RT, original QGeo row UID, and reason.
- `ml_A_singleton_within_QGeo_duplicates.csv`, `ml_A_singleton_possible_partial_crossdb_matches.csv` — audit tables of suspected repeated measurements.

The script obtains singleton retention times from `QGeoGNN_cleaned_rows.csv` joined through `QGeoGNN_row_to_experiment.csv`, because both `RT1` and `RT2` are intentionally missing in `combined_experiments.csv` for these groups. Exactly one valid positive RT from a true `singleton_no_pair` group is required; invalid two-row groups are not promoted to singleton measurements.

**Regression target semantics:** `ml_A_RT_observed_max` means *maximum of the retention times actually available*. If there are two peaks, it is their later elution time. If there is only one, it is simply that **single** measured RT; there is no evidence it is the maximum of a hypothetical two-peak experiment. `ml_A_n_observed_RT` (1 versus 2) and `ml_A_retention_record_type` distinguish these situations. Mixing them in the same regression task changes the target's observation process and could bias the result. For valid comparison, report sensitivity analyses using paired-only data versus paired+singletons, and consider individual-peak RT modeling if that is the ultimate goal.

**Binary label missingness:** The inclusive regression view deliberately sets `resolved_heuristic` to missing/NaN for singletons and structures with `achiral_candidate_flag=True`, never to false or zero. `ml_A_binary_label_available` marks the valid subset. The separate strict binary files contain no missing target.

**Singleton selection:** Only QGeo records whose `incremental_category` is `new_molecular_connectivity`, `shared_connectivity_without_same_DOI_CSP_candidate`, or `same_DOI_structure_CSP_different_eluent_or_flow` are eligible for the primary regression view. The script also rejects exact within-QGeo repeats and (by default) singleton measurements that appear to reproduce one of the retention times of a ChirSep assay with matching connectivity/CSP/eluent/flow. These are conservative safeguards, not proof that two chromatographic observations are identical. All valid singletons—including those not meeting these safeguards—are available in `ml_A_QGeo_all_valid_singletons_inventory.csv` for review.

The default partial-match quarantine may be disabled with `QUARANTINE_SINGLETON_PARTIAL_CROSSDB_MATCH = False` if that is acceptable for a particular sensitivity analysis. Keep potentially repeated observations grouped during validation; avoid using DOI, provenance, or any measured RT to predict a label.

## Dataset B (unchanged)

`ml_B_stereoisomer_retention.csv` and companion files still provide QGeo isomer-specific RTs with assigned stereochemistry, including valid singleton observations. Existing stereoisomer-aware ECFP4 fingerprints remain available.

## Validation

The revised exporter was smoke-tested using the supplied QGeo sample and a synthetic ChirSep comparison, including a QGeo singleton with an original RT but no RT1/RT2 in the combined table. A separate test deliberately flagged one two-RT ChirSep/Both record as having no detected chiral element: it was excluded from the strict binary export but retained in the RT view with its binary label set to missing. Input and derived fingerprint row alignment checks were also executed.

The complete ~106k-record merged dataset is not present locally, so final production counts must be confirmed after the script runs on your machine. Review `ml_ready_summary.txt`, `ml_A_QGeo_all_valid_singletons_inventory.csv`, and `ml_A_retention_selection_audit.csv` after execution.
