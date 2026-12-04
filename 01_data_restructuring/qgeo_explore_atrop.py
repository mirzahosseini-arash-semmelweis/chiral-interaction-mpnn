"""Harmonize QGeoGNN with existing, axial-chirality-annotated ChirSepDB.

Run from literature_databases/ after activating your existing RDKit environment:
    python qgeo_explore_atrop.py

Read-only inputs (relative to this script):
    QGeoGNN/All_column_chirality.csv
    ChirSepDB/chirsep_outputs_v2_withaxial/ChirSepDB_cleaned.csv
    chirsep_explore_atrop.py  (your CURRENT script, for CSP/solvent/chemical rules)
    ../fda_drugs.csv          (optional)

ALL generated content goes into literature_databases/lit_databases_outputs/.
Original files and existing ChirSepDB outputs are NEVER overwritten.

Joining logic: isomer ROWS are grouped using QGeo's 'index' and method/chemical
identity; then QGeo EXPERIMENTS are linked to ChirSep experiments only if DOI,
connectivity, CSP, mobile phase, flow and retention-time pairs agree. A shared
DOI alone is never a sufficient record match. Only unique reciprocal matches
are consolidated; all ambiguous/unmatched records are preserved.
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
QGEO_PATH = HERE / "QGeoGNN" / "All_column_charity.csv"
CHIRSEP_OUTPUTS = HERE / "ChirSepDB" / "chirsep_outputs_v2_withaxial"
CHIRSEP_CLEANED = CHIRSEP_OUTPUTS / "ChirSepDB_cleaned.csv"
OUT = HERE / "lit_databases_outputs"
FIG = OUT / "figures"
FDA_PATHS = [HERE.parent / "fda_drugs.csv", HERE / "fda_drugs.csv",
             HERE / "ChirSepDB" / "fda_drugs.csv"]

RT_DIFFERENCE_THRESHOLD = 0.05  # NOT true chromatographic resolution Rs
IPA_IS_FRACTION = True          # QGeo 0.05 means 5% i-PrOH; hexane 95%
# 'Speed' is treated as flow in mL/min; verify source units if available.

# Conservative overlap criteria; configurable for source-data rounding:
ELUENT_MODIFIER_TOL_PCT = 0.60   # percentage points
# Must match the convention used WHEN ChirSepDB_cleaned.csv was generated.
# In the supplied ChirSepDB v2 run_summary: "solvent1_percent".
CHIRSEP_RATIO_MEANS = "solvent1_percent"
FLOW_TOL_ABS = 0.02             # presumed mL/min
RT_TOL_ABS = 0.10               # presumed minutes
RT_TOL_REL = 0.025              # max(absolute tolerance, 2.5% of retention)
MAX_MATCH_CANDIDATES = 1_500_000

ECFP_BITS = 2048
ECFP_RADIUS = 2
ECFP_INCLUDE_CHIRALITY = False  # connectivity-level chemical-space comparison
RANDOM_SEED = 42
RUN_UMAP = True
UMAP_MAX_PER_PROVENANCE = 1600  # three categories: ChirSep only/QGeo only/Both
UMAP_MAX_FDA = 1800
RUN_FDA_NN = True
FDA_NN_SAMPLE = 1800  # one-to-one nearest-neighbor sampling, not an exhaustive search
MIN_HEATMAP_N = 5
COPY_CHIRSEP_REFERENCE_FILES = True

QGEO_REQUIRED = ["index", "SMILES", "RT", "Speed", "i-PrOH_proportion", "Literature", "Column"]
NUMERIC_QGEO = ["RT", "Speed", "i-PrOH_proportion"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
LOG = logging.getLogger("qgeo_join")
RNG = np.random.default_rng(RANDOM_SEED)

try:
    import chirsep_explore_atrop as base
except ImportError as exc:
    raise ImportError(
        "Place this script next to your existing chirsep_explore_atrop.py "
        "so QGeoGNN inherits the same CSP, solvent and atropisomer rules."
    ) from exc


def write_csv(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in cast")
        frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def json_val(v):
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        v = v.item()
    if v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v))):
        return None
    if v is pd.NA:
        return None
    return v


def json_list(values):
    return json.dumps([json_val(v) for v in values], ensure_ascii=False)


def consolidate_values(values):
    """Reconstruct EVERY original QGeo column at experiment level.

    Single-valued columns are scalars. Varying columns are JSON arrays.
    The exact original rows are also retained as JSON in qgeo__raw_rows_json.
    """
    vals = [json_val(v) for v in values]
    if len(vals) and all(v == vals[0] for v in vals):
        return vals[0]
    return json.dumps(vals, ensure_ascii=False)


def add_retention_metrics(df):
    a = pd.to_numeric(df["RT1"], errors="coerce")
    b = pd.to_numeric(df["RT2"], errors="coerce")
    good = a.gt(0) & b.gt(0) & np.isfinite(a) & np.isfinite(b)
    df["RT1"], df["RT2"] = a, b
    df["valid_rt_pair"] = good
    df["RT_min"] = np.minimum(a, b).where(good)
    df["RT_max"] = np.maximum(a, b).where(good)
    df["RT_mean"] = ((a + b) / 2).where(good)
    df["RT_absolute_difference"] = (df["RT_max"] - df["RT_min"]).where(good)
    df["normalized_ret_diff"] = df["RT_absolute_difference"] / (a + b).where(good)
    df["log_normalized_ret_diff"] = np.log(df["normalized_ret_diff"].where(df["normalized_ret_diff"].gt(0)))
    df["resolved_heuristic"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[good, "resolved_heuristic"] = df.loc[good, "normalized_ret_diff"] > RT_DIFFERENCE_THRESHOLD
    return df


def qgeo_read():
    if not QGEO_PATH.is_file():
        raise FileNotFoundError(f"Cannot find QGeoGNN CSV: {QGEO_PATH}")
    raw = pd.read_csv(QGEO_PATH, encoding="utf-8-sig", low_memory=False)
    raw.columns = [str(c).strip() for c in raw.columns]
    missing = [c for c in QGEO_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"QGeoGNN missing required columns: {missing}; got {list(raw.columns)}")
    columns = list(raw.columns)
    df = raw.copy()
    df.insert(0, "QGeo_row_uid", [f"QR{i+1:07d}" for i in range(len(df))])
    for c in NUMERIC_QGEO:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["SMILES", "Literature", "Column"]:
        df[c] = df[c].map(base.norm_text)

    # The original 'index' is a reported compound/experimental identifier,
    # and can repeat over two enantiomer rows. NEVER treat Unnamed: 0 as a key.
    df["QGeo_group_index"] = df["index"].map(base.norm_text)
    df["QGeo_group_index"] = df["QGeo_group_index"].where(
        df["QGeo_group_index"].notna(), df["QGeo_row_uid"])
    df["DOI"] = df["Literature"]
    df["DOI_normalized"] = df["DOI"].map(base.clean_doi)
    csp_cols = ["Column_std", "CSP_core", "CSP_backbone", "CSP_selector",
                "CSP_attachment", "CSP_description"]
    df[csp_cols] = pd.DataFrame(df["Column"].map(base.csp_meta).tolist(),
                                index=df.index, columns=csp_cols)
    df["flow_rate"] = df["Speed"]  # note: assumed to be mL/min
    df["Solvent1"] = "hexane"
    df["Solvent2"] = "2-propanol"
    # QGeo proportion is a fraction (not 5 for 5%), unlike ChirSep percentage.
    prop = df["i-PrOH_proportion"]
    if IPA_IS_FRACTION:
        df["IPA_pct"] = prop * 100.0
    else:
        df["IPA_pct"] = prop.copy()
    invalid = ~df["IPA_pct"].between(0, 100)
    df["IPA_pct"] = df["IPA_pct"].where(~invalid)
    df["Solvent_Ratio"] = 100.0 - df["IPA_pct"]
    df["Solvent1_std"] = "hexane"
    df["Solvent2_std"] = "2-propanol"
    # Respect whichever ChirSep ratio convention the user runs, but preserve
    # QGeo's semantic IPA fraction unambiguously.
    ratio_for_base = (df["Solvent_Ratio"] if base.RATIO_MEANS == "solvent1_percent"
                      else df["IPA_pct"])
    ec = [base.eluent_meta("hexane", "2-propanol", r) for r in ratio_for_base]
    eco = ["Eluent", "Eluent_family", "Eluent_class", "modifier_pct", "pure_solvent_pct", "eluent_warning"]
    df[eco] = pd.DataFrame(ec, index=df.index, columns=eco)

    # Chemical calculations cached by distinct isomeric SMILES.
    distinct = df["SMILES"].dropna().unique()
    LOG.info("QGeo row-level SMILES to analyze: %s distinct / %s rows", len(distinct), len(df))
    chemical_lookup = {s: base.chemical_details(s) for s in distinct}
    chem = pd.DataFrame.from_records(
        [chemical_lookup.get(s) or {} for s in df["SMILES"]], index=df.index
    )
    df = pd.concat([df, chem], axis=1)
    df["SMILES_valid"] = df["SMILES_canonical"].notna()
    df["source"] = "QGeoGNN"

    # Count identical index IDs split by inconsistent identity/method later.
    audit_cols = []
    for c in columns:
        orig = raw[c]
        parsed = df[c] if c in df.columns else orig
        audit_cols.append(dict(column=c, raw_dtype=str(orig.dtype), standardized_dtype=str(parsed.dtype),
                               n_rows=len(raw), n_missing_raw=int(orig.isna().sum()),
                               n_missing_standardized=int(parsed.isna().sum()),
                               n_unique=int(orig.nunique(dropna=True))))
    write_csv(pd.DataFrame(audit_cols), "qgeo_audit_columns.csv")

    # Numeric distributions and IQR-based unusual-value flags (audit only).
    unusual = {}
    numrows = []
    for col in NUMERIC_QGEO:
        vals = df[col].dropna().astype(float)
        if len(vals):
            q1, med, q3 = vals.quantile([.25, .5, .75]).tolist()
            iqr = q3 - q1
            lower, upper = (q1 - 3*iqr, q3 + 3*iqr) if iqr > 0 else (-np.inf, np.inf)
            unusual[col] = df[col].notna() & ~df[col].between(lower, upper)
            numrows.append({"column": col, "n": len(vals), "minimum": vals.min(),
                            "q01": vals.quantile(.01), "q25": q1, "median": med,
                            "q75": q3, "q99": vals.quantile(.99), "maximum": vals.max(),
                            "unusual_IQR3_n": int(unusual[col].sum()),
                            "IQR3_lower": lower, "IQR3_upper": upper})
        else:
            unusual[col] = pd.Series(False, index=df.index)
    write_csv(pd.DataFrame(numrows), "qgeo_audit_numeric_summary.csv")
    duplicate_fields = ["index", "SMILES", "RT", "Speed", "i-PrOH_proportion", "Literature", "Column"]
    duplicates = df.duplicated(duplicate_fields, keep=False)
    df["duplicate_exact_observation"] = duplicates
    write_csv(df.loc[duplicates, ["QGeo_row_uid"] + duplicate_fields], "qgeo_duplicate_exact_observations.csv")

    issues = []
    checks = {
        "missing_group_index": raw["index"].isna(),
        "missing_or_invalid_SMILES": ~df["SMILES_valid"],
        "missing_or_invalid_IPA_fraction": invalid,
        "missing_or_invalid_RT": ~df["RT"].gt(0),
        "missing_or_invalid_Speed": ~df["Speed"].gt(0),
        "unmapped_CSP": df["CSP_core"].isna(),
        "missing_DOI": df["DOI_normalized"].isna(),
        "no_detected_chirality_after_biaryl_screen": df["achiral_candidate_flag"].eq(True),
        "candidate_biaryl_axial_chirality": df["possible_biaryl_atropisomer_flag"].eq(True),
        "unusual_RT_IQR3": unusual["RT"],
        "unusual_Speed_IQR3": unusual["Speed"],
        "unusual_IPA_fraction_IQR3": unusual["i-PrOH_proportion"],
        "unusual_RT_over_120": df["RT"].gt(120),
        "unusual_Speed_over_10": df["Speed"].gt(10),
        "duplicate_exact_observation": duplicates,
    }
    for name, mask in checks.items():
        q = df.loc[mask.fillna(False), ["QGeo_row_uid", "QGeo_group_index", "DOI", "SMILES"]].copy()
        q["issue"] = name
        issues.append(q)
    issues_df = pd.concat(issues, ignore_index=True)
    write_csv(issues_df, "qgeo_audit_issues.csv")
    write_csv(issues_df.groupby("issue").size().rename("n_rows").reset_index(), "qgeo_audit_counts.csv")
    write_csv(df, "QGeoGNN_cleaned_rows.csv")
    return df, columns


def qgeo_group_rows(qrows, raw_columns):
    # 1) index is the intended grouping variable, but do not pair rows
    # carrying different DOI, connectivity, CSP, flow or IPA fraction.
    keys = ["QGeo_group_index", "DOI_normalized", "SMILES_no_stereo",
            "Column_std", "flow_rate", "IPA_pct"]
    qrows = qrows.copy()
    qrows["QGeo_split_group_count"] = (
        qrows.groupby("QGeo_group_index", dropna=False)["QGeo_group_index"].transform("size")
    )
    # Each group can have one, two, or more rows. Retain all.
    result = []
    memberships = []
    for i, (_, part) in enumerate(qrows.groupby(keys, sort=False, dropna=False)):
        uid = f"QG{i+1:07d}"
        first = part.iloc[0]
        n = len(part)
        tr = pd.to_numeric(part["RT"], errors="coerce")
        good_rt = tr.gt(0) & np.isfinite(tr)
        n_good = int(good_rt.sum())
        identity_n = part["SMILES_no_stereo"].nunique(dropna=True)
        if n == 2 and n_good == 2 and identity_n == 1:
            t1, t2 = sorted(tr.astype(float).tolist())
            status = "paired_two_retention_times"
        elif n == 1:
            t1, t2, status = np.nan, np.nan, "singleton_no_pair"
        elif n > 2:
            t1, t2, status = np.nan, np.nan, "more_than_two_rows_no_pair"
        elif identity_n != 1:
            t1, t2, status = np.nan, np.nan, "inconsistent_or_missing_connectivity"
        else:
            t1, t2, status = np.nan, np.nan, "invalid_retention_no_pair"

        stereo_set = part["SMILES_canonical"].dropna().unique()
        if status == "paired_two_retention_times":
            if len(stereo_set) == 2:
                # Distinct SMILES imply stereoisomeric inputs, but we do not
                # assert they are ENANTIOMERS (could be diastereomers).
                stereo_relation = "different_encoded_stereoisomers_unverified_enantiomers"
            elif len(stereo_set) == 1:
                stereo_relation = "same_encoded_SMILES_or_unencoded_stereochemistry"
            else:
                stereo_relation = "stereo_information_missing"
        else:
            stereo_relation = "not_evaluable"

        rec = {
            "QGeo_experiment_uid": uid,
            "record_id": uid,
            "source": "QGeoGNN",
            "QGeo_group_index": first["QGeo_group_index"],
            "QGeo_n_isomer_rows": n,
            "QGeo_n_valid_RT_rows": n_good,
            "QGeo_n_distinct_isomeric_SMILES": len(stereo_set),
            "QGeo_group_status": status,
            "QGeo_stereo_relation": stereo_relation,
            "QGeo_raw_row_uids_json": json_list(part["QGeo_row_uid"]),
            "QGeo_isomer_SMILES_json": json_list(part["SMILES"]),
            "QGeo_isomer_canonical_SMILES_json": json_list(part["SMILES_canonical"]),
            "QGeo_isomer_RT_json": json_list(part["RT"]),
            "QGeo_isomers_with_RT_json": json.dumps(
                [{"QGeo_row_uid": r["QGeo_row_uid"],
                  "SMILES": json_val(r["SMILES"]),
                  "RT": json_val(r["RT"])} for _, r in part.iterrows()], ensure_ascii=False),
            "QGeo_raw_rows_json": part[raw_columns].to_json(orient="records", force_ascii=False),
            "RT1": t1, "RT2": t2,
        }
        # Preserve EVERY original raw column (scalars where equal, JSON arrays otherwise).
        for col in raw_columns:
            rec[col] = consolidate_values(part[col].tolist())
        # Carry all standardized information including molecular descriptor and
        # axial stereochemistry from a representative structural isomer.
        for col in qrows.columns:
            if col not in rec and col not in {"QGeo_row_uid", "QGeo_split_group_count"}:
                rec[col] = first[col]
        # The grouped harmonized SMILES is a single representative structure,
        # but preserve the original per-isomer SMILES column without loss.
        rec["QGeo_original_SMILES_column_json"] = json_list(part["SMILES"])
        rec["SMILES"] = first["SMILES"]
        rec["RT1"], rec["RT2"] = t1, t2
        result.append(rec)
        memberships.extend([{"QGeo_row_uid": rid, "QGeo_experiment_uid": uid} for rid in part["QGeo_row_uid"]])
    grouped = pd.DataFrame(result)
    grouped = add_retention_metrics(grouped)

    # A single original index with several normalized groups deserves review.
    split_n = grouped.groupby("QGeo_group_index", dropna=False)["QGeo_experiment_uid"].transform("size")
    grouped["QGeo_index_split_due_to_inconsistent_conditions"] = split_n.gt(1)
    write_csv(grouped, "QGeoGNN_paired_experiments.csv")
    write_csv(pd.DataFrame(memberships), "QGeoGNN_row_to_experiment.csv")
    write_csv(grouped.groupby("QGeo_group_status").size().rename("n_experiments").reset_index(),
              "qgeo_group_status_counts.csv")
    write_csv(grouped.loc[grouped["QGeo_group_status"] != "paired_two_retention_times"],
              "qgeo_groups_needing_review.csv")
    write_csv(grouped.loc[grouped["QGeo_index_split_due_to_inconsistent_conditions"]],
              "qgeo_split_index_groups.csv")
    return grouped


def read_chirsep():
    if not CHIRSEP_CLEANED.is_file():
        raise FileNotFoundError(f"Missing existing ChirSepDB output: {CHIRSEP_CLEANED}")
    LOG.info("Reading existing ChirSepDB output: %s", CHIRSEP_CLEANED)
    ch = pd.read_csv(CHIRSEP_CLEANED, encoding="utf-8-sig", low_memory=False)
    required = ["DOI", "SMILES", "RT1", "RT2", "CSP_core", "SMILES_no_stereo", "Eluent_family", "modifier_pct", "flow_rate"]
    missing = [c for c in required if c not in ch.columns]
    if missing:
        raise ValueError(f"ChirSepDB cleaned table missing necessary columns: {missing}")
    if "record_id" not in ch:
        ch["record_id"] = [f"CR{i+1:07d}" for i in range(len(ch))]
    ch["DOI_normalized"] = ch["DOI"].map(base.clean_doi)
    ch["SMILES_no_stereo"] = ch["SMILES_no_stereo"].astype("string")
    for col in ["flow_rate", "modifier_pct", "RT1", "RT2"]:
        ch[col] = pd.to_numeric(ch[col], errors="coerce")
    ch = restandardize_chirsep_mobile_phase(ch)
    ch = add_retention_metrics(ch)
    ch["source"] = "ChirSepDB"
    return ch


def normalize_solvent_for_join(value):
    """Canonicalize solvents consistently across source vocabularies.

    The original ChirSepDB helper recognizes 'iproh' but not 'i-proh'.
    Treat orthographic IPA variants as the same chemical; do not blindly
    equate 'hexanes' (mixed isomers) with n-hexane.
    """
    v = base.norm_text(value)
    if v is None:
        return None
    key = re.sub(r"[^a-z0-9]", "", v.casefold())
    if key in {"iproh", "isopropanol", "isopropylalcohol", "2propanol", "propan2ol"}:
        return "2-propanol"
    return base.normalize_solvent(v)


def restandardize_chirsep_mobile_phase(ch):
    """Repair legacy ChirSep solvent labels in memory, not in source files.

    Re-derive *both* Eluent_family AND modifier_pct from the source solvents
    and recorded Solvent_Ratio. Merely renaming Eluent_family would leave the
    existing missing or wrong modifier_pct and still block valid matches.
    Save the before/after comparison to our NEW output directory.
    """
    if CHIRSEP_RATIO_MEANS not in {"solvent1_percent", "solvent2_percent"}:
        raise ValueError("CHIRSEP_RATIO_MEANS must be solvent1_percent or solvent2_percent")
    if base.RATIO_MEANS != CHIRSEP_RATIO_MEANS:
        raise ValueError(
            f"Original ChirSep ratio convention ({CHIRSEP_RATIO_MEANS}) differs "
            f"from the imported helper ({base.RATIO_MEANS}); adjust its "
            "RATIO_MEANS in chirsep_explore_atrop.py or provide a compatible "
            "conversion before restandardizing."
        )
    legacy_cols = ["Solvent1_std", "Solvent2_std", "Eluent", "Eluent_family",
                   "Eluent_class", "modifier_pct", "pure_solvent_pct", "eluent_warning"]
    for col in legacy_cols:
        ch[f"{col}_legacy"] = ch[col] if col in ch else pd.NA
    # Prefer the original solvent columns; fall back to standardized ones only
    # if the original entry is missing.
    for source_col in ("Solvent1", "Solvent2"):
        original = ch[source_col] if source_col in ch else pd.Series(pd.NA, index=ch.index)
        fallback = ch.get(f"{source_col}_std_legacy", pd.Series(pd.NA, index=ch.index))
        ch[f"{source_col}_std"] = original.combine_first(fallback).map(normalize_solvent_for_join)
    ch["Solvent_Ratio"] = pd.to_numeric(ch["Solvent_Ratio"], errors="coerce")
    columns = ["Eluent", "Eluent_family", "Eluent_class", "modifier_pct",
               "pure_solvent_pct", "eluent_warning"]
    updated = [base.eluent_meta(s1, s2, ratio) for s1, s2, ratio in zip(
        ch["Solvent1_std"], ch["Solvent2_std"], ch["Solvent_Ratio"])]
    ch[columns] = pd.DataFrame(updated, index=ch.index, columns=columns)

    changes = pd.DataFrame({
        "record_id": ch["record_id"],
        "raw_solvent1": ch.get("Solvent1"),
        "raw_solvent2": ch.get("Solvent2"),
        "Solvent_Ratio": ch["Solvent_Ratio"],
        "legacy_eluent_family": ch["Eluent_family_legacy"],
        "fixed_eluent_family": ch["Eluent_family"],
        "legacy_modifier_pct": ch["modifier_pct_legacy"],
        "fixed_modifier_pct": ch["modifier_pct"],
    })
    differences = []
    for c in ("Eluent", "Eluent_family", "modifier_pct", "Solvent1_std", "Solvent2_std"):
        old = ch[f"{c}_legacy"].astype("string").fillna("<MISSING>")
        new = ch[c].astype("string").fillna("<MISSING>")
        differences.append(old.ne(new))
    changed = pd.concat(differences, axis=1).any(axis=1)
    write_csv(changes.loc[changed], "chirsep_mobile_phase_restandardization_changes.csv")
    write_csv(pd.DataFrame([{
        "n_records": len(ch),
        "n_any_label_or_modifier_changed": int(changed.sum()),
        "n_eluent_family_changed": int(differences[1].sum()),
        "n_modifier_pct_changed": int(differences[2].sum()),
        "n_nonmissing_modifier_before": int(ch["modifier_pct_legacy"].notna().sum()),
        "n_nonmissing_modifier_after": int(ch["modifier_pct"].notna().sum()),
        "ratio_interpretation": CHIRSEP_RATIO_MEANS,
    }]), "chirsep_mobile_phase_restandardization_summary.csv")
    LOG.info("ChirSep in-memory mobile-phase repair: %s changed rows; %s changed families",
             int(changed.sum()), int(differences[1].sum()))
    return ch


def matching_table(ch, qg):
    """Candidate overlap via DOI+connectivity+CSP; strict one-to-one pairing.

    Same DOI is merely a search key, not evidence of a duplicated experiment.
    Keep ALL candidate conditions and RT discrepancies for manual audit.
    """
    keys = ["DOI_normalized", "SMILES_no_stereo", "CSP_core"]
    chv = ch.loc[ch[keys].notna().all(axis=1),
                 keys + ["record_id", "Eluent_family", "modifier_pct", "flow_rate", "RT_min", "RT_max", "valid_rt_pair"]].copy()
    qv = qg.loc[qg[keys].notna().all(axis=1),
                 keys + ["QGeo_experiment_uid", "Eluent_family", "modifier_pct", "flow_rate", "RT_min", "RT_max", "valid_rt_pair"]].copy()
    chv = chv.rename(columns={"record_id": "ChirSep_record_id"})
    for c in ["Eluent_family", "modifier_pct", "flow_rate", "RT_min", "RT_max", "valid_rt_pair"]:
        chv = chv.rename(columns={c: c + "_c"})
        qv = qv.rename(columns={c: c + "_q"})
    # Warn before generating very large cartesian candidate sets (within keys).
    cc = chv.groupby(keys, dropna=False).size().rename("nc").reset_index()
    qc = qv.groupby(keys, dropna=False).size().rename("nq").reset_index()
    possible = cc.merge(qc, on=keys, how="inner")
    expected = int((possible.nc * possible.nq).sum()) if len(possible) else 0
    LOG.info("Identity-level DOI+connectivity+CSP cross-database candidates: %s", f"{expected:,}")
    if expected > MAX_MATCH_CANDIDATES:
        raise ValueError(
            f"DOI/connectivity/CSP comparison would generate {expected:,} candidate pairs. "
            "Inspect high-frequency keys / increase MAX_MATCH_CANDIDATES knowingly."
        )
    cand = chv.merge(qv, on=keys, how="inner", validate="many_to_many")
    if cand.empty:
        cols = ["ChirSep_record_id", "QGeo_experiment_uid", "matched", "candidate_n_chirsep", "candidate_n_qgeo"]
        write_csv(pd.DataFrame(columns=cols), "crossdb_candidates.csv")
        write_csv(pd.DataFrame(columns=cols), "crossdb_matches.csv")
        write_csv(pd.DataFrame(columns=cols), "crossdb_candidates_for_review.csv")
        return pd.DataFrame(columns=cols), cand

    cand["eluent_family_agrees"] = cand["Eluent_family_c"].notna() & cand["Eluent_family_c"].eq(cand["Eluent_family_q"])
    cand["modifier_delta_pct"] = (cand["modifier_pct_c"] - cand["modifier_pct_q"]).abs()
    cand["modifier_agrees"] = cand["modifier_delta_pct"].le(ELUENT_MODIFIER_TOL_PCT)
    # If both mobile phases are pure and identical, modifier percentages may be
    # 0/NA; allow identical pure labels. Otherwise never impute missing fractions.
    same_pure = cand["Eluent_family_c"].eq("hexane") & cand["Eluent_family_q"].eq("hexane")
    cand["modifier_agrees"] = cand["modifier_agrees"] | same_pure
    cand["eluent_agrees"] = cand["eluent_family_agrees"] & cand["modifier_agrees"]
    cand["flow_delta"] = (cand["flow_rate_c"] - cand["flow_rate_q"]).abs()
    cand["flow_agrees"] = cand["flow_delta"].le(FLOW_TOL_ABS)
    cand["RT_min_delta"] = (cand["RT_min_c"] - cand["RT_min_q"]).abs()
    cand["RT_max_delta"] = (cand["RT_max_c"] - cand["RT_max_q"]).abs()
    tol_lo = np.maximum(RT_TOL_ABS, RT_TOL_REL * cand[["RT_min_c", "RT_min_q"]].max(axis=1))
    tol_hi = np.maximum(RT_TOL_ABS, RT_TOL_REL * cand[["RT_max_c", "RT_max_q"]].max(axis=1))
    cand["RT_pair_agrees"] = (cand["valid_rt_pair_c"].fillna(False) & cand["valid_rt_pair_q"].fillna(False)
                              & cand["RT_min_delta"].le(tol_lo) & cand["RT_max_delta"].le(tol_hi))
    cand["strict_candidate"] = cand["eluent_agrees"] & cand["flow_agrees"] & cand["RT_pair_agrees"]
    # Diagnostics use independent agreement flags (a single candidate can fail
    # several criteria). Counts are candidate PAIRS, not unique experiments.
    write_csv(pd.DataFrame([{
        "n_doi_connectivity_csp_candidate_pairs": len(cand),
        "n_matching_eluent_family": int(cand["eluent_family_agrees"].sum()),
        "n_matching_mobile_phase_including_composition": int(cand["eluent_agrees"].sum()),
        "n_matching_flow": int(cand["flow_agrees"].sum()),
        "n_matching_retention_pair": int(cand["RT_pair_agrees"].sum()),
        "n_matching_eluent_and_flow": int((cand["eluent_agrees"] & cand["flow_agrees"]).sum()),
        "n_matching_eluent_flow_and_RT": int(cand["strict_candidate"].sum()),
        "n_same_eluent_flow_but_different_or_missing_RT": int((cand["eluent_agrees"] & cand["flow_agrees"] & ~cand["RT_pair_agrees"]).sum()),
        "n_ambiguous_strict_pairs_before_reciprocal_matching": int(cand["strict_candidate"].sum()),
    }]), "crossdb_matching_diagnostics.csv")
    cand["candidate_n_chirsep"] = cand.groupby("ChirSep_record_id")["QGeo_experiment_uid"].transform("size")
    cand["candidate_n_qgeo"] = cand.groupby("QGeo_experiment_uid")["ChirSep_record_id"].transform("size")
    cand["strict_n_chirsep"] = cand.groupby("ChirSep_record_id")["strict_candidate"].transform("sum")
    cand["strict_n_qgeo"] = cand.groupby("QGeo_experiment_uid")["strict_candidate"].transform("sum")
    # Mutually unique strict candidates can be safely consolidated.
    cand["matched"] = cand["strict_candidate"] & cand["strict_n_chirsep"].eq(1) & cand["strict_n_qgeo"].eq(1)
    cand["candidate_reason"] = np.select(
        [cand["matched"], cand["strict_candidate"], ~cand["eluent_agrees"],
         ~cand["flow_agrees"], ~cand["RT_pair_agrees"]],
        ["unique_high_confidence_match", "ambiguous_strict_match", "mobile_phase_disagrees",
         "flow_disagrees", "RT_pair_missing_or_disagrees"], default="inspect")
    write_csv(cand, "crossdb_candidates.csv")
    matches = cand[cand["matched"]].copy()
    review = cand[~cand["matched"]].copy()
    write_csv(matches, "crossdb_matches.csv")
    write_csv(review, "crossdb_candidates_for_review.csv")
    LOG.info("Unambiguous reciprocal matches: %s; candidates needing review: %s", len(matches), len(review))
    return matches, cand


def summarize_qgeo_incremental_value(ch, qg, candidates, matches):
    """Experiment-level QGeo contribution, separating novelty from duplicates.

    Same DOI/structure/CSP is not itself a duplicate. This output tells how
    many QGeo experiments contribute a new connectivity, a different method,
    or a potentially conflicting replicate at the same method.
    """
    audit_cols = ["QGeo_experiment_uid", "QGeo_group_status", "valid_rt_pair",
                  "QGeo_n_distinct_isomeric_SMILES", "DOI_normalized",
                  "SMILES_no_stereo", "CSP_core", "Eluent", "modifier_pct",
                  "flow_rate", "RT_min", "RT_max"]
    v = qg.reindex(columns=audit_cols).copy()
    v["connectivity_present_in_chirsep"] = v["SMILES_no_stereo"].notna() & v["SMILES_no_stereo"].isin(set(ch["SMILES_no_stereo"].dropna()))
    flags = {
        "same_DOI_connectivity_CSP": pd.Series(dtype=bool),
        "same_eluent_and_flow": pd.Series(dtype=bool),
        "same_eluent_flow_RT": pd.Series(dtype=bool),
    }
    if not candidates.empty:
        grouped = candidates.groupby("QGeo_experiment_uid", dropna=False)
        flags = {
            "same_DOI_connectivity_CSP": grouped["ChirSep_record_id"].size().gt(0),
            "same_eluent_and_flow": candidates.assign(
                _same_method=candidates["eluent_agrees"] & candidates["flow_agrees"]
            ).groupby("QGeo_experiment_uid")["_same_method"].any(),
            "same_eluent_flow_RT": grouped["strict_candidate"].any(),
        }
    for key, vals in flags.items():
        v[key] = v["QGeo_experiment_uid"].map(vals).eq(True).astype(bool)
    v["high_confidence_duplicate"] = v["QGeo_experiment_uid"].isin(
        set(matches["QGeo_experiment_uid"]) if len(matches) else set()
    )
    v["incremental_category"] = np.select([
        v["high_confidence_duplicate"],
        ~v["connectivity_present_in_chirsep"],
        v["same_eluent_flow_RT"],
        v["same_eluent_and_flow"],
        v["same_DOI_connectivity_CSP"],
    ], [
        "high_confidence_duplicate",
        "new_molecular_connectivity",
        "ambiguous_duplicate_same_RT_and_method",
        "same_DOI_structure_CSP_method_but_RT_differs_or_missing",
        "same_DOI_structure_CSP_different_eluent_or_flow",
    ], default="shared_connectivity_without_same_DOI_CSP_candidate")
    write_csv(v, "qgeo_experimental_incremental_value.csv")
    agg = v.groupby("incremental_category", dropna=False).agg(
        n_qgeo_experiments=("QGeo_experiment_uid", "size"),
        n_valid_RT_pairs=("valid_rt_pair", "sum"),
        n_with_two_distinct_stereo_SMILES=("QGeo_n_distinct_isomeric_SMILES", lambda s: int(s.ge(2).sum())),
        n_unique_connectivities=("SMILES_no_stereo", "nunique"),
    ).reset_index().sort_values("n_qgeo_experiments", ascending=False)
    write_csv(agg, "qgeo_incremental_value_summary.csv")
    LOG.info("QGeo incremental categories:\n%s", agg.to_string(index=False))
    return agg


# A single harmonized schema, always preserving source-specific full columns.
HARMONIZED_COLUMNS = [
    "record_id", "DOI", "DOI_normalized", "SMILES", "SMILES_canonical", "SMILES_no_stereo",
    "Column", "Column_std", "CSP_core", "CSP_backbone", "CSP_selector",
    "CSP_attachment", "CSP_description", "Solvent1", "Solvent2", "Solvent_Ratio",
    "Solvent1_std", "Solvent2_std", "Eluent", "Eluent_family", "Eluent_class",
    "modifier_pct", "pure_solvent_pct", "eluent_warning", "flow_rate",
    "RT1", "RT2", "RT_min", "RT_max", "RT_mean", "RT_absolute_difference",
    "valid_rt_pair", "normalized_ret_diff", "log_normalized_ret_diff", "resolved_heuristic",
    "SMILES_valid", "SMILES_has_explicit_stereo", "stereochemistry_class",
    "achiral_candidate_flag", "n_potential_tetra_centers", "n_assigned_tetra_centers",
    "n_unassigned_tetra_centers", "n_potential_atrop_axes",
    "n_rdkit_annotated_atrop_axes", "n_candidate_biaryl_atrop_axes",
    "possible_biaryl_atropisomer_flag", "no_chiral_element_found_by_rdkit",
    "n_potential_EZ_bonds", "n_assigned_EZ_bonds", "n_unassigned_EZ_bonds",
    "chiral_centers_CIP", "MolWt", "LogP", "TPSA", "HBD", "HBA",
    "RotBonds", "Rings", "AromaticRings", "FractionCSP3", "HeavyAtoms",
    "FormalCharge", "MurckoScaffold", "n_fragments"
]


def combine_sources(ch, qg, matches):
    # Harmonized columns are from ChirSepDB for matched records (raw values in
    # BOTH namespaces remain intact). For QGeo-only records, use QGeo values.
    c = ch.reset_index(drop=True)
    q = qg.reset_index(drop=True)
    cc = c.reindex(columns=HARMONIZED_COLUMNS).copy()
    qq = q.reindex(columns=HARMONIZED_COLUMNS).copy()
    c_pref = c.add_prefix("chirsep__")
    q_pref = q.add_prefix("qgeo__")
    cmap = dict(zip(matches["ChirSep_record_id"], matches["QGeo_experiment_uid"]))
    qmatched = set(matches["QGeo_experiment_uid"])
    cc["source_provenance"] = np.where(c["record_id"].isin(cmap), "Both", "ChirSepDB")
    cc["chirsep_record_id"] = c["record_id"]
    cc["qgeo_experiment_uid"] = c["record_id"].map(cmap)
    cc["source"] = cc["source_provenance"]
    # Retain the original QGeo group ID in the namespaced fields, including
    # for matched source pairs; use a non-dropping index for the join.
    q_pref = q_pref.set_index("qgeo__QGeo_experiment_uid", drop=False, verify_integrity=True)
    cc = cc.join(q_pref, on="qgeo_experiment_uid")
    cc = pd.concat([cc.reset_index(drop=True), c_pref.reset_index(drop=True)], axis=1)
    # Append non-overlapping QGeo experiments. Pandas concat fills source-specific
    # fields with NaN/NA; hence no information is silently overwritten.
    only = q.loc[~q["QGeo_experiment_uid"].isin(qmatched)].reset_index(drop=True)
    oo = only.reindex(columns=HARMONIZED_COLUMNS).copy()
    oo["source_provenance"] = "QGeoGNN"
    oo["source"] = "QGeoGNN"
    oo["chirsep_record_id"] = pd.NA
    oo["qgeo_experiment_uid"] = only["QGeo_experiment_uid"]
    oo = pd.concat([oo, only.add_prefix("qgeo__").reset_index(drop=True)], axis=1)
    # All matched qgeo fields had their name prefixed above; repair the join-key
    # name consistency across matched/unmatched rows by retaining UID separately.
    out = pd.concat([cc, oo], ignore_index=True, sort=False)
    out["combined_record_uid"] = [f"LIT{i+1:07d}" for i in range(len(out))]
    out["match_confidence"] = np.where(out["source_provenance"].eq("Both"), "high", pd.NA)
    out["observed_in_chirsep"] = out["source_provenance"].isin(["ChirSepDB", "Both"])
    out["observed_in_qgeo"] = out["source_provenance"].isin(["QGeoGNN", "Both"])
    assert len(out) == len(ch) + len(q) - len(matches), "Unexpected record loss/duplication during combination"
    assert out["qgeo_experiment_uid"].dropna().is_unique, "QGeo group duplicated in combined output"
    assert out["chirsep_record_id"].dropna().is_unique, "ChirSep record duplicated in combined output"
    cols = ["combined_record_uid", "source_provenance", "match_confidence",
            "chirsep_record_id", "qgeo_experiment_uid", "observed_in_chirsep", "observed_in_qgeo"]
    out = out[cols + [x for x in out.columns if x not in cols]]
    write_csv(out, "combined_experiments.csv")

    # Long (unconsolidated) table allows analyses without any deduplication.
    long_common = HARMONIZED_COLUMNS + ["source", "source_record_uid"]
    a = c.reindex(columns=HARMONIZED_COLUMNS).copy()
    a["source"] = "ChirSepDB"; a["source_record_uid"] = c["record_id"]
    b = q.reindex(columns=HARMONIZED_COLUMNS).copy()
    b["source"] = "QGeoGNN"; b["source_record_uid"] = q["QGeo_experiment_uid"]
    write_csv(pd.concat([a, b], ignore_index=True).reindex(columns=long_common),
              "source_experiments_harmonized_long.csv")
    return out


def make_molecule_inventory(ch, qg):
    # Unique CONNECTIVITIES: QGeo records may contain two isomeric SMILES;
    # counting them as separate compounds would inflate source-specific diversity.
    a = ch.loc[ch["SMILES_no_stereo"].notna()].copy()
    b = qg.loc[qg["SMILES_no_stereo"].notna()].copy()
    cstats = a.groupby("SMILES_no_stereo").agg(n_chirsep_experiments=("record_id", "size"),
              n_chirsep_isomeric_SMILES=("SMILES_canonical", "nunique")).reset_index()
    qstats = b.groupby("SMILES_no_stereo").agg(n_qgeo_experiments=("QGeo_experiment_uid", "size"),
              n_qgeo_paired=("valid_rt_pair", "sum")).reset_index()
    # Representative descriptor rows from ChirSep, supplemented by QGeo-only.
    combined = pd.concat([a, b], ignore_index=True, sort=False)
    mols = combined.drop_duplicates("SMILES_no_stereo").copy()
    # Pick a deterministic connectivity SMILES as fingerprint input; identical
    # connectivity implies same ECFP4 without chirality, independent of R/S.
    mols = mols.merge(cstats, on="SMILES_no_stereo", how="left")
    mols = mols.merge(qstats, on="SMILES_no_stereo", how="left")
    for v in ["n_chirsep_experiments", "n_qgeo_experiments", "n_chirsep_isomeric_SMILES", "n_qgeo_paired"]:
        mols[v] = mols[v].fillna(0).astype(int)
    c_present = mols["n_chirsep_experiments"].gt(0)
    q_present = mols["n_qgeo_experiments"].gt(0)
    mols["source_provenance"] = np.select(
        [c_present & q_present, c_present, q_present],
        ["Both", "ChirSepDB", "QGeoGNN"], default="Unknown")
    mols["n_total_experiments_source_rows"] = mols["n_chirsep_experiments"] + mols["n_qgeo_experiments"]
    mols["molecule_id_joined"] = [f"M{i+1:07d}" for i in range(len(mols))]
    # Store molecular and provenance columns without irrelevant assay parameters.
    keep = ["molecule_id_joined", "SMILES_no_stereo", "SMILES_canonical", "MurckoScaffold",
            "source_provenance", "n_chirsep_experiments", "n_qgeo_experiments",
            "n_chirsep_isomeric_SMILES", "n_qgeo_paired", "n_total_experiments_source_rows",
            "stereochemistry_class", "achiral_candidate_flag", "n_potential_tetra_centers",
            "n_assigned_tetra_centers", "n_unassigned_tetra_centers", "n_potential_atrop_axes",
            "n_rdkit_annotated_atrop_axes", "n_candidate_biaryl_atrop_axes",
            "possible_biaryl_atropisomer_flag", "n_potential_EZ_bonds", "MolWt", "LogP", "TPSA",
            "HBD", "HBA", "RotBonds", "Rings", "AromaticRings", "FractionCSP3", "HeavyAtoms", "FormalCharge"]
    mols = mols.reindex(columns=keep)
    write_csv(mols, "unique_molecules_joined.csv")
    return mols


def make_fingerprints(mols):
    """Packed ECFP4 by stereochemistry-stripped molecular connectivity.

    Reuse compatible packed ChirSepDB ECFP4 rows if present: faster than redoing
    ~94k known structures. Fingerprint identity is validated against metadata.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS,
                                                     includeChirality=ECFP_INCLUDE_CHIRALITY)
    cache = {}
    src_npz = CHIRSEP_OUTPUTS / "ecfp4_unique_molecules_packed.npz"
    src_mol = CHIRSEP_OUTPUTS / "unique_molecules.csv"
    if src_npz.exists() and src_mol.exists():
        try:
            with np.load(src_npz, allow_pickle=False) as z:
                compatible = (int(z["n_bits"]) == ECFP_BITS and int(z["radius"]) == ECFP_RADIUS
                              and bool(z["include_chirality"]) == ECFP_INCLUDE_CHIRALITY)
                if compatible:
                    mids = z["molecule_id"].astype(str)
                    packed = z["packed_bits"].copy()
                else:
                    mids, packed = [], []
            old = pd.read_csv(src_mol, usecols=["molecule_id", "SMILES_no_stereo"], dtype=str)
            if len(mids) == len(packed) and len(mids):
                keys = dict(zip(mids, packed))
                cache = {s: keys[mid] for s, mid in zip(old["SMILES_no_stereo"], old["molecule_id"])
                         if s and s not in {"nan", "None"} and mid in keys}
        except (OSError, KeyError, ValueError) as exc:
            LOG.warning("Existing ChirSep fingerprint cache could not be reused: %s", exc)
    LOG.info("Reusable ChirSep connectivity fingerprints available: %s", len(cache))
    packed_out = np.empty((len(mols), ECFP_BITS // 8), dtype=np.uint8)
    generated = 0
    for i, smi in enumerate(mols["SMILES_no_stereo"]):
        if smi in cache:
            packed_out[i] = cache[smi]
        else:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                raise ValueError(f"Previously accepted molecule cannot be parsed: {smi}")
            vec = np.zeros(ECFP_BITS, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), vec)
            packed_out[i] = np.packbits(vec)
            generated += 1
    np.savez_compressed(OUT / "ecfp4_unique_molecules_joined_packed.npz",
        molecule_id=mols["molecule_id_joined"].astype(str).to_numpy(),
        SMILES_no_stereo=mols["SMILES_no_stereo"].astype(str).to_numpy(),
        source_provenance=mols["source_provenance"].astype(str).to_numpy(),
        packed_bits=packed_out, n_bits=np.int64(ECFP_BITS), radius=np.int64(ECFP_RADIUS),
        include_chirality=np.bool_(ECFP_INCLUDE_CHIRALITY))
    LOG.info("ECFP4 fingerprints: %s reused, %s generated", len(mols)-generated, generated)
    return packed_out


def wilson_ci(k, n, z=1.95996398454):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n))/den
    delta = z/den * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return mid-delta, mid+delta


def group_stats(df, groups, filename):
    valid = df.loc[df["valid_rt_pair"].fillna(False) & df[groups].notna().all(axis=1)].copy()
    if valid.empty:
        result = pd.DataFrame(columns=groups + ["n", "n_apparently_separated", "apparent_success_rate",
                                                "wilson_low", "wilson_high", "median_RT1", "median_RT2",
                                                "median_RT_mean", "median_norm_ret_diff"])
    else:
        result = valid.groupby(groups, observed=True, dropna=False).agg(
            n=("RT1", "size"),
            n_apparently_separated=("resolved_heuristic", "sum"),
            median_RT1=("RT1", "median"), median_RT2=("RT2", "median"),
            median_RT_mean=("RT_mean", "median"),
            median_norm_ret_diff=("normalized_ret_diff", "median")
        ).reset_index()
        result["apparent_success_rate"] = result["n_apparently_separated"] / result["n"]
        cis = [wilson_ci(int(k), int(n)) for k, n in zip(result["n_apparently_separated"], result["n"])]
        result["wilson_low"] = [a for a, b in cis]
        result["wilson_high"] = [b for a, b in cis]
        result = result.sort_values("n", ascending=False)
    write_csv(result, filename)
    return result


def sample_frame(df, cap, seed=RANDOM_SEED):
    return df.sample(cap, random_state=seed) if len(df) > cap else df


def save_fig(fig, filename):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=175, bbox_inches="tight")
    plt.close(fig)


def eda_figures(long, combined, mols):
    """All performance figures are observational and based on experiment rows.

    The primary source comparison uses the source-level *long* table, not the
    deduplicated combined table, to make source biases visible. The combined
    table is used for unique record counts and machine learning exports.
    """
    present = long.loc[long["valid_rt_pair"].fillna(False)].copy()
    group_stats(long, ["source"], "performance_by_original_source.csv")
    group_stats(combined, ["source_provenance"], "performance_by_joined_provenance.csv")
    csp = group_stats(long, ["source", "CSP_core"], "performance_by_source_CSP.csv")
    eluent = group_stats(long, ["source", "Eluent_family"], "performance_by_source_Eluent_family.csv")
    group_stats(long, ["source", "CSP_backbone", "CSP_attachment"], "performance_by_source_CSP_type.csv")
    group_stats(long, ["source", "CSP_core", "Eluent_family"], "performance_by_source_CSP_x_Eluent.csv")
    group_stats(long, ["source", "stereochemistry_class"], "performance_by_source_stereochemistry.csv")
    group_stats(long, ["source", "Eluent"], "performance_by_source_exact_Eluent.csv")
    group_stats(combined, ["CSP_core", "Eluent_family"], "performance_joined_CSP_x_Eluent.csv")

    # Full raw retention-time summaries (only well-defined RT pairs).
    rows = []
    for src, part in present.groupby("source"):
        for v in ["RT1", "RT2", "RT_min", "RT_max", "RT_mean", "RT_absolute_difference", "normalized_ret_diff"]:
            x = pd.to_numeric(part[v], errors="coerce").dropna()
            rows.append({"source": src, "variable": v, "n": len(x), "mean": x.mean(),
                         "median": x.median(), "std": x.std(), "p05": x.quantile(.05),
                         "p25": x.quantile(.25), "p75": x.quantile(.75),
                         "p95": x.quantile(.95), "min": x.min(), "max": x.max()})
    write_csv(pd.DataFrame(rows), "raw_retention_time_summary_by_source.csv")
    # DOI-level overlap is descriptive only; shared publications are NOT
    # considered duplicate experiments without chemical and method agreement.
    doi_stats = long.loc[long["DOI_normalized"].notna()].groupby(
        ["DOI_normalized", "source"]).agg(
        n_source_experiments=("record_id", "size"),
        n_connectivities=("SMILES_no_stereo", "nunique"),
        n_CSPs=("CSP_core", "nunique")
    ).reset_index()
    write_csv(doi_stats, "DOI_statistics_by_source.csv")
    if len(doi_stats):
        dois = doi_stats.pivot(index="DOI_normalized", columns="source", values="n_source_experiments")
        dois = dois.reindex(columns=["ChirSepDB", "QGeoGNN"]).fillna(0).astype(int)
        dois["DOI_in_both"] = dois["ChirSepDB"].gt(0) & dois["QGeoGNN"].gt(0)
        write_csv(dois.reset_index(), "DOI_overlap_between_sources.csv")
    write_csv(long.groupby(["source", "CSP_core"], dropna=False).size().rename("n").reset_index(), "CSP_frequencies_by_source.csv")
    write_csv(long.groupby(["source", "Eluent_family"], dropna=False).size().rename("n").reset_index(), "Eluent_frequencies_by_source.csv")
    write_csv(long.groupby(["source", "stereochemistry_class"], dropna=False).size().rename("n").reset_index(), "stereochemistry_frequencies_by_source.csv")
    write_csv(mols.groupby("source_provenance").size().rename("n_connectivity_molecules").reset_index(),
              "unique_connectivities_by_provenance.csv")

    if not len(present):
        LOG.warning("No complete positive RT pairs; skipping RT EDA figures")
        return

    palette = {"ChirSepDB": "#206984", "QGeoGNN": "#D8892D", "Both": "#8051A8"}
    # 01. Raw RT1 vs RT2 (log axes), labels reflect sorted QGeo times but source
    # original RT1/RT2 ordering is retained in long table where present.
    fig, ax = plt.subplots(figsize=(8, 7))
    for src in ["ChirSepDB", "QGeoGNN"]:
        x = sample_frame(present[present["source"] == src], 18000)
        if len(x):
            ax.scatter(x["RT1"], x["RT2"], s=7, alpha=.23, label=f"{src} (sample n={len(x):,})",
                       color=palette[src], rasterized=True)
    pool = pd.concat([present["RT1"], present["RT2"]]).dropna()
    lo, hi = max(.001, pool.quantile(.001)), pool.quantile(.999)
    if hi > lo:
        ax.plot([lo, hi], [lo, hi], ls="--", lw=1, c="black", alpha=.5)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
    ax.set(xlabel="RT1 (reported units; presumed min)", ylabel="RT2 (reported units; presumed min)",
           title="Raw retention-time pairs by database")
    ax.legend(fontsize=9)
    save_fig(fig, "01_raw_RT1_vs_RT2_by_source.png")

    # 02. Raw peak times (both peaks per experiment) by source.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    pooled = pd.concat([present["RT1"], present["RT2"]]).dropna()
    p01, p99 = max(.001, pooled.quantile(.01)), max(.1, pooled.quantile(.99))
    bins = np.geomspace(p01, max(p01*1.01, p99), 42)
    for ax, src in zip(axes, ["ChirSepDB", "QGeoGNN"]):
        d = present[present["source"] == src]
        for rt, style in [("RT1", "-"), ("RT2", "--")]:
            arr = d[rt].dropna().astype(float)
            if len(arr):
                ax.hist(arr, bins=bins, density=True, histtype="step", lw=1.8,
                        linestyle=style, label=rt)
        ax.set_xscale("log")
        ax.set(xlabel="Raw retention time (presumed min)", title=f"{src} (n={len(d):,})")
        ax.legend()
    axes[0].set_ylabel("Density")
    fig.suptitle("Raw retention time distributions (1st–99th percentiles shown)")
    save_fig(fig, "02_raw_RT_distributions.png")

    # 03. Mean RT and original-source provenance.
    fig, ax = plt.subplots(figsize=(8, 5))
    for src in ["ChirSepDB", "QGeoGNN"]:
        a = present.loc[present["source"] == src, "RT_mean"].dropna().astype(float)
        if len(a):
            ax.hist(a, bins=bins, density=True, histtype="step", lw=2.0,
                    label=f"{src}, n={len(a):,}", color=palette[src])
    ax.set_xscale("log")
    ax.set(xlabel="Mean of the two raw RTs (presumed min)", ylabel="Density",
           title="Mean retention-time distribution by source")
    ax.legend()
    save_fig(fig, "03_raw_RT_mean_by_source.png")

    # 04. Source bias in apparent separation.
    perf = group_stats(long, ["source"], "performance_by_original_source.csv")
    if len(perf):
        fig, ax = plt.subplots(figsize=(7, 4.3))
        vals = perf.set_index("source")
        labels = [v for v in ["ChirSepDB", "QGeoGNN"] if v in vals.index]
        p = vals.loc[labels]
        ax.bar(range(len(p)), p["apparent_success_rate"], color=[palette[x] for x in labels])
        ax.errorbar(range(len(p)), p["apparent_success_rate"],
                    yerr=[(p["apparent_success_rate"]-p["wilson_low"]).clip(lower=0),
                          (p["wilson_high"]-p["apparent_success_rate"]).clip(lower=0)],
                    fmt="none", ecolor="black", capsize=4)
        for i, (_, r) in enumerate(p.iterrows()):
            ax.text(i, min(.98, r["apparent_success_rate"]+.04), f"n={int(r['n']):,}", ha="center")
        ax.set_xticks(range(len(p)), labels)
        ax.set(ylim=(0, 1.05), ylabel="Fraction with normalized RT difference >0.05",
               title="Apparent separation by source (observational)")
        save_fig(fig, "04_success_by_source.png")

    # 05. CSP × source cell performance, with cell sample sizes.
    for tab, variable, name in [(csp, "CSP_core", "05_CSP_success_by_source.png"),
                                (eluent, "Eluent_family", "06_Eluent_success_by_source.png")]:
        popular = long[variable].value_counts().head(16 if variable == "CSP_core" else 12).index.tolist()
        sub = tab[tab[variable].isin(popular)]
        pv = sub.pivot(index=variable, columns="source", values="apparent_success_rate").reindex(popular)
        pn = sub.pivot(index=variable, columns="source", values="n").reindex(popular)
        if not len(pv):
            continue
        pv = pv.reindex(columns=["ChirSepDB", "QGeoGNN"])
        pn = pn.reindex(columns=["ChirSepDB", "QGeoGNN"])
        fig, ax = plt.subplots(figsize=(7.2, max(5, .47 * len(pv)+1)))
        arr = pv.to_numpy(dtype=float)
        arr = np.where(pn.to_numpy(dtype=float) >= MIN_HEATMAP_N, arr, np.nan)
        im = ax.imshow(np.ma.masked_invalid(arr), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(2), ["ChirSepDB", "QGeoGNN"])
        ax.set_yticks(range(len(popular)), popular)
        for i in range(len(popular)):
            for j in range(2):
                n = pn.iat[i, j]
                v = arr[i, j]
                if pd.notna(n):
                    lab = f"{v:.2f}\n(n={int(n)})" if math.isfinite(v) else f"n={int(n)}\n< {MIN_HEATMAP_N}"
                    ax.text(j, i, lab, ha="center", va="center", fontsize=8,
                            color="white" if math.isfinite(v) and v < .38 else "black")
        fig.colorbar(im, ax=ax, label="Heuristic apparent success rate")
        ax.set_title(f"{variable} performance by source (unadjusted)")
        save_fig(fig, name)

    # 07. Mobile-phase modifier fraction vs normalized retention difference.
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for src in ["ChirSepDB", "QGeoGNN"]:
        d = present[(present["source"] == src) & present["modifier_pct"].between(0, 100)]
        d = sample_frame(d, 13000)
        if len(d):
            ax.scatter(d["modifier_pct"], d["normalized_ret_diff"], s=7, alpha=.13,
                       color=palette[src], label=f"{src} (sample n={len(d):,})", rasterized=True)
    ax.axhline(RT_DIFFERENCE_THRESHOLD, lw=1.5, ls="--", color="black")
    ax.set(xlabel="Polar modifier (%)", ylabel="Normalized retention-time difference",
           ylim=(0, .53), title="Mobile-phase composition and apparent separation")
    ax.legend()
    save_fig(fig, "07_modifier_vs_normRT_by_source.png")

    # 08. RT means by CSP and database; raw RTs are not flow-corrected.
    popular = long["CSP_core"].value_counts().head(12).index.tolist()
    if popular:
        vals = [present.loc[(present["source"] == src) & present["CSP_core"].eq(cspname), "RT_mean"].median()
                for cspname in popular for src in ["ChirSepDB", "QGeoGNN"]]
        xx = np.arange(len(popular))
        fig, ax = plt.subplots(figsize=(11, 5))
        for shift, src in [(-.18, "ChirSepDB"), (.18, "QGeoGNN")]:
            vs = [present.loc[(present["source"] == src) & present["CSP_core"].eq(c), "RT_mean"].median()
                  for c in popular]
            ax.bar(xx+shift, vs, width=.34, label=src, color=palette[src])
        ax.set_xticks(xx, popular)
        ax.set(ylabel="Median raw mean RT (presumed min)", xlabel="CSP core",
               title="Retention-time distributions across major CSPs (unadjusted)")
        ax.legend()
        save_fig(fig, "08_median_raw_RT_by_CSP_and_source.png")

    # 09. Candidate axial-chirality prevalence by source, at molecule level.
    temp = mols.loc[mols["possible_biaryl_atropisomer_flag"].notna(),
                    ["source_provenance", "possible_biaryl_atropisomer_flag"]].copy()
    if len(temp):
        st = temp.groupby("source_provenance").agg(
            n_molecules=("possible_biaryl_atropisomer_flag", "size"),
            n_candidate_biaryl=("possible_biaryl_atropisomer_flag", lambda v: int(v.astype(bool).sum()))
        ).reset_index()
        st["fraction_candidate_biaryl"] = st["n_candidate_biaryl"] / st["n_molecules"]
        write_csv(st, "candidate_axial_chirality_by_molecule_provenance.csv")
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        pal = {"ChirSepDB": "#206984", "QGeoGNN": "#D8892D", "Both": "#8051A8"}
        ax.bar(st["source_provenance"], st["fraction_candidate_biaryl"],
               color=[pal.get(s, "grey") for s in st["source_provenance"]])
        ax.set(ylabel="Fraction flagged as candidate biaryl atropisomers",
               title="Structural axial-chirality screen by molecule provenance")
        save_fig(fig, "09_candidate_axial_chirality_by_provenance.png")


def plot_all_original_retention_times(ch, qrows):
    """Raw retention distribution INCLUDING QGeo singletons/unpaired rows.

    Unlike experiment-pair plots, this plot includes every positive observed
    QGeo RT, even when its second enantiomer/peak was not supplied.
    """
    cc = pd.concat([pd.to_numeric(ch["RT1"], errors="coerce"),
                    pd.to_numeric(ch["RT2"], errors="coerce")], ignore_index=True)
    qq = pd.to_numeric(qrows["RT"], errors="coerce")
    cc = cc[cc.gt(0) & np.isfinite(cc)]
    qq = qq[qq.gt(0) & np.isfinite(qq)]
    if not len(cc) or not len(qq):
        return
    pooled = pd.concat([cc, qq], ignore_index=True)
    lo = max(.001, pooled.quantile(.01))
    hi = max(lo*1.01, pooled.quantile(.99))
    bins = np.geomspace(lo, hi, 48)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(cc, bins=bins, density=True, histtype="step", lw=2,
            label=f"ChirSepDB RT1+RT2 (n={len(cc):,})", color="#206984")
    ax.hist(qq, bins=bins, density=True, histtype="step", lw=2,
            label=f"QGeoGNN all original RT rows (n={len(qq):,})", color="#D8892D")
    ax.set(xscale="log", xlabel="Original retention time (presumed minutes)",
           ylabel="Density", title="All raw RTs (includes unpaired QGeo rows)")
    ax.legend()
    save_fig(fig, "00_all_raw_RT_including_QGeo_singletons.png")
    write_csv(pd.DataFrame([
        {"source": "ChirSepDB", "n_raw_retention_times": len(cc), "median_RT": cc.median(),
         "p05_RT": cc.quantile(.05), "p95_RT": cc.quantile(.95)},
        {"source": "QGeoGNN", "n_raw_retention_times": len(qq), "median_RT": qq.median(),
         "p05_RT": qq.quantile(.05), "p95_RT": qq.quantile(.95)}
    ]), "all_original_retention_times_summary.csv")


def fda_inventory():
    file = next((p for p in FDA_PATHS if p.is_file()), None)
    if file is None:
        LOG.warning("FDA reference not found under chiralGNN; FDA analyses skipped")
        return None
    df = pd.read_csv(file, encoding="utf-8-sig", low_memory=False)
    cols = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for candidate in ["smiles", "isomericsmiles", "canonicalsmiles", "molecularsmiles", "rdkitsmiles"]:
        if candidate in cols:
            col = cols[candidate]
            break
    else:
        LOG.warning("FDA file %s has no recognizable SMILES field", file)
        return None
    found = set()
    for txt in df[col].dropna().astype(str).unique():
        m = base.safe_mol(txt)
        if m is not None:
            found.add(Chem.MolToSmiles(m, isomericSmiles=False, canonical=True))
    out = pd.DataFrame({"SMILES_no_stereo": sorted(found)})
    write_csv(out, "fda_unique_connectivities.csv")
    LOG.info("FDA unique connectivities: %s (from %s)", len(out), file.name)
    return out


def plot_umap_and_fda(mols, packed, fda):
    if fda is not None and len(fda):
        fda_set = set(fda["SMILES_no_stereo"])
        mols = mols.copy()
        mols["present_in_FDA_reference"] = mols["SMILES_no_stereo"].isin(fda_set)
        overlap = mols.groupby("source_provenance").agg(
            n_connectivities=("molecule_id_joined", "size"),
            n_in_FDA=("present_in_FDA_reference", "sum")
        ).reset_index()
        overlap["fraction_in_FDA"] = overlap["n_in_FDA"] / overlap["n_connectivities"]
        overlap["total_FDA_connectivities"] = len(fda_set)
        overlap["n_FDA_connectivities_found_in_union"] = len(fda_set & set(mols["SMILES_no_stereo"]))
        write_csv(overlap, "chemical_space_FDA_overlap_by_provenance.csv")
    else:
        fda = None

    if RUN_FDA_NN and fda is not None and len(mols) and len(fda):
        # Clearly labeled, deterministic SAMPLED nearest-neighbor comparison.
        mi = np.sort(RNG.choice(len(mols), size=min(FDA_NN_SAMPLE, len(mols)), replace=False))
        fi = np.sort(RNG.choice(len(fda), size=min(FDA_NN_SAMPLE, len(fda)), replace=False))
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS,
                                                         includeChirality=ECFP_INCLUDE_CHIRALITY)
        srcfps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in mols.iloc[mi]["SMILES_no_stereo"]]
        fdafps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in fda.iloc[fi]["SMILES_no_stereo"]]
        outs = []
        for pos, f in enumerate(srcfps):
            sims = DataStructs.BulkTanimotoSimilarity(f, fdafps)
            best = int(np.argmax(sims))
            orig = mols.iloc[mi[pos]]
            outs.append({"query_molecule_id": orig["molecule_id_joined"],
                         "query_SMILES_no_stereo": orig["SMILES_no_stereo"],
                         "query_provenance": orig["source_provenance"],
                         "nearest_FDA_SMILES_no_stereo": fda.iloc[fi[best]]["SMILES_no_stereo"],
                         "sampled_nearest_Tanimoto": float(sims[best]),
                         "n_FDA_reference_sampled": len(fi)})
        write_csv(pd.DataFrame(outs), "sampled_nearest_FDA_by_provenance.csv")

    if not RUN_UMAP:
        LOG.info("UMAP disabled by configuration")
        return
    try:
        import umap
    except ImportError:
        LOG.warning("No umap-learn; other analyses complete. pip install umap-learn to enable UMAP")
        return
    # IMPORTANT: One point per unique stereochemistry-stripped molecular connectivity.
    selected = []
    for source in ["ChirSepDB", "QGeoGNN", "Both"]:
        ix = np.flatnonzero(mols["source_provenance"].eq(source).to_numpy())
        if len(ix) > UMAP_MAX_PER_PROVENANCE:
            ix = np.sort(RNG.choice(ix, size=UMAP_MAX_PER_PROVENANCE, replace=False))
        selected.extend(ix.tolist())
    selected = np.asarray(selected, dtype=int)
    if not len(selected):
        return
    x = np.unpackbits(packed[selected], axis=1).astype(bool)
    keys = mols.iloc[selected]["SMILES_no_stereo"].astype(str).tolist()
    prov = mols.iloc[selected]["source_provenance"].astype(str).tolist()
    ids = mols.iloc[selected]["molecule_id_joined"].astype(str).tolist()
    if fda is not None and len(fda):
        ix = np.arange(len(fda))
        if len(ix) > UMAP_MAX_FDA:
            ix = np.sort(RNG.choice(ix, size=UMAP_MAX_FDA, replace=False))
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS,
                                                         includeChirality=ECFP_INCLUDE_CHIRALITY)
        fmat = np.zeros((len(ix), ECFP_BITS), dtype=bool)
        for j, k in enumerate(ix):
            arr = np.zeros(ECFP_BITS, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(
                Chem.MolFromSmiles(fda.iloc[k]["SMILES_no_stereo"])), arr)
            fmat[j] = arr.astype(bool)
        x = np.concatenate([x, fmat], axis=0)
        keys += fda.iloc[ix]["SMILES_no_stereo"].astype(str).tolist()
        prov += ["FDA reference"] * len(ix)
        ids += [None] * len(ix)
    if len(x) < 5:
        return
    LOG.info("UMAP fitting on %s fingerprint vectors (Jaccard/ECFP4)", len(x))
    model = umap.UMAP(n_neighbors=min(25, len(x)-1), min_dist=.15,
                      metric="jaccard", random_state=RANDOM_SEED, n_jobs=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*gradient function.*")
        xy = model.fit_transform(x)
    xytable = pd.DataFrame({"molecule_id_joined": ids, "SMILES_no_stereo": keys,
                            "source_provenance": prov, "UMAP1": xy[:, 0], "UMAP2": xy[:, 1]})
    write_csv(xytable, "chemical_space_UMAP_source_provenance.csv")
    colors = {"ChirSepDB": "#206984", "QGeoGNN": "#D8892D",
              "Both": "#8051A8", "FDA reference": "#787D84"}
    fig, ax = plt.subplots(figsize=(9, 7))
    for source in ["FDA reference", "ChirSepDB", "QGeoGNN", "Both"]:
        g = xytable.loc[xytable["source_provenance"] == source]
        if not len(g):
            continue
        ax.scatter(g["UMAP1"], g["UMAP2"], s=17 if source == "Both" else 11,
                   alpha=.30 if source == "FDA reference" else .65,
                   c=colors[source], label=f"{source} (n={len(g):,})", edgecolors="none",
                   rasterized=True)
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2",
           title="Literature databases vs FDA (ECFP4, Jaccard; one point per connectivity)")
    ax.legend(markerscale=2)
    save_fig(fig, "10_UMAP_provenance_and_FDA.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    for source in ["ChirSepDB", "QGeoGNN", "Both"]:
        g = xytable.loc[xytable["source_provenance"] == source]
        if len(g):
            ax.scatter(g["UMAP1"], g["UMAP2"], s=12, alpha=.6,
                       c=colors[source], label=f"{source} (n={len(g):,})",
                       rasterized=True, edgecolors="none")
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2",
           title="Source provenance in jointly fitted chemical space")
    ax.legend(markerscale=2)
    save_fig(fig, "11_UMAP_literature_sources.png")


def copy_reference_outputs():
    """Optional read-only snapshot of useful pre-existing ChirSepDB artifacts."""
    if not COPY_CHIRSEP_REFERENCE_FILES:
        return
    target = OUT / "ChirSepDB_reference_v2"
    target.mkdir(parents=True, exist_ok=True)
    files = ["run_summary.txt", "audit_issue_counts.csv", "performance_by_CSP.csv",
             "performance_by_Eluent_family.csv", "stereochemistry_counts.csv",
             "chemical_space_overlap_summary.csv", "ecfp4_unique_molecules_packed.npz"]
    copied = []
    for name in files:
        src = CHIRSEP_OUTPUTS / name
        if src.is_file():
            shutil.copy2(src, target / name)
            copied.append(name)
    figures = CHIRSEP_OUTPUTS / "figures"
    if figures.exists():
        shutil.copytree(figures, target / "figures", dirs_exist_ok=True)
    write_csv(pd.DataFrame({"copied_from_chirsep": copied}), "chirsep_reference_file_manifest.csv")


def report(ch, qrows, qg, cand, matches, combined, mols):
    q_paired = int(qg["valid_rt_pair"].sum())
    r = [
        "QGeoGNN + ChirSepDB harmonization (read-only inputs)", "=" * 58,
        f"QGeo file: {QGEO_PATH}",
        f"ChirSep cleaned file: {CHIRSEP_CLEANED}",
        f"Output: {OUT}", "",
        f"ChirSepDB experimental rows: {len(ch):,}",
        f"QGeoGNN original isomer rows: {len(qrows):,}",
        f"QGeoGNN reconstructed experiment groups: {len(qg):,}",
        f"QGeo groups with two valid retention times: {q_paired:,}",
        f"QGeo singleton / non-pair groups: {len(qg) - q_paired:,}",
        f"QGeo original index IDs split due to inconsistent identity/method: {int(qg['QGeo_index_split_due_to_inconsistent_conditions'].sum()):,}",
        f"Candidate cross-database record pairs sharing DOI+connectivity+CSP: {len(cand):,}",
        f"Unique reciprocal high-confidence matched record pairs: {len(matches):,}",
        f"Candidate pairs requiring review: {len(cand)-len(matches):,}",
        f"Union of source experimental rows BEFORE record deduplication: {len(ch)+len(qg):,}",
        f"Combined experimental records AFTER high-confidence pairing: {len(combined):,}",
        f"Combined records ChirSepDB only: {int(combined.source_provenance.eq('ChirSepDB').sum()):,}",
        f"Combined records QGeoGNN only: {int(combined.source_provenance.eq('QGeoGNN').sum()):,}",
        f"Combined records Both: {int(combined.source_provenance.eq('Both').sum()):,}",
        f"Unique molecular connectivities: {len(mols):,}",
        f"Unique connectivities in BOTH databases: {int(mols.source_provenance.eq('Both').sum()):,}",
        f"Original ChirSepDB output files modified: NO", "",
        "METHOD NOTES",
        "- QGeo index groups isomer rows, validated against DOI, molecular connectivity, CSP and method.",
        "- Only groups of exactly two valid RT rows become ordinary two-peak records.",
        "- QGeo i-PrOH_proportion is treated as a fraction: 0.05 = 5% IPA/95% hexane.",
        "- ChirSep legacy i-proh/i-PrOH/IPA aliases are repaired IN MEMORY, before matching.",
        f"- ChirSep original Solvent_Ratio interpretation: {CHIRSEP_RATIO_MEANS}.",
        "- Eluent-family AND modifier_pct are recomputed from original solvent labels and ratios.",
        "- QGeo Speed is interpreted as flow_rate in mL/min; source unit should be verified.",
        "- QGeo RT is interpreted as minutes; source unit should be verified.",
        "- Matching requires DOI+connectivity+CSP+eluent+flow+two retention times within tolerances.",
        f"- Match tolerances: modifier {ELUENT_MODIFIER_TOL_PCT} percentage points, flow {FLOW_TOL_ABS}, RT max({RT_TOL_ABS}, {RT_TOL_REL*100:g}%).",
        "- Unpaired or ambiguous QGeo experiments are RETAINED, not deleted.",
        "- Combined matched records use ChirSep harmonized RTs; both original sources are retained as namespaced fields.",
        "- n_potential_atrop_axes from the existing script is a structural heuristic, NOT stable-isomer proof.",
        "- Unique chemical-space molecules and packed ECFP4 are indexed by stereo-stripped connectivity.",
        "- Apparent separation is a retention-time heuristic, NOT chromatographic Rs.",
        "- UMAP and Tanimoto nearest neighbors use sampled subsets; exact overlap uses full connectivity sets.",
        "- Source performance differences reflect sampling/curation, not causal chromatographic superiority.",
        f"- RDKit {rdBase.rdkitVersion}; pandas {pd.__version__}",
    ]
    (OUT / "run_summary_joined.txt").write_text("\n".join(r) + "\n", encoding="utf-8")
    LOG.info("\n%s", "\n".join(r[:24]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    LOG.info("Using CSP + stereo rules from %s", Path(base.__file__).resolve())
    qrows, raw_columns = qgeo_read()
    qg = qgeo_group_rows(qrows, raw_columns)
    LOG.info("QGeo grouped: %s original rows to %s experimental groups", len(qrows), len(qg))
    ch = read_chirsep()
    matches, candidates = matching_table(ch, qg)
    summarize_qgeo_incremental_value(ch, qg, candidates, matches)
    combined = combine_sources(ch, qg, matches)
    mols = make_molecule_inventory(ch, qg)
    packed = make_fingerprints(mols)
    long = pd.concat([ch.reindex(columns=HARMONIZED_COLUMNS).assign(source="ChirSepDB"),
                      qg.reindex(columns=HARMONIZED_COLUMNS).assign(source="QGeoGNN")],
                     ignore_index=True)
    eda_figures(long, combined, mols)
    plot_all_original_retention_times(ch, qrows)
    fda = fda_inventory()
    plot_umap_and_fda(mols, packed, fda)
    copy_reference_outputs()
    report(ch, qrows, qg, candidates, matches, combined, mols)
    LOG.info("Finished. Joined results: %s", OUT)


if __name__ == "__main__":
    main()
