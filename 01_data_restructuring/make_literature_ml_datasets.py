"""Export provenance-aware ML datasets from the harmonized literature outputs.

Place this script in chiralGNN/literature_databases/ and run:
    python make_literature_ml_datasets.py

Inputs, all read-only, in ./lit_databases_outputs/:
    combined_experiments.csv
    qgeo_experimental_incremental_value.csv
    QGeoGNN_cleaned_rows.csv
    QGeoGNN_row_to_experiment.csv
    QGeoGNN_paired_experiments.csv
    unique_molecules_joined.csv
    ecfp4_unique_molecules_joined_packed.npz

Output only to ./lit_databases_outputs/ml_ready/.

Dataset A: (1) conservative two-RT binary resolved_heuristic subset; (2) a
retention-target inclusive view containing retained QGeo singletons and
ChirSep pairs with no credible stereogenic element. Missing binary labels
remain NA, never false/zero. All measurements are traceably linked to source.
Dataset B: QGeo isomer-level RT measurements; explicitly encoded stereo subset.

Do not mistake heuristic normalized RT-difference >0.05 for chromatographic Rs.
Neither dataset is pre-split: split by molecular connectivity (and preferably DOI).
"""
from __future__ import annotations

import json
import logging
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
INPUT = HERE / "lit_databases_outputs"
OUTPUT = INPUT / "ml_ready"

# When a QGeo observation matches a ChirSep record with a DIFFERENT DOI, do
# not assume it is independent. Exclude it from Dataset A until reviewed.
QUARANTINE_NO_DOI_EXACT_MATCHES = True
# Group QGeo observations that have identical identifiers, experimental
# conditions and RT measurements at 6 decimal places. Do NOT pool average RT.
ROUND_FOR_EXACT_OBSERVATION = 6
# Reproduce the match tolerances from qgeo_explore_atrop_v2.py.
MODIFIER_TOL_PCT = 0.60
FLOW_TOL = 0.02
RT_TOL_ABS = 0.10
RT_TOL_REL = 0.025
MINIMAL_CSP_AND_ELUENT_REQUIRED = True
# Conservative: structures lacking detected tetrahedral/axial stereogenicity
# cannot be assigned a meaningful enantioseparation binary outcome. They ARE
# retained in the separate RT modeling view. This is a heuristic, so review
# for missed non-biaryl chirality before final benchmark publication.
EXCLUDE_POTENTIALLY_ACHIRAL_FROM_BINARY = True
# A singleton that matches the method/connectivity and either observed peak
# of a ChirSep assay may be a duplicated partial transcription. Keep it in the
# audit, but exclude it from the clean RT training view by default.
QUARANTINE_SINGLETON_PARTIAL_CROSSDB_MATCH = True
# The RT threshold used in the harmonization pipeline.
RESOLVED_THRESHOLD = 0.05

LOG = logging.getLogger("literature_ml_ready")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


REQUIRED = [
    "combined_experiments.csv", "qgeo_experimental_incremental_value.csv",
    "QGeoGNN_cleaned_rows.csv", "QGeoGNN_row_to_experiment.csv",
    "QGeoGNN_paired_experiments.csv", "unique_molecules_joined.csv",
    "ecfp4_unique_molecules_joined_packed.npz",
]


def read_csv(filename, **kwargs):
    return pd.read_csv(INPUT / filename, encoding="utf-8-sig", low_memory=False, **kwargs)


def save(df, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in cast")
        df.to_csv(OUTPUT / name, index=False, encoding="utf-8-sig")
    LOG.info("%s: %s rows", name, len(df))


def truth(s):
    """Read CSV bools reliably, including pandas object dtype."""
    return s.astype("string").str.strip().str.lower().isin({"true", "1", "yes", "t"})


def blank(s):
    return s.astype("string").str.strip().replace("", pd.NA).isna()


def numeric(s):
    return pd.to_numeric(s, errors="coerce")


def safe_column(df, name, default=pd.NA):
    return df[name] if name in df else pd.Series(default, index=df.index)


def record_integrity(df):
    """Check target independently of the existing source-derived column."""
    a, b = numeric(df["RT1"]), numeric(df["RT2"])
    valid = a.gt(0) & b.gt(0) & np.isfinite(a) & np.isfinite(b)
    d = (a-b).abs() / (a+b).where(valid)
    resolved = d.gt(RESOLVED_THRESHOLD)
    raw_label = safe_column(df, "resolved_heuristic").astype("string").str.lower()
    label_exists = raw_label.isin(["true", "false", "1", "0"])
    existing_true = raw_label.isin(["true", "1"])
    disagreements = valid & label_exists & resolved.ne(existing_true)
    if disagreements.any():
        raise ValueError(f"{disagreements.sum()} labels disagree with recomputed RT difference")
    return valid, d, resolved


def exact_key(df, cols, decimals=ROUND_FOR_EXACT_OBSERVATION):
    """Hash only completely observed exact experiment attributes; missing keys
    get unique sentinels, never silently treating missing values as equal.
    """
    key = pd.DataFrame(index=df.index)
    for c in cols:
        s = safe_column(df, c)
        if c in {"modifier_pct", "flow_rate", "RT_min", "RT_max", "RT", "IPA_pct", "ml_A_singleton_RT"}:
            key[c] = numeric(s).round(decimals).astype("string")
        else:
            key[c] = s.astype("string").str.strip()
    bad = key.isna().any(axis=1)
    hashes = pd.util.hash_pandas_object(key.fillna("<missing>"), index=False)
    # Give rows with any missing key a unique token. Do not merge them.
    hashes = hashes.astype("string")
    hashes.loc[bad] = [f"missing:{i}" for i in key.index[bad]]
    return hashes


def detect_crossdb_duplicates_without_doi(qgeo, chirsep):
    """Identify QGeo candidate same-method/same-RT duplicates not linked by DOI.

    Comparison is restricted to matching connectivity, CSP, and eluent family;
    tolerance checks then follow the original join. This is a screening rule,
    not proof that two independent labs did not reproduce the same RT values.
    """
    cols = ["combined_record_uid", "source_provenance", "DOI_normalized", "SMILES_no_stereo",
            "CSP_core", "Eluent_family", "modifier_pct", "flow_rate", "RT_min", "RT_max"]
    qq = qgeo.reindex(columns=cols).copy()
    cc = chirsep.reindex(columns=cols).copy()
    cc.rename(columns={c: c+"_c" for c in ["combined_record_uid", "DOI_normalized",
               "modifier_pct", "flow_rate", "RT_min", "RT_max"]}, inplace=True)
    joincols = ["SMILES_no_stereo", "CSP_core", "Eluent_family"]
    # Require every categorical key; do not match absent composition identities.
    qq = qq.dropna(subset=joincols)
    cc = cc.dropna(subset=joincols)
    merged = qq.merge(cc, on=joincols, how="inner")
    if merged.empty:
        empty = pd.DataFrame(columns=["qgeo_combined_record_uid", "chirsep_combined_record_uid",
                                      "QGeo_DOI", "ChirSep_DOI", "RT_min_delta", "RT_max_delta"])
        save(empty, "ml_A_possible_crossdb_duplicates_without_doi.csv")
        return set()
    modifier_ok = (numeric(merged["modifier_pct"]) - numeric(merged["modifier_pct_c"])).abs().le(MODIFIER_TOL_PCT)
    # Pure hexane/hexane measurements may have non-applicable modifier_pct.
    pure_hexane = merged["Eluent_family"].eq("hexane")
    modifier_ok = modifier_ok | pure_hexane
    flow_ok = (numeric(merged["flow_rate"]) - numeric(merged["flow_rate_c"])).abs().le(FLOW_TOL)
    rlo = (numeric(merged["RT_min"]) - numeric(merged["RT_min_c"])).abs()
    rhi = (numeric(merged["RT_max"]) - numeric(merged["RT_max_c"])).abs()
    lo_tol = np.maximum(RT_TOL_ABS, RT_TOL_REL * merged[["RT_min", "RT_min_c"]].max(axis=1))
    hi_tol = np.maximum(RT_TOL_ABS, RT_TOL_REL * merged[["RT_max", "RT_max_c"]].max(axis=1))
    rt_ok = rlo.le(lo_tol) & rhi.le(hi_tol)
    matches = merged.loc[modifier_ok & flow_ok & rt_ok].copy()
    matches["RT_min_delta"] = rlo.loc[matches.index]
    matches["RT_max_delta"] = rhi.loc[matches.index]
    matches = matches.rename(columns={
        "combined_record_uid": "qgeo_combined_record_uid",
        "combined_record_uid_c": "chirsep_combined_record_uid",
        "DOI_normalized": "QGeo_DOI", "DOI_normalized_c": "ChirSep_DOI"})
    keep = ["qgeo_combined_record_uid", "chirsep_combined_record_uid",
            "QGeo_DOI", "ChirSep_DOI", "SMILES_no_stereo", "CSP_core",
            "Eluent_family", "modifier_pct", "flow_rate", "RT_min", "RT_max",
            "RT_min_delta", "RT_max_delta"]
    save(matches.reindex(columns=keep), "ml_A_possible_crossdb_duplicates_without_doi.csv")
    return set(matches["qgeo_combined_record_uid"].dropna())


def create_split_components(df):
    """Connected components of molecular connectivity and DOI nodes.

    A train/test partition by this ID prevents a DOI or connectivity from
    appearing on both sides. May make large components; assess size before use.
    """
    n = len(df)
    par = list(range(n))
    size = [1] * n
    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    def union(i, j):
        x, y = find(i), find(j)
        if x == y:
            return
        if size[x] < size[y]:
            x, y = y, x
        par[y] = x
        size[x] += size[y]
    for name in ("SMILES_no_stereo", "DOI_normalized"):
        seen = {}
        for i, value in enumerate(df[name].astype("string")):
            if pd.isna(value):
                continue
            if value in seen:
                union(i, seen[value])
            else:
                seen[value] = i
    roots = [find(i) for i in range(n)]
    coded, _ = pd.factorize(np.asarray(roots, dtype=np.int64), sort=False)
    return pd.Series([f"LKG{i+1:07d}" for i in coded], index=df.index)


def build_experiments(combined, increments, molecule_index, rows, mapping, paired):
    assert combined["combined_record_uid"].is_unique
    inc = increments[["QGeo_experiment_uid", "incremental_category", "QGeo_group_status"]].copy()
    inc = inc.drop_duplicates("QGeo_experiment_uid")
    if inc["QGeo_experiment_uid"].duplicated().any():
        raise ValueError("Multiple QGeo incremental categories per experiment")
    d = combined.merge(inc, left_on="qgeo_experiment_uid", right_on="QGeo_experiment_uid",
                       how="left", validate="many_to_one", suffixes=("", "_incremental"))
    if len(d) != len(combined):
        raise AssertionError("Lost rows while joining QGeo audit categories")
    d = d.merge(molecule_index[["SMILES_no_stereo", "molecule_id_joined"]],
                on="SMILES_no_stereo", how="left", validate="many_to_one")
    valid, diff, resolved = record_integrity(d)
    d["ml_valid_rt_pair_recomputed"] = valid
    d["ml_normalized_ret_diff_recomputed"] = diff
    d["ml_label"] = pd.Series(pd.NA, index=d.index, dtype="Int64")
    d.loc[valid, "ml_label"] = resolved.loc[valid].astype(int)
    prov = d["source_provenance"].astype("string")
    ch = d.loc[prov.isin(["ChirSepDB", "Both"]) & valid].copy()
    q = d.loc[prov.eq("QGeoGNN") & valid].copy()
    new_categories = {
        "new_molecular_connectivity",
        "shared_connectivity_without_same_DOI_CSP_candidate",
        "same_DOI_structure_CSP_different_eluent_or_flow",
    }
    qnew = q.loc[q["incremental_category"].isin(new_categories)].copy()
    possible_nodoi = detect_crossdb_duplicates_without_doi(qnew, ch)
    # Distinct QGeo source experiments can encode the same published assay;
    # retain one only when all method, identity and RT keys are present and equal.
    dup_cols = ["DOI_normalized", "SMILES_no_stereo", "CSP_core", "Eluent_family",
                "modifier_pct", "flow_rate", "RT_min", "RT_max"]
    qnew["within_qgeo_exact_key"] = exact_key(qnew, dup_cols)
    qnew["potential_QGeo_same_measurement_repeat"] = qnew["within_qgeo_exact_key"].duplicated(keep=False)
    qnew["keep_one_QGeo_exact_measurement"] = ~qnew["within_qgeo_exact_key"].duplicated(keep="first")
    save(qnew.loc[qnew["potential_QGeo_same_measurement_repeat"],
                  ["combined_record_uid", "qgeo_experiment_uid", "DOI_normalized",
                   "within_qgeo_exact_key", "SMILES_no_stereo", "RT_min", "RT_max"]],
         "ml_A_QGeo_within_source_exact_repeats.csv")
    # A mandatory part of model-ready status is defined label + canonical
    # molecular identity + CSP and eluent identity. Do not impute missing inputs.
    minimal_ok = d["SMILES_no_stereo"].notna() & d["CSP_core"].notna() & d["Eluent_family"].notna()
    if not MINIMAL_CSP_AND_ELUENT_REQUIRED:
        minimal_ok = d["SMILES_no_stereo"].notna()
    d["ml_A_eligible"] = False
    d["ml_A_reason"] = "excluded_not_selected_QGeo_category"
    d.loc[prov.isin(["ChirSepDB", "Both"]), "ml_A_reason"] = "chirsep_record"
    d.loc[prov.eq("QGeoGNN"), "ml_A_reason"] = ("qgeo_" + d.loc[prov.eq("QGeoGNN"),
                                "incremental_category"].fillna("uncategorized").astype(str))
    d.loc[~valid, "ml_A_reason"] = "no_valid_two_peak_retention_pair"
    d.loc[valid & ~minimal_ok, "ml_A_reason"] = "missing_essential_molecule_CSP_or_eluent"
    eligible_ch = prov.isin(["ChirSepDB", "Both"]) & valid & minimal_ok
    eligible_q = prov.eq("QGeoGNN") & valid & minimal_ok & d["incremental_category"].isin(new_categories)
    d.loc[eligible_ch | eligible_q, "ml_A_eligible"] = True
    keep_q = set(qnew.loc[qnew["keep_one_QGeo_exact_measurement"], "combined_record_uid"])
    q_repeat = eligible_q & ~d["combined_record_uid"].isin(keep_q)
    d.loc[q_repeat, "ml_A_eligible"] = False
    d.loc[q_repeat, "ml_A_reason"] = "quarantine_QGeo_duplicate_measurement"
    if QUARANTINE_NO_DOI_EXACT_MATCHES:
        nodoi = eligible_q & d["combined_record_uid"].isin(possible_nodoi)
        d.loc[nodoi, "ml_A_eligible"] = False
        d.loc[nodoi, "ml_A_reason"] = "quarantine_possible_crossdb_duplicate_without_DOI"
    d["ml_A_eligible"] = d["ml_A_eligible"].astype(bool)
    # Save the chemically unrestricted, duplicate-filtered two-RT selection;
    # this is also useful for regression on the largest OBSERVED RT.
    d["ml_A_pair_quality_eligible"] = d["ml_A_eligible"].copy()
    if EXCLUDE_POTENTIALLY_ACHIRAL_FROM_BINARY:
        suspect = truth(safe_column(d, "achiral_candidate_flag")) & d["ml_A_eligible"]
        d.loc[suspect, "ml_A_eligible"] = False
        d.loc[suspect, "ml_A_reason"] = "no_detected_chiral_element_binary_only"
    d.loc[d["ml_A_eligible"], "ml_A_reason"] = "included"
    d["ml_A_label"] = d["ml_label"]
    d["ml_A_complete_numeric_method"] = (
        numeric(d["flow_rate"]).gt(0) & numeric(d["modifier_pct"]).between(0, 100))
    d["ml_A_has_QGeo_isomer_data"] = d["qgeo_experiment_uid"].notna()
    save(d[["combined_record_uid", "source_provenance", "chirsep_record_id", "qgeo_experiment_uid",
            "incremental_category", "ml_A_eligible", "ml_A_reason", "ml_valid_rt_pair_recomputed",
            "ml_A_complete_numeric_method", "ml_A_has_QGeo_isomer_data"]],
         "ml_A_all_records_selection_audit.csv")
    selected = d.loc[d["ml_A_eligible"]].copy().reset_index(drop=True)
    selected["split_group_connectivity"] = selected["SMILES_no_stereo"]
    selected["split_group_DOI"] = selected["DOI_normalized"].astype("string")
    selected["split_group_connected_DOI_and_connectivity"] = create_split_components(selected)
    if selected["ml_A_label"].isna().any():
        raise AssertionError("Target missing in selected experiment table")
    selected["resolved_heuristic"] = selected["ml_A_label"].astype(int)
    save(selected, "ml_A_resolved_heuristic_experiments.csv")
    save(d.loc[~d["ml_A_eligible"]].reindex(columns=[
        "combined_record_uid", "source_provenance", "qgeo_experiment_uid", "incremental_category",
        "ml_A_reason", "DOI_normalized", "SMILES_no_stereo", "CSP_core", "Eluent_family",
        "RT1", "RT2", "ml_label"]), "ml_A_excluded_or_quarantined.csv")
    # Explicitly remove all source labels, RT-derived features, DOI and IDs
    # from ML feature matrix (except sample UID for alignment).
    descriptor_cols = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds",
                       "Rings", "AromaticRings", "FractionCSP3", "HeavyAtoms", "FormalCharge",
                       "n_potential_tetra_centers", "n_candidate_biaryl_atrop_axes"]
    feature_cols = ["combined_record_uid", "SMILES_no_stereo", "CSP_core", "CSP_backbone",
                    "CSP_selector", "CSP_attachment", "Eluent_family", "Eluent_class",
                    "modifier_pct", "flow_rate"] + descriptor_cols
    features = selected.reindex(columns=feature_cols).copy()
    save(features, "ml_A_features_no_target_leakage.csv")
    # Optional complete-case model input; for the primary dataset, missing
    # modifier/flow must be handled by a train-only imputer/indicator instead
    # of filtering every nonstandard mobile phase from the training set.
    complete = selected.loc[selected["ml_A_complete_numeric_method"]].copy()
    save(complete, "ml_A_complete_case_experiments.csv")
    save(complete.reindex(columns=feature_cols), "ml_A_complete_case_features.csv")
    save(selected[["combined_record_uid", "resolved_heuristic", "source_provenance",
                   "split_group_connectivity", "split_group_DOI",
                   "split_group_connected_DOI_and_connectivity"]], "ml_A_labels_and_split_groups.csv")
    if selected["molecule_id_joined"].isna().any():
        raise AssertionError("Missing molecular inventory linkage in A")
    # The original joined NPZ may contain object-dtype string arrays and thus
    # cannot be opened with allow_pickle=False. We read ONLY its numeric
    # packed_bits matrix. The inventory CSV was written in exactly the same
    # order by qgeo_explore_atrop_v2.py: validate that order with RDKit anchors.
    inventory = read_csv("unique_molecules_joined.csv", usecols=["molecule_id_joined", "SMILES_no_stereo"])
    with np.load(INPUT / "ecfp4_unique_molecules_joined_packed.npz", allow_pickle=False) as fp:
        packed = fp["packed_bits"]
        if int(fp["n_bits"]) != 2048 or int(fp["radius"]) != 2 or bool(fp["include_chirality"]):
            raise ValueError("Unexpected original ECFP4 fingerprint settings")
        if len(inventory) != len(packed):
            raise ValueError("Molecule inventory and fingerprint length mismatch")
        if inventory["molecule_id_joined"].duplicated().any():
            raise ValueError("Duplicate molecule_id in source inventory")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
        for ix in sorted({0, len(inventory)//2, len(inventory)-1}):
            smi = inventory.iloc[ix]["SMILES_no_stereo"]
            mol = Chem.MolFromSmiles(smi)
            vec = np.zeros(2048, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), vec)
            if not np.array_equal(np.packbits(vec), packed[ix]):
                raise ValueError(f"Fingerprint/inventory ordering mismatch at row {ix}")
        mp = dict(zip(inventory["molecule_id_joined"].astype(str), range(len(inventory))))
    fp_link = selected[["combined_record_uid", "molecule_id_joined", "SMILES_no_stereo"]].copy()
    fp_link["fingerprint_row_index_0based"] = fp_link["molecule_id_joined"].map(mp)
    if fp_link["fingerprint_row_index_0based"].isna().any():
        raise ValueError("Some selected molecules cannot be mapped to existing ECFP NPZ")
    save(fp_link, "ml_A_fingerprint_lookup.csv")
    by_source = selected.groupby("source_provenance", dropna=False).agg(
        n=("combined_record_uid", "size"), positive_labels=("resolved_heuristic", "sum"),
        unique_connectivities=("SMILES_no_stereo", "nunique"),
        unique_DOIs=("DOI_normalized", "nunique")).reset_index()
    by_source["positive_fraction"] = by_source["positive_labels"] / by_source["n"]
    save(by_source, "ml_A_summary_by_provenance.csv")
    retention = build_retention_view(d, rows, mapping, paired, mp, feature_cols)
    return selected, d, retention




def collect_qgeo_singleton_rt(rows, mapping, paired):
    """Recover single retention times from ORIGINAL QGeo isomer rows.

    The combined experiment table deliberately has RT1/RT2 = NA for singletons.
    Therefore never recover singleton RT from combined RT1/RT2 or parse the
    optional JSON source fields; instead use audited row-to-group mapping.
    """
    if mapping["QGeo_row_uid"].duplicated().any():
        raise ValueError("QGeo row-to-experiment mapping is not one-to-one")
    raw = mapping[["QGeo_row_uid", "QGeo_experiment_uid"]].merge(
        rows[["QGeo_row_uid", "RT"]], on="QGeo_row_uid", how="left",
        validate="one_to_one")
    if raw["RT"].isna().all():
        LOG.warning("All raw QGeo retention times are missing")
    raw["single_positive_RT"] = numeric(raw["RT"]).where(
        numeric(raw["RT"]).gt(0) & np.isfinite(numeric(raw["RT"])))
    stats = raw.groupby("QGeo_experiment_uid", dropna=False).agg(
        n_original_rows=("QGeo_row_uid", "size"),
        n_valid_positive_RT=("single_positive_RT", "count"),
        single_positive_RT=("single_positive_RT", "max"),
        source_QGeo_row_uid=("QGeo_row_uid", "first"),
    ).reset_index()
    statuses = paired[["QGeo_experiment_uid", "QGeo_group_status"]].drop_duplicates()
    if statuses["QGeo_experiment_uid"].duplicated().any():
        raise ValueError("Multiple conflicting QGeo group statuses")
    stats = stats.merge(statuses, on="QGeo_experiment_uid", how="left", validate="one_to_one")
    stats["usable_singleton"] = (
        stats["QGeo_group_status"].eq("singleton_no_pair")
        & stats["n_original_rows"].eq(1)
        & stats["n_valid_positive_RT"].eq(1))
    return stats


def screen_singleton_chirsep_partial_matches(singletons, chirsep):
    """Audit potential singleton vs. an already reported ChirSep peak.

    Shared connectivity + CSP + mobile phase and flow AND one matching RT is
    suspicious, but is NOT proof of duplicated experiments (missing metadata).
    """
    keys = ["SMILES_no_stereo", "CSP_core", "Eluent_family"]
    a = singletons[["combined_record_uid", "DOI_normalized", "ml_A_singleton_RT",
                    "modifier_pct", "flow_rate"] + keys].dropna(subset=keys)
    b = chirsep[["combined_record_uid", "DOI_normalized", "RT_min", "RT_max",
                  "modifier_pct", "flow_rate"] + keys].dropna(subset=keys)
    b = b.rename(columns={c: c + "_chirsep" for c in
                          ["combined_record_uid", "DOI_normalized", "RT_min", "RT_max",
                           "modifier_pct", "flow_rate"]})
    c = a.merge(b, on=keys, how="inner")
    if len(c):
        comp = (numeric(c["modifier_pct"]) - numeric(c["modifier_pct_chirsep"])).abs()
        comp_ok = comp.le(MODIFIER_TOL_PCT) | c["Eluent_family"].eq("hexane")
        flow_ok = (numeric(c["flow_rate"]) - numeric(c["flow_rate_chirsep"])).abs().le(FLOW_TOL)
        rt = numeric(c["ml_A_singleton_RT"])
        r1, r2 = numeric(c["RT_min_chirsep"]), numeric(c["RT_max_chirsep"])
        match1 = (rt - r1).abs().le(np.maximum(RT_TOL_ABS, RT_TOL_REL * np.maximum(rt, r1)))
        match2 = (rt - r2).abs().le(np.maximum(RT_TOL_ABS, RT_TOL_REL * np.maximum(rt, r2)))
        c = c.loc[comp_ok & flow_ok & (match1 | match2)].copy()
    report_cols = ["combined_record_uid", "combined_record_uid_chirsep", "DOI_normalized",
                   "DOI_normalized_chirsep", "SMILES_no_stereo", "CSP_core", "Eluent_family",
                   "ml_A_singleton_RT", "RT_min_chirsep", "RT_max_chirsep"]
    save(c.reindex(columns=report_cols), "ml_A_singleton_possible_partial_crossdb_matches.csv")
    return set(c["combined_record_uid"].dropna()) if len(c) else set()


def build_retention_view(d, rows, mapping, paired, fp_index, feature_cols):
    """Regression-ready A view: vetted pairs + new positive-RT QGeo singletons.

    The RT target is the MAXIMUM OBSERVED RT; for a singleton this is its only
    measured RT, *not* a claim it is the later-eluting of two stereoisomers.
    """
    prov = d["source_provenance"].astype("string")
    pairing = d.loc[d["ml_A_pair_quality_eligible"]].copy()
    group_stats = collect_qgeo_singleton_rt(rows, mapping, paired)
    singleton_map = group_stats.set_index("QGeo_experiment_uid")
    new_categories = {
        "new_molecular_connectivity",
        "shared_connectivity_without_same_DOI_CSP_candidate",
        "same_DOI_structure_CSP_different_eluent_or_flow",
    }
    # Retain an audit of ALL QGeo singletons with valid RT, even those that
    # may duplicate a ChirSep method. The strict regression view uses the
    # safer incremental categories only. Users can inspect the full inventory.
    all_singletons = d.loc[prov.eq("QGeoGNN") &
        d["qgeo_experiment_uid"].map(singleton_map["usable_singleton"]).fillna(False).astype(bool)].copy()
    all_singletons["ml_A_singleton_RT"] = all_singletons["qgeo_experiment_uid"].map(
        singleton_map["single_positive_RT"])
    all_singletons["ml_A_source_QGeo_row_uid"] = all_singletons["qgeo_experiment_uid"].map(
        singleton_map["source_QGeo_row_uid"])
    minimal = all_singletons["SMILES_no_stereo"].notna()
    if MINIMAL_CSP_AND_ELUENT_REQUIRED:
        minimal &= all_singletons["CSP_core"].notna() & all_singletons["Eluent_family"].notna()
    candidate = all_singletons.loc[
        minimal & all_singletons["incremental_category"].isin(new_categories)
        & numeric(all_singletons["ml_A_singleton_RT"]).gt(0)].copy()
    candidate["ml_A_singleton_exact_key"] = exact_key(candidate,
        ["DOI_normalized", "SMILES_no_stereo", "CSP_core", "Eluent_family",
         "modifier_pct", "flow_rate", "ml_A_singleton_RT"])
    candidate["singleton_exact_repeat"] = candidate["ml_A_singleton_exact_key"].duplicated(keep=False)
    save(candidate.loc[candidate["singleton_exact_repeat"],
         ["combined_record_uid", "qgeo_experiment_uid", "DOI_normalized", "ml_A_singleton_RT",
          "ml_A_singleton_exact_key"]], "ml_A_singleton_within_QGeo_duplicates.csv")
    exact_repeat_removed_uids = set(candidate.loc[
        candidate["ml_A_singleton_exact_key"].duplicated(keep="first"), "combined_record_uid"])
    candidate = candidate.loc[~candidate["ml_A_singleton_exact_key"].duplicated(keep="first")].copy()
    maybe_partial = screen_singleton_chirsep_partial_matches(
        candidate, d.loc[prov.isin(["ChirSepDB", "Both"])])
    candidate["ml_A_partial_crossdb_duplicate_suspected"] = candidate["combined_record_uid"].isin(maybe_partial)
    if QUARANTINE_SINGLETON_PARTIAL_CROSSDB_MATCH:
        candidate = candidate.loc[~candidate["ml_A_partial_crossdb_duplicate_suspected"]].copy()
    pairing["ml_A_n_observed_RT"] = 2
    pairing["ml_A_RT_observed_min"] = numeric(pairing["RT_min"])
    pairing["ml_A_RT_observed_max"] = numeric(pairing["RT_max"])
    pairing["ml_A_retention_record_type"] = "two_peak_measurement"
    candidate["ml_A_n_observed_RT"] = 1
    candidate["ml_A_RT_observed_min"] = numeric(candidate["ml_A_singleton_RT"])
    candidate["ml_A_RT_observed_max"] = numeric(candidate["ml_A_singleton_RT"])
    candidate["ml_A_retention_record_type"] = "QGeo_singleton"
    retention = pd.concat([pairing, candidate], ignore_index=True, sort=False)
    retention["ml_A_log_RT_observed_max"] = np.log(numeric(retention["ml_A_RT_observed_max"]))
    if retention["ml_A_RT_observed_max"].isna().any() or retention["ml_A_RT_observed_max"].le(0).any():
        raise ValueError("Invalid RT target in retention dataset")
    if retention["combined_record_uid"].duplicated().any():
        raise AssertionError("Duplicate record in regression A dataset")
    # Enantioseparation requires a chiral structure. The structural screen
    # is conservative and can miss non-biaryl axial/helical stereogenicity.
    suspect = truth(safe_column(retention, "achiral_candidate_flag"))
    is_pair = retention["ml_A_n_observed_RT"].eq(2)
    retention["ml_A_binary_label_available"] = (
        is_pair & (~suspect if EXCLUDE_POTENTIALLY_ACHIRAL_FROM_BINARY else True))
    retention["resolved_heuristic"] = pd.Series(pd.NA, index=retention.index, dtype="Int64")
    good = retention["ml_A_binary_label_available"]
    retention.loc[good, "resolved_heuristic"] = numeric(retention.loc[good, "ml_label"]).astype("Int64")
    # The original exact-match quality filters decide which QGeo pairs survive.
    # Split IDs cover the inclusive RT view, including singleton compounds.
    retention["split_group_connectivity"] = retention["SMILES_no_stereo"]
    retention["split_group_DOI"] = retention["DOI_normalized"].astype("string")
    retention["split_group_connected_DOI_and_connectivity"] = create_split_components(retention)
    if retention["molecule_id_joined"].isna().any():
        raise AssertionError("A retention record missing molecular inventory ID")
    retention["ml_A_complete_numeric_method"] = (
        numeric(retention["flow_rate"]).gt(0) & numeric(retention["modifier_pct"]).between(0, 100))
    save(retention, "ml_A_retention_experiments.csv")
    save(retention.reindex(columns=feature_cols), "ml_A_retention_features_no_target_leakage.csv")
    keep = ["combined_record_uid", "ml_A_RT_observed_max", "ml_A_log_RT_observed_max",
            "ml_A_RT_observed_min", "ml_A_n_observed_RT", "ml_A_retention_record_type",
            "resolved_heuristic", "ml_A_binary_label_available", "achiral_candidate_flag",
            "source_provenance", "split_group_connectivity", "split_group_DOI",
            "split_group_connected_DOI_and_connectivity"]
    save(retention.reindex(columns=keep), "ml_A_retention_labels_and_split_groups.csv")
    rt_complete = retention.loc[retention["ml_A_complete_numeric_method"]]
    save(rt_complete, "ml_A_retention_complete_case_experiments.csv")
    save(rt_complete.reindex(columns=feature_cols), "ml_A_retention_complete_case_features.csv")
    fp = retention[["combined_record_uid", "molecule_id_joined", "SMILES_no_stereo"]].copy()
    fp["fingerprint_row_index_0based"] = fp["molecule_id_joined"].map(fp_index)
    if fp["fingerprint_row_index_0based"].isna().any():
        raise AssertionError("A retention fingerprint index missing")
    save(fp, "ml_A_retention_fingerprint_lookup.csv")
    kept_uids = set(retention["combined_record_uid"])
    d["ml_A_retention_eligible"] = d["combined_record_uid"].isin(kept_uids)
    d["ml_A_retention_reason"] = d["ml_A_reason"].astype(str)
    d.loc[d["ml_A_pair_quality_eligible"], "ml_A_retention_reason"] = "included_two_RT"
    valid_singleton_uids = set(all_singletons["combined_record_uid"])
    d.loc[d["combined_record_uid"].isin(valid_singleton_uids),
          "ml_A_retention_reason"] = "quarantine_QGeo_singleton_not_proven_independent"
    d.loc[d["combined_record_uid"].isin(valid_singleton_uids) &
          d["incremental_category"].isin(new_categories) &
          (d["SMILES_no_stereo"].isna() | d["CSP_core"].isna() |
           d["Eluent_family"].isna()),
          "ml_A_retention_reason"] = "quarantine_QGeo_singleton_missing_essential_features"
    d.loc[d["combined_record_uid"].isin(exact_repeat_removed_uids),
          "ml_A_retention_reason"] = "quarantine_QGeo_singleton_exact_repeat"
    if QUARANTINE_SINGLETON_PARTIAL_CROSSDB_MATCH:
        d.loc[d["combined_record_uid"].isin(maybe_partial),
              "ml_A_retention_reason"] = "quarantine_QGeo_singleton_possible_partial_crossdb_repeat"
    d.loc[d["combined_record_uid"].isin(candidate["combined_record_uid"]),
          "ml_A_retention_reason"] = "included_QGeo_singleton"
    all_singletons["ml_A_retention_eligible"] = all_singletons["combined_record_uid"].isin(kept_uids)
    all_singletons["ml_A_retention_reason"] = all_singletons["combined_record_uid"].map(
        d.set_index("combined_record_uid")["ml_A_retention_reason"])
    save(all_singletons[["combined_record_uid", "qgeo_experiment_uid", "ml_A_source_QGeo_row_uid",
         "DOI_normalized", "SMILES_no_stereo", "CSP_core", "Eluent_family", "modifier_pct",
         "flow_rate", "ml_A_singleton_RT", "incremental_category", "ml_A_retention_eligible",
         "ml_A_retention_reason"]], "ml_A_QGeo_all_valid_singletons_inventory.csv")
    not_included = d.loc[~d["ml_A_retention_eligible"]].copy()
    save(d[["combined_record_uid", "source_provenance", "qgeo_experiment_uid",
            "incremental_category", "ml_A_retention_eligible", "ml_A_retention_reason",
            "ml_A_eligible", "ml_A_reason"]], "ml_A_retention_selection_audit.csv")
    save(not_included[["combined_record_uid", "source_provenance", "qgeo_experiment_uid",
             "incremental_category", "ml_A_retention_reason", "RT1", "RT2"]],
         "ml_A_retention_excluded_or_quarantined.csv")
    return retention


def build_isomers(rows, mapping, paired, combined):
    """One observed stereoisomer-specific RT, with method and group metadata."""
    v = rows.merge(mapping, on="QGeo_row_uid", how="left", validate="one_to_one")
    group_cols = ["QGeo_experiment_uid", "QGeo_group_status", "QGeo_stereo_relation",
                  "QGeo_n_isomer_rows", "QGeo_n_distinct_isomeric_SMILES"]
    v = v.merge(paired[group_cols].drop_duplicates("QGeo_experiment_uid"),
                on="QGeo_experiment_uid", how="left", validate="many_to_one")
    if v["QGeo_experiment_uid"].isna().any():
        raise ValueError("QGeo row lacks experiment mapping")
    labels = combined[["qgeo_experiment_uid", "source_provenance", "chirsep_record_id",
                       "combined_record_uid"]].dropna(subset=["qgeo_experiment_uid"])
    if labels["qgeo_experiment_uid"].duplicated().any():
        raise ValueError("One QGeo group maps to multiple combined rows")
    v = v.merge(labels, left_on="QGeo_experiment_uid", right_on="qgeo_experiment_uid",
                how="left", validate="many_to_one")
    rt = numeric(v["RT"])
    structural = v["SMILES_canonical"].notna() & v["SMILES_no_stereo"].notna()
    method = v["CSP_core"].notna() & v["Eluent_family"].notna()
    # An E/Z slash is "explicit stereo" but NOT molecular chirality.
    # Strict B retains a specified tetrahedral center or RDKit-annotated axis;
    # a graph-screened candidate atropisomer axis is not a handedness label.
    explicit_stereo = truth(v["SMILES_has_explicit_stereo"])
    specified_chiral_element = (numeric(v["n_assigned_tetra_centers"]).fillna(0).gt(0)
                                | numeric(v["n_rdkit_annotated_atrop_axes"]).fillna(0).gt(0))
    v["ml_B_rt_valid"] = rt.gt(0) & np.isfinite(rt)
    v["ml_B_eligible"] = v["ml_B_rt_valid"] & structural & method & explicit_stereo & specified_chiral_element
    v["ml_B_selection_reason"] = "included"
    v.loc[~specified_chiral_element, "ml_B_selection_reason"] = "no_assigned_chiral_element_EZ_alone_not_enough"
    v.loc[~explicit_stereo, "ml_B_selection_reason"] = "no_explicit_stereochemistry_in_SMILES"
    v.loc[~method, "ml_B_selection_reason"] = "unmapped_CSP_or_eluent"
    v.loc[~structural, "ml_B_selection_reason"] = "invalid_SMILES"
    v.loc[~v["ml_B_rt_valid"], "ml_B_selection_reason"] = "invalid_or_missing_single_RT"
    v["pair_is_complete"] = v["QGeo_group_status"].eq("paired_two_retention_times")
    v["pair_has_two_distinct_stereo_SMILES"] = numeric(v["QGeo_n_distinct_isomeric_SMILES"]).ge(2)
    # Exact publication + isomeric molecular representation + method + RT:
    # QGeo can repeat the same source observation across its group IDs.
    keycols = ["DOI_normalized", "SMILES_canonical", "CSP_core", "Eluent_family",
               "modifier_pct", "flow_rate", "RT"]
    viable = v.loc[v["ml_B_eligible"]].copy()
    viable["ml_B_exact_observation_key"] = exact_key(viable, keycols)
    viable["repeated_identical_isomer_observation"] = viable["ml_B_exact_observation_key"].duplicated(keep=False)
    # An exact isomer observation is retained once; other sources/group IDs are
    # reported separately, without asserting replicate independence.
    repeated = viable["repeated_identical_isomer_observation"]
    save(viable.loc[repeated, ["QGeo_row_uid", "QGeo_experiment_uid", "ml_B_exact_observation_key",
                               "DOI_normalized", "SMILES_canonical", "RT"]],
         "ml_B_repeated_raw_observations.csv")
    counts = viable.groupby("ml_B_exact_observation_key").agg(
        n_input_observations=("QGeo_row_uid", "size"),
        original_QGeo_row_UIDs=("QGeo_row_uid", lambda s: json.dumps(s.tolist())),
        original_QGeo_experiment_UIDs=("QGeo_experiment_uid", lambda s: json.dumps(s.tolist())),
    ).reset_index()
    viable = viable.drop_duplicates("ml_B_exact_observation_key", keep="first").merge(
        counts, on="ml_B_exact_observation_key", validate="one_to_one")
    viable = viable.reset_index(drop=True)
    # RT is the B target; do not encode absolute configuration as established
    # when QGeo only supplies an SMILES string (especially for axial chirality).
    viable["retention_time_target_min"] = numeric(viable["RT"])
    viable["stereo_pair_annotation"] = viable["QGeo_stereo_relation"]
    viable["split_group_connectivity"] = viable["SMILES_no_stereo"]
    save(viable, "ml_B_stereoisomer_retention.csv")
    save(v.loc[~v["ml_B_eligible"], ["QGeo_row_uid", "QGeo_experiment_uid",
              "ml_B_selection_reason", "SMILES", "RT", "CSP_core", "DOI_normalized"]],
         "ml_B_excluded_or_quarantined.csv")
    cols = ["QGeo_row_uid", "SMILES_canonical", "SMILES_no_stereo", "CSP_core",
            "CSP_backbone", "CSP_selector", "CSP_attachment", "Eluent_family", "Eluent_class",
            "modifier_pct", "flow_rate", "n_potential_tetra_centers", "n_candidate_biaryl_atrop_axes",
            "MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings", "AromaticRings", "FractionCSP3"]
    save(viable.reindex(columns=cols), "ml_B_features_no_target_leakage.csv")
    save(viable[["QGeo_row_uid", "retention_time_target_min", "split_group_connectivity",
                  "DOI_normalized", "source_provenance"]], "ml_B_labels_and_split_groups.csv")
    # Critical difference from A: fingerprints must encode atom chirality when
    # predicting isomer-specific retention. RDKit ECFP does not fully encode
    # missing/unannotated atropisomeric handedness.
    uniq = viable["SMILES_canonical"].drop_duplicates().reset_index(drop=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    packed = np.empty((len(uniq), 256), dtype=np.uint8)
    for i, smiles in enumerate(uniq):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Unexpected invalid canonical SMILES: {smiles}")
        vec = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), vec)
        packed[i] = np.packbits(vec)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUTPUT / "ml_B_chirality_aware_ecfp4_packed.npz",
                        SMILES_canonical=uniq.to_numpy(dtype=str), packed_bits=packed,
                        n_bits=np.int64(2048), radius=np.int64(2), include_chirality=np.bool_(True))
    mapping_smi = {s: i for i, s in enumerate(uniq)}
    link = viable[["QGeo_row_uid", "SMILES_canonical"]].copy()
    link["fingerprint_row_index_0based"] = link["SMILES_canonical"].map(mapping_smi)
    save(link, "ml_B_fingerprint_lookup.csv")
    return viable, v


def report(all_exp, exp, ret, all_iso, iso):
    counts = Counter(all_exp["ml_A_reason"].astype(str))
    source = exp["source_provenance"].value_counts().to_dict()
    src_rows = all_iso["ml_B_selection_reason"].value_counts().to_dict()
    components = exp["split_group_connected_DOI_and_connectivity"].value_counts()
    out = {
        "A_raw_combined_experiments": int(len(all_exp)),
        "A_selected_training_records": int(len(exp)),
        "A_retention_selected_records": int(len(ret)),
        "A_retention_singletons": int(ret["ml_A_retention_record_type"].eq("QGeo_singleton").sum()),
        "A_retention_flagged_no_chirality_RT_pairs": int((ret["ml_A_n_observed_RT"].eq(2) & truth(ret["achiral_candidate_flag"])).sum()),
        "A_retention_records_without_binary_label": int(ret["resolved_heuristic"].isna().sum()),
        "A_selected_by_provenance": {k:int(v) for k,v in source.items()},
        "A_positive_labels": int(exp["resolved_heuristic"].sum()),
        "A_negative_labels": int(len(exp) - exp["resolved_heuristic"].sum()),
        "A_unique_connectivities": int(exp["SMILES_no_stereo"].nunique()),
        "A_reasons_all_records": {k:int(v) for k,v in counts.items()},
        "A_complete_flow_and_modifier": int(exp["ml_A_complete_numeric_method"].sum()),
        "A_unique_connected_split_components": int(len(components)),
        "A_largest_connected_split_component": int(components.max()) if len(components) else 0,
        "B_input_QGeo_isomer_rows": int(len(all_iso)),
        "B_eligible_rows_before_deduplicating": int(all_iso["ml_B_eligible"].sum()),
        "B_deduplicated_isomer_RT_observations": int(len(iso)),
        "B_explicit_stereochemistry": int(iso["SMILES_has_explicit_stereo"].astype(str).str.lower().eq("true").sum()),
        "B_unique_isomeric_SMILES": int(iso["SMILES_canonical"].nunique()),
        "B_original_row_status": {k:int(v) for k,v in src_rows.items()},
        "target_definition": "resolved_heuristic = abs(RT2 - RT1)/(RT1 + RT2) > 0.05; not Rs",
        "crossdb_exact_match_caution": "A checks same method and RT even across different DOIs; these remain possible repeats, not proven same source experiments",
        "A_existing_fingerprint": "../ecfp4_unique_molecules_joined_packed.npz (connectivity-level, no chirality)",
        "B_fingerprint": "ml_B_chirality_aware_ecfp4_packed.npz (includeChirality=True)",
    }
    (OUTPUT / "ml_ready_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    text = ["ML-ready literature exports", "="*54,
            "Dataset A: strict binary + inclusive retention time views",
            f"  Retention view (pairs plus vetted QGeo singletons): {len(ret):,}",
            f"  QGeo singletons in RT view: {out['A_retention_singletons']:,}",
            f"  Structurally suspect pairs retained for RT: {out['A_retention_flagged_no_chirality_RT_pairs']:,}",
            f"  RT records without binary label: {out['A_retention_records_without_binary_label']:,}",
            f"  Input combined experiments: {len(all_exp):,}",
            f"  Included: {len(exp):,}",
            f"  Positive: {out['A_positive_labels']:,}; negative: {out['A_negative_labels']:,}",
            f"  Source categories: {source}",
            f"  Complete modifier and flow: {out['A_complete_flow_and_modifier']:,}",
            f"  Connectivity/DOI leakage-safe groups: {len(components):,}, largest {out['A_largest_connected_split_component']:,}",
            "", "Excluded/quarantined reasons:"]
    text += [f"  {k}: {v:,}" for k, v in sorted(counts.items())]
    text += ["", "Dataset B: single-isomer retention time",
             f"  Input QGeo isomer rows: {len(all_iso):,}",
             f"  Eligible before exact-observation deduplication: {out['B_eligible_rows_before_deduplicating']:,}",
             f"  Unique usable isomer-RT observations: {len(iso):,}",
             f"  Unique isomeric molecular SMILES: {out['B_unique_isomeric_SMILES']:,}",
             "", "Notes:",
             "- Original harmonized inputs remain unchanged.",
             "- Matched ChirSepDB records retain namespaced QGeo labels/SMILES; labels use ChirSep RTs.",
             "- Valid, vetted QGeo singletons ARE in ml_A_retention_experiments.csv, recovered from original QGeo RT.",
             "- Strict binary exports retain only true two-peak observations with detected stereogenicity.",
             "- An RT singleton target is its sole OBSERVED RT; it is not necessarily the last-eluting peak.",
             "- Potential atropisomer axes are heuristic structural flags; not experimentally assigned stereochemistry.",
             "- The binary target is a retention-time heuristic, not conventional chromatographic resolution Rs.",
             "- Experimental conditions and RTs used for label construction are NOT included in the A/B features files.",
             "- Source and DOI are audit/splitting fields, NOT recommended predictor features.",
             "- Use group-aware splitting; choose shared-connectivity or connected DOI+connectivity components.",
             "- Shared-connectivity QGeo records without a DOI match may still be duplicates: cross-DOI screening quarantines exact method/RT matches.",
             f"- RDKit version: {rdBase.rdkitVersion}"]
    (OUTPUT / "ml_ready_summary.txt").write_text("\n".join(text)+"\n",encoding="utf-8")
    LOG.info("\n"+"\n".join(text[:13]))


def main():
    missing = [f for f in REQUIRED if not (INPUT / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs under {INPUT}: {missing}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined = read_csv("combined_experiments.csv")
    inc = read_csv("qgeo_experimental_incremental_value.csv")
    rows = read_csv("QGeoGNN_cleaned_rows.csv")
    mapping = read_csv("QGeoGNN_row_to_experiment.csv")
    paired = read_csv("QGeoGNN_paired_experiments.csv")
    mols = read_csv("unique_molecules_joined.csv", usecols=["SMILES_no_stereo","molecule_id_joined"])
    if not mols["SMILES_no_stereo"].is_unique:
        raise ValueError("Molecule lookup must have unique connectivity")
    exp, audit, ret = build_experiments(combined, inc, mols, rows, mapping, paired)
    iso, iso_audit = build_isomers(rows, mapping, paired, combined)
    report(audit, exp, ret, iso_audit, iso)

if __name__ == "__main__":
    main()
