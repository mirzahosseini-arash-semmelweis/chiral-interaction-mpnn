"""Audit, standardize and explore ChirSepDB, and compare its chemical space to FDA drugs.

Usage (after activating an environment with pandas, RDKit, numpy, matplotlib,
scikit-learn and optionally umap-learn):
    python chirsep_explore.py

Expected directory structure:
    chiralGNN/
      fda_drugs.csv                 # optional (also searched next to script)
      literature_databases/
        ChirSepDB.csv
        chirsep_explore.py

All input rows are retained. Derived columns and flags are appended; outputs
are written under literature_databases/chirsep_outputs/. No inputs are edited.
"""
from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

# ---------------------------------------------------------------------------
# User-adjustable configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
CHIRSEP_PATH = HERE / "ChirSepDB"
INPUT_PATH = CHIRSEP_PATH / "ChirSepDB.csv"
OUTPUT_DIR = CHIRSEP_PATH / "chirsep_outputs"
FDA_CANDIDATES = [CHIRSEP_PATH / "fda_drugs.csv", HERE / "fda_drugs.csv"]

# IMPORTANT: Verify from the source database documentation before interpreting
# eluent compositions. If 10 means 10% Solvent2, change to "solvent2_percent".
RATIO_MEANS = "solvent1_percent"  # or "solvent2_percent"

RESOLVED_THRESHOLD = 0.05     # heuristic only: NOT chromatographic Rs
ECFP_BITS = 2048
ECFP_RADIUS = 2              # ECFP4 = Morgan radius 2
ECFP_INCLUDE_CHIRALITY = False  # conventional ECFP4; chemical chirality stored separately
MIN_INTERACTION_N = 3
TOP_CSP = 15
TOP_ELUENT_FAMILIES = 12
MAX_NN_PER_GROUP = 4000      # deterministic sampling if larger; describe subset
RUN_UMAP = True
UMAP_MAX_PER_GROUP = 2000
RANDOM_SEED = 42

REQ = ["Column", "Solvent1", "Solvent2", "Solvent_Ratio", "flow_rate",
       "RT1", "RT2", "DOI", "SMILES"]
NUMERIC = ["Solvent_Ratio", "flow_rate", "RT1", "RT2"]
RNG = np.random.default_rng(RANDOM_SEED)
RDLogger.DisableLog("rdApp.error")  # invalid SMILES are captured explicitly
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
LOG = logging.getLogger("chirsep")

# Daicel selector identifiers; do NOT merge coated and immobilized phases into
# a single CSP, even when the functionalized polymer is the same.
# References: chiraltech.com supplier catalog / instruction sheets (see README).
# Each tuple: polymer backbone, selector substituent, attachment type.
CSP_INFO = {
    "AD":  ("amylose",   "3,5-dimethylphenylcarbamate",      "coated"),
    "AS":  ("amylose",   "(S)-alpha-methylbenzylcarbamate",  "coated"),
    "AY":  ("amylose",   "5-chloro-2-methylphenylcarbamate", "coated"),
    "AZ":  ("amylose",   "3-chloro-4-methylphenylcarbamate", "coated"),
    "OA":  ("cellulose", "acetate",                          "coated"),
    "OB":  ("cellulose", "benzoate",                         "coated"),
    "OC":  ("cellulose", "phenylcarbamate",                  "coated"),
    "OD":  ("cellulose", "3,5-dimethylphenylcarbamate",      "coated"),
    "OF":  ("cellulose", "4-chlorophenylcarbamate",          "coated"),
    "OG":  ("cellulose", "4-methylphenylcarbamate",          "coated"),
    "OJ":  ("cellulose", "4-methylbenzoate",                 "coated"),
    "OK":  ("cellulose", "cinnamate",                        "coated"),
    "OX":  ("cellulose", "4-chloro-3-methylphenylcarbamate", "coated"),
    "OZ":  ("cellulose", "3-chloro-4-methylphenylcarbamate", "coated"),
    "IA":  ("amylose",   "3,5-dimethylphenylcarbamate",      "immobilized"),
    "IB":  ("cellulose", "3,5-dimethylphenylcarbamate",      "immobilized"),
    "IBN": ("cellulose", "3,5-dimethylphenylcarbamate",      "immobilized"),
    "IC":  ("cellulose", "3,5-dichlorophenylcarbamate",      "immobilized"),
    "SC":  ("cellulose", "3,5-dichlorophenylcarbamate",      "immobilized"),
    "ID":  ("amylose",   "3-chlorophenylcarbamate",          "immobilized"),
    "IE":  ("amylose",   "3,5-dichlorophenylcarbamate",      "immobilized"),
    "IF":  ("amylose",   "3-chloro-4-methylphenylcarbamate", "immobilized"),
    "IG":  ("amylose",   "3-chloro-5-methylphenylcarbamate", "immobilized"),
    "IH":  ("amylose",   "(S)-alpha-methylbenzylcarbamate",  "immobilized"),
    "IJ":  ("cellulose", "4-methylbenzoate",                 "immobilized"),
    "IK":  ("cellulose", "3-chloro-5-methylphenylcarbamate", "immobilized"),
    "IM":  ("cellulose", "3-chloro-4-methylphenylcarbamate", "immobilized"),
    "IN":  ("cellulose", "5-chloro-2-methylphenylcarbamate", "immobilized"),
    "INA": ("cellulose", "5-chloro-2-methylphenylcarbamate", "immobilized"),
}

SOLVENT_SYNONYMS = {
    "hexane": "hexane", "nhexane": "n-hexane", "n-hexane": "n-hexane",
    "hexanes": "hexanes", "heptane": "heptane", "nheptane": "n-heptane",
    "n-heptane": "n-heptane", "isooctane": "isooctane",
    "2propanol": "2-propanol", "2-propanol": "2-propanol",
    "isopropanol": "2-propanol", "isopropylalcohol": "2-propanol", "ipa": "2-propanol",
    "iproh": "2-propanol", "ipro-pan-ol": "2-propanol",
    "1propanol": "1-propanol", "1-propanol": "1-propanol", "npropanol": "1-propanol",
    "methanol": "methanol", "meoh": "methanol", "ethanol": "ethanol", "etoh": "ethanol",
    "acetonitrile": "acetonitrile", "acn": "acetonitrile", "mecn": "acetonitrile",
    "water": "water", "h2o": "water", "aqueous": "water",
    "dichloromethane": "dichloromethane", "dcm": "dichloromethane",
    "methylenechloride": "dichloromethane", "chloroform": "chloroform",
    "ethylacetate": "ethyl acetate", "etoac": "ethyl acetate",
    "tetrahydrofuran": "tetrahydrofuran", "thf": "tetrahydrofuran",
    "diethylether": "diethyl ether", "ethyl-ether": "diethyl ether",
    "mtbe": "methyl tert-butyl ether", "methyltertbutylether": "methyl tert-butyl ether",
}
NONPOLAR = {"hexane", "n-hexane", "hexanes", "heptane", "n-heptane", "isooctane"}
POLAR_MODIFIER = {"2-propanol", "1-propanol", "methanol", "ethanol", "acetonitrile",
                  "ethyl acetate", "tetrahydrofuran"}


def norm_text(v):
    if pd.isna(v):
        return None
    v = str(v).strip()
    return v if v and v.lower() not in {"nan", "none", "null", "na", "n/a"} else None


def normalize_solvent(v):
    t = norm_text(v)
    if t is None:
        return None
    k = re.sub(r"[\s_]+", "", t.lower())
    return SOLVENT_SYNONYMS.get(k, t.lower())


def csp_meta(value):
    raw = norm_text(value)
    if not raw:
        return (None, None, None, None, None, None)
    v = re.sub(r"\s+", " ", raw.upper().replace("®", "")).strip()
    short = re.sub(r"^(?:CHIRALCEL|CHIRALPAK)\s*", "", v).strip()
    m = re.match(r"^([A-Z]{2,3})(?=$|[\s\-\d])", short)
    core = None
    if m:
        code = m.group(1)
        if code in CSP_INFO:
            core = code
        elif len(code) == 3 and code[:2] in CSP_INFO:
            core = code[:2]
    if core is None:
        return (v, None, None, None, None, "unmapped")
    backbone, selector, attachment = CSP_INFO[core]
    desc = f"{backbone} tris({selector}) [{attachment}]"
    return (v, core, backbone, selector, attachment, desc)


def eluent_meta(s1, s2, ratio):
    if s1 is None and s2 is None:
        return (None, None, None, None, None, None)
    if s1 is None or s2 is None:
        s = s1 or s2
        # If the other solvent is missing, ratio may imply an incomplete entry.
        expected = 100.0 if (s1 and RATIO_MEANS == "solvent1_percent") or (s2 and RATIO_MEANS == "solvent2_percent") else 0.0
        if pd.notna(ratio) and not np.isclose(ratio, expected, atol=1e-4):
            return (f"{s} + UNKNOWN", f"{s}/UNKNOWN", "incomplete", None, None, "missing_solvent_with_nonpure_ratio")
        return (s, s, "pure", 0.0 if s in NONPOLAR else (100.0 if s in POLAR_MODIFIER else None), 100.0, None)
    if s1 == s2:
        return (s1, s1, "pure", 100.0 if s1 in POLAR_MODIFIER else None, 100.0, "duplicate_solvent_names")
    pair = sorted((s1, s2))
    family = "/".join(pair)
    if pd.isna(ratio) or not (0 <= ratio <= 100):
        return (family + " [ratio unknown]", family, "mixed", None, None,
                "missing_or_invalid_ratio")
    p1 = float(ratio) if RATIO_MEANS == "solvent1_percent" else 100.0 - float(ratio)
    fraction = {s1: p1, s2: 100.0 - p1}
    if np.isclose(p1, 100.0, atol=1e-8):
        return (s1, s1, "pure", 100.0 if s1 in POLAR_MODIFIER else (0.0 if s1 in NONPOLAR else None), 100.0, None)
    if np.isclose(p1, 0.0, atol=1e-8):
        return (s2, s2, "pure", 100.0 if s2 in POLAR_MODIFIER else (0.0 if s2 in NONPOLAR else None), 100.0, None)
    eluent = f"{pair[0]} {fraction[pair[0]]:.2f}% / {pair[1]} {fraction[pair[1]]:.2f}%"
    if any(s in NONPOLAR for s in pair):
        comp_class = "nonpolar+modifier" if any(s in POLAR_MODIFIER for s in pair) else "nonpolar/other"
    elif "water" in pair and any(s in POLAR_MODIFIER for s in pair):
        comp_class = "aqueous-organic"
    elif all(s in POLAR_MODIFIER for s in pair):
        comp_class = "polar-organic"
    else:
        comp_class = "other"
    # Polar modifier % is comparable for binary (nonpolar or water)+modifier.
    others = [s for s in pair if s in POLAR_MODIFIER]
    other_side = [s for s in pair if s in NONPOLAR or s == "water"]
    modifier_pct = fraction[others[0]] if len(others) == 1 and len(other_side) == 1 else None
    return (eluent, family, comp_class, modifier_pct, None, None)


def clean_doi(value):
    t = norm_text(value)
    if t is None:
        return None
    t = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", t, flags=re.I)
    return t.strip().lower()


def safe_mol(smiles):
    s = norm_text(smiles)
    if s is None:
        return None
    try:
        return Chem.MolFromSmiles(s)
    except Exception:
        return None


def screen_candidate_biaryl_axes(mol):
    """Return bond indices of *structurally plausible* stereogenic biaryl axes.

    This is a graph-based screening heuristic, NOT an assignment of stable
    atropisomerism. Requirements: an acyclic aromatic--aromatic single bond;
    distinguishable ring paths on both ends; and an ortho substituent or ring
    fusion on BOTH ends of the axis. It intentionally misses N--aryl axes,
    allenes, helicenes, some macrocycles, and other non-biaryl chirality.
    False positives are also possible because rotational barriers are unknown.
    """
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False,
                                         includeChirality=False))
    result = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if not (a.GetIsAromatic() and b.GetIsAromatic()):
            continue
        ortho_a = [n for n in a.GetNeighbors()
                   if n.GetIdx() != b.GetIdx() and n.GetIsAromatic()]
        ortho_b = [n for n in b.GetNeighbors()
                   if n.GetIdx() != a.GetIdx() and n.GetIsAromatic()]
        if len(ortho_a) != 2 or len(ortho_b) != 2:
            continue
        # Equivalent ortho paths cannot generate a stereogenic biaryl axis.
        if ranks[ortho_a[0].GetIdx()] == ranks[ortho_a[1].GetIdx()]:
            continue
        if ranks[ortho_b[0].GetIdx()] == ranks[ortho_b[1].GetIdx()]:
            continue
        # Ring-atom degree >2 is a rough proxy for ortho substitution/fusion.
        if not any(n.GetDegree() > 2 for n in ortho_a):
            continue
        if not any(n.GetDegree() > 2 for n in ortho_b):
            continue
        result.append(bond.GetIdx())
    return result


def chemical_details(smiles):
    mol = safe_mol(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    infos = Chem.FindPotentialStereo(mol)
    tet = [x for x in infos if str(x.type) == "Atom_Tetrahedral"]
    db = [x for x in infos if str(x.type) == "Bond_Double"]
    ax = [x for x in infos if "Atrop" in str(x.type)]
    other = [x for x in infos if x not in tet and x not in db and x not in ax]
    # RDKit's FindPotentialStereo does not automatically discover most
    # *unannotated* biaryl atropisomer axes from ordinary SMILES.
    # Keep its annotated bonds distinct from graph-screened candidates.
    rdkit_axis_ids = {x.centeredOn for x in ax}
    biaryl_axis_ids = set(screen_candidate_biaryl_axes(mol))
    axis_ids = rdkit_axis_ids | biaryl_axis_ids
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                      useLegacyImplementation=False)
    # Meso molecules and other subtle forms of chirality are not classified
    # conclusively from the atom/bond stereo flags.
    n_chiral_candidates = len(tet) + len(axis_ids) + len(other)
    unassigned = (sum(str(x.specified) != "Specified" for x in tet + ax + other)
                  + len(biaryl_axis_ids - rdkit_axis_ids))
    rdkit_no_chiral_element = (len(tet) + len(ax) + len(other) == 0)
    if not n_chiral_candidates:
        stereo_class = "no_potential_chiral_elements_detected"
    elif rdkit_no_chiral_element and biaryl_axis_ids:
        stereo_class = "candidate_biaryl_axial_chirality"
    elif unassigned:
        stereo_class = "has_unassigned_chiral_elements"
    else:
        stereo_class = "all_detected_chiral_elements_specified"
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaffold = ""
    return {
        "SMILES_canonical": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        "SMILES_no_stereo": Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False),
        "SMILES_has_explicit_stereo": bool("@" in Chem.MolToSmiles(mol, isomericSmiles=True)
                                           or "/" in Chem.MolToSmiles(mol, isomericSmiles=True)
                                           or "\\" in Chem.MolToSmiles(mol, isomericSmiles=True)),
        "n_potential_tetra_centers": len(tet),
        "n_assigned_tetra_centers": sum(str(x.specified) == "Specified" for x in tet),
        "n_unassigned_tetra_centers": sum(str(x.specified) != "Specified" for x in tet),
        "n_potential_atrop_axes": len(axis_ids),  # combined, provisional
        "n_rdkit_annotated_atrop_axes": len(rdkit_axis_ids),
        "n_candidate_biaryl_atrop_axes": len(biaryl_axis_ids),
        "possible_biaryl_atropisomer_flag": bool(biaryl_axis_ids),
        "no_chiral_element_found_by_rdkit": rdkit_no_chiral_element,
        "n_potential_other_stereo": len(other),
        "n_potential_EZ_bonds": len(db),
        "n_assigned_EZ_bonds": sum(str(x.specified) == "Specified" for x in db),
        "n_unassigned_EZ_bonds": sum(str(x.specified) != "Specified" for x in db),
        "chiral_centers_CIP": "; ".join(f"{i + 1}:{s}" for i, s in chiral),
        "stereochemistry_class": stereo_class,
        "achiral_candidate_flag": n_chiral_candidates == 0,
        "n_fragments": len(Chem.GetMolFrags(mol)),
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "RotBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "Rings": rdMolDescriptors.CalcNumRings(mol),
        "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "FormalCharge": Chem.GetFormalCharge(mol),
        "MurckoScaffold": scaffold,
    }


def process_smiles(df):
    values = df["SMILES"].map(norm_text)
    unique = values.dropna().unique().tolist()
    LOG.info("RDKit processing %s distinct input SMILES", len(unique))
    lookup = {s: chemical_details(s) for s in unique}
    cols = [
        "SMILES_canonical", "SMILES_no_stereo", "SMILES_has_explicit_stereo",
        "n_potential_tetra_centers", "n_assigned_tetra_centers", "n_unassigned_tetra_centers",
        "n_potential_atrop_axes", "n_rdkit_annotated_atrop_axes",
        "n_candidate_biaryl_atrop_axes", "possible_biaryl_atropisomer_flag",
        "no_chiral_element_found_by_rdkit", "n_potential_other_stereo", "n_potential_EZ_bonds",
        "n_assigned_EZ_bonds", "n_unassigned_EZ_bonds", "chiral_centers_CIP",
        "stereochemistry_class", "achiral_candidate_flag", "n_fragments", "MolWt", "LogP",
        "TPSA", "HBD", "HBA", "RotBonds", "Rings", "AromaticRings", "FractionCSP3",
        "HeavyAtoms", "FormalCharge", "MurckoScaffold"
    ]
    detail_df = pd.DataFrame.from_records([lookup.get(s) or {} for s in values], index=df.index)
    for c in cols:
        if c not in detail_df:
            detail_df[c] = np.nan
    df = pd.concat([df, detail_df[cols]], axis=1)
    df["SMILES_valid"] = df["SMILES_canonical"].notna()
    valid_smi = df["SMILES_canonical"].dropna()
    ids, _ = pd.factorize(valid_smi, sort=False)
    df["molecule_id"] = pd.NA
    df.loc[valid_smi.index, "molecule_id"] = [f"M{i+1:06d}" for i in ids]
    df["duplicate_structure_isomeric"] = df["SMILES_canonical"].notna() & df.duplicated("SMILES_canonical", keep=False)
    df["duplicate_structure_connectivity"] = df["SMILES_no_stereo"].notna() & df.duplicated("SMILES_no_stereo", keep=False)
    return df


def save_table(df, name, folder=OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in cast")
        df.to_csv(folder / name, index=False, encoding="utf-8-sig")


def read_main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing {INPUT_PATH}; put this script next to ChirSepDB.csv")
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    missing = sorted(set(REQ) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nFound: {list(df.columns)}")
    df.insert(0, "record_id", [f"R{i+1:07d}" for i in range(len(df))])
    original = df.copy()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["Column", "Solvent1", "Solvent2", "DOI", "SMILES"]:
        df[c] = df[c].map(norm_text)
    return df, original


def standardize(df):
    c = df["Column"].map(csp_meta).tolist()
    cols = ["Column_std", "CSP_core", "CSP_backbone", "CSP_selector",
            "CSP_attachment", "CSP_description"]
    df[cols] = pd.DataFrame(c, index=df.index, columns=cols)
    df["DOI_normalized"] = df["DOI"].map(clean_doi)
    df["Solvent1_std"] = df["Solvent1"].map(normalize_solvent)
    df["Solvent2_std"] = df["Solvent2"].map(normalize_solvent)
    e = [eluent_meta(s1, s2, r) for s1, s2, r in
         zip(df["Solvent1_std"], df["Solvent2_std"], df["Solvent_Ratio"])]
    eluent_cols = ["Eluent", "Eluent_family", "Eluent_class", "modifier_pct",
                   "pure_solvent_pct", "eluent_warning"]
    df[eluent_cols] = pd.DataFrame(e, index=df.index, columns=eluent_cols)
    # RTs are elution times, not dead-time-adjusted retention factors.
    good_rt = df["RT1"].gt(0) & df["RT2"].gt(0) & df["RT1"].notna() & df["RT2"].notna()
    df["valid_rt_pair"] = good_rt
    df["RT_min"] = df[["RT1", "RT2"]].min(axis=1).where(good_rt)
    df["RT_max"] = df[["RT1", "RT2"]].max(axis=1).where(good_rt)
    df["normalized_ret_diff"] = ((df["RT_max"] - df["RT_min"]) /
                                  (df["RT1"] + df["RT2"]).where(good_rt))
    df["log_normalized_ret_diff"] = np.log(df["normalized_ret_diff"].where(df["normalized_ret_diff"].gt(0)))
    df["resolved_heuristic"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[good_rt, "resolved_heuristic"] = df.loc[good_rt, "normalized_ret_diff"] > RESOLVED_THRESHOLD
    df["near_coelution"] = good_rt & df["RT1"].eq(df["RT2"])
    return df


def auditing(df, original):
    audit = []
    for c in REQ:
        orig = original[c]
        audit.append({
            "column": c, "source_dtype": str(orig.dtype), "cleaned_dtype": str(df[c].dtype),
            "missing_raw": int(orig.map(norm_text).isna().sum()),
            "missing_cleaned": int(df[c].isna().sum()),
            "unique_nonmissing": int(df[c].nunique(dropna=True)),
            "numeric_parse_failures": int((orig.map(norm_text).notna() & df[c].isna()).sum()) if c in NUMERIC else 0,
        })
    save_table(pd.DataFrame(audit), "audit_columns.csv")
    # Robust univariate outlier screening (diagnostic ONLY, not deletion).
    numeric_stats = []
    outlier_masks = {}
    for c in NUMERIC:
        data = df[c].dropna().astype(float)
        if data.empty:
            outlier_masks[c] = pd.Series(False, index=df.index)
            numeric_stats.append({"column": c, "n": 0, "outlier_count_IQR": 0})
            continue
        q1, median, q3 = data.quantile([.25, .5, .75]).tolist()
        iqr = q3 - q1
        if iqr > 0:
            lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
            outlier_masks[c] = df[c].notna() & (~df[c].between(lower, upper))
        else:
            lower, upper = np.nan, np.nan
            outlier_masks[c] = pd.Series(False, index=df.index)
        numeric_stats.append({"column": c, "n": len(data), "min": data.min(),
                              "q01": data.quantile(.01), "q25": q1, "median": median,
                              "q75": q3, "q99": data.quantile(.99), "max": data.max(),
                              "outlier_lower_IQR3": lower, "outlier_upper_IQR3": upper,
                              "outlier_count_IQR": int(outlier_masks[c].sum())})
    save_table(pd.DataFrame(numeric_stats), "audit_numeric_summary.csv")

    issues = []
    flags = {
        "invalid_or_missing_SMILES": ~df["SMILES_valid"],
        "malformed_DOI": df["DOI_normalized"].notna() & ~df["DOI_normalized"].fillna("").str.match(r"^10\.\d{4,9}/\S+$"),
        "unusual_Solvent_Ratio_IQR": outlier_masks["Solvent_Ratio"],
        "unusual_flow_rate_IQR": outlier_masks["flow_rate"],
        "unusual_RT1_IQR": outlier_masks["RT1"],
        "unusual_RT2_IQR": outlier_masks["RT2"],
        "no_potential_chiral_elements_after_biaryl_screen": df["achiral_candidate_flag"].eq(True),
        "candidate_biaryl_axial_chirality": df["possible_biaryl_atropisomer_flag"].eq(True),
        "no_chiral_element_found_by_rdkit": df["no_chiral_element_found_by_rdkit"].eq(True),
        "partial_stereochemistry": df["stereochemistry_class"].eq("has_unassigned_chiral_elements"),
        "missing_column": df["Column"].isna(),
        "unmapped_CSP": df["Column"].notna() & df["CSP_core"].isna(),
        "missing_solvent1": df["Solvent1"].isna(),
        "invalid_or_missing_eluent_composition": df["eluent_warning"].notna(),
        "invalid_solvent_ratio": df["Solvent_Ratio"].notna() & ~df["Solvent_Ratio"].between(0, 100),
        "invalid_flow_rate": df["flow_rate"].notna() & df["flow_rate"].le(0),
        "unusual_flow_gt_10_mL_min": df["flow_rate"].gt(10),
        "invalid_RT1": df["RT1"].notna() & df["RT1"].le(0),
        "invalid_RT2": df["RT2"].notna() & df["RT2"].le(0),
        "unusual_RT_over_120_min": df[["RT1", "RT2"]].gt(120).any(axis=1),
        "equal_elution_times": df["near_coelution"],
        "unusual_multifragment_SMILES": df["n_fragments"].fillna(0).gt(1),
    }
    for name, mask in flags.items():
        matching = df.loc[mask.fillna(False), ["record_id", "DOI", "SMILES"]].copy()
        matching["issue"] = name
        issues.append(matching)
    result = pd.concat(issues, ignore_index=True) if issues else pd.DataFrame(columns=["record_id", "DOI", "SMILES", "issue"])
    save_table(result, "audit_issues.csv")
    save_table(result.groupby("issue", dropna=False).size().reset_index(name="n_rows"), "audit_issue_counts.csv")

    # Exact row duplicates ignore generated unique record ID. Keep them for inspection.
    check_cols = REQ
    exact = df.duplicated(check_cols, keep=False)
    df["duplicate_exact_record"] = exact
    save_table(df.loc[exact, ["record_id"] + REQ].sort_values(check_cols, na_position="last"), "duplicate_records_exact.csv")

    # Same DOI + assay conditions + chemical identity can occur as repeats,
    # legitimately differing in RT. Never silently collapse these observations.
    key = ["DOI_normalized", "SMILES_canonical", "CSP_core", "Eluent", "flow_rate"]
    valid_key = df[key].notna().all(axis=1)
    duplicate_cond = pd.Series(False, index=df.index)
    duplicate_cond.loc[valid_key] = df.loc[valid_key].duplicated(key, keep=False)
    df["duplicate_experimental_conditions"] = duplicate_cond
    save_table(df.loc[duplicate_cond, ["record_id"] + key + ["RT1", "RT2"]], "duplicate_experimental_conditions.csv")

    col_frequency = df.groupby(["Column_std", "CSP_core", "CSP_backbone",
                                 "CSP_selector", "CSP_attachment", "CSP_description"],
                                dropna=False).size().reset_index(name="n_rows").sort_values("n_rows", ascending=False)
    save_table(col_frequency, "csp_mapping_observed.csv")
    solvs = pd.concat([df["Solvent1_std"], df["Solvent2_std"]]).value_counts(dropna=True)
    save_table(solvs.rename_axis("solvent").reset_index(name="n_occurrences"), "solvent_vocabulary.csv")
    save_table(df.groupby("stereochemistry_class", dropna=False).size().reset_index(name="n_rows"), "stereochemistry_counts.csv")
    return df


def make_molecule_tables(df):
    mols = df.loc[df["SMILES_valid"]].drop_duplicates("SMILES_canonical").copy()
    n_records = df["SMILES_canonical"].value_counts(dropna=True)
    mols["n_experiments"] = mols["SMILES_canonical"].map(n_records).astype(int)
    mols = mols.drop(columns=["duplicate_exact_record", "duplicate_experimental_conditions"], errors="ignore")
    keep = ["molecule_id", "SMILES_canonical", "SMILES_no_stereo", "MurckoScaffold",
            "n_experiments", "stereochemistry_class", "achiral_candidate_flag",
            "SMILES_has_explicit_stereo", "n_potential_tetra_centers", "n_assigned_tetra_centers",
            "n_unassigned_tetra_centers", "n_potential_atrop_axes",
            "n_rdkit_annotated_atrop_axes", "n_candidate_biaryl_atrop_axes",
            "possible_biaryl_atropisomer_flag", "no_chiral_element_found_by_rdkit",
            "n_potential_EZ_bonds",
            "n_assigned_EZ_bonds", "chiral_centers_CIP", "MolWt", "LogP", "TPSA",
            "HBD", "HBA", "RotBonds", "Rings", "AromaticRings", "FractionCSP3",
            "HeavyAtoms", "FormalCharge", "n_fragments"]
    mols = mols[keep]
    save_table(mols, "unique_molecules.csv")
    structure_groups = df.groupby("SMILES_canonical", dropna=True).agg(
        n_records=("record_id", "size"), n_DOIs=("DOI_normalized", "nunique"),
        n_CSPs=("CSP_core", "nunique"), n_eluents=("Eluent", "nunique")
    ).reset_index().sort_values("n_records", ascending=False)
    save_table(structure_groups[structure_groups.n_records > 1], "duplicate_structures.csv")
    stereo_groups = mols.groupby("SMILES_no_stereo", dropna=True).agg(
        n_isomeric_structures=("SMILES_canonical", "nunique"),
        n_experiments=("n_experiments", "sum")
    ).reset_index()
    save_table(stereo_groups[stereo_groups.n_isomeric_structures > 1], "same_connectivity_different_stereo.csv")
    return mols


def make_ecfp(mols):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS,
                                                    includeChirality=ECFP_INCLUDE_CHIRALITY)
    fps = []
    arrays = []
    for smi in mols["SMILES_canonical"]:
        fp = gen.GetFingerprint(Chem.MolFromSmiles(smi))
        bits = np.zeros((ECFP_BITS,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, bits)
        fps.append(fp)
        arrays.append(bits)
    dense = np.asarray(arrays, dtype=np.uint8).reshape(-1, ECFP_BITS)
    # File has one packed 256-byte row per molecule, rather than 2048 CSV cols.
    np.savez_compressed(OUTPUT_DIR / "ecfp4_unique_molecules_packed.npz",
                        molecule_id=mols["molecule_id"].astype(str).to_numpy(),
                        packed_bits=np.packbits(dense, axis=1), n_bits=np.int64(ECFP_BITS),
                        radius=np.int64(ECFP_RADIUS), include_chirality=np.bool_(ECFP_INCLUDE_CHIRALITY))
    return fps, dense


def wilson_interval(k, n, z=1.95996398454):
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    radius = (z/denom)*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return center-radius, center+radius


def performance(df, group_cols, filename):
    x = df.loc[df["valid_rt_pair"] & df[group_cols].notna().all(axis=1)].copy()
    if x.empty:
        out = pd.DataFrame(columns=list(group_cols) + ["n", "n_resolved", "success_rate", "wilson_low", "wilson_high", "median_norm_ret_diff"])
    else:
        out = x.groupby(group_cols, observed=True, dropna=False).agg(
            n=("record_id", "size"), n_resolved=("resolved_heuristic", lambda s: int(s.sum())),
            median_norm_ret_diff=("normalized_ret_diff", "median"),
        ).reset_index()
        out["success_rate"] = out.n_resolved / out.n
        ivals = [wilson_interval(int(k), int(n)) for k, n in zip(out.n_resolved, out.n)]
        out["wilson_low"] = [v[0] for v in ivals]
        out["wilson_high"] = [v[1] for v in ivals]
        out = out.sort_values("n", ascending=False)
    save_table(out, filename)
    return out


def plot_bars(perf, name, title, filename, top=15):
    sub = perf.head(top).iloc[::-1]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(4, .42 * len(sub) + 1)))
    y = np.arange(len(sub))
    ax.barh(y, sub["success_rate"], color="#2D728F")
    ax.errorbar(sub["success_rate"], y,
                xerr=[(sub.success_rate - sub.wilson_low).clip(lower=0),
                      (sub.wilson_high - sub.success_rate).clip(lower=0)],
                fmt="none", ecolor="black", capsize=2, lw=.8)
    ax.set_yticks(y, [str(v) for v in sub[name]])
    ax.set_xlim(0, 1.04)
    for yi, (p, n) in enumerate(zip(sub.success_rate, sub.n)):
        ax.text(min(1.01, p + .025), yi, f"n={n}", va="center", fontsize=8)
    ax.set_xlabel(f"Fraction with normalized RT difference > {RESOLVED_THRESHOLD:g} (Wilson 95% CI)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "figures" / filename, dpi=180)
    plt.close(fig)


def explore(df, mols):
    csp = performance(df, ["CSP_core"], "performance_by_CSP.csv")
    perf_el = performance(df, ["Eluent_family"], "performance_by_Eluent_family.csv")
    performance(df, ["Eluent"], "performance_by_exact_Eluent.csv")
    performance(df, ["CSP_backbone", "CSP_attachment"], "performance_by_CSP_type.csv")
    performance(df, ["stereochemistry_class"], "performance_by_stereochemistry.csv")
    performance(df, ["CSP_core", "Eluent_family"], "performance_CSP_x_Eluent_family.csv")
    plot_bars(csp, "CSP_core", "Apparent separation by CSP (experiment-level)", "01_success_by_CSP.png", TOP_CSP)
    plot_bars(perf_el, "Eluent_family", "Apparent separation by eluent family", "02_success_by_Eluent.png", TOP_ELUENT_FAMILIES)

    valid = df.loc[df["valid_rt_pair"]].copy()
    if not valid.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        arr = valid["normalized_ret_diff"].dropna().to_numpy(dtype=float)
        ax.hist(arr, bins=40, edgecolor="white", alpha=.85)
        ax.axvline(RESOLVED_THRESHOLD, color="#B42E2E", ls="--", lw=1.7,
                   label=f"Heuristic threshold = {RESOLVED_THRESHOLD}")
        ax.set(xlabel="Normalized retention-time difference", ylabel="Number of records",
               title="Distribution of normalized retention-time differences")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "figures" / "03_norm_ret_diff.png", dpi=180)
        plt.close(fig)

    table = performance(df, ["CSP_core", "Eluent_family"], "performance_CSP_Eluent_interaction.csv")
    qualified = table.loc[table["n"] >= MIN_INTERACTION_N]
    csps = df["CSP_core"].value_counts().head(TOP_CSP).index
    elus = df["Eluent_family"].value_counts().head(TOP_ELUENT_FAMILIES).index
    grid = qualified.pivot(index="CSP_core", columns="Eluent_family", values="success_rate")
    ng = qualified.pivot(index="CSP_core", columns="Eluent_family", values="n")
    grid = grid.reindex(index=csps, columns=elus)
    ng = ng.reindex(index=csps, columns=elus)
    if grid.notna().any().any():
        fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(grid.columns)), max(5, .52 * len(grid))))
        im = ax.imshow(np.ma.masked_invalid(grid.to_numpy(dtype=float)), vmin=0, vmax=1,
                       cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(grid.index)), grid.index)
        for i in range(len(grid.index)):
            for j in range(len(grid.columns)):
                if pd.notna(grid.iat[i, j]):
                    val = grid.iat[i, j]
                    ax.text(j, i, f"{val:.2f}\n(n={int(ng.iat[i,j])})", ha="center", va="center",
                            fontsize=7, color="white" if val < .35 else "black")
        fig.colorbar(im, ax=ax, label="Heuristic success rate")
        ax.set_title(f"CSP × eluent-family interaction (cells n≥{MIN_INTERACTION_N})")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "figures" / "04_CSP_Eluent_heatmap.png", dpi=180)
        plt.close(fig)

    # Modifier-composition bins for chromatographically comparable binary pairs.
    subset = df.loc[df["valid_rt_pair"] & df["modifier_pct"].notna()].copy()
    if not subset.empty:
        subset["modifier_bin"] = pd.cut(subset["modifier_pct"], bins=np.arange(0, 110, 10),
                                        include_lowest=True)
        subset["modifier_bin_mid"] = subset["modifier_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)
        mod = performance(subset, ["Eluent_family", "modifier_bin_mid"], "performance_by_modifier_pct.csv")
        top_families = subset["Eluent_family"].value_counts().head(5).index
        fig, ax = plt.subplots(figsize=(8, 5))
        for el in top_families:
            q = mod[(mod["Eluent_family"] == el) & (mod["n"] >= MIN_INTERACTION_N)].sort_values("modifier_bin_mid")
            if not q.empty:
                ax.plot(q["modifier_bin_mid"], q["success_rate"], marker="o", label=el)
        ax.set(xlabel="Polar organic modifier (%)", ylabel="Heuristic success fraction",
               ylim=(-.02, 1.02), title="Separation vs mobile-phase modifier composition")
        if ax.lines:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "figures" / "05_modifier_fraction.png", dpi=180)
        plt.close(fig)

    # Flow rate and other variables are observational: possible confounding!
    flow = df.loc[df["valid_rt_pair"] & df["flow_rate"].gt(0)].copy()
    if flow["flow_rate"].nunique() >= 2:
        flow["flow_bin"] = pd.qcut(flow["flow_rate"], q=min(6, flow["flow_rate"].nunique()),
                                  duplicates="drop")
        flow["flow_bin_label"] = flow["flow_bin"].astype(str)
        flow_perf = performance(flow, ["flow_bin_label"], "performance_by_flow_bin.csv")
        flow_order = [str(b) for b in flow["flow_bin"].cat.categories]
        flow_perf["_order"] = pd.Categorical(flow_perf["flow_bin_label"], categories=flow_order, ordered=True)
        flow_perf = flow_perf.sort_values("_order")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(range(len(flow_perf)), flow_perf["success_rate"], color="#2D728F")
        ax.set_xticks(range(len(flow_perf)), flow_perf["flow_bin_label"], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set(xlabel="Flow-rate quantile bin (mL/min)", ylabel="Heuristic success fraction",
               title="Observed success by flow rate (unadjusted)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "figures" / "06_flow_rate.png", dpi=180)
        plt.close(fig)

    # Chemical descriptor distributions at the unique-molecule level, not
    # experiment level (so heavily screened molecules aren't over-weighted).
    flags = df.loc[df["valid_rt_pair"] & df["SMILES_valid"]].groupby("SMILES_canonical")["resolved_heuristic"].agg(
        any_success=lambda s: bool(s.any()), all_success=lambda s: bool(s.all()),
        n_usable="size").reset_index()
    mol_eval = mols.merge(flags, on="SMILES_canonical", how="left")
    save_table(mol_eval, "molecule_level_success.csv")
    sub = mol_eval[mol_eval["n_usable"].notna()]
    if not sub.empty:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, desc in zip(axes.flat, ["MolWt", "LogP", "TPSA", "FractionCSP3"]):
            for name, yes in [("No observed success", False), ("≥1 observed success", True)]:
                vals = sub.loc[sub["any_success"] == yes, desc].dropna()
                if len(vals):
                    ax.hist(vals, bins=30, alpha=.55, density=True, label=name)
            ax.set(xlabel=desc, ylabel="Density")
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("Molecular descriptors by whether any tested condition succeeded")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "figures" / "07_descriptor_comparison.png", dpi=180)
        plt.close(fig)


def find_fda():
    return next((p for p in FDA_CANDIDATES if p.is_file()), None)


def clean_fda(path):
    fda_raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    normalized_cols = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in fda_raw.columns}
    choices = ["smiles", "canonicalsmiles", "isomericsmiles", "molecularsmiles", "rdkitsmiles"]
    col = next((normalized_cols[c] for c in choices if c in normalized_cols), None)
    if col is None:
        LOG.warning("FDA comparison skipped: no SMILES-like column in %s (columns: %s)", path, list(fda_raw.columns))
        return None
    LOG.info("FDA file: %s; using SMILES column %r", path, col)
    found = {}
    for smi in fda_raw[col].dropna().astype(str).unique():
        mol = safe_mol(smi)
        if mol is not None:
            iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if iso not in found:
                found[iso] = (Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False),
                              MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
    if not found:
        LOG.warning("FDA comparison skipped: no valid molecular SMILES found")
        return None
    out = pd.DataFrame([{"FDA_SMILES_canonical": k, "FDA_SMILES_no_stereo": v[0],
                         "FDA_MurckoScaffold": v[1]} for k,v in found.items()])
    save_table(out, "fda_unique_molecules.csv")
    return out


def indices_sample(n, cap):
    return np.sort(RNG.choice(n, size=cap, replace=False)) if n > cap else np.arange(n)


def nearest_neighbors(df1, smi1, df2, smi2, fps1, fps2, name):
    # ALL target fingerprints are considered among the deterministic subset;
    # all query molecules included unless they exceed MAX_NN_PER_GROUP.
    out = []
    for idx in range(len(fps1)):
        sims = DataStructs.BulkTanimotoSimilarity(fps1[idx], fps2)
        j = int(np.argmax(sims))
        out.append({"query_SMILES": df1.iloc[idx][smi1], "nearest_SMILES": df2.iloc[j][smi2],
                    "nearest_Tanimoto_ECFP4": float(sims[j])})
    result = pd.DataFrame(out)
    save_table(result, name)
    return result


def fda_comparison(mols, dense):
    fda_path = find_fda()
    fda = clean_fda(fda_path) if fda_path is not None else None
    if fda is None:
        LOG.warning("FDA reference not found or unusable; all ChirSepDB-only analyses completed")
        return
    if mols.empty:
        LOG.warning("FDA comparison skipped: no valid ChirSep molecular SMILES")
        return
    # Exact overlap is counted on the complete structure sets.
    fda_stereo = set(fda["FDA_SMILES_canonical"])
    fda_connectivity = set(fda["FDA_SMILES_no_stereo"])
    fda_scaffold = set(fda["FDA_MurckoScaffold"]) - {""}
    chir_connectivity = set(mols["SMILES_no_stereo"])
    chir_scaffold = set(mols["MurckoScaffold"]) - {""}
    summary = {
        "ChirSep_unique_isomeric_molecules": len(mols),
        "FDA_unique_isomeric_molecules": len(fda),
        "ChirSep_in_FDA_isomeric_exact": int(mols["SMILES_canonical"].isin(fda_stereo).sum()),
        "ChirSep_in_FDA_same_connectivity": int(mols["SMILES_no_stereo"].isin(fda_connectivity).sum()),
        "ChirSep_unique_Murcko_scaffolds": len(chir_scaffold),
        "FDA_unique_Murcko_scaffolds": len(fda_scaffold),
        "shared_Murcko_scaffolds": len(chir_scaffold & fda_scaffold),
        "FDA_connectivities_in_ChirSep": len(chir_connectivity & fda_connectivity),
    }
    save_table(pd.DataFrame([summary]), "chemical_space_overlap_summary.csv")
    LOG.info("Molecular overlap with FDA: %s", summary)

    chir_ix = indices_sample(len(mols), MAX_NN_PER_GROUP)
    fda_ix = indices_sample(len(fda), MAX_NN_PER_GROUP)
    chir = mols.iloc[chir_ix].reset_index(drop=True)
    ref = fda.iloc[fda_ix].reset_index(drop=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS,
                                                    includeChirality=ECFP_INCLUDE_CHIRALITY)
    c_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in chir["SMILES_canonical"]]
    f_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ref["FDA_SMILES_canonical"]]
    LOG.info("Nearest-neighbor comparisons on %s ChirSep and %s FDA structures", len(chir), len(ref))
    a = nearest_neighbors(chir, "SMILES_canonical", ref, "FDA_SMILES_canonical", c_fps, f_fps,
                          "chirsep_nearest_FDA.csv")
    b = nearest_neighbors(ref, "FDA_SMILES_canonical", chir, "SMILES_canonical", f_fps, c_fps,
                          "fda_nearest_ChirSep.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for v, label in [(a, "ChirSep → FDA"), (b, "FDA → ChirSep")]:
        ax.hist(v["nearest_Tanimoto_ECFP4"], bins=np.linspace(0, 1, 26), alpha=.55,
                density=True, label=label)
    ax.set(xlabel="Nearest-neighbor ECFP4 Tanimoto similarity", ylabel="Density",
           title="Chemical-space similarity (unique molecules; sampled if capped)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "figures" / "08_nearest_neighbor_similarity.png", dpi=180)
    plt.close(fig)

    if not RUN_UMAP:
        return
    try:
        import umap
    except ImportError:
        LOG.warning("umap-learn not installed; skipping UMAP visualization")
        return
    ci = indices_sample(len(mols), UMAP_MAX_PER_GROUP)
    fi = indices_sample(len(fda), UMAP_MAX_PER_GROUP)
    c_bits = dense[ci]
    f_bits = np.empty((len(fi), ECFP_BITS), dtype=np.uint8)
    for idx, j in enumerate(fi):
        f_bits[idx] = np.zeros(ECFP_BITS, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(Chem.MolFromSmiles(fda.iloc[j]["FDA_SMILES_canonical"])), f_bits[idx])
    X = np.concatenate([c_bits, f_bits])
    if len(X) < 5:
        return
    LOG.info("Fitting UMAP on %s structures (binary ECFP4, Jaccard)", len(X))
    # Jaccard appropriate for bit vectors, and both data sets are fitted jointly.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*gradient function is not yet implemented.*")
        model = umap.UMAP(n_neighbors=min(25, len(X)-1), min_dist=0.15,
                          metric="jaccard", random_state=RANDOM_SEED, n_jobs=1)
        xy = model.fit_transform(X.astype(bool))
    positions = pd.DataFrame({
        "source": ["ChirSep"] * len(ci) + ["FDA"] * len(fi),
        "canonical_SMILES": list(mols.iloc[ci]["SMILES_canonical"]) + list(fda.iloc[fi]["FDA_SMILES_canonical"]),
        "UMAP1": xy[:, 0], "UMAP2": xy[:, 1]
    })
    save_table(positions, "chemical_space_UMAP.csv")
    fig, ax = plt.subplots(figsize=(9, 7))
    for src, color, marker, size in [("FDA", "#EE7C32", ".", 17), ("ChirSep", "#236E8A", ".", 17)]:
        s = positions[positions.source == src]
        ax.scatter(s["UMAP1"], s["UMAP2"], s=size, c=color, label=src, alpha=.55)
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2", title="ChirSep vs FDA drug chemical space (ECFP4 / Jaccard)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "figures" / "09_UMAP_ChirSep_FDA.png", dpi=180)
    plt.close(fig)


def report(df, mols):
    valid = df.loc[df["valid_rt_pair"]]
    lines = [
        "ChirSepDB cleaning and exploratory analysis",
        "=" * 52,
        f"Input: {INPUT_PATH}",
        f"Records: {len(df):,}",
        f"Valid molecular records: {int(df['SMILES_valid'].sum()):,}",
        f"Unique isomeric molecules: {len(mols):,}",
        f"Unique stereochemistry-stripped structures: {mols['SMILES_no_stereo'].nunique():,}",
        f"No chiral element by RDKit (unique molecules): {int(mols['no_chiral_element_found_by_rdkit'].eq(True).sum()):,}",
        f"Candidate biaryl atropisomerism (unique molecules): {int(mols['possible_biaryl_atropisomer_flag'].eq(True).sum()):,}",
        f"No chiral element even after biaryl screen (unique molecules): {int(mols['achiral_candidate_flag'].eq(True).sum()):,}",
        f"Potentially stereogenic atoms not fully specified (unique molecules): {int(mols['stereochemistry_class'].eq('has_unassigned_chiral_elements').sum()):,}",
        f"Unique nonempty Murcko scaffolds: {mols.loc[mols['MurckoScaffold'].ne(''), 'MurckoScaffold'].nunique():,}",
        f"CSP identifiers: {df['Column_std'].nunique():,} (mapped selector codes: {df['CSP_core'].nunique():,})",
        f"Unmapped CSP rows: {int(df['Column'].notna().sum() - df['CSP_core'].notna().sum()):,}",
        f"Eluent families: {df['Eluent_family'].nunique():,}",
        f"Valid RT pairs: {len(valid):,}",
        f"Records with apparent separation: {int(valid['resolved_heuristic'].sum()):,}",
        f"Apparent separation fraction: {float(valid['resolved_heuristic'].mean()):.3f}" if len(valid) else "Apparent separation fraction: NA",
        f"Exact duplicate records: {int(df['duplicate_exact_record'].sum()):,}",
        f"Duplicate experimental-condition rows: {int(df['duplicate_experimental_conditions'].sum()):,}",
        f"Solvent_Ratio is interpreted as: {RATIO_MEANS}",
        "",
        "INTERPRETATION NOTES",
        "- Threshold >0.05 applies to retention TIMES, not selectivity alpha or resolution Rs.",
        "- Log normalized difference is undefined for zero / invalid differences; CSV uses blanks.",
        "- Success rates are observational and experiment-weighted; cannot rank CSPs causally.",
        "- A stereogenic atom without a stereo label is NOT proven achiral.",
        "- n_potential_atrop_axes includes provisional graph-screened biaryl axes, not only RDKit-annotated axes.",
        "- Candidate biaryl axes do NOT prove a sufficiently high rotational barrier or separable atropisomers.",
        "- Non-biaryl axial, helical, planar chirality can still be missed.",
        "- Meso molecules, axial chirality and special stereochemical cases need inspection.",
        "- Different protonation, salts and fragments are preserved; no parent standardization is applied.",
        "- ECFP4 default here excludes chirality; set ECFP_INCLUDE_CHIRALITY=True if needed.",
        "- Phase suffixes (e.g., -H/-RH) are retained in Column_std, but grouped by CSP_core.",
        "- Source lacks t0, peak widths, column dimensions and additives; no Rs/k/alpha are inferred.",
        "- IQR outliers and heuristic numerical limits flag values for review only.",
        "- FDA overlap is descriptor/chemical-space comparison, not an unbiased predictive evaluation.",
        "",
        f"RDKit version: {rdBase.rdkitVersion}",
        f"pandas version: {pd.__version__}",
    ]
    (OUTPUT_DIR / "run_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("\n%s", "\n".join(lines[:19]))


def main():
    if RATIO_MEANS not in {"solvent1_percent", "solvent2_percent"}:
        raise ValueError("RATIO_MEANS must be 'solvent1_percent' or 'solvent2_percent'")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    df, original = read_main()
    LOG.info("Read %s input rows", len(df))
    df = standardize(df)
    df = process_smiles(df)
    df = auditing(df, original)
    mols = make_molecule_tables(df)
    fps, dense = make_ecfp(mols)
    save_table(df, "ChirSepDB_cleaned.csv")
    explore(df, mols)
    fda_comparison(mols, dense)
    report(df, mols)
    LOG.info("Completed. See %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
