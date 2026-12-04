#!/usr/bin/env python
"""
01_prepare_data_and_splits.py  --  chiral separation model, data preparation.

Non-destructive: reads only from --data-dir, writes only to --out-dir.

Pipeline
  1. load ml_A experiments + labels (column subset; the experiments file is ~200 MB)
  2. repair the `duplicate_solvent_names` rows, drop SFC (co2) and aqueous rows
  3. target  y = ln(RT_max / RT_min)   and   z = 1[y >= ln(alpha_threshold)]
  4. CSP structural descriptors (9 features + particle size), with sub-threshold
     particle-size variants folded into their chemistry_group
  5. eluent features: family-identity PCA over verified solvent properties,
     kept separate from composition (log10 modifier_pct) so that the
     composition-extrapolation split stays interpretable
  6. working sets F / R / C / X
  7. greedy size-balanced 5-fold group CV on split_group_connected_DOI_and_connectivity
  8. hash-locked manifest

Usage
  python 01_prepare_data_and_splits.py \
      --data-dir "../lit_databases_outputs/ml_ready" \
      --out-dir  "./outputs"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0.1"

# ----------------------------------------------------------------------------
# CSP chemistry.  Hansch-Leo substituent constants:
#   CH3  sigma_m -0.07  sigma_p -0.17  pi 0.56  MR 5.65
#   Cl   sigma_m  0.37  sigma_p  0.23  pi 0.71  MR 6.03
# Ortho positions have no standard Hammett constant; sigma_p is used as a
# stand-in and the row is flagged via has_ortho_subst / sum_sigma_is_approx.
# ----------------------------------------------------------------------------
SIG_M = {"CH3": -0.07, "Cl": 0.37}
SIG_P = {"CH3": -0.17, "Cl": 0.23}
PI_H = {"CH3": 0.56, "Cl": 0.71}
MR_H = {"CH3": 5.65, "Cl": 6.03}

SELECTOR_SUBSTITUENTS = {
    "3,5-dimethylphenylcarbamate": [(3, "CH3"), (5, "CH3")],
    "3,5-dichlorophenylcarbamate": [(3, "Cl"), (5, "Cl")],
    "3-chlorophenylcarbamate": [(3, "Cl")],
    "3-chloro-4-methylphenylcarbamate": [(3, "Cl"), (4, "CH3")],
    "3-chloro-5-methylphenylcarbamate": [(3, "Cl"), (5, "CH3")],
    "5-chloro-2-methylphenylcarbamate": [(5, "Cl"), (2, "CH3")],
    "4-methylbenzoate": [(4, "CH3")],
    "(S)-alpha-methylbenzylcarbamate": [],
}
# selector -> (derivatisation, aryl linkage, side-chain chirality)
SELECTOR_CHEMISTRY = {
    "3,5-dimethylphenylcarbamate": ("carbamate", "N_aryl", 0),
    "3,5-dichlorophenylcarbamate": ("carbamate", "N_aryl", 0),
    "3-chlorophenylcarbamate": ("carbamate", "N_aryl", 0),
    "3-chloro-4-methylphenylcarbamate": ("carbamate", "N_aryl", 0),
    "3-chloro-5-methylphenylcarbamate": ("carbamate", "N_aryl", 0),
    "5-chloro-2-methylphenylcarbamate": ("carbamate", "N_aryl", 0),
    "4-methylbenzoate": ("ester", "O_aryl", 0),
    "(S)-alpha-methylbenzylcarbamate": ("carbamate", "N_alkyl", 1),
}
# Column_std -> (backbone, selector, attachment, particle_size_um)
# Daicel naming: base 10 um, "-H" 5 um, "-3" 3 um.  Immobilised IA..IG are 5 um.
COLUMN_TABLE = {
    "AD":  ("amylose",   "3,5-dimethylphenylcarbamate",      "coated",      10),
    "ADH": ("amylose",   "3,5-dimethylphenylcarbamate",      "coated",       5),
    "AD3": ("amylose",   "3,5-dimethylphenylcarbamate",      "coated",       3),
    "OD":  ("cellulose", "3,5-dimethylphenylcarbamate",      "coated",      10),
    "ODH": ("cellulose", "3,5-dimethylphenylcarbamate",      "coated",       5),
    "OD3": ("cellulose", "3,5-dimethylphenylcarbamate",      "coated",       3),
    "IA":  ("amylose",   "3,5-dimethylphenylcarbamate",      "immobilized",  5),
    "IB":  ("cellulose", "3,5-dimethylphenylcarbamate",      "immobilized",  5),
    "IBN": ("cellulose", "3,5-dimethylphenylcarbamate",      "immobilized",  5),
    "IC":  ("cellulose", "3,5-dichlorophenylcarbamate",      "immobilized",  5),
    "ICH": ("cellulose", "3,5-dichlorophenylcarbamate",      "immobilized",  5),
    "IC3": ("cellulose", "3,5-dichlorophenylcarbamate",      "immobilized",  3),
    "SC":  ("cellulose", "3,5-dichlorophenylcarbamate",      "immobilized",  5),
    "IE":  ("amylose",   "3,5-dichlorophenylcarbamate",      "immobilized",  5),
    "ID":  ("amylose",   "3-chlorophenylcarbamate",          "immobilized",  5),
    "IG":  ("amylose",   "3-chloro-5-methylphenylcarbamate", "immobilized",  5),
    "IF":  ("amylose",   "3-chloro-4-methylphenylcarbamate", "immobilized",  5),
    "AZ":  ("amylose",   "3-chloro-4-methylphenylcarbamate", "coated",       5),
    "OZ":  ("cellulose", "3-chloro-4-methylphenylcarbamate", "coated",       5),
    "OZ3": ("cellulose", "3-chloro-4-methylphenylcarbamate", "coated",       3),
    "INA": ("cellulose", "5-chloro-2-methylphenylcarbamate", "immobilized",  5),
    "OJ":  ("cellulose", "4-methylbenzoate",                 "coated",      10),
    "OJH": ("cellulose", "4-methylbenzoate",                 "coated",       5),
    "OJ3": ("cellulose", "4-methylbenzoate",                 "coated",       3),
    "AS":  ("amylose",   "(S)-alpha-methylbenzylcarbamate",  "coated",      10),
    "ASH": ("amylose",   "(S)-alpha-methylbenzylcarbamate",  "coated",       5),
}
# particle-size variants collapse onto their parent chemistry
CHEMISTRY_GROUP = {
    "ADH": "AD", "AD3": "AD", "ODH": "OD", "OD3": "OD", "ICH": "IC",
    "IC3": "IC", "OZ3": "OZ", "OJH": "OJ", "OJ3": "OJ", "ASH": "AS",
    # chemically identical selectors under a different vendor code
    "SC": "IC", "IBN": "IB",
}

POLAR_MODIFIERS = {"2-propanol", "ethanol", "methanol", "acetonitrile",
                   "tetrahydrofuran", "acetone", "ethyl acetate"}
ALKANES = {"hexane", "heptane", "pentane", "cyclohexane", "iso-hexane", "pe"}
MTBE_ALIASES = {"tbme": "methyl tert-butyl ether",
                "tert-butyl methyl ether": "methyl tert-butyl ether"}

USECOLS = [
    "combined_record_uid", "source_provenance", "observed_in_chirsep",
    "observed_in_qgeo", "DOI_normalized", "SMILES", "SMILES_canonical",
    "SMILES_no_stereo", "Column_std", "Solvent1_std", "Solvent2_std",
    "Solvent_Ratio", "Eluent_family", "Eluent_class", "modifier_pct",
    "pure_solvent_pct", "eluent_warning", "flow_rate", "RT1", "RT2",
    "RT_min", "RT_max", "valid_rt_pair", "normalized_ret_diff",
    "resolved_heuristic", "SMILES_has_explicit_stereo", "stereochemistry_class",
    "achiral_candidate_flag", "n_potential_tetra_centers",
    "n_assigned_tetra_centers", "n_unassigned_tetra_centers",
    "n_potential_atrop_axes", "n_rdkit_annotated_atrop_axes",
    "n_candidate_biaryl_atrop_axes", "possible_biaryl_atropisomer_flag",
    "no_chiral_element_found_by_rdkit", "chiral_centers_CIP",
    "MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings",
    "AromaticRings", "FractionCSP3", "HeavyAtoms", "MurckoScaffold",
]

PROSE = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    PROSE.append(msg)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_frame(df: pd.DataFrame, cols: list[str]) -> str:
    """Portable fingerprint of a set of columns.

    pandas `to_csv` with no path uses os.linesep, so the same data hashes
    differently on Windows (CRLF) and Linux (LF).  A pre-registration lock that
    changes when you move machines is worthless, so the separator is pinned and
    every value is rendered through a fixed string cast.
    """
    sub = df[cols].copy()
    for c in cols:
        sub[c] = sub[c].astype("string").fillna("NA")
    buf = sub.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(buf).hexdigest()


# ----------------------------------------------------------------------------
def build_csp_descriptors(column_counts: pd.Series, min_rows: int) -> pd.DataFrame:
    """One descriptor row per csp_key.  Codes with < min_rows fold into their
    chemistry_group so that a 1-row column variant cannot become its own CSP."""
    rows = []
    for code, (backbone, selector, attachment, um) in COLUMN_TABLE.items():
        n = int(column_counts.get(code, 0))
        group = CHEMISTRY_GROUP.get(code, code)
        csp_key = group if n < min_rows else code
        if csp_key != code:  # take the parent's particle size
            um = COLUMN_TABLE[group][3]
        subs = SELECTOR_SUBSTITUENTS[selector]
        deriv, aryl_link, sidechain = SELECTOR_CHEMISTRY[selector]
        sigma, ortho = 0.0, 0
        for pos, grp in subs:
            cls = {2: "ortho", 3: "meta", 4: "para", 5: "meta", 6: "ortho"}[pos]
            if cls == "meta":
                sigma += SIG_M[grp]
            else:
                sigma += SIG_P[grp]
                if cls == "ortho":
                    ortho = 1
        rows.append(dict(
            Column_std=code, csp_key=csp_key, chemistry_group=group, n_rows=n,
            backbone=backbone, selector=selector, attachment=attachment,
            # --- the 9 structural features + particle size ---
            backbone_is_amylose=int(backbone == "amylose"),
            attachment_is_immobilized=int(attachment == "immobilized"),
            deriv_is_carbamate=int(deriv == "carbamate"),
            aryl_on_heteroatom=int(aryl_link in ("N_aryl", "O_aryl")),
            n_CH3=sum(1 for _, g in subs if g == "CH3"),
            sum_sigma=round(sigma, 3),
            sum_pi=round(sum(PI_H[g] for _, g in subs), 3),
            sum_MR=round(sum(MR_H[g] for _, g in subs), 3),
            has_ortho_subst=ortho,
            particle_size_um=um,
        ))
    return pd.DataFrame(rows)


CSP_FEATURES = ["backbone_is_amylose", "attachment_is_immobilized",
                "deriv_is_carbamate", "aryl_on_heteroatom", "n_CH3",
                "sum_sigma", "sum_pi", "sum_MR", "has_ortho_subst",
                "particle_size_um"]


# ----------------------------------------------------------------------------
def build_eluent_pca(df: pd.DataFrame, props: pd.DataFrame, n_components: int):
    """PCA over the *identity* of the solvent pair, composition held out.

    The family vector is the unweighted mean of its components' properties, so
    composition enters the model only through log10(modifier_pct).  Mixing the
    two would make the composition-extrapolation split uninterpretable.
    """
    from sklearn.decomposition import PCA

    numeric = ["dielectric_eps", "KT_alpha_HBD", "KT_beta_HBA", "KT_pi_star",
               "refractive_index", "viscosity_cP"]
    table = props.set_index("solvent")[numeric]

    pairs = (df[["Solvent1_std", "Solvent2_std"]]
             .fillna({"Solvent2_std": ""})
             .apply(lambda r: (r.Solvent1_std, r.Solvent2_std), axis=1))
    counts = pairs.value_counts()

    vecs, keys, weights = [], [], []
    for (s1, s2), n in counts.items():
        comps = [s for s in (s1, s2) if s]
        vals = table.reindex(comps)
        if vals.isna().to_numpy().any():
            continue
        vecs.append(vals.mean().to_numpy(dtype=float))
        keys.append(f"{s1}|{s2}")
        weights.append(n)

    V = np.asarray(vecs, dtype=float)
    w = np.asarray(weights, dtype=float)
    mu = (V * (w / w.sum())[:, None]).sum(0)
    sd = np.sqrt((((V - mu) ** 2) * (w / w.sum())[:, None]).sum(0)) + 1e-12
    Z = (V - mu) / sd

    pca = PCA(n_components=min(n_components, Z.shape[1]))
    pca.fit(Z * np.sqrt(w / w.sum())[:, None])
    scores = pca.transform(Z)

    scores_df = pd.DataFrame(
        scores, columns=[f"elu_pc{i+1}" for i in range(scores.shape[1])])
    scores_df.insert(0, "pair_key", keys)
    scores_df["n_rows"] = w.astype(int)

    loadings = pd.DataFrame(pca.components_, columns=numeric,
                            index=[f"elu_pc{i+1}" for i in
                                   range(pca.components_.shape[0])])
    loadings["explained_variance_ratio"] = pca.explained_variance_ratio_
    return scores_df, loadings, dict(center=mu.tolist(), scale=sd.tolist(),
                                     numeric=numeric)


# ----------------------------------------------------------------------------
def greedy_balanced_folds(group_sizes: pd.Series, n_folds: int) -> dict:
    """Longest-processing-time assignment: largest group to the lightest fold.
    Deterministic -- ties broken on the group key, no RNG involved."""
    order = sorted(group_sizes.items(), key=lambda kv: (-kv[1], str(kv[0])))
    load = [0] * n_folds
    assign = {}
    for key, size in order:
        f = int(np.argmin(load))
        assign[key] = f
        load[f] += size
    return assign


# ----------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="../lit_databases_outputs/ml_ready")
    p.add_argument("--out-dir", default="./outputs")
    p.add_argument("--experiments", default="ml_A_resolved_heuristic_experiments.csv")
    p.add_argument("--labels", default="ml_A_labels_and_split_groups.csv")
    p.add_argument("--solvents", default="eluent_solvent_properties_verified.csv")
    p.add_argument("--alpha-threshold", type=float, default=1.2)
    p.add_argument("--alpha-secondary", type=float, default=1.1)
    p.add_argument("--rt-min", type=float, default=9.0,
                   help="void-volume exclusion for Set R, in minutes")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--min-csp-rows", type=int, default=50,
                   help="column codes below this fold into chemistry_group")
    p.add_argument("--holdout-csps", default="IF,OZ,OJ,AS",
                   help="held out by chemistry_group, not by raw code")
    p.add_argument("--setx-key", choices=["chemistry_group", "Column_std"],
                   default="chemistry_group",
                   help="what counts as 'a different CSP' for the crossed subset")
    p.add_argument("--eluent-pcs", type=int, default=3)
    p.add_argument("--keep-unverified-solvents", action="store_true")
    p.add_argument("--composition-cutoff", type=float, default=20.0)
    args = p.parse_args()

    data_dir, out_dir = Path(args.data_dir).resolve(), Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_path = data_dir / args.experiments
    lab_path = data_dir / args.labels
    sol_path = data_dir / args.solvents
    for path in (exp_path, lab_path, sol_path):
        if not path.exists():
            print(f"ERROR: missing input {path}", file=sys.stderr)
            return 2

    say("=" * 78)
    say(f"01_prepare_data_and_splits  schema {SCHEMA_VERSION}")
    say(f"data-dir {data_dir}")
    say(f"out-dir  {out_dir}")
    say("=" * 78)

    # ---- load -------------------------------------------------------------
    header = pd.read_csv(exp_path, nrows=0, encoding="utf-8-sig").columns
    usecols = [c for c in USECOLS if c in header]
    missing = [c for c in USECOLS if c not in header]
    if missing:
        say(f"NOTE: absent from the experiments file, skipped: {missing}")
    df = pd.read_csv(exp_path, usecols=usecols, encoding="utf-8-sig",
                     low_memory=False)
    lab = pd.read_csv(lab_path, encoding="utf-8-sig")
    props = pd.read_csv(sol_path, encoding="utf-8-sig")
    say(f"\nloaded experiments {len(df):,} rows x {df.shape[1]} cols")
    say(f"loaded labels      {len(lab):,} rows")
    say(f"loaded solvents    {len(props):,} entries "
        f"({int(props.verified.sum())} verified)")

    df = df.merge(
        lab[["combined_record_uid", "split_group_connectivity",
             "split_group_DOI", "split_group_connected_DOI_and_connectivity"]],
        on="combined_record_uid", how="left", validate="one_to_one")

    n_start = len(df)
    audit = {"n_start": n_start}

    # ---- MTBE aliases -----------------------------------------------------
    for col in ("Solvent1_std", "Solvent2_std"):
        df[col] = df[col].replace(MTBE_ALIASES)
    props["solvent"] = props["solvent"].replace(MTBE_ALIASES)
    props = props.drop_duplicates(subset="solvent", keep="first")

    # ---- step 1: drop SFC and aqueous ------------------------------------
    fam = df.Eluent_family.fillna("")
    m_co2 = fam.str.contains("co2", case=False)
    m_water = fam.str.contains("water", case=False)
    say(f"\n[1] drop co2 {int(m_co2.sum()):,} and water {int(m_water.sum()):,}")
    audit["dropped_sfc"] = int(m_co2.sum())
    audit["dropped_aqueous"] = int(m_water.sum())
    df = df[~(m_co2 | m_water)].copy()
    say(f"    rows {len(df):,}")

    # ---- step 2: repair duplicate_solvent_names ---------------------------
    warn = df.eluent_warning.eq("duplicate_solvent_names")
    same = df.Solvent1_std.eq(df.Solvent2_std)
    pure = df.Solvent_Ratio.eq(100.0)
    repair = warn & same & pure
    drop_bad = warn & ~(same & pure)
    say(f"\n[2] duplicate_solvent_names remaining {int(warn.sum()):,}: "
        f"repair {int(repair.sum()):,}, drop {int(drop_bad.sum()):,}")
    audit["repaired_duplicate_solvent"] = int(repair.sum())
    audit["dropped_duplicate_solvent"] = int(drop_bad.sum())

    is_polar = df.Solvent1_std.isin(POLAR_MODIFIERS)
    is_alkane = df.Solvent1_std.isin(ALKANES)
    df.loc[repair & is_polar, "modifier_pct"] = 100.0
    df.loc[repair & is_alkane, "modifier_pct"] = 0.0
    unclassified = int((repair & ~is_polar & ~is_alkane).sum())
    if unclassified:
        say(f"    WARNING: {unclassified} repaired rows whose solvent is "
            f"neither a listed modifier nor an alkane -- modifier_pct untouched")
        say(f"    offending solvents: "
            f"{sorted(df.loc[repair & ~is_polar & ~is_alkane, 'Solvent1_std'].unique())}")
    audit["repair_unclassified"] = unclassified
    df.loc[repair, "Solvent2_std"] = np.nan      # single-solvent run
    df.loc[repair, "eluent_warning"] = "repaired_pure_solvent"
    df = df[~drop_bad].copy()
    say(f"    rows {len(df):,}")

    # ---- step 3: drop rows whose solvents have no verified properties -----
    known = set(props.loc[props.verified == 1, "solvent"]) if not \
        args.keep_unverified_solvents else set(props.solvent)
    def pair_ok(r):
        for s in (r.Solvent1_std, r.Solvent2_std):
            if isinstance(s, str) and s and s not in known:
                return False
        return isinstance(r.Solvent1_std, str) and bool(r.Solvent1_std)
    ok = df.apply(pair_ok, axis=1)
    say(f"\n[3] drop rows with unverified or unparseable solvents: "
        f"{int((~ok).sum()):,}")
    if int((~ok).sum()):
        bad = pd.unique(pd.concat([df.loc[~ok, "Solvent1_std"],
                                   df.loc[~ok, "Solvent2_std"]]).dropna())
        say(f"    offending components: {sorted(set(bad) - known)}")
    audit["dropped_unverified_solvent"] = int((~ok).sum())
    df = df[ok].copy()
    say(f"    rows {len(df):,}")

    # ---- step 4: target ---------------------------------------------------
    df["y"] = np.log(df.RT_max / df.RT_min)
    thr = float(np.log(args.alpha_threshold))
    thr2 = float(np.log(args.alpha_secondary))
    df["z"] = (df.y >= thr).astype(int)
    df["z_secondary"] = (df.y >= thr2).astype(int)
    chk = np.allclose(df.y, 2 * np.arctanh(df.normalized_ret_diff.clip(-0.999999,
                                                                       0.999999)),
                      atol=1e-8)
    say(f"\n[4] y = ln(RT_max/RT_min); identity vs 2*artanh(normalized_ret_diff): "
        f"{chk}")
    say(f"    threshold alpha={args.alpha_threshold} -> y >= {thr:.5f}; "
        f"positives {int(df.z.sum()):,} ({100*df.z.mean():.2f}%)")
    say(f"    secondary alpha={args.alpha_secondary} -> y >= {thr2:.5f}; "
        f"positives {int(df.z_secondary.sum()):,} ({100*df.z_secondary.mean():.2f}%)")
    if not chk:
        say("    WARNING: target identity check failed -- inspect RT columns")

    # ---- step 5: CSP descriptors -----------------------------------------
    counts = df.Column_std.value_counts()
    unknown = sorted(set(counts.index) - set(COLUMN_TABLE))
    if unknown:
        say(f"\n[5] ERROR: column codes with no descriptor row: {unknown}")
        return 3
    csp = build_csp_descriptors(counts, args.min_csp_rows)
    df = df.merge(csp[["Column_std", "csp_key", "chemistry_group"]],
                  on="Column_std", how="left", validate="many_to_one")
    csp_feat = (csp.groupby("csp_key")[CSP_FEATURES].first().reset_index())
    say(f"\n[5] CSP: {df.Column_std.nunique()} column codes -> "
        f"{df.csp_key.nunique()} csp_keys "
        f"(codes below {args.min_csp_rows} rows folded into chemistry_group)")
    folded = csp[csp.csp_key != csp.Column_std]
    if len(folded):
        say("    folded: " + ", ".join(
            f"{r.Column_std}->{r.csp_key} (n={r.n_rows})"
            for r in folded.itertuples() if r.n_rows > 0))
    rank = np.linalg.matrix_rank(csp_feat[CSP_FEATURES].to_numpy(dtype=float))
    say(f"    descriptor matrix rank {rank} over {len(csp_feat)} csp_keys "
        f"({len(CSP_FEATURES)} columns offered)")
    df = df.merge(csp_feat, on="csp_key", how="left", validate="many_to_one")

    # ---- step 6: eluent features -----------------------------------------
    scores, loadings, pca_meta = build_eluent_pca(df, props, args.eluent_pcs)
    df["pair_key"] = (df.Solvent1_std.fillna("") + "|" +
                      df.Solvent2_std.fillna(""))
    df = df.merge(scores.drop(columns=["n_rows"]), on="pair_key", how="left")
    med = df.modifier_pct.median()
    df["modifier_pct_imputed"] = df.modifier_pct.isna().astype(int)
    df["modifier_pct_filled"] = df.modifier_pct.fillna(med)
    df["elu_log_modifier"] = np.log10(df.modifier_pct_filled.clip(0.01, 100.0))
    df["elu_is_pure"] = (df.Solvent2_std.isna() |
                         df.Solvent2_std.eq("")).astype(int)
    fmed = df.flow_rate.median()
    df["flow_rate_imputed"] = df.flow_rate.isna().astype(int)
    df["elu_log_flow"] = np.log10(df.flow_rate.fillna(fmed).clip(0.01, 20.0))
    say(f"\n[6] eluent PCA over solvent-pair identity "
        f"({len(scores)} distinct pairs)")
    for i, v in enumerate(loadings.explained_variance_ratio, start=1):
        say(f"    elu_pc{i} explains {v:.4f}")
    say(f"    modifier_pct imputed on {int(df.modifier_pct_imputed.sum()):,} rows; "
        f"flow_rate on {int(df.flow_rate_imputed.sum()):,}")
    say(f"    composition kept separate from identity so the "
        f">{args.composition_cutoff:g}% extrapolation split stays interpretable")

    # ---- step 7: working sets --------------------------------------------
    key = args.setx_key
    ncsp = df.groupby("SMILES_no_stereo")[key].nunique()
    crossed = set(ncsp[ncsp >= 2].index)
    df["in_set_X"] = df.SMILES_no_stereo.isin(crossed)
    alt = "Column_std" if key == "chemistry_group" else "chemistry_group"
    ncsp_alt = df.groupby("SMILES_no_stereo")[alt].nunique()
    say(f"\n[7] Set X keyed on {key}: {len(crossed):,} constitutions, "
        f"{int(df.in_set_X.sum()):,} rows")
    say(f"    (keyed on {alt} it would be {(ncsp_alt >= 2).sum():,} "
        f"constitutions -- particle-size variants are not a CSP contrast)")

    holdout_groups = [g.strip() for g in args.holdout_csps.split(",") if g.strip()]
    df["in_holdout_csp"] = df.chemistry_group.isin(holdout_groups)
    say(f"    held-out CSP chemistry_groups {holdout_groups}: "
        f"{int(df.in_holdout_csp.sum()):,} rows")

    df["set_F"] = ~df.in_set_X & ~df.in_holdout_csp
    df["set_R"] = df.set_F & (df.RT_min >= args.rt_min)
    df["set_C"] = df.set_R & df.stereochemistry_class.ne(
        "has_unassigned_chiral_elements")
    df["has_assigned_stereo"] = df.stereochemistry_class.ne(
        "has_unassigned_chiral_elements").astype(int)
    for name in ("set_F", "set_R", "set_C"):
        sub = df[df[name]]
        say(f"    {name}: {len(sub):,} rows, "
            f"{sub.SMILES_canonical.nunique():,} structures, "
            f"{100*sub.z.mean():.1f}% positive")
    say(f"    Set X: {int(df.in_set_X.sum()):,} rows, "
        f"{100*df.loc[df.in_set_X, 'z'].mean():.1f}% positive "
        f"(expected lower than Set F -- a second column implies the first failed)")

    # ---- step 8: folds ----------------------------------------------------
    gcol = "split_group_connected_DOI_and_connectivity"
    train_pool = df[df.set_F]
    sizes = train_pool.groupby(gcol).size()
    assign = greedy_balanced_folds(sizes, args.n_folds)
    df["fold"] = df[gcol].map(assign).astype("Int64")
    df.loc[~df.set_F, "fold"] = pd.NA
    say(f"\n[8] {args.n_folds}-fold greedy size-balanced split on {gcol}")
    say(f"    {len(sizes):,} groups, largest {sizes.max():,} "
        f"({100*sizes.max()/len(train_pool):.2f}% of Set F)")
    fold_counts = df.loc[df.set_F, "fold"].value_counts().sort_index()
    for f, n in fold_counts.items():
        sub = df[df.set_F & df.fold.eq(f)]
        say(f"    fold {f}: {n:,} rows ({100*n/len(train_pool):.2f}%), "
            f"{100*sub.z.mean():.1f}% positive")
    leak = (df[df.set_F].groupby(gcol).fold.nunique() > 1).sum()
    say(f"    groups spanning more than one fold: {leak} (must be 0)")
    cross = df[df.set_F].groupby("SMILES_no_stereo").fold.nunique()
    say(f"    constitutions spanning more than one fold: {(cross > 1).sum():,} "
        f"(non-zero is acceptable only if they share no DOI)")

    df["composition_extrapolation_test"] = (
        df.modifier_pct_filled > args.composition_cutoff).astype(int)
    say(f"    composition extrapolation: "
        f"{int(df.loc[df.set_F, 'composition_extrapolation_test'].sum()):,} "
        f"test rows above {args.composition_cutoff:g}%")

    # ---- write ------------------------------------------------------------
    keep = [c for c in df.columns if c not in ("pair_key",)]
    dataset = df[keep]
    f_parquet = out_dir / "dataset_clean.parquet"
    dataset.to_parquet(f_parquet, index=False)
    csp.to_csv(out_dir / "csp_descriptors_by_column.csv", index=False,
             lineterminator="\n")
    csp_feat.to_csv(out_dir / "csp_descriptors_by_key.csv", index=False,
                  lineterminator="\n")
    scores.to_csv(out_dir / "eluent_pair_scores.csv", index=False,
                lineterminator="\n")
    loadings.to_csv(out_dir / "eluent_pca_loadings.csv", lineterminator="\n")
    struct = (dataset.loc[dataset.set_C, [
        "SMILES_canonical", "SMILES_no_stereo", "stereochemistry_class",
        "n_assigned_tetra_centers", "n_candidate_biaryl_atrop_axes",
        "possible_biaryl_atropisomer_flag", "chiral_centers_CIP", "HeavyAtoms"]]
        .drop_duplicates(subset="SMILES_canonical").reset_index(drop=True))
    struct.insert(0, "structure_id",
                  ["S%07d" % i for i in range(1, len(struct) + 1)])
    struct.to_csv(out_dir / "setC_structures.csv", index=False,
                 lineterminator="\n")
    say(f"\nwrote setC_structures.csv: {len(struct):,} unique structures "
        f"for script 02")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "config": vars(args),
        "constants": {
            "alpha_threshold": args.alpha_threshold,
            "y_threshold": thr,
            "alpha_secondary": args.alpha_secondary,
            "y_threshold_secondary": thr2,
            "reliability_R": 0.741,
            "reliability_R_range": [0.68, 0.87],
            "attainable_correlation_ceiling_sqrtR": 0.861,
            "measurement_noise_sd_lnalpha": 0.106,
            "accuracy_ceiling": 0.9485,
            "label_flip_rate": 0.0977,
            "RT_kcal_per_mol_298K": 0.5925,
        },
        "inputs": {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                   for p in (exp_path, lab_path, sol_path)},
        "audit": audit,
        "counts": {
            "rows_final": int(len(dataset)),
            "set_F": int(dataset.set_F.sum()),
            "set_R": int(dataset.set_R.sum()),
            "set_C": int(dataset.set_C.sum()),
            "set_X": int(dataset.in_set_X.sum()),
            "holdout_csp_rows": int(dataset.in_holdout_csp.sum()),
            "setC_structures": int(len(struct)),
            "csp_keys": int(dataset.csp_key.nunique()),
            "positives_set_F": int(dataset.loc[dataset.set_F, "z"].sum()),
        },
        "csp_features": CSP_FEATURES,
        "csp_descriptor_rank": int(rank),
        "eluent_pca": {**pca_meta,
                       "explained_variance_ratio":
                           loadings.explained_variance_ratio.tolist()},
        "holdout_csp_groups": holdout_groups,
        "set_x_key": key,
        "fold_assignment_sha256": hashlib.sha256(
            json.dumps({str(k): int(v) for k, v in sorted(assign.items())},
                       sort_keys=True).encode()).hexdigest(),
        "set_x_constitutions_sha256": hashlib.sha256(
            json.dumps(sorted(map(str, crossed))).encode()).hexdigest(),
        "split_lock_sha256": sha256_frame(
            dataset.sort_values("combined_record_uid"),
            ["combined_record_uid", "fold", "set_F", "set_R", "set_C",
             "in_set_X", "in_holdout_csp", "composition_extrapolation_test"]),
        "outputs": {},
    }
    for f in sorted(out_dir.glob("*")):
        if f.is_file() and f.name != "splits_manifest.json":
            manifest["outputs"][f.name] = {"sha256": sha256_file(f),
                                           "bytes": f.stat().st_size}
    (out_dir / "splits_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8",
        newline="\n")

    say("\n" + "=" * 78)
    say("SPLIT LOCK  " + manifest["split_lock_sha256"])
    say("Record that hash. Any later run that changes it has changed the split.")
    say("=" * 78)
    (out_dir / "01_report.txt").write_text("\n".join(PROSE), encoding="utf-8",
                                           newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
