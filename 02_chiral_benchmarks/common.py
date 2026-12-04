"""
common.py — shared data loading, leakage guards, group-aware splitting and metrics for the chiral HPLC benchmark.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

DT_THRESHOLD = 0.05      # resolved_heuristic definition: d_t > 0.05
DT_FLOOR = 1e-3          # log(d_t) floor for co-eluting pairs

# ---------------------------------------------------------------------------------------------------------
# Leakage guard. README §4 + annotation-status columns, which encode HOW a record was written down
# (and therefore its source database) rather than the molecule. Nothing matching these may become a predictor.
FORBIDDEN_EXACT = {
    "RT1", "RT2", "RT_min", "RT_max", "RT_mean", "RT_absolute_difference", "normalized_ret_diff",
    "log_normalized_ret_diff", "ml_label", "resolved_heuristic", "ml_A_label", "DOI", "DOI_normalized",
    "source_provenance", "source", "combined_record_uid", "molecule_id_joined", "fingerprint_row_index_0based",
    "incremental_category", "split_group_connectivity", "split_group_DOI", "split_group_connected_DOI_and_connectivity",
    "ml_A_n_observed_RT", "ml_A_retention_record_type", "ml_A_binary_label_available", "match_confidence",
    # annotation-status proxies (differ between ChirSepDB and QGeo records of the same molecule)
    "SMILES_has_explicit_stereo", "stereochemistry_class", "n_assigned_tetra_centers", "n_unassigned_tetra_centers",
    "chiral_centers_CIP", "n_rdkit_annotated_atrop_axes", "n_assigned_EZ_bonds", "n_unassigned_EZ_bonds",
}
FORBIDDEN_PREFIX = ("ml_A_RT_observed", "ml_A_log_RT", "qgeo__", "chirsep__", "QGeo_", "split_group")


def assert_no_leakage(cols):
    bad = [c for c in cols if c in FORBIDDEN_EXACT or c.startswith(FORBIDDEN_PREFIX)]
    if bad:
        raise RuntimeError(f"LEAKAGE GUARD: forbidden columns in feature matrix: {bad[:20]}")


# Whitelisted structural stereo flags from the experiments file (connectivity-derived, annotation-independent)
STEREO_FLAG_COLS = ["n_potential_tetra_centers", "n_candidate_biaryl_atrop_axes", "n_potential_atrop_axes",
                    "possible_biaryl_atropisomer_flag", "n_potential_EZ_bonds", "no_chiral_element_found_by_rdkit"]
PHYSCHEM_COLS = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings", "AromaticRings", "FractionCSP3",
                 "HeavyAtoms", "FormalCharge"]
CSP_COLS = ["CSP_core", "CSP_backbone", "CSP_selector", "CSP_attachment"]
ELUENT_CAT_COLS = ["Eluent_family", "Eluent_class"]
ELUENT_NUM_COLS = ["modifier_pct", "flow_rate"]


# ---------------------------------------------------------------------------------------------------------
def check_rdkit(min_version=(2024, 3)):
    """Your requirements.txt pins BOTH rdkit==2025.9.1 and rdkit-pypi==2022.9.5; they install the same module."""
    import rdkit
    v = tuple(int(x) for x in rdkit.__version__.split(".")[:2])
    try:
        from importlib.metadata import distributions
        names = {d.metadata["Name"].lower() for d in distributions()}
        if "rdkit-pypi" in names and "rdkit" in names:
            warnings.warn("Both 'rdkit' and 'rdkit-pypi' are installed and overwrite each other. Fix with:\n"
                          "  pip uninstall -y rdkit-pypi && pip install --force-reinstall --no-deps rdkit==2025.9.1")
    except Exception:
        pass
    if v < min_version:
        sys.exit(f"RDKit {rdkit.__version__} is too old (need >= {min_version[0]}.{min_version[1]:02d}); "
                 "probably rdkit-pypi shadowing rdkit — see the fix above.")
    return rdkit.__version__


def find_file(data_dir, name, required=True):
    for cand in [os.path.join(data_dir, "ml_ready", name), os.path.join(data_dir, name),
                 os.path.join(data_dir, "..", name)]:
        if os.path.exists(cand):
            return os.path.normpath(cand)
    if required:
        sys.exit(f"cannot find {name} under {data_dir} (looked in ./ml_ready, ., ..)")
    return None


def _read(path, **kw):
    return pd.read_csv(path, low_memory=False, dtype={"SMILES_no_stereo": str, "SMILES_canonical": str,
                                                      "combined_record_uid": str}, **kw)


def _merge_1to1(a, b, name):
    n0 = len(a)
    if b["combined_record_uid"].duplicated().any():
        raise RuntimeError(f"{name}: duplicated combined_record_uid")
    out = a.merge(b, on="combined_record_uid", how="left", validate="one_to_one", suffixes=("", f"__{name}"))
    assert len(out) == n0
    return out


# ---------------------------------------------------------------------------------------------------------
def load_task(data_dir, task, rt_records="paired", rt_target="log_rt_max", log=print):
    """
    Return a frame with: combined_record_uid, SMILES_no_stereo, SMILES_canonical, fingerprint_row_index_0based,
    raw feature columns, whitelisted stereo flags, split-group columns, source_provenance, `y` (task target),
    `y_cls` (standard binary label where defined) and `dt` (normalised retention difference where defined).
    """
    exp_want = {"combined_record_uid", "SMILES_canonical", "RT1", "RT2", *STEREO_FLAG_COLS}
    if task in ("cls", "dt"):
        feats = _read(find_file(data_dir, "ml_A_features_no_target_leakage.csv"))
        labels = _read(find_file(data_dir, "ml_A_labels_and_split_groups.csv"))
        lookup = _read(find_file(data_dir, "ml_A_fingerprint_lookup.csv"))
        exp = _read(find_file(data_dir, "ml_A_resolved_heuristic_experiments.csv"), usecols=lambda c: c in exp_want)
    else:
        a2 = find_file(data_dir, "ml_A_retention_features_no_target_leakage.csv", required=False)
        if a2 is None:
            log("WARNING: A2 retention view not found; using A1 paired records for the RT head")
            return load_task(data_dir, "cls", log=log).pipe(_rt_from_a1, rt_target, log)
        feats = _read(a2)
        labels = _read(find_file(data_dir, "ml_A_retention_labels_and_split_groups.csv"))
        lookup = _read(find_file(data_dir, "ml_A_retention_fingerprint_lookup.csv"))
        exp_path = find_file(data_dir, "ml_A_retention_experiments.csv", required=False)
        exp = _read(exp_path, usecols=lambda c: c in exp_want) if exp_path else None

    df = feats
    lab_keep = [c for c in labels.columns if c not in df.columns or c == "combined_record_uid"]
    df = _merge_1to1(df, labels[lab_keep], "labels")
    lk = lookup[["combined_record_uid", "fingerprint_row_index_0based"]]
    df = _merge_1to1(df, lk, "lookup")
    if exp is not None:
        exp = exp[[c for c in exp.columns if c not in df.columns or c == "combined_record_uid"]]
        df = _merge_1to1(df, exp, "experiments")
    if "SMILES_canonical" not in df.columns:
        df["SMILES_canonical"] = np.nan
    miss = df["SMILES_canonical"].isna().sum()
    if miss:
        log(f"  {miss:,} rows lack SMILES_canonical -> using SMILES_no_stereo for chiral ECFP blocks")
    df["SMILES_canonical"] = df["SMILES_canonical"].fillna(df["SMILES_no_stereo"])

    if task in ("cls", "dt"):
        r1, r2 = df["RT1"].astype(float), df["RT2"].astype(float)
        df["dt"] = (r2 - r1).abs() / (r1 + r2)
        df["y_cls"] = df["resolved_heuristic"].astype(int)
        recomputed = (df["dt"] > DT_THRESHOLD).astype(int)
        mism = int((recomputed != df["y_cls"]).sum())
        if mism:
            log(f"  WARNING: {mism} rows where resolved_heuristic != 1[d_t > {DT_THRESHOLD}] recomputed from RT1/RT2")
        df["y"] = df["y_cls"] if task == "cls" else np.log(np.maximum(df["dt"], DT_FLOOR))
        df["_dedupe_t1"], df["_dedupe_t2"] = np.minimum(r1, r2), np.maximum(r1, r2)
    else:
        if rt_records == "paired":
            n0 = len(df)
            if "ml_A_n_observed_RT" not in df.columns:
                sys.exit("A2 labels lack ml_A_n_observed_RT; cannot separate paired records from singletons")
            df = df[pd.to_numeric(df["ml_A_n_observed_RT"], errors="coerce") == 2].copy()
            log(f"  RT head on paired records only: {len(df):,} of {n0:,} (singleton RT_max is not a verified later peak)")
        rtmax = df["ml_A_RT_observed_max"].astype(float)
        df = _set_rt_target(df, rtmax, rt_target, log)
        df["_dedupe_t1"], df["_dedupe_t2"] = df["ml_A_RT_observed_min"], rtmax
        if "resolved_heuristic" in df.columns:
            df["y_cls"] = df["resolved_heuristic"]
    return df.reset_index(drop=True)


def load_reg_task(data_dir, targets_file, target, rows="k1_ok", log=print):
    """A1 paired records + a reconstructed target from build_targets.py. With rows='k1_ok' every target is
    fitted on the same rows, so heads are comparable row-for-row and can be composed (compose_resolution.py)."""
    df = load_task(data_dir, "cls", log=log)
    t = pd.read_parquet(targets_file)
    if target not in t.columns:
        sys.exit(f"target {target} not in {targets_file}; have {list(t.columns)}")
    t = t[["combined_record_uid", target, "k1_ok"]].rename(columns={target: "_target"})
    df = _merge_1to1(df, t, "targets")
    n0 = len(df)
    keep = np.isfinite(df["_target"].astype(float))
    if rows == "k1_ok":
        keep &= df["k1_ok"].fillna(False).astype(bool)
    df = df[keep].copy()
    log(f"  target {target}: {len(df):,} of {n0:,} rows (rows={rows})")
    df["y"] = df["_target"].astype(float)
    return df.drop(columns=["_target"]).reset_index(drop=True)


def _set_rt_target(df, rtmax, rt_target, log):
    if rt_target == "log_rt_max":
        df["y"] = np.log(rtmax)
    elif rt_target == "log_vr_max":           # log retention volume = log(RT * F): removes the trivial 1/F dependence
        f = pd.to_numeric(df["flow_rate"], errors="coerce")
        ok = (f > 0) & (rtmax > 0)
        log(f"  log_vr_max: dropping {(~ok).sum():,} rows without positive flow")
        df = df[ok].copy()
        df["y"] = np.log(rtmax[ok] * f[ok])
    else:
        raise ValueError(rt_target)
    bad = ~np.isfinite(df["y"])
    if bad.any():
        log(f"  dropping {bad.sum()} rows with non-finite RT target")
        df = df[~bad].copy()
    return df


def _rt_from_a1(df, rt_target, log):
    rtmax = df[["RT1", "RT2"]].astype(float).max(axis=1)
    return _set_rt_target(df, rtmax, rt_target, log).reset_index(drop=True)


DEDUPE_KEY = ["SMILES_no_stereo", *CSP_COLS, *ELUENT_CAT_COLS, *ELUENT_NUM_COLS, "_dedupe_t1", "_dedupe_t2"]


def dedupe(df, log=print):
    """Collapse rows that are the same measurement: identical connectivity, CSP, eluent, flow and RT pair.
    (e.g. one experiment stored once with and once without stereo annotation, or reported in two DOIs)."""
    key = df[DEDUPE_KEY].astype(str).agg("|".join, axis=1)
    df = df.assign(_k=key).sort_values("combined_record_uid")
    n_dup = df["_k"].duplicated().sum()
    out = df.drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
    log(f"  dedupe: collapsed {n_dup:,} exact-duplicate measurements -> {len(out):,} rows")
    return out, int(n_dup)


# ---------------------------------------------------------------------------------------------------------
GROUP_COLS = {"connected": "split_group_connected_DOI_and_connectivity", "connectivity": "split_group_connectivity",
              "doi": "split_group_DOI"}


def murcko(smi):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return f"invalid:{smi}"
    s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    return s if s else f"acyclic:{smi}"


def group_stats(g):
    vc = g.value_counts()
    return {"n_groups": int(len(vc)), "largest_frac": round(float(vc.iloc[0] / len(g)), 4),
            "top5_sizes": [int(x) for x in vc.head(5)], "median_size": float(vc.median())}


def resolve_groups(df, group, max_group_frac, log=print):
    if group == "scaffold":
        uniq = df["SMILES_no_stereo"].drop_duplicates()
        mp = dict(zip(uniq, uniq.map(murcko)))
        return df["SMILES_no_stereo"].map(mp), "scaffold", {"scaffold": group_stats(df["SMILES_no_stereo"].map(mp))}
    stats = {k: group_stats(df[c].astype(str)) for k, c in GROUP_COLS.items() if c in df.columns}
    for k, v in stats.items():
        log(f"  groups[{k}]: {v}")
    if group == "auto":
        if stats.get("connected", {}).get("largest_frac", 1.0) <= max_group_frac:
            group = "connected"
        else:
            log(f"  AUTO: largest connected DOI+connectivity component holds "
                f"{stats.get('connected', {}).get('largest_frac', float('nan')):.1%} of rows (> {max_group_frac:.0%}); "
                "falling back to connectivity groups. Same-DOI records can then sit on both sides of the split, "
                "so metrics are optimistic relative to a DOI-disjoint test.")
            group = "connectivity"
    return df[GROUP_COLS[group]].astype(str), group, stats


def hash_holdout(groups, frac, salt):
    """Deterministic group-level holdout: the same group is held out in every run, task and feature set."""
    def h(x):
        return int(hashlib.md5(f"{salt}|{x}".encode()).hexdigest()[:12], 16) / 16 ** 12
    u = pd.Series(groups.unique())
    mp = dict(zip(u, u.map(h) < frac))
    return groups.map(mp).values.astype(bool)


def cv_folds(y, groups, n_folds, seed, is_cls):
    from sklearn.model_selection import StratifiedGroupKFold
    strat = y if is_cls else pd.qcut(pd.Series(y).rank(method="first"), q=min(5, len(y)), labels=False).values
    sgk = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(sgk.split(np.zeros(len(y)), strat, groups))


# ---------------------------------------------------------------------------------------------------------
def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def cls_metrics(y, p, thr):
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                                 confusion_matrix, f1_score, matthews_corrcoef, precision_score, roc_auc_score)
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yhat = (p >= thr).astype(int)
    out = {"n": int(len(y)), "prevalence_pos": round(float(y.mean()), 4), "threshold": round(float(thr), 4)}
    if len(np.unique(y)) < 2:
        return {**out, "note": "single class"}
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out.update({
        "roc_auc": roc_auc_score(y, p), "pr_auc_pos": average_precision_score(y, p),
        "pr_auc_neg": average_precision_score(1 - y, -p),
        "balanced_accuracy": balanced_accuracy_score(y, yhat), "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1), "precision": precision_score(y, yhat, zero_division=0),
        "npv": tn / max(tn + fn, 1), "f1": f1_score(y, yhat, zero_division=0), "mcc": matthews_corrcoef(y, yhat),
        "brier": brier_score_loss(y, np.clip(p, 0, 1)), "ece": ece(y, np.clip(p, 0, 1)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}})
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def reg_metrics(y, p):
    from scipy.stats import pearsonr, spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    res = y - p
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(res ** 2))), "mae": float(np.mean(np.abs(res))),
           "r2": float(1 - np.sum(res ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)),
           "spearman": float(spearmanr(y, p)[0]) if len(y) > 2 else np.nan,
           "pearson": float(pearsonr(y, p)[0]) if len(y) > 2 else np.nan,
           "rmse_predict_mean_baseline": float(np.std(y))}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability_table(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": int(m.sum()),
                     "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                     "obs_rate": float(np.asarray(y)[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def cluster_bootstrap(y, p, groups, fn, keys, n_boot=1000, seed=0):
    """95% CIs resampling GROUPS (rows within a group are not independent)."""
    rng = np.random.default_rng(seed)
    g = pd.Series(np.asarray(groups))
    idx_by_g = [np.asarray(ix) for ix in g.groupby(g).indices.values()]
    y, p = np.asarray(y), np.asarray(p)
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx_by_g), len(idx_by_g))
        ix = np.concatenate([idx_by_g[i] for i in pick])
        try:
            m = fn(y[ix], p[ix])
        except Exception:
            continue
        for k in keys:
            v = m.get(k)
            if isinstance(v, (int, float)) and np.isfinite(v):
                vals[k].append(v)
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in vals.items() if len(v) > 50}


def versions():
    import platform
    v = {"python": platform.python_version()}
    for mod in ["numpy", "pandas", "sklearn", "lightgbm", "catboost", "rdkit", "torch"]:
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


def dump_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)
