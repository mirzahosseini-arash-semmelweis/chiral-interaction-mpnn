#!/usr/bin/env python3
"""
benchmark.py — one rung of the chiral HPLC ladder: a feature set x a task x a GBDT, evaluated group-aware.

Tasks
  cls  resolved_heuristic (d_t > 0.05) on Dataset A1. Optional --label-margin LO,HI drops LO < d_t < HI from
       TRAINING only; evaluation is always on the standard label over all rows (plus a margin-filtered view).
  rt   log(RT_max) on the A2 retention view (--rt-records paired|all; --rt-target log_rt_max|log_vr_max).
  dt   log(d_t) regression on A1, then scored as a classifier of resolved_heuristic (continuous chiral head).

Feature blocks (--blocks, comma-separated)
  ecfp            achiral ECFP4/2048 from the export's NPZ (via fingerprint_row_index_0based)
  chiral_ecfp     includeChirality=True on SMILES_canonical                    [featurize_mol.py]
  symchiral_ecfp  mirror-symmetrised, stereo-completed chiral ECFP              [featurize_mol.py]
  physchem        RDKit descriptors from the export
  csp             CSP_core / backbone / selector / attachment (categorical)
  eluent          Eluent_family / class (categorical) + modifier_pct + flow_rate
  stereo_flags    dataset's structural stereo counts incl. atropisomer flags (whitelisted)
  stereo_env      stereo-element block incl. axial/planar detection           [featurize_mol.py]
  rem3di          mirror-symmetrised Rem3Di descriptors                       [featurize_rem3di.py]

Evaluation
  * exact-duplicate measurements collapsed (--dedupe exact)
  * groups: --group auto|connected|connectivity|doi|scaffold (auto = connected unless one component is too big)
  * locked holdout: groups assigned by hash(salt|group) -> identical across runs, tasks and feature sets
  * dev set: StratifiedGroupKFold CV; early stopping on an inner group split of each training fold
  * all encoding (categorical vocabularies), thresholding and n_estimators chosen on dev only
  * holdout model refit on all dev rows with n_estimators = median CV best iteration
  * metrics with group-cluster bootstrap 95% CIs; per-source and per-CSP diagnostics; block-level gain shares

Usage
  python benchmark.py --data-dir /path/to/export --feat-dir features --task cls \
      --blocks ecfp,physchem,csp,eluent --run-name L1_cls
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ALL_BLOCKS = ["ecfp", "chiral_ecfp", "symchiral_ecfp", "physchem", "csp", "eluent", "stereo_flags",
              "stereo_env", "rem3di", "rem3di_even"]


# ======================================================================================================
# feature construction
def _unpack(packed, n_bits):
    return np.unpackbits(packed, axis=1)[:, :n_bits]


def build_features(df, blocks, data_dir, feat_dir, log):
    parts, cats, schema = [], [], {}

    def add(name, frame, cat=()):
        frame = frame.reset_index(drop=True)
        schema[name] = list(frame.columns)
        parts.append(frame)
        cats.extend(cat)

    for b in blocks:
        if b == "ecfp":
            z = np.load(C.find_file(data_dir, "ecfp4_unique_molecules_joined_packed.npz"))
            bits = _unpack(z["packed_bits"], 2048)
            idx = df["fingerprint_row_index_0based"].astype(int).values
            if idx.max() >= len(bits):
                sys.exit("fingerprint_row_index_0based out of range for the ECFP NPZ — wrong NPZ?")
            add(b, pd.DataFrame(bits[idx], columns=[f"ecfp_{i}" for i in range(2048)]))
        elif b in ("chiral_ecfp", "symchiral_ecfp"):
            z = np.load(os.path.join(feat_dir, f"{b}.npz"), allow_pickle=True)
            keys = pd.Series(np.arange(len(z["keys"])), index=z["keys"])
            pos = df["SMILES_canonical"].map(keys)
            miss = int(pos.isna().sum())
            if miss:
                log(f"  WARNING {b}: {miss:,} rows not featurised -> all-zero bits (re-run featurize_mol.py?)")
            meta = json.loads(str(z["meta"]))
            nb = int(meta.get("n_bits", 2048))
            bits = _unpack(z["packed_bits"], nb)
            mat = np.zeros((len(df), nb), np.uint8)
            ok = pos.notna().values
            mat[ok] = bits[pos[ok].astype(int).values]
            pre = "cecfp" if b == "chiral_ecfp" else "secfp"
            names = [f"{pre}_{i}" for i in range(2048)] + [f"relconf_{i}" for i in range(nb - 2048)]
            add(b, pd.DataFrame(mat, columns=names))
        elif b == "physchem":
            add(b, df[C.PHYSCHEM_COLS].apply(pd.to_numeric, errors="coerce").astype(np.float32))
        elif b == "csp":
            add(b, df[C.CSP_COLS].astype("string"), cat=C.CSP_COLS)
        elif b == "eluent":
            f = pd.concat([df[C.ELUENT_CAT_COLS].astype("string"),
                           df[C.ELUENT_NUM_COLS].apply(pd.to_numeric, errors="coerce").astype(np.float32)], axis=1)
            add(b, f, cat=C.ELUENT_CAT_COLS)
        elif b == "stereo_flags":
            have = [c for c in C.STEREO_FLAG_COLS if c in df.columns]
            missing = sorted(set(C.STEREO_FLAG_COLS) - set(have))
            if missing:
                log(f"  stereo_flags: not in export, skipped: {missing}")
            f = df[have].replace({"True": 1, "False": 0, True: 1, False: 0})
            add(b, f.apply(pd.to_numeric, errors="coerce").astype(np.float32).add_prefix("flag_"))
        elif b in ("stereo_env", "rem3di", "rem3di_even"):
            path = os.path.join(feat_dir, "rem3di.parquet" if b == "rem3di_even" else f"{b}.parquet")
            if not os.path.exists(path):
                sys.exit(f"{path} missing — run {'featurize_mol.py' if b == 'stereo_env' else 'featurize_rem3di.py'}")
            t = pd.read_parquet(path)
            key = "SMILES_no_stereo"
            m = df[[key]].merge(t, on=key, how="left", validate="many_to_one")
            cols = [c for c in t.columns if c != key and not c.startswith("_")]
            if b == "rem3di_even":           # reflection-even part only (the odd part is noise if the chiral path is off)
                cols = [c for c in cols if c.startswith("r3d_even_")]
                t = t[[key] + cols]
            miss = int(m[cols[0]].isna().sum())
            if miss:
                log(f"  {b}: {miss:,} rows without features (left as NaN)")
            add(b, m[cols].astype(np.float32))
        else:
            sys.exit(f"unknown block {b}; choose from {ALL_BLOCKS}")
    X = pd.concat(parts, axis=1)
    C.assert_no_leakage(X.columns)
    if X.columns.duplicated().any():
        sys.exit(f"duplicated feature names: {X.columns[X.columns.duplicated()].tolist()[:10]}")
    return X, cats, schema


def encode_cats(X_tr, X_ev_list, cats, model):
    """Fit categorical vocabularies on the TRAINING rows only; unseen categories -> missing."""
    X_tr = X_tr.copy()
    outs = [x.copy() for x in X_ev_list]
    for c in cats:
        if model == "lgbm":
            vocab = sorted(X_tr[c].dropna().unique().tolist())
            X_tr[c] = pd.Categorical(X_tr[c], categories=vocab)
            for o in outs:
                o[c] = pd.Categorical(o[c].where(o[c].isin(vocab)), categories=vocab)
        else:
            X_tr[c] = X_tr[c].fillna("__NA__").astype(str)
            for o in outs:
                o[c] = o[c].fillna("__NA__").astype(str)
    return X_tr, outs


# ======================================================================================================
# models
def make_model(model, is_cls, n_estimators, args, early_stopping=True):
    if model == "lgbm":
        import lightgbm as lgb
        params = dict(n_estimators=n_estimators, learning_rate=args.lr, num_leaves=63, min_child_samples=30,
                      colsample_bytree=args.colsample, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                      random_state=args.seed, n_jobs=args.n_jobs, verbose=-1)
        if args.device == "gpu":
            params["device_type"] = "gpu"
        if is_cls and args.class_weight == "balanced":
            params["class_weight"] = "balanced"
        return lgb.LGBMClassifier(**params) if is_cls else lgb.LGBMRegressor(**params)
    from catboost import CatBoostClassifier, CatBoostRegressor
    params = dict(iterations=n_estimators, learning_rate=args.lr, depth=8, l2_leaf_reg=3, random_seed=args.seed,
                  verbose=0, thread_count=args.n_jobs, allow_writing_files=False,
                  task_type="GPU" if args.device == "gpu" else "CPU")
    if early_stopping:
        params["od_type"], params["od_wait"] = "Iter", args.early_stop
    if is_cls:
        if args.class_weight == "balanced":
            params["auto_class_weights"] = "Balanced"
        return CatBoostClassifier(loss_function="Logloss", **params)
    return CatBoostRegressor(loss_function="RMSE", **params)


def fit(model_name, m, Xtr, ytr, cats, Xes=None, yes=None, early_stop=200):
    if model_name == "lgbm":
        import lightgbm as lgb
        import inspect
        kw = {}
        if Xes is not None:
            kw = dict(callbacks=[lgb.early_stopping(early_stop, verbose=False)])
            if "eval_X" in inspect.signature(m.fit).parameters:      # LightGBM >= 4.7
                kw.update(eval_X=(Xes,), eval_y=(yes,))
            else:
                kw.update(eval_set=[(Xes, yes)])
        m.fit(Xtr, ytr, **kw)
        return m, (m.best_iteration_ or m.n_estimators) if Xes is not None else m.n_estimators
    from catboost import Pool
    tr = Pool(Xtr, ytr, cat_features=cats)
    es = Pool(Xes, yes, cat_features=cats) if Xes is not None else None
    m.fit(tr, eval_set=es, use_best_model=Xes is not None)
    return m, (m.get_best_iteration() + 1) if Xes is not None else m.tree_count_


def predict(m, X, is_cls):
    return m.predict_proba(X)[:, 1] if is_cls else m.predict(X)


def importance(model_name, m, cols):
    if model_name == "lgbm":
        g = m.booster_.feature_importance(importance_type="gain")
    else:
        g = m.get_feature_importance()
    return pd.DataFrame({"feature": cols, "gain": g}).sort_values("gain", ascending=False)


# ======================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--feat-dir", default="features")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--task", choices=["cls", "rt", "dt", "reg"], required=True)
    ap.add_argument("--target", choices=["log_kgm", "log_alpha", "log_dt", "log_rt_max"],
                    help="reg only: reconstructed target from build_targets.py")
    ap.add_argument("--targets-file", default=os.path.join("targets", "targets.parquet"))
    ap.add_argument("--rows", choices=["k1_ok", "all"], default="k1_ok",
                    help="reg only: k1_ok = same rows for every target (needed to compose heads)")
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--model", choices=["lgbm", "catboost"], default="lgbm")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--group", choices=["auto", "connected", "connectivity", "doi", "scaffold"], default="auto")
    ap.add_argument("--max-group-frac", type=float, default=0.10,
                    help="auto: fall back to connectivity groups if one connected component exceeds this share")
    ap.add_argument("--holdout-frac", type=float, default=0.20)
    ap.add_argument("--holdout-salt", default="holdout-v1", help="change only to draw a NEW locked holdout")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dedupe", choices=["exact", "none"], default="exact")
    ap.add_argument("--label-margin", default=None, help="cls only, e.g. 0.03,0.08 (training labels only)")
    ap.add_argument("--rt-records", choices=["paired", "all"], default="paired")
    ap.add_argument("--rt-target", choices=["log_rt_max", "log_vr_max"], default="log_rt_max")
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--colsample", type=float, default=0.3)
    ap.add_argument("--max-trees", type=int, default=5000)
    ap.add_argument("--early-stop", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-rows", type=int, default=None, help="smoke tests: subsample whole groups")
    args = ap.parse_args()

    t0 = time.time()
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    logf = open(os.path.join(run_dir, "log.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")

    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    is_cls = args.task == "cls"
    log(f"== {args.run_name}: task={args.task} blocks={blocks} model={args.model}")
    rdkit_v = C.check_rdkit() if args.group == "scaffold" or any("ecfp" in b and b != "ecfp" for b in blocks) else None

    # ---------- data
    if args.task == "reg":
        if not args.target:
            sys.exit("--task reg needs --target")
        df = C.load_reg_task(args.data_dir, args.targets_file, args.target, args.rows, log=log)
    else:
        df = C.load_task(args.data_dir, args.task, args.rt_records, args.rt_target, log=log)
    log(f"  loaded {len(df):,} rows")
    n_dup = 0
    if args.dedupe == "exact":
        df, n_dup = C.dedupe(df, log)
    groups, group_used, group_info = C.resolve_groups(df, args.group, args.max_group_frac, log)
    if args.max_rows and len(df) > args.max_rows:
        keep_g = pd.Series(groups.unique()).sample(frac=1, random_state=args.seed)
        cum = groups.value_counts().reindex(keep_g).cumsum()
        sel = groups.isin(cum[cum <= args.max_rows].index)
        df, groups = df[sel].reset_index(drop=True), groups[sel].reset_index(drop=True)
        log(f"  --max-rows: subsampled to {len(df):,} rows")
    hold = C.hash_holdout(groups, args.holdout_frac, args.holdout_salt)
    log(f"  holdout ({group_used} groups, salt={args.holdout_salt}): {hold.sum():,} rows ({hold.mean():.1%}), "
        f"{groups[hold].nunique():,} groups")

    X, cats, schema = build_features(df, blocks, args.data_dir, args.feat_dir, log)
    log(f"  features: {X.shape[1]:,} ({', '.join(f'{k}={len(v)}' for k, v in schema.items())})")
    y = df["y"].values.astype(float)
    if is_cls:
        y = y.astype(int)

    # training-label mask (margin) — evaluation always uses all rows and standard labels
    train_ok = np.ones(len(df), bool)
    margin = None
    if args.label_margin:
        if not is_cls:
            sys.exit("--label-margin applies to --task cls only")
        lo, hi = (float(x) for x in args.label_margin.split(","))
        if not lo < C.DT_THRESHOLD < hi:
            sys.exit(f"margin must bracket {C.DT_THRESHOLD}")
        margin = (lo, hi)
        train_ok = ~((df["dt"] > lo) & (df["dt"] < hi)).values
        log(f"  label margin {margin}: {(~train_ok).sum():,} ambiguous rows excluded from TRAINING only")

    dev_idx = np.flatnonzero(~hold)
    ho_idx = np.flatnonzero(hold)
    folds = C.cv_folds(y[dev_idx], groups.values[dev_idx], args.n_folds, args.seed, is_cls)

    # ---------- CV on dev
    from sklearn.model_selection import GroupShuffleSplit
    oof = np.full(len(df), np.nan)
    fold_of = np.full(len(df), -1)
    best_iters, fold_scores = [], []
    for k, (tr_rel, va_rel) in enumerate(folds):
        tr, va = dev_idx[tr_rel], dev_idx[va_rel]
        tr = tr[train_ok[tr]]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed + k)
        fit_rel, es_rel = next(gss.split(tr, groups=groups.values[tr]))
        fit_i, es_i = tr[fit_rel], tr[es_rel]
        Xf, (Xe, Xv) = encode_cats(X.iloc[fit_i], [X.iloc[es_i], X.iloc[va]], cats, args.model)
        m = make_model(args.model, is_cls, args.max_trees, args)
        m, bi = fit(args.model, m, Xf, y[fit_i], cats, Xe, y[es_i], args.early_stop)
        oof[va] = predict(m, Xv, is_cls)
        fold_of[va] = k
        best_iters.append(int(bi))
        sc = (C.cls_metrics(y[va], oof[va], 0.5).get("roc_auc", np.nan) if is_cls
              else C.reg_metrics(y[va], oof[va])["rmse"])
        fold_scores.append(sc)
        log(f"  fold {k}: n_train={len(fit_i):,} n_val={len(va):,} best_iter={bi} "
            f"{'AUC' if is_cls else 'RMSE'}={sc:.4f}")
    n_final = max(50, int(np.median(best_iters)))

    # ---------- threshold from dev OOF, then refit on all dev rows and score the locked holdout
    dev_pred = oof[dev_idx]
    res = {"run_name": args.run_name, "args": vars(args), "versions": C.versions(), "rdkit_checked": rdkit_v,
           "n_rows": int(len(df)), "n_dev": int(len(dev_idx)), "n_holdout": int(len(ho_idx)),
           "n_duplicates_collapsed": n_dup, "group_used": group_used, "group_stats": group_info,
           "n_features": int(X.shape[1]), "features_per_block": {k: len(v) for k, v in schema.items()},
           "best_iters": best_iters, "n_estimators_final": n_final,
           "cv_fold_scores": [round(float(s), 4) for s in fold_scores],
           "cv_mean": round(float(np.mean(fold_scores)), 4), "cv_sd": round(float(np.std(fold_scores)), 4)}

    tr_all = dev_idx[train_ok[dev_idx]]
    Xtr, (Xho,) = encode_cats(X.iloc[tr_all], [X.iloc[ho_idx]], cats, args.model)
    m = make_model(args.model, is_cls, n_final, args, early_stopping=False)
    m, _ = fit(args.model, m, Xtr, y[tr_all], cats)
    p_ho = predict(m, Xho, is_cls)
    g_ho = groups.values[ho_idx]

    if args.task in ("cls", "dt"):
        y_cls = df["y_cls"].values.astype(int)
        # dt task: predicted log(d_t) used as the score; natural threshold = log(0.05)
        thr = C.youden_threshold(y_cls[dev_idx], dev_pred)
        res["threshold_from_dev_oof"] = round(thr, 4)
        res["dev_oof"] = C.cls_metrics(y_cls[dev_idx], dev_pred, thr)
        res["holdout"] = C.cls_metrics(y_cls[ho_idx], p_ho, thr)
        if is_cls:
            res["holdout_at_0.5"] = C.cls_metrics(y_cls[ho_idx], p_ho, 0.5)
            C.reliability_table(y_cls[ho_idx], p_ho).to_csv(os.path.join(run_dir, "reliability_holdout.csv"), index=False)
        else:
            res["holdout_at_log0.05"] = C.cls_metrics(y_cls[ho_idx], p_ho, float(np.log(C.DT_THRESHOLD)))
            res["holdout_regression"] = C.reg_metrics(y[ho_idx], p_ho)
            res["dev_oof_regression"] = C.reg_metrics(y[dev_idx], dev_pred)
            res["note"] = "dt: probabilistic metrics (brier/ece) are not meaningful for a log(d_t) score"
        res["holdout_ci95"] = C.cluster_bootstrap(
            y_cls[ho_idx], p_ho, g_ho, lambda a, b: C.cls_metrics(a, b, thr),
            ["roc_auc", "pr_auc_pos", "pr_auc_neg", "balanced_accuracy", "brier", "mcc"], args.n_boot, args.seed)
        if margin:
            mk = ((df["dt"].values[ho_idx] <= margin[0]) | (df["dt"].values[ho_idx] >= margin[1]))
            res["holdout_margin_filtered"] = C.cls_metrics(y_cls[ho_idx][mk], p_ho[mk], thr)
        diag_fn = lambda a, b: C.cls_metrics(a, b, thr)  # noqa: E731
        diag_y = y_cls
        diag_keys = ["n", "prevalence_pos", "roc_auc", "pr_auc_neg", "balanced_accuracy"]
    else:
        res["dev_oof"] = C.reg_metrics(y[dev_idx], dev_pred)
        res["holdout"] = C.reg_metrics(y[ho_idx], p_ho)
        res["holdout_ci95"] = C.cluster_bootstrap(y[ho_idx], p_ho, g_ho, C.reg_metrics, ["rmse", "mae", "r2", "spearman"],
                                                  args.n_boot, args.seed)
        diag_fn, diag_y = C.reg_metrics, y
        diag_keys = ["n", "rmse", "r2", "spearman"]

    # ---------- diagnostics (never predictors): by source and by CSP
    res["holdout_by_source"] = {}
    if "source_provenance" in df.columns:
        src_ho = df["source_provenance"].astype(str).values[ho_idx]
        for s in np.unique(src_ho):
            mk = src_ho == s
            if mk.sum() >= 30:
                mm = diag_fn(diag_y[ho_idx][mk], p_ho[mk])
                res["holdout_by_source"][s] = {k: mm.get(k) for k in diag_keys}
    by_csp = []
    csp_ho = df["CSP_core"].astype(str).values[ho_idx]
    for c in pd.Series(csp_ho).value_counts().head(15).index:
        mk = csp_ho == c
        if mk.sum() >= 30:
            mm = diag_fn(diag_y[ho_idx][mk], p_ho[mk])
            by_csp.append({"CSP_core": c, **{k: mm.get(k) for k in diag_keys}})
    pd.DataFrame(by_csp).to_csv(os.path.join(run_dir, "holdout_by_csp.csv"), index=False)

    # ---------- importance and block shares
    imp = importance(args.model, m, list(X.columns))
    col2block = {c: b for b, cols in schema.items() for c in cols}
    imp["block"] = imp["feature"].map(col2block)
    imp.to_csv(os.path.join(run_dir, "feature_importance.csv"), index=False)
    share = imp.groupby("block")["gain"].sum()
    res["gain_share_by_block"] = {k: round(float(v / max(share.sum(), 1e-12)), 4) for k, v in share.items()}

    # ---------- artifacts
    split = pd.DataFrame({"combined_record_uid": df["combined_record_uid"], "group": groups.values,
                          "split": np.where(hold, "holdout", "dev"), "cv_fold": fold_of,
                          "used_for_training": train_ok & ~hold})
    split.to_csv(os.path.join(run_dir, "splits.csv"), index=False)
    pd.DataFrame({"combined_record_uid": df["combined_record_uid"].values[dev_idx], "y": y[dev_idx],
                  "oof_pred": dev_pred, "cv_fold": fold_of[dev_idx]}).to_csv(os.path.join(run_dir, "oof_dev.csv"), index=False)
    pd.DataFrame({"combined_record_uid": df["combined_record_uid"].values[ho_idx], "y": y[ho_idx], "pred": p_ho,
                  "group": g_ho, "source_provenance": df.get("source_provenance", pd.Series([""] * len(df))).values[ho_idx]}
                 ).to_csv(os.path.join(run_dir, "holdout_predictions.csv"), index=False)
    C.dump_json(schema, os.path.join(run_dir, "feature_schema.json"))
    if args.model == "lgbm":
        m.booster_.save_model(os.path.join(run_dir, "model_final.txt"))
    else:
        m.save_model(os.path.join(run_dir, "model_final.cbm"))
    res["runtime_s"] = round(time.time() - t0, 1)
    C.dump_json(res, os.path.join(run_dir, "metrics.json"))
    _append_summary(args, res)

    h = res["holdout"]
    if args.task in ("rt", "reg"):
        log(f"== holdout: RMSE {h['rmse']} (CI {res['holdout_ci95'].get('rmse')}), R2 {h['r2']}, "
            f"Spearman {h['spearman']} | baseline RMSE {h['rmse_predict_mean_baseline']}")
    else:
        tail = (f"Brier {h.get('brier')}, ECE {h.get('ece')}" if is_cls else
                f"log(d_t) RMSE {res['holdout_regression']['rmse']}, Spearman {res['holdout_regression']['spearman']}")
        log(f"== holdout: ROC-AUC {h.get('roc_auc')} (CI {res['holdout_ci95'].get('roc_auc')}), "
            f"PR-AUC(neg) {h.get('pr_auc_neg')} [neg prevalence {round(1 - h['prevalence_pos'], 3)}], "
            f"BA {h.get('balanced_accuracy')}, {tail}")
    log(f"   gain share by block: {res['gain_share_by_block']}")
    log(f"   wrote {run_dir}/ in {res['runtime_s']}s")


def _append_summary(args, res):
    h = res["holdout"]
    ci = res["holdout_ci95"]
    row = {"run_name": args.run_name, "task": args.task, "blocks": args.blocks, "model": args.model,
           "group": res["group_used"], "label_margin": args.label_margin, "rt_target": args.rt_target if args.task == "rt" else "",
           "target": args.target if args.task == "reg" else "",
           "n_dev": res["n_dev"], "n_holdout": res["n_holdout"], "n_features": res["n_features"],
           "cv_mean": res["cv_mean"], "cv_sd": res["cv_sd"]}
    if args.task in ("rt", "reg"):
        row.update({"ho_rmse": h["rmse"], "ho_rmse_ci": ci.get("rmse"), "ho_r2": h["r2"], "ho_spearman": h["spearman"]})
    else:
        row.update({"ho_roc_auc": h.get("roc_auc"), "ho_roc_auc_ci": ci.get("roc_auc"), "ho_pr_auc_neg": h.get("pr_auc_neg"),
                    "ho_pr_auc_pos": h.get("pr_auc_pos"), "ho_bal_acc": h.get("balanced_accuracy"),
                    "ho_brier": h.get("brier"), "ho_mcc": h.get("mcc"), "neg_prevalence": round(1 - h["prevalence_pos"], 4)})
    row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = os.path.join(args.out_dir, "summary.csv")
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    main()
