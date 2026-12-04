#!/usr/bin/env python
"""
05_baselines_and_holdout.py  --  the rest of the ladder.

Non-destructive: reads from --in-dir / --features / --train-dir, writes to
--out-dir.

Three jobs, each runnable alone:

  --baselines   rungs 0-3, the non-neural ladder, on the SAME folds as 04
                  0  majority class
                  1  Morgan r=3 512-bit chirality-on + CSP one-hot + eluent
                  2  the same with the 9 structural CSP descriptors instead
                  3  RDKit 2D descriptors only
                Rung 2 against rung 1 is the test of whether a structural CSP
                representation beats column identity at all.  2-step found only
                4.89% against 5.01% on the achiral analogue.

  --stratify    rung 6 against rung 5 (chiral channel on against off) RESTRICTED
                to rows where the channel can carry information.  For a molecule
                with exactly one stereocentre p = chi * e with chi = +-1, so
                p p^T = e e^T whatever the sign, and the channel is a
                deterministic function of the graph.  It can only inform where
                there are >=2 centres or an axial centre: 17.5% of Set F.
                Comparing on the pooled set dilutes any effect about sixfold.

  --holdout     the trained fold models, ensembled, on the two sets held out of
                training: Set X (constitutions measured on >=2 CSP chemistries)
                and the four held-out columns.  Set X carries the confirmatory
                test for the CSP block -- within a constitution, does the
                predicted ranking of columns match the observed one?  That is
                the only CSP contrast in this corpus free of analyte
                confounding, since only 1.4% of constitutions appear on more
                than one chemistry.

Usage
  python 05_baselines_and_holdout.py --baselines
  python 05_baselines_and_holdout.py --stratify \
      --pred-a ./outputs/train/predictions.parquet \
      --pred-b ./outputs/train_nochiral/predictions.parquet
  python 05_baselines_and_holdout.py --holdout --train-dir ./outputs/train
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

SCHEMA_VERSION = "1.2.0"
CEILING_CORR = 0.861
NOISE_SD = 0.106
ACC_CEILING = 0.9485
RT_KCAL = 0.5925

# Must match script 01's --holdout-csp. These groups are absent from training,
# so any Set X constitution that includes one confounds the CSP-ranking
# question with the column-transfer question.
HOLDOUT_CSP_GROUPS = ["IF", "OZ", "OJ", "AS"]

CSP_FEATURES = ["backbone_is_amylose", "attachment_is_immobilized",
                "deriv_is_carbamate", "aryl_on_heteroatom", "n_CH3",
                "sum_sigma", "sum_pi", "sum_MR", "has_ortho_subst",
                "particle_size_um"]
ELUENT_FEATURES = ["elu_pc1", "elu_pc2", "elu_pc3", "elu_log_modifier",
                   "elu_is_pure", "elu_log_flow", "modifier_pct_imputed",
                   "flow_rate_imputed"]
GLOBALS = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings",
           "AromaticRings", "FractionCSP3", "HeavyAtoms"]

def folded_normal_mean(mu, sigma):
    """E[y] for y = |delta|, delta ~ N(mu, sigma^2).  mu is the LATENT mean."""
    return (sigma * np.sqrt(2.0 / np.pi) * np.exp(-(mu ** 2) / (2.0 * sigma ** 2))
            + mu * np.vectorize(math.erf)(mu / (sigma * np.sqrt(2.0))))


LINES = []


def log(m=""):
    print(m, flush=True)
    LINES.append(m)


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def wilson(k, n, z=1.959963984540054):
    """Score interval for a proportion; behaves near 0 and 1, unlike Wald."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    rad = (z / den) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, mid - rad), min(1.0, mid + rad))


def sign_test_p(k, n, p0=0.5):
    """Two-sided exact binomial p for k successes in n draws against p0.

    Summing the tail by the pmf keeps this exact for the n here (hundreds to
    low thousands); scipy is not imported anywhere else in this script.
    """
    if n <= 0:
        return float("nan")
    lg = math.lgamma
    def pmf(i):
        return math.exp(lg(n + 1) - lg(i + 1) - lg(n - i + 1)
                        + i * math.log(p0) + (n - i) * math.log1p(-p0))
    obs = pmf(k)
    tot = sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs * (1 + 1e-12))
    return float(min(1.0, tot))


def ece(prob, label, n_bins=15):
    order = np.argsort(prob)
    e = 0.0
    for c in np.array_split(order, n_bins):
        if len(c):
            e += len(c) / len(prob) * abs(prob[c].mean() - label[c].mean())
    return float(e)


def report(y, z, mu, prob):
    pred = (prob >= 0.5).astype(float)
    tp = float(((pred == 1) & (z == 1)).sum()); tn = float(((pred == 0) & (z == 0)).sum())
    fp = float(((pred == 1) & (z == 0)).sum()); fn = float(((pred == 0) & (z == 1)).sum())
    sens = tp / max(tp + fn, 1.0); spec = tn / max(tn + fp, 1.0)
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1.0))
    rho = spearman(y, mu)
    rmse = float(np.sqrt(((y - mu) ** 2).mean()))
    return {
        "n": int(len(y)), "spearman": rho,
        "spearman_frac_of_ceiling": rho / CEILING_CORR,
        "pearson": float(np.corrcoef(y, mu)[0, 1]),
        "rmse_ln_alpha": rmse, "rmse_kcal_per_mol": rmse * RT_KCAL,
        "rmse_over_noise_floor": rmse / NOISE_SD,
        "accuracy": float((pred == z).mean()),
        "balanced_accuracy": 0.5 * (sens + spec),
        "mcc": float((tp * tn - fp * fn) / den),
        "ece": ece(prob, z), "brier": float(((prob - z) ** 2).mean()),
        "positive_rate": float(z.mean()),
    }


def load_dataset(in_dir: Path):
    cols = (["combined_record_uid", "SMILES_canonical", "SMILES_no_stereo",
             "csp_key", "chemistry_group", "fold", "set_F", "set_R", "set_C",
             "in_set_X", "in_holdout_csp", "y", "z"]
            + CSP_FEATURES + ELUENT_FEATURES + GLOBALS)
    return pd.read_parquet(in_dir / "dataset_clean.parquet", columns=cols)


def morgan_matrix(smiles, radius=3, bits=512):
    """Chirality-ON Morgan, the baseline that beat learned representations
    0.82 to 0.75 in the heteroencoder study.  Not optional."""
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=bits, includeChirality=True)
    uniq = pd.unique(smiles)
    cache = {}
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        arr = np.zeros(bits, dtype=np.uint8)
        if m is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), arr)
        cache[s] = arr
    return np.stack([cache[s] for s in smiles])


# ========================================================== baselines =======
def run_baselines(df, out_dir, args):
    import lightgbm as lgb

    log("=" * 74)
    log("BASELINE LADDER  (same folds as script 04)")
    log("=" * 74)

    fp = morgan_matrix(df.SMILES_canonical.to_numpy(), 3, args.morgan_bits)
    onehot = pd.get_dummies(df.csp_key, prefix="csp").to_numpy(np.float32)
    elu = df[ELUENT_FEATURES].to_numpy(np.float32)
    cspd = df[CSP_FEATURES].to_numpy(np.float32)
    glob = df[GLOBALS].to_numpy(np.float32)
    log(f"Morgan r=3 {args.morgan_bits}-bit chirality-on: {fp.shape}; "
        f"CSP one-hot {onehot.shape[1]} columns")

    rungs = {
        "rung1_morgan_csp_onehot": np.hstack([fp, onehot, elu]),
        "rung2_morgan_csp_structural": np.hstack([fp, cspd, elu]),
        "rung3_rdkit_descriptors": np.hstack([glob, cspd, elu]),
    }

    y = df.y.to_numpy(np.float32)
    z = df.z.to_numpy(np.float32)
    folds = df.fold.to_numpy()
    setF = df.set_F.to_numpy()
    setR = df.set_R.to_numpy()

    maj = max(z[setF].mean(), 1 - z[setF].mean())
    results = {"rung0_majority_class": {
        "n": int(setF.sum()), "accuracy": float(maj),
        "balanced_accuracy": 0.5, "mcc": 0.0,
        "note": "predicts the majority label for every row"}}
    log(f"\nrung 0  majority class: accuracy {maj:.4f}")

    for name, X in rungs.items():
        mu = np.full(len(df), np.nan)
        pr = np.full(len(df), np.nan)
        for k in range(5):
            tr = setR & (folds != k)
            va = setF & (folds == k)
            if tr.sum() == 0 or va.sum() == 0:
                continue
            reg = lgb.LGBMRegressor(n_estimators=args.trees, learning_rate=0.05,
                                    num_leaves=63, subsample=0.8,
                                    colsample_bytree=0.6, verbose=-1,
                                    random_state=args.seed)
            reg.fit(X[tr], y[tr])
            mu[va] = reg.predict(X[va])
            clf = lgb.LGBMClassifier(n_estimators=args.trees, learning_rate=0.05,
                                     num_leaves=63, subsample=0.8,
                                     colsample_bytree=0.6, verbose=-1,
                                     random_state=args.seed)
            clf.fit(X[tr], z[tr])
            pr[va] = clf.predict_proba(X[va])[:, 1]
        m = setF & ~np.isnan(mu)
        r = report(y[m], z[m], mu[m], pr[m])
        results[name] = r
        log(f"\n{name}")
        log(f"  Spearman {r['spearman']:.4f}  ({r['spearman_frac_of_ceiling']*100:.1f}% "
            f"of the 0.861 ceiling)")
        log(f"  RMSE     {r['rmse_ln_alpha']:.4f} ln-alpha = "
            f"{r['rmse_over_noise_floor']:.2f}x the noise floor")
        log(f"  bal-acc  {r['balanced_accuracy']:.4f}   MCC {r['mcc']:.4f}   "
            f"accuracy {r['accuracy']:.4f}")
        log(f"  ECE      {r['ece']:.4f}   Brier {r['brier']:.4f}")

    a = results.get("rung1_morgan_csp_onehot", {}).get("spearman")
    b = results.get("rung2_morgan_csp_structural", {}).get("spearman")
    if a and b:
        log(f"\nstructural CSP vs one-hot: Spearman {b:.4f} vs {a:.4f} "
            f"({b-a:+.4f}).")
        log("  One-hot cannot predict for a column it never saw; the structural "
            "descriptors can. That is the argument, not the margin.")
    return results


def run_rescore(args):
    """Re-score an existing predictions.parquet with the correct point
    prediction.  Script 04 before 1.1.0 scored y against the latent mu, which
    understates every prediction by about sigma*sqrt(2/pi) where mu is small.
    No retraining is needed: mu and sigma are already in the file."""
    log("=" * 74)
    log("RESCORE  (E[y] of the folded normal, not the latent mu)")
    log("=" * 74)
    out = {}
    for tag, path in (("chiral", args.pred_a), ("ablation", args.pred_b)):
        pth = Path(path)
        if not pth.exists():
            log(f"  {tag}: {pth} not found, skipped")
            continue
        d = pd.read_parquet(pth)
        yhat = folded_normal_mean(d.mu.to_numpy(), d.sigma.to_numpy())
        y, z = d.y.to_numpy(), d.z.to_numpy()
        prob = d["p_cal"].to_numpy() if "p_cal" in d else d.p_raw.to_numpy()
        r_new = report(y, z, yhat, prob)
        r_old = report(y, z, d.mu.to_numpy(), prob)
        out[tag] = {"with_E_y": r_new, "with_latent_mu": r_old}
        log(f"\n{tag}  n={len(d):,}")
        log(f"  mean y {y.mean():.4f}   mean mu {d.mu.mean():.4f}   "
            f"mean E[y] {yhat.mean():.4f}   mean sigma {d.sigma.mean():.4f}")
        log(f"  RMSE     {r_old['rmse_ln_alpha']:.4f} (vs mu)  ->  "
            f"{r_new['rmse_ln_alpha']:.4f} (vs E[y])  = "
            f"{r_new['rmse_over_noise_floor']:.2f}x the noise floor")
        log(f"  Spearman {r_old['spearman']:.4f} -> {r_new['spearman']:.4f}  "
            f"({r_new['spearman_frac_of_ceiling']*100:.1f}% of ceiling)")
        log(f"  Pearson  {r_old['pearson']:.4f} -> {r_new['pearson']:.4f}")
        if args.in_dir:
            ds = pd.read_parquet(Path(args.in_dir) / "dataset_clean.parquet",
                                 columns=["combined_record_uid", "set_R"])
            j = d.merge(ds, on="combined_record_uid", how="left")
            yh = folded_normal_mean(j.mu.to_numpy(), j.sigma.to_numpy())
            for lab, sel in (("trained-on distribution (Set R)",
                              j.set_R.fillna(False).to_numpy().astype(bool)),
                             ("short retention, label compressed",
                              ~j.set_R.fillna(False).to_numpy().astype(bool))):
                if sel.sum() < 100:
                    continue
                rr = report(j.y.to_numpy()[sel], j.z.to_numpy()[sel],
                            yh[sel], j.p_raw.to_numpy()[sel])
                out[f"{tag}::{lab}"] = rr
                log(f"    {lab:36s} n={rr['n']:6,}  "
                    f"Spearman {rr['spearman']:.4f}  "
                    f"RMSE {rr['rmse_ln_alpha']:.4f}")
    return out


# ========================================================== stratify ========
def run_stratify(df, in_dir, args):
    log("=" * 74)
    log("CHIRAL CHANNEL, WHERE IT CAN ACTUALLY INFORM")
    log("=" * 74)
    _a = pd.read_parquet(args.pred_a)
    _b = pd.read_parquet(args.pred_b)
    for _d in (_a, _b):
        _d["mu"] = folded_normal_mean(_d.mu.to_numpy(), _d.sigma.to_numpy())
    a = _a[["combined_record_uid", "y", "z", "mu"]]
    b = _b[["combined_record_uid", "mu"]]
    m = a.merge(b, on="combined_record_uid", suffixes=("_chiral", "_ablation"))
    m = m.merge(df[["combined_record_uid", "SMILES_canonical"]],
                on="combined_record_uid", how="left")
    log(f"rows common to both runs: {len(m):,}")

    s = pd.read_csv(in_dir / "setC_structures.csv")
    tet = s.n_assigned_tetra_centers.fillna(0).astype(int)
    ax = s.possible_biaryl_atropisomer_flag.fillna(0).astype(bool)
    informative = set(s.loc[(tet >= 2) | ax, "SMILES_canonical"])
    m["can_inform"] = m.SMILES_canonical.isin(informative)
    m["multi_centre"] = m.SMILES_canonical.isin(
        set(s.loc[tet >= 2, "SMILES_canonical"]))
    m["axial"] = m.SMILES_canonical.isin(set(s.loc[ax, "SMILES_canonical"]))

    rng = np.random.default_rng(args.seed)
    out = {}
    for name, sel in [("all rows", np.ones(len(m), bool)),
                      ("channel CAN inform", m.can_inform.to_numpy()),
                      ("  >=2 point centres", m.multi_centre.to_numpy()),
                      ("  axial", m.axial.to_numpy()),
                      ("channel is inert", ~m.can_inform.to_numpy())]:
        sub = m[sel]
        if len(sub) < 50:
            continue
        rc = spearman(sub.y, sub.mu_chiral)
        ra = spearman(sub.y, sub.mu_ablation)
        # paired bootstrap over rows
        d = []
        yv = sub.y.to_numpy(); c = sub.mu_chiral.to_numpy(); v = sub.mu_ablation.to_numpy()
        for _ in range(args.boot):
            i = rng.integers(0, len(sub), len(sub))
            d.append(spearman(yv[i], c[i]) - spearman(yv[i], v[i]))
        d = np.asarray(d)
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[name.strip()] = {"n": int(len(sub)), "spearman_chiral": rc,
                             "spearman_ablation": ra, "diff": rc - ra,
                             "ci95": [float(lo), float(hi)],
                             "p_two_sided": float(2 * min((d > 0).mean(),
                                                          (d < 0).mean()))}
        log(f"\n{name:22s} n={len(sub):6,}")
        log(f"  chiral {rc:.4f}   ablation {ra:.4f}   diff {rc-ra:+.4f}  "
            f"95% CI [{lo:+.4f}, {hi:+.4f}]")
    log("\nA difference that appears only in the informative strata would be "
        "real but diluted.\nOne that is absent there too means the channel "
        "carries nothing on this data.")
    return out


# =========================================================== holdout ========
def run_holdout(df, in_dir, feat_dir, train_dir, out_dir, args):
    import torch
    spec = importlib.util.spec_from_file_location(
        "t4", Path(__file__).parent / "04_train.py")
    t4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t4)

    log("=" * 74)
    log("HELD-OUT EVALUATION  (models never saw these rows)")
    log("=" * 74)
    cache = t4.Cache(in_dir, feat_dir)
    device = torch.device(args.device)
    models = []
    for k in range(5):
        f = train_dir / f"model_fold{k}.pt"
        if not f.exists():
            continue
        mdl = t4.Model(cache.atom_dim, cache.bond_dim,
                       use_chiral=not args.no_chiral).to(device)
        mdl.load_state_dict(torch.load(f, map_location=device))
        mdl.eval()
        models.append(mdl)
    if not models:
        log(f"  no model_fold*.pt in {train_dir} -- run script 04 first")
        return {}
    log(f"  ensembling {len(models)} fold models")

    class A:
        eval_batch_size = args.eval_batch_size
        no_chiral = args.no_chiral

    def ens(rows):
        mus, sgs = [], []
        for mdl in models:
            mu, sg, _, _ = t4.predict(mdl, cache, rows, device, A)
            mus.append(mu); sgs.append(sg)
        return np.mean(mus, 0), np.mean(sgs, 0)

    d = cache.df
    res = {}

    # ---- Set X: the only analyte-free CSP contrast in the corpus ----
    xr = np.where(d.in_set_X.to_numpy())[0]
    if len(xr):
        mu, sg = ens(xr)
        y, z = cache.y[xr], cache.z[xr]
        thr = math.log(args.alpha_threshold)
        p = 0.5 * (1 + np.vectorize(math.erf)((mu - thr) / (sg * np.sqrt(2)))) \
            + 0.5 * (1 + np.vectorize(math.erf)((-mu - thr) / (sg * np.sqrt(2))))
        yhat = folded_normal_mean(mu, sg)     # point prediction, not latent mu
        res["set_X_overall"] = report(y, z, yhat, np.clip(p, 0, 1))
        log(f"\nSet X overall: n={len(xr):,}  "
            f"Spearman {res['set_X_overall']['spearman']:.4f}  "
            f"({res['set_X_overall']['spearman_frac_of_ceiling']*100:.1f}% of ceiling)")

        sub = pd.DataFrame({"con": d.SMILES_no_stereo.to_numpy()[xr],
                            "grp": d.chemistry_group.to_numpy()[xr],
                            "y": y, "mu": yhat})

        def rank_test(frame):
            """Within-constitution CSP ranking.

            One Spearman per constitution over its CSP-level means, so analyte
            identity is held fixed and only column chemistry varies. The sign
            test over those correlations is the headline: it needs no
            distributional assumption and a tie contributes nothing.
            """
            rhos, used = [], 0
            for _, g in frame.groupby("con"):
                gm = g.groupby("grp")[["y", "mu"]].mean()
                if len(gm) >= 2 and gm.y.nunique() > 1 and gm.mu.nunique() > 1:
                    rhos.append(spearman(gm.y.to_numpy(), gm.mu.to_numpy()))
                    used += len(g)      # rows actually entering the test
            rhos = np.asarray(rhos, dtype=float)
            n = len(rhos)
            if not n:
                return None, rhos
            k = int((rhos > 0).sum())
            lo, hi = wilson(k, n)
            return {
                "n_constitutions": n, "n_rows": int(used),
                "n_rows_available": int(len(frame)),
                "n_correctly_ordered": k,
                "mean_rank_corr": float(rhos.mean()),
                "median_rank_corr": float(np.median(rhos)),
                "frac_correctly_ordered": k / n,
                "wilson95": [lo, hi],
                "sign_test_p": sign_test_p(k, n),
            }, rhos

        # The held-out columns were excluded from training, so a constitution
        # that includes one mixes the CSP question with the transfer question.
        # Three nested views; the selection is on column identity, never on
        # the outcome, so none of them can leak.
        hold = set(HOLDOUT_CSP_GROUPS)
        touches = sub.groupby("con")["grp"].transform(
            lambda s: bool(set(s) & hold))
        views = {
            "all": sub,
            "clean_constitutions": sub.loc[~touches],
            "seen_columns_only": sub.loc[~sub.grp.isin(hold)],
        }
        labels = {
            "all": "all Set X constitutions (conservative: mixes transfer)",
            "clean_constitutions": "constitutions with no held-out column",
            "seen_columns_only": "held-out columns' rows dropped",
        }
        res["set_X_within_constitution_csp_rank"] = {}
        for name, frame in views.items():
            r, rhos = rank_test(frame)
            if r is None:
                continue
            res["set_X_within_constitution_csp_rank"][name] = r
            log(f"\n  within-constitution CSP ranking -- {labels[name]}")
            log(f"    {r['n_constitutions']:,} constitutions, "
                f"{r['n_rows']:,} rows")
            log(f"    mean rank corr {r['mean_rank_corr']:+.4f}   "
                f"median {r['median_rank_corr']:+.4f}")
            log(f"    {100*r['frac_correctly_ordered']:.1f}% ordered correctly "
                f"95% CI [{100*r['wilson95'][0]:.1f}, "
                f"{100*r['wilson95'][1]:.1f}]  "
                f"sign test p={r['sign_test_p']:.2g}")
        res["set_X_within_constitution_csp_rank"]["primary"] = \
            "clean_constitutions"
        log("\n  This is the confirmatory test for the CSP block. A value at "
            "chance means\n  the block is fitting analyte population, not "
            "column chemistry. The clean\n  subset is primary: the full set "
            "cannot separate CSP ranking from transfer.")

    # ---- held-out columns, two tiers, never pooled ----
    tiers = {"interpolation": ["IF", "OZ"], "extrapolation": ["OJ", "AS"]}
    for tier, groups in tiers.items():
        for g in groups:
            rows = np.where((d.chemistry_group.to_numpy() == g)
                            & d.in_holdout_csp.to_numpy())[0]
            if len(rows) < 50:
                continue
            mu, sg = ens(rows)
            y, z = cache.y[rows], cache.z[rows]
            thr = math.log(args.alpha_threshold)
            p = 0.5 * (1 + np.vectorize(math.erf)((mu - thr) / (sg * np.sqrt(2)))) \
                + 0.5 * (1 + np.vectorize(math.erf)((-mu - thr) / (sg * np.sqrt(2))))
            r = report(y, z, folded_normal_mean(mu, sg), np.clip(p, 0, 1))
            res[f"holdout_{tier}_{g}"] = r
            log(f"\n{tier:15s} {g}: n={r['n']:,}  "
                f"Spearman {r['spearman']:.4f} "
                f"({r['spearman_frac_of_ceiling']*100:.1f}% of ceiling)  "
                f"bal-acc {r['balanced_accuracy']:.4f}  "
                f"positives {r['positive_rate']:.3f}")
    log("\nInterpolation and extrapolation are never pooled: they answer "
        "different questions.\nAS is an easier-than-average column (60.5% "
        "positive against 53.6%), so a good\nnumber there is partly population "
        "rather than transfer.")
    return res


# ============================================================== main ========
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default="./outputs")
    p.add_argument("--features", default="./outputs/features")
    p.add_argument("--train-dir", default="./outputs/train")
    p.add_argument("--out-dir", default="./outputs/ladder")
    p.add_argument("--baselines", action="store_true")
    p.add_argument("--rescore", action="store_true",
                   help="recompute metrics from an existing predictions.parquet "
                        "using E[y]; no retraining needed")
    p.add_argument("--stratify", action="store_true")
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--pred-a", default="./outputs/train/predictions.parquet",
                   help="predictions with the chiral channel ON")
    p.add_argument("--pred-b", default="./outputs/train_nochiral/predictions.parquet",
                   help="predictions with the chiral channel OFF")
    p.add_argument("--morgan-bits", type=int, default=512)
    p.add_argument("--trees", type=int, default=600)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--alpha-threshold", type=float, default=1.2)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--no-chiral", action="store_true",
                   help="set when --train-dir holds the ablation's models")
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if not (args.baselines or args.stratify or args.holdout or args.rescore):
        args.baselines = args.stratify = args.holdout = args.rescore = True

    in_dir = Path(args.in_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 74)
    log(f"05_baselines_and_holdout  schema {SCHEMA_VERSION}")
    log("=" * 74)
    df = load_dataset(in_dir)
    log(f"rows {len(df):,}   Set F {int(df.set_F.sum()):,}   "
        f"Set X {int(df.in_set_X.sum()):,}   "
        f"held-out CSP {int(df.in_holdout_csp.sum()):,}")

    results = {}
    if args.rescore:
        results["rescore"] = run_rescore(args)
    if args.baselines:
        results["baselines"] = run_baselines(df, out_dir, args)
    if args.stratify:
        if Path(args.pred_a).exists() and Path(args.pred_b).exists():
            results["chiral_channel_stratified"] = run_stratify(df, in_dir, args)
        else:
            log(f"\nskipping --stratify: need both {args.pred_a} and "
                f"{args.pred_b}")
    if args.holdout:
        results["holdout"] = run_holdout(
            df, in_dir, Path(args.features).resolve(),
            Path(args.train_dir).resolve(), out_dir, args)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "config": vars(args),
        "constants": {"ceiling_corr": CEILING_CORR, "noise_sd": NOISE_SD,
                      "accuracy_ceiling": ACC_CEILING},
        "results": results,
    }
    (out_dir / "ladder_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="\n")
    (out_dir / "05_report.txt").write_text("\n".join(LINES),
                                           encoding="utf-8", newline="\n")
    log(f"\nwrote {out_dir/'ladder_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
