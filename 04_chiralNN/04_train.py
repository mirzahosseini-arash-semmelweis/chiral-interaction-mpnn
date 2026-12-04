#!/usr/bin/env python
"""
04_train.py  --  the model, the loss and the training loop.

Non-destructive: reads from --in-dir / --features, writes to --out-dir.

Architecture (one canonical enantiomer per row; parity in brackets)

  molecular graph, no chiral tags   [even] -> D-MPNN d_h=300 T=4 -> h_ana 256
  signed volumes chi_hat            [ODD]  -> p = sum_c chi_c * e_c   (64)
                                            -> v = U^T p              (16)
                                            -> vech(v v^T)            (136) [even]
  CSP 10 structural descriptors     [even] -> 64
  eluent 8 features                 [even] -> 64
  FiLM(gamma, beta from CSP+eluent) gates both analyte streams
  fusion 448 -> 256 -> 128 -> folded-normal head (mu >= 0, sigma > 0)

Exactly one path is reflection-odd and the quadratic form closes it, so the
prediction is invariant under reflecting the analyte EXACTLY, not approximately.
`--self-test` checks that by negating every chi and asserting the outputs are
unchanged; if it fails, the symmetry claim behind the whole design is false.

Target  y = ln(RT_max / RT_min).  Head is folded normal because y = |delta|
where delta is a latent signed free-energy difference whose sign is elution
order -- the folding IS the missing elution order.

Measured constants this evaluates against (see splits_manifest.json):
  reliability R            0.741
  correlation ceiling      0.861 = sqrt(R)
  noise sd                 0.106 in ln alpha units = 0.063 kcal/mol
  accuracy ceiling         94.85% at alpha >= 1.2
  majority baseline        53.6% in Set F

Usage
  python 04_train.py --self-test
  python 04_train.py --fold 0
  python 04_train.py --all-folds --eval-holdout
  python 04_train.py --all-folds --no-chiral      # the ablation that matters
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("ERROR: PyTorch is not installed.\n"
          "  pip install torch --index-url https://download.pytorch.org/whl/cu124",
          file=sys.stderr)
    raise SystemExit(2)

SCHEMA_VERSION = "1.1.0"
LOG2PI = math.log(2.0 * math.pi)

R_RELIABILITY = 0.741
CEILING_CORR = 0.861
NOISE_SD = 0.106
ACC_CEILING = 0.9485
RT_KCAL = 0.5925

CSP_FEATURES = ["backbone_is_amylose", "attachment_is_immobilized",
                "deriv_is_carbamate", "aryl_on_heteroatom", "n_CH3",
                "sum_sigma", "sum_pi", "sum_MR", "has_ortho_subst",
                "particle_size_um"]
ELUENT_FEATURES = ["elu_pc1", "elu_pc2", "elu_pc3", "elu_log_modifier",
                   "elu_is_pure", "elu_log_flow", "modifier_pct_imputed",
                   "flow_rate_imputed"]


# ============================================================== data ========
class Cache:
    """Graphs and per-row tables, held as numpy; batches are built on demand."""

    def __init__(self, in_dir: Path, feat_dir: Path):
        g = np.load(feat_dir / "graphs.npz")
        self.node_x = g["node_x"]
        self.edge_f = g["edge_f"]
        self.edge_src = g["edge_src"].astype(np.int64)
        self.edge_dst = g["edge_dst"].astype(np.int64)
        self.edge_rev = g["edge_rev"].astype(np.int64)
        self.n_off = g["node_offset"]
        self.e_off = g["edge_offset"]
        self.glob = g["globals_z"]
        self.c_off = g["centre_offset"]
        self.c_atom = g["centre_atom"].astype(np.int64)
        self.c_chi = g["centre_chi"]
        self.atom_dim = int(g["atom_dim"])
        self.bond_dim = int(g["bond_dim"])

        idx = pd.read_csv(feat_dir / "structure_index.csv")
        smi2row = dict(zip(idx.SMILES_canonical, idx.struct_row))

        cols = (["combined_record_uid", "SMILES_canonical", "csp_key", "fold",
                 "set_F", "set_R", "set_C", "in_set_X", "in_holdout_csp",
                 "chemistry_group", "has_assigned_stereo", "y", "z",
                 "modifier_pct_filled", "composition_extrapolation_test",
                 "SMILES_no_stereo"] + CSP_FEATURES + ELUENT_FEATURES)
        df = pd.read_parquet(in_dir / "dataset_clean.parquet", columns=cols)
        df["struct_row"] = df.SMILES_canonical.map(smi2row)
        if df.struct_row.isna().any():
            raise SystemExit("ERROR: rows whose structure is not in the feature "
                             "cache -- re-run script 03 against this dataset")
        df["struct_row"] = df.struct_row.astype(int)

        # stratum for the ranking term: same column, same composition band
        band = pd.cut(df.modifier_pct_filled, [-1, 2, 5, 10, 20, 30, 101],
                      labels=False).fillna(0).astype(int)
        df["stratum"] = (df.csp_key.astype("category").cat.codes * 10 + band)

        self.df = df
        self.csp = df[CSP_FEATURES].to_numpy(np.float32)
        self.elu = df[ELUENT_FEATURES].to_numpy(np.float32)
        # standardise the continuous blocks on Set F only
        f = df.set_F.to_numpy()
        for M in (self.csp, self.elu):
            mu, sd = M[f].mean(0), M[f].std(0)
            sd[sd < 1e-8] = 1.0
            M -= mu
            M /= sd
        self.y = df.y.to_numpy(np.float32)
        self.z = df.z.to_numpy(np.float32)
        self.stratum = df.stratum.to_numpy(np.int64)
        self.srow = df.struct_row.to_numpy(np.int64)

    def batch(self, rows: np.ndarray, device, use_chiral: bool = True):
        srow = self.srow[rows]
        nx, ef, es, ed, er = [], [], [], [], []
        nb, cb, ca, cc = [], [], [], []
        n_tot = e_tot = 0
        for k, s in enumerate(srow):
            a, b = self.n_off[s], self.n_off[s + 1]
            p, q = self.e_off[s], self.e_off[s + 1]
            # node_x is concatenated, so it is sliced with GLOBAL offsets, but
            # script 03 stores edge endpoints and centre atom indices LOCAL to
            # each molecule, so they are shifted by the batch cursor only.
            nx.append(self.node_x[a:b])
            ef.append(self.edge_f[p:q])
            es.append(self.edge_src[p:q] + n_tot)
            ed.append(self.edge_dst[p:q] + n_tot)
            er.append(self.edge_rev[p:q] + e_tot)
            nb.append(np.full(b - a, k, np.int64))
            if use_chiral:
                u, v = self.c_off[s], self.c_off[s + 1]
                if v > u:
                    ca.append(self.c_atom[u:v] + n_tot)
                    cc.append(self.c_chi[u:v])
                    cb.append(np.full(v - u, k, np.int64))
            n_tot += b - a
            e_tot += q - p

        def cat(xs, dim, dt):
            return (np.concatenate(xs) if xs
                    else np.zeros((0,) + dim, dt))

        es_a, ed_a = cat(es, (), np.int64), cat(ed, (), np.int64)
        ca_a = cat(ca, (), np.int64)
        for name, arr in (("edge_src", es_a), ("edge_dst", ed_a),
                          ("centre_atom", ca_a)):
            if arr.size and (arr.min() < 0 or arr.max() >= n_tot):
                raise AssertionError(
                    f"{name} escapes the batch: [{arr.min()}, {arr.max()}] "
                    f"against {n_tot} nodes -- local/global index mismatch")

        t = lambda a, d: torch.as_tensor(a, device=device, dtype=d)
        B = dict(
            node_x=t(cat(nx, (self.atom_dim,), np.float32), torch.float32),
            edge_f=t(cat(ef, (self.bond_dim,), np.float32), torch.float32),
            edge_src=t(es_a, torch.long),
            edge_dst=t(ed_a, torch.long),
            edge_rev=t(cat(er, (), np.int64), torch.long),
            node_batch=t(cat(nb, (), np.int64), torch.long),
            centre_atom=t(ca_a, torch.long),
            centre_chi=t(cat(cc, (), np.float32), torch.float32),
            centre_batch=t(cat(cb, (), np.int64), torch.long),
            glob=t(self.glob[srow], torch.float32),
            csp=t(self.csp[rows], torch.float32),
            elu=t(self.elu[rows], torch.float32),
            y=t(self.y[rows], torch.float32),
            n_graphs=len(rows),
        )
        return B


# ============================================================= model ========
class DMPNN(nn.Module):
    """Directed edge message passing, Chemprop-style."""

    def __init__(self, atom_dim, bond_dim, hidden=300, depth=4, dropout=0.0):
        super().__init__()
        self.depth = depth
        self.W_i = nn.Linear(atom_dim + bond_dim, hidden, bias=False)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(atom_dim + hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, b):
        x, ef = b["node_x"], b["edge_f"]
        src, dst, rev = b["edge_src"], b["edge_dst"], b["edge_rev"]
        n = x.shape[0]
        if ef.shape[0] == 0:                       # single-atom molecules
            m_v = x.new_zeros(n, self.W_h.out_features)
        else:
            h0 = F.relu(self.W_i(torch.cat([x[src], ef], 1)))
            h = h0
            for _ in range(self.depth - 1):
                agg = x.new_zeros(n, h.shape[1]).index_add_(0, dst, h)
                m = agg[src] - h[rev]              # exclude the reverse edge
                h = self.drop(F.relu(h0 + self.W_h(m)))
            m_v = x.new_zeros(n, h.shape[1]).index_add_(0, dst, h)
        h_v = F.relu(self.W_o(torch.cat([x, m_v], 1)))
        return self.drop(h_v)


class ChiralChannel(nn.Module):
    """chi_hat (odd) x atom embedding (even) -> p (odd) -> vech(p p^T) (even).

    vv^T rather than |v|: taking absolute values would discard the relative
    signs between components, which is exactly the information that tells
    (R,R) from (R,S).  The quadratic form keeps it and is still even.
    """

    def __init__(self, hidden=300, k=64, q=16, out=64):
        super().__init__()
        self.to_e = nn.Linear(hidden, k)
        self.U = nn.Linear(k, q, bias=False)
        self.q = q
        iu = torch.triu_indices(q, q)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        self.out = nn.Sequential(nn.Linear(q * (q + 1) // 2, out), nn.ReLU())

    def forward(self, h_v, b):
        B = b["n_graphs"]
        k = self.to_e.out_features
        ca, cc, cb = b["centre_atom"], b["centre_chi"], b["centre_batch"]
        p = h_v.new_zeros(B, k)
        if ca.numel():
            e = self.to_e(h_v[ca])                 # (C, k)   even
            p = p.index_add_(0, cb, cc.unsqueeze(1) * e)   # (B, k)   odd
        v = self.U(p)                              # (B, q)   odd
        outer = v.unsqueeze(2) * v.unsqueeze(1)    # (B, q, q) even
        vech = outer[:, self.iu0, self.iu1]
        has = (p.abs().sum(1, keepdim=True) > 0).float()
        return self.out(vech), has


class Model(nn.Module):
    def __init__(self, atom_dim, bond_dim, n_glob=10, n_csp=10, n_elu=8,
                 hidden=300, depth=4, dropout=0.1, use_chiral=True):
        super().__init__()
        self.use_chiral = use_chiral
        self.mpnn = DMPNN(atom_dim, bond_dim, hidden, depth, dropout)
        self.ana = nn.Sequential(nn.Linear(hidden + n_glob, 256), nn.ReLU())
        self.chiral = ChiralChannel(hidden, 64, 16, 64)
        self.csp_enc = nn.Sequential(nn.Linear(n_csp, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU())
        self.elu_enc = nn.Sequential(nn.Linear(n_elu, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU())
        self.film = nn.Sequential(nn.Linear(128, 256), nn.ReLU(),
                                  nn.Linear(256, 2 * 256 + 2 * 64))
        self.fuse = nn.Sequential(nn.Linear(256 + 64 + 128 + 1, 256), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(256, 128),
                                  nn.ReLU())
        self.head_mu = nn.Linear(128, 1)
        self.head_ls = nn.Linear(128, 1)

    def forward(self, b):
        h_v = self.mpnn(b)
        pooled = h_v.new_zeros(b["n_graphs"], h_v.shape[1]) \
                    .index_add_(0, b["node_batch"], h_v)
        h_ana = self.ana(torch.cat([pooled, b["glob"]], 1))

        if self.use_chiral:
            c_feat, has = self.chiral(h_v, b)
        else:
            c_feat = h_ana.new_zeros(b["n_graphs"], 64)
            has = h_ana.new_zeros(b["n_graphs"], 1)

        cond = torch.cat([self.csp_enc(b["csp"]), self.elu_enc(b["elu"])], 1)
        g_a, b_a, g_c, b_c = torch.split(self.film(cond), [256, 256, 64, 64], 1)
        h_hat = (1.0 + g_a) * h_ana + b_a
        c_hat = (1.0 + g_c) * c_feat + b_c

        u = self.fuse(torch.cat([h_hat, c_hat, cond, has], 1))
        mu = F.softplus(self.head_mu(u)).squeeze(1)
        log_sigma = self.head_ls(u).squeeze(1).clamp(math.log(0.02), math.log(2.0))
        return mu, log_sigma.exp()


# ============================================================== loss ========
def folded_normal_nll(y, mu, sigma):
    a = (y - mu) / sigma
    b = (y + mu) / sigma
    log_pdf = (-torch.log(sigma) - 0.5 * LOG2PI
               + torch.logaddexp(-0.5 * a * a, -0.5 * b * b))
    return -log_pdf


def folded_normal_mean(mu, sigma):
    """E[y] for y = |delta|, delta ~ N(mu, sigma^2).

    mu is the LATENT mean, not the expected observation.  Scoring y against mu
    understates every prediction by roughly sigma*sqrt(2/pi) when mu is small,
    which is most of this data.
    """
    return (sigma * np.sqrt(2.0 / np.pi) * np.exp(-(mu ** 2) / (2.0 * sigma ** 2))
            + mu * np.vectorize(math.erf)(mu / (sigma * np.sqrt(2.0))))


def folded_normal_sf(t, mu, sigma):
    """P(y >= t) in closed form, so any threshold comes free."""
    nd = torch.special.ndtr
    return nd((mu - t) / sigma) + nd((-mu - t) / sigma)


def ranking_loss(y, mu, stratum, margin, tau, max_pairs, rng):
    """Difference-weighted margin ranking, WITHIN stratum.

    Ranking across conditions is confounded by the condition itself, which is
    the thing the model is supposed to learn.  tau is the measured noise sd, so
    pairs closer than the measurement error contribute almost nothing.
    """
    s = stratum.detach().cpu().numpy()
    order = np.argsort(s, kind="stable")
    I, J = [], []
    start = 0
    for k in range(1, len(order) + 1):
        if k == len(order) or s[order[k]] != s[order[start]]:
            grp = order[start:k]
            if len(grp) >= 2:
                n = min(len(grp), max(2, max_pairs // 8))
                a = rng.choice(grp, size=n, replace=False)
                b = rng.choice(grp, size=n, replace=False)
                keep = a != b
                I.append(a[keep]); J.append(b[keep])
            start = k
    if not I:
        return mu.new_zeros(())
    i = torch.as_tensor(np.concatenate(I), device=mu.device, dtype=torch.long)
    j = torch.as_tensor(np.concatenate(J), device=mu.device, dtype=torch.long)
    if i.numel() > max_pairs:
        sel = torch.randperm(i.numel(), device=mu.device)[:max_pairs]
        i, j = i[sel], j[sel]
    dy = y[i] - y[j]
    w = 2.0 * torch.sigmoid(dy.abs() / tau) - 1.0
    loss = F.relu(margin - torch.sign(dy) * (mu[i] - mu[j]))
    return (w * loss).sum() / w.sum().clamp_min(1e-8)


# ============================================================ metrics =======
def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def ece(prob, label, n_bins=15):
    """Expected calibration error over equal-mass bins."""
    order = np.argsort(prob)
    chunks = np.array_split(order, n_bins)
    e = 0.0
    for c in chunks:
        if len(c) == 0:
            continue
        e += len(c) / len(prob) * abs(prob[c].mean() - label[c].mean())
    return float(e)


def evaluate(y, z, mu, sigma, thr, iso=None):
    yhat = folded_normal_mean(mu, sigma)      # the point prediction, not mu
    p = 0.5 * (1.0 + np.vectorize(math.erf)((mu - thr) / (sigma * math.sqrt(2)))) \
        + 0.5 * (1.0 + np.vectorize(math.erf)((-mu - thr) / (sigma * math.sqrt(2))))
    p = np.clip(p, 0.0, 1.0)
    if iso is not None:
        p = iso.predict(p)
    pred = (p >= 0.5).astype(float)
    tp = float(((pred == 1) & (z == 1)).sum()); tn = float(((pred == 0) & (z == 0)).sum())
    fp = float(((pred == 1) & (z == 0)).sum()); fn = float(((pred == 0) & (z == 1)).sum())
    sens = tp / max(tp + fn, 1.0); spec = tn / max(tn + fp, 1.0)
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1.0))
    rho = spearman(y, yhat)
    r = float(np.corrcoef(y, yhat)[0, 1])
    rmse = float(np.sqrt(((y - yhat) ** 2).mean()))
    rmse_mu = float(np.sqrt(((y - mu) ** 2).mean()))
    return {
        "n": int(len(y)),
        "spearman": rho, "spearman_frac_of_ceiling": rho / CEILING_CORR,
        "pearson": r, "pearson_frac_of_ceiling": r / CEILING_CORR,
        "rmse_ln_alpha": rmse, "rmse_kcal_per_mol": rmse * RT_KCAL,
        "rmse_against_latent_mu": rmse_mu,
        "mean_pred": float(yhat.mean()), "mean_y": float(y.mean()),
        "rmse_over_noise_floor": rmse / NOISE_SD,
        "accuracy": float((pred == z).mean()),
        "accuracy_frac_of_ceiling": float((pred == z).mean()) / ACC_CEILING,
        "balanced_accuracy": 0.5 * (sens + spec),
        "mcc": float((tp * tn - fp * fn) / den),
        "ece": ece(p, z), "brier": float(((p - z) ** 2).mean()),
        "mean_sigma": float(sigma.mean()),
        "positive_rate": float(z.mean()),
    }, p


# ========================================================== self-test =======
def run_self_test(cache, device, n=256):
    """Negating every chi must leave mu and sigma bit-identical.

    p -> -p is what reflecting the analyte does, so if this fails the
    architecture is not reflection-invariant and the design is wrong.
    """
    print("=" * 72)
    print(f"PARITY SELF-TEST on {n} rows")
    print("=" * 72)
    torch.manual_seed(0)
    m = Model(cache.atom_dim, cache.bond_dim).to(device).eval()
    rows = np.where(cache.df.set_C.to_numpy())[0][:n]
    b = cache.batch(rows, device)
    print(f"  centres in the batch: {b['centre_chi'].numel()}")
    with torch.no_grad():
        mu1, s1 = m(b)
        b["centre_chi"] = -b["centre_chi"]
        mu2, s2 = m(b)
    dmu = (mu1 - mu2).abs().max().item()
    dsg = (s1 - s2).abs().max().item()
    print(f"  max |d mu|    : {dmu:.3e}")
    print(f"  max |d sigma| : {dsg:.3e}")
    ok = dmu < 1e-5 and dsg < 1e-5 and b["centre_chi"].numel() > 0
    # and a control: the chiral channel must actually do something
    with torch.no_grad():
        b["centre_chi"] = torch.zeros_like(b["centre_chi"])
        mu3, _ = m(b)
    moved = (mu1 - mu3).abs().max().item()
    print(f"  max |mu(chi) - mu(0)| (control, must be > 0): {moved:.3e}")
    ok = ok and moved > 1e-6
    print(f"\nVERDICT: {'PASS -- reflection-invariant and the channel is live' if ok else 'FAIL -- INVESTIGATE'}")
    return 0 if ok else 1


# ============================================================= train ========
def run_fold(cache, fold, args, device, log):
    df = cache.df
    tr = np.where(df.set_F.to_numpy() & (df.fold.to_numpy() != fold)
                  & df.set_R.to_numpy())[0]
    va = np.where(df.set_F.to_numpy() & (df.fold.to_numpy() == fold))[0]
    if args.limit_train:
        tr = tr[:args.limit_train]
        va = va[:max(args.limit_train // 4, 256)]
    log(f"\nfold {fold}: train {len(tr):,} (Set R)   val {len(va):,} (Set F)")

    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)
    rng = np.random.default_rng(args.seed + fold)
    model = Model(cache.atom_dim, cache.bond_dim, dropout=args.dropout,
                  use_chiral=not args.no_chiral).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    log(f"  parameters {n_par:,}   chiral channel "
        f"{'OFF (ablation)' if args.no_chiral else 'on'}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps = max(1, len(tr) // args.batch_size)
    warm = args.warmup_epochs * steps
    total = args.epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    thr = math.log(args.alpha_threshold)

    best, best_state, bad = float("inf"), None, 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(tr)
        tot = tot_n = 0.0
        t0 = time.time()
        for k in range(0, len(perm) - args.batch_size + 1, args.batch_size):
            rows = perm[k:k + args.batch_size]
            b = cache.batch(rows, device, use_chiral=not args.no_chiral)
            mu, sig = model(b)
            nll = folded_normal_nll(b["y"], mu, sig).mean()
            strat = torch.as_tensor(cache.stratum[rows], device=device)
            rk = ranking_loss(b["y"], mu, strat, args.margin, NOISE_SD,
                              args.max_pairs, rng)
            loss = nll + args.lambda_rank * rk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(nll) * len(rows); tot_n += len(rows)

        vmu, vsg, vy, vz = predict(model, cache, va, device, args)
        vnll = float(folded_normal_nll(torch.as_tensor(vy),
                                       torch.as_tensor(vmu),
                                       torch.as_tensor(vsg)).mean())
        rho = spearman(vy, vmu)
        log(f"  epoch {ep+1:3d}  train NLL {tot/max(tot_n,1):7.4f}  "
            f"val NLL {vnll:7.4f}  val rho {rho:6.4f} "
            f"({rho/CEILING_CORR*100:5.1f}% of ceiling)  {time.time()-t0:5.1f}s")
        if vnll < best - 1e-4:
            best, bad = vnll, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                log(f"  early stop at epoch {ep+1}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, va, thr


@torch.no_grad()
def predict(model, cache, rows, device, args):
    model.eval()
    mus, sgs = [], []
    for k in range(0, len(rows), args.eval_batch_size):
        r = rows[k:k + args.eval_batch_size]
        b = cache.batch(r, device, use_chiral=not args.no_chiral)
        mu, sg = model(b)
        mus.append(mu.cpu().numpy()); sgs.append(sg.cpu().numpy())
    return (np.concatenate(mus), np.concatenate(sgs),
            cache.y[rows], cache.z[rows])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", default="./outputs")
    p.add_argument("--features", default="./outputs/features")
    p.add_argument("--out-dir", default="./outputs/train")
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--all-folds", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lambda-rank", type=float, default=0.2)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--max-pairs", type=int, default=256)
    p.add_argument("--alpha-threshold", type=float, default=1.2)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--no-chiral", action="store_true",
                   help="ablation: mask the pseudoscalar channel entirely")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--eval-holdout", action="store_true",
                   help="after training, predict on Set X and the held-out CSPs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit-train", type=int, default=0,
                   help="smoke test: cap the training rows per fold")
    args = p.parse_args()

    in_dir, feat_dir = Path(args.in_dir).resolve(), Path(args.features).resolve()
    out_dir = Path(args.out_dir).resolve()
    device = torch.device(args.device)

    cache = Cache(in_dir, feat_dir)
    if args.self_test:
        return run_self_test(cache, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m, flush=True)
        lines.append(m)

    log("=" * 72)
    log(f"04_train  schema {SCHEMA_VERSION}   device {device}")
    log(f"rows {len(cache.df):,}   structures {len(cache.n_off)-1:,}")
    log(f"ceilings: correlation {CEILING_CORR}, accuracy {ACC_CEILING}, "
        f"noise sd {NOISE_SD}")
    log("=" * 72)

    folds = list(range(5)) if args.all_folds else [max(args.fold, 0)]
    results, preds = {}, []
    from sklearn.isotonic import IsotonicRegression

    for fold in folds:
        model, va, thr = run_fold(cache, fold, args, device, log)
        mu, sg, y, z = predict(model, cache, va, device, args)
        raw, p_raw = evaluate(y, z, mu, sg, thr)
        results[f"fold{fold}"] = raw
        log(f"  [fold {fold}] rho {raw['spearman']:.4f} "
            f"({raw['spearman_frac_of_ceiling']*100:.1f}% of ceiling)  "
            f"RMSE {raw['rmse_ln_alpha']:.4f} ({raw['rmse_over_noise_floor']:.2f}x noise)  "
            f"bal-acc {raw['balanced_accuracy']:.4f}  ECE {raw['ece']:.4f}")
        preds.append(pd.DataFrame({
            "combined_record_uid": cache.df.combined_record_uid.to_numpy()[va],
            "fold": fold, "y": y, "z": z, "mu": mu, "sigma": sg,
            "yhat": folded_normal_mean(mu, sg), "p_raw": p_raw}))
        torch.save(model.state_dict(), out_dir / f"model_fold{fold}.pt")

    allp = pd.concat(preds, ignore_index=True)

    # Cross-fitted calibration: for each fold, fit isotonic on the OTHER folds'
    # out-of-fold predictions and apply it here.  Fitting and reporting on
    # halves of the same fold would reuse the same rows for both.
    if len(folds) > 1:
        allp["p_cal"] = np.nan
        for fold in folds:
            m_in = allp.fold.to_numpy() == fold
            m_out = ~m_in
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                allp.p_raw.to_numpy()[m_out], allp.z.to_numpy()[m_out])
            allp.loc[m_in, "p_cal"] = iso.predict(allp.p_raw.to_numpy()[m_in])
        y_a = allp.y.to_numpy(); z_a = allp.z.to_numpy()
        pooled_raw, _ = evaluate(y_a, z_a, allp.mu.to_numpy(),
                                 allp.sigma.to_numpy(), math.log(args.alpha_threshold))
        log(f"  (point prediction is E[y] of the folded normal, not the latent "
            f"mu; scoring against mu alone would give RMSE "
            f"{pooled_raw['rmse_against_latent_mu']:.4f})")
        pooled_cal = dict(pooled_raw)
        pc = allp.p_cal.to_numpy()
        pred_c = (pc >= 0.5).astype(float)
        pooled_cal["ece"] = ece(pc, z_a)
        pooled_cal["brier"] = float(((pc - z_a) ** 2).mean())
        pooled_cal["accuracy"] = float((pred_c == z_a).mean())
        pooled_cal["accuracy_frac_of_ceiling"] = pooled_cal["accuracy"] / ACC_CEILING
        results["pooled_out_of_fold"] = {"uncalibrated": pooled_raw,
                                         "calibrated_cross_fitted": pooled_cal}
        log("")
        log("=" * 72)
        log("POOLED OUT-OF-FOLD")
        log("=" * 72)
        log(f"  Spearman      {pooled_raw['spearman']:.4f}   "
            f"{pooled_raw['spearman_frac_of_ceiling']*100:5.1f}% of the 0.861 ceiling")
        log(f"  Pearson       {pooled_raw['pearson']:.4f}   "
            f"{pooled_raw['pearson_frac_of_ceiling']*100:5.1f}% of ceiling")
        log(f"  RMSE          {pooled_raw['rmse_ln_alpha']:.4f} ln-alpha  "
            f"= {pooled_raw['rmse_kcal_per_mol']:.4f} kcal/mol  "
            f"= {pooled_raw['rmse_over_noise_floor']:.2f}x the 0.106 noise floor")
        log(f"  Balanced acc  {pooled_raw['balanced_accuracy']:.4f}   "
            f"MCC {pooled_raw['mcc']:.4f}")
        log(f"  Accuracy      {pooled_raw['accuracy']:.4f}   "
            f"{pooled_raw['accuracy_frac_of_ceiling']*100:5.1f}% of the 94.85% ceiling"
            f"   (majority baseline {max(pooled_raw['positive_rate'], 1-pooled_raw['positive_rate']):.4f})")
        log(f"  ECE           {pooled_raw['ece']:.4f} raw -> "
            f"{pooled_cal['ece']:.4f} cross-fitted isotonic")
        log(f"  mean sigma    {pooled_raw['mean_sigma']:.4f}  "
            f"(below {NOISE_SD} would mean the model is overconfident)")
        if pooled_raw["spearman"] > CEILING_CORR * 1.02:
            log("  WARNING: Spearman exceeds the reliability ceiling. That is a "
                "leak alarm, not a result -- check the split.")

    allp.to_parquet(out_dir / "predictions.parquet", index=False)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "device": str(device),
        "config": vars(args),
        "constants": {"R": R_RELIABILITY, "ceiling_corr": CEILING_CORR,
                      "noise_sd": NOISE_SD, "accuracy_ceiling": ACC_CEILING},
        "results": results,
    }
    (out_dir / "train_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="\n")
    (out_dir / "04_report.txt").write_text("\n".join(lines),
                                           encoding="utf-8", newline="\n")
    log(f"\nwrote {out_dir/'train_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
