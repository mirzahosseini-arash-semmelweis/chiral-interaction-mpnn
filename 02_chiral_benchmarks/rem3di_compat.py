import math
import os
import sys

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import torch
import torch.nn.functional as F
from e3nn import o3
from e3nn.o3 import Irreps
from torch import nn


class LegacyPMAAggregator(nn.Module):
    """Pre-refactor PMAAggregator (commit eea7dce69d) compatible with exp138 checkpoints."""
    seq_len: int = 1

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_heads: int,
        head_dim: int,
        k_seeds: int,
        dropout: float = 0.0,
        use_mlp: bool = False,
        output_dropout: float | None = None,
    ):
        super().__init__()
        self.k = k_seeds
        self.H = num_heads
        self.use_mlp = use_mlp
        self.d_out = d_out

        d_qk_total = head_dim
        assert d_qk_total % num_heads == 0, "head_dim must be divisible by num_heads"
        self.d_k = d_qk_total // num_heads

        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_v = d_out // num_heads

        self.num_seeds = k_seeds
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.ln_q = nn.LayerNorm(d_qk_total)
        self.ln_kv = nn.LayerNorm(d_in)

        self.seeds = nn.Parameter(torch.empty(1, self.num_seeds, d_qk_total))
        nn.init.xavier_uniform_(self.seeds)

        self.W_Q = nn.Linear(d_qk_total, num_heads * self.d_k, bias=False)
        self.W_K = nn.Linear(d_in, num_heads * self.d_k, bias=False)
        self.W_V = nn.Linear(d_in, num_heads * self.d_v, bias=False)

        self.attn_drop = nn.Dropout(dropout)
        self.out_ln = nn.LayerNorm(d_out)

        self.mlp = None
        if self.use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(d_out, 4 * d_out),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * d_out, d_out),
            )

        self.d_qk_total = d_qk_total
        self.output_dropout = nn.Dropout(output_dropout) if output_dropout else None

    def forward(
        self, S: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, N, _ = S.shape
        H, d_k, d_v = self.H, self.d_k, self.d_v

        Z = self.ln_kv(S)
        seeds = self.seeds.expand(B, self.num_seeds, -1)
        seeds = self.ln_q(seeds)

        Q = self.W_Q(seeds).view(B, self.num_seeds, H, d_k).transpose(1, 2)
        K = self.W_K(Z).view(B, N, H, d_k).transpose(1, 2)
        V = self.W_V(Z).view(B, N, H, d_v).transpose(1, 2)

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        if padding_mask is not None:
            mask = padding_mask.unsqueeze(1).unsqueeze(2)
            attn_logits = attn_logits.masked_fill(
                mask, torch.finfo(attn_logits.dtype).min
            )

        attn = attn_logits.softmax(dim=-1)
        if padding_mask is not None:
            all_pad = padding_mask.all(dim=-1)
            if all_pad.any():
                attn = attn.masked_fill(all_pad[:, None, None, None], 0.0)

        attn = self.attn_drop(attn)

        Y = torch.matmul(attn, V)
        Y = Y.transpose(1, 2).contiguous().view(B, self.num_seeds, H * d_v)

        Y = self.out_ln(Y)
        if self.mlp is not None:
            Y = Y + self.mlp(Y)

        G = torch.mean(Y, dim=1)
        if self.output_dropout is not None:
            G = self.output_dropout(G)

        # Return (B, 1, d_out) to match MolecularDescriptor(tokens=...)
        return G.unsqueeze(1)


class LegacyChiralEmbeddingModel(nn.Module):
    """Pre-refactor ChiralEmbeddingModel (commit 622946437b) compatible with exp138 checkpoints."""

    def __init__(
        self,
        invariant_irreps: Irreps,
        equivariant_irreps: Irreps,
        pseudoscalar_dimension: int,
        chiral_embedding_dim: int,
        gated: bool = True,
        dtype=torch.float64,
    ):
        super().__init__()
        from remedi.model.preprocessing.chiral_embedding_model import ChiGate

        self.dtype = dtype
        self.gated = gated
        self.invariant_irreps = invariant_irreps
        self.equivariant_irreps = equivariant_irreps

        self.pseudoscalar_irreps = Irreps(f"{pseudoscalar_dimension}x0o")
        self.eq_embedding_irrep = Irreps(f"{pseudoscalar_dimension}x1o")

        self.lin0 = o3.Linear(self.equivariant_irreps, self.eq_embedding_irrep)
        self.lin1 = o3.Linear(self.equivariant_irreps, self.eq_embedding_irrep)
        self.lin2 = o3.Linear(self.equivariant_irreps, self.eq_embedding_irrep)

        self.tp_cross = o3.TensorProduct(
            self.eq_embedding_irrep,
            self.eq_embedding_irrep,
            o3.Irreps(f"{pseudoscalar_dimension}x1e"),
            instructions=[(0, 0, 0, "uvu", True)],
            internal_weights=True,
            shared_weights=True,
            irrep_normalization="component",
        )

        self.tp_dot = o3.TensorProduct(
            self.tp_cross.irreps_out,
            self.eq_embedding_irrep,
            self.pseudoscalar_irreps,
            instructions=[(0, 0, 0, "uvu", True)],
            internal_weights=True,
            shared_weights=True,
            irrep_normalization="component",
        )

        self.ln = torch.nn.LayerNorm(pseudoscalar_dimension, dtype=dtype, bias=False)
        self.chi_gate = ChiGate(
            inv_dim=self.invariant_irreps.dim, K=self.pseudoscalar_irreps.dim
        )
        self.linear_out = torch.nn.Linear(
            pseudoscalar_dimension, chiral_embedding_dim, bias=False
        )

    def forward(
        self,
        invariant_embeddings: torch.Tensor,
        equivariant_embeddings: torch.Tensor,
        padding: torch.BoolTensor | None = None,
    ):
        x0 = self.lin0(equivariant_embeddings)
        x1 = self.lin1(equivariant_embeddings)
        x2 = self.lin2(equivariant_embeddings)

        cross = self.tp_cross(x0, x1)
        out = self.tp_dot(cross, x2)

        out = self.ln(out)
        if self.gated:
            out = self.chi_gate(invariant_embeddings) * out

        out = self.linear_out(out)
        out = out.to(torch.float32)
        if padding is not None:
            out = out.masked_fill(padding.unsqueeze(-1), 0.0)
        return out


def patch_remedi_legacy() -> None:
    import remedi.model.pooling as pooling_mod
    import remedi.model.preprocessing.atomic_descriptor_preprocessor as adp_mod
    import remedi.model.preprocessing.chiral_embedding_model as chiral_mod

    pooling_mod.PMAAggregator = LegacyPMAAggregator
    chiral_mod.ChiralEmbeddingModel = LegacyChiralEmbeddingModel
    adp_mod.ChiralEmbeddingModel = LegacyChiralEmbeddingModel

    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("remedi."):
            if hasattr(mod, "PMAAggregator"):
                setattr(mod, "PMAAggregator", LegacyPMAAggregator)
            if hasattr(mod, "ChiralEmbeddingModel"):
                setattr(mod, "ChiralEmbeddingModel", LegacyChiralEmbeddingModel)
