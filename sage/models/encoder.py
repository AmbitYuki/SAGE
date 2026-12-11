from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SAGEConfig
from ..graph.builder import EDGE_FEAT_DIM, NODE_FEAT_DIM, NUM_NODE_TYPES, NUM_RELATIONS, GOAL, GATE, OBS, UAV, ZONE
from ..utils.embeddings import fourier_features, time_encoding
from .common import MLP, TypedLinear, masked_softmax
from .semantics import SemanticModule


@dataclass
class MemoryState:
    s: torch.Tensor
    hist: torch.Tensor
    hist_t: torch.Tensor
    hist_valid: torch.Tensor

    @classmethod
    def zeros(cls, b: int, v: int, d: int, k: int, device) -> "MemoryState":
        return cls(
            torch.zeros(b, v, d, device=device),
            torch.zeros(b, v, k, d, device=device),
            torch.zeros(b, v, k, device=device),
            torch.zeros(b, v, k, dtype=torch.bool, device=device),
        )

    def detach(self) -> "MemoryState":
        return MemoryState(self.s.detach(), self.hist.detach(), self.hist_t, self.hist_valid)

    def push(self, s_new: torch.Tensor, t: torch.Tensor, valid: torch.Tensor) -> "MemoryState":
        hist = torch.cat([self.hist[:, :, 1:], s_new.unsqueeze(2)], dim=2)
        ht = torch.cat([self.hist_t[:, :, 1:], t.view(-1, 1, 1).expand(-1, s_new.shape[1], 1)], dim=2)
        hv = torch.cat([self.hist_valid[:, :, 1:], valid.unsqueeze(2)], dim=2)
        return MemoryState(s_new, hist, ht, hv)

    def select(self, idx: torch.Tensor) -> "MemoryState":
        return MemoryState(self.s[idx], self.hist[idx], self.hist_t[idx], self.hist_valid[idx])


class EdgeEmbedding(nn.Module):
    """zeta_r(xi) = MLP_r([xi || gamma_F(xi)]) with a separate MLP per relation."""

    def __init__(self, edge_dim: int, octaves: int, num_rel: int = NUM_RELATIONS):
        super().__init__()
        d_in = EDGE_FEAT_DIM * (1 + 2 * octaves)
        self.octaves = octaves
        self.mlps = nn.ModuleList([MLP([d_in, edge_dim, edge_dim]) for _ in range(num_rel)])
        self.edge_dim = edge_dim

    def forward(self, edge_feat: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        lifted = fourier_features(edge_feat, self.octaves)
        out = torch.zeros(*edge_feat.shape[:-1], self.edge_dim, device=edge_feat.device, dtype=edge_feat.dtype)
        for r, mlp in enumerate(self.mlps):
            m = rel == r
            if m.any():
                out = out + mlp(lifted) * m.unsqueeze(-1).to(out.dtype)
        return out


class RelationalAttentionLayer(nn.Module):
    """Relation-typed attention with additive edge bias and gated messages, Eqs. (att1)-(att3)."""

    def __init__(self, d: int, heads: int, d_head: int, edge_dim: int, ffn_mult: int, num_rel: int = NUM_RELATIONS, edge_bias: bool = True, edge_gate: bool = True):
        super().__init__()
        self.d, self.A, self.dh, self.R = d, heads, d_head, num_rel
        self.edge_bias, self.edge_gate = edge_bias, edge_gate
        self.Wq = TypedLinear(NUM_NODE_TYPES, d, heads * d_head)
        self.Wk = TypedLinear(NUM_NODE_TYPES, d, heads * d_head)
        self.Wv = TypedLinear(NUM_NODE_TYPES, d, heads * d_head)
        eye = torch.eye(d_head).expand(num_rel, heads, d_head, d_head)
        self.W_att = nn.Parameter(eye.clone() + 0.02 * torch.randn(num_rel, heads, d_head, d_head))
        self.W_msg = nn.Parameter(eye.clone() + 0.02 * torch.randn(num_rel, heads, d_head, d_head))
        self.w_edge = nn.Parameter(0.02 * torch.randn(num_rel, heads, edge_dim))
        self.W_gate = nn.Parameter(0.02 * torch.randn(num_rel, heads, edge_dim, d_head))
        self.Wo = TypedLinear(NUM_NODE_TYPES, heads * d_head, d)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, types: torch.Tensor, rel: torch.Tensor, zeta: torch.Tensor) -> torch.Tensor:
        b, v, _ = h.shape
        A, dh = self.A, self.dh
        q = self.Wq(h, types).view(b, v, A, dh)
        k = self.Wk(h, types).view(b, v, A, dh)
        val = self.Wv(h, types).view(b, v, A, dh)
        scores = torch.zeros(b, A, v, v, device=h.device, dtype=h.dtype)
        masks = []
        for r in range(self.R):
            m = rel == r
            masks.append(m)
            if not m.any():
                continue
            k_r = torch.einsum("buad,aed->buae", k, self.W_att[r])
            s = torch.einsum("bvad,buae->bauv", q, k_r) / math.sqrt(dh)
            if self.edge_bias:
                s = s + torch.einsum("buve,ae->bauv", zeta, self.w_edge[r])
            scores = scores + s * m.unsqueeze(1).to(s.dtype)
        valid = (rel >= 0).unsqueeze(1).expand(-1, A, -1, -1)
        alpha = masked_softmax(scores, valid, dim=2)
        out = torch.zeros(b, v, A, dh, device=h.device, dtype=h.dtype)
        for r in range(self.R):
            m = masks[r]
            if not m.any():
                continue
            v_r = torch.einsum("buad,aed->buae", val, self.W_msg[r])
            if self.edge_gate:
                gate = torch.sigmoid(torch.einsum("buve,aef->buvaf", zeta, self.W_gate[r]))
                msg = v_r.unsqueeze(2) * gate
            else:
                msg = v_r.unsqueeze(2).expand(-1, -1, zeta.shape[2], -1, -1)
            a_r = alpha * m.unsqueeze(1).to(alpha.dtype)
            out = out + torch.einsum("bauv,buvaf->bvaf", a_r, msg)
        h = self.ln1(h + self.Wo(out.reshape(b, v, A * dh), types))
        return self.ln2(h + self.ffn(h))


class TemporalMemory(nn.Module):
    """Gated per-node memory (Eq. mem) with windowed relative-time attention (Eq. tatt)."""

    def __init__(self, d: int, heads: int, time_freqs: int, use_memory: bool = True):
        super().__init__()
        self.kt = time_freqs
        self.use_memory = use_memory
        self.gru = nn.GRUCell(d + 2 * time_freqs, d)
        self.time_proj = nn.Linear(2 * time_freqs, d)
        self.mha = nn.MultiheadAttention(d, heads, batch_first=True)
        self.Wz = nn.Linear(2 * d, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, state: MemoryState, elapsed: torch.Tensor, t_now: torch.Tensor, node_mask: torch.Tensor):
        b, v, d = h.shape
        if not self.use_memory:
            z = self.ln(self.Wz(torch.cat([h, h], -1)))
            return z, state
        gam = time_encoding(elapsed, self.kt)
        s_new = self.gru(torch.cat([h, gam], -1).reshape(b * v, -1), state.s.reshape(b * v, d)).reshape(b, v, d)
        dt_hist = (t_now.view(-1, 1, 1) - state.hist_t).clamp_min(0.0)
        keys = state.hist + self.time_proj(time_encoding(dt_hist, self.kt))
        keys = torch.cat([s_new.unsqueeze(2), keys], dim=2).reshape(b * v, -1, d)
        valid = torch.cat([torch.ones(b, v, 1, dtype=torch.bool, device=h.device), state.hist_valid], dim=2).reshape(b * v, -1)
        qy = s_new.reshape(b * v, 1, d)
        ctx, _ = self.mha(qy, keys, keys, key_padding_mask=~valid)
        z = self.ln(self.Wz(torch.cat([s_new, ctx.reshape(b, v, d)], -1)))
        new_state = state.push(s_new, t_now, node_mask)
        return z, new_state


@dataclass
class EncoderOutput:
    z: torch.Tensor
    z_global: torch.Tensor
    state: MemoryState
    h: torch.Tensor


class HeteroEncoder(nn.Module):
    def __init__(self, cfg: SAGEConfig, semantic: SemanticModule, label_emb: torch.Tensor):
        super().__init__()
        e = cfg.encoder
        self.cfg = cfg
        d = e.d_model
        self.semantic = semantic
        self.register_buffer("label_emb", label_emb.clone())
        sem_in = e.sem_dim + 1
        self.embed1 = TypedLinear(NUM_NODE_TYPES, NODE_FEAT_DIM + sem_in, d)
        self.embed2 = TypedLinear(NUM_NODE_TYPES, d, d)
        self.edge_embed = EdgeEmbedding(e.edge_dim, e.fourier_octaves if e.fourier_edges else 0)
        self.layers = nn.ModuleList(
            [RelationalAttentionLayer(d, e.num_heads, e.d_head, e.edge_dim, e.ffn_mult, edge_bias=e.edge_bias, edge_gate=e.edge_gate) for _ in range(e.num_layers)]
        )
        self.memory = TemporalMemory(d, e.num_heads, e.time_freqs, e.use_memory)
        self.pool = nn.Linear(d, 1)
        self.glob = MLP([d + 2, d, d])
        self.d = d

    def init_state(self, batch: int, v: int, device) -> MemoryState:
        return MemoryState.zeros(batch, v, self.d, self.cfg.encoder.memory_window, device)

    def forward(self, batch: Dict[str, torch.Tensor], state: Optional[MemoryState] = None) -> EncoderOutput:
        e = self.cfg.encoder
        feat, types, mask = batch["node_feat"], batch["node_type"], batch["node_mask"]
        rel = batch["rel"]
        if e.homogeneous:
            types = torch.zeros_like(types)
            rel = torch.where(rel >= 0, torch.zeros_like(rel), rel)
        elif not e.typed_relations:
            rel = torch.where(rel >= 0, torch.zeros_like(rel), rel)
        b, v, _ = feat.shape
        if state is None:
            state = self.init_state(b, v, feat.device)
        sem = self.semantic.descriptor(batch["post"], self.label_emb)
        is_sem = ((batch["node_type"] == OBS) | (batch["node_type"] == ZONE)).unsqueeze(-1).to(feat.dtype)
        x = torch.cat([feat, sem * is_sem], dim=-1)
        h = self.embed2(F.gelu(self.embed1(x, types)), types) * mask.unsqueeze(-1)
        zeta = self.edge_embed(batch["edge_feat"], rel)
        for layer in self.layers:
            h = layer(h, types, rel, zeta) * mask.unsqueeze(-1)
        z, state = self.memory(h, state, batch["elapsed"], batch["time"], mask)
        z = z * mask.unsqueeze(-1)
        w = masked_softmax(self.pool(z).squeeze(-1).unsqueeze(1), mask.unsqueeze(1), dim=-1).squeeze(1)
        pooled = (w.unsqueeze(-1) * z).sum(1)
        lam, ratio = batch["lam2"].unsqueeze(-1), batch["n_ratio"].unsqueeze(-1)
        if not e.lambda_token:
            lam, ratio = torch.zeros_like(lam), torch.zeros_like(ratio)
        z_g = self.glob(torch.cat([pooled, lam, ratio], -1))
        return EncoderOutput(z, z_g, state, h)

    def encode_sequence(self, batches, state: Optional[MemoryState] = None) -> EncoderOutput:
        out = None
        for bt in batches:
            out = self.forward(bt, state)
            state = out.state
        return out
