"""Pure-PyTorch implementations of nine same-protocol SOTA DDI baseline models."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from dataset import BASE_EDGE_DIM, BASE_NODE_DIM, FoldGraphContext, GraphData, PackedGraphStore

BASELINE_REGISTRY: Tuple[str, ...] = (
    "SSI-DDI",
    "GMPNN-CS",
    "SA-DDI",
    "DSN-DDI",
    "MeTDDI",
    "MRCGNN",
    "SumGNN",
    "EmerGNN",
    "TIGER",
)

BASELINE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "all": BASELINE_REGISTRY,
    "group1": ("SSI-DDI", "GMPNN-CS", "SA-DDI"),
    "group2": ("DSN-DDI", "MeTDDI", "MRCGNN"),
    "group3": ("SumGNN", "EmerGNN", "TIGER"),
    "smiles": ("SSI-DDI", "GMPNN-CS", "SA-DDI", "DSN-DDI", "MeTDDI"),
    "kg": ("MRCGNN", "SumGNN", "EmerGNN", "TIGER"),
}

BASELINE_META: Dict[str, dict] = {
    "SSI-DDI": {
        "cite_key": "nyamabo2021ssiddi",
        "year": 2021,
        "venue": "Briefings in Bioinformatics",
        "paradigm": "Substructure GNN (Multi-Head GAT + Co-Attention)",
        "modality": "2D Molecular Graph (SMILES only)",
        "needs_graph_context": False,
    },
    "GMPNN-CS": {
        "cite_key": "nyamabo2022gmpnn",
        "year": 2022,
        "venue": "Briefings in Bioinformatics",
        "paradigm": "Size-Adaptive Gated MPNN + Co-Attention RESCAL",
        "modality": "2D Molecular Graph (SMILES only)",
        "needs_graph_context": False,
    },
    "SA-DDI": {
        "cite_key": "yang2022saddi",
        "year": 2022,
        "venue": "Chemical Science",
        "paradigm": "Bond-Directed MPNN (DMPNN) + Substructure Attention + SSIM",
        "modality": "2D Molecular Graph (SMILES only)",
        "needs_graph_context": False,
    },
    "DSN-DDI": {
        "cite_key": "li2023dsnddi",
        "year": 2023,
        "venue": "Briefings in Bioinformatics",
        "paradigm": "Dual-View Intra/Inter Substructure GNN",
        "modality": "2D Molecular Graph (SMILES only)",
        "needs_graph_context": False,
    },
    "MeTDDI": {
        "cite_key": "zhong2024metddi",
        "year": 2024,
        "venue": "Nature Machine Intelligence",
        "paradigm": "BRICS Motif Graph Transformer + Dense Softmax Cross-Attention",
        "modality": "BRICS Motif Graph (SMILES only)",
        "needs_graph_context": False,
    },
    "MRCGNN": {
        "cite_key": "xiong2023mrcgnn",
        "year": 2023,
        "venue": "AAAI",
        "paradigm": "Molecular GNN + 2-Layer R-GCN + Dual-View Contrastive InfoNCE",
        "modality": "2D Molecular Graph + Training-Fold DDI Graph",
        "needs_graph_context": True,
    },
    "SumGNN": {
        "cite_key": "yu2021sumgnn",
        "year": 2021,
        "venue": "Bioinformatics",
        "paradigm": "2-Hop KG+DDI Relation-Attention GNN + Enclosing Subgraph Summarization",
        "modality": "Biomedical KG + Training-Fold DDI Graph + Molecular Graph",
        "needs_graph_context": True,
    },
    "EmerGNN": {
        "cite_key": "zhang2023emergnn",
        "year": 2023,
        "venue": "Nature Computational Science",
        "paradigm": "3-Hop Source-Conditioned Heterogeneous KG+DDI Path-Flow GNN",
        "modality": "Biomedical KG + Training-Fold DDI Graph + Molecular Fallback",
        "needs_graph_context": True,
    },
    "TIGER": {
        "cite_key": "su2024tiger",
        "year": 2024,
        "venue": "AAAI",
        "paradigm": "Dual-Channel Molecular Graph Transformer + Relation-Aware KG Transformer",
        "modality": "2D Molecular Motif Graph + Biomedical KG + Training-Fold DDI Graph",
        "needs_graph_context": True,
    },
}

_CANONICAL_LOOKUP: Dict[str, str] = {
    name.upper().replace("-", "").replace("_", ""): name for name in BASELINE_REGISTRY
}


def canonical_model_name(name: str) -> str:
    key = str(name).strip().upper().replace("-", "").replace("_", "")
    if key not in _CANONICAL_LOOKUP:
        raise ValueError(f"Unknown baseline model '{name}'. Valid baselines: {', '.join(BASELINE_REGISTRY)}")
    return _CANONICAL_LOOKUP[key]


def segment_sum(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    out = src.new_zeros((num_segments,) + src.shape[1:])
    if src.numel() > 0:
        out.index_add_(0, index, src)
    return out


def segment_mean(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    out = segment_sum(src, index, num_segments)
    cnt = src.new_zeros((num_segments,), dtype=torch.float32)
    if index.numel() > 0:
        cnt.index_add_(0, index, torch.ones(index.size(0), device=src.device, dtype=torch.float32))
    denom = cnt.clamp_min(1.0).to(src.dtype)
    while denom.ndim < out.ndim:
        denom = denom.unsqueeze(-1)
    return out / denom


def segment_softmax(scores: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    """AMP-safe pure-PyTorch segment softmax in float32 supporting 1D [E] or 2D [E, H]."""
    if scores.numel() == 0:
        return scores
    orig_dtype = scores.dtype
    s32 = scores.float()
    if s32.ndim == 1:
        max_vals = torch.full((num_segments,), -1e9, device=scores.device, dtype=torch.float32)
        max_vals.scatter_reduce_(0, index, s32, reduce="amax", include_self=False)
        exp_s = torch.exp((s32 - max_vals[index]).clamp(min=-40.0, max=40.0))
        denom = torch.zeros((num_segments,), device=scores.device, dtype=torch.float32)
        denom.index_add_(0, index, exp_s)
        out = exp_s / denom[index].clamp_min(1e-12)
        return out.to(orig_dtype)
    else:
        idx_exp = index.unsqueeze(-1).expand_as(s32)
        max_vals = torch.full((num_segments, s32.size(1)), -1e9, device=scores.device, dtype=torch.float32)
        max_vals.scatter_reduce_(0, idx_exp, s32, reduce="amax", include_self=False)
        exp_s = torch.exp((s32 - max_vals[index]).clamp(min=-40.0, max=40.0))
        denom = torch.zeros((num_segments, s32.size(1)), device=scores.device, dtype=torch.float32)
        denom.index_add_(0, index, exp_s)
        out = exp_s / denom[index].clamp_min(1e-12)
        return out.to(orig_dtype)


def base_2d_features(mol_batch: GraphData) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice pure 2D topological atom (168d) and bond (14d) features strictly."""
    x = mol_batch.x[:, :BASE_NODE_DIM]
    e = mol_batch.edge_attr[:, :BASE_EDGE_DIM] if mol_batch.edge_attr.numel() > 0 else mol_batch.edge_attr.new_zeros((0, BASE_EDGE_DIM))
    return x, e


class MultiHeadGATBlock(nn.Module):
    """Pure-PyTorch bond-aware Multi-Head Graph Attention block with LayerNorm & ELU."""

    def __init__(self, dim: int, edge_dim: int = BASE_EDGE_DIM, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.lin_q = nn.Linear(dim, dim, bias=False)
        self.lin_k = nn.Linear(dim, dim, bias=False)
        self.lin_v = nn.Linear(dim, dim, bias=False)
        self.lin_e = nn.Linear(edge_dim, dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        if edge_index.numel() == 0:
            return self.norm(h + self.drop(F.elu(self.out_proj(h))))
        src, dst = edge_index[0], edge_index[1]
        q = self.lin_q(h).view(n, self.heads, self.head_dim)
        k = self.lin_k(h).view(n, self.heads, self.head_dim)
        v = self.lin_v(h).view(n, self.heads, self.head_dim)
        e = self.lin_e(edge_attr).view(-1, self.heads, self.head_dim)

        e_logits = (F.leaky_relu(q[dst] + k[src] + e, 0.2) * self.attn_vec.unsqueeze(0)).sum(dim=-1)
        alpha = segment_softmax(e_logits, dst, n)
        alpha = self.drop(alpha)
        msg = (v[src] + e) * alpha.unsqueeze(-1)
        agg = segment_sum(msg.reshape(-1, self.dim), dst, n)
        out = self.out_proj(agg)
        return self.norm(h + self.drop(F.elu(out)))


class SAGSubstructureReadout(nn.Module):
    """Self-Attention Graph (SAG) substructure pooling layer (1-hop GNN attention score + readout)."""

    def __init__(self, dim: int, dropout: float = 0.10):
        super().__init__()
        self.score_self = nn.Linear(dim, dim // 2)
        self.score_nbr = nn.Linear(dim, dim // 2, bias=False)
        self.score_out = nn.Linear(dim // 2, 1)
        self.proj = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.ELU())
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        n = h.size(0)
        if edge_index.numel() > 0:
            nbr_mean = segment_mean(h[edge_index[0]], edge_index[1], n)
        else:
            nbr_mean = torch.zeros_like(h)
        s = self.score_out(torch.tanh(self.score_self(h) + self.score_nbr(nbr_mean))).squeeze(-1)
        w = segment_softmax(s, batch, num_graphs)
        att_pool = segment_sum(h * w.unsqueeze(-1), batch, num_graphs)
        mean_pool = segment_mean(h, batch, num_graphs)
        return self.proj(self.drop(torch.cat([att_pool, mean_pool], dim=-1)))


class BondGINEBlock(nn.Module):
    """Pure-PyTorch bond-aware GINE message-passing block (used by MeTDDI, MRCGNN, SumGNN, EmerGNN, TIGER)."""

    def __init__(self, dim: int, edge_dim: int = BASE_EDGE_DIM, dropout: float = 0.15):
        super().__init__()
        self.edge_lin = nn.Linear(edge_dim, dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            msg = F.relu(h[src] + self.edge_lin(edge_attr))
            agg = segment_sum(msg, dst, n)
        else:
            agg = torch.zeros_like(h)
        out = self.mlp((1.0 + self.eps) * h + agg)
        return self.norm(h + self.drop(out))


class LightweightMolGNNEncoder(nn.Module):
    """Clean 2-layer pure-2D Molecular GNN drug encoder for MRCGNN, SumGNN, and EmerGNN."""

    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(BASE_NODE_DIM, dim), nn.LayerNorm(dim), nn.GELU())
        self.conv1 = BondGINEBlock(dim, BASE_EDGE_DIM, dropout=dropout)
        self.conv2 = BondGINEBlock(dim, BASE_EDGE_DIM, dropout=dropout)
        self.readout = SAGSubstructureReadout(dim, dropout=dropout)

    def forward(self, mol_batch: GraphData) -> torch.Tensor:
        x, e = base_2d_features(mol_batch)
        h = self.node_in(x)
        h = self.conv1(h, mol_batch.edge_index, e)
        h = self.conv2(h, mol_batch.edge_index, e)
        return self.readout(h, mol_batch.edge_index, mol_batch.batch, mol_batch.num_graphs)


class CoAttentionRescalScorer(nn.Module):

    def __init__(self, dim: int, num_relations: int, rank: int = 16, symmetric: bool = False, dropout: float = 0.15):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.symmetric = symmetric
        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_a = nn.Linear(dim, 1, bias=False)
        self.rel_diag = nn.Embedding(num_relations, dim)
        self.rel_u = nn.Embedding(num_relations, dim * rank)
        self.rel_v = None if symmetric else nn.Embedding(num_relations, dim * rank)
        self.rel_bias = nn.Embedding(num_relations, 1)
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.rel_diag.weight, mean=1.0, std=0.1)
        nn.init.normal_(self.rel_u.weight, mean=0.0, std=0.05)
        if self.rel_v is not None:
            nn.init.normal_(self.rel_v.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.rel_bias.weight)

    def forward(self, ha: torch.Tensor, hb: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        """ha, hb: [B, L, D], rel: [B] -> logits [B]."""
        bsz, l_a, dim = ha.shape
        l_b = hb.size(1)
        ha = self.drop(self.norm_a(ha))
        hb = self.drop(self.norm_b(hb))

        qa = self.w_q(ha).unsqueeze(2)
        kb = self.w_k(hb).unsqueeze(1)
        attn_logits = self.w_a(torch.tanh(qa + kb)).squeeze(-1)
        alpha = F.softmax(attn_logits.float().view(bsz, -1), dim=-1).view(bsz, l_a, l_b).to(ha.dtype)

        d_r = self.rel_diag(rel)
        u_r = self.rel_u(rel).view(bsz, dim, self.rank)
        v_r = u_r if self.symmetric else self.rel_v(rel).view(bsz, dim, self.rank)

        diag_scores = torch.einsum("bid,bd,bjd->bij", ha, d_r, hb) / math.sqrt(dim)
        ha_u = torch.einsum("bid,bdk->bik", ha, u_r)
        hb_v = torch.einsum("bjd,bdk->bjk", hb, v_r)
        lr_scores = torch.einsum("bik,bjk->bij", ha_u, hb_v) / math.sqrt(dim * self.rank)

        scores = (alpha * (diag_scores + lr_scores)).sum(dim=(1, 2)) + self.rel_bias(rel).squeeze(-1)
        return scores


class RelationInteractionHead(nn.Module):
    """Expressive relation-conditioned bilinear + MLP interaction head."""

    def __init__(self, in_dim: int, num_relations: int, rel_dim: int = 64, hidden_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.rel_emb = nn.Embedding(num_relations, rel_dim)
        self.rel_gate = nn.Linear(rel_dim, in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 4 + rel_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.rel_bias = nn.Embedding(num_relations, 1)
        nn.init.zeros_(self.rel_bias.weight)

    def forward(self, za: torch.Tensor, zb: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        r = self.rel_emb(rel)
        rg = torch.sigmoid(self.rel_gate(r))
        prod = za * zb * rg
        diff = torch.abs(za - zb)
        feat = torch.cat([za, zb, prod, diff, r], dim=-1)
        return self.mlp(feat).squeeze(-1) + self.rel_bias(rel).squeeze(-1)


def pool_atoms_to_motifs_dense(
    h_atom: torch.Tensor,
    batch: torch.Tensor,
    motif_id: torch.Tensor,
    num_motifs: torch.Tensor,
    attn_score: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized atom-to-BRICS-motif pooling into dense [B, K_max, D] and boolean mask [B, K_max]."""
    bsz = int(num_motifs.numel())
    k_max = max(1, int(num_motifs.max().item()))
    dim = h_atom.size(-1)
    flat_idx = batch * k_max + motif_id.clamp(0, k_max - 1)
    total_slots = bsz * k_max

    w = segment_softmax(attn_score, flat_idx, total_slots)
    pooled_attn = segment_sum(h_atom * w.unsqueeze(-1), flat_idx, total_slots).view(bsz, k_max, dim)
    pooled_mean = segment_mean(h_atom, flat_idx, total_slots).view(bsz, k_max, dim)
    motifs = 0.5 * (pooled_attn + pooled_mean)

    ar = torch.arange(k_max, device=h_atom.device).unsqueeze(0)
    mask = ar < num_motifs.unsqueeze(1)
    motifs = motifs * mask.unsqueeze(-1).to(motifs.dtype)
    return motifs, mask


class BaselineDDIModel(nn.Module):
    """Unified interface for training & fast cached evaluation across all 9 SOTA baselines."""

    model_name: str = "BASE"
    needs_graph_context: bool = False

    def __init__(self, relation_count: int, hidden_dim: int = 128, dropout: float = 0.15, symmetric: bool = False):
        super().__init__()
        self.relation_count = int(relation_count)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.symmetric = bool(symmetric)
        self._ctx: Optional[FoldGraphContext] = None

    def bind_graph_context(self, ctx: Optional[FoldGraphContext], device: torch.device) -> Optional[FoldGraphContext]:
        if ctx is not None:
            self._ctx = ctx.to(device)
        return self._ctx

    @torch.no_grad()
    def on_epoch_start(self, packed_graphs: PackedGraphStore) -> None:
        """Optional hook to refresh full-graph historical molecular embeddings at epoch boundaries."""
        return None

    def forward_batch(
        self,
        packed_graphs: PackedGraphStore,
        da: torch.Tensor,
        db: torch.Tensor,
        rel: torch.Tensor,
        is_train: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def prepare_eval_cache(
        self,
        packed_graphs: PackedGraphStore,
        used_drugs: List[int],
        device: torch.device,
    ) -> dict:
        raise NotImplementedError

    def score_from_cache(
        self,
        cache: dict,
        da: torch.Tensor,
        db: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


class SSIDDIModel(BaselineDDIModel):
    """4-layer Multi-Head GAT + per-layer SAG substructure pooling + Relation-Conditioned Co-Attention."""

    model_name = "SSI-DDI"
    needs_graph_context = False

    def __init__(self, relation_count: int, hidden_dim: int = 128, dropout: float = 0.15, symmetric: bool = False):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.input_proj = nn.Sequential(nn.Linear(BASE_NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU())
        self.num_layers = 4
        self.gat_blocks = nn.ModuleList(
            [MultiHeadGATBlock(hidden_dim, BASE_EDGE_DIM, heads=4, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.readouts = nn.ModuleList(
            [SAGSubstructureReadout(hidden_dim, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.scorer = CoAttentionRescalScorer(
            hidden_dim, relation_count, rank=16, symmetric=symmetric, dropout=dropout
        )

    def encode_drug_substructures(self, mol_batch: GraphData) -> torch.Tensor:
        x, e = base_2d_features(mol_batch)
        h = self.input_proj(x)
        subs = []
        for gat, ro in zip(self.gat_blocks, self.readouts):
            h = gat(h, mol_batch.edge_index, e)
            subs.append(ro(h, mol_batch.edge_index, mol_batch.batch, mol_batch.num_graphs))
        return torch.stack(subs, dim=1)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        mol_batch = packed_graphs.select(unique_drugs)
        h_u = self.encode_drug_substructures(mol_batch)
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        logits = self.scorer(h_u[ia], h_u[ib], rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(len(used_drugs), dtype=torch.long, device=device)
        chunks = []
        for s in range(0, len(used_drugs), 256):
            chunks.append(self.encode_drug_substructures(packed_graphs.select(u_ids[s : s + 256])))
        return {"h_stack": torch.cat(chunks, dim=0), "id_to_row": id_to_row}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        ha, hb = cache["h_stack"][ra], cache["h_stack"][rb]
        return self.scorer(ha, hb, rel)


class GatedMPLayer(nn.Module):
    """Chemical-bond gated message passing layer forming size-adaptive substructures."""

    def __init__(self, dim: int, edge_hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.gate_lin = nn.Linear(dim * 2 + edge_hidden, dim)
        self.msg_lin = nn.Linear(dim + edge_hidden, dim)
        self.gru = nn.GRUCell(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        if edge_index.numel() == 0:
            return self.norm(h)
        src, dst = edge_index[0], edge_index[1]
        gate = torch.sigmoid(self.gate_lin(torch.cat([h[src], h[dst], e_emb], dim=-1)))
        msg = gate * F.gelu(self.msg_lin(torch.cat([h[src], e_emb], dim=-1)))
        agg = segment_sum(self.drop(msg), dst, n)
        h_next = self.gru(agg, h)
        return self.norm(h + h_next)


class GMPNNCSModel(BaselineDDIModel):
    """4-step Bond-Gated MPNN with per-step attention readout & Co-Attention RESCAL scorer."""

    model_name = "GMPNN-CS"
    needs_graph_context = False

    def __init__(self, relation_count: int, hidden_dim: int = 128, dropout: float = 0.15, symmetric: bool = False):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.edge_hidden = 64
        self.node_in = nn.Sequential(nn.Linear(BASE_NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.edge_in = nn.Sequential(nn.Linear(BASE_EDGE_DIM, self.edge_hidden), nn.LayerNorm(self.edge_hidden), nn.GELU())
        self.num_steps = 4
        self.mp_steps = nn.ModuleList(
            [GatedMPLayer(hidden_dim, self.edge_hidden, dropout=dropout) for _ in range(self.num_steps)]
        )
        self.readouts = nn.ModuleList(
            [SAGSubstructureReadout(hidden_dim, dropout=dropout) for _ in range(self.num_steps)]
        )
        self.scorer = CoAttentionRescalScorer(
            hidden_dim, relation_count, rank=16, symmetric=symmetric, dropout=dropout
        )

    def encode_drug_substructures(self, mol_batch: GraphData) -> torch.Tensor:
        x, e = base_2d_features(mol_batch)
        h = self.node_in(x)
        e_emb = self.edge_in(e) if e.numel() > 0 else e.new_zeros((0, self.edge_hidden))
        subs = []
        for mp, ro in zip(self.mp_steps, self.readouts):
            h = mp(h, mol_batch.edge_index, e_emb)
            subs.append(ro(h, mol_batch.edge_index, mol_batch.batch, mol_batch.num_graphs))
        return torch.stack(subs, dim=1)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        h_u = self.encode_drug_substructures(packed_graphs.select(unique_drugs))
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        logits = self.scorer(h_u[ia], h_u[ib], rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(len(used_drugs), dtype=torch.long, device=device)
        chunks = [
            self.encode_drug_substructures(packed_graphs.select(u_ids[s : s + 256]))
            for s in range(0, len(used_drugs), 256)
        ]
        return {"h_stack": torch.cat(chunks, dim=0), "id_to_row": id_to_row}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        return self.scorer(cache["h_stack"][ra], cache["h_stack"][rb], rel)


class SSIMRelationScorer(nn.Module):
    """Substructure-Substructure Interaction Module (SSIM) with relation-conditioned interaction scoring."""

    def __init__(self, dim: int, num_relations: int, rel_dim: int = 64, symmetric: bool = False, dropout: float = 0.15):
        super().__init__()
        self.dim = dim
        self.symmetric = symmetric
        self.rel_emb = nn.Embedding(num_relations, rel_dim)
        self.rel_film_a = nn.Linear(rel_dim, dim * 2)
        self.rel_film_b = self.rel_film_a if symmetric else nn.Linear(rel_dim, dim * 2)
        self.pair_attn = nn.Sequential(
            nn.Linear(dim * 2 + rel_dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
        )
        self.bilinear = CoAttentionRescalScorer(dim, num_relations, rank=16, symmetric=symmetric, dropout=dropout)
        self.inter_mlp = nn.Sequential(
            nn.Linear(dim * 4 + rel_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, 1),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, za: torch.Tensor, zb: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        """za, zb: [B, L, D], rel: [B] -> logits [B]."""
        bsz, l_a, dim = za.shape
        l_b = zb.size(1)
        r = self.rel_emb(rel)
        ga, ba = self.rel_film_a(r).chunk(2, dim=-1)
        gb, bb = self.rel_film_b(r).chunk(2, dim=-1)
        fa = self.norm(za * (1.0 + 0.2 * torch.tanh(ga).unsqueeze(1)) + 0.2 * ba.unsqueeze(1))
        fb = self.norm(zb * (1.0 + 0.2 * torch.tanh(gb).unsqueeze(1)) + 0.2 * bb.unsqueeze(1))

        fa_e = fa.unsqueeze(2).expand(bsz, l_a, l_b, dim)
        fb_e = fb.unsqueeze(1).expand(bsz, l_a, l_b, dim)
        r_e = r.view(bsz, 1, 1, -1).expand(bsz, l_a, l_b, r.size(-1))
        w_logits = self.pair_attn(torch.cat([fa_e, fb_e, r_e], dim=-1)).squeeze(-1)
        w = F.softmax(w_logits.float().view(bsz, -1), dim=-1).view(bsz, l_a, l_b).to(fa.dtype)

        wa = w.sum(dim=2)
        wb = w.sum(dim=1)
        sa = (fa * wa.unsqueeze(-1)).sum(dim=1)
        sb = (fb * wb.unsqueeze(-1)).sum(dim=1)
        cross_prod = (w.unsqueeze(-1) * (fa_e * fb_e)).sum(dim=(1, 2))
        cross_diff = (w.unsqueeze(-1) * torch.abs(fa_e - fb_e)).sum(dim=(1, 2))

        mlp_logit = self.inter_mlp(torch.cat([sa, sb, cross_prod, cross_diff, r], dim=-1)).squeeze(-1)
        bil_logit = self.bilinear(za, zb, rel)
        return 0.5 * (mlp_logit + bil_logit)


class SADDIModel(BaselineDDIModel):
    """Bond-Directed MPNN (DMPNN) with exact reverse-edge exclusion + Substructure Attention + SSIM."""

    model_name = "SA-DDI"
    needs_graph_context = False

    def __init__(self, relation_count: int, hidden_dim: int = 128, dropout: float = 0.15, symmetric: bool = False):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.num_steps = 4
        self.w_init_edge = nn.Sequential(
            nn.Linear(BASE_NODE_DIM + BASE_EDGE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.w_edge_steps = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(self.num_steps)])
        self.edge_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.num_steps)])
        self.w_atom_steps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(BASE_NODE_DIM + hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                )
                for _ in range(self.num_steps)
            ]
        )
        self.sa_gates = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.num_steps)])
        self.hop_attn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))
        self.drop = nn.Dropout(dropout)
        self.ssim = SSIMRelationScorer(hidden_dim, relation_count, rel_dim=64, symmetric=symmetric, dropout=dropout)

    @staticmethod
    def _reverse_edge_indices(edge_index: torch.Tensor) -> torch.Tensor:
        num_e = int(edge_index.size(1))
        if num_e == 0:
            return edge_index.new_zeros((0,), dtype=torch.long)
        if num_e % 2 == 0:
            rev = torch.arange(num_e, device=edge_index.device, dtype=torch.long) ^ 1
            if bool((edge_index[0, 0::2] == edge_index[1, 1::2]).all() and (edge_index[1, 0::2] == edge_index[0, 1::2]).all()):
                return rev
        src, dst = edge_index[0], edge_index[1]
        n = int(edge_index.max().item()) + 1
        fwd_key = src * n + dst
        rev_key = dst * n + src
        sort_val, sort_idx = torch.sort(fwd_key)
        pos = torch.searchsorted(sort_val, rev_key).clamp(0, num_e - 1)
        return sort_idx[pos]

    def encode_drug_substructures(self, mol_batch: GraphData) -> torch.Tensor:
        x, e = base_2d_features(mol_batch)
        n = x.size(0)
        ei = mol_batch.edge_index
        num_e = int(ei.size(1))

        if num_e > 0:
            src, dst = ei[0], ei[1]
            rev_idx = self._reverse_edge_indices(ei)
            m0 = self.w_init_edge(torch.cat([x[src], e], dim=-1))
            m = m0
        else:
            src = dst = rev_idx = None
            m0 = m = None

        subs = []
        for t in range(self.num_steps):
            if num_e > 0:
                in_sum = segment_sum(m, dst, n)
                msg_no_rev = in_sum[src] - m[rev_idx]
                m = self.edge_norms[t](m0 + self.drop(F.relu(self.w_edge_steps[t](msg_no_rev))))
                atom_in = segment_sum(m, dst, n)
            else:
                atom_in = x.new_zeros((n, self.hidden_dim))

            h_t = self.w_atom_steps[t](torch.cat([x, atom_in], dim=-1))
            sa_w = segment_softmax(self.sa_gates[t](h_t).squeeze(-1), mol_batch.batch, mol_batch.num_graphs)
            z_t = segment_sum(h_t * sa_w.unsqueeze(-1), mol_batch.batch, mol_batch.num_graphs)
            subs.append(z_t)

        stack = torch.stack(subs, dim=1)
        hop_w = F.softmax(self.hop_attn(stack).float().squeeze(-1), dim=-1).to(stack.dtype)
        return stack * (0.5 + hop_w.unsqueeze(-1))

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        z_u = self.encode_drug_substructures(packed_graphs.select(unique_drugs))
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        logits = self.ssim(z_u[ia], z_u[ib], rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(len(used_drugs), dtype=torch.long, device=device)
        chunks = [
            self.encode_drug_substructures(packed_graphs.select(u_ids[s : s + 256]))
            for s in range(0, len(used_drugs), 256)
        ]
        return {"h_stack": torch.cat(chunks, dim=0), "id_to_row": id_to_row}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        return self.ssim(cache["h_stack"][ra], cache["h_stack"][rb], rel)


class BipartiteInterViewBlock(nn.Module):
    """Inter-view bipartite cross-attention between substructure/motif nodes of drug a and drug b."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim * 2, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def _cross(self, x_q: torch.Tensor, x_kv: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        bsz, lq, dim = x_q.shape
        lk = x_kv.size(1)
        q = self.q_proj(x_q).view(bsz, lq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_kv).view(bsz, lk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_kv).view(bsz, lk, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~kv_mask.view(bsz, 1, 1, lk), -1e9)
        attn = F.softmax(scores, dim=-1).to(x_q.dtype)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, lq, dim)
        ctx = self.out_proj(ctx)
        g = torch.sigmoid(self.gate(torch.cat([x_q, ctx], dim=-1)))
        h = self.norm1(x_q + self.drop(g * ctx))
        return self.norm2(h + self.drop(self.ffn(h)))

    def forward(
        self,
        ua: torch.Tensor,
        ma: torch.Tensor,
        ub: torch.Tensor,
        mb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ua_new = self._cross(ua, ub, mb) * ma.unsqueeze(-1).to(ua.dtype)
        ub_new = self._cross(ub, ua, ma) * mb.unsqueeze(-1).to(ub.dtype)
        return ua_new, ub_new


class DSNDDIModel(BaselineDDIModel):
    """Dual-View Substructure Learning alternating intra-view molecular GNN & inter-view bipartite cross-attention."""

    model_name = "DSN-DDI"
    needs_graph_context = False

    def __init__(self, relation_count: int, hidden_dim: int = 128, dropout: float = 0.15, symmetric: bool = False):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.num_layers = 3
        self.node_in = nn.Sequential(nn.Linear(BASE_NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU())
        self.intra_layers = nn.ModuleList(
            [MultiHeadGATBlock(hidden_dim, BASE_EDGE_DIM, heads=4, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.motif_pool_scores = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.num_layers)])
        self.inter_layers = nn.ModuleList(
            [BipartiteInterViewBlock(hidden_dim, heads=4, dropout=dropout) for _ in range(self.num_layers)]
        )
        self.readout_scores = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.num_layers)])
        self.scorer = CoAttentionRescalScorer(
            hidden_dim, relation_count, rank=16, symmetric=symmetric, dropout=dropout
        )

    def encode_intra_views(self, mol_batch: GraphData) -> Tuple[List[torch.Tensor], torch.Tensor]:
        x, e = base_2d_features(mol_batch)
        h = self.node_in(x)
        motif_levels = []
        mask = None
        for l in range(self.num_layers):
            h = self.intra_layers[l](h, mol_batch.edge_index, e)
            sc = self.motif_pool_scores[l](h).squeeze(-1)
            u_l, mask = pool_atoms_to_motifs_dense(h, mol_batch.batch, mol_batch.motif_id, mol_batch.num_motifs, sc)
            motif_levels.append(u_l)
        return motif_levels, mask

    def _pool_masked_motifs(self, u: torch.Tensor, mask: torch.Tensor, layer_idx: int) -> torch.Tensor:
        sc = self.readout_scores[layer_idx](u).float().squeeze(-1)
        sc = sc.masked_fill(~mask, -1e9)
        w = F.softmax(sc, dim=-1).to(u.dtype)
        return (u * w.unsqueeze(-1)).sum(dim=1)

    def _run_inter_and_score(
        self,
        ua_levels: List[torch.Tensor],
        ma: torch.Tensor,
        ub_levels: List[torch.Tensor],
        mb: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        ka = max(1, int(ma.sum(dim=1).max().item()))
        kb = max(1, int(mb.sum(dim=1).max().item()))
        ma_t = ma[:, :ka]
        mb_t = mb[:, :kb]

        ga_list, gb_list = [], []
        prev_a = None
        prev_b = None
        for l in range(self.num_layers):
            ua = ua_levels[l][:, :ka]
            ub = ub_levels[l][:, :kb]
            if prev_a is not None:
                ua = ua + 0.5 * prev_a
                ub = ub + 0.5 * prev_b
            ua_inter, ub_inter = self.inter_layers[l](ua, ma_t, ub, mb_t)
            prev_a, prev_b = ua_inter, ub_inter
            ga_list.append(self._pool_masked_motifs(ua_inter, ma_t, l))
            gb_list.append(self._pool_masked_motifs(ub_inter, mb_t, l))

        return self.scorer(torch.stack(ga_list, dim=1), torch.stack(gb_list, dim=1), rel)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        levels, mask = self.encode_intra_views(packed_graphs.select(unique_drugs))
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        ua_levels = [lvl[ia] for lvl in levels]
        ub_levels = [lvl[ib] for lvl in levels]
        logits = self._run_inter_and_score(ua_levels, mask[ia], ub_levels, mask[ib], rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(len(used_drugs), dtype=torch.long, device=device)
        k_max = max(1, int(packed_graphs.num_motifs[u_ids].max().item()))
        n_u = len(used_drugs)
        padded_levels = [
            torch.zeros((n_u, k_max, self.hidden_dim), dtype=torch.float32, device=device)
            for _ in range(self.num_layers)
        ]
        padded_mask = torch.zeros((n_u, k_max), dtype=torch.bool, device=device)
        for s in range(0, n_u, 256):
            e = min(n_u, s + 256)
            lvls, m = self.encode_intra_views(packed_graphs.select(u_ids[s:e]))
            kk = m.size(1)
            for l in range(self.num_layers):
                padded_levels[l][s:e, :kk] = lvls[l].float()
            padded_mask[s:e, :kk] = m
        return {"levels": padded_levels, "mask": padded_mask, "id_to_row": id_to_row}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        ua_levels = [lvl[ra] for lvl in cache["levels"]]
        ub_levels = [lvl[rb] for lvl in cache["levels"]]
        return self._run_inter_and_score(ua_levels, cache["mask"][ra], ub_levels, cache["mask"][rb], rel)


class PreNormTransformerLayer(nn.Module):
    """AMP-safe Pre-Norm Multi-Head Self-Attention Transformer block with key padding mask."""

    def __init__(self, dim: int, heads: int = 4, ffn_mult: int = 2, dropout: float = 0.15):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: [B, L, D], mask: bool [B, L], attn_bias: optional [B, H, L, L]."""
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            scores = scores + attn_bias.float()
        scores = scores.masked_fill(~mask.view(bsz, 1, 1, seq_len), -1e9)
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x * mask.unsqueeze(-1).to(x.dtype)


class MeTDDIModel(BaselineDDIModel):
    """BRICS Atom-to-Motif GNN + 2-layer Intra-Molecule Motif Transformer + Dense Softmax Cross-Drug Co-Attention."""

    model_name = "MeTDDI"
    needs_graph_context = False

    def __init__(self, relation_count: int, hidden_dim: int = 128, dropout: float = 0.15, symmetric: bool = False):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.node_in = nn.Sequential(nn.Linear(BASE_NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.atom_gnn = nn.ModuleList([BondGINEBlock(hidden_dim, BASE_EDGE_DIM, dropout=dropout) for _ in range(3)])
        self.atom_to_motif_score = nn.Linear(hidden_dim, 1)
        self.motif_conv_self = nn.Linear(hidden_dim, hidden_dim)
        self.motif_conv_nbr = nn.Linear(hidden_dim, hidden_dim)
        self.motif_conv_norm = nn.LayerNorm(hidden_dim)
        self.motif_transformer = nn.ModuleList(
            [PreNormTransformerLayer(hidden_dim, heads=4, ffn_mult=2, dropout=dropout) for _ in range(2)]
        )
        self.motif_readout = nn.Linear(hidden_dim, 1)

        self.rel_emb = nn.Embedding(relation_count, 64)
        self.rel_q_film = nn.Linear(64, hidden_dim * 2)
        self.rel_k_film = self.rel_q_film if symmetric else nn.Linear(64, hidden_dim * 2)
        self.cross_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_pool_score = nn.Linear(hidden_dim, 1)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 6 + 64, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.rel_bias = nn.Embedding(relation_count, 1)
        nn.init.zeros_(self.rel_bias.weight)
        self.drop = nn.Dropout(dropout)

    def encode_motif_graphs(self, mol_batch: GraphData) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, e = base_2d_features(mol_batch)
        h = self.node_in(x)
        for layer in self.atom_gnn:
            h = layer(h, mol_batch.edge_index, e)

        sc = self.atom_to_motif_score(h).squeeze(-1)
        motifs, mask = pool_atoms_to_motifs_dense(h, mol_batch.batch, mol_batch.motif_id, mol_batch.num_motifs, sc)

        bsz, k_max, dim = motifs.shape
        if mol_batch.edge_index.numel() > 0:
            src, dst = mol_batch.edge_index[0], mol_batch.edge_index[1]
            m_src = mol_batch.motif_id[src].clamp(0, k_max - 1)
            m_dst = mol_batch.motif_id[dst].clamp(0, k_max - 1)
            cross_m = m_src != m_dst
            if cross_m.any():
                b_e = mol_batch.batch[src[cross_m]]
                flat_src = b_e * k_max + m_src[cross_m]
                flat_dst = b_e * k_max + m_dst[cross_m]
                flat_m = motifs.reshape(bsz * k_max, dim)
                nbr_agg = segment_mean(flat_m[flat_src], flat_dst, bsz * k_max).view(bsz, k_max, dim)
                motifs = self.motif_conv_norm(
                    motifs + self.drop(F.gelu(self.motif_conv_self(motifs) + self.motif_conv_nbr(nbr_agg)))
                )
                motifs = motifs * mask.unsqueeze(-1).to(motifs.dtype)

        for tf in self.motif_transformer:
            motifs = tf(motifs, mask)

        w_g = F.softmax(self.motif_readout(motifs).float().squeeze(-1).masked_fill(~mask, -1e9), dim=-1).to(motifs.dtype)
        global_h = (motifs * w_g.unsqueeze(-1)).sum(dim=1)
        return motifs, mask, global_h

    def _score_pairs(
        self,
        ma_feat: torch.Tensor,
        ma_mask: torch.Tensor,
        ga: torch.Tensor,
        mb_feat: torch.Tensor,
        mb_mask: torch.Tensor,
        gb: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        ka = max(1, int(ma_mask.sum(dim=1).max().item()))
        kb = max(1, int(mb_mask.sum(dim=1).max().item()))
        ma_f, ma_m = ma_feat[:, :ka], ma_mask[:, :ka]
        mb_f, mb_m = mb_feat[:, :kb], mb_mask[:, :kb]

        r = self.rel_emb(rel)
        g_q, b_q = self.rel_q_film(r).chunk(2, dim=-1)
        g_k, b_k = self.rel_k_film(r).chunk(2, dim=-1)

        qa = self.cross_q(ma_f * (1.0 + 0.25 * torch.tanh(g_q).unsqueeze(1)) + 0.25 * b_q.unsqueeze(1))
        kb_p = self.cross_k(mb_f * (1.0 + 0.25 * torch.tanh(g_k).unsqueeze(1)) + 0.25 * b_k.unsqueeze(1))
        va = self.cross_v(ma_f)
        vb = self.cross_v(mb_f)

        sim = torch.matmul(qa.float(), kb_p.float().transpose(1, 2)) / math.sqrt(self.hidden_dim)
        attn_ab = F.softmax(sim.masked_fill(~mb_m.unsqueeze(1), -1e9), dim=-1).to(ma_f.dtype)
        attn_ba = F.softmax(sim.transpose(1, 2).masked_fill(~ma_m.unsqueeze(1), -1e9), dim=-1).to(mb_f.dtype)

        ctx_a = torch.matmul(attn_ab, vb) * ma_m.unsqueeze(-1).to(ma_f.dtype)
        ctx_b = torch.matmul(attn_ba, va) * mb_m.unsqueeze(-1).to(mb_f.dtype)

        inter_a = ma_f * ctx_a
        inter_b = mb_f * ctx_b
        wa = F.softmax(self.cross_pool_score(inter_a).float().squeeze(-1).masked_fill(~ma_m, -1e9), dim=-1).to(ma_f.dtype)
        wb = F.softmax(self.cross_pool_score(inter_b).float().squeeze(-1).masked_fill(~mb_m, -1e9), dim=-1).to(mb_f.dtype)
        za_cross = (inter_a * wa.unsqueeze(-1)).sum(dim=1)
        zb_cross = (inter_b * wb.unsqueeze(-1)).sum(dim=1)

        feat = torch.cat([ga, gb, ga * gb, torch.abs(ga - gb), za_cross, zb_cross, r], dim=-1)
        return self.head(feat).squeeze(-1) + self.rel_bias(rel).squeeze(-1)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        motifs, mask, glob = self.encode_motif_graphs(packed_graphs.select(unique_drugs))
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        logits = self._score_pairs(motifs[ia], mask[ia], glob[ia], motifs[ib], mask[ib], glob[ib], rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(len(used_drugs), dtype=torch.long, device=device)
        k_max = max(1, int(packed_graphs.num_motifs[u_ids].max().item()))
        n_u = len(used_drugs)
        pad_m = torch.zeros((n_u, k_max, self.hidden_dim), dtype=torch.float32, device=device)
        pad_mask = torch.zeros((n_u, k_max), dtype=torch.bool, device=device)
        glob_all = torch.zeros((n_u, self.hidden_dim), dtype=torch.float32, device=device)
        for s in range(0, n_u, 256):
            e = min(n_u, s + 256)
            mf, mk, gl = self.encode_motif_graphs(packed_graphs.select(u_ids[s:e]))
            kk = mk.size(1)
            pad_m[s:e, :kk] = mf.float()
            pad_mask[s:e, :kk] = mk
            glob_all[s:e] = gl.float()
        return {"motifs": pad_m, "mask": pad_mask, "glob": glob_all, "id_to_row": id_to_row}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        return self._score_pairs(
            cache["motifs"][ra], cache["mask"][ra], cache["glob"][ra],
            cache["motifs"][rb], cache["mask"][rb], cache["glob"][rb],
            rel,
        )


class _GraphBaselineMixin(BaselineDDIModel):
    """Manages fast live-gradient batch drug encoding + epoch-refreshed neighbor cache & LOO basis adjacency."""

    needs_graph_context = True

    def _init_mol_cache(self, num_drugs: int, dim: int):
        self.register_buffer("_mol_cache", torch.zeros((num_drugs, dim), dtype=torch.float32), persistent=False)
        self._mol_cache_ready = False

    def _encode_mol_subset(self, mol_batch: GraphData) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def on_epoch_start(self, packed_graphs: PackedGraphStore) -> None:
        was_training = self.training
        self.eval()
        n = packed_graphs.num_drugs
        device = packed_graphs.device
        all_ids = torch.arange(n, dtype=torch.long, device=device)
        if self._mol_cache.size(0) != n or self._mol_cache.device != device:
            self._mol_cache = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=device)
        for s in range(0, n, 256):
            e = min(n, s + 256)
            self._mol_cache[s:e] = self._encode_mol_subset(packed_graphs.select(all_ids[s:e])).float()
        self._mol_cache_ready = True
        if was_training:
            self.train()

    def _get_full_mol_embeddings(self, packed_graphs: PackedGraphStore, unique_drugs: torch.Tensor) -> torch.Tensor:
        """Live gradients on unique_drugs in current batch + fresh detached features for remaining graph nodes."""
        if not self._mol_cache_ready or self._mol_cache.size(0) != packed_graphs.num_drugs:
            self.on_epoch_start(packed_graphs)
        x_u = self._encode_mol_subset(packed_graphs.select(unique_drugs))
        full = self._mol_cache.to(dtype=x_u.dtype, device=x_u.device).clone()
        full[unique_drugs] = x_u
        if self.training:
            with torch.no_grad():
                self._mol_cache[unique_drugs] = x_u.detach().float()
        return full

    @staticmethod
    def _build_basis_adj(
        ctx: FoldGraphContext,
        rel_comp: torch.Tensor,
        dtype: torch.dtype,
        mask_pairs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        edge_drop_p: float = 0.0,
    ) -> torch.Tensor:
        """Build exact basis-decomposed R-GCN adjacency tensor [B_bases, N, N] with optional LOO batch masking."""
        num_bases = rel_comp.size(1)
        n = ctx.num_drugs
        a_b = torch.zeros((num_bases, n, n), device=rel_comp.device, dtype=dtype)
        if ctx.ddi_pair_src.numel() > 0:
            edge_alpha = F.embedding_bag(
                ctx.ddi_rel_ids,
                rel_comp.float(),
                ctx.ddi_rel_offsets,
                per_sample_weights=ctx.ddi_rel_weights,
                mode="sum",
            ).to(dtype)
            if edge_drop_p > 0.0:
                keep = (torch.rand((edge_alpha.size(0), 1), device=edge_alpha.device) >= edge_drop_p).to(dtype)
                edge_alpha = edge_alpha * keep / (1.0 - edge_drop_p)
            a_b[:, ctx.ddi_pair_dst, ctx.ddi_pair_src] = edge_alpha.t()
        if mask_pairs is not None:
            da, db = mask_pairs
            a_b[:, da, db] = 0.0
            a_b[:, db, da] = 0.0
        return a_b


class BasisRGCNLayer(nn.Module):
    """Exact pure-PyTorch Basis-Decomposed Relational GCN layer (mathematically identical to PyG RGCNConv)."""

    def __init__(self, dim: int, num_bases: int = 8, dropout: float = 0.15):
        super().__init__()
        self.num_bases = num_bases
        self.w_self = nn.Linear(dim, dim)
        self.bases = nn.Parameter(torch.empty(num_bases, dim, dim))
        nn.init.xavier_uniform_(self.bases)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, a_b: torch.Tensor) -> torch.Tensor:
        """h: [N, D], a_b: [B_bases, N, N] -> [N, D]."""
        h_b = torch.einsum("nd,bdh->bnh", h, self.bases.to(h.dtype))
        agg = torch.bmm(a_b.to(h.dtype), h_b).sum(dim=0)
        return self.norm(F.elu(self.w_self(h) + self.drop(agg)))


class MRCGNNModel(_GraphBaselineMixin):
    """Molecular GNN + 2-layer Basis R-GCN strictly on Training DDI Graph + Dual-View Contrastive InfoNCE."""

    model_name = "MRCGNN"
    needs_graph_context = True

    def __init__(
        self,
        relation_count: int,
        graph_ctx: FoldGraphContext,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        symmetric: bool = False,
        num_bases: int = 8,
    ):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.num_bases = num_bases
        self.mol_encoder = LightweightMolGNNEncoder(hidden_dim, dropout=dropout)
        self._init_mol_cache(graph_ctx.num_drugs, hidden_dim)

        self.rel_comp1 = nn.Parameter(torch.empty(graph_ctx.num_dir_relations, num_bases))
        self.rel_comp2 = nn.Parameter(torch.empty(graph_ctx.num_dir_relations, num_bases))
        nn.init.xavier_uniform_(self.rel_comp1)
        nn.init.xavier_uniform_(self.rel_comp2)

        self.rgcn1 = BasisRGCNLayer(hidden_dim, num_bases=num_bases, dropout=dropout)
        self.rgcn2 = BasisRGCNLayer(hidden_dim, num_bases=num_bases, dropout=dropout)

        self.cl_proj_topo = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 64))
        self.cl_proj_mol = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 64))
        self.cl_temp = 0.2
        self.cl_weight = 0.10

        self.fuse_drug = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.head = RelationInteractionHead(hidden_dim, relation_count, rel_dim=64, hidden_dim=hidden_dim * 2, dropout=dropout)

    def _encode_mol_subset(self, mol_batch: GraphData) -> torch.Tensor:
        return self.mol_encoder(mol_batch)

    def _run_rgcn(self, x_mol: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
        h1 = self.rgcn1(x_mol, a1)
        h2 = self.rgcn2(h1, a2)
        return h2

    def _contrastive_infonce(
        self,
        x_mol: torch.Tensor,
        h_pos: torch.Tensor,
        h_neg: torch.Tensor,
        seen_mask: torch.Tensor,
    ) -> torch.Tensor:
        seen_idx = torch.nonzero(seen_mask, as_tuple=False).squeeze(-1)
        if seen_idx.numel() < 4:
            return x_mol.new_zeros(())
        if seen_idx.numel() > 256:
            perm = torch.randperm(seen_idx.numel(), device=seen_idx.device)[:256]
            seen_idx = seen_idx[perm]

        z_mol = F.normalize(self.cl_proj_mol(x_mol[seen_idx]).float(), dim=-1)
        z_pos = F.normalize(self.cl_proj_topo(h_pos[seen_idx]).float(), dim=-1)
        z_neg = F.normalize(self.cl_proj_topo(h_neg[seen_idx]).float(), dim=-1)

        sim_pos = torch.matmul(z_mol, z_pos.t()) / self.cl_temp
        sim_neg = torch.matmul(z_mol, z_neg.t()) / self.cl_temp
        logits = torch.cat([sim_pos, sim_neg], dim=1)
        targets = torch.arange(seen_idx.numel(), device=seen_idx.device, dtype=torch.long)
        return F.cross_entropy(logits, targets)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        ctx = self._ctx
        assert ctx is not None, "FoldGraphContext must be bound before MRCGNN forward"
        unique_drugs = torch.unique(torch.cat([da, db], dim=0), sorted=True)
        x_mol = self._get_full_mol_embeddings(packed_graphs, unique_drugs)

        mask_p = (da, db) if is_train else None
        drop_p = 0.10 if is_train else 0.0
        a1 = self._build_basis_adj(ctx, self.rel_comp1, x_mol.dtype, mask_pairs=mask_p, edge_drop_p=drop_p)
        a2 = self._build_basis_adj(ctx, self.rel_comp2, x_mol.dtype, mask_pairs=mask_p, edge_drop_p=drop_p)
        h_topo = self._run_rgcn(x_mol, a1, a2)

        aux_loss = x_mol.new_zeros(())
        if is_train and self.training:
            perm = torch.randperm(x_mol.size(0), device=x_mol.device)
            a1_neg = self._build_basis_adj(ctx, self.rel_comp1, x_mol.dtype, mask_pairs=mask_p, edge_drop_p=0.25)
            a2_neg = self._build_basis_adj(ctx, self.rel_comp2, x_mol.dtype, mask_pairs=mask_p, edge_drop_p=0.25)
            h_neg = self._run_rgcn(x_mol[perm], a1_neg, a2_neg)
            aux_loss = self.cl_weight * self._contrastive_infonce(x_mol, h_topo, h_neg, ctx.seen_mask)

        z = self.fuse_drug(torch.cat([x_mol, h_topo], dim=-1))
        logits = self.head(z[da], z[db], rel)
        return logits, aux_loss

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        ctx = self._ctx
        assert ctx is not None
        self.on_epoch_start(packed_graphs)
        x_mol = self._mol_cache.to(device)
        a1 = self._build_basis_adj(ctx, self.rel_comp1, x_mol.dtype, mask_pairs=None, edge_drop_p=0.0)
        a2 = self._build_basis_adj(ctx, self.rel_comp2, x_mol.dtype, mask_pairs=None, edge_drop_p=0.0)
        h_topo = self._run_rgcn(x_mol, a1, a2)
        z = self.fuse_drug(torch.cat([x_mol, h_topo], dim=-1))
        return {"z": z}

    def score_from_cache(self, cache, da, db, rel):
        z = cache["z"]
        return self.head(z[da], z[db], rel)


class SumGNNModel(_GraphBaselineMixin):
    """2-hop Heterogeneous Biomedical KG + Training-DDI Relation-Attention GNN + Enclosing Subgraph Summarizer."""

    model_name = "SumGNN"
    needs_graph_context = True

    def __init__(
        self,
        relation_count: int,
        graph_ctx: FoldGraphContext,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        symmetric: bool = False,
        num_bases: int = 6,
    ):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.num_kg = graph_ctx.num_kg_entities
        self.mol_encoder = LightweightMolGNNEncoder(hidden_dim, dropout=dropout)
        self._init_mol_cache(graph_ctx.num_drugs, hidden_dim)

        self.kg_ent_emb = nn.Parameter(torch.empty(self.num_kg, hidden_dim))
        nn.init.normal_(self.kg_ent_emb, mean=0.0, std=0.08)

        self.rel_comp1 = nn.Parameter(torch.empty(graph_ctx.num_dir_relations, num_bases))
        self.rel_comp2 = nn.Parameter(torch.empty(graph_ctx.num_dir_relations, num_bases))
        nn.init.xavier_uniform_(self.rel_comp1)
        nn.init.xavier_uniform_(self.rel_comp2)

        self.ddi_rgcn1 = BasisRGCNLayer(hidden_dim, num_bases=num_bases, dropout=dropout)
        self.ddi_rgcn2 = BasisRGCNLayer(hidden_dim, num_bases=num_bases, dropout=dropout)

        self.d2e_1 = nn.Linear(hidden_dim, hidden_dim)
        self.e2d_1 = nn.Linear(hidden_dim, hidden_dim)
        self.e_norm1 = nn.LayerNorm(hidden_dim)
        self.d_fuse1 = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.d2e_2 = nn.Linear(hidden_dim, hidden_dim)
        self.e2d_2 = nn.Linear(hidden_dim, hidden_dim)
        self.e_norm2 = nn.LayerNorm(hidden_dim)
        self.d_fuse2 = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.rel_emb = nn.Embedding(relation_count, 64)
        self.rel_to_kg_q = nn.Linear(64, hidden_dim)
        self.rel_to_ddi_q = nn.Linear(64, hidden_dim)
        self.multi_hop_proj = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 6 + 64 + 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.rel_bias = nn.Embedding(relation_count, 1)
        nn.init.zeros_(self.rel_bias.weight)
        self.drop = nn.Dropout(dropout)

    def _encode_mol_subset(self, mol_batch: GraphData) -> torch.Tensor:
        return self.mol_encoder(mol_batch)

    def _propagate_hetero(
        self,
        x_mol: torch.Tensor,
        ctx: FoldGraphContext,
        mask_pairs: Optional[Tuple[torch.Tensor, torch.Tensor]],
        drop_p: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = x_mol.dtype
        kg_b = ctx.kg_bipartite.to(dtype)
        a1 = self._build_basis_adj(ctx, self.rel_comp1, dtype, mask_pairs=mask_pairs, edge_drop_p=drop_p)
        a2 = self._build_basis_adj(ctx, self.rel_comp2, dtype, mask_pairs=mask_pairs, edge_drop_p=drop_p)

        h0 = x_mol
        e0 = self.kg_ent_emb.to(dtype)
        e1 = self.e_norm1(e0 + self.drop(F.gelu(self.d2e_1(torch.matmul(kg_b.t(), h0)))))
        m_kg1 = self.e2d_1(torch.matmul(kg_b, e1))
        m_ddi1 = self.ddi_rgcn1(h0, a1)
        h1 = self.d_fuse1(torch.cat([h0, m_kg1, m_ddi1], dim=-1))

        e2 = self.e_norm2(e1 + self.drop(F.gelu(self.d2e_2(torch.matmul(kg_b.t(), h1)))))
        m_kg2 = self.e2d_2(torch.matmul(kg_b, e2))
        m_ddi2 = self.ddi_rgcn2(h1, a2)
        h2 = self.d_fuse2(torch.cat([h1, m_kg2, m_ddi2], dim=-1))

        h_multi = self.multi_hop_proj(torch.cat([h0, h1, h2], dim=-1))
        return h_multi, h2, e2, a1

    def _summarize_and_score(
        self,
        h_multi: torch.Tensor,
        h2: torch.Tensor,
        e2: torch.Tensor,
        a_bin: torch.Tensor,
        ctx: FoldGraphContext,
        da: torch.Tensor,
        db: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        dtype = h_multi.dtype
        r = self.rel_emb(rel)

        kg_row = ctx.kg_bipartite_row.to(dtype)
        w_kg_shared = kg_row[da] * kg_row[db]
        kg_overlap = torch.log1p(w_kg_shared.float().sum(dim=-1, keepdim=True) * 10.0).to(dtype)
        q_kg = self.rel_to_kg_q(r)
        ent_attn = torch.sigmoid(torch.matmul(q_kg.float(), e2.float().t()) / math.sqrt(self.hidden_dim)).to(dtype)
        w_kg_att = w_kg_shared * ent_attn
        w_kg_norm = w_kg_att / w_kg_att.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        sub_kg = torch.matmul(w_kg_norm, e2)

        w_ddi_shared = a_bin[da] * a_bin[db]
        ddi_overlap = torch.log1p(w_ddi_shared.float().sum(dim=-1, keepdim=True)).to(dtype)
        q_ddi = self.rel_to_ddi_q(r)
        bridge_attn = torch.sigmoid(torch.matmul(q_ddi.float(), h2.float().t()) / math.sqrt(self.hidden_dim)).to(dtype)
        w_ddi_att = w_ddi_shared * bridge_attn
        w_ddi_norm = w_ddi_att / w_ddi_att.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        sub_ddi = torch.matmul(w_ddi_norm, h2)

        za, zb = h_multi[da], h_multi[db]
        feat = torch.cat([za, zb, za * zb, torch.abs(za - zb), sub_kg, sub_ddi, r, kg_overlap, ddi_overlap], dim=-1)
        return self.scorer(feat).squeeze(-1) + self.rel_bias(rel).squeeze(-1)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        ctx = self._ctx
        assert ctx is not None
        unique_drugs = torch.unique(torch.cat([da, db], dim=0), sorted=True)
        x_mol = self._get_full_mol_embeddings(packed_graphs, unique_drugs)
        mask_p = (da, db) if is_train else None
        drop_p = 0.10 if is_train else 0.0
        h_multi, h2, e2, _ = self._propagate_hetero(x_mol, ctx, mask_pairs=mask_p, drop_p=drop_p)

        a_bin = ctx.ddi_adj_bin.to(x_mol.dtype)
        if is_train:
            a_bin = a_bin.clone()
            a_bin[da, db] = 0.0
            a_bin[db, da] = 0.0
        logits = self._summarize_and_score(h_multi, h2, e2, a_bin, ctx, da, db, rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        ctx = self._ctx
        assert ctx is not None
        self.on_epoch_start(packed_graphs)
        x_mol = self._mol_cache.to(device)
        h_multi, h2, e2, _ = self._propagate_hetero(x_mol, ctx, mask_pairs=None, drop_p=0.0)
        return {"h_multi": h_multi, "h2": h2, "e2": e2, "a_bin": ctx.ddi_adj_bin.to(h_multi.dtype)}

    def score_from_cache(self, cache, da, db, rel):
        return self._summarize_and_score(
            cache["h_multi"], cache["h2"], cache["e2"], cache["a_bin"], self._ctx, da, db, rel
        )


class EmerGNNModel(_GraphBaselineMixin):
    """3-hop Source-Conditioned Heterogeneous KG + Training-DDI Path-Flow GNN with Molecular Fallback."""

    model_name = "EmerGNN"
    needs_graph_context = True

    def __init__(
        self,
        relation_count: int,
        graph_ctx: FoldGraphContext,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        symmetric: bool = False,
        flow_dim: int = 24,
        kg_bottleneck: int = 16,
        num_flow_channels: int = 4,
    ):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.num_hops = 3
        self.flow_dim = flow_dim
        self.kg_bottleneck = kg_bottleneck
        self.num_flow_channels = num_flow_channels
        self.mol_encoder = LightweightMolGNNEncoder(hidden_dim, dropout=dropout)
        self._init_mol_cache(graph_ctx.num_drugs, hidden_dim)

        self.flow_init = nn.Sequential(nn.Linear(hidden_dim, flow_dim), nn.LayerNorm(flow_dim), nn.GELU())

        self.rel_flow_comp = nn.Parameter(torch.empty(graph_ctx.num_dir_relations, num_flow_channels))
        nn.init.xavier_uniform_(self.rel_flow_comp)

        self.kg_down = nn.ModuleList([nn.Linear(flow_dim, kg_bottleneck) for _ in range(self.num_hops)])
        self.kg_ent_gate = nn.ParameterList(
            [nn.Parameter(torch.zeros(graph_ctx.num_kg_entities)) for _ in range(self.num_hops)]
        )
        self.kg_up = nn.ModuleList([nn.Linear(kg_bottleneck, flow_dim) for _ in range(self.num_hops)])
        self.ddi_flow_lin = nn.ModuleList(
            [nn.ModuleList([nn.Linear(flow_dim, flow_dim, bias=False) for _ in range(num_flow_channels)]) for _ in range(self.num_hops)]
        )
        self.flow_norms = nn.ModuleList([nn.LayerNorm(flow_dim) for _ in range(self.num_hops)])
        self.drop = nn.Dropout(dropout)

        total_flow_dim = flow_dim * self.num_hops
        self.rel_emb = nn.Embedding(relation_count, 64)
        self.flow_head = nn.Sequential(
            nn.Linear(total_flow_dim * 2 + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.mol_head = RelationInteractionHead(
            hidden_dim, relation_count, rel_dim=64, hidden_dim=hidden_dim * 2, dropout=dropout
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.rel_bias = nn.Embedding(relation_count, 1)
        nn.init.zeros_(self.rel_bias.weight)

    def _encode_mol_subset(self, mol_batch: GraphData) -> torch.Tensor:
        return self.mol_encoder(mol_batch)

    def _run_source_flow(
        self,
        source_ids: torch.Tensor,
        x_mol_sources: torch.Tensor,
        a_channels: torch.Tensor,
        kg_b: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Propagate L=3 hops of source-conditioned path flows [U, N, D_f] over KG + training DDI."""
        u_cnt = int(source_ids.numel())
        n = kg_b.size(0)
        df = self.flow_dim
        dtype = x_mol_sources.dtype

        f = torch.zeros((u_cnt, n, df), device=x_mol_sources.device, dtype=dtype)
        f[torch.arange(u_cnt, device=x_mol_sources.device), source_ids] = self.flow_init(x_mol_sources)

        hop_flows = []
        for l in range(self.num_hops):
            f_dn = self.kg_down[l](f)
            e_flow = torch.matmul(f_dn.transpose(1, 2).reshape(-1, n), kg_b)
            e_gate = torch.sigmoid(self.kg_ent_gate[l]).to(dtype).unsqueeze(0)
            e_flow = F.gelu(e_flow * e_gate)
            d_kg = torch.matmul(e_flow, kg_b.t()).view(u_cnt, self.kg_bottleneck, n).transpose(1, 2)
            df_kg = self.kg_up[l](d_kg)

            df_ddi = torch.zeros_like(f)
            for c in range(self.num_flow_channels):
                f_p = self.ddi_flow_lin[l][c](f)
                prop = torch.matmul(f_p.transpose(1, 2).reshape(-1, n), a_channels[c].t()).view(u_cnt, df, n).transpose(1, 2)
                df_ddi = df_ddi + prop

            f = self.flow_norms[l](f + self.drop(F.gelu(df_kg + df_ddi)))
            hop_flows.append(f)
        return hop_flows

    def _combine_scores(
        self,
        flow_ab: torch.Tensor,
        flow_ba: torch.Tensor,
        xa: torch.Tensor,
        xb: torch.Tensor,
        da: torch.Tensor,
        db: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self._ctx
        assert ctx is not None
        r = self.rel_emb(rel)
        s_flow = self.flow_head(torch.cat([flow_ab, flow_ba, r], dim=-1)).squeeze(-1)
        s_mol = self.mol_head(xa, xb, rel)

        norm_ab = torch.log1p(flow_ab.float().norm(dim=-1, keepdim=True))
        norm_ba = torch.log1p(flow_ba.float().norm(dim=-1, keepdim=True))
        gate_in = torch.cat(
            [
                ctx.has_kg_mask[da].float().unsqueeze(-1),
                ctx.has_kg_mask[db].float().unsqueeze(-1),
                ctx.seen_mask[da].float().unsqueeze(-1),
                ctx.seen_mask[db].float().unsqueeze(-1),
                norm_ab,
                norm_ba,
            ],
            dim=-1,
        ).to(s_flow.dtype)
        alpha = torch.sigmoid(self.fusion_gate(gate_in)).squeeze(-1)
        return alpha * s_flow + (1.0 - alpha) * s_mol + self.rel_bias(rel).squeeze(-1)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        ctx = self._ctx
        assert ctx is not None
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        x_mol_u = self.mol_encoder(packed_graphs.select(unique_drugs))

        mask_p = (da, db) if is_train else None
        drop_p = 0.10 if is_train else 0.0
        a_ch = self._build_basis_adj(ctx, self.rel_flow_comp, x_mol_u.dtype, mask_pairs=mask_p, edge_drop_p=drop_p)
        kg_b = ctx.kg_bipartite.to(x_mol_u.dtype)

        hop_flows = self._run_source_flow(unique_drugs, x_mol_u, a_ch, kg_b)
        flow_ab = torch.cat([hf[ia, db] for hf in hop_flows], dim=-1)
        flow_ba = torch.cat([hf[ib, da] for hf in hop_flows], dim=-1)

        logits = self._combine_scores(flow_ab, flow_ba, x_mol_u[ia], x_mol_u[ib], da, db, rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        ctx = self._ctx
        assert ctx is not None
        self.on_epoch_start(packed_graphs)
        x_mol = self._mol_cache.to(device)
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        n_u = len(used_drugs)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(n_u, dtype=torch.long, device=device)

        a_ch = self._build_basis_adj(ctx, self.rel_flow_comp, x_mol.dtype, mask_pairs=None, edge_drop_p=0.0)
        kg_b = ctx.kg_bipartite.to(x_mol.dtype)

        total_fd = self.flow_dim * self.num_hops
        table_bytes = n_u * n_u * total_fd * 2
        store_dev = device if table_bytes <= 256 * 1024 * 1024 else torch.device("cpu")
        flow_table = torch.empty((n_u, n_u, total_fd), dtype=torch.float16, device=store_dev)

        for s in range(0, n_u, 128):
            e = min(n_u, s + 128)
            chunk_ids = u_ids[s:e]
            hops = self._run_source_flow(chunk_ids, x_mol[chunk_ids], a_ch, kg_b)
            cat_h = torch.cat([hf[:, u_ids, :] for hf in hops], dim=-1).to(dtype=torch.float16, device=store_dev)
            flow_table[s:e] = cat_h

        return {"x_mol": x_mol, "flow_table": flow_table, "id_to_row": id_to_row, "device": device}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        ft = cache["flow_table"]
        if ft.device != da.device:
            ra_c, rb_c = ra.cpu(), rb.cpu()
            flow_ab = ft[ra_c, rb_c].to(device=da.device, dtype=cache["x_mol"].dtype)
            flow_ba = ft[rb_c, ra_c].to(device=da.device, dtype=cache["x_mol"].dtype)
        else:
            flow_ab = ft[ra, rb].to(cache["x_mol"].dtype)
            flow_ba = ft[rb, ra].to(cache["x_mol"].dtype)
        x_mol = cache["x_mol"]
        return self._combine_scores(flow_ab, flow_ba, x_mol[da], x_mol[db], da, db, rel)


class TIGERModel(_GraphBaselineMixin):
    """Dual-Channel Molecular Graph Transformer + Relation-Aware Biomedical KG/DDI Heterogeneous Graph Transformer."""

    model_name = "TIGER"
    needs_graph_context = True

    def __init__(
        self,
        relation_count: int,
        graph_ctx: FoldGraphContext,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        symmetric: bool = False,
    ):
        super().__init__(relation_count, hidden_dim, dropout, symmetric)
        self.heads = 4
        self.num_dir_rel = graph_ctx.num_dir_relations

        self.node_in = nn.Sequential(nn.Linear(BASE_NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.atom_deg_emb = nn.Embedding(16, hidden_dim)
        self.mol_gnn1 = BondGINEBlock(hidden_dim, BASE_EDGE_DIM, dropout=dropout)
        self.mol_gnn2 = BondGINEBlock(hidden_dim, BASE_EDGE_DIM, dropout=dropout)
        self.motif_score = nn.Linear(hidden_dim, 1)
        self.motif_deg_emb = nn.Embedding(16, hidden_dim)
        self.mol_tf = nn.ModuleList(
            [PreNormTransformerLayer(hidden_dim, heads=self.heads, ffn_mult=2, dropout=dropout) for _ in range(2)]
        )
        self.mol_readout = nn.Linear(hidden_dim, 1)

        self._init_mol_cache(graph_ctx.num_drugs, hidden_dim)

        self.kg_ent_emb = nn.Embedding(graph_ctx.num_kg_entities, hidden_dim)
        self.kg_w_proj = nn.Linear(1, hidden_dim)
        self.node_type_emb = nn.Embedding(3, hidden_dim)
        self.ddi_rel_token_emb = nn.Embedding(self.num_dir_rel, hidden_dim)
        self.rel_attn_bias = nn.Embedding(self.num_dir_rel + 2, self.heads)
        nn.init.normal_(self.kg_ent_emb.weight, mean=0.0, std=0.08)
        nn.init.zeros_(self.rel_attn_bias.weight)

        self.kg_tf = nn.ModuleList(
            [PreNormTransformerLayer(hidden_dim, heads=self.heads, ffn_mult=2, dropout=dropout) for _ in range(2)]
        )
        self.kg_out_proj = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.cross_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.rel_emb = nn.Embedding(relation_count, 64)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 8 + 64, hidden_dim * 3),
            nn.LayerNorm(hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.rel_bias = nn.Embedding(relation_count, 1)
        nn.init.zeros_(self.rel_bias.weight)

    def _encode_mol_subset(self, mol_batch: GraphData) -> torch.Tensor:
        """Channel 1: Molecular Graph Transformer with atom/motif structural degree encoding."""
        x, e = base_2d_features(mol_batch)
        n = x.size(0)
        deg = torch.zeros(n, dtype=torch.long, device=x.device)
        if mol_batch.edge_index.numel() > 0:
            deg.index_add_(0, mol_batch.edge_index[1], torch.ones(mol_batch.edge_index.size(1), dtype=torch.long, device=x.device))
        h = self.node_in(x) + self.atom_deg_emb(deg.clamp(0, 15))
        h = self.mol_gnn1(h, mol_batch.edge_index, e)
        h = self.mol_gnn2(h, mol_batch.edge_index, e)

        sc = self.motif_score(h).squeeze(-1)
        motifs, mask = pool_atoms_to_motifs_dense(h, mol_batch.batch, mol_batch.motif_id, mol_batch.num_motifs, sc)
        bsz, k_max, _ = motifs.shape
        m_deg = torch.zeros((bsz * k_max,), dtype=torch.long, device=x.device)
        if mol_batch.edge_index.numel() > 0:
            src, dst = mol_batch.edge_index[0], mol_batch.edge_index[1]
            ms = mol_batch.motif_id[src].clamp(0, k_max - 1)
            md = mol_batch.motif_id[dst].clamp(0, k_max - 1)
            cm = ms != md
            if cm.any():
                flat_d = mol_batch.batch[dst[cm]] * k_max + md[cm]
                m_deg.index_add_(0, flat_d, torch.ones_like(flat_d))
        motifs = (motifs + self.motif_deg_emb(m_deg.view(bsz, k_max).clamp(0, 15))) * mask.unsqueeze(-1).to(motifs.dtype)

        for tf in self.mol_tf:
            motifs = tf(motifs, mask)

        w = F.softmax(self.mol_readout(motifs).float().squeeze(-1).masked_fill(~mask, -1e9), dim=-1).to(motifs.dtype)
        return (motifs * w.unsqueeze(-1)).sum(dim=1)

    def _encode_kg_channel(
        self,
        drug_ids: torch.Tensor,
        x_mol_full: torch.Tensor,
        ctx: FoldGraphContext,
        batch_pair_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Channel 2: Relation-Aware Biomedical KG & Training-Fold DDI Graph Transformer."""
        u_cnt = int(drug_ids.numel())
        device = drug_ids.device
        dtype = x_mol_full.dtype

        self_tok = x_mol_full[drug_ids].unsqueeze(1) + self.node_type_emb.weight[0].to(dtype).view(1, 1, -1)
        self_mask = torch.ones((u_cnt, 1), dtype=torch.bool, device=device)

        kg_ids = ctx.tiger_kg_ids[drug_ids]
        kg_w = ctx.tiger_kg_weights[drug_ids]
        kg_mask = ctx.tiger_kg_mask[drug_ids]
        k_kg = kg_ids.size(1)
        kg_tok = (
            self.kg_ent_emb(kg_ids).to(dtype)
            + self.kg_w_proj(kg_w.to(dtype).unsqueeze(-1))
            + self.node_type_emb.weight[1].to(dtype).view(1, 1, -1)
        )

        ddi_nbrs = ctx.tiger_ddi_nbrs[drug_ids]
        ddi_rels = ctx.tiger_ddi_rels[drug_ids]
        ddi_mask = ctx.tiger_ddi_mask[drug_ids].clone()
        if batch_pair_mask is not None:
            is_query_partner = batch_pair_mask[drug_ids.unsqueeze(1), ddi_nbrs]
            ddi_mask = ddi_mask & (~is_query_partner)
        k_ddi = ddi_nbrs.size(1)
        ddi_tok = (
            x_mol_full[ddi_nbrs]
            + self.ddi_rel_token_emb(ddi_rels).to(dtype)
            + self.node_type_emb.weight[2].to(dtype).view(1, 1, -1)
        )

        tokens = torch.cat([self_tok, kg_tok, ddi_tok], dim=1)
        seq_mask = torch.cat([self_mask, kg_mask, ddi_mask], dim=1)
        seq_len = tokens.size(1)

        rel_types = torch.cat(
            [
                torch.full((u_cnt, 1), self.num_dir_rel, dtype=torch.long, device=device),
                torch.full((u_cnt, k_kg), self.num_dir_rel + 1, dtype=torch.long, device=device),
                ddi_rels,
            ],
            dim=1,
        )
        key_bias = self.rel_attn_bias(rel_types).permute(0, 2, 1)
        attn_bias = key_bias.unsqueeze(2) + 0.5 * key_bias.unsqueeze(3)

        h = tokens * seq_mask.unsqueeze(-1).to(dtype)
        for tf in self.kg_tf:
            h = tf(h, seq_mask, attn_bias=attn_bias)

        cls_out = h[:, 0, :]
        valid_f = seq_mask.to(dtype).unsqueeze(-1)
        mean_out = (h * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        return self.kg_out_proj(torch.cat([cls_out, mean_out], dim=-1))

    def _dual_channel_score(
        self,
        mol_a: torch.Tensor,
        kg_a: torch.Tensor,
        mol_b: torch.Tensor,
        kg_b: torch.Tensor,
        rel: torch.Tensor,
    ) -> torch.Tensor:
        ga = self.cross_gate(torch.cat([mol_a, kg_a], dim=-1))
        gb = self.cross_gate(torch.cat([mol_b, kg_b], dim=-1))
        fa = ga * mol_a + (1.0 - ga) * kg_a
        fb = gb * mol_b + (1.0 - gb) * kg_b
        r = self.rel_emb(rel)
        feat = torch.cat(
            [
                fa,
                fb,
                mol_a * mol_b,
                kg_a * kg_b,
                mol_a * kg_b,
                kg_a * mol_b,
                fa * fb,
                torch.abs(fa - fb),
                r,
            ],
            dim=-1,
        )
        return self.predictor(feat).squeeze(-1) + self.rel_bias(rel).squeeze(-1)

    def forward_batch(self, packed_graphs, da, db, rel, is_train=True):
        ctx = self._ctx
        assert ctx is not None
        unique_drugs, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)
        ia, ib = inv.view(-1, 2).unbind(dim=1)
        x_mol_full = self._get_full_mol_embeddings(packed_graphs, unique_drugs)

        batch_pair_mask = None
        if is_train:
            batch_pair_mask = torch.zeros((ctx.num_drugs, ctx.num_drugs), dtype=torch.bool, device=da.device)
            batch_pair_mask[da, db] = True
            batch_pair_mask[db, da] = True

        z_kg_u = self._encode_kg_channel(unique_drugs, x_mol_full, ctx, batch_pair_mask=batch_pair_mask)
        z_mol_u = x_mol_full[unique_drugs]
        logits = self._dual_channel_score(z_mol_u[ia], z_kg_u[ia], z_mol_u[ib], z_kg_u[ib], rel)
        return logits, logits.new_zeros(())

    @torch.no_grad()
    def prepare_eval_cache(self, packed_graphs, used_drugs, device):
        ctx = self._ctx
        assert ctx is not None
        self.on_epoch_start(packed_graphs)
        x_mol_full = self._mol_cache.to(device)
        u_ids = torch.tensor(used_drugs, dtype=torch.long, device=device)
        id_to_row = torch.full((packed_graphs.num_drugs,), -1, dtype=torch.long, device=device)
        id_to_row[u_ids] = torch.arange(len(used_drugs), dtype=torch.long, device=device)

        kg_chunks = []
        for s in range(0, len(used_drugs), 256):
            kg_chunks.append(self._encode_kg_channel(u_ids[s : s + 256], x_mol_full, ctx, batch_pair_mask=None))
        return {"z_mol": x_mol_full[u_ids], "z_kg": torch.cat(kg_chunks, dim=0), "id_to_row": id_to_row}

    def score_from_cache(self, cache, da, db, rel):
        ra, rb = cache["id_to_row"][da], cache["id_to_row"][db]
        return self._dual_channel_score(
            cache["z_mol"][ra], cache["z_kg"][ra], cache["z_mol"][rb], cache["z_kg"][rb], rel
        )


def build_baseline_model(
    model_name: str,
    relation_count: int,
    hidden_dim: int = 128,
    dropout: float = 0.15,
    symmetric: bool = False,
    graph_ctx: Optional[FoldGraphContext] = None,
) -> BaselineDDIModel:
    """Instantiate one of the 9 SOTA baselines by canonical name."""
    cname = canonical_model_name(model_name)
    if cname == "SSI-DDI":
        return SSIDDIModel(relation_count, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "GMPNN-CS":
        return GMPNNCSModel(relation_count, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "SA-DDI":
        return SADDIModel(relation_count, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "DSN-DDI":
        return DSNDDIModel(relation_count, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "MeTDDI":
        return MeTDDIModel(relation_count, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)

    if graph_ctx is None:
        raise ValueError(f"Baseline '{cname}' requires a strictly fold-restricted FoldGraphContext.")
    if cname == "MRCGNN":
        return MRCGNNModel(relation_count, graph_ctx=graph_ctx, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "SumGNN":
        return SumGNNModel(relation_count, graph_ctx=graph_ctx, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "EmerGNN":
        return EmerGNNModel(relation_count, graph_ctx=graph_ctx, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    if cname == "TIGER":
        return TIGERModel(relation_count, graph_ctx=graph_ctx, hidden_dim=hidden_dim, dropout=dropout, symmetric=symmetric)
    raise ValueError(f"Unhandled baseline model: {cname}")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
