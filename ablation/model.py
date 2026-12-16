"""Controlled feature and mechanism ablation variants for PharMOT-DDI."""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from dataset import (
    EA_FLAG_IDX, EB_FLAG_IDX, EDGE_DIM, FP_DIM, GLOBAL_DESC_DIM,
    NBR_FEAT_DIM, NODE_DIM, NUM_ANALOG_VIEWS, PHARMA_LATENT_DIM,
    REL_PRIOR_DIM, FoldKnowledgeContext, get_ablation_spec,
)


def _signed_log1p(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs() * scale)


class _DeviceFoldContext:
    def __init__(self, ctx: FoldKnowledgeContext, device: torch.device):
        self.spec = get_ablation_spec(ctx.ablation_slug)
        act = list(ctx.active_analog_views) if ctx.active_analog_views else [0]
        self.active_idx = torch.tensor(act, dtype=torch.long, device=device)
        self.has_active_nbr = bool(self.spec.use_kr_loo_nbr and len(ctx.active_analog_views) > 0)

        self.seen_mask = ctx.seen_mask.to(device)
        self.seen_col = ctx.seen_col.to(device)
        self.seen_ids = ctx.seen_ids.to(device)
        self.drug_pharma_eval = ctx.drug_pharma_eval.to(device)
        self.drug_pharma_oof = ctx.drug_pharma_oof.to(device)
        self.drug_pharma_true = ctx.drug_pharma_true.to(device)
        self.has_true_pharma_seen = ctx.has_true_pharma_seen.to(device)
        self.w_views = ctx.w_views.to(device)
        self.max_sim_views = ctx.max_sim_views.to(device)
        self.v0_norm = ctx.v0_norm.to(device)
        self.v1_norm = ctx.v1_norm.to(device)
        self.vp_norm = ctx.v_pharma_norm.to(device)
        self.vp_seen = self.vp_norm[self.seen_ids]
        self.adj_rel = ctx.adj_rel.to(device)
        self.adj_any = ctx.adj_any.to(device)
        self.deg_l_seen = ctx.deg_l_seen.to(device)
        self.deg_r_seen = ctx.deg_r_seen.to(device)
        self.inv_deg_rel = ctx.inv_deg_rel.to(device)
        self.prop_l_cold = ctx.prop_l_cold.to(device)
        self.prop_r_cold = ctx.prop_r_cold.to(device)

    def select_pharma(self, drug_ids: torch.Tensor, training: bool = False) -> torch.Tensor:
        if not self.spec.use_pkpd_oof:
            return torch.zeros((drug_ids.numel(), self.drug_pharma_eval.size(-1)), dtype=torch.float32, device=drug_ids.device)
        ph = self.drug_pharma_eval[drug_ids]
        if training:
            swap = (torch.rand((drug_ids.numel(), 1), device=drug_ids.device) < 0.25) & self.has_true_pharma_seen[drug_ids].unsqueeze(-1)
            ph = torch.where(swap, self.drug_pharma_oof[drug_ids], ph)
        return ph

    @torch.no_grad()
    def compute_pair_neighborhood(self, drug_a: torch.Tensor, drug_b: torch.Tensor, relation: torch.Tensor,
                                  use_exact_a: torch.Tensor, use_exact_b: torch.Tensor,
                                  is_train_batch: bool, labels: torch.Tensor | None = None) -> torch.Tensor:
        bsz, device, nv = drug_a.numel(), drug_a.device, NUM_ANALOG_VIEWS
        if not self.has_active_nbr:
            return torch.zeros((bsz, NBR_FEAT_DIM), dtype=torch.float32, device=device)

        wa, wb = self.w_views[:, drug_a, :], self.w_views[:, drug_b, :]
        ca, cb = self.seen_col[drug_a], self.seen_col[drug_b]
        ca_safe, cb_safe = ca.clamp_min(0), cb.clamp_min(0)
        both_seen_f = ((ca >= 0) & (cb >= 0)).to(torch.float32)
        ea_f = (use_exact_a & (ca >= 0)).to(torch.float32)
        eb_f = (use_exact_b & (cb >= 0)).to(torch.float32)
        both_exact_f = ea_f * eb_f

        s2_fwd = torch.empty((bsz, nv), dtype=torch.float32, device=device)
        s2_rev = torch.empty((bsz, nv), dtype=torch.float32, device=device)
        s1_a_exact = torch.empty((bsz, nv), dtype=torch.float32, device=device)
        s1_b_exact = torch.empty((bsz, nv), dtype=torch.float32, device=device)
        partner_proto = torch.empty((bsz, 4), dtype=torch.float32, device=device)
        topo_rel = torch.empty((bsz, 6), dtype=torch.float32, device=device)

        for start in range(0, bsz, 64):
            end = min(bsz, start + 64)
            m_len = end - start
            c_idx = torch.arange(m_len, device=device)
            da_c, db_c, r_c = drug_a[start:end], drug_b[start:end], relation[start:end]
            ca_c, cb_c = ca_safe[start:end], cb_safe[start:end]
            bs_c = both_seen_f[start:end].unsqueeze(-1)
            ea_c, eb_c = ea_f[start:end].unsqueeze(-1), eb_f[start:end].unsqueeze(-1)
            be_c = both_exact_f[start:end]

            wa_c = wa[:, start:end, :].permute(1, 0, 2)
            wb_c = wb[:, start:end, :].permute(1, 0, 2)
            m_rel = self.adj_rel[r_c].to(torch.float32)

            fwd_v = (torch.bmm(wa_c, m_rel) * wb_c).sum(-1)
            rev_v = (torch.bmm(wa_c, m_rel.transpose(1, 2)) * wb_c).sum(-1)
            if is_train_batch:
                w_ab, w_ba = self.w_views[:, da_c, cb_c].t(), self.w_views[:, db_c, ca_c].t()
                fwd_v = fwd_v - bs_c * w_ab * m_rel[c_idx, cb_c, ca_c].unsqueeze(-1) * w_ba
                rev_v = rev_v - bs_c * w_ab * m_rel[c_idx, ca_c, cb_c].unsqueeze(-1) * w_ba
            fwd_v[:, :3] = fwd_v[:, :3].clamp_min(0.0)
            rev_v[:, :3] = rev_v[:, :3].clamp_min(0.0)
            s2_fwd[start:end] = _signed_log1p(fwd_v, 50.0)
            s2_rev[start:end] = _signed_log1p(rev_v, 50.0)

            rows_a, cols_b = m_rel[c_idx, ca_c, :], m_rel[c_idx, :, cb_c]
            val_ea = (wb_c * rows_a.unsqueeze(1)).sum(-1); val_ea[:, :3] = val_ea[:, :3].clamp_min(0.0)
            s1_a_exact[start:end] = ea_c * _signed_log1p(val_ea, 25.0)
            val_eb = (wa_c * cols_b.unsqueeze(1)).sum(-1); val_eb[:, :3] = val_eb[:, :3].clamp_min(0.0)
            s1_b_exact[start:end] = eb_c * _signed_log1p(val_eb, 25.0)

            if self.spec.use_pkpd_oof:
                u_a, v_b = rows_a.clone(), cols_b.clone()
                if is_train_batch:
                    m_bs = both_seen_f[start:end] > 0.5
                    u_a[c_idx[m_bs], cb_c[m_bs]] = 0.0; v_b[c_idx[m_bs], ca_c[m_bs]] = 0.0
                else:
                    u_a[c_idx, cb_c] *= (1.0 - both_seen_f[start:end])
                    v_b[c_idx, ca_c] *= (1.0 - both_seen_f[start:end])
                sim_b_seen = (self.vp_norm[db_c] @ self.vp_seen.t()).clamp_min(0.0)
                sim_a_seen = (self.vp_norm[da_c] @ self.vp_seen.t()).clamp_min(0.0)
                partner_proto[start:end] = torch.stack([
                    ea_c.squeeze(-1) * (sim_b_seen * u_a).max(1).values,
                    ea_c.squeeze(-1) * (sim_b_seen * u_a).sum(1) / u_a.sum(1).clamp_min(1.0),
                    eb_c.squeeze(-1) * (sim_a_seen * v_b).max(1).values,
                    eb_c.squeeze(-1) * (sim_a_seen * v_b).sum(1) / v_b.sum(1).clamp_min(1.0),
                ], dim=-1)
            else:
                partner_proto[start:end] = 0.0
                u_a, v_b = rows_a.clone(), cols_b.clone()
                if is_train_batch:
                    m_bs = both_seen_f[start:end] > 0.5
                    u_a[c_idx[m_bs], cb_c[m_bs]] = 0.0; v_b[c_idx[m_bs], ca_c[m_bs]] = 0.0
                else:
                    u_a[c_idx, cb_c] *= (1.0 - both_seen_f[start:end])
                    v_b[c_idx, ca_c] *= (1.0 - both_seen_f[start:end])

            in_a, out_b = m_rel[c_idx, :, ca_c], m_rel[c_idx, cb_c, :]
            if is_train_batch:
                m_bs = both_seen_f[start:end] > 0.5
                in_a[c_idx[m_bs], cb_c[m_bs]] = 0.0; out_b[c_idx[m_bs], ca_c[m_bs]] = 0.0
            inv_r = self.inv_deg_rel[:, r_c].t()
            cn_dir = (u_a * v_b).sum(-1)
            aa_dir = (u_a * v_b * inv_r).sum(-1)
            cn_rev = (in_a * out_b).sum(-1)
            u_und, v_und = (u_a + in_a).clamp_max(1.0), (v_b + out_b).clamp_max(1.0)
            cn_und = (u_und * v_und).sum(-1)
            jacc_und = cn_und / (u_und.sum(-1) + v_und.sum(-1) - cn_und + 1.0)
            p3_raw = torch.bmm(u_a.unsqueeze(1), torch.bmm(m_rel.transpose(1, 2), v_b.unsqueeze(2))).squeeze(-1).squeeze(-1)
            topo_rel[start:end] = be_c.unsqueeze(-1) * torch.stack([
                torch.log1p(cn_dir) / 4.0, torch.log1p(aa_dir * 5.0) / 3.0,
                torch.log1p(cn_rev) / 4.0, torch.log1p(cn_und) / 4.5,
                jacc_und, torch.log1p((p3_raw - u_a.sum(-1) - v_b.sum(-1)).clamp_min(0.0)) / 6.0,
            ], dim=-1)

        m_any = self.adj_any.to(torch.float32)
        any_v = ((wa.permute(1, 0, 2) @ m_any) * wb.permute(1, 0, 2)).sum(-1)
        if is_train_batch:
            any_v = any_v - both_seen_f.unsqueeze(-1) * self.w_views[:, drug_a, cb_safe].t() * m_any[ca_safe, cb_safe].unsqueeze(-1) * self.w_views[:, drug_b, ca_safe].t()
        any_v[:, :3] = any_v[:, :3].clamp_min(0.0)
        s2_any = _signed_log1p(any_v, 15.0)

        any_a, any_b = m_any[ca_safe].clone(), m_any[cb_safe].clone()
        if is_train_batch:
            m_bs = both_seen_f > 0.5
            idx_all = torch.arange(bsz, device=device)
            any_a[idx_all[m_bs], cb_safe[m_bs]] = 0.0; any_b[idx_all[m_bs], ca_safe[m_bs]] = 0.0
        cn_any = (any_a * any_b).sum(-1)
        topo_any = both_exact_f.unsqueeze(-1) * torch.stack([torch.log1p(cn_any) / 5.5, cn_any / (any_a.sum(-1) + any_b.sum(-1) - cn_any + 1.0)], dim=-1)

        wa_ens, wb_ens = wa.index_select(0, self.active_idx).mean(0), wb.index_select(0, self.active_idx).mean(0)
        s1_any_a = ea_f * torch.log1p((m_any[ca_safe] * wb_ens).sum(-1).clamp_min(0.0) * 10.0)
        s1_any_b = eb_f * torch.log1p((m_any[:, cb_safe].t() * wa_ens).sum(-1).clamp_min(0.0) * 10.0)

        raw_dl, raw_dr = self.deg_l_seen[ca_safe, relation], self.deg_r_seen[cb_safe, relation]
        if is_train_batch and labels is not None:
            pos_f = (labels >= 0.5).to(torch.float32)
            raw_dl, raw_dr = (raw_dl - pos_f).clamp_min(0.0), (raw_dr - pos_f).clamp_min(0.0)
        deg_la, deg_rb = ea_f * (torch.log1p(raw_dl) / 5.0), eb_f * (torch.log1p(raw_dr) / 5.0)

        sim0 = (self.v0_norm[drug_a] * self.v0_norm[drug_b]).sum(-1, keepdim=True).clamp_min(0.0)
        sim1 = (self.v1_norm[drug_a] * self.v1_norm[drug_b]).sum(-1, keepdim=True).clamp_min(0.0)
        simp = (self.vp_norm[drug_a] * self.vp_norm[drug_b]).sum(-1, keepdim=True).clamp_min(0.0)
        conf_a = self.max_sim_views[drug_a].index_select(1, self.active_idx).mean(-1, keepdim=True)
        conf_b = self.max_sim_views[drug_b].index_select(1, self.active_idx).mean(-1, keepdim=True)

        return torch.cat([
            s2_fwd, s2_rev, s2_any,
            self.prop_l_cold[:, drug_a, relation].t() / 5.0,
            self.prop_r_cold[:, drug_b, relation].t() / 5.0,
            ea_f.unsqueeze(-1), eb_f.unsqueeze(-1),
            s1_a_exact, s1_b_exact, partner_proto,
            s1_any_a.unsqueeze(-1), s1_any_b.unsqueeze(-1),
            deg_la.unsqueeze(-1), deg_rb.unsqueeze(-1),
            (deg_la * deg_rb * 2.5).unsqueeze(-1), torch.minimum(deg_la, deg_rb).unsqueeze(-1),
            topo_rel, topo_any,
            sim0, sim1, simp, torch.maximum(sim0, simp),
            torch.minimum(conf_a, conf_b), conf_a * conf_b,
        ], dim=-1)


class ElectronicGLIMotifEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256, layers: int = 3, dropout: float = 0.15,
                 fp_dropout: float = 0.20, pharma_dim: int = PHARMA_LATENT_DIM + 1, ablation: str = 'F0'):
        super().__init__()
        self.spec = get_ablation_spec(ablation)
        self.use_gli = self.spec.use_gli_gnn
        self.hidden_dim, self.layers, self.pharma_latent = hidden_dim, layers, pharma_dim - 1

        self.node_in = nn.Sequential(nn.Linear(NODE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.edge_in = nn.Sequential(nn.Linear(EDGE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        fp_b = max(96, hidden_dim // 2)
        self.fp_drop = nn.Dropout(fp_dropout)
        self.fp_in = nn.Sequential(nn.Linear(FP_DIM, fp_b), nn.LayerNorm(fp_b), nn.GELU(),
                                   nn.Linear(fp_b, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.pharma_drop = nn.Dropout(dropout)
        self.pharma_in = nn.Sequential(nn.Linear(pharma_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        desc_h = max(64, hidden_dim // 2)
        self.desc_in = nn.Sequential(nn.Linear(GLOBAL_DESC_DIM, desc_h), nn.LayerNorm(desc_h), nn.GELU())
        self.glob_init = nn.Sequential(nn.Linear(hidden_dim * 2 + desc_h, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.convs = nn.ModuleList([GINEConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim)
        ), edge_dim=hidden_dim) for _ in range(layers)])
        self.node_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])

        if self.use_gli:
            self.edge_mlps = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)) for _ in range(layers)])
            self.edge_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
            self.node_gates = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
            self.node_glob_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(layers)])
            self.glob_mlps = nn.ModuleList([nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)) for _ in range(layers)])
            self.glob_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
            self.ctx_gate = nn.Linear(hidden_dim, hidden_dim)
            self.ctx_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.chem_out_proj = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim))
        self.chem_out_norm = nn.LayerNorm(hidden_dim)
        self.pharma_distill_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, self.pharma_latent)
        ) if self.spec.use_pkpd_oof else None
        self.motif_proj = nn.Linear(hidden_dim * 2 + 1, hidden_dim)
        self.motif_norm = nn.LayerNorm(hidden_dim)

    def forward(self, batch: Batch | Data, pharma_vec: torch.Tensor, return_distill: bool = False):
        num_mols = int(batch.num_graphs)
        x_in = batch.x * ((torch.rand((batch.x.size(0), 1), device=batch.x.device) >= 0.06).to(batch.x.dtype) if self.training else 1.0)
        x, edge_attr = self.node_in(x_in), self.edge_in(batch.edge_attr)

        fp_h = self.fp_in(self.fp_drop(batch.mol_fp.view(num_mols, -1)))
        ph_h = self.pharma_in(self.pharma_drop(pharma_vec))
        g = self.glob_init(torch.cat([fp_h, ph_h, self.desc_in(batch.mol_desc.view(num_mols, -1))], dim=-1))
        prior_skip = g

        has_edges = batch.edge_index.size(1) > 0
        src, dst = (batch.edge_index[0], batch.edge_index[1]) if has_edges else (None, None)
        edge_mol = batch.batch[src] if has_edges else None

        for idx in range(self.layers):
            if self.use_gli:
                if has_edges:
                    e_in = torch.cat([edge_attr + x[src] + x[dst], (x[src] - x[dst]).abs(), g[edge_mol]], dim=-1)
                    edge_attr = self.edge_norms[idx](edge_attr + self.dropout(self.edge_mlps[idx](e_in)))
                msg = self.convs[idx](x, batch.edge_index, edge_attr)
                g_ctx = torch.sigmoid(self.node_gates[idx](x)) * self.node_glob_projs[idx](g)[batch.batch]
                x = F.gelu(self.node_norms[idx](x + self.dropout(msg) + 0.25 * g_ctx))
                g_upd = self.glob_mlps[idx](torch.cat([g, global_mean_pool(x, batch.batch), global_max_pool(x, batch.batch)], dim=-1))
                g = self.glob_norms[idx](g + self.dropout(g_upd))
            else:
                msg = self.convs[idx](x, batch.edge_index, edge_attr)
                x = F.gelu(self.node_norms[idx](x + self.dropout(msg)))

        n_mean = global_mean_pool(x, batch.batch)
        g_out = g if self.use_gli else global_max_pool(x, batch.batch)
        h_mol = self.chem_out_norm(self.chem_out_proj(torch.cat([g_out, n_mean, ph_h], dim=-1)) + 0.5 * prior_skip)

        num_motifs = batch.num_motifs.view(-1).to(torch.long)
        motif_ptr = torch.zeros(num_mols + 1, dtype=torch.long, device=x.device)
        motif_ptr[1:] = torch.cumsum(num_motifs, dim=0)
        tot_m = int(motif_ptr[-1].item())
        gm_idx = motif_ptr[batch.batch] + batch.motif_id

        m_sum = x.new_zeros((tot_m, self.hidden_dim)).index_add_(0, gm_idx, x)
        m_cnt = x.new_zeros((tot_m, 1)).index_add_(0, gm_idx, x.new_ones((x.size(0), 1)))
        m_mean = m_sum / m_cnt.clamp_min(1.0)
        m_max = global_max_pool(x, gm_idx, size=tot_m)

        mol_cnt = x.new_zeros((num_mols, 1)).index_add_(0, batch.batch, x.new_ones((x.size(0), 1)))
        m_batch = torch.repeat_interleave(torch.arange(num_mols, device=x.device), num_motifs)
        raw_m = F.gelu(self.motif_proj(torch.cat([m_mean, m_max, m_cnt / mol_cnt[m_batch].clamp_min(1.0)], dim=-1)))
        if self.use_gli:
            ctx = torch.sigmoid(self.ctx_gate(raw_m)) * self.ctx_proj(self.dropout(h_mol)[m_batch])
            m_vec = self.motif_norm(raw_m + 0.3 * ctx)
        else:
            m_vec = self.motif_norm(raw_m)

        k_max = int(num_motifs.max().item())
        intra = torch.arange(tot_m, device=x.device) - motif_ptr[m_batch]
        dense_u = m_vec.new_zeros((num_mols, k_max, self.hidden_dim))
        mask = torch.zeros((num_mols, k_max), dtype=torch.bool, device=x.device)
        dense_u[m_batch, intra] = m_vec
        mask[m_batch, intra] = True

        if return_distill:
            pred_ph = F.normalize(self.pharma_distill_head(torch.cat([g_out, fp_h], dim=-1)), dim=-1) if self.pharma_distill_head is not None else None
            return h_mol, dense_u, mask, pred_ph
        return h_mol, dense_u, mask


class PrototypeRelationConditioner(nn.Module):
    def __init__(self, relation_count: int, relation_dim: int = 96, num_prototypes: int = 32,
                 prior_dim: int = REL_PRIOR_DIM, dropout: float = 0.15):
        super().__init__()
        self.relation_dim = relation_dim
        self.register_buffer('rel_prior', torch.zeros((relation_count, prior_dim), dtype=torch.float32))
        self.register_buffer('has_prior', torch.tensor(False, dtype=torch.bool))

        self.id_emb = nn.Embedding(relation_count, relation_dim)
        self.prior_mlp = nn.Sequential(nn.Linear(prior_dim, relation_dim), nn.LayerNorm(relation_dim), nn.GELU(), nn.Linear(relation_dim, relation_dim))
        self.q_norm = nn.LayerNorm(relation_dim)
        self.proto_keys = nn.Parameter(torch.randn(num_prototypes, relation_dim) / math.sqrt(relation_dim))
        self.proto_vals = nn.Parameter(torch.randn(num_prototypes, relation_dim) / math.sqrt(relation_dim))
        self.out_norm = nn.LayerNorm(relation_dim)
        self.dropout = nn.Dropout(dropout)

        self.rel_bias = nn.Embedding(relation_count, 1)
        nn.init.zeros_(self.rel_bias.weight)
        self.rel_bias_head = nn.Sequential(nn.Linear(relation_dim, relation_dim // 2), nn.GELU(), nn.Linear(relation_dim // 2, 1))
        nn.init.normal_(self.rel_bias_head[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.rel_bias_head[-1].bias)

    @torch.no_grad()
    def set_relation_prior(self, prior: torch.Tensor) -> None:
        self.rel_prior.copy_(prior.to(device=self.rel_prior.device, dtype=torch.float32))
        self.has_prior.fill_(True)

    def forward(self, relation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.id_emb(relation) + (self.prior_mlp(self.rel_prior[relation]) if bool(self.has_prior.item()) else 0.0)
        q = self.q_norm(q)
        attn = torch.softmax((q @ self.proto_keys.t()) / math.sqrt(self.relation_dim), dim=-1)
        rel_vec = self.out_norm(q + self.dropout(attn @ self.proto_vals))
        bias = self.rel_bias(relation).squeeze(-1) + 0.30 * torch.tanh(self.rel_bias_head(rel_vec).squeeze(-1))
        return rel_vec, bias


class DirectedPKPDRoleExpert(nn.Module):
    BANK_SIZE = 16

    def __init__(self, pharma_dim: int, relation_dim: int = 96, role_dim: int = 192,
                 dropout: float = 0.20, pkpd_mode: str = 'role_cross', use_calib: bool = True):
        super().__init__()
        self.in_dim, self.role_dim, self.pkpd_mode, self.use_calib = pharma_dim, role_dim, pkpd_mode, use_calib
        self.register_buffer('pk_bank', torch.zeros((self.BANK_SIZE, pharma_dim), dtype=torch.float32))
        self.register_buffer('has_pk_bank', torch.tensor(False, dtype=torch.bool))
        self.in_drop = nn.Dropout(dropout)

        if pkpd_mode == 'role_cross':
            self.eff_proj = nn.Sequential(nn.Linear(pharma_dim, role_dim), nn.LayerNorm(role_dim), nn.GELU(), nn.Linear(role_dim, role_dim), nn.LayerNorm(role_dim))
            self.sub_proj = nn.Sequential(nn.Linear(pharma_dim, role_dim), nn.LayerNorm(role_dim), nn.GELU(), nn.Linear(role_dim, role_dim), nn.LayerNorm(role_dim))
            self.pd_proj = nn.Sequential(nn.Linear(pharma_dim, role_dim), nn.LayerNorm(role_dim), nn.GELU(), nn.Linear(role_dim, role_dim), nn.LayerNorm(role_dim))
            self.rel_pk_fwd = nn.Linear(relation_dim, role_dim)
            self.rel_pk_rev = nn.Linear(relation_dim, role_dim)
            self.rel_pd = nn.Linear(relation_dim, role_dim)
            self.pair_norm = nn.LayerNorm(role_dim * 3)
            self.head = nn.Sequential(
                nn.Linear(role_dim * 3 + relation_dim, role_dim), nn.LayerNorm(role_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(role_dim, 1, bias=False),
            )
            nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)
        else:
            self.shared_proj = nn.Sequential(nn.Linear(pharma_dim, role_dim * 2), nn.LayerNorm(role_dim * 2), nn.GELU(), nn.Linear(role_dim * 2, role_dim), nn.LayerNorm(role_dim))
            self.concat_mlp = nn.Sequential(
                nn.Linear(role_dim * 4 + relation_dim, role_dim * 2), nn.LayerNorm(role_dim * 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(role_dim * 2, role_dim), nn.LayerNorm(role_dim), nn.GELU(), nn.Linear(role_dim, 1, bias=False),
            )
            nn.init.normal_(self.concat_mlp[-1].weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def update_bank(self, x_drugs: torch.Tensor, momentum: float = 0.08) -> None:
        if x_drugs.size(0) < 2:
            return
        sample = x_drugs.detach()[torch.linspace(0, x_drugs.size(0) - 1, steps=self.BANK_SIZE, device=x_drugs.device).long()]
        if not bool(self.has_pk_bank.item()):
            self.pk_bank.copy_(sample); self.has_pk_bank.fill_(True)
        else:
            self.pk_bank.lerp_(sample, momentum)

    def _raw_score(self, xa: torch.Tensor, xb: torch.Tensor, rel_vec: torch.Tensor) -> torch.Tensor:
        if self.pkpd_mode == 'concat_mlp':
            za, zb = self.shared_proj(xa), self.shared_proj(xb)
            return self.concat_mlp(torch.cat([za, zb, za * zb, (za - zb).abs(), rel_vec], dim=-1)).squeeze(-1)
        scale = 1.0 / math.sqrt(self.role_dim)
        ea, sa, pa = self.eff_proj(xa), self.sub_proj(xa), self.pd_proj(xa)
        eb, sb, pb = self.eff_proj(xb), self.sub_proj(xb), self.pd_proj(xb)
        s_lin = (
            ((ea * sb) * self.rel_pk_fwd(rel_vec)).sum(-1)
            + ((sa * eb) * self.rel_pk_rev(rel_vec)).sum(-1)
            + ((pa * pb) * self.rel_pd(rel_vec)).sum(-1)
        ) * scale
        return s_lin + self.head(torch.cat([self.pair_norm(torch.cat([ea * sb, sa * eb, pa * pb], dim=-1)), rel_vec], dim=-1)).squeeze(-1)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, relation: torch.Tensor, rel_vec: torch.Tensor) -> torch.Tensor:
        if self.training:
            xa, xb = self.in_drop(xa), self.in_drop(xb)
        raw = self._raw_score(xa, xb, rel_vec)
        if self.use_calib and bool(self.has_pk_bank.item()):
            uniq_r, inv_r = torch.unique(relation, return_inverse=True)
            m = self.BANK_SIZE
            u_rel = rel_vec.new_zeros((uniq_r.numel(), rel_vec.size(-1))).index_copy_(0, inv_r, rel_vec)
            ba = self.pk_bank.to(dtype=xa.dtype)
            bb = torch.roll(ba, shifts=m // 2, dims=0)
            rep_a = ba.unsqueeze(0).expand(uniq_r.numel(), m, -1).reshape(-1, self.in_dim)
            rep_b = bb.unsqueeze(0).expand(uniq_r.numel(), m, -1).reshape(-1, self.in_dim)
            rep_r = u_rel.unsqueeze(1).expand(uniq_r.numel(), m, -1).reshape(-1, rel_vec.size(-1))
            raw = raw - 0.85 * self._raw_score(rep_a, rep_b, rep_r).view(uniq_r.numel(), m).mean(1)[inv_r]
        return 6.0 * torch.tanh(raw / 6.0)


class LeanPKPDSynergyMatcher(nn.Module):
    NEG_INF = -1e9
    COMPAT_CAP = 8.0
    DUST_CAP = 6.0
    PROTO_BANK_SIZE = 16

    def __init__(self, hidden_dim: int, relation_count: int, relation_dim: int = 96,
                 rank: int = 32, sinkhorn_iters: int = 8, num_prototypes: int = 32,
                 dropout: float = 0.15, pharma_dim: int = PHARMA_LATENT_DIM + 1,
                 nbr_feat_dim: int = NBR_FEAT_DIM, ablation: str = 'F0'):
        super().__init__()
        self.spec = get_ablation_spec(ablation)
        self.ot_mode = self.spec.ot_mode
        self.use_gate_calib = self.spec.use_gate_and_calib
        self.hidden_dim, self.pair_rank, self.rank, self.sinkhorn_iters = hidden_dim, hidden_dim * 2, rank, sinkhorn_iters

        self.register_buffer('running_h_bank', torch.zeros((self.PROTO_BANK_SIZE, hidden_dim), dtype=torch.float32))
        self.register_buffer('running_u_bank', torch.zeros((self.PROTO_BANK_SIZE, 1, hidden_dim), dtype=torch.float32))
        self.register_buffer('has_h_bank', torch.tensor(False, dtype=torch.bool))

        self.rel_cond = PrototypeRelationConditioner(relation_count, relation_dim, num_prototypes, dropout=dropout)

        self.rel_bilin = nn.Sequential(nn.Linear(relation_dim, self.pair_rank), nn.GELU(), nn.Linear(self.pair_rank, self.pair_rank))
        self.dir_u = nn.Linear(hidden_dim, self.pair_rank)
        self.dir_v = nn.Linear(hidden_dim, self.pair_rank)
        self.glob_proj_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.glob_proj_b = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.glob_norm_a = nn.LayerNorm(hidden_dim)
        self.glob_norm_b = nn.LayerNorm(hidden_dim)
        gp_dim = hidden_dim * 4
        self.glob_pair_norm = nn.LayerNorm(gp_dim)
        self.glob_film = nn.Linear(relation_dim, gp_dim * 2)
        self.glob_mlp = nn.Sequential(
            nn.Linear(gp_dim + 1 + relation_dim, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1, bias=False),
        )

        self.base_diag = nn.Parameter(torch.full((hidden_dim,), 0.5))
        self.rel_diag = nn.Linear(relation_dim, hidden_dim)
        self.rel_factors = nn.Sequential(nn.Linear(relation_dim, hidden_dim * 2), nn.GELU(), nn.Linear(hidden_dim * 2, hidden_dim * rank * 2))
        self.rel_rank_weight = nn.Linear(relation_dim, rank)
        self.proj_qa = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.proj_kb = nn.Linear(hidden_dim, hidden_dim, bias=False)
        if self.ot_mode == 'partial_dustbin':
            self.dustbin_a = nn.Sequential(nn.Linear(hidden_dim + relation_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
            self.dustbin_b = nn.Sequential(nn.Linear(hidden_dim + relation_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.val_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_b = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_norm_a = nn.LayerNorm(hidden_dim)
        self.val_norm_b = nn.LayerNorm(hidden_dim)
        self.raw_temp = nn.Parameter(torch.tensor(0.0))
        self.local_pair_norm = nn.LayerNorm(hidden_dim * 4)
        self.local_film = nn.Linear(relation_dim, hidden_dim * 8)
        self.local_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4 + relation_dim, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 1, bias=False),
        )
        self.local_scale = nn.Linear(relation_dim, 1)

        self.pkpd_expert = DirectedPKPDRoleExpert(
            pharma_dim, relation_dim, role_dim=min(hidden_dim, 192), dropout=max(dropout, 0.20),
            pkpd_mode=self.spec.pkpd_mode, use_calib=self.use_gate_calib,
        ) if self.spec.use_pkpd_oof else None

        if self.spec.use_kr_loo_nbr:
            self.nbr_norm = nn.LayerNorm(nbr_feat_dim)
            self.nbr_mlp = nn.Sequential(
                nn.Linear(nbr_feat_dim + relation_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1),
            )
            self.nbr_linear = nn.Linear(nbr_feat_dim, 1)
        else:
            self.nbr_norm = self.nbr_mlp = self.nbr_linear = None

        self.expert_gate = nn.Sequential(nn.Linear(5 + relation_dim, 64), nn.GELU(), nn.Linear(64, 5)) if self.use_gate_calib else None
        self._reset_parameters()

    def _reset_parameters(self):
        if self.ot_mode == 'partial_dustbin':
            nn.init.normal_(self.dustbin_a[-1].weight, mean=0.0, std=0.02); nn.init.constant_(self.dustbin_a[-1].bias, -0.3)
            nn.init.normal_(self.dustbin_b[-1].weight, mean=0.0, std=0.02); nn.init.constant_(self.dustbin_b[-1].bias, -0.3)
        nn.init.zeros_(self.glob_film.weight); nn.init.zeros_(self.glob_film.bias)
        nn.init.zeros_(self.local_film.weight); nn.init.zeros_(self.local_film.bias)
        nn.init.normal_(self.glob_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.normal_(self.local_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.local_scale.weight); nn.init.constant_(self.local_scale.bias, 0.55)
        if self.nbr_mlp is not None:
            nn.init.normal_(self.nbr_mlp[-1].weight, mean=0.0, std=0.02); nn.init.zeros_(self.nbr_mlp[-1].bias)
            nn.init.normal_(self.nbr_linear.weight, mean=0.0, std=0.02); nn.init.zeros_(self.nbr_linear.bias)
        if self.expert_gate is not None:
            nn.init.zeros_(self.expert_gate[-1].weight); nn.init.zeros_(self.expert_gate[-1].bias)

    @torch.no_grad()
    def update_running_banks(self, h_unique: torch.Tensor, u_unique: torch.Tensor,
                             mask_unique: torch.Tensor, pk_unique: torch.Tensor, momentum: float = 0.08) -> None:
        if not self.use_gate_calib:
            return
        if self.pkpd_expert is not None:
            self.pkpd_expert.update_bank(pk_unique, momentum=momentum)
        if h_unique.size(0) < 2:
            return
        idx = torch.linspace(0, h_unique.size(0) - 1, steps=self.PROTO_BANK_SIZE, device=h_unique.device).long()
        h_s = h_unique.detach()[idx]
        u_sub, m_sub = u_unique.detach()[idx], mask_unique[idx].to(u_unique.dtype).unsqueeze(-1)
        u_s = (u_sub * m_sub).sum(1, keepdim=True) / m_sub.sum(1, keepdim=True).clamp_min(1.0)
        if not bool(self.has_h_bank.item()):
            self.running_h_bank.copy_(h_s); self.running_u_bank.copy_(u_s); self.has_h_bank.fill_(True)
        else:
            self.running_h_bank.lerp_(h_s, momentum); self.running_u_bank.lerp_(u_s, momentum)

    def _raw_global_score(self, ha: torch.Tensor, hb: torch.Tensor, rel_vec: torch.Tensor) -> torch.Tensor:
        s_bilin = ((self.dir_u(ha) * self.dir_v(hb)) * self.rel_bilin(rel_vec)).sum(-1) / math.sqrt(self.pair_rank)
        ga, gb = self.glob_norm_a(self.glob_proj_a(ha)), self.glob_norm_b(self.glob_proj_b(hb))
        g_cos = (F.normalize(ga, dim=-1) * F.normalize(gb, dim=-1)).sum(-1, keepdim=True)
        gamma, beta = self.glob_film(rel_vec).chunk(2, dim=-1)
        g_mod = self.glob_pair_norm(torch.cat([ga * gb, ga, gb, ga - gb], dim=-1)) * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        return s_bilin + self.glob_mlp(torch.cat([g_mod, g_cos, rel_vec], dim=-1)).squeeze(-1)

    def _global_score(self, ha: torch.Tensor, hb: torch.Tensor, relation: torch.Tensor, rel_vec: torch.Tensor) -> torch.Tensor:
        raw = self._raw_global_score(ha, hb, rel_vec)
        if self.use_gate_calib and bool(self.has_h_bank.item()):
            uniq_r, inv_r = torch.unique(relation, return_inverse=True)
            m = self.PROTO_BANK_SIZE
            u_rel = rel_vec.new_zeros((uniq_r.numel(), rel_vec.size(-1))).index_copy_(0, inv_r, rel_vec)
            ba = self.running_h_bank.to(dtype=ha.dtype)
            bb = torch.roll(ba, shifts=m // 2, dims=0)
            rep_a = ba.unsqueeze(0).expand(uniq_r.numel(), m, -1).reshape(-1, self.hidden_dim)
            rep_b = bb.unsqueeze(0).expand(uniq_r.numel(), m, -1).reshape(-1, self.hidden_dim)
            rep_r = u_rel.unsqueeze(1).expand(uniq_r.numel(), m, -1).reshape(-1, rel_vec.size(-1))
            raw = raw - 0.85 * self._raw_global_score(rep_a, rep_b, rep_r).view(uniq_r.numel(), m).mean(1)[inv_r]
        return 6.0 * torch.tanh(raw / 6.0)

    def _compatibility_and_dustbin(self, ua: torch.Tensor, ub: torch.Tensor, rel_vec: torch.Tensor):
        bsz, ka, dim = ua.shape
        kb = ub.size(1)
        temp = 0.15 + 0.85 * torch.sigmoid(self.raw_temp)
        diag_w = (torch.tanh(self.base_diag).unsqueeze(0) + torch.tanh(self.rel_diag(rel_vec))).unsqueeze(1)
        factors = self.rel_factors(rel_vec).view(bsz, 2, dim, self.rank)
        p_r, q_r = F.normalize(factors[:, 0], dim=1), F.normalize(factors[:, 1], dim=1)
        lam = (torch.tanh(self.rel_rank_weight(rel_vec)) / math.sqrt(self.rank)).unsqueeze(1)

        qa, kb_p = F.normalize(self.proj_qa(ua), dim=-1), F.normalize(self.proj_kb(ub), dim=-1)
        raw_c = (torch.bmm(qa * diag_w, kb_p.transpose(1, 2)) + torch.bmm(torch.bmm(qa, p_r) * lam, torch.bmm(kb_p, q_r).transpose(1, 2))) / temp
        compat = self.COMPAT_CAP * torch.tanh(raw_c / self.COMPAT_CAP)
        if self.ot_mode != 'partial_dustbin':
            return compat, None, None
        rel_n = F.normalize(rel_vec, dim=-1)
        da = self.DUST_CAP * torch.tanh(self.dustbin_a(torch.cat([F.normalize(ua, dim=-1), rel_n.unsqueeze(1).expand(-1, ka, -1)], dim=-1)).squeeze(-1) / self.DUST_CAP)
        db = self.DUST_CAP * torch.tanh(self.dustbin_b(torch.cat([F.normalize(ub, dim=-1), rel_n.unsqueeze(1).expand(-1, kb, -1)], dim=-1)).squeeze(-1) / self.DUST_CAP)
        return compat, da, db

    def _align_motifs(self, compat: torch.Tensor, dust_a: torch.Tensor | None, dust_b: torch.Tensor | None,
                      mask_a: torch.Tensor, mask_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, ka, kb = compat.shape
        ka_c = mask_a.sum(1).clamp_min(1).to(compat.dtype)
        kb_c = mask_b.sum(1).clamp_min(1).to(compat.dtype)
        v_pair = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)

        if self.ot_mode == 'cross_attn':
            s_m = compat.masked_fill(~v_pair, self.NEG_INF)
            attn_ab = torch.softmax(s_m, dim=2) * v_pair.to(compat.dtype)
            attn_ba = torch.softmax(s_m, dim=1) * v_pair.to(compat.dtype)
            pi = 0.5 * (attn_ab / ka_c.view(bsz, 1, 1) + attn_ba / kb_c.view(bsz, 1, 1))
            return pi, compat.new_ones((bsz,))

        log_s = compat.new_full((bsz, ka + 1, kb + 1), self.NEG_INF)
        log_s[:, :ka, :kb] = compat.masked_fill(~v_pair, self.NEG_INF)
        log_s[:, :ka, kb] = dust_a.masked_fill(~mask_a, self.NEG_INF)
        log_s[:, ka, :kb] = dust_b.masked_fill(~mask_b, self.NEG_INF)
        log_s[:, ka, kb] = 0.0

        v_row = torch.cat([mask_a, mask_a.new_ones((bsz, 1))], dim=1)
        v_col = torch.cat([mask_b, mask_b.new_ones((bsz, 1))], dim=1)
        log_mu = compat.new_full((bsz, ka + 1), self.NEG_INF)
        log_mu[:, :ka] = (-torch.log(ka_c)).unsqueeze(1).expand(-1, ka); log_mu[:, ka] = 0.0
        log_mu = log_mu.masked_fill(~v_row, self.NEG_INF)
        log_nu = compat.new_full((bsz, kb + 1), self.NEG_INF)
        log_nu[:, :kb] = (-torch.log(kb_c)).unsqueeze(1).expand(-1, kb); log_nu[:, kb] = 0.0
        log_nu = log_nu.masked_fill(~v_col, self.NEG_INF)

        u_log = torch.zeros_like(log_mu).masked_fill(~v_row, self.NEG_INF)
        v_log = torch.zeros_like(log_nu).masked_fill(~v_col, self.NEG_INF)
        for _ in range(self.sinkhorn_iters):
            u_log = (log_mu - torch.logsumexp(log_s + v_log.unsqueeze(1), dim=2)).masked_fill(~v_row, self.NEG_INF)
            v_log = (log_nu - torch.logsumexp(log_s + u_log.unsqueeze(2), dim=1)).masked_fill(~v_col, self.NEG_INF)

        log_pi = log_s + u_log.unsqueeze(2) + v_log.unsqueeze(1)
        pi = torch.exp(log_pi[:, :ka, :kb]) * v_pair.to(compat.dtype)
        pi_da = torch.exp(log_pi[:, :ka, kb]) * mask_a.to(compat.dtype)
        pi_db = torch.exp(log_pi[:, ka, :kb]) * mask_b.to(compat.dtype)
        ma, mb = pi.sum(2), pi.sum(1)
        pa = (ma / (ma + pi_da + 1e-8)) * mask_a.to(compat.dtype)
        pb = (mb / (mb + pi_db + 1e-8)) * mask_b.to(compat.dtype)
        gate = 0.5 * (pa.pow(2).sum(1) / (pa.sum(1) + 1e-8) + pb.pow(2).sum(1) / (pb.sum(1) + 1e-8))
        return pi, gate

    def _raw_local_score(self, ua: torch.Tensor, ub: torch.Tensor, rel_vec: torch.Tensor, pi: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        denom = pi.sum((1, 2)).clamp_min(1e-8).unsqueeze(-1)
        za, zb = self.val_norm_a(self.val_a(ua)), self.val_norm_b(self.val_b(ub))
        e_mult = (za * torch.bmm(pi, zb)).sum(1) / denom
        e_a = (za * pi.sum(2, keepdim=True)).sum(1) / denom
        e_b = (zb * pi.sum(1, keepdim=True).transpose(1, 2)).sum(1) / denom
        gamma, beta = self.local_film(rel_vec).chunk(2, dim=-1)
        l_mod = self.local_pair_norm(torch.cat([e_mult, e_a, e_b, e_a - e_b], dim=-1)) * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        alpha = F.softplus(self.local_scale(rel_vec).squeeze(-1)) * (0.25 + 0.75 * gate)
        return alpha * self.local_mlp(torch.cat([l_mod, rel_vec], dim=-1)).squeeze(-1)

    def _local_score(self, ua: torch.Tensor, mask_a: torch.Tensor, ub: torch.Tensor, mask_b: torch.Tensor,
                     relation: torch.Tensor, rel_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        compat, da, db = self._compatibility_and_dustbin(ua, ub, rel_vec)
        pi, gate = self._align_motifs(compat, da, db, mask_a, mask_b)
        raw_loc = self._raw_local_score(ua, ub, rel_vec, pi, gate)
        if self.use_gate_calib and bool(self.has_h_bank.item()):
            uniq_r, inv_r = torch.unique(relation, return_inverse=True)
            m = self.PROTO_BANK_SIZE
            u_rel = rel_vec.new_zeros((uniq_r.numel(), rel_vec.size(-1))).index_copy_(0, inv_r, rel_vec)
            ba = self.running_u_bank.to(dtype=ua.dtype)
            bb = torch.roll(ba, shifts=m // 2, dims=0)
            rep_a = ba.unsqueeze(0).expand(uniq_r.numel(), m, 1, -1).reshape(-1, 1, self.hidden_dim)
            rep_b = bb.unsqueeze(0).expand(uniq_r.numel(), m, 1, -1).reshape(-1, 1, self.hidden_dim)
            rep_r = u_rel.unsqueeze(1).expand(uniq_r.numel(), m, -1).reshape(-1, rel_vec.size(-1))
            n_rep = rep_a.size(0)
            raw_loc = raw_loc - 0.85 * self._raw_local_score(rep_a, rep_b, rep_r, ua.new_full((n_rep, 1, 1), 0.5), ua.new_full((n_rep,), 0.5)).view(uniq_r.numel(), m).mean(1)[inv_r]
        return 4.5 * torch.tanh(raw_loc / 4.5), gate

    def _neighborhood_score(self, nbr_feats: torch.Tensor, rel_vec: torch.Tensor) -> torch.Tensor:
        if self.nbr_mlp is None:
            return nbr_feats.new_zeros((nbr_feats.size(0),))
        return self.nbr_mlp(torch.cat([self.nbr_norm(nbr_feats), rel_vec], dim=-1)).squeeze(-1) + self.nbr_linear(nbr_feats).squeeze(-1)

    def forward(self, ha: torch.Tensor, ua: torch.Tensor, mask_a: torch.Tensor,
                hb: torch.Tensor, ub: torch.Tensor, mask_b: torch.Tensor,
                pka: torch.Tensor, pkb: torch.Tensor, relation: torch.Tensor,
                nbr_feats: torch.Tensor, return_aux: bool = False):
        rel_vec, rel_bias = self.rel_cond(relation)
        s_glob = self._global_score(ha, hb, relation, rel_vec)
        s_loc, gate = self._local_score(ua, mask_a, ub, mask_b, relation, rel_vec)
        s_pkpd = self.pkpd_expert(pka, pkb, relation, rel_vec) if self.pkpd_expert is not None else s_glob.new_zeros((s_glob.size(0),))
        s_nbr = self._neighborhood_score(nbr_feats, rel_vec)

        if self.expert_gate is not None:
            ea_f = nbr_feats[:, EA_FLAG_IDX:EA_FLAG_IDX + 1]
            eb_f = nbr_feats[:, EB_FLAG_IDX:EB_FLAG_IDX + 1]
            g_raw = self.expert_gate(torch.cat([ea_f, eb_f, ea_f * eb_f, nbr_feats[:, -2:], rel_vec], dim=-1))
            w = 0.40 + 1.20 * torch.sigmoid(g_raw[:, :4])
            ep_shift = 0.80 * torch.tanh(g_raw[:, 4])
            logits = w[:, 0] * s_glob + w[:, 1] * s_loc + w[:, 2] * s_pkpd + w[:, 3] * s_nbr + rel_bias + ep_shift
        else:
            logits = s_glob + s_loc + s_pkpd + s_nbr + rel_bias

        if return_aux:
            return logits, gate, s_glob + s_loc + rel_bias, s_pkpd, s_nbr
        return logits, gate


class RouteAModel(nn.Module):
    def __init__(self, relation_count: int, hidden_dim: int = 256, layers: int = 3,
                 relation_dim: int = 96, dropout: float = 0.15, rank: int = 32,
                 sinkhorn_iters: int = 8, num_prototypes: int = 32, fp_dropout: float = 0.20,
                 pharma_dim: int = PHARMA_LATENT_DIM + 1, nbr_feat_dim: int = NBR_FEAT_DIM, ablation: str = 'F0'):
        super().__init__()
        self.spec = get_ablation_spec(ablation)
        self._ctx: _DeviceFoldContext | None = None
        self.encoder = ElectronicGLIMotifEncoder(hidden_dim, layers, dropout, fp_dropout, pharma_dim, ablation=self.spec.slug)
        self.matcher = LeanPKPDSynergyMatcher(hidden_dim, relation_count, relation_dim, rank, sinkhorn_iters, num_prototypes, dropout, pharma_dim, nbr_feat_dim, ablation=self.spec.slug)

    def bind_fold_context(self, fold_ctx: FoldKnowledgeContext | _DeviceFoldContext, device: torch.device) -> _DeviceFoldContext:
        self._ctx = fold_ctx if isinstance(fold_ctx, _DeviceFoldContext) else _DeviceFoldContext(fold_ctx, device)
        return self._ctx

    def set_relation_prior(self, prior: torch.Tensor) -> None:
        self.matcher.rel_cond.set_relation_prior(prior)

    def get_pkpd_features(self, drug_ids: torch.Tensor) -> torch.Tensor:
        if self._ctx is None:
            raise RuntimeError('Fold context not bound')
        return self._ctx.select_pharma(drug_ids, training=self.training)

    def encode_drugs(self, mol_batch: Batch | Data, drug_ids: torch.Tensor, return_distill: bool = False):
        if self._ctx is None:
            raise RuntimeError('Fold context not bound')
        return self.encoder(mol_batch, self._ctx.select_pharma(drug_ids, training=self.training), return_distill=return_distill)

    def compute_eval_neighborhood(self, drug_a: torch.Tensor, drug_b: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
        if self._ctx is None:
            raise RuntimeError('Fold context not bound')
        return self._ctx.compute_pair_neighborhood(drug_a, drug_b, relation, self._ctx.seen_mask[drug_a], self._ctx.seen_mask[drug_b], False)

    def forward_precomputed(self, ha: torch.Tensor, ua: torch.Tensor, mask_a: torch.Tensor,
                            hb: torch.Tensor, ub: torch.Tensor, mask_b: torch.Tensor,
                            relation: torch.Tensor, drug_a: torch.Tensor, drug_b: torch.Tensor,
                            pka: torch.Tensor | None = None, pkb: torch.Tensor | None = None,
                            nbr_feats: torch.Tensor | None = None, return_aux: bool = False):
        if self._ctx is None:
            raise RuntimeError('Fold context not bound')
        if pka is None:
            pka = self.get_pkpd_features(drug_a)
        if pkb is None:
            pkb = self.get_pkpd_features(drug_b)
        if nbr_feats is None:
            nbr_feats = self.compute_eval_neighborhood(drug_a, drug_b, relation)
        return self.matcher(ha, ua, mask_a, hb, ub, mask_b, pka, pkb, relation, nbr_feats, return_aux=return_aux)

    @torch.no_grad()
    def precompute_drug_table(self, graphs: Dict[int, Data] | Sequence[Data], drug_ids: Sequence[int],
                              device: torch.device, chunk_size: int = 256) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        drug_ids = sorted(set(int(i) for i in drug_ids))
        enc_h, enc_u, enc_m, k_glob = [], [], [], 1
        for st in range(0, len(drug_ids), chunk_size):
            part = drug_ids[st:st + chunk_size]
            h, u, m = self.encode_drugs(Batch.from_data_list([graphs[i] for i in part]).to(device), torch.tensor(part, dtype=torch.long, device=device))
            k_glob = max(k_glob, u.size(1))
            enc_h.append(h); enc_u.append(u); enc_m.append(m)

        table_h = torch.cat(enc_h, dim=0)
        table_u = torch.zeros((len(drug_ids), k_glob, self.encoder.hidden_dim), dtype=torch.float32, device=device)
        table_m = torch.zeros((len(drug_ids), k_glob), dtype=torch.bool, device=device)
        cur = 0
        for u, m in zip(enc_u, enc_m):
            n, k, _ = u.shape
            table_u[cur:cur + n, :k], table_m[cur:cur + n, :k] = u, m
            cur += n
        id_to_row = torch.full((max(drug_ids) + 1,), -1, dtype=torch.long, device=device)
        id_to_row[torch.tensor(drug_ids, dtype=torch.long, device=device)] = torch.arange(len(drug_ids), dtype=torch.long, device=device)
        return table_h, table_u, table_m, id_to_row
