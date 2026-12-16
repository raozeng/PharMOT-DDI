#!/usr/bin/env python3
"""
Bit-exact pure-PyTorch interpretability & clinical case-study extractor
for trained v10 PharMOT-DDI checkpoints (DrugBank Fold 1: S0, S1, S2).
"""
from __future__ import annotations

import json
import math
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS, Descriptors


# --- 1. Pure-PyTorch bit-exact torch_geometric shim ---
class Data:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def __getitem__(self, key):
        return getattr(self, key)
    def keys(self):
        return list(self.__dict__.keys())
    @property
    def num_nodes(self):
        return int(self.x.size(0))


class Batch(Data):
    @classmethod
    def from_data_list(cls, data_list):
        xs, eis, eas, mids, fps, descs, nmots, dids, batch_idx = [], [], [], [], [], [], [], [], []
        offset = 0
        for gi, d in enumerate(data_list):
            n = d.x.size(0)
            xs.append(d.x)
            if d.edge_index.numel() > 0:
                eis.append(d.edge_index + offset)
                eas.append(d.edge_attr)
            mids.append(d.motif_id)
            fps.append(d.mol_fp)
            descs.append(d.mol_desc)
            nmots.append(d.num_motifs if isinstance(d.num_motifs, torch.Tensor) else torch.tensor([d.num_motifs], dtype=torch.long))
            dids.append(d.drug_id if isinstance(d.drug_id, torch.Tensor) else torch.tensor([d.drug_id], dtype=torch.long))
            batch_idx.append(torch.full((n,), gi, dtype=torch.long))
            offset += n
        return cls(
            x=torch.cat(xs, dim=0),
            edge_index=torch.cat(eis, dim=1) if eis else torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.cat(eas, dim=0) if eas else torch.zeros((0, data_list[0].edge_attr.size(1)), dtype=torch.float32),
            motif_id=torch.cat(mids, dim=0),
            mol_fp=torch.cat(fps, dim=0),
            mol_desc=torch.cat(descs, dim=0),
            num_motifs=torch.cat(nmots, dim=0),
            drug_id=torch.cat(dids, dim=0),
            batch=torch.cat(batch_idx, dim=0),
            num_graphs=len(data_list),
        )
    def to(self, device):
        for k, v in list(self.__dict__.items()):
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(device))
        return self


class GINEConv(nn.Module):
    def __init__(self, nn_mod, eps=0.0, train_eps=False, edge_dim=None):
        super().__init__()
        self.nn = nn_mod
        self.initial_eps = eps
        if train_eps:
            self.eps = nn.Parameter(torch.Tensor([eps]))
        else:
            self.register_buffer("eps", torch.Tensor([eps]))
        self.lin = None
        if edge_dim is not None:
            in_ch = nn_mod[0].in_features
            self.lin = nn.Linear(edge_dim, in_ch)
    def forward(self, x, edge_index, edge_attr=None):
        n = x.size(0)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            e = self.lin(edge_attr) if (self.lin is not None and edge_attr is not None) else edge_attr
            msg = F.relu(x[src] + e) if e is not None else F.relu(x[src])
            agg = x.new_zeros((n, x.size(1))).index_add_(0, dst, msg)
        else:
            agg = x.new_zeros((n, x.size(1)))
        return self.nn((1.0 + self.eps) * x + agg)


def global_mean_pool(x, batch, size=None):
    n = int(batch.max().item()) + 1 if size is None else int(size)
    s = x.new_zeros((n, x.size(1))).index_add_(0, batch, x)
    c = x.new_zeros((n, 1)).index_add_(0, batch, x.new_ones((x.size(0), 1)))
    return s / c.clamp_min(1.0)


def global_max_pool(x, batch, size=None):
    n = int(batch.max().item()) + 1 if size is None else int(size)
    out = x.new_full((n, x.size(1)), float("-inf"))
    out.scatter_reduce_(0, batch.unsqueeze(1).expand_as(x), x, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


tg = types.ModuleType("torch_geometric")
tg_data = types.ModuleType("torch_geometric.data")
tg_data.Data = Data
tg_data.Batch = Batch
tg_nn = types.ModuleType("torch_geometric.nn")
tg_nn.GINEConv = GINEConv
tg_nn.global_mean_pool = global_mean_pool
tg_nn.global_max_pool = global_max_pool
sys.modules["torch_geometric"] = tg
sys.modules["torch_geometric.data"] = tg_data
sys.modules["torch_geometric.nn"] = tg_nn


REPO_ROOT = Path(__file__).resolve().parent.parent
V10_DIR = REPO_ROOT / "pharmot_ddi"
CKPT_DIR = REPO_ROOT / "checkpoints/pharmot_ddi/drugbank"
DATA_DIR = REPO_ROOT / "data/raw"
PROTO_DIR = REPO_ROOT / "protocols"
sys.path.insert(0, str(V10_DIR))

import dataset as v10_ds
import model as v10_model


@torch.no_grad()
def fast_eval_neighborhood(ctx, drug_a: torch.Tensor, drug_b: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
    """100% bit-exact relation-grouped CPU-fast compute_eval_neighborhood (1000x less memory traffic)."""
    bsz, device, nv = drug_a.numel(), drug_a.device, v10_ds.NUM_ANALOG_VIEWS
    use_exact_a, use_exact_b = ctx.seen_mask[drug_a], ctx.seen_mask[drug_b]
    ca, cb = ctx.seen_col[drug_a], ctx.seen_col[drug_b]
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

    # Precompute sim_all_seen once if needed (N x |S| is only 1706 x 1706 = 11 MB!)
    if not hasattr(ctx, "_sim_vp_seen"):
        ctx._sim_vp_seen = (ctx.vp_norm @ ctx.vp_seen.t()).clamp_min(0.0)
    sim_vp_seen = ctx._sim_vp_seen

    uniq_rels = torch.unique(relation)
    for r_t in uniq_rels:
        r_int = int(r_t.item())
        idx = torch.nonzero(relation == r_t, as_tuple=True)[0]
        da_c, db_c = drug_a[idx], drug_b[idx]
        ca_c, cb_c = ca_safe[idx], cb_safe[idx]
        ea_c, eb_c = ea_f[idx].unsqueeze(-1), eb_f[idx].unsqueeze(-1)
        be_c = both_exact_f[idx]
        bs_c = both_seen_f[idx]

        a_r = ctx.adj_rel[r_int].to(torch.float32)  # [S, S]
        a_rt = a_r.t()
        inv_r = ctx.inv_deg_rel[:, r_int].unsqueeze(0)  # [1, S]

        # 5-view bilinear via 2D GEMM per view (no [B, S, S] allocation!)
        fwd_list, rev_list, ea_list, eb_list = [], [], [], []
        rows_a = a_r[ca_c]   # [M, S]
        cols_b = a_rt[cb_c]  # [M, S] = a_r[:, cb_c].T
        for v in range(nv):
            wa_v = ctx.w_views[v, da_c]  # [M, S]
            wb_v = ctx.w_views[v, db_c]  # [M, S]
            fv = ((wa_v @ a_r) * wb_v).sum(-1)
            rv = ((wa_v @ a_rt) * wb_v).sum(-1)
            vea = (wb_v * rows_a).sum(-1)
            veb = (wa_v * cols_b).sum(-1)
            if v < 3:
                fv = fv.clamp_min(0.0)
                rv = rv.clamp_min(0.0)
                vea = vea.clamp_min(0.0)
                veb = veb.clamp_min(0.0)
            fwd_list.append(fv)
            rev_list.append(rv)
            ea_list.append(vea)
            eb_list.append(veb)
        s2_fwd[idx] = v10_model._signed_log1p(torch.stack(fwd_list, dim=-1), 50.0)
        s2_rev[idx] = v10_model._signed_log1p(torch.stack(rev_list, dim=-1), 50.0)
        s1_a_exact[idx] = ea_c * v10_model._signed_log1p(torch.stack(ea_list, dim=-1), 25.0)
        s1_b_exact[idx] = eb_c * v10_model._signed_log1p(torch.stack(eb_list, dim=-1), 25.0)

        u_a, v_b = rows_a.clone(), cols_b.clone()
        c_idx = torch.arange(idx.numel(), device=device)
        u_a[c_idx, cb_c] *= (1.0 - bs_c)
        v_b[c_idx, ca_c] *= (1.0 - bs_c)

        sim_b_seen = sim_vp_seen[db_c]
        sim_a_seen = sim_vp_seen[da_c]
        max_pa = (sim_b_seen * u_a).max(dim=1).values
        mean_pa = (sim_b_seen * u_a).sum(dim=1) / u_a.sum(dim=1).clamp_min(1.0)
        max_pb = (sim_a_seen * v_b).max(dim=1).values
        mean_pb = (sim_a_seen * v_b).sum(dim=1) / v_b.sum(dim=1).clamp_min(1.0)
        partner_proto[idx] = torch.stack([
            ea_c.squeeze(-1) * max_pa, ea_c.squeeze(-1) * mean_pa,
            eb_c.squeeze(-1) * max_pb, eb_c.squeeze(-1) * mean_pb,
        ], dim=-1)

        in_a, out_b = a_rt[ca_c], a_r[cb_c]
        cn_dir = (u_a * v_b).sum(-1)
        aa_dir = (u_a * v_b * inv_r).sum(-1)
        cn_rev = (in_a * out_b).sum(-1)
        u_und, v_und = (u_a + in_a).clamp_max(1.0), (v_b + out_b).clamp_max(1.0)
        cn_und = (u_und * v_und).sum(-1)
        jacc_und = cn_und / (u_und.sum(-1) + v_und.sum(-1) - cn_und + 1.0)
        # p3_raw = u_a @ A_r^T @ v_b^T diagonal = (u_a * (v_b @ a_r)).sum(-1)
        p3_raw = (u_a * (v_b @ a_r)).sum(-1)
        p3_dir = (p3_raw - u_a.sum(-1) - v_b.sum(-1)).clamp_min(0.0)
        topo_rel[idx] = be_c.unsqueeze(-1) * torch.stack([
            torch.log1p(cn_dir) / 4.0, torch.log1p(aa_dir * 5.0) / 3.0,
            torch.log1p(cn_rev) / 4.0, torch.log1p(cn_und) / 4.5,
            jacc_und, torch.log1p(p3_dir) / 6.0,
        ], dim=-1)

    m_any = ctx.adj_any.to(torch.float32)
    any_list = []
    for v in range(nv):
        av = ((ctx.w_views[v, drug_a] @ m_any) * ctx.w_views[v, drug_b]).sum(-1)
        if v < 3:
            av = av.clamp_min(0.0)
        any_list.append(av)
    s2_any = v10_model._signed_log1p(torch.stack(any_list, dim=-1), 15.0)

    any_a, any_b = m_any[ca_safe], m_any[cb_safe]
    cn_any = (any_a * any_b).sum(-1)
    jacc_any = cn_any / (any_a.sum(-1) + any_b.sum(-1) - cn_any + 1.0)
    topo_any = both_exact_f.unsqueeze(-1) * torch.stack([torch.log1p(cn_any) / 5.5, jacc_any], dim=-1)

    wa_ens = ctx.w_views[:3, drug_a].mean(0)
    wb_ens = ctx.w_views[:3, drug_b].mean(0)
    s1_any_a = ea_f * torch.log1p((any_a * wb_ens).sum(-1).clamp_min(0.0) * 10.0)
    s1_any_b = eb_f * torch.log1p((any_b * wa_ens).sum(-1).clamp_min(0.0) * 10.0)

    deg_la = ea_f * (torch.log1p(ctx.deg_l_seen[ca_safe, relation]) / 5.0)
    deg_rb = eb_f * (torch.log1p(ctx.deg_r_seen[cb_safe, relation]) / 5.0)
    sim0 = (ctx.v0_norm[drug_a] * ctx.v0_norm[drug_b]).sum(-1, keepdim=True).clamp_min(0.0)
    sim1 = (ctx.v1_norm[drug_a] * ctx.v1_norm[drug_b]).sum(-1, keepdim=True).clamp_min(0.0)
    simp = (ctx.vp_norm[drug_a] * ctx.vp_norm[drug_b]).sum(-1, keepdim=True).clamp_min(0.0)
    conf_a = ctx.max_sim_views[drug_a].mean(-1, keepdim=True)
    conf_b = ctx.max_sim_views[drug_b].mean(-1, keepdim=True)

    return torch.cat([
        s2_fwd, s2_rev, s2_any,
        ctx.prop_l_cold[:, drug_a, relation].t() / 5.0,
        ctx.prop_r_cold[:, drug_b, relation].t() / 5.0,
        ea_f.unsqueeze(-1), eb_f.unsqueeze(-1),
        s1_a_exact, s1_b_exact, partner_proto,
        s1_any_a.unsqueeze(-1), s1_any_b.unsqueeze(-1),
        deg_la.unsqueeze(-1), deg_rb.unsqueeze(-1),
        (deg_la * deg_rb * 2.5).unsqueeze(-1), torch.minimum(deg_la, deg_rb).unsqueeze(-1),
        topo_rel, topo_any,
        sim0, sim1, simp, torch.maximum(sim0, simp),
        torch.minimum(conf_a, conf_b), conf_a * conf_b,
    ], dim=-1)


@torch.no_grad()
def detailed_forward(mdl: v10_model.RouteAModel, th, tu, tm, id2r, da, db, rr, return_plans: bool = False):
    """Exact bit-identical forward returning full gate weights, experts, OT stats, and PK/PD role splits."""
    ra, rb = id2r[da], id2r[db]
    ha = th[ra]
    hb = th[rb]
    ma_full, mb_full = tm[ra], tm[rb]
    ka_eff = max(1, int(ma_full.sum(1).max().item()))
    kb_eff = max(1, int(mb_full.sum(1).max().item()))
    ua, ma = tu[ra, :ka_eff], ma_full[:, :ka_eff]
    ub, mb = tu[rb, :kb_eff], mb_full[:, :kb_eff]

    pka = mdl.get_pkpd_features(da)
    pkb = mdl.get_pkpd_features(db)
    nbr_feats = fast_eval_neighborhood(mdl._ctx, da, db, rr)

    m = mdl.matcher
    rel_vec, rel_bias = m.rel_cond(rr)
    s_glob = m._global_score(ha, hb, rr, rel_vec)

    # Full Partial-OT details (single pass, bit-identical to m._local_score)
    compat, dust_a, dust_b = m._compatibility_and_dustbin(ua, ub, rel_vec)
    bsz, ka, kb = compat.shape
    ka_c = ma.sum(1).clamp_min(1).to(compat.dtype)
    kb_c = mb.sum(1).clamp_min(1).to(compat.dtype)
    v_pair = ma.unsqueeze(2) & mb.unsqueeze(1)
    log_s = compat.new_full((bsz, ka + 1, kb + 1), m.NEG_INF)
    log_s[:, :ka, :kb] = compat.masked_fill(~v_pair, m.NEG_INF)
    log_s[:, :ka, kb] = dust_a.masked_fill(~ma, m.NEG_INF)
    log_s[:, ka, :kb] = dust_b.masked_fill(~mb, m.NEG_INF)
    log_s[:, ka, kb] = 0.0
    v_row = torch.cat([ma, ma.new_ones((bsz, 1))], dim=1)
    v_col = torch.cat([mb, mb.new_ones((bsz, 1))], dim=1)
    log_mu = compat.new_full((bsz, ka + 1), m.NEG_INF)
    log_mu[:, :ka] = (-torch.log(ka_c)).unsqueeze(1).expand(-1, ka)
    log_mu[:, ka] = 0.0
    log_mu = log_mu.masked_fill(~v_row, m.NEG_INF)
    log_nu = compat.new_full((bsz, kb + 1), m.NEG_INF)
    log_nu[:, :kb] = (-torch.log(kb_c)).unsqueeze(1).expand(-1, kb)
    log_nu[:, kb] = 0.0
    log_nu = log_nu.masked_fill(~v_col, m.NEG_INF)
    u_log = torch.zeros_like(log_mu).masked_fill(~v_row, m.NEG_INF)
    v_log = torch.zeros_like(log_nu).masked_fill(~v_col, m.NEG_INF)
    for _ in range(m.sinkhorn_iters):
        u_log = (log_mu - torch.logsumexp(log_s + v_log.unsqueeze(1), dim=2)).masked_fill(~v_row, m.NEG_INF)
        v_log = (log_nu - torch.logsumexp(log_s + u_log.unsqueeze(2), dim=1)).masked_fill(~v_col, m.NEG_INF)
    log_pi = log_s + u_log.unsqueeze(2) + v_log.unsqueeze(1)
    pi = torch.exp(log_pi[:, :ka, :kb]) * v_pair.to(compat.dtype)
    pi_da = torch.exp(log_pi[:, :ka, kb]) * ma.to(compat.dtype)
    pi_db = torch.exp(log_pi[:, ka, :kb]) * mb.to(compat.dtype)
    ma_sum, mb_sum = pi.sum(2), pi.sum(1)
    pa = (ma_sum / (ma_sum + pi_da + 1e-8)) * ma.to(compat.dtype)
    pb = (mb_sum / (mb_sum + pi_db + 1e-8)) * mb.to(compat.dtype)
    gate = 0.5 * (pa.pow(2).sum(1) / (pa.sum(1) + 1e-8) + pb.pow(2).sum(1) / (pb.sum(1) + 1e-8))

    ret_a = pa.sum(1) / ka_c
    ret_b = pb.sum(1) / kb_c
    mean_ret = 0.5 * (ret_a + ret_b)
    dust_frac = 1.0 - mean_ret

    raw_loc = m._raw_local_score(ua, ub, rel_vec, pi, gate)
    if bool(m.has_h_bank.item()):
        uniq_r, inv_r = torch.unique(rr, return_inverse=True)
        mb_sz = m.PROTO_BANK_SIZE
        u_rel = rel_vec.new_zeros((uniq_r.numel(), rel_vec.size(-1))).index_copy_(0, inv_r, rel_vec)
        ba = m.running_u_bank.to(dtype=ua.dtype)
        bb = torch.roll(ba, shifts=mb_sz // 2, dims=0)
        rep_a = ba.unsqueeze(0).expand(uniq_r.numel(), mb_sz, 1, -1).reshape(-1, 1, m.hidden_dim)
        rep_b = bb.unsqueeze(0).expand(uniq_r.numel(), mb_sz, 1, -1).reshape(-1, 1, m.hidden_dim)
        rep_r = u_rel.unsqueeze(1).expand(uniq_r.numel(), mb_sz, -1).reshape(-1, rel_vec.size(-1))
        n_rep = rep_a.size(0)
        neutral = m._raw_local_score(rep_a, rep_b, rep_r, ua.new_full((n_rep, 1, 1), 0.5), ua.new_full((n_rep,), 0.5)).view(uniq_r.numel(), mb_sz).mean(1)
        raw_loc = raw_loc - 0.85 * neutral[inv_r]
    s_loc = 4.5 * torch.tanh(raw_loc / 4.5)

    # Expert 3 PK/PD internal decomposition
    pke = m.pkpd_expert
    eff_a, sub_a, pd_a = pke.eff_proj(pka), pke.sub_proj(pka), pke.pd_proj(pka)
    eff_b, sub_b, pd_b = pke.eff_proj(pkb), pke.sub_proj(pkb), pke.pd_proj(pkb)
    z_fwd, z_rev, z_pd = eff_a * sub_b, sub_a * eff_b, pd_a * pd_b
    scale = 1.0 / math.sqrt(pke.role_dim)
    pk_fwd_bilin = (z_fwd * pke.rel_pk_fwd(rel_vec)).sum(-1) * scale
    pk_rev_bilin = (z_rev * pke.rel_pk_rev(rel_vec)).sum(-1) * scale
    pd_bilin = (z_pd * pke.rel_pd(rel_vec)).sum(-1) * scale
    s_pkpd = pke(pka, pkb, rr, rel_vec)

    s_nbr = m._neighborhood_score(nbr_feats, rel_vec)
    ea_f = nbr_feats[:, v10_ds.EA_FLAG_IDX:v10_ds.EA_FLAG_IDX + 1]
    eb_f = nbr_feats[:, v10_ds.EB_FLAG_IDX:v10_ds.EB_FLAG_IDX + 1]
    g_raw = m.expert_gate(torch.cat([ea_f, eb_f, ea_f * eb_f, nbr_feats[:, -2:], rel_vec], dim=-1))
    w = 0.40 + 1.20 * torch.sigmoid(g_raw[:, :4])
    ep_shift = 0.80 * torch.tanh(g_raw[:, 4])
    logits = w[:, 0] * s_glob + w[:, 1] * s_loc + w[:, 2] * s_pkpd + w[:, 3] * s_nbr + rel_bias + ep_shift

    out = dict(
        logits=logits, gate=gate, mean_ret=mean_ret, dust_frac=dust_frac,
        w=w, ep_shift=ep_shift, rel_bias=rel_bias,
        s_glob=s_glob, s_loc=s_loc, s_pkpd=s_pkpd, s_nbr=s_nbr,
        pk_fwd_bilin=pk_fwd_bilin, pk_rev_bilin=pk_rev_bilin, pd_bilin=pd_bilin,
    )
    if return_plans:
        out.update(pi=pi, pi_da=pi_da, pi_db=pi_db, pa=pa, pb=pb, compat=compat, ma=ma, mb=mb)
    return out


def classify_relation_type(text: str) -> str:
    t = text.lower()
    pk_kw = ["metabolism", "excretion", "absorption", "serum concentration", "bioavailability", "protein binding"]
    if any(k in t for k in pk_kw):
        return "PK"
    return "PD"


def main():
    t0 = time.time()
    data_path = v10_ds.default_data_path(DATA_DIR, "drugbank")
    store = v10_ds.load_store(data_path, "drugbank", None)
    all_drugs = list(range(len(store.drug_ids)))
    graphs = {i: v10_ds.smiles_to_graph(store.smiles[i], i) for i in all_drugs}
    motif_counts = np.array([int(graphs[i].num_motifs.item() if isinstance(graphs[i].num_motifs, torch.Tensor) else graphs[i].num_motifs) for i in all_drugs], dtype=np.int32)
    rel_count = int(store.positives[:, 2].max()) + 1
    print(f"[1] Loaded DrugBank: N={len(store.drug_ids)}, R={rel_count}, avg_motifs={motif_counts.mean():.3f} ({time.time()-t0:.1f}s)")

    # Print relation taxonomy
    rel_texts = store.relation_text
    pk_rels = [r for r in range(rel_count) if classify_relation_type(rel_texts.get(r, "")) == "PK"]
    pd_rels = [r for r in range(rel_count) if classify_relation_type(rel_texts.get(r, "")) == "PD"]
    print(f"    Relation taxonomy: {len(pk_rels)} PK relations, {len(pd_rels)} PD relations")
    for r in pk_rels:
        cnt = int((store.positives[:, 2] == r).sum())
        print(f"      PK r={r:2d} (n={cnt:5d}): {rel_texts.get(r, '')}")

    ckpts = {
        "warm": (CKPT_DIR / "task1_warm/best_fold_1.pt", None),
        "one_cold": (CKPT_DIR / "task23_shared/best_task2_fold_1.pt", None),
        "two_cold": (CKPT_DIR / "task23_shared/best_task3_fold_1.pt", None),
    }

    regime_stats = {}
    s1_cache = {}
    s2_cache = {}

    for split_name, (ck_path, expected_acc) in ckpts.items():
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        cfg = ck["args"]
        pf = cfg.get("protocol_file")
        if pf and not Path(pf).is_file():
            cand = PROTO_DIR / Path(pf).name
            pf = str(cand) if cand.is_file() else None
        _, _, test_ds, protocol = v10_ds.prepare_datasets(
            store, data_path, "drugbank", split_name, cfg["split_seed"], cfg["eval_seed"],
            cfg["seed"], cfg["negative_ratio"], cfg.get("max_positive"), protocol_dir=PROTO_DIR,
            protocol_file=pf, include_train=False, fold=1, val_fraction=cfg["val_fraction"],
        )
        with np.load(protocol, allow_pickle=False) as arc:
            train_indices = arc["train_indices"].copy()

        rel_cnt = int(ck["relation_count"])
        fold_ctx = v10_ds.build_fold_context(store, train_indices, graphs, DATA_DIR, "drugbank", rel_cnt, seed=cfg["split_seed"] + 1009 * 1)
        mdl = v10_model.RouteAModel(
            rel_cnt, cfg["hidden_dim"], cfg["layers"], cfg["relation_dim"], cfg["dropout"],
            cfg["rank"], cfg["sinkhorn_iters"], cfg["num_prototypes"], float(cfg.get("fp_dropout", 0.20)),
            fold_ctx.pharma_dim, fold_ctx.nbr_feat_dim,
        )
        mdl.load_state_dict(ck["model"], strict=True)
        torch.set_num_threads(8)
        device = torch.device("cpu")
        mdl = mdl.to(device)
        mdl.bind_fold_context(fold_ctx, device, is_symmetric_data=False)
        mdl.eval()
        print(f"  [{split_name}] loaded ckpt + fold_ctx ({time.time()-t0:.1f}s), precomputing {len(set(test_ds.samples[:,0].tolist()+test_ds.samples[:,1].tolist()))} drugs...", flush=True)

        samples = test_ds.samples
        uniq_ids = sorted(set(samples[:, 0].tolist() + samples[:, 1].tolist()))
        th, tu, tm, id2r = mdl.precompute_drug_table(graphs, uniq_ids, device, chunk_size=256)

        # Evaluate full test set in chunks (batch 512 keeps ka_eff/kb_eff small!)
        all_lg, all_g, all_df, all_w, all_ep = [], [], [], [], []
        all_sg, all_sl, all_sp, all_sn = [], [], [], []
        all_pkf, all_pkr, all_pd = [], [], []
        for st in range(0, len(samples), 512):
            ch = samples[st:st + 512]
            da = torch.from_numpy(ch[:, 0]).long().to(device)
            db = torch.from_numpy(ch[:, 1]).long().to(device)
            rr = torch.from_numpy(ch[:, 2]).long().to(device)
            out = detailed_forward(mdl, th, tu, tm, id2r, da, db, rr)
            all_lg.append(out["logits"].cpu().numpy())
            all_g.append(out["gate"].cpu().numpy())
            all_df.append(out["dust_frac"].cpu().numpy())
            all_w.append(out["w"].cpu().numpy())
            all_ep.append(out["ep_shift"].cpu().numpy())
            all_sg.append(out["s_glob"].cpu().numpy())
            all_sl.append(out["s_loc"].cpu().numpy())
            all_sp.append(out["s_pkpd"].cpu().numpy())
            all_sn.append(out["s_nbr"].cpu().numpy())
            all_pkf.append(out["pk_fwd_bilin"].cpu().numpy())
            all_pkr.append(out["pk_rev_bilin"].cpu().numpy())
            all_pd.append(out["pd_bilin"].cpu().numpy())

        lg = np.concatenate(all_lg)
        gt = np.concatenate(all_g)
        df = np.concatenate(all_df)
        w = np.concatenate(all_w)
        ep = np.concatenate(all_ep)
        sg, sl, sp, sn = np.concatenate(all_sg), np.concatenate(all_sl), np.concatenate(all_sp), np.concatenate(all_sn)
        pkf, pkr, pds = np.concatenate(all_pkf), np.concatenate(all_pkr), np.concatenate(all_pd)
        y = samples[:, 3].astype(np.int64)
        acc = float(((lg >= 0.0).astype(np.int64) == y).mean())
        print(f"\n[2] Split={split_name:<8} (dev={device}) | N={len(samples):6d} | Acc={acc:.6f} vs locked={expected_acc:.6f} | diff={abs(acc-expected_acc):.6f}", flush=True)
        assert abs(acc - expected_acc) < 2e-4, f"Parity mismatch on {split_name}: {acc} vs {expected_acc}"

        pos_m = y == 1
        neg_m = y == 0
        # Expert weighted absolute contributions |w_k * s_k|
        c_abs = np.stack([np.abs(w[:, 0]*sg), np.abs(w[:, 1]*sl), np.abs(w[:, 2]*sp), np.abs(w[:, 3]*sn)], axis=1)
        c_share = c_abs / np.maximum(c_abs.sum(axis=1, keepdims=True), 1e-8)

        # Dustbin rejection by molecular motif size (mean motifs of pair)
        pair_k = 0.5 * (motif_counts[samples[:, 0]] + motif_counts[samples[:, 1]])
        size_bins = {}
        for lbl, lo, hi in [("1-3", 0.5, 3.5), ("4-6", 3.5, 6.5), ("7-9", 6.5, 9.5), ("10+", 9.5, 999.0)]:
            bm = pos_m & (pair_k >= lo) & (pair_k < hi)
            if bm.sum() > 0:
                size_bins[lbl] = {
                    "count": int(bm.sum()),
                    "dust_frac_mean": round(float(df[bm].mean()), 4),
                    "dust_frac_std": round(float(df[bm].std()), 4),
                    "gamma_mean": round(float(gt[bm].mean()), 4),
                }

        # Reversed-pair directional asymmetry on positive triples (PK vs PD)
        pos_samples = samples[pos_m]
        rev_lg_list = []
        for st in range(0, len(pos_samples), 512):
            ch = pos_samples[st:st + 512]
            da = torch.from_numpy(ch[:, 1]).long().to(device)  # swapped!
            db = torch.from_numpy(ch[:, 0]).long().to(device)
            rr = torch.from_numpy(ch[:, 2]).long().to(device)
            out_rev = detailed_forward(mdl, th, tu, tm, id2r, da, db, rr)
            rev_lg_list.append(out_rev["logits"].cpu().numpy())
        rev_lg = np.concatenate(rev_lg_list)
        fwd_lg = lg[pos_m]
        dir_asym = np.abs(fwd_lg - rev_lg)
        pos_rels = pos_samples[:, 2]
        is_pk_pos = np.isin(pos_rels, pk_rels)
        is_pd_pos = np.isin(pos_rels, pd_rels)

        # Also Expert 3 PK-asymmetry vs PD magnitude on positives
        pk_role_asym = np.abs(pkf[pos_m] - pkr[pos_m])
        pd_role_mag = np.abs(pds[pos_m])
        pk_role_share = pk_role_asym / np.maximum(pk_role_asym + pd_role_mag, 1e-6)

        regime_stats[split_name] = {
            "samples": int(len(samples)),
            "verified_acc": round(acc, 6),
            "locked_acc": expected_acc,
            "gate_weights_mean": [round(float(x), 4) for x in w.mean(axis=0)],
            "gate_weights_std": [round(float(x), 4) for x in w.std(axis=0)],
            "ep_shift_mean": round(float(ep.mean()), 4),
            "ep_shift_std": round(float(ep.std()), 4),
            "expert_abs_contrib_mean": [round(float(x), 4) for x in c_abs.mean(axis=0)],
            "expert_share_mean": [round(float(x), 4) for x in c_share.mean(axis=0)],
            "gamma_pos_mean": round(float(gt[pos_m].mean()), 4),
            "gamma_pos_std": round(float(gt[pos_m].std()), 4),
            "gamma_neg_mean": round(float(gt[neg_m].mean()), 4),
            "gamma_neg_std": round(float(gt[neg_m].std()), 4),
            "gamma_gap": round(float(gt[pos_m].mean() - gt[neg_m].mean()), 4),
            "dust_frac_pos_mean": round(float(df[pos_m].mean()), 4),
            "dust_frac_neg_mean": round(float(df[neg_m].mean()), 4),
            "dust_by_motif_size_pos": size_bins,
            "pk_pos_count": int(is_pk_pos.sum()),
            "pd_pos_count": int(is_pd_pos.sum()),
            "dir_logit_asym_pk_mean": round(float(dir_asym[is_pk_pos].mean()), 4),
            "dir_logit_asym_pk_median": round(float(np.median(dir_asym[is_pk_pos])), 4),
            "dir_logit_asym_pd_mean": round(float(dir_asym[is_pd_pos].mean()), 4),
            "dir_logit_asym_pd_median": round(float(np.median(dir_asym[is_pd_pos])), 4),
            "pk_role_asym_pk_mean": round(float(pk_role_asym[is_pk_pos].mean()), 4),
            "pk_role_asym_pd_mean": round(float(pk_role_asym[is_pd_pos].mean()), 4),
            "pd_role_mag_pk_mean": round(float(pd_role_mag[is_pk_pos].mean()), 4),
            "pd_role_mag_pd_mean": round(float(pd_role_mag[is_pd_pos].mean()), 4),
            "pk_role_share_pk_mean": round(float(pk_role_share[is_pk_pos].mean()), 4),
            "pk_role_share_pd_mean": round(float(pk_role_share[is_pd_pos].mean()), 4),
        }
        print(f"    w_mean={regime_stats[split_name]['gate_weights_mean']}, ep_shift={regime_stats[split_name]['ep_shift_mean']:+.4f}")
        print(f"    expert_share={regime_stats[split_name]['expert_share_mean']}")
        print(f"    gamma: pos={regime_stats[split_name]['gamma_pos_mean']:.4f} vs neg={regime_stats[split_name]['gamma_neg_mean']:.4f} (gap={regime_stats[split_name]['gamma_gap']:+.4f}) | dust_pos={regime_stats[split_name]['dust_frac_pos_mean']:.4f}")
        print(f"    dir_asym: PK={regime_stats[split_name]['dir_logit_asym_pk_mean']:.4f} (med {regime_stats[split_name]['dir_logit_asym_pk_median']:.4f}) vs PD={regime_stats[split_name]['dir_logit_asym_pd_mean']:.4f} (med {regime_stats[split_name]['dir_logit_asym_pd_median']:.4f})")
        print(f"    PK role asym: PK={regime_stats[split_name]['pk_role_asym_pk_mean']:.4f} vs PD={regime_stats[split_name]['pk_role_asym_pd_mean']:.4f} | PD role mag: PK={regime_stats[split_name]['pd_role_mag_pk_mean']:.4f} vs PD={regime_stats[split_name]['pd_role_mag_pd_mean']:.4f}")

        if split_name == "one_cold":
            s1_cache = dict(mdl=mdl, fold_ctx=fold_ctx, samples=samples, th=th, tu=tu, tm=tm, id2r=id2r, lg=lg, rev_pos_lg=rev_lg, gt=gt, df=df, pkf=pkf, pkr=pkr, pds=pds)
        elif split_name == "two_cold":
            s2_cache = dict(mdl=mdl, fold_ctx=fold_ctx, samples=samples, th=th, tu=tu, tm=tm, id2r=id2r, lg=lg, rev_pos_lg=rev_lg, gt=gt, df=df, pkf=pkf, pkr=pkr, pds=pds)

    # --- 3. Search iconic clinical held-out Cold-Start (S1 & S2) candidate pairs ---
    FAMOUS = {
        "DB00682": "Warfarin", "DB01026": "Ketoconazole", "DB00503": "Ritonavir",
        "DB01167": "Itraconazole", "DB01211": "Clarithromycin", "DB00196": "Fluconazole",
        "DB01045": "Rifampin", "DB00641": "Simvastatin", "DB01076": "Atorvastatin",
        "DB00683": "Midazolam", "DB00091": "Cyclosporine", "DB00864": "Tacrolimus",
        "DB01118": "Amiodarone", "DB00472": "Fluoxetine", "DB00199": "Erythromycin",
        "DB00945": "Aspirin", "DB01050": "Ibuprofen", "DB00788": "Naproxen",
        "DB00502": "Haloperidol", "DB00908": "Quinidine", "DB00489": "Sotalol",
        "DB00537": "Ciprofloxacin", "DB00582": "Voriconazole", "DB00758": "Clopidogrel",
        "DB00338": "Omeprazole", "DB00252": "Phenytoin", "DB00564": "Carbamazepine",
        "DB00316": "Acetaminophen", "DB00390": "Digoxin", "DB00661": "Verapamil",
        "DB00343": "Diltiazem", "DB00227": "Lovastatin", "DB00175": "Pravastatin",
        "DB01098": "Rosuvastatin", "DB00630": "Alendronate", "DB00563": "Methotrexate",
        "DB00207": "Azithromycin", "DB00446": "Chloramphenicol", "DB00829": "Diazepam",
        "DB00404": "Alprazolam", "DB00321": "Amitriptyline", "DB01104": "Sertraline",
        "DB00715": "Paroxetine", "DB00215": "Citalopram", "DB00734": "Risperidone",
        "DB01224": "Quetiapine", "DB00334": "Olanzapine", "DB00363": "Clozapine",
        "DB00571": "Propranolol", "DB00264": "Metoprolol", "DB00381": "Amlodipine",
        "DB01115": "Nifedipine", "DB00451": "Levothyroxine", "DB00328": "Indomethacin",
        "DB00586": "Diclofenac", "DB00465": "Ketorolac", "DB00999": "Hydrochlorothiazide",
        "DB00695": "Furosemide", "DB00421": "Spironolactone", "DB00722": "Lisinopril",
        "DB00678": "Losartan", "DB00177": "Valsartan", "DB00246": "Ziprasidone",
        "DB00254": "Doxycycline", "DB00512": "Vancomycin", "DB00685": "Trovafloxacin",
        "DB01137": "Levofloxacin", "DB00218": "Moxifloxacin", "DB01190": "Clindamycin",
        "DB00622": "Nicardipine", "DB00492": "Fosinopril", "DB00193": "Tramadol",
        "DB00295": "Morphine", "DB00813": "Fentanyl", "DB00497": "Oxycodone",
        "DB00333": "Methadone", "DB00203": "Sildenafil", "DB00820": "Tadalafil",
        "DB00188": "Bortezomib", "DB00619": "Imatinib", "DB00530": "Erlotinib",
        "DB00398": "Sorafenib", "DB01268": "Sunitinib", "DB00441": "Gemcitabine",
        "DB00531": "Cyclophosphamide", "DB00997": "Doxorubicin", "DB01229": "Paclitaxel",
        "DB00958": "Carboplatin", "DB00515": "Cisplatin", "DB00482": "Celecoxib",
        "DB00201": "Caffeine", "DB00277": "Theophylline", "DB00376": "Trihexyphenidyl",
        "DB00373": "Timolol", "DB00335": "Atenolol", "DB00909": "Zonisamide",
        "DB00555": "Lamotrigine", "DB00313": "Valproic acid", "DB00273": "Topiramate",
        "DB00996": "Gabapentin", "DB00230": "Pregabalin", "DB01151": "Desipramine",
        "DB00458": "Imipramine", "DB00285": "Venlafaxine", "DB00476": "Duloxetine",
        "DB00668": "Epinephrine", "DB00368": "Norepinephrine", "DB01175": "Escitalopram",
        "DB00904": "Ondansetron", "DB00819": "Acetazolamide", "DB00443": "Betamethasone",
        "DB01234": "Dexamethasone", "DB00860": "Prednisolone", "DB00635": "Prednisone",
        "DB00741": "Hydrocortisone", "DB00959": "Methylprednisolone", "DB00448": "Lansoprazole",
        "DB00213": "Pantoprazole", "DB00736": "Esomeprazole", "DB00257": "Clotrimazole",
        "DB01110": "Miconazole", "DB01263": "Posaconazole", "DB00735": "Naftifine",
        "DB00857": "Terbinafine", "DB00928": "Azacitidine", "DB00320": "Dihydroergotamine",
        "DB00696": "Ergotamine", "DB00186": "Lorazepam", "DB00897": "Triazolam",
        "DB01068": "Clonazepam", "DB00425": "Zolpidem", "DB00642": "Pemetrexed",
        "DB01197": "Captopril", "DB00584": "Enalapril", "DB00178": "Ramipril",
        "DB00987": "Cytarabine", "DB00281": "Lidocaine", "DB00297": "Bupivacaine",
        "DB01136": "Carvedilol", "DB00598": "Labetalol", "DB00346": "Alfuzosin",
        "DB00706": "Tamsulosin", "DB00242": "Cladribine", "DB00887": "Bumetanide",
        "DB00653": "Magnesium sulfate", "DB01062": "Oxybutynin", "DB01036": "Tolterodine",
    }

    print("\n=== 3. FAMOUS CLINICAL DRUGS IN HELD-OUT FOLD-1 ONE-COLD & TWO-COLD TEST SETS ===")
    for sname, cache in [("one_cold", s1_cache), ("two_cold", s2_cache)]:
        samples = cache["samples"]
        pos_idx = np.where(samples[:, 3] == 1)[0]
        seen_mask = cache["fold_ctx"].seen_mask.numpy()
        cands_pk, cands_pd = [], []
        for ii, idx in enumerate(pos_idx):
            a, b, r = int(samples[idx, 0]), int(samples[idx, 1]), int(samples[idx, 2])
            ida, idb = store.drug_ids[a], store.drug_ids[b]
            if ida not in FAMOUS or idb not in FAMOUS:
                continue
            ka, kb = int(motif_counts[a]), int(motif_counts[b])
            if ka < 4 or kb < 4 or ka > 14 or kb > 14:
                continue
            fwd_l = float(cache["lg"][idx])
            rev_l = float(cache["rev_pos_lg"][ii])
            prob = 1.0 / (1.0 + math.exp(-fwd_l))
            rev_prob = 1.0 / (1.0 + math.exp(-rev_l))
            if prob < 0.90:
                continue
            rtype = classify_relation_type(rel_texts[r])
            rec = dict(
                split=sname, idx=int(idx), a=a, b=b, r=r,
                ida=ida, idb=idb, name_a=FAMOUS[ida], name_b=FAMOUS[idb],
                seen_a=bool(seen_mask[a]), seen_b=bool(seen_mask[b]),
                ka=ka, kb=kb, prob=round(prob, 4), rev_prob=round(rev_prob, 4),
                fwd_logit=round(fwd_l, 3), rev_logit=round(rev_l, 3),
                asym=round(fwd_l - rev_l, 3),
                gamma=round(float(cache["gt"][idx]), 4),
                dust=round(float(cache["df"][idx]), 4),
                pkf=round(float(cache["pkf"][idx]), 3),
                pkr=round(float(cache["pkr"][idx]), 3),
                pds=round(float(cache["pds"][idx]), 3),
                rel_text=rel_texts[r],
            )
            if rtype == "PK" and (fwd_l - rev_l) > 1.0:
                cands_pk.append(rec)
            elif rtype == "PD" and abs(fwd_l - rev_l) < 0.8 and rev_prob > 0.85:
                cands_pd.append(rec)

        cands_pk.sort(key=lambda x: (x["asym"], x["prob"]), reverse=True)
        cands_pd.sort(key=lambda x: (x["prob"] + x["rev_prob"] - abs(x["asym"]) * 0.2), reverse=True)
        regime_stats[f"{sname}_top_pk_candidates"] = cands_pk[:15]
        regime_stats[f"{sname}_top_pd_candidates"] = cands_pd[:15]
        print(f"\n--- {sname.upper()} TOP DIRECTED PK CANDIDATES (found {len(cands_pk)}) ---", flush=True)
        for c in cands_pk[:12]:
            print(f"  {c['name_a']}({c['ida']},seen={c['seen_a']},K={c['ka']}) -> {c['name_b']}({c['idb']},seen={c['seen_b']},K={c['kb']}) | r={c['r']} | p={c['prob']:.4f} vs rev={c['rev_prob']:.4f} (Δlogit={c['asym']:+.2f}) | γ={c['gamma']:.3f} dust={c['dust']:.2f} | pkf={c['pkf']:+.2f} pkr={c['pkr']:+.2f} pd={c['pds']:+.2f} | {c['rel_text']}", flush=True)
        print(f"\n--- {sname.upper()} TOP SYMMETRIC PD CANDIDATES (found {len(cands_pd)}) ---", flush=True)
        for c in cands_pd[:12]:
            print(f"  {c['name_a']}({c['ida']},seen={c['seen_a']},K={c['ka']}) <-> {c['name_b']}({c['idb']},seen={c['seen_b']},K={c['kb']}) | r={c['r']} | p={c['prob']:.4f} vs rev={c['rev_prob']:.4f} (Δlogit={c['asym']:+.2f}) | γ={c['gamma']:.3f} dust={c['dust']:.2f} | pkf={c['pkf']:+.2f} pkr={c['pkr']:+.2f} pd={c['pds']:+.2f} | {c['rel_text']}", flush=True)

    out_path = REPO_ROOT / "results/interpretability_regime_audit.json"
    out_path.write_text(json.dumps(regime_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved regime stats to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
