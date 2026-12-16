"""Dataset loader and variant specification registry for PharMOT-DDI ablation studies."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import (
    BRICS, Descriptors, EState, MACCSkeys, QED,
    rdFingerprintGenerator, rdMolDescriptors, rdPartialCharges,
)
from scipy import sparse
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


@dataclass(frozen=True)
class AblationSpec:
    code: str
    slug: str
    table_group: str
    paper_name: str
    zh_desc: str
    use_elec_3d: bool = True
    use_multiscale_fps: bool = True
    use_pkpd_oof: bool = True
    use_kr_loo_nbr: bool = True
    use_rel_prior: bool = True
    use_gli_gnn: bool = True
    ot_mode: str = 'partial_dustbin'
    pkpd_mode: str = 'role_cross'
    use_gate_and_calib: bool = True

    @property
    def feature_schema(self) -> str:
        return f'v10_ablation_{self.slug}_v1'


ABLATION_SPECS: Tuple[AblationSpec, ...] = (
    AblationSpec('F0', 'F0_base_2d_only', 'table1_features', 'Base-2D-Only',
                 'Base 2D molecular graph lower bound: retains 168d/14d graph and relation IDs only',
                 use_elec_3d=False, use_multiscale_fps=False, use_pkpd_oof=False,
                 use_kr_loo_nbr=False, use_rel_prior=False),
    AblationSpec('F1', 'F1_wo_elec_3d_proxy', 'table1_features', 'w/o Elec & 3D-Proxy',
                 'Removes 10d atomic electronic/solvation proxies, 4d bond features, and 20d global ADME descriptors', use_elec_3d=False),
    AblationSpec('F2', 'F2_wo_pkpd_oof_smiles_only', 'table1_features', 'w/o PK/PD & OOF Bridge (SMILES-Only)',
                 'Removes 193d single-drug mediators, seen-drug SVD, 5-fold ridge OOF bridge, distillation, and Expert 3 (SMILES-only)', use_pkpd_oof=False),
    AblationSpec('F3', 'F3_wo_5view_kr_loo_nbr', 'table1_features', 'w/o 5-View KR-LOO Nbr',
                 'Removes 61d five-view KR-LOO/partner-prototype neighborhood channel and gate context inputs', use_kr_loo_nbr=False),
    AblationSpec('F4', 'F4_wo_spectral_rel_prior', 'table1_features', 'w/o Spectral Rel-Prior',
                 'Removes 32d fold-specific spectral relation prior', use_rel_prior=False),
    AblationSpec('M1', 'M1_standard_gine_wo_gli', 'table2_mechanisms', 'Standard-GINE (w/o GLI)',
                 'Replaces 3-layer bidirectional GLI-GINE encoder with standard local GINEConv', use_gli_gnn=False),
    AblationSpec('M2', 'M2_cross_attn_wo_dustbin_ot', 'table2_mechanisms', 'Cross-Attn (w/o Dustbin Partial-OT)',
                 'Replaces BRICS dustbin partial optimal transport with bidirectional dense softmax cross-attention', ot_mode='cross_attn'),
    AblationSpec('M3', 'M3_concat_mlp_replace_pkpd', 'table2_mechanisms', 'Concat-MLP (replace PK/PD-Role)',
                 'Retains identical 193d mediator inputs while replacing directed PK/PD role-crossing with a concatenation MLP', pkpd_mode='concat_mlp'),
    AblationSpec('M4', 'M4_equal_sum_wo_gate_calib', 'table2_mechanisms', 'Equal-Sum (w/o Gate & Bank-Calib)',
                 'Disables context-aware soft gating, 16-drug EMA calibration banks, and paired 40/30/30 endpoint masking (equal-weight sum)', use_gate_and_calib=False),
)

ABLATION_ORDER: Tuple[str, ...] = tuple(s.code for s in ABLATION_SPECS)
_SPEC_LOOKUP = {k: s for s in ABLATION_SPECS for k in (s.code.upper(), s.slug.upper())}


def get_ablation_spec(name: str) -> AblationSpec:
    key = str(name or '').strip().upper()
    if key not in _SPEC_LOOKUP:
        raise ValueError(f'Unknown ablation code "{name}"; expected one of: {", ".join(ABLATION_ORDER)}')
    return _SPEC_LOOKUP[key]


@dataclass
class TripleStore:
    drug_ids: List[str]
    smiles: List[str]
    positives: np.ndarray
    pair_relations: Dict[Tuple[int, int], set]
    relation_text: Dict[int, str]


@dataclass
class FoldKnowledgeContext:
    ablation_slug: str
    pharma_dim: int
    nbr_feat_dim: int
    knowledge_source: str
    active_analog_views: Tuple[int, ...]
    seen_mask: torch.Tensor
    seen_col: torch.Tensor
    seen_ids: torch.Tensor
    drug_pharma_eval: torch.Tensor
    drug_pharma_oof: torch.Tensor
    drug_pharma_true: torch.Tensor
    has_true_pharma_seen: torch.Tensor
    w_views: torch.Tensor
    max_sim_views: torch.Tensor
    v0_norm: torch.Tensor
    v1_norm: torch.Tensor
    v_pharma_norm: torch.Tensor
    adj_rel: torch.Tensor
    adj_any: torch.Tensor
    deg_l_seen: torch.Tensor
    deg_r_seen: torch.Tensor
    inv_deg_rel: torch.Tensor
    prop_l_cold: torch.Tensor
    prop_r_cold: torch.Tensor


DRUGBANK_KNOWLEDGE_FILE = 'drugbank_knowledge_v1.npz'
NUM_ANALOG_VIEWS = 5
EA_FLAG_IDX = 25
EB_FLAG_IDX = 26
NBR_FEAT_DIM = 61
PHARMA_LATENT_DIM = 192
REL_PRIOR_DIM = 32

ATOM_CATEGORIES = (
    tuple(range(1, 119)), tuple(range(7)), tuple(range(-3, 4)), tuple(range(5)),
    ('UNSPECIFIED', 'S', 'SP', 'SP2', 'SP3', 'SP3D', 'SP3D2'),
    ('R', 'S', 'UNSPECIFIED'), tuple(range(7)), tuple(range(3)),
)
BOND_CATEGORIES = (
    ('SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'),
    ('STEREONONE', 'STEREOANY', 'STEREOZ', 'STEREOE', 'STEREOCIS', 'STEREOTRANS'),
)

BASE_NODE_DIM = sum(len(v) + 1 for v in ATOM_CATEGORIES) + 3
ELEC_NODE_DIM = 10
NODE_DIM = BASE_NODE_DIM + ELEC_NODE_DIM

BASE_EDGE_DIM = sum(len(v) + 1 for v in BOND_CATEGORIES) + 2
ELEC_EDGE_DIM = 4
EDGE_DIM = BASE_EDGE_DIM + ELEC_EDGE_DIM

GLOBAL_DESC_DIM = 20
FP_DIM = 1024
VIEW0_DIM = 2048

_ECFP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=True)
_FCFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=512, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
)
_VIEW0_ECFP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
_VIEW0_FCFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=1024, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
)
_AP_GEN = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
_TT_GEN = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024)


def _one_hot(val, choices):
    return [float(val == c) for c in choices] + [float(val not in choices)]


def _base_atom_features(atom: Chem.Atom) -> List[float]:
    stereo = atom.GetProp('_CIPCode') if atom.HasProp('_CIPCode') else (
        'UNSPECIFIED' if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED else 'OTHER'
    )
    vals = (
        atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(), atom.GetTotalNumHs(),
        str(atom.GetHybridization()), stereo, atom.GetTotalValence(), atom.GetNumRadicalElectrons(),
    )
    out: List[float] = []
    for v, ch in zip(vals, ATOM_CATEGORIES):
        out += _one_hot(v, ch)
    out += [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() * 0.01]
    return out


def _base_bond_features(bond: Chem.Bond) -> List[float]:
    return (
        _one_hot(str(bond.GetBondType()), BOND_CATEGORIES[0])
        + _one_hot(str(bond.GetStereo()), BOND_CATEGORIES[1])
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    )


def _clamp_finite(val: float, lo: float, hi: float, scale: float = 1.0) -> float:
    return max(lo, min(hi, val / scale)) if math.isfinite(val) else 0.0


def extract_motif_ids(mol: Chem.Mol) -> Tuple[List[int], int]:
    n = mol.GetNumAtoms()
    if n == 0:
        return [], 0
    cut = {(int(i), int(j)) if i < j else (int(j), int(i)) for (i, j), _ in BRICS.FindBRICSBonds(mol)}
    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if ((u, v) if u < v else (v, u)) not in cut:
            adj[u].append(v); adj[v].append(u)
    m_ids = [-1] * n
    cid = 0
    for st in range(n):
        if m_ids[st] != -1:
            continue
        q = deque([st])
        m_ids[st] = cid
        while q:
            u = q.popleft()
            for v in adj[u]:
                if m_ids[v] == -1:
                    m_ids[v] = cid
                    q.append(v)
        cid += 1
    return m_ids, cid


def smiles_to_graph(smiles: str, drug_id: int = -1, ablation: str = 'F0') -> Data:
    spec = get_ablation_spec(ablation)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return Data(
            x=torch.zeros((1, NODE_DIM), dtype=torch.float32),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, EDGE_DIM), dtype=torch.float32),
            motif_id=torch.zeros((1,), dtype=torch.long), num_motifs=1,
            mol_desc=torch.zeros((1, GLOBAL_DESC_DIM), dtype=torch.float32),
            mol_fp=torch.zeros((1, FP_DIM), dtype=torch.float32),
            view0_bits=torch.zeros((1, VIEW0_DIM), dtype=torch.uint8),
            drug_id=torch.tensor([int(drug_id)], dtype=torch.long), valid_smiles=False,
        )

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    motif_ids, num_motifs = extract_motif_ids(mol)
    n = mol.GetNumAtoms()

    if spec.use_elec_3d:
        q_clean, q_valid = np.zeros((n,), dtype=np.float32), np.zeros((n,), dtype=np.float32)
        try:
            rdPartialCharges.ComputeGasteigerCharges(mol)
            for i, a in enumerate(mol.GetAtoms()):
                qv = float(a.GetDoubleProp('_GasteigerCharge')) if a.HasProp('_GasteigerCharge') else float('nan')
                if math.isfinite(qv):
                    q_clean[i], q_valid[i] = max(-2.0, min(2.0, qv)), 1.0
        except Exception:
            pass
        try:
            crippen = list(rdMolDescriptors._CalcCrippenContribs(mol))
        except Exception:
            crippen = [(0.0, 0.0)] * n
        try:
            tpsa_c = list(rdMolDescriptors._CalcTPSAContribs(mol))
        except Exception:
            tpsa_c = [0.0] * n
        try:
            asa_c = list(rdMolDescriptors._CalcLabuteASAContribs(mol)[0])
        except Exception:
            asa_c = [0.0] * n
        try:
            estate = list(EState.EStateIndices(mol))
        except Exception:
            estate = [0.0] * n

        ring_info = mol.GetRingInfo()
        atom_elec = np.zeros((n, ELEC_NODE_DIM), dtype=np.float32)
        for i, a in enumerate(mol.GetAtoms()):
            z, hs, fc = a.GetAtomicNum(), a.GetTotalNumHs(), a.GetFormalCharge()
            lp, mr = crippen[i] if i < len(crippen) else (0.0, 0.0)
            min_r = next((rs / 8.0 for rs in range(3, 9) if ring_info.IsAtomInRingOfSize(i, rs)), 1.0) if a.IsInRing() else 0.0
            atom_elec[i] = (
                q_clean[i], q_valid[i], _clamp_finite(lp, -3.0, 3.0, 2.0), _clamp_finite(mr, 0.0, 3.0, 10.0),
                _clamp_finite(tpsa_c[i] if i < len(tpsa_c) else 0.0, 0.0, 3.0, 30.0),
                _clamp_finite(asa_c[i] if i < len(asa_c) else 0.0, 0.0, 3.0, 10.0),
                _clamp_finite(estate[i] if i < len(estate) else 0.0, -3.0, 3.0, 10.0),
                1.0 if (z in (7, 8, 16) and hs > 0) else 0.0,
                1.0 if (z in (7, 8, 9) and fc <= 0) else 0.0, min_r,
            )
        try:
            qed_val = float(QED.qed(mol))
            qed_val = qed_val if math.isfinite(qed_val) else 0.5
        except Exception:
            qed_val = 0.5
        f_chg = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        vqs = q_clean[q_valid > 0.5]
        mol_desc = np.nan_to_num(np.array([
            math.log1p(max(0.0, Descriptors.MolWt(mol))) / 7.0,
            _clamp_finite(Descriptors.MolLogP(mol), -2.5, 2.5, 4.0),
            math.log1p(max(0.0, rdMolDescriptors.CalcTPSA(mol))) / 6.0,
            math.log1p(max(0.0, Descriptors.MolMR(mol))) / 6.0,
            _clamp_finite(rdMolDescriptors.CalcFractionCSP3(mol), 0.0, 1.0),
            math.log1p(rdMolDescriptors.CalcNumHBD(mol)) / 3.0,
            math.log1p(rdMolDescriptors.CalcNumHBA(mol)) / 3.0,
            math.log1p(rdMolDescriptors.CalcNumRotatableBonds(mol)) / 3.5,
            math.log1p(rdMolDescriptors.CalcNumAromaticRings(mol)) / 2.5,
            math.log1p(rdMolDescriptors.CalcNumSaturatedRings(mol)) / 2.5,
            math.log1p(rdMolDescriptors.CalcNumAliphaticRings(mol)) / 2.5,
            math.log1p(rdMolDescriptors.CalcNumRings(mol)) / 2.5,
            math.log1p(mol.GetNumHeavyAtoms()) / 5.0,
            math.log1p(rdMolDescriptors.CalcNumHeteroatoms(mol)) / 4.0,
            _clamp_finite(float(f_chg), -2.0, 2.0, 3.0), qed_val,
            float(vqs.mean()) if vqs.size else 0.0, float(vqs.max()) if vqs.size else 0.0,
            float(vqs.min()) if vqs.size else 0.0, float(vqs.std()) if vqs.size else 0.0,
        ], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        atom_elec, q_clean, mol_desc = np.zeros((n, ELEC_NODE_DIM), dtype=np.float32), np.zeros((n,), dtype=np.float32), np.zeros((GLOBAL_DESC_DIM,), dtype=np.float32)

    if spec.use_multiscale_fps:
        mol_fp = np.concatenate([
            np.log1p(_ECFP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)),
            np.log1p(_FCFP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)),
        ], axis=0)
        view0_bits = np.concatenate([
            _VIEW0_ECFP_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8),
            _VIEW0_FCFP_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8),
        ], axis=0)
    else:
        mol_fp, view0_bits = np.zeros((FP_DIM,), dtype=np.float32), np.zeros((VIEW0_DIM,), dtype=np.uint8)

    base_x = np.asarray([_base_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    x = torch.from_numpy(np.concatenate([base_x, atom_elec], axis=1))

    edges, attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        base_b = _base_bond_features(b)
        if spec.use_elec_3d:
            dq = float(min(2.0, abs(float(q_clean[i]) - float(q_clean[j]))))
            qp = float(max(-1.0, min(1.0, float(q_clean[i]) * float(q_clean[j]))))
            rot = float((not b.IsInRing()) and b.GetBondType() == Chem.BondType.SINGLE
                        and mol.GetAtomWithIdx(i).GetDegree() > 1 and mol.GetAtomWithIdx(j).GetDegree() > 1)
            extra = [dq, qp, rot, float(motif_ids[i] == motif_ids[j])]
        else:
            extra = [0.0, 0.0, 0.0, 0.0]
        feat = base_b + extra
        edges += [[i, j], [j, i]]
        attrs += [feat, feat]

    return Data(
        x=x,
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long),
        edge_attr=torch.tensor(attrs, dtype=torch.float32) if attrs else torch.zeros((0, EDGE_DIM), dtype=torch.float32),
        motif_id=torch.tensor(motif_ids, dtype=torch.long), num_motifs=int(num_motifs),
        mol_desc=torch.from_numpy(mol_desc).unsqueeze(0),
        mol_fp=torch.from_numpy(mol_fp).unsqueeze(0),
        view0_bits=torch.from_numpy(view0_bits).unsqueeze(0),
        drug_id=torch.tensor([int(drug_id)], dtype=torch.long), valid_smiles=True,
    )


def _row_l2_norm(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat, dtype=np.float32), where=norms > 1e-8).astype(np.float32)


def _deterministic_svd_basis(csr_seen: sparse.csr_matrix, k: int) -> np.ndarray:
    rn = np.sqrt(np.asarray(csr_seen.power(2).sum(axis=1)).ravel())
    inv = np.divide(1.0, rn, out=np.zeros_like(rn, dtype=np.float64), where=rn > 1e-12)
    mat = sparse.diags(inv) @ csr_seen.astype(np.float64)
    gram = (mat @ mat.T).toarray()
    gram = 0.5 * (gram + gram.T)
    evals, u_vecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals, u_vecs = evals[order], u_vecs[:, order]
    basis = np.zeros((csr_seen.shape[1], k), dtype=np.float32)
    for j in range(min(k, len(evals), csr_seen.shape[1])):
        if float(evals[j]) <= 1e-10:
            break
        v_col = np.asarray(mat.T @ u_vecs[:, j]).ravel() / math.sqrt(float(evals[j]))
        nv = float(np.linalg.norm(v_col))
        if nv > 1e-12:
            v_col = v_col / nv
            if v_col[int(np.argmax(np.abs(v_col)))] < 0:
                v_col = -v_col
            basis[:, j] = v_col.astype(np.float32)
    return basis


def _topk_analog_weights(sim: np.ndarray, seen: Sequence[int], top_k: int = 24, power: float = 3.5):
    s_clean = np.array(sim, dtype=np.float32, copy=True)
    for col, did in enumerate(seen):
        s_clean[int(did), col] = -1.0
    max_s = np.clip(s_clean.max(axis=1), 0.0, 1.0).astype(np.float32)
    k_eff = min(top_k, s_clean.shape[1])
    if k_eff < s_clean.shape[1]:
        part_idx = np.argpartition(-s_clean, k_eff - 1, axis=1)[:, :k_eff]
        mask = np.zeros_like(s_clean, dtype=bool)
        mask[np.arange(s_clean.shape[0])[:, None], part_idx] = True
        s_clean = np.where(mask & (s_clean > 0.0), s_clean, 0.0)
    else:
        s_clean = np.maximum(s_clean, 0.0)
    w = np.power(s_clean, power).astype(np.float32)
    denom = w.sum(axis=1, keepdims=True)
    return np.divide(w, denom, out=np.zeros_like(w), where=denom > 1e-10), max_s


def _sherman_morrison_kr_loo(k_all_seen: np.ndarray, seen: Sequence[int], lam: float = 0.25) -> np.ndarray:
    n_seen = len(seen)
    if n_seen == 0:
        return np.zeros_like(k_all_seen, dtype=np.float32)
    seen_arr = np.asarray(seen, dtype=np.int64)
    k_ss = 0.5 * (k_all_seen[seen_arr].astype(np.float64) + k_all_seen[seen_arr].astype(np.float64).T)
    np.fill_diagonal(k_ss, 1.0)
    alpha = np.linalg.solve(k_ss + float(lam) * np.eye(n_seen, dtype=np.float64), k_all_seen.astype(np.float64).T).T
    for col, did in enumerate(seen_arr):
        alpha[did, :] /= max(1.0 - float(alpha[did, col]), 1e-3)
        alpha[did, col] = 0.0
    return np.clip(alpha, -1.5, 1.5).astype(np.float32)


def build_fold_context(store: TripleStore, train_indices: np.ndarray, graphs: Dict[int, Data],
                       data_dir: str | Path, relation_count: int, seed: int = 42,
                       ablation: str = 'F0') -> FoldKnowledgeContext:
    spec = get_ablation_spec(ablation)
    data_dir = Path(data_dir)
    n_drugs = len(store.drug_ids)
    train_pos = store.positives[np.asarray(train_indices, dtype=np.int64)]
    seen = sorted(set(map(int, train_pos[:, :2].ravel())))
    n_seen = len(seen)
    seen_mask = np.zeros(n_drugs, dtype=np.bool_)
    seen_mask[seen] = True
    seen_col = np.full(n_drugs, -1, dtype=np.int64)
    for col, did in enumerate(seen):
        seen_col[did] = col

    fp_ecfp_fcfp = np.zeros((n_drugs, VIEW0_DIM), dtype=np.float32)
    fp_ap_tt_maccs = np.zeros((n_drugs, 2215), dtype=np.float32)
    mol_fp_dense = np.zeros((n_drugs, FP_DIM), dtype=np.float32)
    mol_desc_dense = np.zeros((n_drugs, GLOBAL_DESC_DIM), dtype=np.float32)

    for did in range(n_drugs):
        g = graphs.get(did) or smiles_to_graph(store.smiles[did], drug_id=did, ablation=spec.slug)
        mol_desc_dense[did] = g.mol_desc.squeeze(0).numpy()
        if spec.use_multiscale_fps:
            fp_ecfp_fcfp[did] = g.view0_bits.squeeze(0).numpy().astype(np.float32)
            mol_fp_dense[did] = g.mol_fp.squeeze(0).numpy()
            mol = Chem.MolFromSmiles(store.smiles[did])
            if mol is not None and mol.GetNumAtoms() > 0:
                fp_ap_tt_maccs[did] = np.concatenate([
                    _AP_GEN.GetFingerprintAsNumPy(mol).astype(np.float32),
                    _TT_GEN.GetFingerprintAsNumPy(mol).astype(np.float32),
                    np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32),
                ], axis=0)

    if spec.use_multiscale_fps:
        i0 = fp_ecfp_fcfp @ fp_ecfp_fcfp[seen].T
        sim_v0 = i0 / np.maximum(fp_ecfp_fcfp.sum(1, keepdims=True) + fp_ecfp_fcfp[seen].sum(1, keepdims=True).T - i0, 1e-6)
        i1 = fp_ap_tt_maccs @ fp_ap_tt_maccs[seen].T
        sim_v1 = i1 / np.maximum(fp_ap_tt_maccs.sum(1, keepdims=True) + fp_ap_tt_maccs[seen].sum(1, keepdims=True).T - i1, 1e-6)
        v0_norm = _row_l2_norm(fp_ecfp_fcfp @ _deterministic_svd_basis(sparse.csr_matrix(fp_ecfp_fcfp[seen]), PHARMA_LATENT_DIM))
        v1_norm = _row_l2_norm(fp_ap_tt_maccs @ _deterministic_svd_basis(sparse.csr_matrix(fp_ap_tt_maccs[seen]), PHARMA_LATENT_DIM))
    else:
        sim_v0 = np.zeros((n_drugs, n_seen), dtype=np.float32)
        sim_v1 = np.zeros((n_drugs, n_seen), dtype=np.float32)
        v0_norm = np.zeros((n_drugs, PHARMA_LATENT_DIM), dtype=np.float32)
        v1_norm = np.zeros((n_drugs, PHARMA_LATENT_DIM), dtype=np.float32)

    kb_path = (data_dir / DRUGBANK_KNOWLEDGE_FILE) if spec.use_pkpd_oof else None
    kb_tag = kb_path.name if (kb_path and kb_path.is_file()) else 'ablated_none'
    has_pharma_all = np.zeros(n_drugs, dtype=bool)
    pharma_csr_all = sparse.csr_matrix((n_drugs, 1), dtype=np.float32)

    if kb_path is not None and kb_path.is_file():
        with np.load(kb_path, allow_pickle=False) as kb:
            if json.loads(str(kb['metadata'].item())).get('contains_ddi_pairs', True):
                raise ValueError('Refusing knowledge file containing pair-level DDI edges')
            kb_ids = kb['drug_ids'].tolist()
            sel = None if kb_ids == store.drug_ids else np.asarray([{d: i for i, d in enumerate(kb_ids)}[d] for d in store.drug_ids], dtype=np.int64)
            hp = kb['has_pharma'].astype(bool)
            csr = sparse.csr_matrix((kb['pharma_data'].astype(np.float32), kb['pharma_indices'], kb['pharma_indptr']),
                                    shape=tuple(int(x) for x in kb['pharma_shape']))
            has_pharma_all = hp if sel is None else hp[sel]
            pharma_csr_all = csr if sel is None else csr[sel]

    drug_pharma_true = np.zeros((n_drugs, PHARMA_LATENT_DIM), dtype=np.float32)
    has_true_pharma_seen = np.zeros(n_drugs, dtype=np.bool_)

    if spec.use_pkpd_oof and int(has_pharma_all[seen].sum()) >= 16 and pharma_csr_all[seen].nnz > 0:
        p_seen = pharma_csr_all[seen].copy()
        hp_seen = has_pharma_all[seen].copy()
        p_basis = _deterministic_svd_basis(p_seen[hp_seen], PHARMA_LATENT_DIM)
        rn_s = np.sqrt(np.asarray(p_seen.power(2).sum(axis=1)).ravel())
        p_seen_u = sparse.diags(np.divide(1.0, rn_s, out=np.zeros_like(rn_s), where=rn_s > 1e-12).astype(np.float32)) @ p_seen
        z_seen = _row_l2_norm((p_seen_u @ p_basis).astype(np.float32))
        for col, did in enumerate(seen):
            if hp_seen[col]:
                drug_pharma_true[did] = z_seen[col]
                has_true_pharma_seen[did] = True

        x_chem = np.concatenate([
            _row_l2_norm(mol_fp_dense),
            _row_l2_norm(fp_ap_tt_maccs[:, :2048]) * 0.75,
            _row_l2_norm(fp_ap_tt_maccs[:, -167:]) * 0.85,
            ((mol_desc_dense - mol_desc_dense[seen].mean(0, keepdims=True))
             / np.maximum(mol_desc_dense[seen].std(0, keepdims=True), 1e-4)) * 0.15,
        ], axis=1).astype(np.float64)
        ann = np.asarray([seen[c] for c in range(n_seen) if hp_seen[c]], dtype=np.int64)
        x_a, y_a = x_chem[ann], drug_pharma_true[ann].astype(np.float64)
        folds_a = np.array_split(np.random.default_rng(seed).permutation(len(ann)), 5)
        oof_a, ens_all = np.zeros_like(y_a), np.zeros((n_drugs, PHARMA_LATENT_DIM), dtype=np.float64)
        reg_i = np.eye(x_chem.shape[1], dtype=np.float64) * 6.0
        for fi in range(5):
            va_i = folds_a[fi]
            tr_i = np.concatenate([folds_a[b] for b in range(5) if b != fi])
            w_r = np.linalg.solve(x_a[tr_i].T @ x_a[tr_i] + reg_i, x_a[tr_i].T @ y_a[tr_i])
            oof_a[va_i] = x_a[va_i] @ w_r
            ens_all += (x_chem @ w_r) / 5.0
        ens_all[ann] = oof_a
        z_pred = _row_l2_norm(ens_all.astype(np.float32))
        drug_pharma_oof = np.concatenate([z_pred, np.zeros((n_drugs, 1), dtype=np.float32)], axis=1)

        rn_all = np.sqrt(np.asarray(pharma_csr_all.power(2).sum(axis=1)).ravel())
        p_all_u = sparse.diags(np.divide(1.0, rn_all, out=np.zeros_like(rn_all), where=rn_all > 1e-12).astype(np.float32)) @ pharma_csr_all
        z_true_all = _row_l2_norm((p_all_u @ p_basis).astype(np.float32))
        z_use = np.where(has_pharma_all[:, None], z_true_all, z_pred).astype(np.float32)
        drug_pharma_eval = np.concatenate([z_use, has_pharma_all[:, None].astype(np.float32)], axis=1)
        v_pharma_norm = _row_l2_norm(z_use)
        bio_cos = (p_all_u @ p_seen_u.T).toarray().astype(np.float32)
        pred_cos = np.clip(z_pred @ z_pred[seen].T, 0.0, 1.0)
        sim_pharma = np.where(has_pharma_all[:, None] & hp_seen[None, :], 0.82 * np.clip(bio_cos, 0.0, 1.0) + 0.18 * pred_cos, pred_cos).astype(np.float32)
    else:
        drug_pharma_eval = np.zeros((n_drugs, PHARMA_LATENT_DIM + 1), dtype=np.float32)
        drug_pharma_oof = np.zeros((n_drugs, PHARMA_LATENT_DIM + 1), dtype=np.float32)
        v_pharma_norm = np.zeros((n_drugs, PHARMA_LATENT_DIM), dtype=np.float32)
        sim_pharma = np.zeros((n_drugs, n_seen), dtype=np.float32)

    active_views = ([0, 1] if spec.use_multiscale_fps else []) + ([2] if spec.use_pkpd_oof else [])

    adj_rel = np.zeros((relation_count, n_seen, n_seen), dtype=np.float16)
    adj_any = np.zeros((n_seen, n_seen), dtype=np.float16)
    deg_l = np.zeros((n_seen, relation_count), dtype=np.float32)
    deg_r = np.zeros((n_seen, relation_count), dtype=np.float32)

    if spec.use_kr_loo_nbr and active_views:
        z_w, z_m = np.zeros((n_drugs, n_seen), dtype=np.float32), np.zeros((n_drugs,), dtype=np.float32)
        w0, ms0 = _topk_analog_weights(sim_v0, seen, 24, 3.5) if 0 in active_views else (z_w, z_m)
        w1, ms1 = _topk_analog_weights(sim_v1, seen, 24, 3.5) if 1 in active_views else (z_w, z_m)
        w2, ms2 = _topk_analog_weights(sim_pharma, seen, 24, 4.0) if 2 in active_views else (z_w, z_m)

        s_terms = [(wt, np.power(np.clip(sv, 0.0, 1.0), pw)) for idx, wt, sv, pw in (
            (0, 0.22, sim_v0, 3), (1, 0.13, sim_v1, 3), (2, 0.40, sim_pharma, 2)
        ) if idx in active_views]
        ws = sum(wt for wt, _ in s_terms)
        k_sharp = sum((wt / ws) * mat for wt, mat in s_terms).astype(np.float32)
        w3_kr = _sherman_morrison_kr_loo(k_sharp, seen, lam=0.20)
        w4_kr = _sherman_morrison_kr_loo(np.power(np.clip(sim_pharma, 0.0, 1.0), 2).astype(np.float32), seen, lam=0.30) if 2 in active_views else z_w

        w_views = np.stack([w0, w1, w2, w3_kr, w4_kr], axis=0).astype(np.float32)
        max_sim_views = np.stack([ms0, ms1, ms2], axis=1).astype(np.float32)

        ca, cb, rt = seen_col[train_pos[:, 0]], seen_col[train_pos[:, 1]], train_pos[:, 2]
        adj_rel[rt, ca, cb] = 1.0
        adj_any[ca, cb] = 1.0; adj_any[cb, ca] = 1.0
        np.add.at(deg_l, (ca, rt), 1.0); np.add.at(deg_r, (cb, rt), 1.0)
        inv_deg = (1.0 / (deg_l + deg_r + 3.0)).astype(np.float32)
        prop_l = np.einsum('vns,sr->vnr', w_views, np.log1p(deg_l)).astype(np.float32)
        prop_r = np.einsum('vns,sr->vnr', w_views, np.log1p(deg_r)).astype(np.float32)
    else:
        w_views = np.zeros((NUM_ANALOG_VIEWS, n_drugs, n_seen), dtype=np.float32)
        max_sim_views = np.zeros((n_drugs, 3), dtype=np.float32)
        inv_deg = np.zeros((n_seen, relation_count), dtype=np.float32)
        prop_l = np.zeros((NUM_ANALOG_VIEWS, n_drugs, relation_count), dtype=np.float32)
        prop_r = np.zeros((NUM_ANALOG_VIEWS, n_drugs, relation_count), dtype=np.float32)

    return FoldKnowledgeContext(
        ablation_slug=spec.slug, pharma_dim=PHARMA_LATENT_DIM + 1, nbr_feat_dim=NBR_FEAT_DIM,
        knowledge_source=kb_tag, active_analog_views=tuple(active_views),
        seen_mask=torch.from_numpy(seen_mask), seen_col=torch.from_numpy(seen_col),
        seen_ids=torch.tensor(seen, dtype=torch.long),
        drug_pharma_eval=torch.from_numpy(drug_pharma_eval), drug_pharma_oof=torch.from_numpy(drug_pharma_oof),
        drug_pharma_true=torch.from_numpy(drug_pharma_true), has_true_pharma_seen=torch.from_numpy(has_true_pharma_seen),
        w_views=torch.from_numpy(w_views), max_sim_views=torch.from_numpy(max_sim_views),
        v0_norm=torch.from_numpy(v0_norm), v1_norm=torch.from_numpy(v1_norm), v_pharma_norm=torch.from_numpy(v_pharma_norm),
        adj_rel=torch.from_numpy(adj_rel), adj_any=torch.from_numpy(adj_any),
        deg_l_seen=torch.from_numpy(deg_l), deg_r_seen=torch.from_numpy(deg_r),
        inv_deg_rel=torch.from_numpy(inv_deg), prop_l_cold=torch.from_numpy(prop_l), prop_r_cold=torch.from_numpy(prop_r),
    )


class PackedGraphStore:
    def __init__(self, graphs: Dict[int, Data], device: torch.device):
        max_id = max(graphs.keys())
        self.device = device
        node_ofs = torch.zeros(max_id + 1, dtype=torch.long)
        node_cnt = torch.zeros(max_id + 1, dtype=torch.long)
        edge_ofs = torch.zeros(max_id + 1, dtype=torch.long)
        edge_cnt = torch.zeros(max_id + 1, dtype=torch.long)
        num_motifs = torch.ones(max_id + 1, dtype=torch.long)
        mol_desc = torch.zeros((max_id + 1, GLOBAL_DESC_DIM), dtype=torch.float32)
        mol_fp = torch.zeros((max_id + 1, FP_DIM), dtype=torch.float32)
        xs, e_idx, e_attr, m_ids, nc, ec = [], [], [], [], 0, 0
        for did in sorted(graphs.keys()):
            g = graphs[did]
            nn_i, ne_i = int(g.x.size(0)), int(g.edge_index.size(1))
            node_ofs[did], node_cnt[did], edge_ofs[did], edge_cnt[did] = nc, nn_i, ec, ne_i
            num_motifs[did] = int(g.num_motifs)
            mol_desc[did], mol_fp[did] = g.mol_desc.squeeze(0), g.mol_fp.squeeze(0)
            xs.append(g.x); e_idx.append(g.edge_index); e_attr.append(g.edge_attr); m_ids.append(g.motif_id)
            nc += nn_i; ec += ne_i
        self.node_ofs, self.node_cnt = node_ofs.to(device), node_cnt.to(device)
        self.edge_ofs, self.edge_cnt = edge_ofs.to(device), edge_cnt.to(device)
        self.num_motifs, self.mol_desc, self.mol_fp = num_motifs.to(device), mol_desc.to(device), mol_fp.to(device)
        self.x = torch.cat(xs, dim=0).to(device)
        self.edge_index = torch.cat(e_idx, dim=1).to(device) if ec > 0 else torch.zeros((2, 0), dtype=torch.long, device=device)
        self.edge_attr = torch.cat(e_attr, dim=0).to(device) if ec > 0 else torch.zeros((0, EDGE_DIM), dtype=torch.float32, device=device)
        self.motif_id = torch.cat(m_ids, dim=0).to(device)

    def select(self, drug_ids: torch.Tensor) -> Data:
        bsz, dev = int(drug_ids.numel()), self.device
        nc, no = self.node_cnt[drug_ids], self.node_ofs[drug_ids]
        mol_batch = torch.repeat_interleave(torch.arange(bsz, device=dev), nc)
        n_ptr = torch.zeros(bsz + 1, dtype=torch.long, device=dev)
        n_ptr[1:] = torch.cumsum(nc, dim=0)
        gn = no[mol_batch] + (torch.arange(int(nc.sum().item()), device=dev) - n_ptr[mol_batch])
        ec, eo = self.edge_cnt[drug_ids], self.edge_ofs[drug_ids]
        te = int(ec.sum().item())
        if te > 0:
            em = torch.repeat_interleave(torch.arange(bsz, device=dev), ec)
            e_ptr = torch.zeros(bsz + 1, dtype=torch.long, device=dev)
            e_ptr[1:] = torch.cumsum(ec, dim=0)
            ge = eo[em] + (torch.arange(te, device=dev) - e_ptr[em])
            edge_index = self.edge_index[:, ge] + n_ptr[em].unsqueeze(0)
            edge_attr = self.edge_attr[ge]
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=dev)
            edge_attr = torch.zeros((0, EDGE_DIM), dtype=torch.float32, device=dev)
        return Data(x=self.x[gn], edge_index=edge_index, edge_attr=edge_attr, motif_id=self.motif_id[gn],
                    batch=mol_batch, num_graphs=bsz, num_motifs=self.num_motifs[drug_ids],
                    mol_desc=self.mol_desc[drug_ids], mol_fp=self.mol_fp[drug_ids], drug_id=drug_ids)


def _cosine_gram(mat: sparse.csr_matrix) -> np.ndarray:
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=0)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms, dtype=np.float64), where=norms > 1e-12)
    s = mat @ sparse.diags(inv)
    g = (s.T @ s).toarray()
    np.fill_diagonal(g, 1.0)
    return g


def build_relation_prior(store: TripleStore, train_indices: np.ndarray,
                         relation_count: int, prior_dim: int = REL_PRIOR_DIM) -> np.ndarray:
    pos = store.positives[np.asarray(train_indices, dtype=np.int64)]
    n_drugs = max(len(store.drug_ids), 1)
    if len(pos) == 0:
        return np.zeros((relation_count, prior_dim), dtype=np.float32)

    a, b, r = pos[:, 0], pos[:, 1], pos[:, 2]
    ones = np.ones(len(pos), dtype=np.float64)
    lm = sparse.csr_matrix((ones, (a, r)), shape=(n_drugs, relation_count)).log1p()
    rm = sparse.csr_matrix((ones, (b, r)), shape=(n_drugs, relation_count)).log1p()
    s_drug = 0.5 * (_cosine_gram(lm) + _cosine_gram(rm))

    uo = np.column_stack((np.minimum(a, b), np.maximum(a, b)))
    _, p_inv = np.unique(uo, axis=0, return_inverse=True)
    pm = sparse.csr_matrix((ones, (p_inv, r)), shape=(int(p_inv.max()) + 1, relation_count)).log1p()
    s_pair = _cosine_gram(pm)

    texts = [store.relation_text.get(ri, '').lower() for ri in range(relation_count)]
    vocab: Dict[str, int] = {}
    bags: List[Counter] = []
    for t in texts:
        bag = Counter(re.findall(r'#?drug\d+|[a-z0-9]+', t) + [f' {t} '[k:k + 4] for k in range(max(0, len(t) - 1))])
        for tok in bag:
            vocab.setdefault(tok, len(vocab))
        bags.append(bag)
    if vocab and any(texts):
        df = np.zeros(len(vocab), dtype=np.float64)
        for bag in bags:
            for tok in bag:
                df[vocab[tok]] += 1.0
        idf = np.log((1.0 + relation_count) / (1.0 + df)) + 1.0
        tmat = np.zeros((relation_count, len(vocab)), dtype=np.float64)
        for ri, bag in enumerate(bags):
            for tok, cnt in bag.items():
                tmat[ri, vocab[tok]] = (1.0 + math.log(cnt)) * idf[vocab[tok]]
        tn = np.linalg.norm(tmat, axis=1, keepdims=True)
        tmat = np.divide(tmat, tn, out=np.zeros_like(tmat), where=tn > 1e-12)
        s_text = tmat @ tmat.T; np.fill_diagonal(s_text, 1.0)
        sim = 0.50 * s_text + 0.35 * s_drug + 0.15 * s_pair
    else:
        sim = 0.60 * s_pair + 0.40 * s_drug

    sim = np.clip(0.5 * (sim + sim.T), 0.0, None)
    deg = sim.sum(axis=1)
    isq = np.divide(1.0, np.sqrt(np.maximum(deg, 1e-12)), out=np.zeros_like(deg), where=deg > 1e-12)
    nsim = 0.5 * ((sim * isq[:, None]) * isq[None, :] + ((sim * isq[:, None]) * isq[None, :]).T)
    sdim = max(1, prior_dim - 4)
    ev, ec = np.linalg.eigh(nsim)
    ord_i = np.argsort(ev)[::-1]
    ev, ec = np.clip(ev[ord_i], 0.0, None), ec[:, ord_i]
    spec = np.zeros((relation_count, sdim), dtype=np.float32)
    for j in range(min(sdim, relation_count)):
        v = ec[:, j].copy()
        if v[int(np.argmax(np.abs(v)))] < 0:
            v = -v
        spec[:, j] = (v * math.sqrt(float(ev[j]))).astype(np.float32)

    rc = np.bincount(r, minlength=relation_count).astype(np.float64)
    stats = np.column_stack([
        np.log1p(rc) / 10.0, (rc > 0).astype(np.float64),
        np.log1p(np.diff(lm.tocsc().indptr)) / 7.0, np.log1p(np.diff(rm.tocsc().indptr)) / 7.0,
    ]).astype(np.float32)
    return np.nan_to_num(np.concatenate([spec, stats], axis=1), nan=0.0, posinf=0.0, neginf=0.0)


def load_store(path: str | Path, max_positive: int | None = None) -> TripleStore:
    drug_to_idx: Dict[str, int] = {}
    smiles, triples = [], []
    relation_text: Dict[int, str] = {}
    pair_relations: Dict[Tuple[int, int], set] = defaultdict(set)
    subset_rng = random.Random(42)
    pos_cnt = 0

    def get_drug(did: str, smi: str) -> int:
        if did not in drug_to_idx:
            drug_to_idx[did] = len(smiles)
            smiles.append(smi)
        return drug_to_idx[did]

    with Path(path).open('r', encoding='utf-8', newline='', errors='replace') as h:
        for row in csv.DictReader(h, delimiter='\t'):
            a = get_drug(row['ID1'].strip('"'), row['X1'].strip('"'))
            b = get_drug(row['ID2'].strip('"'), row['X2'].strip('"'))
            rel = int(row['Y']) - 1
            relation_text.setdefault(rel, row.get('Map', ''))
            if rel in pair_relations[(a, b)]:
                continue
            pair_relations[(a, b)].add(rel)
            pos_cnt += 1
            if max_positive is None or len(triples) < max_positive:
                triples.append((a, b, rel))
            else:
                rep = subset_rng.randrange(pos_cnt)
                if rep < max_positive:
                    triples[rep] = (a, b, rel)
    return TripleStore(list(drug_to_idx), smiles, np.asarray(triples, dtype=np.int64), dict(pair_relations), relation_text)


def split_cold(store: TripleStore, mode: str = 'one_cold', seed: int = 42, fold: int = 1, val_fraction: float = 0.2):
    if mode not in ('one_cold', 'two_cold'):
        raise ValueError(f'Unsupported cold split mode: {mode}')
    units = np.unique(store.positives[:, :2])
    shuffled = list(range(len(units)))
    random.Random(seed).shuffle(shuffled)
    outer = np.array_split(np.asarray(shuffled, dtype=np.int64), 5)
    dev = [int(i) for blk, idxs in enumerate(outer) if blk != fold - 1 for i in idxs]
    random.Random(seed + 1009 * fold).shuffle(dev)
    n_val = max(1, int(len(dev) * val_fraction))

    labels = np.zeros(len(units), dtype=np.int8)
    labels[outer[fold - 1]] = 2
    labels[dev[:n_val]] = 1
    drug_labels = np.full(len(store.drug_ids), -1, dtype=np.int8)
    drug_labels[units] = labels
    a, b = drug_labels[store.positives[:, 0]], drug_labels[store.positives[:, 1]]

    assign = np.full(len(store.positives), -1, dtype=np.int8)
    assign[(a == 0) & (b == 0)] = 0
    seen = np.unique(store.positives[assign == 0, :2])
    sa, sb = np.isin(store.positives[:, 0], seen), np.isin(store.positives[:, 1], seen)
    dropped = [0, 0]
    for part in (1, 2):
        if mode == 'one_cold':
            nom = ((a == 0) & (b == part)) | ((b == 0) & (a == part))
            val = ((b == part) & sa) | ((a == part) & sb)
            dropped[part - 1] = int(np.sum(nom & ~val))
        else:
            val = (a == part) & (b == part)
        assign[val] = part

    splits = tuple(np.flatnonzero(assign == p) for p in range(3))
    stats = dict(
        fold=fold, folds=5, unit='drug',
        unit_counts=[int(np.sum(labels == p)) for p in range(3)],
        positive_counts=[len(x) for x in splits],
        excluded_positives=int(np.sum(assign < 0)),
        excluded_val_unseen_endpoint=dropped[0],
        excluded_test_unseen_endpoint=dropped[1],
        actual_training_drugs=len(seen),
        validation_fraction_of_development=val_fraction,
        positive_relation_support=[
            np.bincount(store.positives[x, 2], minlength=int(store.positives[:, 2].max()) + 1).tolist()
            for x in splits
        ],
    )
    plan = dict(ownership=np.empty((0, 3), dtype=np.int64), drug_groups=np.column_stack((units, labels)), statistics=stats)
    return splits, plan


class SamplingPolicy:
    def __init__(self, store: TripleStore, splits, plan: dict, mode: str = 'one_cold'):
        self.mode = mode
        self.seen = set(map(int, store.positives[splits[0], :2].ravel()))
        groups = plan['drug_groups']
        self.cold = [set(), set(map(int, groups[groups[:, 1] == 1, 0])), set(map(int, groups[groups[:, 1] == 2, 0]))]
        self.pools = {0: sorted(self.seen), 1: sorted(self.cold[1]), 2: sorted(self.cold[2])}

    def allowed(self, a: int, b: int, part: int) -> bool:
        if a == b:
            return False
        if part == 0:
            return a in self.seen and b in self.seen
        c = self.cold[part]
        return ((a in self.seen and b in c) or (b in self.seen and a in c)) if self.mode == 'one_cold' else (a in c and b in c)

    def replacement_pool(self, drug: int, part: int) -> List[int]:
        return self.pools[0] if drug in self.seen else self.pools[part]


class PairRelationDataset(Dataset):
    def __init__(self, store: TripleStore, indices, policy: SamplingPolicy, part: int,
                 negative_ratio: int = 1, seed: int = 42, samples=None, fixed: bool = False):
        self.store, self.indices = store, np.asarray(indices, dtype=np.int64)
        self.policy, self.part = policy, part
        self.negative_ratio, self.seed, self.fixed = negative_ratio, int(seed), fixed
        self.samples = samples
        if samples is None:
            self._generate(0)

    def _negative(self, a: int, b: int, r: int, rng: random.Random, used: set):
        pref = rng.randrange(2)
        for side in (pref, 1 - pref):
            target = a if side == 0 else b
            pool = self.policy.replacement_pool(target, self.part)
            if not pool:
                continue
            for _ in range(64):
                cand = rng.choice(pool)
                if cand != target:
                    na, nb = (cand, b) if side == 0 else (a, cand)
                    if self.policy.allowed(na, nb, self.part) and (na, nb, r) not in used and r not in self.store.pair_relations.get((na, nb), ()):
                        return (na, nb, r)
            st = rng.randrange(len(pool))
            for off in range(len(pool)):
                cand = pool[(st + off) % len(pool)]
                if cand != target:
                    na, nb = (cand, b) if side == 0 else (a, cand)
                    if self.policy.allowed(na, nb, self.part) and (na, nb, r) not in used and r not in self.store.pair_relations.get((na, nb), ()):
                        return (na, nb, r)
        raise ValueError(f'No legal negative for {(a, b, r)} in split {self.part}')

    def _generate(self, epoch: int):
        rng = random.Random(self.seed + epoch)
        pos = self.store.positives[self.indices]
        samples = np.empty((len(pos) * (1 + self.negative_ratio), 4), dtype=np.int64)
        samples[:len(pos), :3] = pos; samples[:len(pos), 3] = 1
        used, cur = set(), len(pos)
        for a, b, r in pos:
            for _ in range(self.negative_ratio):
                t = self._negative(int(a), int(b), int(r), rng, used)
                used.add(t); samples[cur] = (*t, 0); cur += 1
        self.samples = samples

    def resample(self, epoch: int):
        if self.fixed:
            raise ValueError('Fixed eval dataset cannot be resampled')
        self._generate(epoch)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def prepare_cold_datasets(store: TripleStore, data_path: str | Path, split_seed: int = 42,
                          eval_seed: int = 42, train_seed: int = 42, negative_ratio: int = 1,
                          max_positive: int | None = None, protocol_dir: str | Path = 'protocols',
                          protocol_file: str | Path | None = None, include_train: bool = True,
                          fold: int = 1, val_fraction: float = 0.2, mode: str = 'one_cold'):
    if mode not in ('one_cold', 'two_cold'):
        raise ValueError(f'Unsupported cold split mode: {mode}')
    digest = hashlib.sha256()
    with Path(data_path).open('rb') as h:
        for chunk in iter(lambda: h.read(1024 * 1024), b''):
            digest.update(chunk)
    metadata = dict(
        version='drug-corruption-fivefold-v2', folds=5, fold=fold, val_fraction=val_fraction,
        data_sha256=digest.hexdigest(), dataset='drugbank', split=mode,
        split_seed=split_seed, eval_seed=eval_seed, negative_ratio=negative_ratio, max_positive=max_positive,
    )
    signature = json.dumps(metadata, sort_keys=True)
    name = hashlib.sha256(signature.encode()).hexdigest()[:16]
    path = Path(protocol_file) if protocol_file else Path(protocol_dir) / f'drugbank_{mode}_fold{fold}_{name}.npz'

    cached = None
    if path.exists():
        with np.load(path, allow_pickle=False) as arc:
            if str(arc['metadata'].item()) != signature:
                raise ValueError('Protocol signature mismatch')
            splits = tuple(arc[k].copy() for k in ('train_indices', 'val_indices', 'test_indices'))
            cached = (arc['val_samples'].copy(), arc['test_samples'].copy())
            plan = dict(ownership=arc['ownership'].copy(), drug_groups=arc['drug_groups'].copy(),
                        statistics=json.loads(str(arc['statistics'].item())))
    else:
        splits, plan = split_cold(store, mode, split_seed, fold, val_fraction)

    policy = SamplingPolicy(store, splits, plan, mode=mode)
    val_ds = PairRelationDataset(store, splits[1], policy, 1, negative_ratio, eval_seed + 1009 * fold + 11,
                                 samples=cached[0] if cached else None, fixed=True)
    test_ds = PairRelationDataset(store, splits[2], policy, 2, negative_ratio, eval_seed + 1009 * fold + 31,
                                  samples=cached[1] if cached else None, fixed=True)

    if cached is None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        try:
            with tmp.open('wb') as h:
                np.savez_compressed(h, metadata=signature, ownership=plan['ownership'], drug_groups=plan['drug_groups'],
                                    statistics=json.dumps(plan['statistics']), train_indices=splits[0],
                                    val_indices=splits[1], test_indices=splits[2],
                                    val_samples=val_ds.samples, test_samples=test_ds.samples)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    train_ds = PairRelationDataset(store, splits[0], policy, 0, negative_ratio, train_seed) if include_train else None
    return train_ds, val_ds, test_ds, path
