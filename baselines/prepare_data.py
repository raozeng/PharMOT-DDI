#!/usr/bin/env python3
"""Data preparation, graph featurization, and dataset manifest builder for SOTA DDI baselines."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import (
    BRICS,
    Descriptors,
    EState,
    MACCSkeys,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
    rdPartialCharges,
)
from scipy import sparse
import torch

RDLogger.DisableLog("rdApp.*")

PREPROCESS_SCHEMA = "unipkpd_ddi_processed_v1"
FEATURE_SCHEMA = "v09_unified_pkpd_synergy_v1"

REQUIRED_RAW_FILES = (
    "drugbank.tab",
    "drugbank_knowledge_v1.npz",
    "twosides_top200.csv",
    "twosides_knowledge_v2.npz",
    "twosides_knowledge_v1.npz",
)

ATOM_CATEGORIES = (
    tuple(range(1, 119)),
    tuple(range(7)),
    tuple(range(-3, 4)),
    tuple(range(5)),
    ("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2"),
    ("R", "S", "UNSPECIFIED"),
    tuple(range(7)),
    tuple(range(3)),
)
BOND_CATEGORIES = (
    ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"),
    ("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS"),
)

BASE_NODE_DIM = sum(len(values) + 1 for values in ATOM_CATEGORIES) + 3
ELEC_NODE_DIM = 10
NODE_DIM = BASE_NODE_DIM + ELEC_NODE_DIM

BASE_EDGE_DIM = sum(len(values) + 1 for values in BOND_CATEGORIES) + 2
ELEC_EDGE_DIM = 4
EDGE_DIM = BASE_EDGE_DIM + ELEC_EDGE_DIM

GLOBAL_DESC_DIM = 20
ECFP_BITS = 512
FCFP_BITS = 512
FP_DIM = ECFP_BITS + FCFP_BITS

VIEW0_ECFP_BITS = 1024
VIEW0_FCFP_BITS = 1024
VIEW0_DIM = VIEW0_ECFP_BITS + VIEW0_FCFP_BITS
VIEW1_DIM = 1024 + 1024 + 167

_ECFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=ECFP_BITS, includeChirality=True
)
_FCFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=FCFP_BITS,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)
_VIEW0_ECFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=VIEW0_ECFP_BITS, includeChirality=True
)
_VIEW0_FCFP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=VIEW0_FCFP_BITS,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)
_AP_GEN = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
_TT_GEN = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024)

DRY_RUN_MOLECULES: Tuple[Tuple[str, str], ...] = (
    ("DB_SYN001", "CC(=O)Oc1ccccc1C(=O)O"),
    ("DB_SYN002", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("DB_SYN003", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("DB_SYN004", "CC(=O)Nc1ccc(O)cc1"),
    ("DB_SYN005", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("DB_SYN006", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
    ("DB_SYN007", "CN(C)C(=N)NC(=N)N"),
    ("DB_SYN008", "Cc1ccc(S(=O)(=O)N)cc1"),
    ("DB_SYN009", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("DB_SYN010", "CN1CCC[C@H]1c1cccnc1"),
    ("DB_SYN011", "CC(C)NCC(O)COc1cccc2ccccc12"),
    ("DB_SYN012", "Cc1ncc(C[n+]2csc(CCO)c2C)c(N)n1"),
    ("DB_SYN013", "O=C(O)c1ccccc1O"),
    ("DB_SYN014", "CCN(CC)CCNC(=O)c1ccc(N)cc1"),
    ("DB_SYN015", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
    ("DB_SYN016", "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1"),
    ("DB_SYN017", "O=c1[nH]c(=O)n(C2CC(O)C(CO)O2)cc1F"),
    ("DB_SYN018", "Clc1ccc(C(Cn2ccnc2)OCc2c(Cl)cccc2Cl)c(Cl)c1"),
    ("DB_SYN019", "CC(=O)c1ccc(S(=O)(=O)NC(=O)NC2CCCCC2)cc1"),
    ("DB_SYN020", "CN1CCN(C2=Nc3ccccc3Nc3ccc(Cl)cc32)CC1"),
    ("DB_SYN021", "CCOC(=O)c1ccc(N)cc1"),
    ("DB_SYN022", "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C"),
    ("DB_SYN023", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
    ("DB_SYN024", "CN(C)CCCN1c2ccccc2CCc2ccccc21"),
    ("DB_SYN025", "CC(CS)C(=O)N1CCCC1C(=O)O"),
    ("DB_SYN026", "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC"),
    ("DB_SYN027", "NC(=O)c1cccnc1"),
    ("DB_SYN028", "Cc1ccc(C(=O)Nc2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("DB_SYN029", "CC1(C)OC(=O)C(C)=C1c1ccc(S(C)(=O)=O)cc1"),
    ("DB_SYN030", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1C"),
    ("DB_SYN031", "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nn[nH]n2)cc1"),
    ("DB_SYN032", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
    ("DB_SYN033", "CC(C)c1nc(N(C)S(C)(=O)=O)nc(-c2ccc(F)cc2)c1C=CC(O)CC(O)CC(=O)O"),
    ("DB_SYN034", "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2"),
    ("DB_SYN035", "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O"),
    ("DB_SYN036", "CC(=O)OCC(=O)C1(O)CCC2C3CCC4=CC(=O)CCC4(C)C3C(O)CC21C"),
    ("DB_SYN037", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("DB_SYN038", "CC1=C(C(=O)O)N2C(=O)C(NC(=O)C(N)c3ccccc3)C2SC1"),
    ("DB_SYN039", "CN(C)CC(O)c1ccc(O)c(O)c1"),
    ("DB_SYN040", "CCOc1ccc(NC(=O)C)cc1"),
)

DRY_RUN_RELATION_TEXTS: Tuple[str, ...] = (
    "The metabolism of #Drug2 can be decreased when combined with #Drug1.",
    "The serum concentration of #Drug2 can be increased when it is combined with #Drug1.",
    "The risk or severity of adverse effects can be increased when #Drug1 is combined with #Drug2.",
    "The therapeutic efficacy of #Drug2 can be decreased when used in combination with #Drug1.",
    "The excretion of #Drug2 can be decreased when combined with #Drug1.",
    "#Drug1 may increase the hypotensive activities of #Drug2.",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _one_hot(value, choices) -> List[float]:
    return [float(value == choice) for choice in choices] + [float(value not in choices)]


def _base_atom_features(atom: Chem.Atom) -> List[float]:
    stereo = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else (
        "UNSPECIFIED" if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED else "OTHER"
    )
    values = (
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        str(atom.GetHybridization()),
        stereo,
        atom.GetTotalValence(),
        atom.GetNumRadicalElectrons(),
    )
    result: List[float] = []
    for value, choices in zip(values, ATOM_CATEGORIES):
        result.extend(_one_hot(value, choices))
    return result + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 250.0]


def _base_bond_features(bond: Chem.Bond) -> List[float]:
    return (
        _one_hot(str(bond.GetBondType()), BOND_CATEGORIES[0])
        + _one_hot(str(bond.GetStereo()), BOND_CATEGORIES[1])
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    )


def _clamp_finite(value: float, low: float, high: float, scale: float = 1.0) -> float:
    if not math.isfinite(value):
        return 0.0
    v = value / scale
    return low if v < low else (high if v > high else float(v))


def extract_chemical_motifs(mol: Chem.Mol) -> Tuple[List[int], int]:
    """Partition atoms into connected, graph-isomorphism-invariant chemical motifs."""
    n = mol.GetNumAtoms()
    if n <= 1:
        return [0] * max(n, 1), 1

    cut_bonds = set()
    for (u, v), _ in BRICS.FindBRICSBonds(mol):
        bond = mol.GetBondBetweenAtoms(int(u), int(v))
        if bond is not None and not bond.IsInRing():
            cut_bonds.add((min(int(u), int(v)), max(int(u), int(v))))

    for bond in mol.GetBonds():
        if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE:
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if mol.GetAtomWithIdx(u).IsInRing() != mol.GetAtomWithIdx(v).IsInRing():
                cut_bonds.add((min(u, v), max(u, v)))

    adj: List[List[int]] = [[] for _ in range(n)]
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (min(u, v), max(u, v)) not in cut_bonds:
            adj[u].append(v)
            adj[v].append(u)

    comp_id = [-1] * n
    comp_sizes: List[int] = []
    for start in range(n):
        if comp_id[start] != -1:
            continue
        cid = len(comp_sizes)
        queue = deque([start])
        comp_id[start] = cid
        size = 0
        while queue:
            cur = queue.popleft()
            size += 1
            for nxt in adj[cur]:
                if comp_id[nxt] == -1:
                    comp_id[nxt] = cid
                    queue.append(nxt)
        comp_sizes.append(size)

    for atom_idx in range(n):
        cid = comp_id[atom_idx]
        if comp_sizes[cid] == 1:
            atom = mol.GetAtomWithIdx(atom_idx)
            if atom.GetDegree() == 1:
                neighbor_idx = atom.GetNeighbors()[0].GetIdx()
                target_cid = comp_id[neighbor_idx]
                if target_cid != cid:
                    comp_id[atom_idx] = target_cid
                    comp_sizes[target_cid] += 1
                    comp_sizes[cid] = 0

    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    min_rank_by_comp: Dict[int, int] = {}
    for atom_idx, cid in enumerate(comp_id):
        rank = ranks[atom_idx]
        if cid not in min_rank_by_comp or rank < min_rank_by_comp[cid]:
            min_rank_by_comp[cid] = rank

    ordered_cids = sorted(min_rank_by_comp, key=lambda c: min_rank_by_comp[c])
    remap = {old_cid: new_cid for new_cid, old_cid in enumerate(ordered_cids)}
    motif_ids = [remap[cid] for cid in comp_id]
    return motif_ids, len(ordered_cids)


def _extract_electronic_and_global(
    mol: Chem.Mol,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract electronic/solvation node features, ADME vector, count FPs, and View0/View1 bits."""
    n = mol.GetNumAtoms()
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
        raw_q = [mol.GetAtomWithIdx(i).GetDoubleProp("_GasteigerCharge") for i in range(n)]
    except Exception:
        raw_q = [float("nan")] * n

    q_valid = np.array([1.0 if math.isfinite(v) else 0.0 for v in raw_q], dtype=np.float32)
    q_clean = np.array([_clamp_finite(v, -1.0, 1.0) for v in raw_q], dtype=np.float32)

    try:
        crippen = rdMolDescriptors._CalcCrippenContribs(mol)
    except Exception:
        crippen = [(0.0, 0.0)] * n
    try:
        tpsa_c = list(rdMolDescriptors._CalcTPSAContribs(mol))
    except Exception:
        tpsa_c = [0.0] * n
    try:
        asa_c, _ = rdMolDescriptors._CalcLabuteASAContribs(mol)
        asa_c = list(asa_c)
    except Exception:
        asa_c = [0.0] * n
    try:
        estate = list(EState.EStateIndices(mol))
    except Exception:
        estate = [0.0] * n

    ring_info = mol.GetRingInfo()
    atom_elec = np.zeros((n, ELEC_NODE_DIM), dtype=np.float32)
    for i in range(n):
        atom = mol.GetAtomWithIdx(i)
        z = atom.GetAtomicNum()
        hs = atom.GetTotalNumHs()
        fc = atom.GetFormalCharge()
        logp_i, mr_i = crippen[i] if i < len(crippen) else (0.0, 0.0)
        tpsa_i = tpsa_c[i] if i < len(tpsa_c) else 0.0
        asa_i = asa_c[i] if i < len(asa_c) else 0.0
        es_i = estate[i] if i < len(estate) else 0.0
        is_hbd = 1.0 if (z in (7, 8, 16) and hs > 0) else 0.0
        is_hba = 1.0 if (z in (7, 8, 9) and fc <= 0) else 0.0
        min_ring = 0.0
        if atom.IsInRing():
            for rsize in range(3, 9):
                if ring_info.IsAtomInRingOfSize(i, rsize):
                    min_ring = rsize / 8.0
                    break
            else:
                min_ring = 1.0
        atom_elec[i] = (
            q_clean[i],
            q_valid[i],
            _clamp_finite(logp_i, -3.0, 3.0, scale=2.0),
            _clamp_finite(mr_i, 0.0, 3.0, scale=10.0),
            _clamp_finite(tpsa_i, 0.0, 3.0, scale=30.0),
            _clamp_finite(asa_i, 0.0, 3.0, scale=10.0),
            _clamp_finite(es_i, -3.0, 3.0, scale=10.0),
            is_hbd,
            is_hba,
            min_ring,
        )

    try:
        qed_val = float(QED.qed(mol))
        if not math.isfinite(qed_val):
            qed_val = 0.5
    except Exception:
        qed_val = 0.5

    formal_charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    valid_qs = q_clean[q_valid > 0.5]
    q_mean = float(valid_qs.mean()) if valid_qs.size else 0.0
    q_max = float(valid_qs.max()) if valid_qs.size else 0.0
    q_min = float(valid_qs.min()) if valid_qs.size else 0.0
    q_std = float(valid_qs.std()) if valid_qs.size else 0.0

    mol_desc = np.array(
        [
            math.log1p(max(0.0, Descriptors.MolWt(mol))) / 7.0,
            _clamp_finite(Descriptors.MolLogP(mol), -2.5, 2.5, scale=4.0),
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
            _clamp_finite(float(formal_charge), -2.0, 2.0, scale=3.0),
            qed_val,
            q_mean,
            q_max,
            q_min,
            q_std,
        ],
        dtype=np.float32,
    )
    mol_desc = np.nan_to_num(mol_desc, nan=0.0, posinf=0.0, neginf=0.0)

    ecfp = np.log1p(_ECFP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    fcfp = np.log1p(_FCFP_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    mol_fp = np.concatenate([ecfp, fcfp], axis=0)

    v0_e = _VIEW0_ECFP_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    v0_f = _VIEW0_FCFP_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    view0_bits = np.concatenate([v0_e, v0_f], axis=0)

    ap = _AP_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    tt = _TT_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    mc = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
    view1_bits = np.concatenate([ap, tt, mc], axis=0)
    return atom_elec, q_clean, mol_desc, mol_fp, view0_bits, view1_bits


def featurize_molecule(smiles: str) -> dict:
    """Featurize one SMILES string into pure numpy/torch-compatible graph & fingerprint arrays."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return {
            "x": np.zeros((1, NODE_DIM), dtype=np.float32),
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "edge_attr": np.zeros((0, EDGE_DIM), dtype=np.float32),
            "motif_id": np.zeros((1,), dtype=np.int64),
            "num_motifs": 1,
            "mol_desc": np.zeros((GLOBAL_DESC_DIM,), dtype=np.float32),
            "mol_fp": np.zeros((FP_DIM,), dtype=np.float32),
            "view0_bits": np.zeros((VIEW0_DIM,), dtype=np.uint8),
            "view1_bits": np.zeros((VIEW1_DIM,), dtype=np.uint8),
            "valid_smiles": False,
        }

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    motif_ids, num_motifs = extract_chemical_motifs(mol)
    atom_elec, q_clean, mol_desc, mol_fp, view0_bits, view1_bits = _extract_electronic_and_global(mol)

    base_x = np.asarray([_base_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    x = np.concatenate([base_x, atom_elec], axis=1).astype(np.float32)

    edges: List[List[int]] = []
    attrs: List[List[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        base_b = _base_bond_features(bond)
        dq = float(min(2.0, abs(float(q_clean[i]) - float(q_clean[j]))))
        qprod = float(max(-1.0, min(1.0, float(q_clean[i]) * float(q_clean[j]))))
        is_rot = float(
            (not bond.IsInRing())
            and bond.GetBondType() == Chem.BondType.SINGLE
            and mol.GetAtomWithIdx(i).GetDegree() > 1
            and mol.GetAtomWithIdx(j).GetDegree() > 1
        )
        same_m = float(motif_ids[i] == motif_ids[j])
        feat = base_b + [dq, qprod, is_rot, same_m]
        edges += [[i, j], [j, i]]
        attrs += [feat, feat]

    edge_index = (
        np.asarray(edges, dtype=np.int64).T.copy()
        if edges
        else np.zeros((2, 0), dtype=np.int64)
    )
    edge_attr = (
        np.asarray(attrs, dtype=np.float32)
        if attrs
        else np.zeros((0, EDGE_DIM), dtype=np.float32)
    )
    return {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "motif_id": np.asarray(motif_ids, dtype=np.int64),
        "num_motifs": int(num_motifs),
        "mol_desc": mol_desc,
        "mol_fp": mol_fp,
        "view0_bits": view0_bits,
        "view1_bits": view1_bits,
        "valid_smiles": True,
    }


def load_raw_triples(path: Path, dataset: str) -> dict:
    """Read 100% untruncated drugbank.tab or twosides_top200.csv with exact deduplication."""
    if dataset not in {"drugbank", "twosides"}:
        raise ValueError("dataset must be drugbank or twosides")
    delimiter = "\t" if dataset == "drugbank" else ","
    symmetric = dataset == "twosides"

    drug_to_idx: Dict[str, int] = {}
    smiles: List[str] = []
    triples: List[Tuple[int, int, int]] = []
    relation_text: Dict[int, str] = {}
    pair_relations: Dict[Tuple[int, int], set] = defaultdict(set)
    raw_rows = 0
    duplicate_rows = 0

    def get_drug(drug_id: str, smi: str) -> int:
        if drug_id not in drug_to_idx:
            drug_to_idx[drug_id] = len(smiles)
            smiles.append(smi)
        return drug_to_idx[drug_id]

    with path.open("r", encoding="utf-8", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            raw_rows += 1
            if dataset == "drugbank":
                a_id, b_id = row["ID1"].strip('"'), row["ID2"].strip('"')
                a_smi, b_smi = row["X1"].strip('"'), row["X2"].strip('"')
                relation = int(row["Y"]) - 1
                relation_text.setdefault(relation, row.get("Map", ""))
            else:
                a_id, b_id = row["Drug1_ID"], row["Drug2_ID"]
                a_smi, b_smi = row["Drug1"], row["Drug2"]
                relation = int(row["New Y"])
            a, b = get_drug(a_id, a_smi), get_drug(b_id, b_smi)
            if symmetric and a > b:
                a, b = b, a
            key = (a, b)
            if relation in pair_relations[key]:
                duplicate_rows += 1
                continue
            pair_relations[key].add(relation)
            triples.append((a, b, relation))

    positives = np.asarray(triples, dtype=np.int64)
    unordered_pairs = np.unique(np.sort(positives[:, :2], axis=1), axis=0)
    num_relations = int(positives[:, 2].max()) + 1 if len(positives) > 0 else 0
    return {
        "drug_ids": list(drug_to_idx.keys()),
        "smiles": smiles,
        "positives": positives,
        "relation_text": relation_text,
        "symmetric": symmetric,
        "num_drugs": len(smiles),
        "num_relations": num_relations,
        "num_positives": int(len(positives)),
        "num_unordered_pairs": int(len(unordered_pairs)),
        "raw_rows": int(raw_rows),
        "duplicate_rows": int(duplicate_rows),
    }


def compute_fivefold_splits(
    positives: np.ndarray,
    num_drugs: int,
    symmetric: bool,
    mode: str,
    split_seed: int = 42,
    val_fraction: float = 0.2,
) -> Dict[int, dict]:
    """Compute exact 5-fold split indices matching PharMOT-DDI's split_triples() bit-for-bit."""
    if mode not in {"warm", "one_cold", "two_cold"}:
        raise ValueError(f"Unknown split mode: {mode}")
    if symmetric and mode != "warm":
        raise ValueError("TWOSIDES evaluates warm (unordered-pair 5-fold CV) only")

    if mode == "warm":
        units, inverse = np.unique(np.sort(positives[:, :2], axis=1), axis=0, return_inverse=True)
    else:
        units = np.unique(positives[:, :2])
        inverse = None
    if len(units) < 5:
        raise ValueError("Five-fold evaluation requires at least five split units")

    shuffled = list(range(len(units)))
    random.Random(split_seed).shuffle(shuffled)
    outer = np.array_split(np.asarray(shuffled, dtype=np.int64), 5)

    num_relations = int(positives[:, 2].max()) + 1
    folds_out: Dict[int, dict] = {}
    for fold in range(1, 6):
        test_units = outer[fold - 1]
        development = [int(i) for block, indices in enumerate(outer) if block != fold - 1 for i in indices]
        random.Random(split_seed + 1009 * fold).shuffle(development)
        n_val = max(1, int(len(development) * val_fraction))
        if n_val >= len(development):
            raise ValueError("No training units left after inner validation split")

        labels = np.zeros(len(units), dtype=np.int8)
        labels[test_units] = 2
        labels[development[:n_val]] = 1
        assignment = np.full(len(positives), -1, dtype=np.int8)

        if mode == "warm":
            assignment[:] = labels[inverse]
            train_idx = np.flatnonzero(assignment == 0)
            seen = np.unique(positives[train_idx, :2])
            valid = np.isin(positives[:, 0], seen) & np.isin(positives[:, 1], seen)
            dropped_val = int(np.sum((assignment == 1) & ~valid))
            dropped_test = int(np.sum((assignment == 2) & ~valid))
            assignment[(assignment != 0) & ~valid] = -1
            ownership = np.column_stack((units, labels)).astype(np.int32)
            drug_groups = np.empty((0, 2), dtype=np.int32)
        else:
            drug_labels = np.full(num_drugs, -1, dtype=np.int8)
            drug_labels[units] = labels
            a, b = drug_labels[positives[:, 0]], drug_labels[positives[:, 1]]
            assignment[(a == 0) & (b == 0)] = 0
            seen = np.unique(positives[assignment == 0, :2])
            actual_seen_a = np.isin(positives[:, 0], seen)
            actual_seen_b = np.isin(positives[:, 1], seen)
            dropped_val = dropped_test = 0
            for part in (1, 2):
                if mode == "one_cold":
                    nominal = ((a == 0) & (b == part)) | ((b == 0) & (a == part))
                    valid = ((b == part) & actual_seen_a) | ((a == part) & actual_seen_b)
                    if part == 1:
                        dropped_val = int(np.sum(nominal & ~valid))
                    else:
                        dropped_test = int(np.sum(nominal & ~valid))
                else:
                    valid = (a == part) & (b == part)
                assignment[valid] = part
            ownership = np.empty((0, 3), dtype=np.int32)
            drug_groups = np.column_stack((units, labels)).astype(np.int32)

        splits = tuple(np.flatnonzero(assignment == part).astype(np.int32) for part in range(3))
        statistics = {
            "fold": fold,
            "folds": 5,
            "unit": "unordered_pair" if mode == "warm" else "drug",
            "unit_counts": [int(np.sum(labels == p)) for p in range(3)],
            "positive_counts": [int(len(x)) for x in splits],
            "excluded_positives": int(np.sum(assignment < 0)),
            "excluded_val_unseen_endpoint": dropped_val,
            "excluded_test_unseen_endpoint": dropped_test,
            "actual_training_drugs": int(len(seen)),
            "validation_fraction_of_development": val_fraction,
            "active_relations_per_split": [
                int(np.sum(np.bincount(positives[x, 2], minlength=num_relations) > 0))
                for x in splits
            ],
        }
        if symmetric:
            statistics["twosides_neg_mode"] = "pair_free"

        folds_out[fold] = {
            "train_indices": torch.from_numpy(splits[0]),
            "val_indices": torch.from_numpy(splits[1]),
            "test_indices": torch.from_numpy(splits[2]),
            "ownership": torch.from_numpy(ownership),
            "drug_groups": torch.from_numpy(drug_groups),
            "statistics": statistics,
        }
    return folds_out


def verify_knowledge_bank(kb_path: Path, drug_ids: Sequence[str]) -> dict:
    """Validate single-drug knowledge bank NPZ integrity, coverage, and zero pair leakage."""
    with np.load(kb_path, allow_pickle=False) as kb:
        meta = json.loads(str(kb["metadata"].item()))
        if meta.get("contains_ddi_pairs", True):
            raise ValueError(f"Refusing knowledge bank containing pair-level DDI edges: {kb_path.name}")
        kb_ids = kb["drug_ids"].tolist()
        id_set = set(kb_ids)
        missing = [did for did in drug_ids if did not in id_set]
        if missing:
            raise ValueError(f"{kb_path.name} is missing {len(missing)} drug IDs (e.g., {missing[:3]})")
        cb = kb["chemberta_emb"]
        hp = kb["has_pharma"].astype(bool)
        p_shape = tuple(int(x) for x in kb["pharma_shape"])
        nnz = int(len(kb["pharma_data"]))
        covered = int(hp.sum())
        total = int(len(hp))
        return {
            "file": kb_path.name,
            "sha256": sha256_file(kb_path),
            "contains_ddi_pairs": False,
            "schema": meta.get("schema", ""),
            "num_drugs": total,
            "chemberta_dim": int(cb.shape[1]),
            "pharma_covered_drugs": covered,
            "pharma_coverage_ratio": round(covered / max(total, 1), 6),
            "pharma_vocab_size": int(p_shape[1]),
            "pharma_nnz": nnz,
            "exact_id_order_match": kb_ids == list(drug_ids),
            "sources": meta.get("sources", []),
        }


def pack_all_molecules(smiles_list: Sequence[str]) -> Tuple[dict, dict]:
    """Featurize 100% of drugs into compact packed PyTorch tensors + RDKit validation statistics."""
    n_drugs = len(smiles_list)
    node_ofs = np.zeros(n_drugs, dtype=np.int64)
    node_cnt = np.zeros(n_drugs, dtype=np.int64)
    edge_ofs = np.zeros(n_drugs, dtype=np.int64)
    edge_cnt = np.zeros(n_drugs, dtype=np.int64)
    num_motifs = np.ones(n_drugs, dtype=np.int64)
    valid_smiles = np.zeros(n_drugs, dtype=np.bool_)
    mol_desc = np.zeros((n_drugs, GLOBAL_DESC_DIM), dtype=np.float32)
    mol_fp = np.zeros((n_drugs, FP_DIM), dtype=np.float32)
    view0_bits = np.zeros((n_drugs, VIEW0_DIM), dtype=np.uint8)
    view1_bits = np.zeros((n_drugs, VIEW1_DIM), dtype=np.uint8)

    xs: List[np.ndarray] = []
    e_idx: List[np.ndarray] = []
    e_attr: List[np.ndarray] = []
    m_ids: List[np.ndarray] = []
    n_cur = 0
    e_cur = 0

    for did, smi in enumerate(smiles_list):
        feat = featurize_molecule(smi)
        nn_i = int(feat["x"].shape[0])
        ne_i = int(feat["edge_index"].shape[1])
        node_ofs[did] = n_cur
        node_cnt[did] = nn_i
        edge_ofs[did] = e_cur
        edge_cnt[did] = ne_i
        num_motifs[did] = int(feat["num_motifs"])
        valid_smiles[did] = bool(feat["valid_smiles"])
        mol_desc[did] = feat["mol_desc"]
        mol_fp[did] = feat["mol_fp"]
        view0_bits[did] = feat["view0_bits"]
        view1_bits[did] = feat["view1_bits"]
        xs.append(feat["x"])
        e_idx.append(feat["edge_index"])
        e_attr.append(feat["edge_attr"])
        m_ids.append(feat["motif_id"])
        n_cur += nn_i
        e_cur += ne_i

    packed = {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)),
        "edge_index": torch.from_numpy(
            np.concatenate(e_idx, axis=1) if e_cur > 0 else np.zeros((2, 0), dtype=np.int64)
        ),
        "edge_attr": torch.from_numpy(
            np.concatenate(e_attr, axis=0) if e_cur > 0 else np.zeros((0, EDGE_DIM), dtype=np.float32)
        ),
        "motif_id": torch.from_numpy(np.concatenate(m_ids, axis=0)),
        "node_ofs": torch.from_numpy(node_ofs),
        "node_cnt": torch.from_numpy(node_cnt),
        "edge_ofs": torch.from_numpy(edge_ofs),
        "edge_cnt": torch.from_numpy(edge_cnt),
        "num_motifs": torch.from_numpy(num_motifs),
        "mol_desc": torch.from_numpy(mol_desc),
        "mol_fp": torch.from_numpy(mol_fp),
        "view0_bits": torch.from_numpy(view0_bits),
        "view1_bits": torch.from_numpy(view1_bits),
        "valid_smiles": torch.from_numpy(valid_smiles),
    }

    n_valid = int(valid_smiles.sum())
    stats = {
        "total_drugs": n_drugs,
        "valid_smiles": n_valid,
        "invalid_smiles": int(n_drugs - n_valid),
        "valid_smiles_ratio": round(n_valid / max(n_drugs, 1), 6),
        "total_atoms": int(n_cur),
        "total_directed_edges": int(e_cur),
        "mean_atoms_per_drug": round(n_cur / max(n_drugs, 1), 3),
        "mean_motifs_per_drug": round(float(num_motifs.mean()), 3),
        "max_motifs_per_drug": int(num_motifs.max()),
        "node_dim": NODE_DIM,
        "edge_dim": EDGE_DIM,
        "global_desc_dim": GLOBAL_DESC_DIM,
        "fp_dim": FP_DIM,
        "view0_dim": VIEW0_DIM,
        "view1_dim": VIEW1_DIM,
    }
    return packed, stats


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def create_synthetic_dry_run_raw(raw_dir: Path, seed: int = 42) -> None:
    """Create tiny valid SMILES raw datasets and single-drug knowledge banks inside an isolated dry-run dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    drug_ids = [d for d, _ in DRY_RUN_MOLECULES]
    smiles = [s for _, s in DRY_RUN_MOLECULES]
    n_drugs = len(drug_ids)

    db_path = raw_dir / "drugbank.tab"
    db_triples = set()
    for i in range(n_drugs):
        partners = [j for j in range(n_drugs) if j != i]
        rng.shuffle(partners)
        for j in partners[:8]:
            rel = rng.randrange(len(DRY_RUN_RELATION_TEXTS))
            db_triples.add((i, j, rel))
    for rel in range(len(DRY_RUN_RELATION_TEXTS)):
        for offset in range(6):
            a = (rel * 5 + offset) % n_drugs
            b = (a + offset + 1) % n_drugs
            if a != b:
                db_triples.add((a, b, rel))

    with db_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["ID1", "ID2", "Y", "Map", "X1", "X2"])
        for a, b, rel in sorted(db_triples):
            writer.writerow([
                drug_ids[a],
                drug_ids[b],
                rel + 1,
                DRY_RUN_RELATION_TEXTS[rel],
                smiles[a],
                smiles[b],
            ])

    ts_n = 32
    ts_ids = drug_ids[:ts_n]
    ts_smiles = smiles[:ts_n]
    ts_path = raw_dir / "twosides_top200.csv"
    all_pairs = [(i, j) for i in range(ts_n) for j in range(i + 1, ts_n)]
    rng.shuffle(all_pairs)
    active_pairs = sorted(all_pairs[:90])
    ts_rows = []
    for idx_p, (a, b) in enumerate(active_pairs):
        k_rels = 2 + (idx_p % 3)
        rels = sorted(rng.sample(range(6), k_rels))
        for rel in rels:
            ts_rows.append((a, b, rel))

    with ts_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Drug1_ID", "Drug1", "Drug2_ID", "Drug2", "Y", "New Y"])
        for a, b, rel in ts_rows:
            writer.writerow([ts_ids[a], ts_smiles[a], ts_ids[b], ts_smiles[b], f"SE_{rel:03d}", rel])

    def _write_kb(out_path: Path, ids: Sequence[str], vocab_size: int, cover_ratio: float, schema_name: str, src_sha: str) -> None:
        n = len(ids)
        cb = np_rng.normal(0.0, 1.0, size=(n, 384)).astype(np.float32)
        n_cov = max(1, int(round(n * cover_ratio)))
        has_ph = np.zeros(n, dtype=bool)
        has_ph[:n_cov] = True
        np_rng.shuffle(has_ph)
        rows_i, cols_j, vals = [], [], []
        for idx in range(n):
            if has_ph[idx]:
                chosen = np_rng.choice(vocab_size, size=min(6, vocab_size), replace=False)
                for c in sorted(int(x) for x in chosen):
                    rows_i.append(idx)
                    cols_j.append(c)
                    vals.append(float(np_rng.uniform(0.5, 2.0)))
        csr = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (rows_i, cols_j)),
            shape=(n, vocab_size),
            dtype=np.float32,
        )
        meta = {
            "chemberta_dim": 384,
            "chemberta_model": "synthetic_dry_run_chemberta_384d",
            "contains_ddi_pairs": False,
            "num_drugs": n,
            "pharma_covered_drugs": int(has_ph.sum()),
            "pharma_vocab_size": vocab_size,
            "schema": schema_name,
            "source_sha256": src_sha,
            "sources": ["Synthetic dry-run single-drug features (contains_ddi_pairs=False)"],
        }
        np.savez_compressed(
            out_path,
            metadata=np.asarray(json.dumps(meta, sort_keys=True)),
            drug_ids=np.asarray(ids),
            chemberta_emb=cb,
            has_pharma=has_ph,
            pharma_data=csr.data.astype(np.float32),
            pharma_indices=csr.indices.astype(np.int32),
            pharma_indptr=csr.indptr.astype(np.int32),
            pharma_shape=np.asarray(csr.shape, dtype=np.int64),
        )

    _write_kb(
        raw_dir / "drugbank_knowledge_v1.npz",
        drug_ids,
        vocab_size=48,
        cover_ratio=0.90,
        schema_name="drugbank_dry_run_single_drug_kb_v1",
        src_sha=sha256_file(db_path),
    )
    _write_kb(
        raw_dir / "twosides_knowledge_v2.npz",
        ts_ids,
        vocab_size=40,
        cover_ratio=0.75,
        schema_name="twosides_dry_run_single_drug_kb_v2",
        src_sha=sha256_file(ts_path),
    )
    _write_kb(
        raw_dir / "twosides_knowledge_v1.npz",
        ts_ids,
        vocab_size=40,
        cover_ratio=0.75,
        schema_name="twosides_dry_run_single_drug_kb_v1",
        src_sha=sha256_file(ts_path),
    )


def verify_local_raw_files(raw_dir: Path) -> Dict[str, dict]:
    """Verify all bundled raw benchmark datasets and single-drug knowledge banks exist locally."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    report: Dict[str, dict] = {}
    missing = []
    for fname in REQUIRED_RAW_FILES:
        fpath = raw_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            missing.append(fname)
            continue
        digest = sha256_file(fpath)
        entry = {
            "file": fname,
            "relative_path": f"./data/raw/{fname}",
            "size_bytes": int(fpath.stat().st_size),
            "size_mb": round(fpath.stat().st_size / (1024 * 1024), 3),
            "sha256": digest,
        }
        if fname.endswith(".npz"):
            with np.load(fpath, allow_pickle=False) as kb:
                meta = json.loads(str(kb["metadata"].item()))
                if meta.get("contains_ddi_pairs", True):
                    raise ValueError(f"Knowledge file {fname} failed single-drug audit (contains_ddi_pairs != False)")
                entry["contains_ddi_pairs"] = False
                entry["num_drugs"] = int(len(kb["drug_ids"]))
                entry["chemberta_dim"] = int(kb["chemberta_emb"].shape[1])
                entry["pharma_covered_drugs"] = int(kb["has_pharma"].astype(bool).sum())
                entry["pharma_vocab_size"] = int(kb["pharma_shape"][1])
                entry["pharma_nnz"] = int(len(kb["pharma_data"]))
        report[fname] = entry

    if missing:
        raise FileNotFoundError(
            f"Missing required local raw file(s) in {raw_dir}: {missing}. "
            "Datasets must be bundled locally in ./data/raw/ for offline GPU server execution."
        )
    return report


def can_resume_skip(processed_dir: Path, raw_report: Dict[str, dict], mode: str) -> Tuple[bool, str]:
    """Check whether verified, matching processed .pt tensors and dataset_manifest.json already exist."""
    manifest_path = processed_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        return False, "dataset_manifest.json absent"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"manifest unreadable: {exc}"

    if manifest.get("schema") != PREPROCESS_SCHEMA or manifest.get("mode") != mode:
        return False, f"schema/mode mismatch ({manifest.get('schema')}/{manifest.get('mode')})"

    ds_list = manifest.get("datasets", [])
    if len(ds_list) < 2:
        return False, "incomplete dataset list in manifest"

    for ds_info in ds_list:
        pt_path = processed_dir / str(ds_info.get("file", ""))
        if not pt_path.is_file() or pt_path.stat().st_size < 1024:
            return False, f"missing or empty {pt_path.name}"
        raw_fname = ds_info.get("raw_file")
        kb_fname = ds_info.get("knowledge_bank", {}).get("file")
        if raw_fname not in raw_report or raw_report[raw_fname]["sha256"] != ds_info.get("raw_sha256"):
            return False, f"raw SHA-256 changed for {raw_fname}"
        if kb_fname not in raw_report or raw_report[kb_fname]["sha256"] != ds_info.get("knowledge_bank", {}).get("sha256"):
            return False, f"knowledge bank SHA-256 changed for {kb_fname}"
        t_c = int(ds_info.get("tensor_compounds", 0))
        t_i = int(ds_info.get("tensor_interactions", 0))
        exp_c = int(ds_info.get("table1_compounds", 0))
        exp_i = int(ds_info.get("table1_active", 0)) + int(ds_info.get("table1_inactive", 0))
        if t_c != exp_c or t_i != exp_i or t_c <= 0 or t_i <= 0:
            return False, f"count mismatch in {ds_info.get('dataset_name')}"
    return True, "all processed .pt tensors and SHA-256 digests verified"


def process_single_dataset(
    dataset_name: str,
    raw_file: Path,
    kb_file: Path,
    processed_dir: Path,
    split_seed: int,
    val_fraction: float,
    mode: str,
) -> dict:
    """Process one dataset (100% untruncated) into processed/<dataset_name>.pt and return manifest entry."""
    t0 = time.time()
    print(f"[{dataset_name}] Loading 100% untruncated raw triples from {raw_file} ...", flush=True)
    raw_data = load_raw_triples(raw_file, dataset=dataset_name)
    raw_sha = sha256_file(raw_file)

    print(
        f"[{dataset_name}] Loaded {raw_data['num_drugs']} drugs | "
        f"{raw_data['num_relations']} relations | "
        f"{raw_data['num_positives']:,} unique positives "
        f"({raw_data['num_unordered_pairs']:,} unordered pairs, "
        f"{raw_data['duplicate_rows']:,} duplicates removed).",
        flush=True,
    )

    kb_info = verify_knowledge_bank(kb_file, raw_data["drug_ids"])
    print(
        f"[{dataset_name}] Verified single-drug KB {kb_info['file']}: "
        f"ChemBERTa={kb_info['chemberta_dim']}d, "
        f"pharma={kb_info['pharma_covered_drugs']}/{kb_info['num_drugs']} "
        f"({kb_info['pharma_coverage_ratio'] * 100:.2f}%), "
        f"vocab={kb_info['pharma_vocab_size']}, contains_ddi_pairs=False.",
        flush=True,
    )

    print(f"[{dataset_name}] Extracting electronic graphs, BRICS motifs, ADME & multi-scale FPs ...", flush=True)
    packed_graphs, mol_stats = pack_all_molecules(raw_data["smiles"])
    print(
        f"[{dataset_name}] Featurized {mol_stats['total_drugs']} drugs "
        f"(valid SMILES: {mol_stats['valid_smiles']}/{mol_stats['total_drugs']}, "
        f"atoms: {mol_stats['total_atoms']:,}, edges: {mol_stats['total_directed_edges']:,}, "
        f"mean motifs: {mol_stats['mean_motifs_per_drug']:.2f}).",
        flush=True,
    )

    split_modes = ("warm", "one_cold", "two_cold") if dataset_name == "drugbank" else ("warm",)
    splits_payload: Dict[str, Dict[int, dict]] = {}
    splits_summary: Dict[str, dict] = {}
    for smode in split_modes:
        fold_map = compute_fivefold_splits(
            positives=raw_data["positives"],
            num_drugs=raw_data["num_drugs"],
            symmetric=raw_data["symmetric"],
            mode=smode,
            split_seed=split_seed,
            val_fraction=val_fraction,
        )
        splits_payload[smode] = fold_map
        splits_summary[smode] = {
            f"fold_{f}": fold_map[f]["statistics"] for f in range(1, 6)
        }
        f1_counts = fold_map[1]["statistics"]["positive_counts"]
        print(
            f"[{dataset_name}] Deterministic 5-fold '{smode}' split ready "
            f"(fold 1 train/val/test positives: {f1_counts[0]:,} / {f1_counts[1]:,} / {f1_counts[2]:,}).",
            flush=True,
        )

    out_pt = processed_dir / f"{dataset_name}.pt"
    payload = {
        "schema": PREPROCESS_SCHEMA,
        "feature_schema": FEATURE_SCHEMA,
        "mode": mode,
        "dataset": dataset_name,
        "symmetric": raw_data["symmetric"],
        "raw_file": raw_file.name,
        "raw_sha256": raw_sha,
        "knowledge_bank_file": kb_file.name,
        "knowledge_bank_sha256": kb_info["sha256"],
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "drug_ids": raw_data["drug_ids"],
        "smiles": raw_data["smiles"],
        "relation_text": raw_data["relation_text"],
        "num_drugs": raw_data["num_drugs"],
        "num_relations": raw_data["num_relations"],
        "num_positives": raw_data["num_positives"],
        "num_unordered_pairs": raw_data["num_unordered_pairs"],
        "positives": torch.from_numpy(raw_data["positives"].astype(np.int32)),
        "graphs": packed_graphs,
        "mol_stats": mol_stats,
        "splits": splits_payload,
    }
    atomic_torch_save(payload, out_pt)
    pt_size_mb = round(out_pt.stat().st_size / (1024 * 1024), 3)
    elapsed = round(time.time() - t0, 2)
    print(f"[{dataset_name}] Saved {out_pt} ({pt_size_mb:.2f} MB) in {elapsed:.2f}s.", flush=True)

    return {
        "dataset_name": dataset_name,
        "file": out_pt.name,
        "size_mb": pt_size_mb,
        "sha256": sha256_file(out_pt),
        "raw_file": raw_file.name,
        "raw_sha256": raw_sha,
        "symmetric": raw_data["symmetric"],
        "num_drugs": raw_data["num_drugs"],
        "num_relations": raw_data["num_relations"],
        "num_positives": raw_data["num_positives"],
        "num_unordered_pairs": raw_data["num_unordered_pairs"],
        "raw_rows": raw_data["raw_rows"],
        "duplicate_rows_removed": raw_data["duplicate_rows"],
        "tensor_compounds": raw_data["num_drugs"],
        "table1_compounds": raw_data["num_drugs"],
        "tensor_proteins": 0,
        "table1_proteins": 0,
        "tensor_relations": raw_data["num_relations"],
        "table1_relations": raw_data["num_relations"],
        "tensor_interactions": raw_data["num_positives"],
        "table1_active": raw_data["num_positives"],
        "table1_inactive": 0,
        "truncated": False,
        "knowledge_bank": kb_info,
        "mol_stats": mol_stats,
        "split_modes": list(split_modes),
        "splits_summary": splits_summary,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify bundled DDI datasets and pre-process 100%-untruncated tensors for PharMOT-DDI."
    )
    parser.add_argument(
        "--download-local",
        action="store_true",
        help="Verify bundled raw datasets and single-drug knowledge banks in ./data/raw/ and print SHA-256 digests.",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "dry-run"),
        default="full",
        help="Preprocessing mode: 'full' (100% untruncated real datasets) or 'dry-run' (isolated synthetic smoke test).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data"),
        help="Base data directory containing raw/ and processed/ (auto-isolated to ./data_dry_run in --mode dry-run if left at ./data).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="",
        help="Optional explicit raw directory override (defaults to <data-dir>/raw).",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="",
        help="Optional explicit processed directory override (defaults to <data-dir>/processed).",
    )
    parser.add_argument("--split-seed", type=int, default=42, help="Outer 5-fold split seed (default: 42).")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Inner validation fraction of development units (default: 0.2).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-generate processed .pt files even when verified outputs already exist.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    data_dir = Path(args.data_dir)
    if args.mode == "dry-run" and str(args.data_dir).rstrip("/") in {"./data", "data"}:
        data_dir = Path("./data_dry_run")

    raw_dir = Path(args.raw_dir) if args.raw_dir else (data_dir / "raw")
    processed_dir = Path(args.processed_dir) if args.processed_dir else (data_dir / "processed")

    if args.download_local:
        print(f"Checking bundled offline datasets in {raw_dir} ...", flush=True)
        raw_report = verify_local_raw_files(raw_dir)
        print("=" * 78)
        print("LOCAL BUNDLED RAW DATASETS & SINGLE-DRUG KNOWLEDGE BANKS (ZERO NETWORK NEEDED)")
        print("=" * 78)
        for fname, info in raw_report.items():
            extra = ""
            if fname.endswith(".npz"):
                extra = (
                    f" | drugs={info['num_drugs']}, cb={info['chemberta_dim']}d, "
                    f"pharma={info['pharma_covered_drugs']}/{info['num_drugs']}, "
                    f"vocab={info['pharma_vocab_size']}, ddi_pairs=False"
                )
            print(f"  [OK] {fname:<28s} {info['size_mb']:7.2f} MB | sha256={info['sha256']}{extra}")
        print("=" * 78)
        return 0

    if args.mode == "dry-run":
        if processed_dir.resolve() == Path("./data/processed").resolve():
            raise RuntimeError("Refusing to run dry-run inside ./data/processed/; pass an isolated --data-dir.")
        print(f"[DRY-RUN] Creating isolated synthetic valid-SMILES datasets in {raw_dir} ...", flush=True)
        create_synthetic_dry_run_raw(raw_dir, seed=args.split_seed)

    raw_report = verify_local_raw_files(raw_dir)

    if not args.force and args.mode == "full":
        skip, reason = can_resume_skip(processed_dir, raw_report, mode=args.mode)
        if skip:
            print(f"[RESUME-SKIP] Verified {args.mode} processed datasets already present in {processed_dir} ({reason}).")
            return 0

    processed_dir.mkdir(parents=True, exist_ok=True)
    datasets_entries = [
        process_single_dataset(
            dataset_name="drugbank",
            raw_file=raw_dir / "drugbank.tab",
            kb_file=raw_dir / "drugbank_knowledge_v1.npz",
            processed_dir=processed_dir,
            split_seed=args.split_seed,
            val_fraction=args.val_fraction,
            mode=args.mode,
        ),
        process_single_dataset(
            dataset_name="twosides",
            raw_file=raw_dir / "twosides_top200.csv",
            kb_file=raw_dir / "twosides_knowledge_v2.npz",
            processed_dir=processed_dir,
            split_seed=args.split_seed,
            val_fraction=args.val_fraction,
            mode=args.mode,
        ),
    ]

    manifest = {
        "schema": PREPROCESS_SCHEMA,
        "feature_schema": FEATURE_SCHEMA,
        "framework_name": "PharMOT-DDI",
        "mode": args.mode,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
        "split_seed": args.split_seed,
        "val_fraction": args.val_fraction,
        "truncated": False if args.mode == "full" else True,
        "raw_files": raw_report,
        "datasets": datasets_entries,
    }
    manifest_path = processed_dir / "dataset_manifest.json"
    atomic_json_save(manifest, manifest_path)
    print(f"[DONE] Wrote verified dataset manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
