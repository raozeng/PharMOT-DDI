"""Unified dataset loader, deterministic five-fold protocols, and fold-restricted graph context for baselines."""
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
from torch.utils.data import Dataset

RDLogger.DisableLog("rdApp.*")

PREPROCESS_SCHEMA = "unipkpd_ddi_processed_v1"
DRUGBANK_KNOWLEDGE_FILE = "drugbank_knowledge_v1.npz"
TWOSIDES_KNOWLEDGE_FILES = ("twosides_knowledge_v2.npz", "twosides_knowledge_v1.npz")
TWOSIDES_DEFAULT_FILE = "twosides_top200.csv"
TWOSIDES_RAW_FILE = "twosides_ge_500.csv"
TWOSIDES_TOP_K = 200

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


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu"):
    """Load local PyTorch tensors/checkpoints safely across PyTorch 2.1 - 2.15+."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class GraphData:
    """Lightweight pure-PyTorch molecular graph / batched graph container."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        if not hasattr(self, "num_graphs"):
            self.num_graphs = 1

    def to(self, device: torch.device | str) -> "GraphData":
        moved = {}
        for k, v in self.__dict__.items():
            moved[k] = v.to(device) if isinstance(v, torch.Tensor) else v
        return GraphData(**moved)


class GraphBatch:
    """Pure-PyTorch graph collator matching torch_geometric.data.Batch attributes."""

    @staticmethod
    def from_data_list(data_list: Sequence[GraphData]) -> GraphData:
        bsz = len(data_list)
        if bsz == 0:
            raise ValueError("Cannot collate an empty list of molecular graphs")

        xs, e_idxs, e_attrs, m_ids, batch_vecs = [], [], [], [], []
        num_motifs_list, mol_descs, mol_fps, drug_ids = [], [], [], []
        node_offset = 0

        for graph_idx, g in enumerate(data_list):
            n_nodes = int(g.x.size(0))
            xs.append(g.x)
            if g.edge_index.numel() > 0:
                e_idxs.append(g.edge_index + node_offset)
                e_attrs.append(g.edge_attr)
            m_ids.append(g.motif_id)
            batch_vecs.append(torch.full((n_nodes,), graph_idx, dtype=torch.long))
            num_motifs_list.append(int(g.num_motifs))
            mol_descs.append(g.mol_desc.view(1, -1))
            mol_fps.append(g.mol_fp.view(1, -1))
            did = (
                g.drug_id.view(-1)
                if isinstance(g.drug_id, torch.Tensor)
                else torch.tensor([int(g.drug_id)], dtype=torch.long)
            )
            drug_ids.append(did)
            node_offset += n_nodes

        edge_index = torch.cat(e_idxs, dim=1) if e_idxs else torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.cat(e_attrs, dim=0) if e_attrs else torch.zeros((0, EDGE_DIM), dtype=torch.float32)

        return GraphData(
            x=torch.cat(xs, dim=0),
            edge_index=edge_index,
            edge_attr=edge_attr,
            motif_id=torch.cat(m_ids, dim=0),
            batch=torch.cat(batch_vecs, dim=0),
            num_graphs=bsz,
            num_motifs=torch.tensor(num_motifs_list, dtype=torch.long),
            mol_desc=torch.cat(mol_descs, dim=0),
            mol_fp=torch.cat(mol_fps, dim=0),
            drug_id=torch.cat(drug_ids, dim=0),
        )


Data = GraphData
Batch = GraphBatch


@dataclass
class TripleStore:
    drug_ids: List[str]
    smiles: List[str]
    positives: np.ndarray
    pair_relations: Dict[Tuple[int, int], set]
    relation_text: Dict[int, str]
    symmetric: bool = False
    raw_sha256: str = ""


@dataclass
class FoldGraphContext:

    dataset: str
    num_drugs: int
    num_relations: int
    num_dir_relations: int
    num_kg_entities: int
    symmetric: bool
    knowledge_source: str
    digest: str
    seen_mask: torch.Tensor
    ddi_pair_src: torch.Tensor
    ddi_pair_dst: torch.Tensor
    ddi_rel_ids: torch.Tensor
    ddi_rel_offsets: torch.Tensor
    ddi_rel_weights: torch.Tensor
    ddi_adj_bin: torch.Tensor
    ddi_adj_norm: torch.Tensor
    kg_bipartite: torch.Tensor
    kg_bipartite_row: torch.Tensor
    has_kg_mask: torch.Tensor
    tiger_kg_ids: torch.Tensor
    tiger_kg_weights: torch.Tensor
    tiger_kg_mask: torch.Tensor
    tiger_ddi_nbrs: torch.Tensor
    tiger_ddi_rels: torch.Tensor
    tiger_ddi_mask: torch.Tensor

    def to(self, device: torch.device | str) -> "FoldGraphContext":
        dev = torch.device(device)
        return FoldGraphContext(
            dataset=self.dataset,
            num_drugs=self.num_drugs,
            num_relations=self.num_relations,
            num_dir_relations=self.num_dir_relations,
            num_kg_entities=self.num_kg_entities,
            symmetric=self.symmetric,
            knowledge_source=self.knowledge_source,
            digest=self.digest,
            seen_mask=self.seen_mask.to(dev),
            ddi_pair_src=self.ddi_pair_src.to(dev),
            ddi_pair_dst=self.ddi_pair_dst.to(dev),
            ddi_rel_ids=self.ddi_rel_ids.to(dev),
            ddi_rel_offsets=self.ddi_rel_offsets.to(dev),
            ddi_rel_weights=self.ddi_rel_weights.to(dev),
            ddi_adj_bin=self.ddi_adj_bin.to(dev),
            ddi_adj_norm=self.ddi_adj_norm.to(dev),
            kg_bipartite=self.kg_bipartite.to(dev),
            kg_bipartite_row=self.kg_bipartite_row.to(dev),
            has_kg_mask=self.has_kg_mask.to(dev),
            tiger_kg_ids=self.tiger_kg_ids.to(dev),
            tiger_kg_weights=self.tiger_kg_weights.to(dev),
            tiger_kg_mask=self.tiger_kg_mask.to(dev),
            tiger_ddi_nbrs=self.tiger_ddi_nbrs.to(dev),
            tiger_ddi_rels=self.tiger_ddi_rels.to(dev),
            tiger_ddi_mask=self.tiger_ddi_mask.to(dev),
        )


def resolve_raw_dir(data_dir: str | Path) -> Path:
    base = Path(data_dir)
    if (base / "raw").is_dir():
        return base / "raw"
    return base


def resolve_processed_path(data_dir: str | Path, dataset: str) -> Path | None:
    base = Path(data_dir)
    for cand in (base / "processed" / f"{dataset}.pt", base / f"{dataset}.pt"):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def ensure_twosides_top200(data_dir: str | Path, top_k: int = TWOSIDES_TOP_K) -> Path:
    """Resolve twosides_top200.csv (or build deterministically from twosides_ge_500.csv if absent)."""
    raw_dir = resolve_raw_dir(data_dir)
    target = raw_dir / TWOSIDES_DEFAULT_FILE
    if target.is_file() and target.stat().st_size > 0:
        return target
    source = raw_dir / TWOSIDES_RAW_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing {target} and source {source}; place twosides_top200.csv in {raw_dir}"
        )
    print(f"Building deterministic {target.name} (Top-{top_k} relations) from {source.name} ...", flush=True)
    pair_counts: Counter = Counter()
    seen_triples = set()
    with source.open("r", encoding="utf-8", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            a, b = row["Drug1_ID"], row["Drug2_ID"]
            rel = int(row["New Y"])
            key = (a, b, rel) if a <= b else (b, a, rel)
            if key not in seen_triples:
                seen_triples.add(key)
                pair_counts[rel] += 1
    del seen_triples

    ranked = sorted(pair_counts.keys(), key=lambda r: (-pair_counts[r], r))[:top_k]
    remap = {old_rel: new_rel for new_rel, old_rel in enumerate(ranked)}

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    written = 0
    written_keys = set()
    try:
        with source.open("r", encoding="utf-8", newline="", errors="replace") as src, \
                temporary.open("w", encoding="utf-8", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.writer(dst, lineterminator="\n")
            writer.writerow(["Drug1_ID", "Drug1", "Drug2_ID", "Drug2", "Y", "New Y"])
            for row in reader:
                old_rel = int(row["New Y"])
                new_rel = remap.get(old_rel)
                if new_rel is None:
                    continue
                a, b = row["Drug1_ID"], row["Drug2_ID"]
                key = (a, b, new_rel) if a <= b else (b, a, new_rel)
                if key in written_keys:
                    continue
                written_keys.add(key)
                writer.writerow([a, row["Drug1"], b, row["Drug2"], row["Y"], new_rel])
                written += 1
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Created {target} | relations={len(remap)} | positives={written}", flush=True)
    return target


def default_data_path(data_dir: str | Path, dataset: str) -> str:
    raw_dir = resolve_raw_dir(data_dir)
    if dataset == "drugbank":
        return str(raw_dir / "drugbank.tab")
    if dataset == "twosides":
        return str(ensure_twosides_top200(raw_dir))
    raise ValueError("dataset must be drugbank or twosides")


def _resolve_knowledge_path(data_dir: str | Path, dataset: str) -> Path | None:
    base = Path(data_dir)
    search_dirs = []
    for d in (base / "raw", base, base.parent / "raw"):
        if d.is_dir() and d not in search_dirs:
            search_dirs.append(d)
    candidates = (DRUGBANK_KNOWLEDGE_FILE,) if dataset == "drugbank" else TWOSIDES_KNOWLEDGE_FILES
    for directory in search_dirs:
        for fname in candidates:
            p = directory / fname
            if p.is_file():
                return p
    return None


def load_processed_dataset(
    data_dir: str | Path,
    dataset: str,
) -> Tuple[TripleStore, dict, dict] | None:
    """Load pre-processed 100%-untruncated .pt bundle from ./data/processed/<dataset>.pt if available."""
    pt_path = resolve_processed_path(data_dir, dataset)
    if pt_path is None:
        return None
    payload = safe_torch_load(pt_path, map_location="cpu")
    if payload.get("schema") != PREPROCESS_SCHEMA or payload.get("dataset") != dataset:
        return None
    positives = payload["positives"].numpy().astype(np.int64, copy=False)
    symmetric = bool(payload["symmetric"])
    pair_relations: Dict[Tuple[int, int], set] = defaultdict(set)
    for a, b, r in positives:
        pair_relations[(int(a), int(b))].add(int(r))
    rel_text = {int(k): str(v) for k, v in payload.get("relation_text", {}).items()}
    store = TripleStore(
        drug_ids=list(payload["drug_ids"]),
        smiles=list(payload["smiles"]),
        positives=positives,
        pair_relations=dict(pair_relations),
        relation_text=rel_text,
        symmetric=symmetric,
        raw_sha256=str(payload.get("raw_sha256", "")),
    )
    return store, payload["graphs"], payload


def _one_hot(value, choices) -> List[float]:
    return [float(value == choice) for choice in choices] + [float(value not in choices)]


def _clamp_finite(value: float, low: float, high: float, scale: float = 1.0) -> float:
    if not math.isfinite(value):
        return 0.0
    v = value / scale
    return low if v < low else (high if v > high else float(v))


def _base_atom_features(atom: Chem.Atom) -> List[float]:
    stereo = (
        atom.GetProp("_CIPCode")
        if atom.HasProp("_CIPCode")
        else ("UNSPECIFIED" if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED else "OTHER")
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


def extract_chemical_motifs(mol: Chem.Mol) -> Tuple[List[int], int]:
    """Partition atoms into connected, graph-isomorphism-invariant BRICS chemical motifs."""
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


def smiles_to_graph(smiles: str, drug_id: int = -1) -> GraphData:
    """Convert SMILES into a pure-PyTorch GraphData container (fallback when .pt is absent)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return GraphData(
            x=torch.zeros((1, NODE_DIM), dtype=torch.float32),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, EDGE_DIM), dtype=torch.float32),
            motif_id=torch.zeros((1,), dtype=torch.long),
            num_motifs=1,
            mol_desc=torch.zeros((1, GLOBAL_DESC_DIM), dtype=torch.float32),
            mol_fp=torch.zeros((1, FP_DIM), dtype=torch.float32),
            view0_bits=torch.zeros((1, VIEW0_DIM), dtype=torch.uint8),
            view1_bits=torch.zeros((1, VIEW1_DIM), dtype=torch.uint8),
            drug_id=torch.tensor([int(drug_id)], dtype=torch.long),
            valid_smiles=False,
        )

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    motif_ids, num_motifs = extract_chemical_motifs(mol)
    n = mol.GetNumAtoms()

    base_x = np.asarray([_base_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    atom_elec = np.zeros((n, ELEC_NODE_DIM), dtype=np.float32)
    x = torch.from_numpy(np.concatenate([base_x, atom_elec], axis=1))

    edges: List[List[int]] = []
    attrs: List[List[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = _base_bond_features(bond) + [0.0, 0.0, 0.0, 0.0]
        edges += [[i, j], [j, i]]
        attrs += [feat, feat]

    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges
        else torch.zeros((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(attrs, dtype=torch.float32)
        if attrs
        else torch.zeros((0, EDGE_DIM), dtype=torch.float32)
    )
    return GraphData(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        motif_id=torch.tensor(motif_ids, dtype=torch.long),
        num_motifs=int(num_motifs),
        mol_desc=torch.zeros((1, GLOBAL_DESC_DIM), dtype=torch.float32),
        mol_fp=torch.zeros((1, FP_DIM), dtype=torch.float32),
        view0_bits=torch.zeros((1, VIEW0_DIM), dtype=torch.uint8),
        view1_bits=torch.zeros((1, VIEW1_DIM), dtype=torch.uint8),
        drug_id=torch.tensor([int(drug_id)], dtype=torch.long),
        valid_smiles=True,
    )


class PackedGraphStore:
    """Device-resident molecular graph table for zero-CPU-collate mini-batch subgraph slicing."""

    def __init__(self, graphs: Dict[int, GraphData] | dict, device: torch.device):
        self.device = torch.device(device)

        if isinstance(graphs, dict) and "node_ofs" in graphs and "x" in graphs:
            self.num_drugs = int(graphs["node_cnt"].numel())
            self.node_ofs = graphs["node_ofs"].to(device=self.device, dtype=torch.long)
            self.node_cnt = graphs["node_cnt"].to(device=self.device, dtype=torch.long)
            self.edge_ofs = graphs["edge_ofs"].to(device=self.device, dtype=torch.long)
            self.edge_cnt = graphs["edge_cnt"].to(device=self.device, dtype=torch.long)
            self.num_motifs = graphs["num_motifs"].to(device=self.device, dtype=torch.long)
            self.mol_desc = graphs["mol_desc"].to(device=self.device, dtype=torch.float32)
            self.mol_fp = graphs["mol_fp"].to(device=self.device, dtype=torch.float32)
            self.x = graphs["x"].to(device=self.device, dtype=torch.float32)
            self.edge_index = graphs["edge_index"].to(device=self.device, dtype=torch.long)
            self.edge_attr = graphs["edge_attr"].to(device=self.device, dtype=torch.float32)
            self.motif_id = graphs["motif_id"].to(device=self.device, dtype=torch.long)
            return

        max_id = max(int(k) for k in graphs.keys())
        self.num_drugs = max_id + 1
        node_ofs = torch.zeros(max_id + 1, dtype=torch.long)
        node_cnt = torch.zeros(max_id + 1, dtype=torch.long)
        edge_ofs = torch.zeros(max_id + 1, dtype=torch.long)
        edge_cnt = torch.zeros(max_id + 1, dtype=torch.long)
        num_motifs = torch.ones(max_id + 1, dtype=torch.long)
        mol_desc = torch.zeros((max_id + 1, GLOBAL_DESC_DIM), dtype=torch.float32)
        mol_fp = torch.zeros((max_id + 1, FP_DIM), dtype=torch.float32)

        xs, e_idx, e_attr, m_ids = [], [], [], []
        n_cur, e_cur = 0, 0
        for did in sorted(graphs.keys()):
            g = graphs[did]
            nn_i = int(g.x.size(0))
            ne_i = int(g.edge_index.size(1))
            node_ofs[did] = n_cur
            node_cnt[did] = nn_i
            edge_ofs[did] = e_cur
            edge_cnt[did] = ne_i
            num_motifs[did] = int(g.num_motifs)
            mol_desc[did] = g.mol_desc.squeeze(0)
            mol_fp[did] = g.mol_fp.squeeze(0)
            xs.append(g.x)
            e_idx.append(g.edge_index)
            e_attr.append(g.edge_attr)
            m_ids.append(g.motif_id)
            n_cur += nn_i
            e_cur += ne_i

        self.node_ofs = node_ofs.to(self.device)
        self.node_cnt = node_cnt.to(self.device)
        self.edge_ofs = edge_ofs.to(self.device)
        self.edge_cnt = edge_cnt.to(self.device)
        self.num_motifs = num_motifs.to(self.device)
        self.mol_desc = mol_desc.to(self.device)
        self.mol_fp = mol_fp.to(self.device)
        self.x = torch.cat(xs, dim=0).to(self.device)
        self.edge_index = (
            torch.cat(e_idx, dim=1).to(self.device)
            if e_cur > 0
            else torch.zeros((2, 0), dtype=torch.long, device=self.device)
        )
        self.edge_attr = (
            torch.cat(e_attr, dim=0).to(self.device)
            if e_cur > 0
            else torch.zeros((0, EDGE_DIM), dtype=torch.float32, device=self.device)
        )
        self.motif_id = torch.cat(m_ids, dim=0).to(self.device)

    @classmethod
    def from_packed_dict(cls, packed_dict: dict, device: torch.device) -> "PackedGraphStore":
        return cls(packed_dict, device=device)

    def select(self, drug_ids: torch.Tensor) -> GraphData:
        drug_ids = drug_ids.to(self.device, dtype=torch.long)
        bsz = int(drug_ids.numel())
        device = self.device
        n_cnt = self.node_cnt[drug_ids]
        n_ofs = self.node_ofs[drug_ids]
        total_n = int(n_cnt.sum().item())

        mol_batch = torch.repeat_interleave(torch.arange(bsz, device=device), n_cnt)
        n_ptr = torch.zeros(bsz + 1, dtype=torch.long, device=device)
        n_ptr[1:] = torch.cumsum(n_cnt, dim=0)
        intra_n = torch.arange(total_n, device=device) - n_ptr[mol_batch]
        global_n = n_ofs[mol_batch] + intra_n

        e_cnt = self.edge_cnt[drug_ids]
        e_ofs = self.edge_ofs[drug_ids]
        total_e = int(e_cnt.sum().item())
        if total_e > 0:
            edge_mol = torch.repeat_interleave(torch.arange(bsz, device=device), e_cnt)
            e_ptr = torch.zeros(bsz + 1, dtype=torch.long, device=device)
            e_ptr[1:] = torch.cumsum(e_cnt, dim=0)
            intra_e = torch.arange(total_e, device=device) - e_ptr[edge_mol]
            global_e = e_ofs[edge_mol] + intra_e
            edge_index = self.edge_index[:, global_e] + n_ptr[edge_mol].unsqueeze(0)
            edge_attr = self.edge_attr[global_e]
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.zeros((0, EDGE_DIM), dtype=torch.float32, device=device)

        return GraphData(
            x=self.x[global_n],
            edge_index=edge_index,
            edge_attr=edge_attr,
            motif_id=self.motif_id[global_n],
            batch=mol_batch,
            num_graphs=bsz,
            num_motifs=self.num_motifs[drug_ids],
            mol_desc=self.mol_desc[drug_ids],
            mol_fp=self.mol_fp[drug_ids],
            drug_id=drug_ids,
        )


def build_fold_graph_context(
    store: TripleStore,
    train_indices: np.ndarray,
    data_dir: str | Path,
    dataset: str,
    relation_count: int,
    k_kg: int = 12,
    k_ddi: int = 12,
) -> FoldGraphContext:
    """Construct leakage-free training-fold DDI graph + single-drug ChEMBL/DrugCentral biomedical KG."""
    n_drugs = len(store.drug_ids)
    train_idx = np.asarray(train_indices, dtype=np.int64)
    train_pos = store.positives[train_idx]
    symmetric = bool(store.symmetric)
    num_dir_rel = relation_count if symmetric else (2 * relation_count)

    seen_drugs = np.unique(train_pos[:, :2])
    seen_mask = np.zeros(n_drugs, dtype=np.bool_)
    seen_mask[seen_drugs] = True
    n_seen = max(int(seen_mask.sum()), 1)

    a_tr = train_pos[:, 0].astype(np.int64)
    b_tr = train_pos[:, 1].astype(np.int64)
    r_tr = train_pos[:, 2].astype(np.int64)

    if symmetric:
        dir_src = np.concatenate([a_tr, b_tr], axis=0)
        dir_dst = np.concatenate([b_tr, a_tr], axis=0)
        dir_rel = np.concatenate([r_tr, r_tr], axis=0)
    else:
        dir_src = np.concatenate([a_tr, b_tr], axis=0)
        dir_dst = np.concatenate([b_tr, a_tr], axis=0)
        dir_rel = np.concatenate([r_tr, r_tr + relation_count], axis=0)

    dst_rel_keys = dir_dst * num_dir_rel + dir_rel
    dst_rel_counts = np.bincount(dst_rel_keys, minlength=n_drugs * num_dir_rel).astype(np.float32)
    edge_norm = 1.0 / np.maximum(dst_rel_counts[dst_rel_keys], 1.0)

    pair_keys = dir_src * n_drugs + dir_dst
    order = np.argsort(pair_keys, kind="mergesort")
    sorted_keys = pair_keys[order]
    sorted_src = dir_src[order]
    sorted_dst = dir_dst[order]
    sorted_rel = dir_rel[order]
    sorted_w = edge_norm[order]

    if len(sorted_keys) > 0:
        is_new = np.empty(len(sorted_keys), dtype=np.bool_)
        is_new[0] = True
        is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
        offsets = np.flatnonzero(is_new).astype(np.int64)
        pair_src = sorted_src[offsets].astype(np.int64)
        pair_dst = sorted_dst[offsets].astype(np.int64)
    else:
        offsets = np.zeros((0,), dtype=np.int64)
        pair_src = np.zeros((0,), dtype=np.int64)
        pair_dst = np.zeros((0,), dtype=np.int64)

    adj_bin = np.zeros((n_drugs, n_drugs), dtype=np.float32)
    if len(a_tr) > 0:
        adj_bin[a_tr, b_tr] = 1.0
        adj_bin[b_tr, a_tr] = 1.0
    np.fill_diagonal(adj_bin, 0.0)
    deg = adj_bin.sum(axis=1)
    inv_sqrt = np.divide(1.0, np.sqrt(np.maximum(deg, 1.0)), out=np.zeros_like(deg), where=deg > 0)
    adj_norm = (adj_bin * inv_sqrt[:, None] * inv_sqrt[None, :]).astype(np.float32)

    kb_path = _resolve_knowledge_path(data_dir, dataset)
    if kb_path is None or not kb_path.is_file():
        raise FileNotFoundError(
            f"Missing single-drug biomedical KG knowledge file for dataset='{dataset}' in {data_dir}"
        )

    with np.load(kb_path, allow_pickle=False) as kb:
        meta = json.loads(str(kb["metadata"].item()))
        if meta.get("contains_ddi_pairs", True) is not False:
            raise ValueError(
                f"LEAKAGE GUARD TRIGGERED: knowledge file {kb_path.name} does not assert contains_ddi_pairs=False"
            )
        kb_ids = kb["drug_ids"].tolist()
        if kb_ids == store.drug_ids:
            row_sel = None
        else:
            id_to_kb = {did: idx for idx, did in enumerate(kb_ids)}
            if not all(did in id_to_kb for did in store.drug_ids):
                raise ValueError(f"{kb_path.name} missing drug_ids from {dataset}")
            row_sel = np.asarray([id_to_kb[did] for did in store.drug_ids], dtype=np.int64)

        hp_full = kb["has_pharma"].astype(bool)
        p_shape = tuple(int(x) for x in kb["pharma_shape"])
        csr_full = sparse.csr_matrix(
            (kb["pharma_data"].astype(np.float32), kb["pharma_indices"], kb["pharma_indptr"]),
            shape=p_shape,
        )
        has_kg = hp_full if row_sel is None else hp_full[row_sel]
        kg_csr = csr_full if row_sel is None else csr_full[row_sel]

    num_kg = int(kg_csr.shape[1])
    if num_kg <= 0:
        num_kg = 1
        kg_dense = np.zeros((n_drugs, 1), dtype=np.float32)
        kg_row_norm = np.zeros((n_drugs, 1), dtype=np.float32)
        has_kg = np.zeros(n_drugs, dtype=np.bool_)
    else:
        kg_seen = kg_csr[seen_drugs]
        df_seen = np.asarray((kg_seen > 0).sum(axis=0)).ravel().astype(np.float64)
        idf = (np.log((1.0 + n_seen) / (1.0 + df_seen)) + 1.0).astype(np.float32)
        kg_weighted = kg_csr.multiply(idf[None, :]).tocsr()
        kg_raw_dense = kg_weighted.toarray().astype(np.float32)

        d_drug = kg_raw_dense.sum(axis=1)
        d_ent = kg_raw_dense[seen_drugs].sum(axis=0) + 1.0
        inv_d_drug = np.divide(1.0, np.sqrt(np.maximum(d_drug, 1e-8)), out=np.zeros_like(d_drug), where=d_drug > 1e-8)
        inv_d_ent = 1.0 / np.sqrt(np.maximum(d_ent, 1e-8))
        kg_dense = (kg_raw_dense * inv_d_drug[:, None] * inv_d_ent[None, :]).astype(np.float32)

        rn = np.linalg.norm(kg_raw_dense, axis=1, keepdims=True)
        kg_row_norm = np.divide(kg_raw_dense, rn, out=np.zeros_like(kg_raw_dense), where=rn > 1e-8).astype(np.float32)
        has_kg = has_kg & (d_drug > 1e-8)

    tiger_kg_ids = np.zeros((n_drugs, k_kg), dtype=np.int64)
    tiger_kg_weights = np.zeros((n_drugs, k_kg), dtype=np.float32)
    tiger_kg_mask = np.zeros((n_drugs, k_kg), dtype=np.bool_)

    for u in range(n_drugs):
        row_vals = kg_dense[u]
        nz = np.flatnonzero(row_vals > 0.0)
        if nz.size > 0:
            if nz.size > k_kg:
                top_order = np.lexsort((nz, -row_vals[nz]))[:k_kg]
                chosen = nz[top_order]
            else:
                top_order = np.lexsort((nz, -row_vals[nz]))
                chosen = nz[top_order]
            m = len(chosen)
            tiger_kg_ids[u, :m] = chosen
            tiger_kg_weights[u, :m] = row_vals[chosen]
            tiger_kg_mask[u, :m] = True

    tiger_ddi_nbrs = np.zeros((n_drugs, k_ddi), dtype=np.int64)
    tiger_ddi_rels = np.zeros((n_drugs, k_ddi), dtype=np.int64)
    tiger_ddi_mask = np.zeros((n_drugs, k_ddi), dtype=np.bool_)

    if len(pair_src) > 0:
        pair_counts_per_edge = np.diff(np.append(offsets, len(sorted_rel)))
        pair_primary_rel = sorted_rel[offsets]
        nbrs_by_dst: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for e_i in range(len(pair_dst)):
            v = int(pair_dst[e_i])
            u = int(pair_src[e_i])
            cnt = int(pair_counts_per_edge[e_i])
            rel_id = int(pair_primary_rel[e_i])
            nbrs_by_dst[v].append((u, rel_id, cnt))
        for v, items in nbrs_by_dst.items():
            items.sort(key=lambda t: (-t[2], -float(deg[t[0]]), t[0]))
            chosen = items[:k_ddi]
            for j, (u, rel_id, _cnt) in enumerate(chosen):
                tiger_ddi_nbrs[v, j] = u
                tiger_ddi_rels[v, j] = rel_id
                tiger_ddi_mask[v, j] = True

    sig = hashlib.sha256()
    sig.update(f"sota9_fold_graph_v1:{dataset}:{kb_path.name}:{n_drugs}:{relation_count}:{num_kg}".encode())
    sig.update(train_idx.tobytes())
    sig.update(np.round(kg_dense[:32, :16], 4).tobytes())
    digest = sig.hexdigest()[:24]

    return FoldGraphContext(
        dataset=dataset,
        num_drugs=n_drugs,
        num_relations=relation_count,
        num_dir_relations=num_dir_rel,
        num_kg_entities=num_kg,
        symmetric=symmetric,
        knowledge_source=kb_path.name,
        digest=digest,
        seen_mask=torch.from_numpy(seen_mask),
        ddi_pair_src=torch.from_numpy(pair_src),
        ddi_pair_dst=torch.from_numpy(pair_dst),
        ddi_rel_ids=torch.from_numpy(sorted_rel.astype(np.int64, copy=False)),
        ddi_rel_offsets=torch.from_numpy(offsets),
        ddi_rel_weights=torch.from_numpy(sorted_w.astype(np.float32, copy=False)),
        ddi_adj_bin=torch.from_numpy(adj_bin),
        ddi_adj_norm=torch.from_numpy(adj_norm),
        kg_bipartite=torch.from_numpy(kg_dense),
        kg_bipartite_row=torch.from_numpy(kg_row_norm),
        has_kg_mask=torch.from_numpy(has_kg),
        tiger_kg_ids=torch.from_numpy(tiger_kg_ids),
        tiger_kg_weights=torch.from_numpy(tiger_kg_weights),
        tiger_kg_mask=torch.from_numpy(tiger_kg_mask),
        tiger_ddi_nbrs=torch.from_numpy(tiger_ddi_nbrs),
        tiger_ddi_rels=torch.from_numpy(tiger_ddi_rels),
        tiger_ddi_mask=torch.from_numpy(tiger_ddi_mask),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_store(path: str | Path, dataset: str, max_positive: int | None = None) -> TripleStore:
    """Read drugbank.tab or twosides CSV using a streaming parser (zero truncation when max_positive=None)."""
    path = Path(path)
    if dataset not in {"drugbank", "twosides"}:
        raise ValueError("dataset must be drugbank or twosides")
    delimiter = "\t" if dataset == "drugbank" else ","
    drug_to_idx: Dict[str, int] = {}
    smiles: List[str] = []
    triples: List[Tuple[int, int, int]] = []
    relation_text: Dict[int, str] = {}
    pair_relations: Dict[Tuple[int, int], set] = defaultdict(set)
    subset_rng = random.Random(42)
    positive_count = 0

    def get_drug(drug_id: str, smi: str) -> int:
        if drug_id not in drug_to_idx:
            drug_to_idx[drug_id] = len(smiles)
            smiles.append(smi)
        return drug_to_idx[drug_id]

    with path.open("r", encoding="utf-8", newline="", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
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
            if dataset == "twosides" and a > b:
                a, b = b, a
            key = (a, b)
            if relation in pair_relations[key]:
                continue
            pair_relations[key].add(relation)
            positive_count += 1
            if max_positive is None or len(triples) < max_positive:
                triples.append((a, b, relation))
            else:
                replacement = subset_rng.randrange(positive_count)
                if replacement < max_positive:
                    triples[replacement] = (a, b, relation)
    positives = np.asarray(triples, dtype=np.int64)
    return TripleStore(
        drug_ids=list(drug_to_idx),
        smiles=smiles,
        positives=positives,
        pair_relations=dict(pair_relations),
        relation_text=relation_text,
        symmetric=(dataset == "twosides"),
        raw_sha256=_sha256_file(path),
    )


def split_triples(
    store: TripleStore,
    mode: str,
    seed: int = 42,
    fold: int = 1,
    val_fraction: float = 0.2,
    return_plan: bool = False,
):
    """Outer five-fold split: unordered pairs for warm (DrugBank & TWOSIDES); drug IDs for DrugBank cold."""
    if mode not in {"warm", "one_cold", "two_cold"}:
        raise ValueError("Unknown split mode")
    if store.symmetric and mode != "warm":
        raise ValueError("TWOSIDES evaluates task1_warm only")
    if fold not in range(1, 6) or not 0 < val_fraction < 1:
        raise ValueError("fold must be 1..5 and val_fraction must be between 0 and 1")

    if mode == "warm":
        units, inverse = np.unique(np.sort(store.positives[:, :2], axis=1), axis=0, return_inverse=True)
    else:
        units = np.unique(store.positives[:, :2])
        inverse = None
    if len(units) < 5:
        raise ValueError("Five-fold evaluation requires at least five split units")

    shuffled = list(range(len(units)))
    random.Random(seed).shuffle(shuffled)
    outer = np.array_split(np.asarray(shuffled, dtype=np.int64), 5)
    test_units = outer[fold - 1]
    development = [int(i) for block, indices in enumerate(outer) if block != fold - 1 for i in indices]
    random.Random(seed + 1009 * fold).shuffle(development)
    n_val = max(1, int(len(development) * val_fraction))
    if n_val >= len(development):
        raise ValueError("No training units left after inner validation split")

    labels = np.zeros(len(units), dtype=np.int8)
    labels[test_units] = 2
    labels[development[:n_val]] = 1
    assignment = np.full(len(store.positives), -1, dtype=np.int8)

    if mode == "warm":
        assignment[:] = labels[inverse]
        train_idx = np.flatnonzero(assignment == 0)
        seen = np.unique(store.positives[train_idx, :2])
        valid = np.isin(store.positives[:, 0], seen) & np.isin(store.positives[:, 1], seen)
        dropped_val = int(np.sum((assignment == 1) & ~valid))
        dropped_test = int(np.sum((assignment == 2) & ~valid))
        assignment[(assignment != 0) & ~valid] = -1
        ownership = np.column_stack((units, labels))
        drug_groups = np.empty((0, 2), dtype=np.int64)
    else:
        drug_labels = np.full(len(store.drug_ids), -1, dtype=np.int8)
        drug_labels[units] = labels
        a, b = drug_labels[store.positives[:, 0]], drug_labels[store.positives[:, 1]]
        assignment[(a == 0) & (b == 0)] = 0
        seen = np.unique(store.positives[assignment == 0, :2])
        actual_seen_a = np.isin(store.positives[:, 0], seen)
        actual_seen_b = np.isin(store.positives[:, 1], seen)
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
        ownership = np.empty((0, 3), dtype=np.int64)
        drug_groups = np.column_stack((units, labels))

    splits = tuple(np.flatnonzero(assignment == part) for part in range(3))
    statistics = dict(
        fold=fold,
        folds=5,
        unit="unordered_pair" if mode == "warm" else "drug",
        unit_counts=[int(np.sum(labels == p)) for p in range(3)],
        positive_counts=[len(x) for x in splits],
        excluded_positives=int(np.sum(assignment < 0)),
        excluded_val_unseen_endpoint=dropped_val,
        excluded_test_unseen_endpoint=dropped_test,
        actual_training_drugs=len(seen),
        validation_fraction_of_development=val_fraction,
        positive_relation_support=[
            np.bincount(store.positives[x, 2], minlength=int(store.positives[:, 2].max()) + 1).tolist()
            for x in splits
        ],
    )
    if store.symmetric:
        statistics["twosides_neg_mode"] = "pair_free"
    plan = dict(ownership=ownership, drug_groups=drug_groups, statistics=statistics)
    return (splits, plan) if return_plan else splits


class SamplingPolicy:
    """Split ownership and negative candidate rules (DrugBank drug corruption; TWOSIDES pair_free)."""

    def __init__(
        self,
        store: TripleStore,
        splits,
        mode: str,
        seed: int,
        plan: dict,
        fold: int = 1,
        val_fraction: float = 0.2,
    ):
        self.mode, self.seed = mode, seed
        self.fold, self.val_fraction = fold, val_fraction
        self.statistics = plan["statistics"]
        self.require_pair_free = bool(store.symmetric)
        self.use_reserved_negatives = bool(store.symmetric)
        self.reserved_negatives: set[Tuple[int, int, int]] = set()

        self.seen = set(map(int, store.positives[splits[0], :2].ravel()))
        groups = plan["drug_groups"]
        self.cold = [set()] + [set(map(int, groups[groups[:, 1] == p, 0])) for p in (1, 2)]
        if mode != "warm" and not self.seen.issubset(set(map(int, groups[groups[:, 1] == 0, 0]))):
            raise ValueError("Training contains a held-out drug")
        if self.cold[1] & self.cold[2]:
            raise ValueError("Validation and test cold drugs overlap")

        self.owners = {(int(a), int(b)): int(part) for a, b, part in plan["ownership"]}
        for part, indices in enumerate(splits):
            if not len(indices):
                raise ValueError("Empty split; verify dataset integrity")
            for a, b, _ in store.positives[indices]:
                key = tuple(sorted((int(a), int(b))))
                if key in self.owners and self.owners[key] != part:
                    raise ValueError("Positive drug pair crosses split boundaries")
                self.owners[key] = part
                if not self.allowed(int(a), int(b), part):
                    raise ValueError("Positive violates drug identity constraints")

        self.pools = {0: sorted(self.seen)}
        self.pools.update({i: sorted(self.cold[i]) for i in (1, 2)})

        self.pair_free_pools: Dict[int, List[int]] | None = None
        self.global_free_pairs: List[Tuple[int, int]] | None = None
        if self.require_pair_free:
            inter_neighbors: Dict[int, set] = defaultdict(set)
            for ua, ub in store.pair_relations:
                inter_neighbors[int(ua)].add(int(ub))
                inter_neighbors[int(ub)].add(int(ua))
            seen_sorted = self.pools[0]
            self.pair_free_pools = {
                d: [c for c in seen_sorted if c != d and c not in inter_neighbors.get(d, set())]
                for d in range(len(store.drug_ids))
            }
            g_pairs = []
            for idx_u, u in enumerate(seen_sorted):
                forb_u = inter_neighbors.get(u, set())
                for v in seen_sorted[idx_u + 1 :]:
                    if v not in forb_u:
                        g_pairs.append((u, v))
            self.global_free_pairs = g_pairs

    def owner(self, a: int, b: int) -> int:
        key = tuple(sorted((a, b)))
        if key in self.owners:
            return self.owners[key]
        x = (
            (key[0] + 1) * 0x9E3779B185EBCA87
            ^ (key[1] + 1) * 0xC2B2AE3D27D4EB4F
            ^ self.seed
        ) & ((1 << 64) - 1)
        x ^= x >> 30
        x = (x * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        x ^= x >> 27
        x = (x * 0x94D049BB133111EB) & ((1 << 64) - 1)
        x ^= x >> 31
        if x % 5 == self.fold - 1:
            return 2
        inner = hashlib.blake2b(
            f"{a if a < b else b}:{b if a < b else a}:{self.seed}:{self.fold}".encode(),
            digest_size=8,
        ).digest()
        fraction = int.from_bytes(inner, "big") / (1 << 64)
        return 1 if fraction < self.val_fraction else 0

    def allowed(self, a: int, b: int, part: int) -> bool:
        if a == b:
            return False
        if self.use_reserved_negatives:
            return a in self.seen and b in self.seen
        if self.mode == "warm":
            return a in self.seen and b in self.seen and self.owner(a, b) == part
        if part == 0:
            return a in self.seen and b in self.seen
        cold = self.cold[part]
        if self.mode == "one_cold":
            return (a in self.seen and b in cold) or (b in self.seen and a in cold)
        return a in cold and b in cold

    def replacement_pool(self, drug: int, part: int) -> List[int]:
        return self.pools[0] if drug in self.seen else self.pools[part]


class PairRelationDataset(Dataset):
    def __init__(
        self,
        store: TripleStore,
        indices,
        policy: SamplingPolicy,
        part: int,
        negative_ratio: int = 1,
        seed: int = 42,
        samples=None,
        fixed: bool = False,
    ):
        if negative_ratio < 1:
            raise ValueError("negative_ratio must be >= 1")
        self.store, self.indices = store, np.asarray(indices, dtype=np.int64)
        self.policy, self.part = policy, part
        self.negative_ratio, self.seed, self.fixed = negative_ratio, seed, fixed
        self.samples = samples
        if samples is None:
            self._generate(0)

    def _negative(self, a: int, b: int, r: int, rng: random.Random, used: set, exhausted_anchors=None):
        preferred = rng.randrange(2)
        reserved = self.policy.reserved_negatives
        pair_free = self.policy.require_pair_free
        pf_pools = self.policy.pair_free_pools

        for side in (preferred, 1 - preferred):
            target = a if side == 0 else b
            anchor = b if side == 0 else a
            if pair_free and pf_pools is not None:
                if exhausted_anchors is not None and (anchor, r) in exhausted_anchors:
                    continue
                pool = pf_pools.get(anchor, [])
            else:
                pool = self.policy.replacement_pool(target, self.part)
            if not pool:
                if pair_free and exhausted_anchors is not None:
                    exhausted_anchors.add((anchor, r))
                continue

            if pair_free:
                plen = len(pool)
                for _ in range(24):
                    cand = pool[rng.randrange(plen)]
                    if cand == target:
                        continue
                    na, nb = (cand, anchor) if cand < anchor else (anchor, cand)
                    triple = (na, nb, r)
                    if triple not in used and (not reserved or triple not in reserved):
                        return triple
                start = rng.randrange(plen)
                for offset in range(plen):
                    cand = pool[(start + offset) % plen]
                    if cand == target:
                        continue
                    na, nb = (cand, anchor) if cand < anchor else (anchor, cand)
                    triple = (na, nb, r)
                    if triple not in used and (not reserved or triple not in reserved):
                        return triple
                if exhausted_anchors is not None:
                    exhausted_anchors.add((anchor, r))
            else:
                def accept(candidate):
                    if candidate == target:
                        return None
                    na, nb = (candidate, b) if side == 0 else (a, candidate)
                    if not self.policy.allowed(na, nb, self.part):
                        return None
                    triple = (na, nb, r)
                    if triple in used or r in self.store.pair_relations.get((na, nb), ()):
                        return None
                    return triple

                for _ in range(64):
                    result = accept(rng.choice(pool))
                    if result is not None:
                        return result
                start = rng.randrange(len(pool))
                for offset in range(len(pool)):
                    result = accept(pool[(start + offset) % len(pool)])
                    if result is not None:
                        return result

        if pair_free and self.policy.global_free_pairs:
            g_pool = self.policy.global_free_pairs
            glen = len(g_pool)
            for _ in range(64):
                na, nb = g_pool[rng.randrange(glen)]
                triple = (na, nb, r)
                if triple not in used and (not reserved or triple not in reserved):
                    return triple
            start = rng.randrange(glen)
            for offset in range(glen):
                na, nb = g_pool[(start + offset) % glen]
                triple = (na, nb, r)
                if triple not in used and (not reserved or triple not in reserved):
                    return triple

        raise ValueError(
            f"No unique legal drug negative for {(a, b, r)} in split {self.part}; "
            "requested ratio is infeasible under this sampling order"
        )

    def _generate(self, epoch: int):
        rng = random.Random(self.seed + epoch)
        positives = self.store.positives[self.indices]
        samples = np.empty((len(positives) * (1 + self.negative_ratio), 4), dtype=np.int64)
        samples[: len(positives), :3] = positives
        samples[: len(positives), 3] = 1
        used = set()
        exhausted_anchors = set() if self.policy.require_pair_free else None
        cursor = len(positives)
        for a, b, r in positives:
            for _ in range(self.negative_ratio):
                triple = self._negative(int(a), int(b), int(r), rng, used, exhausted_anchors)
                used.add(triple)
                samples[cursor] = (*triple, 0)
                cursor += 1
        self.samples = samples

    def resample(self, epoch: int):
        if self.fixed:
            raise ValueError("Validation/test candidates are fixed and cannot be resampled")
        self._generate(epoch)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def audit_samples(dataset: PairRelationDataset):
    """Fail before training if cached/generated samples violate split ownership or negative sampling rules."""
    positive_counts, negative_counts = defaultdict(int), defaultdict(int)
    negatives = set()
    expected = {tuple(map(int, row)) for row in dataset.store.positives[dataset.indices]}
    found = set()
    reserved = dataset.policy.reserved_negatives if dataset.part == 0 else set()
    require_pf = dataset.policy.require_pair_free
    for a, b, r, y in dataset.samples:
        a, b, r, y = map(int, (a, b, r, y))
        if not dataset.policy.allowed(a, b, dataset.part):
            raise ValueError("Sample violates split ownership")
        key = (min(a, b), max(a, b)) if dataset.store.symmetric else (a, b)
        pair_rels = dataset.store.pair_relations.get(key, ())
        known = r in pair_rels
        if y == 1:
            if not known or (a, b, r) in found:
                raise ValueError("Invalid or duplicate positive")
            if key in dataset.policy.owners and dataset.policy.owners[key] != dataset.part:
                raise ValueError("Positive pair violates split ownership")
            found.add((a, b, r))
            positive_counts[r] += 1
        elif y == 0:
            if (
                known
                or (require_pf and bool(pair_rels))
                or (*key, r) in negatives
                or (reserved and (*key, r) in reserved)
            ):
                raise ValueError(
                    "Known positive, interacting pair (under pair_free), reserved eval negative, or duplicate used as negative"
                )
            negatives.add((*key, r))
            negative_counts[r] += 1
        else:
            raise ValueError("Invalid binary label")
    if (
        found != expected
        or any(negative_counts[r] != n * dataset.negative_ratio for r, n in positive_counts.items())
        or set(negative_counts) != set(positive_counts)
    ):
        raise ValueError("Positive coverage or per-relation negative ratio mismatch")


def prepare_datasets(
    store: TripleStore,
    data_path: str | Path | None,
    dataset: str,
    mode: str,
    split_seed: int = 42,
    eval_seed: int = 42,
    train_seed: int = 42,
    negative_ratio: int = 1,
    max_positive: int | None = None,
    protocol_dir: str | Path = "protocols",
    protocol_file: str | Path | None = None,
    include_train: bool = True,
    fold: int = 1,
    val_fraction: float = 0.2,
):
    """Prepare or load deterministic five-fold evaluation protocols and training/val/test datasets."""
    if dataset == "twosides" and mode != "warm":
        raise ValueError("TWOSIDES supports warm (task1_warm) only")
    if store.raw_sha256:
        data_sha = store.raw_sha256
    elif data_path is not None and Path(data_path).is_file():
        data_sha = _sha256_file(Path(data_path))
    else:
        raise FileNotFoundError(f"Cannot compute data SHA-256: missing raw file {data_path}")

    proto_version = "twosides-pair-clean-fivefold-v1" if dataset == "twosides" else "drug-corruption-fivefold-v2"
    metadata = dict(
        version=proto_version,
        folds=5,
        fold=fold,
        val_fraction=val_fraction,
        data_sha256=data_sha,
        dataset=dataset,
        split=mode,
        split_seed=split_seed,
        eval_seed=eval_seed,
        negative_ratio=negative_ratio,
        max_positive=max_positive,
    )
    signature = json.dumps(metadata, sort_keys=True)
    name = hashlib.sha256(signature.encode()).hexdigest()[:16]
    tag = "_pair_free" if dataset == "twosides" else ""
    path = Path(protocol_file) if protocol_file else Path(protocol_dir) / f"{dataset}_{mode}{tag}_fold{fold}_{name}.npz"
    if protocol_file and not path.is_file():
        raise FileNotFoundError(f"Saved evaluation protocol missing: {path}")

    cached = None
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["metadata"].item()) != signature:
                raise ValueError("Protocol/data/config mismatch; refusing to change evaluation candidates")
            splits = tuple(archive[k].copy() for k in ("train_indices", "val_indices", "test_indices"))
            cached = (archive["val_samples"].copy(), archive["test_samples"].copy())
            plan = dict(
                ownership=archive["ownership"].copy(),
                drug_groups=archive["drug_groups"].copy(),
                statistics=json.loads(str(archive["statistics"].item())),
            )
    else:
        splits, plan = split_triples(store, mode, split_seed, fold, val_fraction, return_plan=True)

    policy = SamplingPolicy(store, splits, mode, split_seed, plan, fold, val_fraction)
    evaluation = []
    for part, offset in ((1, 11), (2, 31)):
        ds = PairRelationDataset(
            store,
            splits[part],
            policy,
            part,
            negative_ratio,
            eval_seed + 1009 * fold + offset,
            samples=cached[part - 1] if cached else None,
            fixed=True,
        )
        audit_samples(ds)
        if policy.use_reserved_negatives:
            neg_rows = ds.samples[ds.samples[:, 3] == 0, :3]
            policy.reserved_negatives.update((int(a), int(b), int(r)) for a, b, r in neg_rows)
        evaluation.append(ds)

    if cached is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    metadata=signature,
                    ownership=plan["ownership"],
                    drug_groups=plan["drug_groups"],
                    statistics=json.dumps(plan["statistics"]),
                    train_indices=splits[0],
                    val_indices=splits[1],
                    test_indices=splits[2],
                    val_samples=evaluation[0].samples,
                    test_samples=evaluation[1].samples,
                )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    train = None
    if include_train:
        train = PairRelationDataset(store, splits[0], policy, 0, negative_ratio, train_seed)
        audit_samples(train)
    return train, evaluation[0], evaluation[1], path


def make_collate(graphs: Dict[int, GraphData] | Sequence[GraphData]):
    def collate(batch):
        a, b, r, y = zip(*batch)
        return (
            GraphBatch.from_data_list([graphs[int(i)] for i in a]),
            GraphBatch.from_data_list([graphs[int(i)] for i in b]),
            torch.tensor(r, dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
        )

    collate.graphs = graphs
    return collate
