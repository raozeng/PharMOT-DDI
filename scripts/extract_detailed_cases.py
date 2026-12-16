#!/usr/bin/env python3
"""Extract exact BRICS motif Partial-OT plans, 4-expert attributions, and head-to-head SOTA baseline predictions."""
import sys, math, json, importlib.util
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import extract_interpretability_and_cases as ext

v10_ds = ext.v10_ds
v10_model = ext.v10_model
V10_DIR = ext.V10_DIR
DATA_DIR = ext.DATA_DIR
PROTO_DIR = ext.PROTO_DIR

data_path = v10_ds.default_data_path(DATA_DIR, "drugbank")
store = v10_ds.load_store(data_path, "drugbank", None)
id_to_idx = {d: i for i, d in enumerate(store.drug_ids)}
all_drugs = list(range(len(store.drug_ids)))
graphs = {i: v10_ds.smiles_to_graph(store.smiles[i], i) for i in all_drugs}

def describe_motifs(smiles: str, motif_ids: np.ndarray):
    mol = Chem.MolFromSmiles(smiles)
    k = int(motif_ids.max()) + 1
    out = []
    for m in range(k):
        atoms = [int(i) for i in np.where(motif_ids == m)[0]]
        sub_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, canonical=True)
        out.append({"motif_id": m, "num_atoms": len(atoms), "atoms": atoms, "fragment_smiles": sub_smi})
    return out

CANDS = [
    ("one_cold", "Rifampin", "DB01045", "Nifedipine", "DB01115", 3),
    ("one_cold", "Rifampin", "DB01045", "Lovastatin", "DB00227", 3),
    ("one_cold", "Rifampin", "DB01045", "Haloperidol", "DB00502", 3),
    ("one_cold", "Carbamazepine", "DB00564", "Nifedipine", "DB01115", 3),
    ("one_cold", "Ciprofloxacin", "DB00537", "Haloperidol", "DB00502", 19),
    ("one_cold", "Fentanyl", "DB00813", "Sotalol", "DB00489", 53),
    ("two_cold", "Fentanyl", "DB00813", "Metoprolol", "DB00264", 53),
]

v10_models = {}
for sname, ck_rel in [
    ("one_cold", "checkpoints/pharmot_ddi/drugbank/task23_shared/best_task2_fold_1.pt"),
    ("two_cold", "checkpoints/pharmot_ddi/drugbank/task23_shared/best_task3_fold_1.pt"),
]:
    ck = torch.load(REPO_ROOT / ck_rel, map_location="cpu", weights_only=True)
    cfg = ck["args"]
    pf = str(PROTO_DIR / Path(cfg["protocol_file"]).name)
    _, _, test_ds, protocol = v10_ds.prepare_datasets(
        store, data_path, "drugbank", sname, cfg["split_seed"], cfg["eval_seed"],
        cfg["seed"], cfg["negative_ratio"], cfg.get("max_positive"), protocol_dir=PROTO_DIR,
        protocol_file=pf, include_train=False, fold=1, val_fraction=cfg["val_fraction"],
    )
    with np.load(protocol, allow_pickle=False) as arc:
        train_indices = arc["train_indices"].copy()
    rel_cnt = int(ck["relation_count"])
    fold_ctx = v10_ds.build_fold_context(store, train_indices, graphs, DATA_DIR, "drugbank", rel_cnt, seed=cfg["split_seed"] + 1009)
    mdl = v10_model.RouteAModel(rel_cnt, cfg["hidden_dim"], cfg["layers"], cfg["relation_dim"], cfg["dropout"], cfg["rank"], cfg["sinkhorn_iters"], cfg["num_prototypes"], float(cfg.get("fp_dropout", 0.20)), fold_ctx.pharma_dim, fold_ctx.nbr_feat_dim)
    mdl.load_state_dict(ck["model"], strict=True)
    mdl.bind_fold_context(fold_ctx, torch.device("cpu"), is_symmetric_data=False)
    mdl.eval()
    v10_models[sname] = (mdl, fold_ctx, test_ds.samples)

SOTA_PKG = REPO_ROOT / "baselines"
SOTA_CKPTS = REPO_ROOT / "checkpoints/sota_baselines"

spec_ds = importlib.util.spec_from_file_location("sota_ds", SOTA_PKG / "dataset.py")
sota_ds = importlib.util.module_from_spec(spec_ds)
sys.modules["sota_ds"] = sota_ds
spec_ds.loader.exec_module(sota_ds)

orig_ds_mod = sys.modules["dataset"]
sys.modules["dataset"] = sota_ds
spec_m = importlib.util.spec_from_file_location("sota_model", SOTA_PKG / "model.py")
sota_model = importlib.util.module_from_spec(spec_m)
sys.modules["sota_model"] = sota_model
spec_m.loader.exec_module(sota_model)
sys.modules["dataset"] = orig_ds_mod

sota_store, sota_graphs, _ = sota_ds.load_processed_dataset(REPO_ROOT / "data", "drugbank")
sota_packed = sota_ds.PackedGraphStore(sota_graphs, torch.device("cpu"))

sota_preds = {}
for sname in ("one_cold", "two_cold"):
    pf = str(PROTO_DIR / ("drugbank_one_cold_fold1_580cf773185734ac.npz" if sname == "one_cold" else "drugbank_two_cold_fold1_e0f1c4e7ca63b00c.npz"))
    with np.load(pf, allow_pickle=False) as arc:
        tr_idx = arc["train_indices"].copy()
    fctx = sota_ds.build_fold_graph_context(sota_store, tr_idx, REPO_ROOT / "data/raw", "drugbank", 86)
    pairs_for_split = [c for c in CANDS if c[0] == sname]
    uniq = sorted(set([id_to_idx[c[2]] for c in pairs_for_split] + [id_to_idx[c[4]] for c in pairs_for_split]))
    da = torch.tensor([id_to_idx[c[2]] for c in pairs_for_split], dtype=torch.long)
    db = torch.tensor([id_to_idx[c[4]] for c in pairs_for_split], dtype=torch.long)
    rr = torch.tensor([c[5] for c in pairs_for_split], dtype=torch.long)

    for bname in ("DSN-DDI", "SA-DDI", "MeTDDI", "MRCGNN", "TIGER"):
        ck_p = SOTA_CKPTS / f"best_{bname}_drugbank_{sname}_fold1.pth"
        ck_s = sota_ds.safe_torch_load(ck_p, map_location="cpu")
        cfg_s = ck_s["args"]
        needs_kg = bname in ("MRCGNN", "SumGNN", "EmerGNN", "TIGER")
        bm = sota_model.build_baseline_model(
            model_name=bname, relation_count=86,
            hidden_dim=int(cfg_s["hidden_dim"]), dropout=float(cfg_s["dropout"]),
            symmetric=False, graph_ctx=(fctx if needs_kg else None),
        )
        bm.load_state_dict(ck_s["model"], strict=True)
        if needs_kg:
            bm.bind_graph_context(fctx, torch.device("cpu"))
        bm.eval()
        with torch.no_grad():
            cache_b = bm.prepare_eval_cache(sota_packed, uniq, torch.device("cpu"))
            l_fwd = bm.score_from_cache(cache_b, da, db, rr)
            l_rev = bm.score_from_cache(cache_b, db, da, rr)
        for i, c in enumerate(pairs_for_split):
            key = (c[0], c[2], c[4], c[5])
            sota_preds.setdefault(key, {})[bname] = {
                "prob": round(float(torch.sigmoid(l_fwd[i]).item()), 4),
                "rev_prob": round(float(torch.sigmoid(l_rev[i]).item()), 4),
            }

full_cases = {}
for sname, na, ida, nb, idb, r in CANDS:
    a, b = id_to_idx[ida], id_to_idx[idb]
    mdl, fctx, samples = v10_models[sname]
    in_test = bool(((samples[:, 0] == a) & (samples[:, 1] == b) & (samples[:, 2] == r) & (samples[:, 3] == 1)).any())
    th, tu, tm, id2r = mdl.precompute_drug_table(graphs, [a, b], torch.device("cpu"))
    da, db, rr = torch.tensor([a]), torch.tensor([b]), torch.tensor([r])
    fwd = ext.detailed_forward(mdl, th, tu, tm, id2r, da, db, rr, return_plans=True)
    rev = ext.detailed_forward(mdl, th, tu, tm, id2r, db, da, rr, return_plans=True)

    ka = int(fwd["ma"][0].sum().item())
    kb = int(fwd["mb"][0].sum().item())
    pa = fwd["pa"][0, :ka].numpy()
    pb = fwd["pb"][0, :kb].numpy()
    pi = fwd["pi"][0, :ka, :kb].numpy()
    pda = fwd["pi_da"][0, :ka].numpy()
    pdb = fwd["pi_db"][0, :kb].numpy()
    w = fwd["w"][0].numpy()
    ex = {
        "E1_global": round(float(w[0]*fwd["s_glob"][0]), 4),
        "E2_partial_ot": round(float(w[1]*fwd["s_loc"][0]), 4),
        "E3_pkpd_role": round(float(w[2]*fwd["s_pkpd"][0]), 4),
        "E4_kr_loo_nbr": round(float(w[3]*fwd["s_nbr"][0]), 4),
        "rel_bias": round(float(fwd["rel_bias"][0]), 4),
        "ep_shift": round(float(fwd["ep_shift"][0]), 4),
        "gate_weights": [round(float(x), 4) for x in w],
    }

    ma_info = describe_motifs(store.smiles[a], graphs[a].motif_id.numpy())
    mb_info = describe_motifs(store.smiles[b], graphs[b].motif_id.numpy())
    for mi in ma_info:
        m = mi["motif_id"]
        mi["retention"] = round(float(pa[m]), 4)
        mi["dustbin_mass"] = round(float(pda[m]), 4)
    for mi in mb_info:
        m = mi["motif_id"]
        mi["retention"] = round(float(pb[m]), 4)
        mi["dustbin_mass"] = round(float(pdb[m]), 4)

    ckey = f"{sname}__{na}_{nb}"
    full_cases[ckey] = {
        "split": sname, "drug_a_name": na, "drug_a_id": ida, "drug_a_seen": bool(fctx.seen_mask[a]),
        "drug_a_smiles": store.smiles[a], "drug_a_motifs": ma_info,
        "drug_b_name": nb, "drug_b_id": idb, "drug_b_seen": bool(fctx.seen_mask[b]),
        "drug_b_smiles": store.smiles[b], "drug_b_motifs": mb_info,
        "relation_id": r, "relation_text": store.relation_text[r], "in_heldout_test_positives": in_test,
        "pharmot_prob": round(float(torch.sigmoid(fwd["logits"][0])), 4),
        "pharmot_logit": round(float(fwd["logits"][0]), 4),
        "pharmot_rev_prob": round(float(torch.sigmoid(rev["logits"][0])), 4),
        "pharmot_rev_logit": round(float(rev["logits"][0]), 4),
        "gamma": round(float(fwd["gate"][0]), 4),
        "dust_frac": round(float(fwd["dust_frac"][0]), 4),
        "expert_contrib": ex,
        "pkpd_role_bilin": {
            "pk_fwd": round(float(fwd["pk_fwd_bilin"][0]), 4),
            "pk_rev": round(float(fwd["pk_rev_bilin"][0]), 4),
            "pd": round(float(fwd["pd_bilin"][0]), 4),
        },
        "ot_plan": [[round(float(pi[i, j]), 5) for j in range(kb)] for i in range(ka)],
        "ot_dust_a": [round(float(pda[i]), 5) for i in range(ka)],
        "ot_dust_b": [round(float(pdb[j]), 5) for j in range(kb)],
        "sota_fold1_preds": sota_preds[(sname, ida, idb, r)],
    }

    print(f"\n==================================================================")
    print(f"[{sname.upper()}] {na}({ida},seen={bool(fctx.seen_mask[a])},K={ka}) -> {nb}({idb},seen={bool(fctx.seen_mask[b])},K={kb}) | r={r} | IN_TEST={in_test}")
    print(f"  Relation: {store.relation_text[r]}")
    print(f"  PharMOT-DDI: p={full_cases[ckey]['pharmot_prob']:.4f} (logit={full_cases[ckey]['pharmot_logit']:+.3f}) vs rev={full_cases[ckey]['pharmot_rev_prob']:.4f} (logit={full_cases[ckey]['pharmot_rev_logit']:+.3f}) | γ={full_cases[ckey]['gamma']:.4f} | dust={full_cases[ckey]['dust_frac']:.4f}")
    print(f"  Experts: {ex}")
    print(f"  Role Bilin: {full_cases[ckey]['pkpd_role_bilin']}")
    print(f"  SOTA Fold-1: {sota_preds[(sname, ida, idb, r)]}")
    for mi in ma_info:
        print(f"    A:M{mi['motif_id']} (n={mi['num_atoms']:2d}, ret={mi['retention']:.3f}, dust={mi['dustbin_mass']:.3f}): {mi['fragment_smiles']}")
    for mi in mb_info:
        print(f"    B:M{mi['motif_id']} (n={mi['num_atoms']:2d}, ret={mi['retention']:.3f}, dust={mi['dustbin_mass']:.3f}): {mi['fragment_smiles']}")

out_p = REPO_ROOT / "results/detailed_cases_reproduced.json"
out_p.write_text(json.dumps(full_cases, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n[OK] Saved detailed cases to {out_p}")
