"""Checkpoint evaluation entrypoint for PharMOT-DDI ablation variants."""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings('ignore', message='.*scatter_reduce.*')

import numpy as np
import torch
from tqdm.auto import tqdm

from dataset import build_fold_context, get_ablation_spec, load_store, prepare_cold_datasets, smiles_to_graph
from model import RouteAModel
from train import PROJECT_DIR, atomic_save, evaluate_samples, metric_header, metric_row


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-dir', default=None)
    p.add_argument('--fold', type=int, choices=range(1, 6), default=None)
    p.add_argument('--output-file', default=None)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--device', default='cuda')
    a = p.parse_args(argv)

    t0 = time.time()
    ck_path = Path(a.checkpoint).resolve()
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    cfg = ck['args']
    spec = get_ablation_spec(cfg['ablation'])
    if cfg.get('feature_schema') != spec.feature_schema:
        raise ValueError(f'Feature schema mismatch: {cfg.get("feature_schema")} vs {spec.feature_schema}')
    if a.fold is not None and a.fold != cfg['fold']:
        raise ValueError(f'--fold ({a.fold}) differs from checkpoint ({cfg["fold"]})')

    device = torch.device(a.device if a.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    if a.data_dir:
        data_path = str(Path(a.data_dir) / 'drugbank.tab')
    elif cfg.get('data_path') and Path(cfg['data_path']).is_file():
        data_path = cfg['data_path']
    else:
        data_path = str(PROJECT_DIR / 'data' / 'raw' / 'drugbank.tab')
    data_dir = Path(a.data_dir) if a.data_dir else Path(data_path).resolve().parent

    store = load_store(data_path, cfg.get('max_positive'))
    proto_dir = Path(cfg['protocol_dir']) if Path(cfg.get('protocol_dir', '')).is_dir() else (PROJECT_DIR / 'protocols')
    proto_file = cfg.get('protocol_file')
    if proto_file and not Path(proto_file).is_file():
        cand = proto_dir / Path(proto_file).name
        proto_file = str(cand) if cand.is_file() else None

    _, val_ds, test_ds, protocol = prepare_cold_datasets(
        store, data_path, cfg['split_seed'], cfg['eval_seed'], cfg['seed'],
        cfg['negative_ratio'], cfg.get('max_positive'), protocol_dir=proto_dir,
        protocol_file=proto_file, include_train=False, fold=cfg['fold'],
        val_fraction=cfg['val_fraction'], mode='one_cold',
    )
    with np.load(protocol, allow_pickle=False) as arc:
        train_indices = arc['train_indices'].copy()

    all_drugs = list(range(len(store.drug_ids)))
    graphs = {i: smiles_to_graph(store.smiles[i], i, ablation=spec.slug)
              for i in tqdm(all_drugs, desc='Molecules', file=sys.stdout, leave=False, mininterval=0.5)}

    rel_cnt = int(ck['relation_count'])
    fold_ctx = build_fold_context(store, train_indices, graphs, data_dir, rel_cnt,
                                  seed=cfg['split_seed'] + 1009 * cfg['fold'], ablation=spec.slug)

    model = RouteAModel(
        rel_cnt, cfg['hidden_dim'], cfg['layers'], cfg['relation_dim'], cfg['dropout'],
        cfg['rank'], cfg['sinkhorn_iters'], cfg['num_prototypes'], float(cfg.get('fp_dropout', 0.20)),
        fold_ctx.pharma_dim, fold_ctx.nbr_feat_dim, ablation=spec.slug,
    ).to(device)
    model.load_state_dict(ck['model'])
    model.bind_fold_context(fold_ctx, device)

    res = evaluate_samples(model, graphs, test_ds.samples, a.batch_size, device, desc=f'Test [{spec.code}] task2 F{cfg["fold"]}/5')
    val_m = ck.get('val_metrics') or evaluate_samples(model, graphs, val_ds.samples, a.batch_size, device, desc=f'Val  [{spec.code}] task2 F{cfg["fold"]}/5')
    res.update(
        ablation_code=spec.code, ablation_slug=spec.slug, table_group=spec.table_group,
        paper_name=spec.paper_name, dataset='drugbank', split='one_cold', task='task2_one_cold',
        negative_ratio=cfg['negative_ratio'], threshold=0.5, fold=cfg['fold'], seed=cfg['seed'],
        best_epoch=ck['epoch'], split_seed=cfg['split_seed'], eval_seed=cfg['eval_seed'],
        val_fraction=cfg['val_fraction'], val=val_m, checkpoint=str(ck_path),
        protocol_file=str(protocol.resolve()), seconds=time.time() - t0,
    )
    if a.output_file:
        atomic_save(res, a.output_file, json_file=True)

    print(f'\nTest complete | [{spec.code}] {spec.paper_name} | task2_one_cold Fold {cfg["fold"]}/5 | best_epoch={ck["epoch"]}', flush=True)
    print(metric_header())
    print(metric_row('Test', res), flush=True)


if __name__ == '__main__':
    main()
