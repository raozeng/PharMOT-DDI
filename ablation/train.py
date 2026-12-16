"""Training and five-fold cross-validation routines for PharMOT-DDI ablation variants."""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore', message='.*scatter_reduce.*')

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from dataset import (
    ABLATION_ORDER, AblationSpec, PackedGraphStore, build_fold_context,
    build_relation_prior, get_ablation_spec, load_store,
    prepare_cold_datasets, smiles_to_graph,
)
from model import RouteAModel

MAGENTA = "\033[95m\033[1m"
RESET = "\033[0m"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RUNS_DIR = SCRIPT_DIR / 'runs'

RESULTS_CSV_COLUMNS = (
    'updated_at', 'ablation_code', 'ablation_slug', 'table_group', 'paper_name',
    'run_type', 'fold', 'best_epoch',
    'val_acc', 'val_f1', 'val_macro_ap', 'val_micro_ap', 'val_macro_auc', 'val_loss',
    'test_acc', 'test_f1', 'test_macro_ap', 'test_micro_ap', 'test_macro_auc', 'test_loss',
    'run_dir',
)


def atomic_save(value, path: str | Path, json_file: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        with tmp.open('w' if json_file else 'wb', **({'encoding': 'utf-8'} if json_file else {})) as h:
            if json_file:
                json.dump(value, h, indent=2, allow_nan=False, ensure_ascii=False)
            else:
                torch.save(value, h)
            h.flush(); os.fsync(h.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def artifact_path(directory: str | Path, name: str, suffix: str | None = None) -> Path:
    d, p = Path(directory), Path(name)
    return (d / f'{p.stem}_{suffix}{p.suffix}') if suffix else (d / name)


def upsert_results_csv(entry: dict, csv_path: Path | None = None) -> Path:
    target = Path(csv_path) if csv_path is not None else (RUNS_DIR / 'results.csv')
    target.parent.mkdir(parents=True, exist_ok=True)

    clean = {c: '' for c in RESULTS_CSV_COLUMNS}
    num_cols = {'val_acc', 'val_f1', 'val_macro_ap', 'val_micro_ap', 'val_macro_auc', 'val_loss',
                'test_acc', 'test_f1', 'test_macro_ap', 'test_micro_ap', 'test_macro_auc', 'test_loss'}
    for c in RESULTS_CSV_COLUMNS:
        v = entry.get(c)
        if v is not None and v != '':
            if c in num_cols:
                fv = float(v)
                clean[c] = '' if not np.isfinite(fv) else f'{fv:.6f}'
            else:
                clean[c] = str(v)
    clean['updated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    rows = []
    if target.is_file():
        with target.open('r', encoding='utf-8', newline='') as h:
            rows = [{c: r.get(c, '') for c in RESULTS_CSV_COLUMNS} for r in csv.DictReader(h)]

    def _key(r: dict) -> tuple:
        if r['run_type'] in ('cv_mean', 'cv_std'):
            return (r['ablation_code'], r['run_type'])
        return (r['ablation_code'], r['run_type'], r['fold'])

    nk = _key(clean)
    for r in rows:
        if _key(r) == nk:
            for c in RESULTS_CSV_COLUMNS:
                if clean[c] != '':
                    r[c] = clean[c]
            break
    else:
        rows.append(clean)

    tmp = target.with_name(f'{target.name}.{os.getpid()}.tmp')
    try:
        with tmp.open('w', encoding='utf-8', newline='') as h:
            w = csv.DictWriter(h, fieldnames=list(RESULTS_CSV_COLUMNS))
            w.writeheader(); w.writerows(rows); h.flush(); os.fsync(h.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def fmt_metric(v) -> str:
    return '--' if not np.isfinite(v) else f'{v:.4f}'


def metric_header() -> str:
    return f'{"Stage":<10} ' + ' '.join(f'{n:>8}' for n in ('loss', 'acc', 'F1', 'macroAP', 'microAP', 'macroAUC')) + f'{"patience":>10}'


def metric_row(label: str, metrics: dict, patience: str = '--') -> str:
    vals = [fmt_metric(metrics.get(k, float('nan'))) for k in ('loss', 'accuracy', 'f1', 'macro_ap', 'micro_ap', 'macro_auc')]
    return f'{label:<10} ' + ' '.join(f'{v:>8}' for v in vals) + f' {patience:>9}'


def binary_ranking_metrics(y: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    y, probs = np.asarray(y, dtype=np.int64), np.asarray(probs, dtype=np.float64)
    pos, neg = int(y.sum()), y.size - int(y.sum())
    if pos == 0 or neg == 0:
        return float('nan'), float('nan')
    order = np.argsort(-probs, kind='stable')
    ordered = probs[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered) != 0), y.size - 1]
    tp = np.cumsum(y[order], dtype=np.float64)[ends]
    fp = ends + 1 - tp
    ap = float(np.sum(np.diff(np.r_[0., tp]) * (tp / (ends + 1))) / pos)
    auc = float(np.sum(np.diff(np.r_[0., fp]) * (tp + np.r_[0., tp[:-1]])) / (2. * pos * neg))
    return ap, auc


@torch.no_grad()
def evaluate_samples(model: RouteAModel, graphs: dict, samples: np.ndarray,
                     batch_size: int, device: torch.device, desc: str = 'Val') -> dict:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    total_rows = len(samples)
    bsz = max(int(batch_size), 256)
    num_steps = (total_rows + bsz - 1) // bsz

    used_drugs = sorted(set(int(i) for i in np.unique(samples[:, :2])))
    table_h, table_u, table_m, id_to_row = model.precompute_drug_table(graphs, used_drugs, device)
    table_pk = model.get_pkpd_features(torch.tensor(used_drugs, dtype=torch.long, device=device))

    y_true = samples[:, 3].astype(np.int64, copy=True)
    rel = samples[:, 2].astype(np.int64, copy=True)
    y_prob = np.empty(total_rows, dtype=np.float64)
    total_loss, n, correct = 0.0, 0, 0

    bar = tqdm(range(num_steps), desc=desc, leave=False, dynamic_ncols=True, file=sys.stdout, mininterval=0.5)
    for step in bar:
        s, e = step * bsz, min(total_rows, (step + 1) * bsz)
        chunk = torch.as_tensor(samples[s:e], dtype=torch.long, device=device)
        da, db, r, y = chunk[:, 0], chunk[:, 1], chunk[:, 2], chunk[:, 3].to(torch.float32)
        ra, rb = id_to_row[da], id_to_row[db]
        ma, mb = table_m[ra], table_m[rb]
        ka_b, kb_b = int(ma.sum(1).max().item()), int(mb.sum(1).max().item())
        logits, _ = model.forward_precomputed(
            table_h[ra], table_u[ra, :ka_b], ma[:, :ka_b],
            table_h[rb], table_u[rb, :kb_b], mb[:, :kb_b],
            r, da, db, pka=table_pk[ra], pkb=table_pk[rb],
        )
        cnt = y.numel()
        total_loss += loss_fn(logits, y).item() * cnt
        n += cnt
        correct += ((logits >= 0) == (y >= 0.5)).sum().item()
        y_prob[s:e] = torch.sigmoid(logits).detach().cpu().numpy()
        bar.set_postfix(loss=f'{total_loss / n:.4f}', acc=f'{correct / n:.4f}', refresh=False)

    y_pred = (y_prob >= 0.5).astype(np.int64)
    aps, aucs = [], []
    for r_id in np.unique(rel):
        m = rel == r_id
        if np.unique(y_true[m]).size > 1:
            ap, auc = binary_ranking_metrics(y_true[m], y_prob[m])
            aps.append(ap); aucs.append(auc)
    micro_ap, micro_auc = binary_ranking_metrics(y_true, y_prob)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    denom = int(y_true.sum() + y_pred.sum())
    return {
        'loss': total_loss / max(n, 1),
        'accuracy': float(np.mean(y_true == y_pred)),
        'f1': 2.0 * tp / denom if denom else 0.0,
        'macro_ap': float(np.mean(aps)) if aps else float('nan'),
        'micro_ap': micro_ap,
        'macro_auc': float(np.mean(aucs)) if aucs else float('nan'),
        'micro_auc': micro_auc,
        'evaluated_relations': len(aps),
        'samples': int(y_true.size),
    }


def unified_criterion(loss_fn: nn.Module, logits1: torch.Tensor, logits2: torch.Tensor,
                      aux_chem: torch.Tensor, s_pkpd: torch.Tensor, s_nbr: torch.Tensor,
                      gate: torch.Tensor, y: torch.Tensor, paired_count: int,
                      distill_loss: torch.Tensor, spec: AblationSpec,
                      has_active_nbr: bool, smoothing: float = 0.02) -> torch.Tensor:
    targets = y * (1.0 - 2.0 * smoothing) + smoothing if smoothing > 0 else y
    bce = 0.5 * (loss_fn(logits1, targets) + loss_fn(logits2, targets))
    p1, p2 = torch.sigmoid(logits1), torch.sigmoid(logits2)
    eps = 1e-6
    rdrop = 0.5 * (
        F.kl_div(torch.log(p1.clamp(eps, 1 - eps)), p2.clamp(eps, 1 - eps), reduction='batchmean')
        + F.kl_div(torch.log(p2.clamp(eps, 1 - eps)), p1.clamp(eps, 1 - eps), reduction='batchmean')
        + F.kl_div(torch.log((1 - p1).clamp(eps, 1 - eps)), (1 - p2).clamp(eps, 1 - eps), reduction='batchmean')
        + F.kl_div(torch.log((1 - p2).clamp(eps, 1 - eps)), (1 - p1).clamp(eps, 1 - eps), reduction='batchmean')
    )
    logits_avg = 0.5 * (logits1 + logits2)
    main_loss = (
        0.75 * bce + 0.25 * F.binary_cross_entropy_with_logits(
            logits_avg[:paired_count] - logits_avg[paired_count:],
            torch.full((paired_count,), 1.0 - smoothing, device=y.device, dtype=logits_avg.dtype),
        )
    ) if paired_count > 0 else bce

    total = main_loss + 0.12 * loss_fn(aux_chem, targets) + 0.08 * rdrop
    if spec.use_pkpd_oof:
        total = total + 0.15 * loss_fn(s_pkpd, targets) + 0.12 * distill_loss
    if spec.use_kr_loo_nbr and has_active_nbr:
        total = total + 0.18 * loss_fn(s_nbr, targets)
    if spec.ot_mode == 'partial_dustbin':
        pos, neg = y >= 0.5, y < 0.5
        if pos.any() and neg.any():
            total = total + 0.03 * F.relu(0.10 - gate[pos].mean() + gate[neg].mean())
    return total


def build_optimizer(model: RouteAModel, lr: float, wd: float, enc_scale: float) -> torch.optim.Optimizer:
    m_dec, m_no, e_dec, e_no = [], [], [], []
    for n, p in model.matcher.named_parameters():
        if p.requires_grad:
            (m_no if (p.ndim < 2 or any(k in n for k in ('norm', 'bias', 'emb', 'temp'))) else m_dec).append(p)
    for n, p in model.encoder.named_parameters():
        if p.requires_grad:
            (e_no if (p.ndim < 2 or 'norm' in n or 'bias' in n) else e_dec).append(p)
    elr = lr * enc_scale
    return torch.optim.AdamW([
        {'params': m_dec, 'lr': lr, 'weight_decay': wd},
        {'params': m_no, 'lr': lr, 'weight_decay': 0.0},
        {'params': e_dec, 'lr': elr, 'weight_decay': max(wd, 1e-4)},
        {'params': e_no, 'lr': elr, 'weight_decay': 0.0},
    ])


def run_train_epoch(model: RouteAModel, ema_model: RouteAModel, packed_graphs: PackedGraphStore,
                    samples: np.ndarray, batch_size: int, opt: torch.optim.Optimizer, loss_fn: nn.Module,
                    device: torch.device, desc: str, smoothing: float, ema_decay: float,
                    epoch: int, global_step: int) -> tuple[float, float, int]:
    model.train()
    ctx = model._ctx
    spec = model.spec
    total_rows = len(samples)
    n_pos = total_rows // 2
    half_bs = max(2, batch_size // 2)
    perm_pos = torch.randperm(n_pos).numpy()
    num_steps = (n_pos + half_bs - 1) // half_bs
    base_lrs = [pg['lr'] for pg in opt.param_groups]
    running, count, correct = 0.0, 0, 0

    bar = tqdm(range(num_steps), desc=desc, dynamic_ncols=True, file=sys.stdout, leave=False, mininterval=0.5)
    for step in bar:
        if epoch == 1 and num_steps > 1:
            wf = 0.20 + 0.80 * ((step + 1) / num_steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg['lr'] = blr * wf

        idx_p = perm_pos[step * half_bs:min(n_pos, (step + 1) * half_bs)]
        pm = len(idx_p)
        chunk = torch.as_tensor(np.concatenate([samples[idx_p], samples[n_pos + idx_p]], axis=0), dtype=torch.long, device=device)
        da, db, r, y = chunk[:, 0], chunk[:, 1], chunk[:, 2], chunk[:, 3].to(torch.float32)

        if spec.use_gate_and_calib:
            u_draw = torch.rand((pm,), device=device)
            kb, ko = u_draw < 0.40, (u_draw >= 0.40) & (u_draw < 0.70)
            sl = da[:pm] == da[pm:]
            sr = (db[:pm] == db[pm:]) & (~sl)
            lo = torch.where(sl | sr, sl, torch.rand((pm,), device=device) < 0.5)
            use_ea = torch.cat([kb | (ko & lo)] * 2, dim=0) & ctx.seen_mask[da]
            use_eb = torch.cat([kb | (ko & (~lo))] * 2, dim=0) & ctx.seen_mask[db]
        else:
            use_ea, use_eb = ctx.seen_mask[da], ctx.seen_mask[db]

        nbr_feats = ctx.compute_pair_neighborhood(da, db, r, use_ea, use_eb, True, labels=y)
        uniq, inv = torch.unique(torch.stack([da, db], dim=1).reshape(-1), sorted=True, return_inverse=True)

        opt.zero_grad(set_to_none=True)
        h_u, dense_u, mask_u, pred_ph = model.encode_drugs(packed_graphs.select(uniq), uniq, return_distill=True)
        pk_u = model.get_pkpd_features(uniq)
        model.matcher.update_running_banks(h_u, dense_u, mask_u, pk_u)

        ann_m = ctx.has_true_pharma_seen[uniq]
        distill_l = (
            1.0 - (pred_ph[ann_m] * ctx.drug_pharma_true[uniq[ann_m]]).sum(-1).mean()
        ) if (pred_ph is not None and ann_m.any()) else h_u.new_zeros(())

        ia, ib = inv.view(-1, 2).unbind(1)
        ma, mb = mask_u[ia], mask_u[ib]
        ka_b, kb_b = int(ma.sum(1).max().item()), int(mb.sum(1).max().item())

        l1, gate, aux_c, s_pk, s_nb = model.forward_precomputed(
            h_u[ia], dense_u[ia, :ka_b], ma[:, :ka_b], h_u[ib], dense_u[ib, :kb_b], mb[:, :kb_b],
            r, da, db, pka=pk_u[ia], pkb=pk_u[ib], nbr_feats=nbr_feats, return_aux=True,
        )
        pk_u2 = model.get_pkpd_features(uniq)
        l2, _ = model.forward_precomputed(
            h_u[ia], dense_u[ia, :ka_b], ma[:, :ka_b], h_u[ib], dense_u[ib, :kb_b], mb[:, :kb_b],
            r, da, db, pka=pk_u2[ia], pkb=pk_u2[ib], nbr_feats=nbr_feats, return_aux=False,
        )

        loss = unified_criterion(loss_fn, l1, l2, aux_c, s_pk, s_nb, gate, y, pm, distill_l, spec, ctx.has_active_nbr, smoothing)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        global_step += 1

        decay = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.lerp_(p, 1.0 - decay)
            for be, b in zip(ema_model.buffers(), model.buffers()):
                be.copy_(b)

        cnt = y.numel()
        running += loss.item() * cnt
        count += cnt
        correct += ((0.5 * (l1 + l2) >= 0) == (y >= 0.5)).sum().item()
        bar.set_postfix(loss=f'{running / count:.4f}', acc=f'{correct / count:.4f}', lr=f'{opt.param_groups[0]["lr"]:.2e}', refresh=False)

    if epoch == 1:
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg['lr'] = blr
    return running / max(count, 1), correct / max(count, 1), global_step


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--ablation', default='F0', help=f'Ablation code ({", ".join(ABLATION_ORDER)})')
    p.add_argument('--data-dir', default=str(PROJECT_DIR / 'data' / 'raw'))
    p.add_argument('--data-path', default=None)
    p.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--hidden-dim', type=int, default=256)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--relation-dim', type=int, default=96)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--sinkhorn-iters', type=int, default=8)
    p.add_argument('--num-prototypes', type=int, default=32)
    p.add_argument('--dropout', type=float, default=0.15)
    p.add_argument('--fp-dropout', type=float, default=0.20)
    p.add_argument('--encoder-lr-scale', type=float, default=0.35)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--weight-decay', type=float, default=3e-4)
    p.add_argument('--eta-min', type=float, default=1e-6)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--label-smoothing', type=float, default=0.02)
    p.add_argument('--ema-decay', type=float, default=0.993)
    p.add_argument('--negative-ratio', type=int, default=1)
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--eval-seed', type=int, default=42)
    p.add_argument('--protocol-dir', default=str(PROJECT_DIR / 'protocols'))
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-positive', type=int, default=None)
    p.add_argument('--output-dir', default=None)
    p.add_argument('--artifact-suffix', default=None)
    p.add_argument('--resume', default=None)
    p.add_argument('--device', default='cuda')
    return p.parse_args(argv)


def _capture_rng():
    st = np.random.get_state()
    return dict(python=random.getstate(), numpy=[st[0], st[1].tolist(), st[2], st[3], st[4]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        if len(state['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state['cuda'])
        else:
            torch.cuda.set_rng_state(state['cuda'][0])


def train_task2_ablation(a, restored=None):
    spec = get_ablation_spec(a.ablation)
    out = Path(a.output_dir).resolve() if a.output_dir else (RUNS_DIR / spec.table_group / spec.slug)
    out.mkdir(parents=True, exist_ok=True)
    a.output_dir = str(out)
    a.ablation = spec.code
    a.ablation_slug = spec.slug
    a.feature_schema = spec.feature_schema
    suffix = a.artifact_suffix or f'fold_{a.fold}'
    a.artifact_suffix = suffix

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = torch.device(a.device if a.device != 'cuda' or torch.cuda.is_available() else 'cpu')

    data_path = a.data_path or str(Path(a.data_dir) / 'drugbank.tab')
    data_dir = Path(a.data_dir) if a.data_dir else Path(data_path).resolve().parent
    store = load_store(data_path, a.max_positive)

    train_ds, val_ds, _, protocol = prepare_cold_datasets(
        store, data_path, a.split_seed, a.eval_seed, a.seed,
        a.negative_ratio, a.max_positive, a.protocol_dir,
        protocol_file=getattr(a, 'protocol_file', None) if restored else None,
        include_train=True, fold=a.fold, val_fraction=a.val_fraction, mode='one_cold',
    )
    a.protocol_file = str(protocol.resolve())
    a.data_path = str(Path(data_path).resolve())

    all_drugs = list(range(len(store.drug_ids)))
    graphs = {i: smiles_to_graph(store.smiles[i], i, ablation=spec.slug)
              for i in tqdm(all_drugs, desc='Molecules', file=sys.stdout, leave=False, mininterval=0.5)}
    relation_count = int(store.positives[:, 2].max() + 1)
    fold_ctx = build_fold_context(store, train_ds.indices, graphs, data_dir, relation_count,
                                  seed=a.split_seed + 1009 * a.fold, ablation=spec.slug)
    print(f'[{spec.code}] {spec.paper_name} | Task2 (one_cold) Fold {a.fold}/5 | train={len(train_ds)} val={len(val_ds)}', flush=True)

    packed_graphs = PackedGraphStore(graphs, device)
    model = RouteAModel(relation_count, a.hidden_dim, a.layers, a.relation_dim, a.dropout, a.rank,
                        a.sinkhorn_iters, a.num_prototypes, a.fp_dropout, fold_ctx.pharma_dim,
                        fold_ctx.nbr_feat_dim, ablation=spec.slug).to(device)
    if spec.use_rel_prior and not restored:
        model.set_relation_prior(torch.from_numpy(build_relation_prior(store, train_ds.indices, relation_count)))

    ema_model = copy.deepcopy(model).to(device); ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    dev_ctx = model.bind_fold_context(fold_ctx, device)
    ema_model.bind_fold_context(dev_ctx, device)
    opt = build_optimizer(model, a.lr, a.weight_decay, a.encoder_lr_scale)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.eta_min)
    loss_fn = nn.BCEWithLogitsLoss()
    saved_args = {**vars(a), 'resume': None}

    best_path = artifact_path(out, 'best.pt', suffix)
    last_path = artifact_path(out, 'last.pt', suffix)
    best, best_loss, pat_ref, wait, start_epoch, global_step = -float('inf'), float('inf'), -float('inf'), 0, 1, 0
    history, best_ck = [], None

    def save_last(ep, done=False):
        atomic_save(dict(
            training_scheme='ablation_task2_v10', model=model.state_dict(), ema_model=ema_model.state_dict(),
            global_step=global_step, optimizer=opt.state_dict(), scheduler=sched.state_dict(),
            args=saved_args, epoch=ep, best=best, best_loss=best_loss, patience_reference=pat_ref,
            wait=wait, history=history, rng=_capture_rng(), best_checkpoint=best_ck, completed=done,
        ), last_path)

    if restored:
        model.load_state_dict(restored['model']); ema_model.load_state_dict(restored['ema_model'])
        global_step = int(restored['global_step'])
        opt.load_state_dict(restored['optimizer']); sched.load_state_dict(restored['scheduler'])
        best, best_loss, pat_ref, wait = restored['best'], restored['best_loss'], restored['patience_reference'], restored['wait']
        history, best_ck = restored['history'], restored['best_checkpoint']
        start_epoch = int(restored['epoch']) + 1
        if best_ck is not None:
            atomic_save(best_ck, best_path)
        _restore_rng(restored['rng'])
        print(f'Resumed [{spec.code}] Fold {a.fold} after epoch {restored["epoch"]}; next={start_epoch} patience={wait}/{a.patience}', flush=True)
        if restored['completed']:
            return
        del restored
    else:
        save_last(0)

    for epoch in range(start_epoch, a.epochs + 1):
        train_ds.resample(epoch)
        t0 = time.time()
        lr_cur = opt.param_groups[0]['lr']
        tr_loss, tr_acc, global_step = run_train_epoch(
            model, ema_model, packed_graphs, train_ds.samples, a.batch_size, opt, loss_fn,
            device, f'[{spec.code}] F{a.fold} E{epoch:02d}', a.label_smoothing, a.ema_decay, epoch, global_step,
        )
        val = evaluate_samples(ema_model, graphs, val_ds.samples, a.batch_size, device, f'Val [{spec.code}] E{epoch:02d}')
        sched.step()
        elapsed = time.time() - t0
        score = val['accuracy']
        improved = score > best or (score == best and val['loss'] < best_loss)
        if score > pat_ref:
            pat_ref, wait = score, 0
        else:
            wait += 1
        if improved:
            best, best_loss = score, val['loss']
            best_ck = dict(
                model={k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
                args={**saved_args, 'split': 'one_cold'},
                relation_count=relation_count, epoch=epoch,
                selection_metric='accuracy', val_metrics=val,
            )
            atomic_save(best_ck, best_path)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val=val, lr=lr_cur, seconds=elapsed))
        done = epoch >= a.epochs or wait >= a.patience
        save_last(epoch, done=done)

        print(f'\nEpoch {epoch:03d}/{a.epochs:03d} | [{spec.code}] Fold {a.fold}/5 | lr={lr_cur:.6g} | time={elapsed:.1f}s', flush=True)
        print(metric_header())
        print(metric_row('Train', dict(loss=tr_loss, accuracy=tr_acc)))
        print(metric_row('Val', val, f'{wait}/{a.patience}'))
        if improved:
            print(f'{MAGENTA}★ BEST MODEL SAVED | [{spec.code}] val_acc={score:.4f}{RESET}', flush=True)
        if wait >= a.patience:
            print('Early stopping.', flush=True)
            break


def main(argv=None):
    req = parse_args(argv)
    restored = None
    if req.resume:
        r_dir = Path(req.resume).resolve()
        sfx = req.artifact_suffix or f'fold_{req.fold}'
        last_p = artifact_path(r_dir, 'last.pt', sfx)
        if not last_p.is_file():
            raise FileNotFoundError(f'Missing resume checkpoint: {last_p}')
        restored = torch.load(last_p, map_location='cpu', weights_only=True)
        saved = dict(restored['args'])
        saved['device'] = req.device
        saved['output_dir'] = str(r_dir)
        a = argparse.Namespace(**saved)
    else:
        a = req
    train_task2_ablation(a, restored=restored)


if __name__ == '__main__':
    main()
