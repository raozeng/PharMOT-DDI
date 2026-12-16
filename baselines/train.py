#!/usr/bin/env python3
"""Training, validation, early stopping, and checkpoint management for SOTA DDI baselines."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import datetime
import json
import os
from pathlib import Path
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=".*scatter_reduce.*")

import numpy as np
import torch
from torch import nn

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_kwargs):
        return iterable


from dataset import (
    FoldGraphContext,
    PackedGraphStore,
    build_fold_graph_context,
    default_data_path,
    load_processed_dataset,
    load_store,
    prepare_datasets,
    safe_torch_load,
    smiles_to_graph,
)
from model import (
    BASELINE_META,
    BASELINE_REGISTRY,
    BaselineDDIModel,
    build_baseline_model,
    canonical_model_name,
    count_trainable_parameters,
)

PACKAGE_DIR = Path(__file__).resolve().parent.parent
SOTA_CKPT_DIR = PACKAGE_DIR / "checkpoints" / "sota_baselines"
SOTA_RESULTS_DIR = PACKAGE_DIR / "results" / "sota_baselines"
TASK_LABELS = {
    "warm": "task1_warm",
    "one_cold": "task2_one_cold",
    "two_cold": "task3_two_cold",
}


def default_train_config(mode: str = "full") -> dict:
    """Canonical training configuration (100 epochs in full mode, 2 in dry-run)."""
    return {
        "epochs": 2 if mode == "dry-run" else 100,
        "batch_size_drugbank": 256,
        "batch_size_twosides": 2048,
        "hidden_dim": 128,
        "dropout": 0.15,
        "lr": 8e-4,
        "weight_decay": 1e-4,
        "eta_min": 1e-6,
        "patience": 12,
        "grad_clip": 5.0,
        "negative_ratio": 1,
        "split_seed": 42,
        "eval_seed": 42,
        "val_fraction": 0.2,
    }


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    req = str(device_str or "auto").strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("cpu")
    return torch.device(req)


def amp_autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool):
    use = bool(enabled and device.type == "cuda")
    try:
        return torch.amp.GradScaler("cuda", enabled=use)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=use)


def atomic_save(value, path: str | Path, json_file: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("w" if json_file else "wb", **({"encoding": "utf-8"} if json_file else {})) as handle:
            if json_file:
                json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
            else:
                torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def capture_rng() -> dict:
    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available():
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            torch.cuda.set_rng_state(state["cuda"][0])


def fmt_metric(value: float) -> str:
    return "--" if not np.isfinite(value) else f"{value:.4f}"


def metric_header() -> str:
    return (
        f"{'Stage':<11} "
        + " ".join(f"{name:>8}" for name in ("loss", "acc", "F1", "macroAP", "microAP", "macroAUC"))
        + f"{'patience':>10}"
    )


def metric_row(label: str, metrics: dict, patience: str = "--") -> str:
    values = [
        fmt_metric(float(metrics.get(key, float("nan"))))
        for key in ("loss", "accuracy", "f1", "macro_ap", "micro_ap", "macro_auc")
    ]
    return f"{label:<11} " + " ".join(f"{value:>8}" for value in values) + f" {patience:>9}"


def binary_ranking_metrics(y: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or probabilities.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected matching one-dimensional binary labels and probabilities")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite model probabilities in evaluation")
    positives = int(y.sum())
    negatives = y.size - positives
    if positives == 0 or negatives == 0:
        return float("nan"), float("nan")
    order = np.argsort(-probabilities, kind="stable")
    ordered = probabilities[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered) != 0), y.size - 1]
    tp = np.cumsum(y[order], dtype=np.float64)[ends]
    fp = ends + 1 - tp
    ap = float(np.sum(np.diff(np.r_[0.0, tp]) * (tp / (ends + 1))) / positives)
    auc = float(np.sum(np.diff(np.r_[0.0, fp]) * (tp + np.r_[0.0, tp[:-1]])) / (2.0 * positives * negatives))
    return ap, auc


def build_optimizer(model: BaselineDDIModel, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(k in name for k in ("norm", "bias", "emb", "gate", "eps")):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ]
    )


@torch.no_grad()
def evaluate_samples(
    model: BaselineDDIModel,
    packed_graphs: PackedGraphStore,
    samples: np.ndarray,
    batch_size: int,
    device: torch.device,
    symmetric: bool = False,
    use_amp: bool = True,
    desc: str = "Val",
) -> dict:
    """Evaluate 100% of samples in a validation or test split (zero truncation, symmetric averaging on TWOSIDES)."""
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    total_rows = len(samples)
    bsz = max(int(batch_size), 512)
    num_steps = (total_rows + bsz - 1) // bsz

    used_drugs = sorted(set(int(i) for i in np.unique(samples[:, :2])))
    with amp_autocast(device, enabled=use_amp):
        cache = model.prepare_eval_cache(packed_graphs, used_drugs, device)

    y_true = samples[:, 3].astype(np.int64, copy=True)
    rel = samples[:, 2].astype(np.int64, copy=True)
    y_prob = np.empty(total_rows, dtype=np.float64)
    total_loss = 0.0
    n = 0

    bar = tqdm(
        range(num_steps),
        desc=desc,
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
        mininterval=0.5,
        disable=not sys.stdout.isatty(),
    )
    for step in bar:
        s = step * bsz
        e = min(total_rows, s + bsz)
        chunk = torch.as_tensor(samples[s:e], dtype=torch.long, device=device)
        da, db, r = chunk[:, 0], chunk[:, 1], chunk[:, 2]
        y = chunk[:, 3].to(torch.float32)

        with amp_autocast(device, enabled=use_amp):
            logits_ab = model.score_from_cache(cache, da, db, r).float()
            if symmetric:
                logits_ba = model.score_from_cache(cache, db, da, r).float()
                logits = 0.5 * (logits_ab + logits_ba)
            else:
                logits = logits_ab

        loss = loss_fn(logits, y)
        cnt = y.numel()
        total_loss += float(loss.item()) * cnt
        n += cnt
        y_prob[s:e] = torch.sigmoid(logits).detach().cpu().numpy()

    y_pred = (y_prob >= 0.5).astype(np.int64)
    ap_by_relation, auc_by_relation = [], []
    for relation in np.unique(rel):
        mask = rel == relation
        yr, pr = y_true[mask], y_prob[mask]
        if np.unique(yr).size > 1:
            ap, auc = binary_ranking_metrics(yr, pr)
            ap_by_relation.append(ap)
            auc_by_relation.append(auc)
    macro_ap = float(np.mean(ap_by_relation)) if ap_by_relation else float("nan")
    macro_auc = float(np.mean(auc_by_relation)) if auc_by_relation else float("nan")
    micro_ap, micro_auc = binary_ranking_metrics(y_true, y_prob)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    denom = int(y_true.sum() + y_pred.sum())
    return {
        "loss": float(total_loss / max(n, 1)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "f1": float(2.0 * tp / denom) if denom else 0.0,
        "macro_ap": macro_ap,
        "micro_ap": micro_ap,
        "macro_auc": macro_auc,
        "micro_auc": micro_auc,
        "evaluated_relations": int(len(ap_by_relation)),
        "samples": int(n),
    }


def run_train_epoch(
    model: BaselineDDIModel,
    packed_graphs: PackedGraphStore,
    samples: np.ndarray,
    batch_size: int,
    opt: torch.optim.Optimizer,
    scaler,
    loss_fn: nn.Module,
    device: torch.device,
    desc: str,
    epoch: int,
    symmetric: bool,
    grad_clip: float,
    use_amp: bool,
) -> tuple[float, float]:
    """Run one complete training epoch over 100% of training mini-batches (zero truncation)."""
    model.on_epoch_start(packed_graphs)
    model.train()

    total_rows = len(samples)
    perm = torch.randperm(total_rows).numpy()
    num_steps = (total_rows + batch_size - 1) // batch_size

    base_lrs = [pg["lr"] for pg in opt.param_groups]
    running = 0.0
    count = 0
    correct = 0

    bar = tqdm(
        range(num_steps),
        desc=desc,
        dynamic_ncols=True,
        file=sys.stdout,
        leave=False,
        mininterval=0.5,
        disable=not sys.stdout.isatty(),
    )
    for step in bar:
        if epoch == 1 and num_steps > 1:
            warm_factor = 0.10 + 0.90 * ((step + 1) / num_steps)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * warm_factor

        s = step * batch_size
        e = min(total_rows, s + batch_size)
        chunk = torch.as_tensor(samples[perm[s:e]], dtype=torch.long, device=device)
        da, db, r = chunk[:, 0], chunk[:, 1], chunk[:, 2]
        y = chunk[:, 3].to(torch.float32)

        if symmetric:
            flip = torch.rand((da.numel(),), device=device) < 0.5
            da, db = torch.where(flip, db, da), torch.where(flip, da, db)

        opt.zero_grad(set_to_none=True)
        with amp_autocast(device, enabled=use_amp):
            logits, aux_loss = model.forward_batch(packed_graphs, da, db, r, is_train=True)
            bce_loss = loss_fn(logits.float(), y)
            loss = bce_loss + aux_loss.float()

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}, step {step}: {loss.item()}")

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()

        cnt = y.numel()
        running += float(loss.item()) * cnt
        count += cnt
        correct += int(((logits.detach().float() >= 0) == (y >= 0.5)).sum().item())

    if epoch == 1:
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr
    return float(running / max(count, 1)), float(correct / max(count, 1))


def experiment_id(model_name: str, dataset: str, split: str, fold: int, shared_cold: bool = False) -> str:
    cname = canonical_model_name(model_name)
    tag = "cold_shared" if shared_cold else split
    return f"{cname}__{dataset}__{tag}__fold{fold}"


def relpath_str(path: str | Path) -> str:
    """Convert any path inside PACKAGE_DIR to a clean relative path (zero hardcoded local paths)."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PACKAGE_DIR.resolve()))
    except ValueError:
        return str(p)


def checkpoint_paths(
    base_dir: Path,
    mode: str,
    model_name: str,
    dataset: str,
    split: str,
    fold: int,
    shared_cold: bool = False,
) -> dict[str, Path]:
    cname = canonical_model_name(model_name)
    ckpt_dir = (base_dir / "data_dry_run" / "checkpoints") if mode == "dry-run" else (base_dir / "checkpoints" / "sota_baselines")
    global_ckpt_dir = base_dir / "checkpoints"
    runs_dir = base_dir / "results" / "sota_baselines" / ("runs_dry_run" if mode == "dry-run" else "runs")
    logs_dir = base_dir / "results" / "sota_baselines" / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    global_ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    prefix = "dry_run_" if mode == "dry-run" else ""
    exp_id = experiment_id(cname, dataset, split, fold, shared_cold=shared_cold)
    return {
        "ckpt_dir": ckpt_dir,
        "runs_dir": runs_dir,
        "logs_dir": logs_dir,
        "exp_id": exp_id,
        "global_best": global_ckpt_dir / "best.pth",
        "best_ckpt": ckpt_dir / f"best_{prefix}{cname}_{dataset}_{split}_fold{fold}.pth",
        "resume_ckpt": ckpt_dir / f"{prefix}last_resume_{exp_id}.pt",
        "run_json": runs_dir / f"{exp_id}.json",
        "progress_json": logs_dir / "progress_status.json",
    }


def _update_global_best_pth(global_best_path: Path, checkpoint_payload: dict, mode: str) -> None:
    """Safely maintain canonical checkpoints/best.pth (dry-run never overwrites an existing full best.pth)."""
    if mode == "dry-run" and global_best_path.is_file():
        try:
            existing = safe_torch_load(global_best_path, map_location="cpu")
            if existing.get("mode") == "full":
                return
        except Exception:
            pass

    should_write = True
    if global_best_path.is_file():
        try:
            existing = safe_torch_load(global_best_path, map_location="cpu")
            if existing.get("mode") == mode:
                ex_acc = float(existing.get("best_val_accuracy", -1.0))
                new_acc = float(checkpoint_payload.get("best_val_accuracy", -1.0))
                if new_acc < ex_acc:
                    should_write = False
        except Exception:
            should_write = True

    if should_write:
        atomic_save(checkpoint_payload, global_best_path, json_file=False)


def update_progress_status(progress_path: Path, update_fields: dict) -> None:
    payload = {}
    if progress_path.is_file():
        try:
            payload = json.loads(progress_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    payload.update(update_fields)
    payload["updated_at"] = now_iso()
    atomic_save(payload, progress_path, json_file=True)


def _load_store_and_packed_graphs(
    data_dir: Path,
    dataset: str,
    data_path: str | None,
    max_positive: int | None,
    device: torch.device,
):
    """Load dataset + packed graphs from ./data/processed/<dataset>.pt when available, else raw + RDKit."""
    if data_path is None and max_positive is None:
        loaded = load_processed_dataset(data_dir, dataset)
        if loaded is not None:
            store, packed_cpu, _ = loaded
            resolved_raw = default_data_path(data_dir, dataset)
            packed_store = PackedGraphStore.from_packed_dict(packed_cpu, device=device)
            return store, resolved_raw, packed_store

    resolved_raw = data_path or default_data_path(data_dir, dataset)
    store = load_store(resolved_raw, dataset, max_positive=max_positive)
    graphs = {
        i: smiles_to_graph(store.smiles[i], drug_id=i)
        for i in tqdm(
            range(len(store.drug_ids)),
            desc="Molecules",
            file=sys.stdout,
            leave=False,
            mininterval=0.5,
            disable=not sys.stdout.isatty(),
        )
    }
    packed_store = PackedGraphStore(graphs, device=device)
    return store, resolved_raw, packed_store


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train one of the 9 Same-Protocol SOTA DDI Baselines.")
    p.add_argument("--mode", choices=("full", "dry-run"), default="full")
    p.add_argument("--model", required=True, help=f"Baseline model name ({', '.join(BASELINE_REGISTRY)})")
    p.add_argument("--dataset", choices=("drugbank", "twosides"), default="drugbank")
    p.add_argument("--split", choices=("warm", "one_cold", "two_cold"), default="warm")
    p.add_argument("--cold-evaluation", choices=("single", "shared"), default="single")
    p.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    p.add_argument("--data-dir", default=str(PACKAGE_DIR / "data"))
    p.add_argument("--data-path", default=None)
    p.add_argument("--protocol-dir", default="")
    p.add_argument("--epochs", type=int, default=None, help="Defaults to 100 in full mode (2 in dry-run).")
    p.add_argument("--batch-size", type=int, default=None, help="Defaults to 256 (DrugBank) / 2048 (TWOSIDES).")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eta-min", type=float, default=1e-6)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--negative-ratio", type=int, default=1)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-positive", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP float16 mixed precision.")
    p.add_argument("--force-rerun", action="store_true", help="Ignore existing completed runs and resume checkpoints.")
    p.add_argument("--keep-resume", action="store_true", help="Keep rolling last_resume_*.pt after training completes.")
    a = p.parse_args(argv)

    a.model = canonical_model_name(a.model)
    cfg = default_train_config(a.mode)
    if a.epochs is None:
        a.epochs = int(cfg["epochs"])
    if a.dataset == "twosides" and a.split != "warm":
        p.error("TWOSIDES supports --split warm (task1_warm) only")
    if a.batch_size is None:
        if a.mode == "dry-run":
            a.batch_size = 64
        else:
            a.batch_size = cfg["batch_size_twosides"] if a.dataset == "twosides" else cfg["batch_size_drugbank"]
    if a.mode == "dry-run" and str(a.data_dir).rstrip("/") in {"./data", "data"}:
        a.data_dir = "./data_dry_run"
    if not a.protocol_dir:
        a.protocol_dir = str(Path(a.data_dir) / "protocols") if a.mode == "dry-run" else "./protocols"
    return a


def train_single(a: argparse.Namespace) -> dict:
    model_name = canonical_model_name(a.model)
    meta = BASELINE_META[model_name]
    paths = checkpoint_paths(PACKAGE_DIR, a.mode, model_name, a.dataset, a.split, a.fold, shared_cold=False)
    exp_id = paths["exp_id"]
    data_dir = Path(a.data_dir)

    set_seed(a.seed)
    device = resolve_device(a.device)
    use_amp = (not a.no_amp) and (device.type == "cuda")

    store, data_path, packed_graphs = _load_store_and_packed_graphs(
        data_dir=data_dir,
        dataset=a.dataset,
        data_path=a.data_path,
        max_positive=a.max_positive,
        device=device,
    )
    a.symmetric = bool(store.symmetric)

    if not a.force_rerun and paths["run_json"].is_file() and paths["best_ckpt"].is_file():
        try:
            prev = json.loads(paths["run_json"].read_text(encoding="utf-8"))
            if (
                prev.get("completed")
                and prev.get("mode") == a.mode
                and prev.get("model_name") == model_name
                and prev.get("data_sha256") == store.raw_sha256
            ):
                print(
                    f"[RESUME-SKIP] {exp_id} already completed "
                    f"(best_epoch={prev.get('best_epoch')}, val_acc={fmt_metric(prev.get('val_metrics', {}).get('accuracy', float('nan')))}).",
                    flush=True,
                )
                return prev
        except Exception:
            pass

    train_ds, val_ds, test_ds, protocol = prepare_datasets(
        store=store,
        data_path=data_path,
        dataset=a.dataset,
        mode=a.split,
        split_seed=a.split_seed,
        eval_seed=a.eval_seed,
        train_seed=a.seed,
        negative_ratio=a.negative_ratio,
        max_positive=a.max_positive,
        protocol_dir=a.protocol_dir,
        include_train=True,
        fold=a.fold,
        val_fraction=a.val_fraction,
    )
    a.protocol_file = relpath_str(protocol)
    a.data_path = relpath_str(data_path)
    a.data_dir = relpath_str(data_dir)
    a.protocol_dir = relpath_str(a.protocol_dir)
    relation_count = int(store.positives[:, 2].max() + 1)

    graph_ctx: FoldGraphContext | None = None
    graph_digest = ""
    kb_source = "smiles_only"
    if meta["needs_graph_context"]:
        graph_ctx = build_fold_graph_context(
            store=store,
            train_indices=train_ds.indices,
            data_dir=data_dir,
            dataset=a.dataset,
            relation_count=relation_count,
        )
        graph_digest = graph_ctx.digest
        kb_source = graph_ctx.knowledge_source

    model = build_baseline_model(
        model_name=model_name,
        relation_count=relation_count,
        hidden_dim=a.hidden_dim,
        dropout=a.dropout,
        symmetric=a.symmetric,
        graph_ctx=graph_ctx,
    ).to(device)
    if graph_ctx is not None:
        model.bind_graph_context(graph_ctx, device)

    num_params = count_trainable_parameters(model)
    print(
        f"[{model_name}] {exp_id} | mode={a.mode} | device={device} (amp={use_amp}) | params={num_params:,} | "
        f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | "
        f"epochs={a.epochs} batch_size={a.batch_size} | kb={kb_source}",
        flush=True,
    )

    opt = build_optimizer(model, a.lr, a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.eta_min)
    scaler = make_grad_scaler(device, enabled=use_amp)
    loss_fn = nn.BCEWithLogitsLoss()

    saved_args = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(a).items()
        if k not in {"force_rerun"}
    }
    saved_args["data_sha256"] = store.raw_sha256
    saved_args["model_name"] = model_name

    best = -float("inf")
    best_loss = float("inf")
    patience_reference = -float("inf")
    wait = 0
    history: list[dict] = []
    start_epoch = 1
    best_checkpoint = None

    if not a.force_rerun and paths["resume_ckpt"].is_file():
        restored = safe_torch_load(paths["resume_ckpt"], map_location="cpu")
        if (
            restored.get("mode") == a.mode
            and restored.get("model_name") == model_name
            and restored.get("graph_context_digest", "") == graph_digest
        ):
            model.load_state_dict(restored["model"])
            opt.load_state_dict(restored["optimizer"])
            sched.load_state_dict(restored["scheduler"])
            if "scaler" in restored and restored["scaler"] is not None:
                try:
                    scaler.load_state_dict(restored["scaler"])
                except Exception:
                    pass
            best = float(restored["best"])
            best_loss = float(restored["best_loss"])
            patience_reference = float(restored["patience_reference"])
            wait = int(restored["wait"])
            history = list(restored["history"])
            best_checkpoint = restored.get("best_checkpoint")
            start_epoch = int(restored["epoch"]) + 1
            if best_checkpoint is not None:
                atomic_save(best_checkpoint, paths["best_ckpt"], json_file=False)
                _update_global_best_pth(paths["global_best"], best_checkpoint, a.mode)
            restore_rng(restored["rng"])
            print(
                f"[EPOCH-RESUME] {exp_id} restored at epoch {restored['epoch']} -> next={start_epoch} (patience={wait}/{a.patience})",
                flush=True,
            )
            del restored

    def save_resume(ep: int, completed: bool = False) -> None:
        atomic_save(
            {
                "version": 1,
                "schema": "sota9_resume_v1",
                "mode": a.mode,
                "exp_id": exp_id,
                "model_name": model_name,
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "args": saved_args,
                "graph_context_digest": graph_digest,
                "epoch": ep,
                "best": best,
                "best_loss": best_loss,
                "patience_reference": patience_reference,
                "wait": wait,
                "history": history,
                "rng": capture_rng(),
                "best_checkpoint": best_checkpoint,
                "completed": completed,
            },
            paths["resume_ckpt"],
            json_file=False,
        )

    update_progress_status(
        paths["progress_json"],
        {
            "status": "RUNNING",
            "mode": a.mode,
            "current_exp_id": exp_id,
            "model_name": model_name,
            "dataset": a.dataset,
            "split": a.split,
            "fold": a.fold,
            "epoch": start_epoch - 1,
            "total_epochs": a.epochs,
        },
    )

    for epoch in range(start_epoch, a.epochs + 1):
        train_ds.resample(epoch)
        t0 = time.time()
        epoch_lr = opt.param_groups[0]["lr"]
        tr_loss, tr_acc = run_train_epoch(
            model=model,
            packed_graphs=packed_graphs,
            samples=train_ds.samples,
            batch_size=a.batch_size,
            opt=opt,
            scaler=scaler,
            loss_fn=loss_fn,
            device=device,
            desc=f"Train {model_name} {epoch:03d}/{a.epochs:03d}",
            epoch=epoch,
            symmetric=a.symmetric,
            grad_clip=a.grad_clip,
            use_amp=use_amp,
        )
        val = evaluate_samples(
            model=model,
            packed_graphs=packed_graphs,
            samples=val_ds.samples,
            batch_size=a.batch_size,
            device=device,
            symmetric=a.symmetric,
            use_amp=use_amp,
            desc=f"Val   {model_name} {epoch:03d}/{a.epochs:03d}",
        )
        sched.step()
        elapsed = time.time() - t0
        score = float(val["accuracy"])
        va_loss = float(val["loss"])
        if not np.isfinite(score):
            raise RuntimeError(f"Validation accuracy is non-finite for {exp_id}")

        improved = score > best or (score == best and va_loss < best_loss)
        if score > patience_reference:
            patience_reference = score
            wait = 0
        else:
            wait += 1

        if improved:
            best = score
            best_loss = va_loss
            best_checkpoint = {
                "schema": "sota9_checkpoint_v1",
                "mode": a.mode,
                "exp_id": exp_id,
                "model_name": model_name,
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "args": saved_args,
                "graph_context_digest": graph_digest,
                "relation_count": relation_count,
                "trainable_params": num_params,
                "best_val_macro_ap": float(val["macro_ap"]),
                "best_val_accuracy": float(val["accuracy"]),
                "best_val_loss": float(best_loss),
                "val_metrics": val,
                "selection_metric": "accuracy",
                "best_selection_score": float(best),
                "epoch": int(epoch),
            }
            atomic_save(best_checkpoint, paths["best_ckpt"], json_file=False)
            _update_global_best_pth(paths["global_best"], best_checkpoint, a.mode)

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(tr_loss),
                "train_acc": float(tr_acc),
                "val": val,
                "lr": float(epoch_lr),
                "seconds": float(elapsed),
            }
        )
        done = epoch >= a.epochs or wait >= a.patience
        save_resume(epoch, completed=done)

        update_progress_status(
            paths["progress_json"],
            {
                "status": "RUNNING" if not done else "COMPLETED_TRAIN",
                "mode": a.mode,
                "current_exp_id": exp_id,
                "model_name": model_name,
                "dataset": a.dataset,
                "split": a.split,
                "fold": a.fold,
                "epoch": int(epoch),
                "total_epochs": int(a.epochs),
                "train_loss": round(float(tr_loss), 6),
                "train_acc": round(float(tr_acc), 6),
                "val_accuracy": round(float(score), 6),
                "best_val_accuracy": round(float(best), 6),
                "best_epoch": int(best_checkpoint["epoch"]) if best_checkpoint else int(epoch),
                "patience_wait": f"{wait}/{a.patience}",
            },
        )

        print(
            f"Epoch {epoch:03d}/{a.epochs:03d} | {exp_id} | lr={epoch_lr:.2e} | time={elapsed:.1f}s | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_acc={val['accuracy']:.4f} val_f1={val['f1']:.4f} "
            f"val_mAP={fmt_metric(val['macro_ap'])} val_mAUC={fmt_metric(val['macro_auc'])} | "
            f"pat={wait}/{a.patience}" + ("  [BEST]" if improved else ""),
            flush=True,
        )
        if wait >= a.patience:
            print(f"[{exp_id}] Early stopping at epoch {epoch}.", flush=True)
            break

    if best_checkpoint is None:
        raise RuntimeError(f"No valid checkpoint was produced for {exp_id}")

    best_row = next((r for r in history if r["epoch"] == best_checkpoint["epoch"]), history[-1])
    run_record = {
        "schema": "sota9_run_record_v1",
        "mode": a.mode,
        "exp_id": exp_id,
        "model_name": model_name,
        "cite_key": meta["cite_key"],
        "paradigm": meta["paradigm"],
        "modality": meta["modality"],
        "trainable_params": num_params,
        "dataset": a.dataset,
        "split": a.split,
        "task": TASK_LABELS.get(a.split, a.split),
        "fold": int(a.fold),
        "seed": int(a.seed),
        "best_epoch": int(best_checkpoint["epoch"]),
        "epochs_completed": int(history[-1]["epoch"]) if history else 0,
        "total_epochs": int(a.epochs),
        "val_metrics": best_row["val"],
        "train_loss": float(best_row["train_loss"]),
        "train_acc": float(best_row["train_acc"]),
        "checkpoint": relpath_str(paths["best_ckpt"]),
        "global_best_checkpoint": "checkpoints/best.pth",
        "protocol_file": relpath_str(protocol),
        "data_sha256": store.raw_sha256,
        "graph_context_digest": graph_digest,
        "knowledge_source": kb_source,
        "total_seconds": round(sum(float(r["seconds"]) for r in history), 2),
        "completed": True,
        "updated_at": now_iso(),
    }
    atomic_save(run_record, paths["run_json"], json_file=True)

    if not a.keep_resume:
        paths["resume_ckpt"].unlink(missing_ok=True)

    print(
        f"[DONE] {exp_id} | best_epoch={run_record['best_epoch']} | "
        f"best_val_acc={fmt_metric(best)} | saved={run_record['checkpoint']} (+ checkpoints/best.pth)",
        flush=True,
    )
    return run_record


def train_shared_cold(a: argparse.Namespace) -> dict[str, dict]:
    """Train one cold-start model per fold on DrugBank, saving independent Task 2 & Task 3 checkpoints."""
    if a.dataset != "drugbank" or a.split != "one_cold":
        raise ValueError("Shared cold training runs on DrugBank with --split one_cold")

    model_name = canonical_model_name(a.model)
    meta = BASELINE_META[model_name]
    shared_paths = checkpoint_paths(PACKAGE_DIR, a.mode, model_name, a.dataset, "one_cold", a.fold, shared_cold=True)
    task_paths = {
        "one_cold": checkpoint_paths(PACKAGE_DIR, a.mode, model_name, a.dataset, "one_cold", a.fold, shared_cold=False),
        "two_cold": checkpoint_paths(PACKAGE_DIR, a.mode, model_name, a.dataset, "two_cold", a.fold, shared_cold=False),
    }
    exp_id = shared_paths["exp_id"]
    data_dir = Path(a.data_dir)

    set_seed(a.seed)
    device = resolve_device(a.device)
    use_amp = (not a.no_amp) and (device.type == "cuda")

    store, data_path, packed_graphs = _load_store_and_packed_graphs(
        data_dir=data_dir,
        dataset=a.dataset,
        data_path=a.data_path,
        max_positive=a.max_positive,
        device=device,
    )
    a.symmetric = bool(store.symmetric)

    if not a.force_rerun and all(
        tp["run_json"].is_file() and tp["best_ckpt"].is_file() for tp in task_paths.values()
    ):
        try:
            prevs = {sp: json.loads(tp["run_json"].read_text(encoding="utf-8")) for sp, tp in task_paths.items()}
            if all(
                p.get("completed")
                and p.get("mode") == a.mode
                and p.get("model_name") == model_name
                and p.get("data_sha256") == store.raw_sha256
                for p in prevs.values()
            ):
                print(
                    f"[RESUME-SKIP] {exp_id} already completed "
                    f"(task2 val_acc={fmt_metric(prevs['one_cold']['val_metrics']['accuracy'])}, "
                    f"task3 val_acc={fmt_metric(prevs['two_cold']['val_metrics']['accuracy'])}).",
                    flush=True,
                )
                return prevs
        except Exception:
            pass

    val_datasets, protocols = {}, {}
    train_ds = None
    for sp in ("one_cold", "two_cold"):
        cur_tr, val_ds, _, proto = prepare_datasets(
            store=store,
            data_path=data_path,
            dataset=a.dataset,
            mode=sp,
            split_seed=a.split_seed,
            eval_seed=a.eval_seed,
            train_seed=a.seed,
            negative_ratio=a.negative_ratio,
            max_positive=a.max_positive,
            protocol_dir=a.protocol_dir,
            include_train=(sp == "one_cold"),
            fold=a.fold,
            val_fraction=a.val_fraction,
        )
        if cur_tr is not None:
            train_ds = cur_tr
        val_datasets[sp] = val_ds
        protocols[sp] = relpath_str(proto)

    with np.load(protocols["one_cold"], allow_pickle=False) as one, np.load(
        protocols["two_cold"], allow_pickle=False
    ) as two:
        for key in ("train_indices", "drug_groups"):
            if not np.array_equal(one[key], two[key]):
                raise ValueError(f"Task2/Task3 do not share {key}; refusing shared cold training")

    relation_count = int(store.positives[:, 2].max() + 1)
    graph_ctx: FoldGraphContext | None = None
    graph_digest = ""
    kb_source = "smiles_only"
    if meta["needs_graph_context"]:
        graph_ctx = build_fold_graph_context(
            store=store,
            train_indices=train_ds.indices,
            data_dir=data_dir,
            dataset=a.dataset,
            relation_count=relation_count,
        )
        graph_digest = graph_ctx.digest
        kb_source = graph_ctx.knowledge_source

    model = build_baseline_model(
        model_name=model_name,
        relation_count=relation_count,
        hidden_dim=a.hidden_dim,
        dropout=a.dropout,
        symmetric=a.symmetric,
        graph_ctx=graph_ctx,
    ).to(device)
    if graph_ctx is not None:
        model.bind_graph_context(graph_ctx, device)

    num_params = count_trainable_parameters(model)
    print(
        f"[{model_name}] {exp_id} (Shared Cold Task2+Task3) | mode={a.mode} | device={device} (amp={use_amp}) | "
        f"params={num_params:,} | train={len(train_ds)} val_t2={len(val_datasets['one_cold'])} "
        f"val_t3={len(val_datasets['two_cold'])} | epochs={a.epochs} batch_size={a.batch_size} | kb={kb_source}",
        flush=True,
    )

    opt = build_optimizer(model, a.lr, a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.eta_min)
    scaler = make_grad_scaler(device, enabled=use_amp)
    loss_fn = nn.BCEWithLogitsLoss()

    saved_args = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(a).items()
        if k not in {"force_rerun"}
    }
    saved_args["data_path"] = relpath_str(data_path)
    saved_args["data_dir"] = relpath_str(data_dir)
    saved_args["protocol_dir"] = relpath_str(a.protocol_dir)
    saved_args["protocol_files"] = protocols
    saved_args["data_sha256"] = store.raw_sha256
    saved_args["model_name"] = model_name

    selectors = {
        sp: {"best": -float("inf"), "best_loss": float("inf"), "wait": 0, "best_epoch": None}
        for sp in ("one_cold", "two_cold")
    }
    best_checkpoints: dict[str, dict | None] = {"one_cold": None, "two_cold": None}
    history: list[dict] = []
    start_epoch = 1

    if not a.force_rerun and shared_paths["resume_ckpt"].is_file():
        restored = safe_torch_load(shared_paths["resume_ckpt"], map_location="cpu")
        if (
            restored.get("mode") == a.mode
            and restored.get("model_name") == model_name
            and restored.get("graph_context_digest", "") == graph_digest
        ):
            model.load_state_dict(restored["model"])
            opt.load_state_dict(restored["optimizer"])
            sched.load_state_dict(restored["scheduler"])
            if "scaler" in restored and restored["scaler"] is not None:
                try:
                    scaler.load_state_dict(restored["scaler"])
                except Exception:
                    pass
            selectors = restored["selectors"]
            best_checkpoints = restored["best_checkpoints"]
            history = list(restored["history"])
            start_epoch = int(restored["epoch"]) + 1
            for sp, ck in best_checkpoints.items():
                if ck is not None:
                    atomic_save(ck, task_paths[sp]["best_ckpt"], json_file=False)
                    _update_global_best_pth(shared_paths["global_best"], ck, a.mode)
            restore_rng(restored["rng"])
            print(f"[EPOCH-RESUME] {exp_id} restored at epoch {restored['epoch']} -> next={start_epoch}", flush=True)
            del restored

    def save_resume(ep: int, completed: bool = False) -> None:
        atomic_save(
            {
                "version": 1,
                "schema": "sota9_shared_cold_resume_v1",
                "mode": a.mode,
                "exp_id": exp_id,
                "model_name": model_name,
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "args": saved_args,
                "graph_context_digest": graph_digest,
                "epoch": ep,
                "selectors": selectors,
                "best_checkpoints": best_checkpoints,
                "history": history,
                "rng": capture_rng(),
                "completed": completed,
            },
            shared_paths["resume_ckpt"],
            json_file=False,
        )

    for epoch in range(start_epoch, a.epochs + 1):
        train_ds.resample(epoch)
        t0 = time.time()
        epoch_lr = opt.param_groups[0]["lr"]
        tr_loss, tr_acc = run_train_epoch(
            model=model,
            packed_graphs=packed_graphs,
            samples=train_ds.samples,
            batch_size=a.batch_size,
            opt=opt,
            scaler=scaler,
            loss_fn=loss_fn,
            device=device,
            desc=f"Train {model_name} cold {epoch:03d}/{a.epochs:03d}",
            epoch=epoch,
            symmetric=a.symmetric,
            grad_clip=a.grad_clip,
            use_amp=use_amp,
        )
        val = {
            sp: evaluate_samples(
                model=model,
                packed_graphs=packed_graphs,
                samples=val_datasets[sp].samples,
                batch_size=a.batch_size,
                device=device,
                symmetric=a.symmetric,
                use_amp=use_amp,
                desc=f"Val {model_name} {sp} {epoch:03d}/{a.epochs:03d}",
            )
            for sp in ("one_cold", "two_cold")
        }
        sched.step()
        elapsed = time.time() - t0
        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(tr_loss),
                "train_acc": float(tr_acc),
                "val": val,
                "lr": float(epoch_lr),
                "seconds": float(elapsed),
            }
        )

        notices = []
        for sp in ("one_cold", "two_cold"):
            metrics = val[sp]
            score = float(metrics["accuracy"])
            st = selectors[sp]
            if not np.isfinite(score):
                raise RuntimeError(f"{sp} validation accuracy undefined for {exp_id}")
            improved = score > st["best"] or (score == st["best"] and float(metrics["loss"]) < st["best_loss"])
            st["wait"] = 0 if score > st["best"] else st["wait"] + 1
            if improved:
                st.update(best=score, best_loss=float(metrics["loss"]), best_epoch=int(epoch))
                task_args = {**saved_args, "split": sp, "protocol_file": protocols[sp]}
                ck_payload = {
                    "schema": "sota9_checkpoint_v1",
                    "mode": a.mode,
                    "exp_id": task_paths[sp]["exp_id"],
                    "model_name": model_name,
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "args": task_args,
                    "graph_context_digest": graph_digest,
                    "relation_count": relation_count,
                    "trainable_params": num_params,
                    "epoch": int(epoch),
                    "selection_metric": "accuracy",
                    "best_selection_score": float(score),
                    "best_val_accuracy": float(score),
                    "best_val_loss": float(metrics["loss"]),
                    "best_val_macro_ap": float(metrics["macro_ap"]),
                    "val_metrics": metrics,
                    "training_scheme": "shared_cold_sota9",
                }
                best_checkpoints[sp] = ck_payload
                atomic_save(ck_payload, task_paths[sp]["best_ckpt"], json_file=False)
                _update_global_best_pth(shared_paths["global_best"], ck_payload, a.mode)
                notices.append(f"BEST({sp}={score:.4f})")

        stopped = all(st["wait"] >= a.patience for st in selectors.values())
        save_resume(epoch, completed=(epoch >= a.epochs or stopped))
        update_progress_status(
            shared_paths["progress_json"],
            {
                "status": "RUNNING" if not (epoch >= a.epochs or stopped) else "COMPLETED_TRAIN",
                "mode": a.mode,
                "current_exp_id": exp_id,
                "model_name": model_name,
                "dataset": a.dataset,
                "split": "cold_shared",
                "fold": a.fold,
                "epoch": int(epoch),
                "total_epochs": int(a.epochs),
                "val_t2_accuracy": round(float(val["one_cold"]["accuracy"]), 6),
                "val_t3_accuracy": round(float(val["two_cold"]["accuracy"]), 6),
            },
        )
        print(
            f"Epoch {epoch:03d}/{a.epochs:03d} | {exp_id} | lr={epoch_lr:.2e} | time={elapsed:.1f}s | "
            f"t2_acc={val['one_cold']['accuracy']:.4f} ({selectors['one_cold']['wait']}/{a.patience}) | "
            f"t3_acc={val['two_cold']['accuracy']:.4f} ({selectors['two_cold']['wait']}/{a.patience}) "
            + (" ".join(notices) if notices else ""),
            flush=True,
        )
        if stopped:
            print(f"[{exp_id}] Shared early stopping: BOTH Task 2 & Task 3 reached patience.", flush=True)
            break

    records = {}
    for sp in ("one_cold", "two_cold"):
        ck = best_checkpoints[sp]
        if ck is None:
            raise RuntimeError(f"Shared cold training failed to save checkpoint for {sp}")
        best_row = next((r for r in history if r["epoch"] == ck["epoch"]), history[-1])
        rec = {
            "schema": "sota9_run_record_v1",
            "mode": a.mode,
            "exp_id": task_paths[sp]["exp_id"],
            "model_name": model_name,
            "cite_key": meta["cite_key"],
            "paradigm": meta["paradigm"],
            "modality": meta["modality"],
            "trainable_params": num_params,
            "dataset": a.dataset,
            "split": sp,
            "task": TASK_LABELS[sp],
            "fold": int(a.fold),
            "seed": int(a.seed),
            "best_epoch": int(ck["epoch"]),
            "epochs_completed": int(history[-1]["epoch"]) if history else 0,
            "total_epochs": int(a.epochs),
            "val_metrics": best_row["val"][sp],
            "train_loss": float(best_row["train_loss"]),
            "train_acc": float(best_row["train_acc"]),
            "checkpoint": relpath_str(task_paths[sp]["best_ckpt"]),
            "global_best_checkpoint": "checkpoints/best.pth",
            "protocol_file": protocols[sp],
            "data_sha256": store.raw_sha256,
            "graph_context_digest": graph_digest,
            "knowledge_source": kb_source,
            "training_scheme": "shared_cold_sota9",
            "total_seconds": round(sum(float(r["seconds"]) for r in history), 2),
            "completed": True,
            "updated_at": now_iso(),
        }
        atomic_save(rec, task_paths[sp]["run_json"], json_file=True)
        records[sp] = rec

    if not a.keep_resume:
        shared_paths["resume_ckpt"].unlink(missing_ok=True)
    return records


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.cold_evaluation == "shared":
        train_shared_cold(a)
    else:
        train_single(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
