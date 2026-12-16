#!/usr/bin/env python3
"""Evaluation, summary table generation, and integrity verification for SOTA DDI baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tarfile
import time
import warnings

warnings.filterwarnings("ignore", message=".*scatter_reduce.*")

import numpy as np
import torch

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
    build_baseline_model,
    canonical_model_name,
)
from train import (
    PACKAGE_DIR,
    SOTA_CKPT_DIR,
    SOTA_RESULTS_DIR,
    TASK_LABELS,
    atomic_save,
    checkpoint_paths,
    evaluate_samples,
    metric_header,
    metric_row,
    now_iso,
    relpath_str,
    resolve_device,
)

METRICS = ("loss", "accuracy", "f1", "macro_ap", "micro_ap", "macro_auc", "micro_auc")

BENCHMARK_TASKS = (
    ("drugbank", "warm", "drugbank_task1_warm", "DrugBank Warm-Start (S0)"),
    ("drugbank", "one_cold", "drugbank_task2_one_cold", "DrugBank One-Cold (S1)"),
    ("drugbank", "two_cold", "drugbank_task3_two_cold", "DrugBank Two-Cold (S2)"),
    ("twosides", "warm", "twosides_task1_warm", "TWOSIDES Top-200 (Warm Pair-Free)"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_protocol_file(saved_proto: str, data_dir: Path, mode: str) -> Path:
    p = Path(saved_proto)
    if p.is_file():
        return p
    for cand in (
        PACKAGE_DIR / "protocols" / p.name,
        data_dir / "protocols" / p.name,
        PACKAGE_DIR / saved_proto,
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Saved evaluation protocol missing: {saved_proto} (mode={mode})")


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path | None = None,
    data_path: str | Path | None = None,
    protocol_file: str | Path | None = None,
    batch_size: int = 512,
    device_str: str = "auto",
    output_file: str | Path | None = None,
    no_amp: bool = False,
) -> dict:
    """Independently evaluate a saved SOTA baseline checkpoint on 100% of its fixed test split."""
    t0 = time.time()
    ck_path = Path(checkpoint_path)
    if not ck_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ck_path}")

    ck = safe_torch_load(ck_path, map_location="cpu")
    cfg = ck["args"]
    mode = str(ck.get("mode", cfg.get("mode", "full")))
    model_name = canonical_model_name(ck.get("model_name") or cfg["model"])
    meta = BASELINE_META[model_name]

    device = resolve_device(device_str)
    use_amp = (not no_amp) and (device.type == "cuda")
    resolved_data_dir = Path(data_dir) if data_dir else Path(cfg.get("data_dir", "./data"))
    if not resolved_data_dir.is_dir():
        resolved_data_dir = PACKAGE_DIR / ("data_dry_run" if mode == "dry-run" else "data")

    dataset = str(cfg["dataset"])
    split = str(cfg["split"])
    fold = int(cfg["fold"])
    max_pos = cfg.get("max_positive")

    loaded = load_processed_dataset(resolved_data_dir, dataset) if (data_path is None and max_pos is None) else None
    if loaded is not None:
        store, packed_cpu, _ = loaded
        resolved_raw = default_data_path(resolved_data_dir, dataset)
        packed_graphs = PackedGraphStore.from_packed_dict(packed_cpu, device=device)
    else:
        resolved_raw = str(data_path) if data_path else default_data_path(resolved_data_dir, dataset)
        store = load_store(resolved_raw, dataset, max_positive=max_pos)
        graphs_dict = {i: smiles_to_graph(store.smiles[i], drug_id=i) for i in range(len(store.drug_ids))}
        packed_graphs = PackedGraphStore(graphs_dict, device=device)

    saved_proto = str(protocol_file) if protocol_file else str(cfg["protocol_file"])
    proto_path = _resolve_protocol_file(saved_proto, resolved_data_dir, mode=mode)

    _, _, test_ds, protocol = prepare_datasets(
        store=store,
        data_path=resolved_raw,
        dataset=dataset,
        mode=split,
        split_seed=int(cfg["split_seed"]),
        eval_seed=int(cfg["eval_seed"]),
        train_seed=int(cfg["seed"]),
        negative_ratio=int(cfg["negative_ratio"]),
        max_positive=max_pos,
        protocol_file=proto_path,
        include_train=False,
        fold=fold,
        val_fraction=float(cfg["val_fraction"]),
    )
    with np.load(protocol, allow_pickle=False) as archive:
        train_indices = archive["train_indices"].copy()

    relation_count = int(ck["relation_count"])
    graph_ctx: FoldGraphContext | None = None
    if meta["needs_graph_context"]:
        graph_ctx = build_fold_graph_context(
            store=store,
            train_indices=train_indices,
            data_dir=resolved_data_dir,
            dataset=dataset,
            relation_count=relation_count,
        )
        if ck.get("graph_context_digest") and ck["graph_context_digest"] != graph_ctx.digest:
            raise ValueError(
                f"Graph context digest mismatch: checkpoint={ck['graph_context_digest']} vs computed={graph_ctx.digest}"
            )

    model = build_baseline_model(
        model_name=model_name,
        relation_count=relation_count,
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
        symmetric=bool(store.symmetric),
        graph_ctx=graph_ctx,
    ).to(device)
    model.load_state_dict(ck["model"])
    if graph_ctx is not None:
        model.bind_graph_context(graph_ctx, device)

    result = evaluate_samples(
        model=model,
        packed_graphs=packed_graphs,
        samples=test_ds.samples,
        batch_size=batch_size,
        device=device,
        symmetric=bool(store.symmetric),
        use_amp=use_amp,
        desc=f"Test [{model_name}] {dataset}/{split} fold {fold}",
    )
    result.update(
        {
            "mode": mode,
            "model_name": model_name,
            "cite_key": meta["cite_key"],
            "dataset": dataset,
            "split": split,
            "task": TASK_LABELS.get(split, split),
            "fold": fold,
            "seed": int(cfg["seed"]),
            "best_epoch": int(ck["epoch"]),
            "threshold": 0.5,
            "negative_ratio": int(cfg["negative_ratio"]),
            "symmetric_eval": bool(store.symmetric),
            "checkpoint": relpath_str(ck_path),
            "checkpoint_sha256": sha256_file(ck_path),
            "protocol_file": relpath_str(protocol),
            "seconds": round(time.time() - t0, 2),
        }
    )

    if output_file:
        atomic_save(result, output_file, json_file=True)

    paths = checkpoint_paths(PACKAGE_DIR, mode, model_name, dataset, split, fold, shared_cold=False)
    if paths["run_json"].is_file():
        rec = json.loads(paths["run_json"].read_text(encoding="utf-8"))
        rec["test_metrics"] = {k: result[k] for k in METRICS + ("evaluated_relations", "samples")}
        rec["test_seconds"] = result["seconds"]
        rec["checkpoint_sha256"] = result["checkpoint_sha256"]
        rec["tested"] = True
        rec["tested_at"] = now_iso()
        atomic_save(rec, paths["run_json"], json_file=True)

    print(
        f"\n[TEST COMPLETE] [{model_name}] {dataset}/{split} fold={fold} | best_epoch={ck['epoch']} | "
        f"samples={result['samples']} | time={result['seconds']:.1f}s",
        flush=True,
    )
    print(metric_header())
    print(metric_row("Test", result), flush=True)
    return result


def _sanitize_float(val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite metric detected: {val}")
    return f


def _aggregate_metric_list(records: list[dict], section: str) -> dict:
    out = {}
    for k in METRICS:
        vals = []
        for rec in records:
            m = rec.get(section) or {}
            if k in m and m[k] is not None:
                vals.append(_sanitize_float(m[k]))
        if vals:
            out[k] = {
                "mean": round(statistics.mean(vals), 6),
                "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
                "n": len(vals),
            }
    return out


def _fmt_tex_cell(task_entry: dict | None, metric_key: str) -> str:
    if not task_entry:
        return "--"
    tm = task_entry.get("test_metrics") or {}
    if metric_key not in tm:
        return "--"
    mv = float(tm[metric_key]["mean"])
    sv = float(tm[metric_key]["std"])
    n = int(tm[metric_key].get("n", 1))
    if n <= 1:
        return f"{mv:.4f}"
    return f"{mv:.4f} $\\pm$ {sv:.4f}"


def _fmt_csv_pm(task_entry: dict | None, metric_key: str) -> str:
    if not task_entry:
        return ""
    tm = task_entry.get("test_metrics") or {}
    if metric_key not in tm:
        return ""
    mv = float(tm[metric_key]["mean"])
    sv = float(tm[metric_key]["std"])
    n = int(tm[metric_key].get("n", 1))
    return f"{mv:.4f}" if n <= 1 else f"{mv:.4f}±{sv:.4f}"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _render_table1_latex(models_summary: dict, mode: str) -> str:
    """Render exact manuscript booktabs Table 1 for the 9 Same-Protocol SOTA Baselines."""
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        (
            r"\caption{Same-protocol benchmark performance of nine cross-paradigm state-of-the-art DDI "
            r"baselines across DrugBank (Warm-Start S0, One-Cold S1, Two-Cold S2) and TWOSIDES Top-200 "
            r"(Warm Pair-Free) under unified 5-fold cross-validation (mean $\pm$ SD"
            + ("; local dry-run smoke test" if mode == "dry-run" else "")
            + r").}"
        ),
        r"\label{tab:sota_baselines}",
        r"\renewcommand{\arraystretch}{1.18}",
        r"\setlength{\aboverulesep}{2.5pt}",
        r"\setlength{\belowrulesep}{2.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc@{\hspace{1.4em}}cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{DrugBank Warm-Start (S0)}} & \multicolumn{4}{c}{\textbf{TWOSIDES Top-200 (Warm Pair-Free)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Method} & \textbf{Accuracy} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} & \textbf{Accuracy} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} \\",
        r"\midrule",
    ]
    for m_name in BASELINE_REGISTRY:
        cite_key = BASELINE_META[m_name]["cite_key"]
        m_tasks = models_summary.get(m_name, {})
        db_w = m_tasks.get("drugbank_task1_warm")
        ts_w = m_tasks.get("twosides_task1_warm")
        cells = [
            _fmt_tex_cell(db_w, "accuracy"),
            _fmt_tex_cell(db_w, "f1"),
            _fmt_tex_cell(db_w, "macro_ap"),
            _fmt_tex_cell(db_w, "macro_auc"),
            _fmt_tex_cell(ts_w, "accuracy"),
            _fmt_tex_cell(ts_w, "f1"),
            _fmt_tex_cell(ts_w, "macro_ap"),
            _fmt_tex_cell(ts_w, "macro_auc"),
        ]
        lines.append(f"{m_name}~\\citep{{{cite_key}}} & " + " & ".join(cells) + r" \\")

    lines += [
        r"\midrule\addlinespace[4pt]",
        r"& \multicolumn{4}{c}{\textbf{DrugBank One-Cold (S1)}} & \multicolumn{4}{c}{\textbf{DrugBank Two-Cold (S2)}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"\textbf{Method} & \textbf{Accuracy} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} & \textbf{Accuracy} & \textbf{F1} & \textbf{Macro-AP} & \textbf{Macro-AUC} \\",
        r"\midrule",
    ]
    for m_name in BASELINE_REGISTRY:
        m_tasks = models_summary.get(m_name, {})
        db_s1 = m_tasks.get("drugbank_task2_one_cold")
        db_s2 = m_tasks.get("drugbank_task3_two_cold")
        cells = [
            _fmt_tex_cell(db_s1, "accuracy"),
            _fmt_tex_cell(db_s1, "f1"),
            _fmt_tex_cell(db_s1, "macro_ap"),
            _fmt_tex_cell(db_s1, "macro_auc"),
            _fmt_tex_cell(db_s2, "accuracy"),
            _fmt_tex_cell(db_s2, "f1"),
            _fmt_tex_cell(db_s2, "macro_ap"),
            _fmt_tex_cell(db_s2, "macro_auc"),
        ]
        lines.append(f"{m_name} & " + " & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def aggregate_results(mode: str = "full") -> dict:
    """Aggregate all completed baseline runs into metrics_summary.json, Table 1 CSV/LaTeX, and all_runs.csv."""
    runs_dir = SOTA_RESULTS_DIR / ("runs_dry_run" if mode == "dry-run" else "runs")
    tables_dir = SOTA_RESULTS_DIR / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    run_records: list[dict] = []
    if runs_dir.is_dir():
        for jf in sorted(runs_dir.glob("*.json")):
            rec = json.loads(jf.read_text(encoding="utf-8"))
            if rec.get("completed") and rec.get("mode") == mode and rec.get("model_name") in BASELINE_META:
                run_records.append(rec)

    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for rec in run_records:
        key = (str(rec["model_name"]), str(rec["dataset"]), str(rec["split"]))
        grouped.setdefault(key, []).append(rec)
    for key in grouped:
        grouped[key].sort(key=lambda r: int(r["fold"]))

    models_summary: dict[str, dict] = {}
    table1_rows: list[dict] = []
    for m_name in BASELINE_REGISTRY:
        meta = BASELINE_META[m_name]
        models_summary[m_name] = {}
        for ds_name, sp_name, task_id, display_name in BENCHMARK_TASKS:
            recs = grouped.get((m_name, ds_name, sp_name), [])
            tested_recs = [r for r in recs if r.get("test_metrics")]
            val_agg = _aggregate_metric_list(recs, "val_metrics") if recs else {}
            test_agg = _aggregate_metric_list(tested_recs, "test_metrics") if tested_recs else {}
            entry = {
                "model_name": m_name,
                "cite_key": meta["cite_key"],
                "dataset": ds_name,
                "split": sp_name,
                "task_id": task_id,
                "display_name": display_name,
                "folds_completed": len(recs),
                "folds_tested": len(tested_recs),
                "val_metrics": val_agg,
                "test_metrics": test_agg,
            }
            if recs:
                models_summary[m_name][task_id] = entry

            row = {
                "model": m_name,
                "cite_key": meta["cite_key"],
                "task_id": task_id,
                "dataset": ds_name,
                "split": sp_name,
                "display_name": display_name,
                "folds": f"{len(tested_recs)}/5",
                "acc_pm": _fmt_csv_pm(entry if recs else None, "accuracy"),
                "f1_pm": _fmt_csv_pm(entry if recs else None, "f1"),
                "macro_ap_pm": _fmt_csv_pm(entry if recs else None, "macro_ap"),
                "macro_auc_pm": _fmt_csv_pm(entry if recs else None, "macro_auc"),
            }
            for k in METRICS:
                if k in test_agg:
                    row[f"test_{k}_mean"] = f"{test_agg[k]['mean']:.6f}"
                    row[f"test_{k}_std"] = f"{test_agg[k]['std']:.6f}"
                else:
                    row[f"test_{k}_mean"] = ""
                    row[f"test_{k}_std"] = ""
            table1_rows.append(row)

    table1_cols = [
        "model", "cite_key", "task_id", "dataset", "split", "display_name", "folds",
        "acc_pm", "f1_pm", "macro_ap_pm", "macro_auc_pm",
    ] + [f"test_{k}_{s}" for k in METRICS for s in ("mean", "std")]
    _write_csv(tables_dir / "table1_sota_baselines.csv", table1_cols, table1_rows)

    tex_content = _render_table1_latex(models_summary, mode=mode)
    _write_text_atomic(tables_dir / "table1_sota_baselines.tex", tex_content)

    all_cols = [
        "exp_id", "mode", "model_name", "dataset", "split", "fold", "seed", "best_epoch",
        "trainable_params", "val_acc", "val_f1", "val_macro_ap", "val_macro_auc", "val_loss",
        "test_acc", "test_f1", "test_macro_ap", "test_micro_ap", "test_macro_auc", "test_micro_auc", "test_loss",
        "checkpoint",
    ]
    flat_rows = []
    for rec in run_records:
        vm = rec.get("val_metrics") or {}
        tm = rec.get("test_metrics") or {}
        flat_rows.append(
            {
                "exp_id": rec["exp_id"],
                "mode": rec["mode"],
                "model_name": rec["model_name"],
                "dataset": rec["dataset"],
                "split": rec["split"],
                "fold": rec["fold"],
                "seed": rec["seed"],
                "best_epoch": rec["best_epoch"],
                "trainable_params": rec.get("trainable_params", ""),
                "val_acc": f"{vm['accuracy']:.6f}" if "accuracy" in vm else "",
                "val_f1": f"{vm['f1']:.6f}" if "f1" in vm else "",
                "val_macro_ap": f"{vm['macro_ap']:.6f}" if "macro_ap" in vm else "",
                "val_macro_auc": f"{vm['macro_auc']:.6f}" if "macro_auc" in vm else "",
                "val_loss": f"{vm['loss']:.6f}" if "loss" in vm else "",
                "test_acc": f"{tm['accuracy']:.6f}" if "accuracy" in tm else "",
                "test_f1": f"{tm['f1']:.6f}" if "f1" in tm else "",
                "test_macro_ap": f"{tm['macro_ap']:.6f}" if "macro_ap" in tm else "",
                "test_micro_ap": f"{tm['micro_ap']:.6f}" if "micro_ap" in tm else "",
                "test_macro_auc": f"{tm['macro_auc']:.6f}" if "macro_auc" in tm else "",
                "test_micro_auc": f"{tm['micro_auc']:.6f}" if "micro_auc" in tm else "",
                "test_loss": f"{tm['loss']:.6f}" if "loss" in tm else "",
                "checkpoint": rec.get("checkpoint", ""),
            }
        )
    _write_csv(tables_dir / "all_runs.csv", all_cols, flat_rows)

    best_pth = PACKAGE_DIR / "checkpoints" / "best.pth"
    summary = {
        "schema": "sota9_metrics_summary_v1",
        "benchmark_suite": "9-Baseline Same-Protocol SOTA DDI Benchmark",
        "mode": mode,
        "generated_at": now_iso(),
        "registered_baselines": list(BASELINE_REGISTRY),
        "total_completed_runs": len(run_records),
        "total_tested_runs": sum(1 for r in run_records if r.get("test_metrics")),
        "best_checkpoint": {
            "path": "checkpoints/best.pth",
            "exists": best_pth.is_file(),
            "size_bytes": int(best_pth.stat().st_size) if best_pth.is_file() else 0,
            "sha256": sha256_file(best_pth) if best_pth.is_file() else "",
        },
        "models": models_summary,
        "runs": run_records,
    }
    atomic_save(summary, SOTA_RESULTS_DIR / "metrics_summary.json", json_file=True)
    return summary


def verify_results(mode: str = "full", data_dir: str | Path | None = None, strict_all: bool = False) -> tuple[bool, dict]:
    if data_dir is None:
        data_dir = PACKAGE_DIR / "data"
    """Audit checkpoints/best.pth, all 9 baselines, zero NaN/Inf, and untruncated dataset manifest."""
    summary = aggregate_results(mode=mode)
    errors: list[str] = []
    checks: list[str] = []

    best_pth = PACKAGE_DIR / "checkpoints" / "best.pth"
    if not best_pth.is_file() or best_pth.stat().st_size == 0:
        errors.append("Missing or empty canonical checkpoint: checkpoints/best.pth")
    else:
        try:
            ck = safe_torch_load(best_pth, map_location="cpu")
            if "model" not in ck or not isinstance(ck["model"], dict) or len(ck["model"]) == 0:
                errors.append("checkpoints/best.pth does not contain a valid model state_dict")
            else:
                checks.append(
                    f"checkpoints/best.pth verified ({best_pth.stat().st_size / (1024 * 1024):.2f} MB, "
                    f"{len(ck['model'])} state_dict tensors, model={ck.get('model_name', 'unknown')})"
                )
        except Exception as exc:
            errors.append(f"Failed to load checkpoints/best.pth: {exc}")

    metrics_path = SOTA_RESULTS_DIR / "metrics_summary.json"
    if not metrics_path.is_file():
        errors.append("Missing results/metrics_summary.json")
    else:
        raw_txt = metrics_path.read_text(encoding="utf-8")
        if "NaN" in raw_txt or "Infinity" in raw_txt:
            errors.append("results/metrics_summary.json contains NaN or Infinity values")
        else:
            checks.append("results/metrics_summary.json verified free of NaN/Infinity")

    for tbl_name in ("table1_sota_baselines.csv", "table1_sota_baselines.tex", "all_runs.csv"):
        tf = SOTA_RESULTS_DIR / "tables" / tbl_name
        if not tf.is_file() or tf.stat().st_size == 0:
            errors.append(f"Missing or empty aggregated table: results/tables/{tbl_name}")
        else:
            checks.append(f"Verified results/tables/{tbl_name}")

    runs = summary.get("runs", [])
    tested_by_model: dict[str, set[str]] = {m: set() for m in BASELINE_REGISTRY}
    if not runs:
        errors.append(f"No completed baseline experiment runs found for mode='{mode}'")
    else:
        tested = 0
        for rec in runs:
            ck_rel = rec.get("checkpoint", "")
            ck_file = PACKAGE_DIR / ck_rel if ck_rel else Path("")
            if (not ck_file.is_file()) and ck_rel:
                alt_ck = SOTA_CKPT_DIR / Path(ck_rel).name
                if alt_ck.is_file():
                    ck_file = alt_ck
            if not ck_file.is_file() or ck_file.stat().st_size == 0:
                errors.append(f"Missing per-run best checkpoint for {rec['exp_id']}: {ck_rel}")
            tm = rec.get("test_metrics")
            if tm:
                tested += 1
                m_name = rec["model_name"]
                t_id = f"{rec['dataset']}_{rec['task']}"
                tested_by_model.setdefault(m_name, set()).add(t_id)
                for mkey in ("accuracy", "f1", "macro_ap", "micro_ap", "macro_auc", "micro_auc"):
                    val = float(tm.get(mkey, float("nan")))
                    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                        errors.append(f"Out-of-bounds test metric {mkey}={val} in {rec['exp_id']}")
                loss_val = float(tm.get("loss", float("nan")))
                if not math.isfinite(loss_val) or loss_val < 0.0:
                    errors.append(f"Invalid test loss={loss_val} in {rec['exp_id']}")
        if tested == 0:
            errors.append(f"Zero tested runs found for mode='{mode}'")
        else:
            checks.append(f"Verified {tested}/{len(runs)} completed runs have valid finite test metrics and best checkpoints")

    tested_models = [m for m in BASELINE_REGISTRY if tested_by_model.get(m)]
    missing_models = [m for m in BASELINE_REGISTRY if not tested_by_model.get(m)]
    expected_task_ids = {t[2] for t in BENCHMARK_TASKS}
    incomplete_4task_models = [
        m for m in BASELINE_REGISTRY if tested_by_model.get(m, set()) != expected_task_ids
    ]

    if mode == "dry-run" or strict_all:
        if missing_models:
            errors.append(f"Missing baseline(s) in {mode} verification: {missing_models}")
        elif incomplete_4task_models:
            errors.append(f"Baseline(s) missing one or more of the 4 benchmark tasks: {incomplete_4task_models}")
        else:
            checks.append("All 9/9 SOTA baselines verified across all 4 benchmark tasks (S0, S1, S2, TWOSIDES)")
    else:
        checks.append(
            f"Baseline coverage: {len(tested_models)}/9 models tested "
            f"(complete 4-task: {len(BASELINE_REGISTRY) - len(incomplete_4task_models)}/9)"
        )

    d_dir = Path(data_dir)
    if mode == "dry-run" and str(data_dir).rstrip("/") in {"./data", "data"}:
        d_dir = PACKAGE_DIR / "data_dry_run"
    manifest_path = d_dir / "processed" / "dataset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if mode == "full" and (manifest.get("mode") != "full" or manifest.get("truncated", True)):
            errors.append(f"Processed manifest at {relpath_str(manifest_path)} is not full untruncated mode")
        else:
            checks.append(f"Dataset manifest verified ({relpath_str(manifest_path)}, mode={manifest.get('mode')})")
    elif mode == "full":
        errors.append(f"Missing processed dataset manifest: {relpath_str(manifest_path)}")

    report = {
        "schema": "sota9_integrity_report_v1",
        "mode": mode,
        "status": "PASSED" if not errors else "FAILED",
        "verified_at": now_iso(),
        "passed_checks": checks,
        "errors": errors,
        "tested_models": tested_models,
        "missing_models": missing_models,
        "best_pth_sha256": sha256_file(best_pth) if best_pth.is_file() else "",
        "metrics_summary_sha256": sha256_file(metrics_path) if metrics_path.is_file() else "",
        "total_completed_runs": len(runs),
        "total_tested_runs": summary.get("total_tested_runs", 0),
    }
    report_path = SOTA_RESULTS_DIR / "integrity_report.json"
    atomic_save(report, report_path, json_file=True)

    print("=" * 74)
    print(f"9-BASELINE SOTA INTEGRITY AUDIT ({mode.upper()}): {report['status']}")
    print("=" * 74)
    for c in checks:
        print(f"  [PASS] {c}")
    for e in errors:
        print(f"  [FAIL] {e}")
    print("=" * 74, flush=True)
    return len(errors) == 0, report


def package_results(mode: str = "full", data_dir: str | Path | None = None, strict_all: bool = False) -> Path:
    if data_dir is None:
        data_dir = PACKAGE_DIR / "data"
    """Verify and package checkpoints/best.pth + checkpoints/*best*.pth + results/ into experiment_results_bundle.tar.gz."""
    ok, report = verify_results(mode=mode, data_dir=data_dir, strict_all=strict_all)
    if not ok:
        raise RuntimeError(f"Refusing to package failed verification: {report['errors']}")

    bundle_path = PACKAGE_DIR / "experiment_results_bundle.tar.gz"
    ckpt_dir = SOTA_CKPT_DIR
    results_dir = SOTA_RESULTS_DIR

    files_to_bundle: list[Path] = []
    best_pth = PACKAGE_DIR / "checkpoints" / "best.pth"
    if best_pth.is_file():
        files_to_bundle.append(best_pth)
    for p in sorted(ckpt_dir.glob("*best*.pth")):
        if p.is_file() and p not in files_to_bundle:
            if mode == "full" and p.name.startswith("best_dry_run_"):
                continue
            files_to_bundle.append(p)

    for fname in ("metrics_summary.json", "integrity_report.json"):
        fp = results_dir / fname
        if fp.is_file():
            files_to_bundle.append(fp)

    runs_subdir = "runs_dry_run" if mode == "dry-run" else "runs"
    for subdir in ("tables", runs_subdir, "logs"):
        sd = results_dir / subdir
        if sd.is_dir():
            for fp in sorted(sd.rglob("*")):
                if fp.is_file() and not fp.name.startswith("."):
                    files_to_bundle.append(fp)

    tmp_tar = bundle_path.with_name(f"{bundle_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tarfile.open(tmp_tar, "w:gz") as tar:
            for fp in files_to_bundle:
                arcname = str(fp.relative_to(PACKAGE_DIR))
                tar.add(fp, arcname=arcname)
        os.replace(tmp_tar, bundle_path)
    finally:
        tmp_tar.unlink(missing_ok=True)

    digest = sha256_file(bundle_path)
    sha_file = PACKAGE_DIR / "experiment_results_bundle.tar.gz.sha256"
    _write_text_atomic(sha_file, f"{digest}  experiment_results_bundle.tar.gz\n")

    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"[PACKAGED] {bundle_path} ({size_mb:.2f} MB, {len(files_to_bundle)} files)", flush=True)
    print(f"[SHA-256]  {digest}", flush=True)
    return bundle_path


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate, aggregate, verify, and package 9-Baseline SOTA results.")
    p.add_argument("--checkpoint", default=None, help="Path to a single checkpoint (.pth) to evaluate on its test split.")
    p.add_argument("--mode", choices=("full", "dry-run"), default="full")
    p.add_argument("--data-dir", default=str(PACKAGE_DIR / "data"))
    p.add_argument("--data-path", default=None)
    p.add_argument("--protocol-file", default=None)
    p.add_argument("--output-file", default=None)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--aggregate", action="store_true", help="Aggregate completed runs into metrics_summary.json & Table 1.")
    p.add_argument("--verify", action="store_true", help="Verify checkpoints/best.pth, baselines & zero NaN/Inf.")
    p.add_argument("--strict-all", action="store_true", help="Require all 9/9 baselines across all 4 tasks to pass --verify.")
    p.add_argument("--package", action="store_true", help="Verify and create experiment_results_bundle.tar.gz.")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.checkpoint:
        evaluate_checkpoint(
            checkpoint_path=a.checkpoint,
            data_dir=a.data_dir,
            data_path=a.data_path,
            protocol_file=a.protocol_file,
            batch_size=a.batch_size,
            device_str=a.device,
            output_file=a.output_file,
            no_amp=a.no_amp,
        )
    if a.package:
        package_results(mode=a.mode, data_dir=a.data_dir, strict_all=a.strict_all)
    elif a.verify:
        ok, _ = verify_results(mode=a.mode, data_dir=a.data_dir, strict_all=a.strict_all)
        if not ok:
            return 1
    elif a.aggregate or not a.checkpoint:
        summary = aggregate_results(mode=a.mode)
        print(
            f"[AGGREGATED] mode={a.mode} | completed_runs={summary['total_completed_runs']} | "
            f"tested_runs={summary['total_tested_runs']} | wrote results/metrics_summary.json & results/tables/table1_sota_baselines.{{csv,tex}}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
