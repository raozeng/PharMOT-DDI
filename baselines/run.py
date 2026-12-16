#!/usr/bin/env python3
"""Command-line orchestrator for running and verifying the nine SOTA DDI baselines."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import torch

from model import BASELINE_GROUPS, BASELINE_META, BASELINE_REGISTRY, canonical_model_name
from test import aggregate_results, evaluate_checkpoint, main as test_main, package_results, verify_results
from train import (
    PACKAGE_DIR,
    SOTA_CKPT_DIR,
    SOTA_RESULTS_DIR,
    TASK_LABELS,
    fmt_metric,
    main as train_main,
    parse_args as parse_train_args,
    train_shared_cold,
    train_single,
    update_progress_status,
)


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_model_list(models_csv: str | None = None, group: str | None = None) -> list[str]:
    if models_csv:
        out: list[str] = []
        for raw in models_csv.split(","):
            raw = raw.strip()
            if not raw:
                continue
            cname = canonical_model_name(raw)
            if cname not in out:
                out.append(cname)
        if not out:
            raise ValueError("Empty --models list provided")
        return out
    g_key = str(group or "all").strip().lower()
    if g_key not in BASELINE_GROUPS:
        raise ValueError(f"Unknown --group '{group}'. Valid groups: {', '.join(BASELINE_GROUPS)}")
    return list(BASELINE_GROUPS[g_key])


def _run_and_test_fold(
    mode: str,
    model_name: str,
    dataset: str,
    split: str,
    fold: int,
    data_dir: str,
    epochs: int | None,
    batch_size: int | None,
    device: str,
    seed: int,
    force_rerun: bool,
    cold_evaluation: str = "single",
    no_amp: bool = False,
) -> dict[str, dict]:
    """Train (with auto-resume) and independently evaluate a single fold (or shared Task 2 + Task 3 cold fold)."""
    cname = canonical_model_name(model_name)
    fold_seed = int(seed) + int(fold) - 1

    argv = [
        "--mode", mode,
        "--model", cname,
        "--dataset", dataset,
        "--split", split,
        "--cold-evaluation", cold_evaluation,
        "--fold", str(fold),
        "--data-dir", str(data_dir),
        "--seed", str(fold_seed),
        "--device", str(device),
    ]
    if epochs is not None:
        argv += ["--epochs", str(epochs)]
    if batch_size is not None:
        argv += ["--batch-size", str(batch_size)]
    if force_rerun:
        argv.append("--force-rerun")
    if no_amp:
        argv.append("--no-amp")

    a = parse_train_args(argv)
    if cold_evaluation == "shared":
        records = train_shared_cold(a)
        splits_to_test = ("one_cold", "two_cold")
    else:
        records = {split: train_single(a)}
        splits_to_test = (split,)

    for sp in splits_to_test:
        rec = records[sp]
        if not force_rerun and rec.get("tested") and rec.get("test_metrics"):
            print(
                f"[RESUME-SKIP-TEST] {rec['exp_id']} already tested "
                f"(test_acc={fmt_metric(rec['test_metrics'].get('accuracy', float('nan')))}).",
                flush=True,
            )
            continue
        ck_path = PACKAGE_DIR / rec["checkpoint"]
        if not ck_path.is_file():
            alt_ck = SOTA_CKPT_DIR / Path(rec["checkpoint"]).name
            if alt_ck.is_file():
                ck_path = alt_ck
        evaluate_checkpoint(
            checkpoint_path=ck_path,
            data_dir=a.data_dir,
            batch_size=max(int(a.batch_size), 512),
            device_str=device,
            no_amp=no_amp,
        )
    _cleanup_gpu()
    return records


def run_benchmark_suite(
    models: Sequence[str],
    dataset_scope: str = "all",
    tasks: str = "all",
    folds: tuple[int, ...] = (1, 2, 3, 4, 5),
    mode: str = "full",
    data_dir: str = str(PACKAGE_DIR / "data"),
    epochs: int | None = None,
    batch_size: int | None = None,
    device: str = "auto",
    seed: int = 42,
    force_rerun: bool = False,
    no_amp: bool = False,
) -> None:
    """Execute requested SOTA baselines across requested datasets, tasks, and folds."""
    datasets = ("drugbank", "twosides") if dataset_scope == "all" else (dataset_scope,)

    for m_idx, m_name in enumerate(models, 1):
        cname = canonical_model_name(m_name)
        print(
            f"\n==================== [{m_idx}/{len(models)}] BASELINE: {cname} ({BASELINE_META[cname]['venue']} {BASELINE_META[cname]['year']}) ====================",
            flush=True,
        )
        for ds in datasets:
            if ds == "drugbank":
                if tasks in ("all", "warm"):
                    for fold in folds:
                        _run_and_test_fold(
                            mode=mode, model_name=cname, dataset="drugbank", split="warm", fold=fold,
                            data_dir=data_dir, epochs=epochs, batch_size=batch_size, device=device,
                            seed=seed, force_rerun=force_rerun, cold_evaluation="single", no_amp=no_amp,
                        )
                        aggregate_results(mode=mode)
                if tasks in ("all", "cold"):
                    for fold in folds:
                        _run_and_test_fold(
                            mode=mode, model_name=cname, dataset="drugbank", split="one_cold", fold=fold,
                            data_dir=data_dir, epochs=epochs, batch_size=batch_size, device=device,
                            seed=seed, force_rerun=force_rerun, cold_evaluation="shared", no_amp=no_amp,
                        )
                        aggregate_results(mode=mode)
            elif ds == "twosides":
                if tasks in ("all", "warm"):
                    for fold in folds:
                        _run_and_test_fold(
                            mode=mode, model_name=cname, dataset="twosides", split="warm", fold=fold,
                            data_dir=data_dir, epochs=epochs, batch_size=batch_size, device=device,
                            seed=seed, force_rerun=force_rerun, cold_evaluation="single", no_amp=no_amp,
                        )
                        aggregate_results(mode=mode)
    aggregate_results(mode=mode)


def run_dry_run_smoke(data_dir: str = "./data_dry_run", device: str = "cpu") -> int:
    t0 = time.time()
    d_path = Path(data_dir)
    if d_path.resolve() == (PACKAGE_DIR / "data").resolve():
        raise RuntimeError("Refusing to run dry-run inside ./data; pass an isolated --data-dir such as ./data_dry_run")

    print("=" * 78)
    print("9-BASELINE SOTA DDI BENCHMARK: ISOLATED LOCAL DRY-RUN SMOKE TEST (ALL 9/9 MODELS)")
    print("=" * 78, flush=True)

    run_benchmark_suite(
        models=BASELINE_REGISTRY,
        dataset_scope="all",
        tasks="all",
        folds=(1,),
        mode="dry-run",
        data_dir=str(d_path),
        epochs=2,
        batch_size=64,
        device=device,
        seed=42,
        force_rerun=True,
        no_amp=True,
    )

    print("\n--- [Dry-Run Auto-Resume Check] Verifying [RESUME-SKIP] on SSI-DDI DrugBank warm fold 1 ---", flush=True)
    t_res = time.time()
    _run_and_test_fold(
        mode="dry-run", model_name="SSI-DDI", dataset="drugbank", split="warm", fold=1,
        data_dir=str(d_path), epochs=2, batch_size=64, device=device,
        seed=42, force_rerun=False, cold_evaluation="single", no_amp=True,
    )
    print(f"[OK] Auto-resume verification finished cleanly in {time.time() - t_res:.2f}s.", flush=True)

    package_results(mode="dry-run", data_dir=d_path, strict_all=True)

    elapsed = time.time() - t0
    print(
        f"\n[DRY-RUN PASSED] All 9/9 SOTA baselines passed all 4 tasks + [RESUME-SKIP] + verify + package in {elapsed:.1f}s.",
        flush=True,
    )
    return 0


def print_status(mode: str = "full") -> None:
    """Print real-time 9-baseline completion dashboard from progress_status.json and completed runs."""
    progress_file = SOTA_RESULTS_DIR / "logs" / "progress_status.json"
    runs_dir = SOTA_RESULTS_DIR / ("runs_dry_run" if mode == "dry-run" else "runs")
    best_pth = PACKAGE_DIR / "checkpoints" / "best.pth"

    print("=" * 84)
    print(f"9-BASELINE SOTA DDI BENCHMARK STATUS DASHBOARD (mode={mode})")
    print("=" * 84)
    if progress_file.is_file():
        prog = json.loads(progress_file.read_text(encoding="utf-8"))
        if prog.get("mode", mode) == mode:
            print(f"Status          : {prog.get('status', 'UNKNOWN')}")
            print(f"Current Exp ID  : {prog.get('current_exp_id', '--')}")
            print(f"Epoch           : {prog.get('epoch', '--')}/{prog.get('total_epochs', '--')}")
            print(f"Best Val Acc    : {prog.get('best_val_accuracy', '--')} (epoch {prog.get('best_epoch', '--')})")
            print(f"Last Updated    : {prog.get('updated_at', '--')}")
        else:
            print(f"Status          : IDLE (no '{mode}' run recorded yet; last activity was '{prog.get('mode')}')")
    else:
        print("Status          : IDLE (no progress_status.json yet)")
    print(f"best.pth        : {'PRESENT (' + f'{best_pth.stat().st_size / (1024*1024):.2f} MB)' if best_pth.is_file() else 'NOT YET CREATED'}")

    records = []
    if runs_dir.is_dir():
        for jf in sorted(runs_dir.glob("*.json")):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
                if rec.get("completed") and rec.get("model_name") in BASELINE_META:
                    records.append(rec)
            except Exception:
                pass

    tested_counts: dict[tuple[str, str, str], int] = {}
    trained_counts: dict[tuple[str, str, str], int] = {}
    for rec in records:
        k = (rec["model_name"], rec["dataset"], rec["split"])
        trained_counts[k] = trained_counts.get(k, 0) + 1
        if rec.get("test_metrics"):
            tested_counts[k] = tested_counts.get(k, 0) + 1

    print("\n9 SOTA Baselines x 4 Tasks (Tested/5 Folds):")
    print(f"  {'Model':<11} {'DB Warm(S0)':>12} {'DB OneCold(S1)':>15} {'DB TwoCold(S2)':>15} {'TS Warm(PF)':>13}")
    print("  " + "-" * 70)
    total_tested = 0
    for m_name in BASELINE_REGISTRY:
        c0 = tested_counts.get((m_name, "drugbank", "warm"), 0)
        c1 = tested_counts.get((m_name, "drugbank", "one_cold"), 0)
        c2 = tested_counts.get((m_name, "drugbank", "two_cold"), 0)
        c3 = tested_counts.get((m_name, "twosides", "warm"), 0)
        total_tested += c0 + c1 + c2 + c3
        print(f"  {m_name:<11} {f'{c0}/5':>12} {f'{c1}/5':>15} {f'{c2}/5':>15} {f'{c3}/5':>13}")
    print("  " + "-" * 70)
    print(f"  TOTAL TESTED FOLDS: {total_tested} / {len(BASELINE_REGISTRY) * 4 * 5}")
    print("=" * 84, flush=True)


def print_list() -> None:
    print("\nRegistered Same-Protocol SOTA Baselines (9 total):")
    for idx, m_name in enumerate(BASELINE_REGISTRY, 1):
        meta = BASELINE_META[m_name]
        print(f"  {idx}. {m_name:<10} ({meta['venue']} {meta['year']}) | {meta['modality']}")
        print(f"     {meta['paradigm']}")
    print("\nMulti-GPU Preset --group options:")
    for g_name, members in BASELINE_GROUPS.items():
        print(f"  --group {g_name:<8} -> {', '.join(members)}")
    print()


def _add_benchmark_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--models", default=None, help=f"Comma-separated models ({','.join(BASELINE_REGISTRY)})")
    p.add_argument("--group", choices=tuple(BASELINE_GROUPS.keys()), default="all")
    p.add_argument("--dataset", choices=("all", "drugbank", "twosides"), default="all")
    p.add_argument("--tasks", choices=("all", "warm", "cold"), default="all")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--data-dir", default=str(PACKAGE_DIR / "data"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force-rerun", action="store_true")
    p.add_argument("--skip-package", action="store_true")


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)

    subcommands = {"all", "train", "test", "status", "verify", "package", "list"}
    if raw and raw[0] in subcommands:
        cmd = raw.pop(0)
        if cmd == "train":
            return train_main(raw)
        if cmd == "test":
            return test_main(raw)
        if cmd == "list":
            print_list()
            return 0
        if cmd == "status":
            p = argparse.ArgumentParser()
            p.add_argument("--mode", choices=("full", "dry-run"), default="full")
            a = p.parse_args(raw)
            print_status(mode=a.mode)
            return 0
        if cmd == "verify":
            p = argparse.ArgumentParser()
            p.add_argument("--mode", choices=("full", "dry-run"), default="full")
            p.add_argument("--data-dir", default=str(PACKAGE_DIR / "data"))
            p.add_argument("--strict-all", action="store_true")
            a = p.parse_args(raw)
            ok, _ = verify_results(mode=a.mode, data_dir=a.data_dir, strict_all=a.strict_all)
            return 0 if ok else 1
        if cmd == "package":
            p = argparse.ArgumentParser()
            p.add_argument("--mode", choices=("full", "dry-run"), default="full")
            p.add_argument("--data-dir", default=str(PACKAGE_DIR / "data"))
            p.add_argument("--strict-all", action="store_true")
            a = p.parse_args(raw)
            package_results(mode=a.mode, data_dir=a.data_dir, strict_all=a.strict_all)
            return 0
        if cmd == "all":
            p = argparse.ArgumentParser(description="Run 9-Baseline SOTA Benchmark suite.")
            _add_benchmark_args(p)
            a = p.parse_args(raw)
            models = resolve_model_list(a.models, a.group)
            folds = tuple(int(x) for x in a.folds.split(",") if x.strip())
            run_benchmark_suite(
                models=models,
                dataset_scope=a.dataset,
                tasks=a.tasks,
                folds=folds,
                mode="full",
                data_dir=a.data_dir,
                epochs=a.epochs,
                batch_size=a.batch_size,
                device=a.device,
                seed=a.seed,
                force_rerun=a.force_rerun,
                no_amp=a.no_amp,
            )
            update_progress_status(
                SOTA_RESULTS_DIR / "logs" / "progress_status.json",
                {"status": "COMPLETED_ALL", "mode": "full", "models": models},
            )
            if not a.skip_package and a.group == "all" and not a.models and a.dataset == "all":
                package_results(mode="full", data_dir=a.data_dir, strict_all=False)
            return 0

    p = argparse.ArgumentParser(description="9-Baseline Same-Protocol SOTA DDI Benchmark Orchestrator.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--package", action="store_true")
    p.add_argument("--strict-all", action="store_true")
    _add_benchmark_args(p)
    a = p.parse_args(raw)

    if a.status:
        print_status(mode="dry-run" if a.dry_run else "full")
        return 0
    if a.dry_run:
        d_dir = "./data_dry_run" if str(a.data_dir).rstrip("/") in {"./data", "data"} else a.data_dir
        dev = "cpu" if a.device == "auto" else a.device
        return run_dry_run_smoke(data_dir=d_dir, device=dev)
    if a.package:
        package_results(mode="full", data_dir=a.data_dir, strict_all=a.strict_all)
        return 0
    if a.verify:
        ok, _ = verify_results(mode="full", data_dir=a.data_dir, strict_all=a.strict_all)
        return 0 if ok else 1

    models = resolve_model_list(a.models, a.group)
    folds = tuple(int(x) for x in a.folds.split(",") if x.strip())
    run_benchmark_suite(
        models=models,
        dataset_scope=a.dataset,
        tasks=a.tasks,
        folds=folds,
        mode="full",
        data_dir=a.data_dir,
        epochs=a.epochs,
        batch_size=a.batch_size,
        device=a.device,
        seed=a.seed,
        force_rerun=a.force_rerun,
        no_amp=a.no_amp,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
