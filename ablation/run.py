"""Command-line runner and table exporter for PharMOT-DDI ablation experiments."""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

from dataset import ABLATION_ORDER, ABLATION_SPECS, AblationSpec, get_ablation_spec

METRICS = ('loss', 'accuracy', 'f1', 'macro_ap', 'micro_ap', 'macro_auc', 'micro_auc')
BATCH_GROUPS = {
    'table1': ('F0', 'F1', 'F2', 'F3', 'F4'),
    'table2': ('M1', 'M2', 'M3', 'M4'),
    'half1': ('F0', 'F1', 'F2', 'F3', 'F4'),
    'half2': ('M1', 'M2', 'M3', 'M4'),
    'all': ABLATION_ORDER,
}
_PROGRESS_RE = re.compile(r'^(.*?):\s*\d+%\|.*?\|\s*(\d+)/(\d+)')


def _file_digest(path: str | Path) -> str:
    d = hashlib.sha256()
    with Path(path).open('rb') as h:
        for chunk in iter(lambda: h.read(1024 * 1024), b''):
            d.update(chunk)
    return d.hexdigest()


def _execute_with_progress(cmd: list[str], label: str, log_path: Path, procs: dict) -> None:
    from tqdm.auto import tqdm

    bar, stage, last_ref, tracing, last_line = None, None, 0.0, False, ''
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1)
        procs[label] = proc
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                m = _PROGRESS_RE.match(line)
                if m:
                    desc, done, tot = m.groups()
                    if stage != desc or bar is None or bar.total != int(tot):
                        if bar is not None:
                            bar.close()
                        bar = tqdm(total=int(tot), desc=desc, position=0, leave=False,
                                   ncols=min(120, shutil.get_terminal_size((110, 24)).columns),
                                   mininterval=0.5, file=sys.stdout)
                        stage = desc
                    bar.n = int(done)
                    bar.set_postfix_str(' '.join(re.findall(r'(?:loss|acc|lr)=[^,\s\]]+', line)), refresh=False)
                    if time.monotonic() - last_ref >= 0.5 or int(done) == int(tot):
                        bar.refresh(); last_ref = time.monotonic()
                else:
                    if bar is not None:
                        bar.close(); bar = None
                    log.write(re.sub(r'\x1b\[[0-9;]*m', '', line) + '\n'); log.flush()
                    last_line = line
                    if line.startswith('Traceback (most recent call last):'):
                        tracing = True
                    if not tracing:
                        print(line, flush=True)
            if proc.wait():
                raise RuntimeError(f'{label} exited with error: {last_line}\nFull log: {log_path}')
            procs.pop(label, None)
        finally:
            if bar is not None:
                bar.close()
            if proc.stdout is not None:
                proc.stdout.close()


def _terminate_children(procs: dict) -> None:
    for p in list(procs.values()):
        if p.poll() is None:
            p.terminate()
    for p in list(procs.values()):
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()


def _write_cv_summary(spec: AblationSpec, task_dir: Path, fold_results: list[dict]) -> dict:
    from train import atomic_save, upsert_results_csv

    ordered = sorted(fold_results, key=lambda r: int(r['fold']))
    n = len(ordered)
    metrics = {
        k: dict(mean=statistics.mean(float(r[k]) for r in ordered),
                std=statistics.stdev(float(r[k]) for r in ordered) if n > 1 else None)
        for k in METRICS
    }
    val_metrics = {}
    if all(isinstance(r.get('val'), dict) for r in ordered):
        for k in METRICS:
            vs = [float(r['val'][k]) for r in ordered if r['val'].get(k) is not None]
            if len(vs) == n:
                val_metrics[k] = dict(mean=statistics.mean(vs), std=statistics.stdev(vs) if n > 1 else None)

    summary = dict(
        ablation_code=spec.code, ablation_slug=spec.slug, table_group=spec.table_group,
        paper_name=spec.paper_name, zh_desc=spec.zh_desc, dataset='drugbank',
        split='one_cold', task='task2_one_cold', folds=n, complete=(n == 5),
        standard_deviation='sample (ddof=1); fold variability, not a confidence interval',
        metrics=metrics, val_metrics=val_metrics, fold_results=ordered,
    )
    atomic_save(summary, task_dir / 'cv_summary.json', json_file=True)

    meta = dict(ablation_code=spec.code, ablation_slug=spec.slug, table_group=spec.table_group,
                paper_name=spec.paper_name, run_dir=str(task_dir))
    for r in ordered:
        v = r.get('val', {})
        upsert_results_csv({
            **meta, 'run_type': 'cv_fold', 'fold': r['fold'], 'best_epoch': r['best_epoch'],
            'val_acc': v.get('accuracy'), 'val_f1': v.get('f1'), 'val_macro_ap': v.get('macro_ap'),
            'val_micro_ap': v.get('micro_ap'), 'val_macro_auc': v.get('macro_auc'), 'val_loss': v.get('loss'),
            'test_acc': r['accuracy'], 'test_f1': r['f1'], 'test_macro_ap': r['macro_ap'],
            'test_micro_ap': r['micro_ap'], 'test_macro_auc': r['macro_auc'], 'test_loss': r['loss'],
        })

    upsert_results_csv({
        **meta, 'run_type': 'cv_mean', 'fold': f'{n}/5_mean',
        'val_acc': val_metrics.get('accuracy', {}).get('mean'), 'val_f1': val_metrics.get('f1', {}).get('mean'),
        'val_macro_ap': val_metrics.get('macro_ap', {}).get('mean'), 'val_micro_ap': val_metrics.get('micro_ap', {}).get('mean'),
        'val_macro_auc': val_metrics.get('macro_auc', {}).get('mean'), 'val_loss': val_metrics.get('loss', {}).get('mean'),
        'test_acc': metrics['accuracy']['mean'], 'test_f1': metrics['f1']['mean'],
        'test_macro_ap': metrics['macro_ap']['mean'], 'test_micro_ap': metrics['micro_ap']['mean'],
        'test_macro_auc': metrics['macro_auc']['mean'], 'test_loss': metrics['loss']['mean'],
    })
    if n > 1:
        upsert_results_csv({
            **meta, 'run_type': 'cv_std', 'fold': f'{n}/5_std',
            'val_acc': val_metrics.get('accuracy', {}).get('std'), 'val_f1': val_metrics.get('f1', {}).get('std'),
            'val_macro_ap': val_metrics.get('macro_ap', {}).get('std'), 'val_micro_ap': val_metrics.get('micro_ap', {}).get('std'),
            'val_macro_auc': val_metrics.get('macro_auc', {}).get('std'), 'val_loss': val_metrics.get('loss', {}).get('std'),
            'test_acc': metrics['accuracy']['std'], 'test_f1': metrics['f1']['std'],
            'test_macro_ap': metrics['macro_ap']['std'], 'test_micro_ap': metrics['micro_ap']['std'],
            'test_macro_auc': metrics['macro_auc']['std'], 'test_loss': metrics['loss']['std'],
        })
    return summary


def run_single_ablation_cv(argv_list: list[str] | None = None) -> dict:
    from train import RUNS_DIR, artifact_path, atomic_save, parse_args

    raw = list(sys.argv[1:] if argv_list is None else argv_list)
    ctl_p = argparse.ArgumentParser(add_help=False)
    ctl_p.add_argument('--resume', nargs='?', const='auto', default=None)
    ctl, rem = ctl_p.parse_known_args(raw)

    a = parse_args(rem)
    spec = get_ablation_spec(a.ablation)
    task_dir = Path(a.output_dir).resolve() if a.output_dir else (RUNS_DIR / spec.table_group / spec.slug)
    task_dir.mkdir(parents=True, exist_ok=True)
    resumed = ctl.resume is not None

    s_file = task_dir / 'cv_summary.json'
    if not resumed and s_file.is_file() and json.loads(s_file.read_text(encoding='utf-8')).get('complete'):
        print(f'[SKIP] [{spec.code}] {spec.paper_name} already completed 5 folds.', flush=True)
        return json.loads(s_file.read_text(encoding='utf-8'))

    cfg_dict = {**vars(a), 'ablation': spec.code, 'resume': None, 'output_dir': str(task_dir)}
    atomic_save(cfg_dict, task_dir / 'cv_config.json', json_file=True)

    existing = {int(r['fold']): r for r in json.loads(s_file.read_text(encoding='utf-8')).get('fold_results', [])} if s_file.is_file() else {}
    launcher = str(Path(__file__).resolve())
    procs: dict = {}

    try:
        for fold in range(1, 6):
            sfx = f'fold_{fold}'
            best_pt = artifact_path(task_dir, 'best.pt', sfx)
            last_pt = artifact_path(task_dir, 'last.pt', sfx)
            log_file = task_dir / f'train_fold_{fold}.log'
            fold_seed = int(a.seed) + fold - 1

            if fold in existing and best_pt.is_file() and existing[fold].get('test_checkpoint_sha256') == _file_digest(best_pt):
                last_pt.unlink(missing_ok=True); log_file.unlink(missing_ok=True)
                print(f'[{spec.code}] Fold {fold}/5 already done (acc={existing[fold]["accuracy"]:.4f}), skipping.', flush=True)
                continue

            print(f'\n===== [{spec.code}] {spec.paper_name} | Task2 Fold {fold}/5 | seed={fold_seed} =====', flush=True)
            if resumed and last_pt.is_file():
                t_cmd = [sys.executable, '-B', '-u', launcher, 'train', '--resume', str(task_dir), '--fold', str(fold), '--artifact-suffix', sfx, '--device', str(a.device)]
            else:
                f_vals = {**cfg_dict, 'fold': fold, 'seed': fold_seed, 'artifact_suffix': sfx}
                t_cmd = [sys.executable, '-B', '-u', launcher, 'train'] + [
                    x for k, v in f_vals.items() if k not in {'resume', 'ablation_slug', 'protocol_file', 'feature_schema'} and v is not None
                    for x in ('--' + k.replace('_', '-'), str(v))
                ]
            _execute_with_progress(t_cmd, f'{spec.code} Train F{fold}', log_file, procs)

            tmp_t = task_dir / f'.test_fold_{fold}.json'
            tmp_t.unlink(missing_ok=True)
            try:
                _execute_with_progress([
                    sys.executable, '-B', '-u', launcher, 'test', '--checkpoint', str(best_pt),
                    '--batch-size', str(max(int(a.batch_size), 256)), '--device', str(a.device), '--output-file', str(tmp_t),
                ], f'{spec.code} Test F{fold}', log_file, procs)
                t_res = json.loads(tmp_t.read_text(encoding='utf-8'))
            finally:
                tmp_t.unlink(missing_ok=True)
            t_res['test_checkpoint_sha256'] = _file_digest(best_pt)
            t_res['test_protocol_sha256'] = _file_digest(t_res['protocol_file'])
            existing[fold] = t_res
            _write_cv_summary(spec, task_dir, list(existing.values()))

            last_pt.unlink(missing_ok=True)
            log_file.unlink(missing_ok=True)

        summary = _write_cv_summary(spec, task_dir, list(existing.values()))
        m = summary['metrics']
        print(f"\n[{spec.code}] {spec.paper_name} 5-Fold Summary | Acc={m['accuracy']['mean']:.4f}+/-{(m['accuracy']['std'] or 0.0):.4f} | F1={m['f1']['mean']:.4f} | macroAP={m['macro_ap']['mean']:.4f} | macroAUC={m['macro_auc']['mean']:.4f}", flush=True)
        return summary
    except BaseException:
        _terminate_children(procs)
        raise


def run_batch(argv_list: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--group', choices=tuple(BATCH_GROUPS.keys()), default='all')
    p.add_argument('--ablations', nargs='*', default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--eta-min', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-positive', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--device', default='cuda')
    a = p.parse_args(argv_list)

    codes = [get_ablation_spec(c).code for c in a.ablations] if a.ablations else list(BATCH_GROUPS[a.group])
    print(f'=== v10 Task2 Ablation Batch ({len(codes)} items): {", ".join(codes)} ===', flush=True)

    for idx, code in enumerate(codes, 1):
        spec = get_ablation_spec(code)
        print(f'\n>>> [{idx}/{len(codes)}] Starting [{spec.code}] {spec.paper_name} — {spec.zh_desc}', flush=True)
        sub = ['--ablation', spec.code, '--batch-size', str(a.batch_size), '--epochs', str(a.epochs),
               '--patience', str(a.patience), '--lr', str(a.lr), '--eta-min', str(a.eta_min),
               '--seed', str(a.seed), '--device', a.device]
        if a.max_positive is not None:
            sub += ['--max-positive', str(a.max_positive)]
        if a.resume:
            sub.append('--resume')
        run_single_ablation_cv(sub)
        export_ablation_tables([])


def _discover_full_v10_task2(project_dir: Path, override: str | None) -> Path | None:
    if override and Path(override).is_file():
        return Path(override).resolve()
    for base_cand in (
        project_dir / 'results' / 'pharmot_ddi' / 'drugbank' / 'cv_all' / 'task23_shared' / 'cv_summary_task2.json',
        project_dir / 'pharmot_ddi' / 'runs' / 'drugbank' / 'cv_all' / 'task23_shared' / 'cv_summary_task2.json',
        project_dir / 'model_v10_lean_pkpd_synergy' / 'runs' / 'drugbank' / 'cv_all' / 'task23_shared' / 'cv_summary_task2.json',
        project_dir / 'model_v10_lean_pkpd_synergy' / 'runs' / 'drugbank' / 'cv_cold_first' / 'task23_shared' / 'cv_summary_task2.json',
        project_dir / 'model_v10_lean_pkpd_synergy' / 'runs' / 'drugbank' / 'cv_cold' / 'task23_shared' / 'cv_summary_task2.json',
    ):
        if base_cand.is_file():
            return base_cand
    cand_single = project_dir / 'model_v10_lean_pkpd_synergy' / 'runs' / 'drugbank' / 'task2_one_cold' / 'cv_summary.json'
    return cand_single if cand_single.is_file() else None


def export_ablation_tables(argv_list: list[str] | None = None) -> None:
    from train import PROJECT_DIR, RUNS_DIR

    p = argparse.ArgumentParser()
    p.add_argument('--full-summary', default=None)
    a = p.parse_args(argv_list)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    def _fmt(m_obj: dict, k: str) -> str:
        val, std = m_obj.get(k, {}).get('mean'), m_obj.get(k, {}).get('std')
        if val is None:
            return '--'
        return f'{val * 100:.2f}±{std * 100:.2f}' if std is not None else f'{val * 100:.2f}'

    full_p = _discover_full_v10_task2(PROJECT_DIR, a.full_summary)
    full_s = json.loads(full_p.read_text(encoding='utf-8')) if full_p else None
    full_acc = full_s['metrics']['accuracy']['mean'] if full_s else None

    def _row(code: str, name: str, zh: str, s: dict | None, is_full: bool = False) -> dict:
        if s is None:
            return dict(code=code, variant=name, zh_desc=zh, folds='0/5', acc='--', delta_acc='--',
                        f1='--', macro_ap='--', micro_ap='--', macro_auc='--')
        m = s['metrics']
        d = 0.0 if is_full else ((m['accuracy']['mean'] - full_acc) * 100.0 if full_acc is not None else None)
        return dict(
            code=code, variant=name, zh_desc=zh, folds=f"{s.get('folds', 0)}/5",
            acc=_fmt(m, 'accuracy'),
            delta_acc=('0.00' if is_full else (f'{d:+.2f}' if d is not None else '--')),
            f1=_fmt(m, 'f1'), macro_ap=_fmt(m, 'macro_ap'),
            micro_ap=_fmt(m, 'micro_ap'), macro_auc=_fmt(m, 'macro_auc'),
        )

    t1, t2 = [], []
    for sp in ABLATION_SPECS:
        sf = RUNS_DIR / sp.table_group / sp.slug / 'cv_summary.json'
        sd = json.loads(sf.read_text(encoding='utf-8')) if sf.is_file() else None
        (t1 if sp.table_group == 'table1_features' else t2).append(_row(sp.code, sp.paper_name, sp.zh_desc, sd))
    full_r = _row('FULL', 'PharMOT-DDI (Full Model)', 'Full zero-pretraining PharMOT-DDI architecture', full_s, is_full=True)
    t1.append(full_r); t2.append(full_r)

    cols = ['code', 'variant', 'folds', 'acc', 'delta_acc', 'f1', 'macro_ap', 'micro_ap', 'macro_auc', 'zh_desc']
    for rows, out_csv in ((t1, RUNS_DIR / 'ablation_table1_features.csv'), (t2, RUNS_DIR / 'ablation_table2_mechanisms.csv')):
        with out_csv.open('w', encoding='utf-8', newline='') as h:
            w = csv.DictWriter(h, fieldnames=cols)
            w.writeheader(); w.writerows(rows)

    def _md(title: str, rows: list[dict]) -> str:
        ls = [f'## {title}', '', '| Code | Variant | Folds | Acc (%) | dAcc (%) | F1 (%) | Macro-AP (%) | Micro-AP (%) | Macro-AUC (%) | Description |',
              '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |']
        for r in rows:
            b = '**' if r['code'] == 'FULL' else ''
            ls.append(f"| {b}{r['code']}{b} | {b}{r['variant']}{b} | {r['folds']} | {b}{r['acc']}{b} | {r['delta_acc']} | {r['f1']} | {r['macro_ap']} | {r['micro_ap']} | {r['macro_auc']} | {r['zh_desc']} |")
        ls.append('')
        return '\n'.join(ls)

    md = '\n'.join([
        '# DrugBank One-Cold (S1) 5-Fold Cross-Validation Ablation Summary', '',
        _md('Table 1: Input-Channel Ablations', t1),
        _md('Table 2: Iso-Feature Mechanism Replacement Ablations', t2),
    ])
    md_path = RUNS_DIR / 'ablation_tables.md'
    md_path.write_text(md, encoding='utf-8')
    print(f'[EXPORTED] 2 CSVs + {md_path}', flush=True)


def list_ablations() -> None:
    from train import RUNS_DIR

    print('=== DrugBank One-Cold (S1) Ablation Suite (9 variants x 5 folds) ===')
    for s in ABLATION_SPECS:
        sf = RUNS_DIR / s.table_group / s.slug / 'cv_summary.json'
        folds = json.loads(sf.read_text(encoding='utf-8')).get('folds', 0) if sf.is_file() else 0
        print(f'  [{s.code}] [{folds}/5] {s.paper_name:<38s} | {s.zh_desc}')


def main():
    cmds = {'list', 'cv', 'batch', 'export-tables', 'train', 'test'}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit('Usage: python run.py {list|cv|batch|export-tables|train|test} [args...]')
    cmd = sys.argv.pop(1)
    if cmd == 'list':
        list_ablations()
    elif cmd == 'cv':
        run_single_ablation_cv()
    elif cmd == 'batch':
        run_batch()
    elif cmd == 'export-tables':
        export_ablation_tables()
    elif cmd == 'train':
        from train import main as train_main; train_main()
    else:
        from test import main as test_main; test_main()


if __name__ == '__main__':
    main()
