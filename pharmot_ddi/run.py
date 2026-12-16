"""Command-line orchestrator for PharMOT-DDI five-fold benchmarks."""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

METRICS = ('loss', 'accuracy', 'f1', 'macro_ap', 'micro_ap', 'macro_auc', 'micro_auc')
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


def _write_cv_summary(task_dir: Path, fold_results: list[dict], filename: str = 'cv_summary.json') -> dict:
    from train import TASK_LABELS, atomic_save, upsert_results_csv

    ordered = sorted(fold_results, key=lambda r: int(r['fold']))
    n = len(ordered)
    ds_name, sp_name = ordered[0]['dataset'], ordered[0]['split']
    t_label = TASK_LABELS[sp_name]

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
        dataset=ds_name, split=sp_name, task=t_label, folds=n, complete=(n == 5),
        standard_deviation='sample (ddof=1); fold variability, not a confidence interval',
        metrics=metrics, val_metrics=val_metrics, fold_results=ordered,
    )
    atomic_save(summary, task_dir / filename, json_file=True)

    for r in ordered:
        v = r.get('val', {})
        upsert_results_csv(dict(
            dataset=ds_name, task=t_label, split=sp_name, run_type='cv_fold',
            fold=r['fold'], best_epoch=r['best_epoch'],
            val_acc=v.get('accuracy'), val_f1=v.get('f1'), val_macro_ap=v.get('macro_ap'),
            val_micro_ap=v.get('micro_ap'), val_macro_auc=v.get('macro_auc'), val_loss=v.get('loss'),
            test_acc=r['accuracy'], test_f1=r['f1'], test_macro_ap=r['macro_ap'],
            test_micro_ap=r['micro_ap'], test_macro_auc=r['macro_auc'], test_loss=r['loss'],
            run_dir=str(task_dir),
        ))

    upsert_results_csv(dict(
        dataset=ds_name, task=t_label, split=sp_name, run_type='cv_mean', fold=f'{n}/5_mean',
        val_acc=val_metrics.get('accuracy', {}).get('mean'), val_f1=val_metrics.get('f1', {}).get('mean'),
        val_macro_ap=val_metrics.get('macro_ap', {}).get('mean'), val_micro_ap=val_metrics.get('micro_ap', {}).get('mean'),
        val_macro_auc=val_metrics.get('macro_auc', {}).get('mean'), val_loss=val_metrics.get('loss', {}).get('mean'),
        test_acc=metrics['accuracy']['mean'], test_f1=metrics['f1']['mean'],
        test_macro_ap=metrics['macro_ap']['mean'], test_micro_ap=metrics['micro_ap']['mean'],
        test_macro_auc=metrics['macro_auc']['mean'], test_loss=metrics['loss']['mean'],
        run_dir=str(task_dir),
    ))
    if n > 1:
        upsert_results_csv(dict(
            dataset=ds_name, task=t_label, split=sp_name, run_type='cv_std', fold=f'{n}/5_std',
            val_acc=val_metrics.get('accuracy', {}).get('std'), val_f1=val_metrics.get('f1', {}).get('std'),
            val_macro_ap=val_metrics.get('macro_ap', {}).get('std'), val_micro_ap=val_metrics.get('micro_ap', {}).get('std'),
            val_macro_auc=val_metrics.get('macro_auc', {}).get('std'), val_loss=val_metrics.get('loss', {}).get('std'),
            test_acc=metrics['accuracy']['std'], test_f1=metrics['f1']['std'],
            test_macro_ap=metrics['macro_ap']['std'], test_micro_ap=metrics['micro_ap']['std'],
            test_macro_auc=metrics['macro_auc']['std'], test_loss=metrics['loss']['std'],
            run_dir=str(task_dir),
        ))
    return summary


def _run_warm_cv(task_dir: Path, base_args: argparse.Namespace, resumed: bool, procs: dict) -> dict:
    from train import TASK_LABELS, artifact_path, atomic_save

    task_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = {**vars(base_args), 'split': 'warm', 'cold_evaluation': 'single', 'resume': None, 'output_dir': str(task_dir)}
    atomic_save(cfg_dict, task_dir / 'cv_config.json', json_file=True)

    s_file = task_dir / 'cv_summary.json'
    existing = {int(r['fold']): r for r in json.loads(s_file.read_text(encoding='utf-8')).get('fold_results', [])} if (resumed and s_file.is_file()) else {}
    launcher = str(Path(__file__).resolve())

    for fold in range(1, 6):
        sfx = f'fold_{fold}'
        best_pt = artifact_path(task_dir, 'best.pt', sfx)
        last_pt = artifact_path(task_dir, 'last.pt', sfx)
        log_file = task_dir / f'train_fold_{fold}.log'
        fold_seed = int(base_args.seed) + fold - 1

        if fold in existing and best_pt.is_file() and existing[fold].get('test_checkpoint_sha256') == _file_digest(best_pt):
            last_pt.unlink(missing_ok=True); log_file.unlink(missing_ok=True)
            print(f'[{TASK_LABELS["warm"]}] Fold {fold}/5 already done (acc={existing[fold]["accuracy"]:.4f}), skipping.', flush=True)
            continue

        print(f'\n===== [{base_args.dataset} {TASK_LABELS["warm"]}] Fold {fold}/5 | seed={fold_seed} =====', flush=True)
        if resumed and last_pt.is_file():
            t_cmd = [sys.executable, '-B', '-u', launcher, 'train', '--resume', str(task_dir), '--fold', str(fold), '--artifact-suffix', sfx, '--device', str(base_args.device)]
        else:
            f_vals = {**cfg_dict, 'fold': fold, 'seed': fold_seed, 'artifact_suffix': sfx}
            t_cmd = [sys.executable, '-B', '-u', launcher, 'train'] + [
                x for k, v in f_vals.items() if k not in {'resume', 'symmetric', 'protocol_file', 'protocol_files', 'feature_schema'} and v is not None
                for x in ('--' + k.replace('_', '-'), str(v))
            ]
        _execute_with_progress(t_cmd, f'{base_args.dataset} Warm F{fold}', log_file, procs)

        tmp_test = task_dir / f'.test_fold_{fold}.json'
        tmp_test.unlink(missing_ok=True)
        try:
            _execute_with_progress([
                sys.executable, '-B', '-u', launcher, 'test', '--checkpoint', str(best_pt),
                '--batch-size', str(max(int(base_args.batch_size), 256)), '--device', str(base_args.device), '--output-file', str(tmp_test),
            ], f'Test Warm F{fold}', log_file, procs)
            test_res = json.loads(tmp_test.read_text(encoding='utf-8'))
        finally:
            tmp_test.unlink(missing_ok=True)

        test_res['test_checkpoint_sha256'] = _file_digest(best_pt)
        test_res['test_protocol_sha256'] = _file_digest(test_res['protocol_file'])
        existing[fold] = test_res
        _write_cv_summary(task_dir, list(existing.values()), 'cv_summary.json')

        last_pt.unlink(missing_ok=True)
        log_file.unlink(missing_ok=True)

    return _write_cv_summary(task_dir, list(existing.values()), 'cv_summary.json')


def _run_shared_cold_cv(task_dir: Path, base_args: argparse.Namespace, resumed: bool, procs: dict) -> dict[str, dict]:
    from train import artifact_path, atomic_save

    task_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = {**vars(base_args), 'split': 'one_cold', 'cold_evaluation': 'shared', 'resume': None, 'output_dir': str(task_dir)}
    atomic_save(cfg_dict, task_dir / 'cv_config.json', json_file=True)

    s2_file, s3_file = task_dir / 'cv_summary_task2.json', task_dir / 'cv_summary_task3.json'
    existing = {
        'one_cold': {int(r['fold']): r for r in json.loads(s2_file.read_text(encoding='utf-8')).get('fold_results', [])} if (resumed and s2_file.is_file()) else {},
        'two_cold': {int(r['fold']): r for r in json.loads(s3_file.read_text(encoding='utf-8')).get('fold_results', [])} if (resumed and s3_file.is_file()) else {},
    }
    launcher = str(Path(__file__).resolve())

    for fold in range(1, 6):
        sfx = f'fold_{fold}'
        last_pt = artifact_path(task_dir, 'last.pt', sfx)
        b2 = artifact_path(task_dir, 'best.pt', f'task2_fold_{fold}')
        b3 = artifact_path(task_dir, 'best.pt', f'task3_fold_{fold}')
        log_file = task_dir / f'train_fold_{fold}.log'
        fold_seed = int(base_args.seed) + fold - 1

        if (fold in existing['one_cold'] and fold in existing['two_cold'] and b2.is_file() and b3.is_file()
                and existing['one_cold'][fold].get('test_checkpoint_sha256') == _file_digest(b2)
                and existing['two_cold'][fold].get('test_checkpoint_sha256') == _file_digest(b3)):
            last_pt.unlink(missing_ok=True); log_file.unlink(missing_ok=True)
            print(f'[task23_shared] Fold {fold}/5 already done (T2={existing["one_cold"][fold]["accuracy"]:.4f}, T3={existing["two_cold"][fold]["accuracy"]:.4f}), skipping.', flush=True)
            continue

        print(f'\n===== [DrugBank SharedCold: task2 + task3] Fold {fold}/5 | seed={fold_seed} =====', flush=True)
        if resumed and last_pt.is_file():
            t_cmd = [sys.executable, '-B', '-u', launcher, 'train', '--resume', str(task_dir), '--fold', str(fold), '--artifact-suffix', sfx, '--device', str(base_args.device)]
        else:
            f_vals = {**cfg_dict, 'fold': fold, 'seed': fold_seed, 'artifact_suffix': sfx}
            t_cmd = [sys.executable, '-B', '-u', launcher, 'train'] + [
                x for k, v in f_vals.items() if k not in {'resume', 'symmetric', 'protocol_file', 'protocol_files', 'feature_schema'} and v is not None
                for x in ('--' + k.replace('_', '-'), str(v))
            ]
        _execute_with_progress(t_cmd, f'SharedCold F{fold}', log_file, procs)

        for sp, t_num, b_pt, s_name in (('one_cold', 2, b2, 'cv_summary_task2.json'), ('two_cold', 3, b3, 'cv_summary_task3.json')):
            tmp_t = task_dir / f'.test_task{t_num}_fold_{fold}.json'
            tmp_t.unlink(missing_ok=True)
            try:
                _execute_with_progress([
                    sys.executable, '-B', '-u', launcher, 'test', '--checkpoint', str(b_pt),
                    '--batch-size', str(max(int(base_args.batch_size), 256)), '--device', str(base_args.device), '--output-file', str(tmp_t),
                ], f'Test T{t_num} F{fold}', log_file, procs)
                t_res = json.loads(tmp_t.read_text(encoding='utf-8'))
            finally:
                tmp_t.unlink(missing_ok=True)
            t_res['test_checkpoint_sha256'] = _file_digest(b_pt)
            t_res['test_protocol_sha256'] = _file_digest(t_res['protocol_file'])
            existing[sp][fold] = t_res
            _write_cv_summary(task_dir, list(existing[sp].values()), s_name)

        last_pt.unlink(missing_ok=True)
        log_file.unlink(missing_ok=True)

    return {
        'one_cold': _write_cv_summary(task_dir, list(existing['one_cold'].values()), 'cv_summary_task2.json'),
        'two_cold': _write_cv_summary(task_dir, list(existing['two_cold'].values()), 'cv_summary_task3.json'),
    }


def cross_validate(argv_list: list[str] | None = None) -> None:
    from train import RUNS_DIR, TASK_LABELS, atomic_save, parse_args

    raw = list(sys.argv[1:] if argv_list is None else argv_list)
    ctl_p = argparse.ArgumentParser(add_help=False)
    ctl_p.add_argument('--tasks', choices=('all', 'warm', 'cold'), default=None)
    ctl_p.add_argument('--order', choices=('warm_first', 'cold_first'), default=None)
    ctl_p.add_argument('--resume', nargs='?', const='auto', default=None)
    ctl, rem = ctl_p.parse_known_args(raw)

    procs: dict = {}
    try:
        if ctl.resume is not None and ctl.resume != 'auto':
            root = Path(ctl.resume).resolve()
            mf = json.loads((root / 'cv_manifest.json').read_text(encoding='utf-8'))
            dev_p = argparse.ArgumentParser(add_help=False); dev_p.add_argument('--device', default=None)
            dev_ov = dev_p.parse_known_args(rem)[0].device
            a = argparse.Namespace(**mf['args'])
            if dev_ov:
                a.device = dev_ov
            tasks_scope, exec_order, resumed = mf['tasks_scope'], mf['exec_order'], True
        else:
            a = parse_args(rem)
            if a.dataset == 'twosides' and a.batch_size == 128 and '--batch-size' not in raw:
                a.batch_size = 1024
            tasks_scope = ctl.tasks or ('warm' if a.dataset == 'twosides' else 'all')
            if a.dataset == 'twosides' and tasks_scope != 'warm':
                raise ValueError('TWOSIDES supports warm only')
            exec_order = ctl.order or 'warm_first'
            exp_name = 'cv_warm' if tasks_scope == 'warm' else ('cv_cold' if tasks_scope == 'cold' else ('cv_cold_first' if exec_order == 'cold_first' else 'cv_all'))
            root = Path(a.output_dir).resolve() if a.output_dir else (RUNS_DIR / a.dataset / exp_name)
            resumed = (ctl.resume == 'auto')
            if not resumed and (root / 'cv_manifest.json').is_file() and json.loads((root / 'cv_manifest.json').read_text(encoding='utf-8')).get('complete'):
                raise FileExistsError(f'{root} is already complete; pass a different --output-dir to re-run')

        root.mkdir(parents=True, exist_ok=True)
        sel = ['warm'] if tasks_scope == 'warm' else (['one_cold', 'two_cold'] if tasks_scope == 'cold' else (['one_cold', 'two_cold', 'warm'] if exec_order == 'cold_first' else ['warm', 'one_cold', 'two_cold']))
        manifest = dict(format='lean_cv_v10', dataset=a.dataset, tasks_scope=tasks_scope, exec_order=exec_order,
                        selected_tasks=sel, args={**vars(a), 'output_dir': str(root), 'resume': None}, complete=False)
        atomic_save(manifest, root / 'cv_manifest.json', json_file=True)

        summaries: dict[str, dict] = {}
        w_dir, c_dir = root / 'task1_warm', root / 'task23_shared'
        if tasks_scope == 'warm':
            summaries['warm'] = _run_warm_cv(w_dir, a, resumed, procs)
        elif tasks_scope == 'cold':
            summaries.update(_run_shared_cold_cv(c_dir, a, resumed, procs))
        elif exec_order == 'cold_first':
            summaries.update(_run_shared_cold_cv(c_dir, a, resumed, procs))
            summaries['warm'] = _run_warm_cv(w_dir, a, resumed, procs)
        else:
            summaries['warm'] = _run_warm_cv(w_dir, a, resumed, procs)
            summaries.update(_run_shared_cold_cv(c_dir, a, resumed, procs))

        manifest['complete'] = True
        manifest['summaries'] = {sp: summaries[sp]['metrics'] for sp in sel}
        atomic_save(manifest, root / 'cv_manifest.json', json_file=True)
        atomic_save(dict(dataset=a.dataset, complete=True, tasks=summaries), root / 'cv_summary_all.json', json_file=True)

        print('\n================ v10 FIVE-FOLD CV SUMMARY ================', flush=True)
        for sp in sel:
            m = summaries[sp]['metrics']
            print(f"  {TASK_LABELS[sp]:18s} Acc={m['accuracy']['mean']:.4f}±{(m['accuracy']['std'] or 0.0):.4f}  F1={m['f1']['mean']:.4f}  macroAP={m['macro_ap']['mean']:.4f}  macroAUC={m['macro_auc']['mean']:.4f}", flush=True)
    except BaseException:
        _terminate_children(procs)
        raise


def screen_tasks(argv_list: list[str] | None = None) -> None:
    from train import RUNS_DIR, TASK_LABELS, artifact_path, atomic_save, parse_args, upsert_results_csv

    raw = list(sys.argv[1:] if argv_list is None else argv_list)
    ctl_p = argparse.ArgumentParser(add_help=False)
    ctl_p.add_argument('--tasks', choices=('all', 'warm', 'cold'), default=None)
    ctl_p.add_argument('--order', choices=('warm_first', 'cold_first'), default='warm_first')
    ctl_p.add_argument('--resume', nargs='?', const='auto', default=None)
    ctl, rem = ctl_p.parse_known_args(raw)

    a = parse_args(rem)
    if a.dataset == 'twosides' and a.batch_size == 128 and '--batch-size' not in raw:
        a.batch_size = 1024
    tasks_scope = ctl.tasks or ('warm' if a.dataset == 'twosides' else 'all')
    root = Path(a.output_dir).resolve() if a.output_dir else (RUNS_DIR / a.dataset / f'screen_{tasks_scope}_fold1')
    root.mkdir(parents=True, exist_ok=True)
    resumed = ctl.resume is not None

    s_file = root / 'screen_summary.json'
    results = json.loads(s_file.read_text(encoding='utf-8')).get('tasks', {}) if (resumed and s_file.is_file()) else {}
    launcher = str(Path(__file__).resolve())
    procs: dict = {}

    def _test_ckpt(ck_pt: Path, sp: str, log_f: Path) -> dict:
        tmp = root / f'.test_{sp}.json'
        tmp.unlink(missing_ok=True)
        try:
            _execute_with_progress([
                sys.executable, '-B', '-u', launcher, 'test', '--checkpoint', str(ck_pt),
                '--batch-size', str(max(int(a.batch_size), 256)), '--device', str(a.device), '--output-file', str(tmp),
            ], f'Test {TASK_LABELS[sp]}', log_f, procs)
            t_res = json.loads(tmp.read_text(encoding='utf-8'))
        finally:
            tmp.unlink(missing_ok=True)
        results[sp] = t_res
        atomic_save(dict(dataset=a.dataset, fold=1, tasks_scope=tasks_scope, tasks=results), s_file, json_file=True)
        v = t_res.get('val', {})
        upsert_results_csv(dict(
            dataset=a.dataset, task=TASK_LABELS[sp], split=sp, run_type='screen', fold=1, best_epoch=t_res['best_epoch'],
            val_acc=v.get('accuracy'), val_f1=v.get('f1'), val_macro_ap=v.get('macro_ap'),
            val_micro_ap=v.get('micro_ap'), val_macro_auc=v.get('macro_auc'), val_loss=v.get('loss'),
            test_acc=t_res['accuracy'], test_f1=t_res['f1'], test_macro_ap=t_res['macro_ap'],
            test_micro_ap=t_res['micro_ap'], test_macro_auc=t_res['macro_auc'], test_loss=t_res['loss'],
            run_dir=str(root),
        ))
        return t_res

    def _do_warm():
        if resumed and 'warm' in results:
            return
        w_dir = root / 'task1_warm'; w_dir.mkdir(exist_ok=True)
        last_pt, best_pt, log_f = artifact_path(w_dir, 'last.pt', 'fold_1'), artifact_path(w_dir, 'best.pt', 'fold_1'), w_dir / 'train_fold_1.log'
        if resumed and last_pt.is_file():
            cmd = [sys.executable, '-B', '-u', launcher, 'train', '--resume', str(w_dir), '--fold', '1', '--artifact-suffix', 'fold_1', '--device', str(a.device)]
        else:
            vals = {**vars(a), 'split': 'warm', 'cold_evaluation': 'single', 'fold': 1, 'output_dir': str(w_dir), 'artifact_suffix': 'fold_1'}
            cmd = [sys.executable, '-B', '-u', launcher, 'train'] + [x for k, v in vals.items() if k != 'resume' and v is not None for x in ('--' + k.replace('_', '-'), str(v))]
        _execute_with_progress(cmd, 'Screen Warm F1', log_f, procs)
        _test_ckpt(best_pt, 'warm', log_f)
        last_pt.unlink(missing_ok=True); log_f.unlink(missing_ok=True)

    def _do_cold():
        if resumed and 'one_cold' in results and 'two_cold' in results:
            return
        c_dir = root / 'task23_shared'; c_dir.mkdir(exist_ok=True)
        last_pt, log_f = artifact_path(c_dir, 'last.pt', 'fold_1'), c_dir / 'train_fold_1.log'
        if resumed and last_pt.is_file():
            cmd = [sys.executable, '-B', '-u', launcher, 'train', '--resume', str(c_dir), '--fold', '1', '--artifact-suffix', 'fold_1', '--device', str(a.device)]
        else:
            vals = {**vars(a), 'split': 'one_cold', 'cold_evaluation': 'shared', 'fold': 1, 'output_dir': str(c_dir), 'artifact_suffix': 'fold_1'}
            cmd = [sys.executable, '-B', '-u', launcher, 'train'] + [x for k, v in vals.items() if k != 'resume' and v is not None for x in ('--' + k.replace('_', '-'), str(v))]
        _execute_with_progress(cmd, 'Screen Cold F1', log_f, procs)
        _test_ckpt(artifact_path(c_dir, 'best.pt', 'task2_fold_1'), 'one_cold', log_f)
        _test_ckpt(artifact_path(c_dir, 'best.pt', 'task3_fold_1'), 'two_cold', log_f)
        last_pt.unlink(missing_ok=True); log_f.unlink(missing_ok=True)

    try:
        if tasks_scope == 'warm':
            _do_warm()
        elif tasks_scope == 'cold':
            _do_cold()
        elif ctl.order == 'cold_first':
            _do_cold(); _do_warm()
        else:
            _do_warm(); _do_cold()
        atomic_save(dict(dataset=a.dataset, fold=1, tasks_scope=tasks_scope, complete=True, tasks=results), s_file, json_file=True)
    except BaseException:
        _terminate_children(procs)
        raise


def run_queue() -> None:
    from train import RUNS_DIR, TASK_LABELS

    p = argparse.ArgumentParser()
    p.add_argument('--resume', action='store_true')
    p.add_argument('--first', choices=('drugbank', 'twosides'), default='drugbank')
    p.add_argument('--order', choices=('warm_first', 'cold_first'), default='warm_first')
    p.add_argument('--ts-batch-size', type=int, default=1024)
    p.add_argument('--db-batch-size', type=int, default=128)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--eta-min', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-positive', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--device', default='cuda')
    q = p.parse_args()

    db_dir = RUNS_DIR / 'drugbank' / ('cv_cold_first' if q.order == 'cold_first' else 'cv_all')
    ts_dir = RUNS_DIR / 'twosides' / 'cv_warm'
    launcher = str(Path(__file__).resolve())

    def _done(d: Path) -> bool:
        mf = d / 'cv_manifest.json'
        return mf.is_file() and bool(json.loads(mf.read_text(encoding='utf-8')).get('complete'))

    def _exec_db():
        if _done(db_dir):
            print(f'[DrugBank CV] Already completed ({db_dir}); skipping.', flush=True)
            return
        cmd = [sys.executable, '-B', '-u', launcher, 'cv', '--dataset', 'drugbank', '--tasks', 'all', '--order', q.order,
               '--batch-size', str(q.db_batch_size), '--epochs', str(q.epochs), '--patience', str(q.patience),
               '--lr', str(q.lr), '--eta-min', str(q.eta_min), '--seed', str(q.seed), '--device', q.device, '--output-dir', str(db_dir)]
        if q.max_positive is not None:
            cmd += ['--max-positive', str(q.max_positive)]
        if q.resume or (db_dir / 'cv_manifest.json').is_file():
            cmd.append('--resume')
        subprocess.run(cmd, check=True)

    def _exec_ts():
        if _done(ts_dir):
            print(f'[TWOSIDES CV] Already completed ({ts_dir}); skipping.', flush=True)
            return
        cmd = [sys.executable, '-B', '-u', launcher, 'cv', '--dataset', 'twosides',
               '--batch-size', str(q.ts_batch_size), '--epochs', str(q.epochs), '--patience', str(q.patience),
               '--lr', str(q.lr), '--eta-min', str(q.eta_min), '--seed', str(q.seed), '--device', q.device, '--output-dir', str(ts_dir)]
        if q.max_positive is not None:
            cmd += ['--max-positive', str(q.max_positive)]
        if q.resume or (ts_dir / 'cv_manifest.json').is_file():
            cmd.append('--resume')
        subprocess.run(cmd, check=True)

    if q.first == 'twosides':
        _exec_ts(); _exec_db()
    else:
        _exec_db(); _exec_ts()

    print('\n================ v10 ALL 4 TASKS FIVE-FOLD CV COMPLETE ================', flush=True)
    for ds_name, root_dir in (('drugbank', db_dir), ('twosides', ts_dir)):
        sf = root_dir / 'cv_summary_all.json'
        if sf.is_file():
            tasks_d = json.loads(sf.read_text(encoding='utf-8')).get('tasks', {})
            for sp in ('warm', 'one_cold', 'two_cold'):
                if sp in tasks_d:
                    m = tasks_d[sp]['metrics']
                    print(f"  {ds_name:10s} {TASK_LABELS[sp]:18s} Acc={m['accuracy']['mean']:.4f}±{(m['accuracy']['std'] or 0.0):.4f}  F1={m['f1']['mean']:.4f}  macroAP={m['macro_ap']['mean']:.4f}  macroAUC={m['macro_auc']['mean']:.4f}", flush=True)


def main():
    cmds = {'queue', 'cv', 'screen', 'train', 'test'}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit('Usage: python run.py {queue|cv|screen|train|test} [args...]')
    cmd = sys.argv.pop(1)
    if cmd == 'train':
        from train import main as train_main; train_main()
    elif cmd == 'test':
        from test import main as test_main; test_main()
    elif cmd == 'cv':
        cross_validate()
    elif cmd == 'screen':
        screen_tasks()
    else:
        run_queue()


if __name__ == '__main__':
    main()
