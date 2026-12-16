#!/usr/bin/env bash
# Training, evaluation, and verification entrypoint for SOTA DDI baselines.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

LOG_DIR="${REPO_DIR}/results/sota_baselines/logs"
DEFAULT_PID_FILE="${LOG_DIR}/runner.pid"
DEFAULT_MASTER_LOG="${LOG_DIR}/master_run.log"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${LOG_DIR}" "${REPO_DIR}/checkpoints/sota_baselines"

usage() {
    cat <<'EOF'
Usage: bash run_all.sh <subcommand> [options]

Subcommands:
  start [all|group1|group2|group3|smiles|kg|rerun] [extra run.py flags...]
      Launch SSH-disconnect-resilient background training & evaluation (nohup + disown + auto-resume).
      Supports concurrent multi-GPU sharding (e.g., CUDA_VISIBLE_DEVICES=0 bash run_all.sh start group1)
      and custom selection (e.g., bash run_all.sh start --models SSI-DDI,MeTDDI --dataset drugbank).
      Preset scopes:
        all     -> All 9 SOTA baselines (SSI-DDI, GMPNN-CS, SA-DDI, DSN-DDI, MeTDDI, MRCGNN, SumGNN, EmerGNN, TIGER)
        group1  -> SSI-DDI, GMPNN-CS, SA-DDI        (GPU shard 1 of 3)
        group2  -> DSN-DDI, MeTDDI, MRCGNN          (GPU shard 2 of 3)
        group3  -> SumGNN, EmerGNN, TIGER           (GPU shard 3 of 3)
        smiles  -> SSI-DDI, GMPNN-CS, SA-DDI, DSN-DDI, MeTDDI
        kg      -> MRCGNN, SumGNN, EmerGNN, TIGER
        rerun   -> Force re-run all 9 SOTA baselines from scratch
  status
      Show active runner PID(s), GPU utilization (nvidia-smi), and 9-baseline completion dashboard.
  logs [scope]
      Stream live execution logs (default: results/logs/master_run.log or master_run_<scope>.log).
  verify
      Run full integrity audit (checkpoints/best.pth, Table 1 CSV/LaTeX, zero NaN/Inf).
  package
      Verify results and bundle checkpoints/best.pth + results/ into experiment_results_bundle.tar.gz.
  stop [scope]
      Gracefully terminate active background runner(s).
  dry-run
      Execute isolated 2-epoch local smoke test on synthetic SMILES (./data_dry_run) covering ALL 9/9
      SOTA baselines across DrugBank (warm, shared one_cold+two_cold) & TWOSIDES (warm pair_free),
      verifying [RESUME-SKIP], --verify, and --package without touching ./data/processed/.
EOF
}

pid_is_alive() {
    local pfile="$1"
    if [[ -f "${pfile}" ]]; then
        local pid
        pid="$(cat "${pfile}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

cmd_start() {
    local scope="all"
    local extra_args=()
    if [[ $# -gt 0 ]]; then
        if [[ "$1" == --* ]]; then
            scope="custom"
            extra_args=("$@")
        else
            scope="$1"
            shift
            extra_args=("$@")
        fi
    fi

    local pid_file="${DEFAULT_PID_FILE}"
    local master_log="${DEFAULT_MASTER_LOG}"
    local run_cmd=""

    case "${scope}" in
        all)
            run_cmd="${PYTHON_BIN} -B -u run.py all --group all ${extra_args[*]:-}"
            ;;
        group1|group2|group3|smiles|kg)
            pid_file="${LOG_DIR}/runner_${scope}.pid"
            master_log="${LOG_DIR}/master_run_${scope}.log"
            run_cmd="${PYTHON_BIN} -B -u run.py all --group ${scope} --skip-package ${extra_args[*]:-}"
            ;;
        rerun)
            run_cmd="${PYTHON_BIN} -B -u run.py all --group all --force-rerun ${extra_args[*]:-}"
            ;;
        custom)
            pid_file="${LOG_DIR}/runner_custom.pid"
            master_log="${LOG_DIR}/master_run_custom.log"
            run_cmd="${PYTHON_BIN} -B -u run.py all --skip-package ${extra_args[*]:-}"
            ;;
        *)
            echo "[ERROR] Unknown start scope: '${scope}'. Valid: all, group1, group2, group3, smiles, kg, rerun, or --models ..."
            exit 1
            ;;
    esac

    if pid_is_alive "${pid_file}"; then
        echo "[INFO] 9-Baseline runner for scope='${scope}' is already active (PID=$(cat "${pid_file}"))."
        echo "       Use 'bash run_all.sh status' or 'bash run_all.sh logs ${scope}' to monitor."
        exit 0
    fi

    {
        echo "========================================================================"
        echo "[START] $(date '+%Y-%m-%d %H:%M:%S %z') | scope=${scope} | host=$(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
        echo "[CMD]   ${run_cmd}"
        echo "========================================================================"
    } >> "${master_log}"

    nohup bash -c "
        trap '' HUP
        set -euo pipefail
        cd '${SCRIPT_DIR}'
        ${PYTHON_BIN} -B -u prepare_data.py --mode full
        ${run_cmd}
        echo '[FINISHED] '\$(date '+%Y-%m-%d %H:%M:%S %z')' | Scope ${scope} completed successfully.'
    " >> "${master_log}" 2>&1 < /dev/null &

    local bg_pid=$!
    echo "${bg_pid}" > "${pid_file}"
    disown "${bg_pid}" 2>/dev/null || true

    echo "[STARTED] Background 9-Baseline SOTA job launched (PID=${bg_pid}, scope=${scope})."
    echo "          PID file : ${pid_file}"
    echo "          Log file : ${master_log}"
    echo "          Survives SSH disconnect (nohup + disown + trap '' HUP)."
    echo "          Monitor  : bash run_all.sh status"
    echo "          Logs     : bash run_all.sh logs${scope:+ $([[ "${scope}" != "all" && "${scope}" != "rerun" ]] && echo "${scope}" || true)}"
}

cmd_status() {
    echo "------------------------------------------------------------------------"
    local any_active=0
    shopt -s nullglob
    for pfile in "${LOG_DIR}"/runner*.pid; do
        local pname
        pname="$(basename "${pfile}" .pid)"
        if pid_is_alive "${pfile}"; then
            echo "[RUNNER] ${pname}: ACTIVE (PID=$(cat "${pfile}"))"
            any_active=1
        else
            echo "[RUNNER] ${pname}: STOPPED (stale PID file)"
        fi
    done
    shopt -u nullglob
    if [[ "${any_active}" -eq 0 ]]; then
        echo "[RUNNER] IDLE (no active runner process)"
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        echo ""
        echo "[GPU STATUS]"
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu \
            --format=csv,noheader 2>/dev/null || nvidia-smi || true
    fi
    echo "------------------------------------------------------------------------"
    "${PYTHON_BIN}" -B run.py --status
}

cmd_logs() {
    local scope="${1:-}"
    local target_log="${DEFAULT_MASTER_LOG}"
    if [[ -n "${scope}" && "${scope}" != "all" && "${scope}" != "rerun" ]]; then
        target_log="${LOG_DIR}/master_run_${scope}.log"
    elif [[ ! -f "${target_log}" ]]; then
        local newest
        newest="$(ls -t "${LOG_DIR}"/master_run*.log 2>/dev/null | head -n 1 || true)"
        if [[ -n "${newest}" ]]; then
            target_log="${newest}"
        fi
    fi
    touch "${target_log}"
    echo "[LOGS] Streaming ${target_log} (Ctrl+C to detach; background job keeps running)..."
    tail -n 60 -f "${target_log}"
}

cmd_verify() {
    "${PYTHON_BIN}" -B -u test.py --mode full --verify "$@"
}

cmd_package() {
    "${PYTHON_BIN}" -B -u test.py --mode full --verify --package "$@"
}

_stop_one_pid_file() {
    local pfile="$1"
    if ! pid_is_alive "${pfile}"; then
        rm -f "${pfile}"
        return 0
    fi
    local pid
    pid="$(cat "${pfile}")"
    echo "[STOP] Sending SIGTERM to $(basename "${pfile}") PID=${pid} and child processes..."
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
        if ! kill -0 "${pid}" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if kill -0 "${pid}" 2>/dev/null; then
        echo "[STOP] Escalating to SIGKILL for PID=${pid}..."
        pkill -KILL -P "${pid}" 2>/dev/null || true
        kill -KILL "${pid}" 2>/dev/null || true
    fi
    rm -f "${pfile}"
}

cmd_stop() {
    local scope="${1:-}"
    local stopped_any=0
    if [[ -n "${scope}" && "${scope}" != "all" ]]; then
        local pfile="${LOG_DIR}/runner_${scope}.pid"
        if [[ -f "${pfile}" ]]; then
            _stop_one_pid_file "${pfile}"
            stopped_any=1
        fi
    else
        shopt -s nullglob
        for pfile in "${LOG_DIR}"/runner*.pid; do
            _stop_one_pid_file "${pfile}"
            stopped_any=1
        done
        shopt -u nullglob
    fi
    if [[ "${stopped_any}" -eq 0 ]]; then
        echo "[STOP] No active runner process found."
    else
        echo "[STOP] Runner(s) stopped cleanly. Resume anytime with 'bash run_all.sh start'."
    fi
}

cmd_dry_run() {
    local dry_dir="./data_dry_run"
    echo "========================================================================"
    echo "[DRY-RUN] Running isolated local smoke test in ${dry_dir}"
    echo "          Executing ALL 9/9 SOTA baselines across all 4 tasks"
    echo "          (./data/processed/ will NOT be modified)"
    echo "========================================================================"

    "${PYTHON_BIN}" -B -u prepare_data.py --mode dry-run --data-dir "${dry_dir}" --force
    "${PYTHON_BIN}" -B -u run.py --dry-run --data-dir "${dry_dir}" --device cpu

    if [[ -f "${REPO_DIR}/data/processed/dataset_manifest.json" ]]; then
        "${PYTHON_BIN}" -c "
import json
m = json.load(open('${REPO_DIR}/data/processed/dataset_manifest.json', encoding='utf-8'))
assert m.get('mode') == 'full' and not m.get('truncated', True), 'Full processed manifest altered!'
print('[OK] Verified data/processed/dataset_manifest.json remains untouched (mode=full, truncated=False).')
"
    fi

    echo "========================================================================"
    echo "[DRY-RUN COMPLETE] Verified:"
    echo "  - All 9/9 SOTA baselines x 4 tasks (DrugBank S0/S1/S2 + TWOSIDES)"
    echo "  - Auto-resume [RESUME-SKIP]"
    echo "  - checkpoints/best.pth"
    echo "  - results/metrics_summary.json & results/integrity_report.json"
    echo "  - results/tables/table1_sota_baselines.{csv,tex} & all_runs.csv"
    echo "  - experiment_results_bundle.tar.gz"
    echo "========================================================================"
}

SUBCMD="${1:-help}"
shift || true

case "${SUBCMD}" in
    start)
        cmd_start "$@"
        ;;
    status)
        cmd_status
        ;;
    logs)
        cmd_logs "$@"
        ;;
    verify)
        cmd_verify "$@"
        ;;
    package)
        cmd_package "$@"
        ;;
    stop)
        cmd_stop "$@"
        ;;
    dry-run|--dry-run)
        cmd_dry_run
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "[ERROR] Unknown subcommand: '${SUBCMD}'"
        usage
        exit 1
        ;;
esac
