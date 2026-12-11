#!/usr/bin/env bash
set -euo pipefail

BIN="./bin/triangle_count"
OUT_DIR="3results"
CSV_FILE="${OUT_DIR}/raw_timings.csv"
ENV_FILE="${OUT_DIR}/environment.txt"

# Experiment parameters
RUNS=5
WARMUP=1
THREADS_LIST=(1 2 4 8 16 32 64 96)
SCHEDULES=("static" "dynamic,64" "guided")

# Dataset list
DATASETS=(
    "1datum/musae_chameleon_wikipedia_edges.txt"
    "1datum/skitter.txt"
    "1datum/ca-AstroPh.txt"
    "1datum/government_facebook_edges.txt"
    "1datum/musae_git_edges.txt"
)

mkdir -p "${OUT_DIR}"

# 1. Record environment details for reproducibility
{
    echo "=== DATE AND HOST ==="
    hostname
    date
    echo "=== COMPILER ==="
    gcc-14 --version | head -n 1 || gcc --version | head -n 1
    echo "=== GIT COMMIT ==="
    git rev-parse HEAD 2>/dev/null || echo "N/A (not a git repo)"
    echo "=== CPU ==="
    lscpu 2>/dev/null || sysctl -n machdep.cpu.brand_string 2>/dev/null || true
    echo "=== OMP VARIABLES ==="
    export OMP_PLACES=cores
    export OMP_PROC_BIND=spread
    env | grep OMP_ || true
} > "${ENV_FILE}"

# 2. CSV header
echo "Dataset,Method,Threads,Schedule,Run,Triangles,Time_s" > "${CSV_FILE}"

# 3. Run benchmarks
for graph in "${DATASETS[@]}"; do
    if [[ ! -f "${graph}" ]]; then
        echo "[SKIP] File not found: ${graph}"
        continue
    fi

    echo ">>> Benchmarking on ${graph} ..."

    # Sequential baselines
    "${BIN}" "${graph}" seq_merge 1 "${RUNS}" "${WARMUP}" >> "${CSV_FILE}"
    "${BIN}" "${graph}" seq_bsearch 1 "${RUNS}" "${WARMUP}" >> "${CSV_FILE}"

    # OpenMP strong scaling across threads and schedules
    for sched in "${SCHEDULES[@]}"; do
        for t in "${THREADS_LIST[@]}"; do
            OMP_SCHEDULE="${sched}" "${BIN}" "${graph}" omp_merge "${t}" "${RUNS}" "${WARMUP}" >> "${CSV_FILE}"
            OMP_SCHEDULE="${sched}" "${BIN}" "${graph}" omp_bsearch "${t}" "${RUNS}" "${WARMUP}" >> "${CSV_FILE}"
        done
    done
done

echo "Done! Results saved to ${CSV_FILE} and environment details to ${ENV_FILE}."