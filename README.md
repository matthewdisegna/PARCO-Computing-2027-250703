# Parallel Exact Triangle Counting on Multicore CPUs with OpenMP

Shared-memory parallel implementation of exact triangle counting in C with OpenMP (CSR format), comparing linear **Merge Scan** vs. **Binary Search** intersection kernels across five real-world graphs.

## Build & Run
```bash
make clean && make CC=gcc
OMP_PLACES=cores OMP_PROC_BIND=spread ./2scripts/run_benchmarks.sh
```
