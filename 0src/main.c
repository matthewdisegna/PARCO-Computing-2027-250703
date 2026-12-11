#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <omp.h>
#include "graph.h"
#include "triangle_count.h"

static int64_t run_method(const CSRGraph *g, const char *method) {
    if (strcmp(method, "seq_merge") == 0)   return count_triangles_seq(g);
    if (strcmp(method, "seq_bsearch") == 0) return count_triangles_seq_bsearch(g);
    if (strcmp(method, "omp_merge") == 0)   return count_triangles_omp_merge(g);
    if (strcmp(method, "omp_bsearch") == 0) return count_triangles_omp_bsearch(g);
    fprintf(stderr, "Invalid method: %s\n", method);
    exit(EXIT_FAILURE);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Live usage : %s <graph_path> [num_threads]\n", argv[0]);
        fprintf(stderr, "Bench usage: %s <graph_path> <seq_merge|seq_bsearch|omp_merge|omp_bsearch> <threads> <runs> [warmup]\n", argv[0]);
        return EXIT_FAILURE;
    }

    // BENCHMARK MODE
    if (argc >= 5) {
        const char *method = argv[2];
        int num_threads = atoi(argv[3]);
        int runs = atoi(argv[4]);
        int warmup = (argc >= 6) ? atoi(argv[5]) : 1;
        if (num_threads <= 0) num_threads = 1;
        omp_set_num_threads(num_threads);

        CSRGraph *g = load_graph(argv[1]);
        if (!g) return EXIT_FAILURE;

        const char *sched = getenv("OMP_SCHEDULE");
        if (!sched) sched = "default";

        // Warm-up (untimed)
        for (int w = 0; w < warmup; w++) {
            volatile int64_t dummy = run_method(g, method);
            (void)dummy;
        }

        // Timed repetitions (counting phase only)
        for (int r = 1; r <= runs; r++) {
            double t0 = omp_get_wtime();
            int64_t tri = run_method(g, method);
            double t1 = omp_get_wtime();
            printf("%s,%s,%d,%s,%d,%" PRId64 ",%.6f\n",
                   argv[1], method, num_threads, sched, r, tri, t1 - t0);
        }

        free_graph(g);
        return EXIT_SUCCESS;
    }

    // LIVE COMPARISON MODE
    int num_threads = (argc >= 3) ? atoi(argv[2]) : omp_get_max_threads();
    if (num_threads <= 0) num_threads = 1;
    omp_set_num_threads(num_threads);

    double t_load0 = omp_get_wtime();
    CSRGraph *g = load_graph(argv[1]);
    double t_load1 = omp_get_wtime();
    if (!g) return EXIT_FAILURE;

    printf("==========================================================================\n");
    printf("Graph: %s | |V| = %d | |E_dir| = %" PRId64 " | Load = %.3f s |",
           argv[1], g->num_vertices, g->num_edges, t_load1 - t_load0);
    printf("Configured OpenMP threads: %d\n", num_threads);
    printf("--------------------------------------------------------------------------\n");
    printf("%-16s | %-12s | %-10s | %-8s | %-10s | %s\n",
           "Method", "Triangles", "Time (s)", "Speedup", "Efficiency", "Check");
    printf("--------------------------------------------------------------------------\n");

    // 1. Sequential Merge Scan
    double t0 = omp_get_wtime();
    int64_t tri_seq_m = count_triangles_seq(g);
    double t_seq_m = omp_get_wtime() - t0;
    printf("%-16s | %-12" PRId64 " | %10.5f | %7.2fx | %9.1f%% | %s\n",
           "Seq Merge", tri_seq_m, t_seq_m, 1.0, 100.0, "BASE-M");

    // 2. Sequential Binary Search
    t0 = omp_get_wtime();
    int64_t tri_seq_b = count_triangles_seq_bsearch(g);
    double t_seq_b = omp_get_wtime() - t0;
    printf("%-16s | %-12" PRId64 " | %10.5f | %7.2fx | %9.1f%% | %s\n",
           "Seq BinSearch", tri_seq_b, t_seq_b, 1.0, 100.0,
           (tri_seq_b == tri_seq_m) ? "BASE-B" : "ERROR");

    // OpenMP warm-up (untimed)
    volatile int64_t w = count_triangles_omp_merge(g);
    (void)w;

    // 3. Parallel Merge Scan (speedup vs Seq Merge)
    t0 = omp_get_wtime();
    int64_t tri_omp_m = count_triangles_omp_merge(g);
    double t_omp_m = omp_get_wtime() - t0;
    double sp_m = t_seq_m / t_omp_m;
    printf("%-16s | %-12" PRId64 " | %10.5f | %7.2fx | %9.1f%% | %s\n",
           "OMP Merge", tri_omp_m, t_omp_m, sp_m, (sp_m / num_threads) * 100.0,
           (tri_omp_m == tri_seq_m) ? "OK" : "ERROR");

    // 4. Parallel Binary Search (speedup vs Seq BinSearch)
    t0 = omp_get_wtime();
    int64_t tri_omp_b = count_triangles_omp_bsearch(g);
    double t_omp_b = omp_get_wtime() - t0;
    double sp_b = t_seq_b / t_omp_b;
    printf("%-16s | %-12" PRId64 " | %10.5f | %7.2fx | %9.1f%% | %s\n",
           "OMP BinSearch", tri_omp_b, t_omp_b, sp_b, (sp_b / num_threads) * 100.0,
           (tri_omp_b == tri_seq_b) ? "OK" : "ERROR");

    printf("==========================================================================\n");

    free_graph(g);
    return EXIT_SUCCESS;
}