#include <omp.h>
#include "triangle_count.h"

// Merge scan
static inline int64_t intersect_two_pointers(const int *A, int64_t len_A, const int *B, int64_t len_B) {
    int64_t count = 0;
    int64_t i = 0, j = 0;
    while (i < len_A && j < len_B) {
        if (A[i] == B[j]) {
            count++;
            i++;
            j++;
        } else if (A[i] < B[j]) {
            i++;
        } else {
            j++;
        }
    }
    return count;
}

// Binary Search
static inline int binary_search(const int *arr, int64_t len, int key) {
    int64_t lo = 0, hi = len - 1;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (arr[mid] == key) return 1;
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

// Interrsection using binary search
static inline int64_t intersect_binary_search(const int *A, int64_t len_A, const int *B, int64_t len_B) {
    const int *shorter = (len_A <= len_B) ? A : B;
    int64_t len_short  = (len_A <= len_B) ? len_A : len_B;
    const int *longer  = (len_A <= len_B) ? B : A;
    int64_t len_long   = (len_A <= len_B) ? len_B : len_A;

    int64_t count = 0;
    for (int64_t i = 0; i < len_short; i++) {
        count += binary_search(longer, len_long, shorter[i]);
    }
    return count;
}

// 1. Sequential Baseline (merge scan)
int64_t count_triangles_seq(const CSRGraph *g) {
    int64_t total_triangles = 0;
    for (int u = 0; u < g->num_vertices; u++) {
        int64_t u_start = g->offsets[u];
        int64_t deg_u = g->offsets[u + 1] - u_start;
        if (deg_u == 0) continue;

        const int *adj_u = &g->neighbors[u_start];
        for (int64_t i = 0; i < deg_u; i++) {
            int v = adj_u[i];
            int64_t v_start = g->offsets[v];
            int64_t deg_v = g->offsets[v + 1] - v_start;
            if (deg_v == 0) continue;

            total_triangles += intersect_two_pointers(adj_u, deg_u, &g->neighbors[v_start], deg_v);
        }
    }
    return total_triangles;
}

// 2. Sequential Baseline (binary search)
int64_t count_triangles_seq_bsearch(const CSRGraph *g) {
    int64_t total_triangles = 0;
    for (int u = 0; u < g->num_vertices; u++) {
        int64_t u_start = g->offsets[u];
        int64_t deg_u = g->offsets[u + 1] - u_start;
        if (deg_u == 0) continue;

        const int *adj_u = &g->neighbors[u_start];
        for (int64_t i = 0; i < deg_u; i++) {
            int v = adj_u[i];
            int64_t v_start = g->offsets[v];
            int64_t deg_v = g->offsets[v + 1] - v_start;
            if (deg_v == 0) continue;

            total_triangles += intersect_binary_search(adj_u, deg_u, &g->neighbors[v_start], deg_v);
        }
    }
    return total_triangles;
}

// 3.  Parallel OpenMP with merge scan
int64_t count_triangles_omp_merge(const CSRGraph *g) {
    int64_t total_triangles = 0;

    #pragma omp parallel for schedule(runtime) reduction(+:total_triangles)
    for (int u = 0; u < g->num_vertices; u++) {
        int64_t u_start = g->offsets[u];
        int64_t deg_u = g->offsets[u + 1] - u_start;
        if (deg_u == 0) continue;

        const int *adj_u = &g->neighbors[u_start];
        for (int64_t i = 0; i < deg_u; i++) {
            int v = adj_u[i];
            int64_t v_start = g->offsets[v];
            int64_t deg_v = g->offsets[v + 1] - v_start;
            if (deg_v == 0) continue;

            total_triangles += intersect_two_pointers(adj_u, deg_u, &g->neighbors[v_start], deg_v);
        }
    }
    return total_triangles;
}

// 4. Justified alternative: Parallel OpenMP with binary search
int64_t count_triangles_omp_bsearch(const CSRGraph *g) {
    int64_t total_triangles = 0;

    #pragma omp parallel for schedule(runtime) reduction(+:total_triangles)
    for (int u = 0; u < g->num_vertices; u++) {
        int64_t u_start = g->offsets[u];
        int64_t deg_u = g->offsets[u + 1] - u_start;
        if (deg_u == 0) continue;

        const int *adj_u = &g->neighbors[u_start];
        for (int64_t i = 0; i < deg_u; i++) {
            int v = adj_u[i];
            int64_t v_start = g->offsets[v];
            int64_t deg_v = g->offsets[v + 1] - v_start;
            if (deg_v == 0) continue;

            total_triangles += intersect_binary_search(adj_u, deg_u, &g->neighbors[v_start], deg_v);
        }
    }
    return total_triangles;
}