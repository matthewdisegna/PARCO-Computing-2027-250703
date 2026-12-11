#ifndef __TRIANGLE_COUNT_H__
#define __TRIANGLE_COUNT_H__

#include <stdint.h>
#include "graph.h"

// 1. Sequential Baseline (merge scan)
int64_t count_triangles_seq(const CSRGraph *g);

// 2. Sequential Baseline (binary search)
int64_t count_triangles_seq_bsearch(const CSRGraph *g);

// 3. Parallel OpenMP (merge scan + schedule(runtime))
int64_t count_triangles_omp_merge(const CSRGraph *g);

// 4. Justified alternative: Parallel OpenMP (binary search + schedule(runtime))
int64_t count_triangles_omp_bsearch(const CSRGraph *g);

#endif