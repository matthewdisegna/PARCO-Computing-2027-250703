#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "graph.h"

// Comparison function for qsort: firstly by src, then by dst
static int compare_edges(const void *a, const void *b) {
    const Edge *e1 = (const Edge *)a;
    const Edge *e2 = (const Edge *)b;
    if (e1->src != e2->src) {
        return (e1->src > e2->src) - (e1->src < e2->src);
    }
    return (e1->dst > e2->dst) - (e1->dst < e2->dst);
}

CSRGraph* load_graph(const char *filename) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        perror("Error opening file");
        return NULL;
    }

    size_t capacity = 4 * 1024 * 1024; // Initial capacity of 4M edges
    Edge *edges = malloc(capacity * sizeof(Edge));
    if (!edges) {
        fprintf(stderr, "Insufficient memory for edge buffer.\n");
        fclose(fp);
        return NULL;
    }

    int64_t edge_count = 0;
    int max_vertex_id = 0;
    char line[512];

    while (fgets(line, sizeof(line), fp)) {
        // Ignore comment lines and empty lines
        if (line[0] == '#' || line[0] == '%' || line[0] == '\n' || line[0] == '\r')
            continue;

        // Ignore lines starting with alphabetic characters (e.g., headers)
        if (isalpha((unsigned char)line[0]))
            continue;

        int u, v;
        int matched = sscanf(line, "%d %d", &u, &v);
        if (matched < 2) {
            // If the line doesn't match space-separated format, try comma-separated
            matched = sscanf(line, "%d,%d", &u, &v);
        }

        if (matched == 2) {
            if (u == v) continue; // Ignore self-loop

            // Orient the edge: u < v
            int src = (u < v) ? u : v;
            int dst = (u < v) ? v : u;

            if (src > max_vertex_id) max_vertex_id = src;
            if (dst > max_vertex_id) max_vertex_id = dst;

            if ((size_t)edge_count >= capacity) {
                capacity *= 2;
                Edge *new_edges = realloc(edges, capacity * sizeof(Edge));
                if (!new_edges) {
                    fprintf(stderr, "Error in realloc of edges.\n");
                    free(edges);
                    fclose(fp);
                    return NULL;
                }
                edges = new_edges;
            }

            edges[edge_count].src = src;
            edges[edge_count].dst = dst;
            edge_count++;
        }
    }
    fclose(fp);

    // 1. Sort the edges
    qsort(edges, edge_count, sizeof(Edge), compare_edges);

    // 2. Remove duplicates (if the file contained both u v and v u or repeated edges)
    int64_t unique_edges = 0;
    for (int64_t i = 0; i < edge_count; i++) {
        if (i == 0 || edges[i].src != edges[i-1].src || edges[i].dst != edges[i-1].dst) {
            edges[unique_edges++] = edges[i];
        }
    }

    // 3. Allocate and construct the CSR structure
    int num_vertices = max_vertex_id + 1;
    CSRGraph *g = malloc(sizeof(CSRGraph));
    g->num_vertices = num_vertices;
    g->num_edges = unique_edges;
    g->offsets = calloc(num_vertices + 1, sizeof(int64_t));
    g->neighbors = malloc(unique_edges * sizeof(int));

    if (!g->offsets || !g->neighbors) {
        fprintf(stderr, "Error allocating memory for CSR.\n");
        free(edges);
        free_graph(g);
        return NULL;
    }

    // Calculate the forward degree of each vertex
    for (int64_t i = 0; i < unique_edges; i++) {
        g->offsets[edges[i].src + 1]++;
    }

    // Prefix sum to calculate cumulative offsets
    for (int i = 0; i < num_vertices; i++) {
        g->offsets[i + 1] += g->offsets[i];
    }

    // Insert the neighbors in the contiguous array
    for (int64_t i = 0; i < unique_edges; i++) {
        g->neighbors[i] = edges[i].dst;
    }

    free(edges);
    return g;
}

void free_graph(CSRGraph *g) {
    if (g) {
        if (g->offsets) free(g->offsets);
        if (g->neighbors) free(g->neighbors);
        free(g);
    }
}