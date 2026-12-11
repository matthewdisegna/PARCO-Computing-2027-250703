#ifndef __GRAPH_H__
#define __GRAPH_H__

#include <stdint.h>
#include <stddef.h>

typedef struct {
    int src;
    int dst;
} Edge;

typedef struct {
    int num_vertices;       // |V| (max_vertex_id + 1)
    int64_t num_edges;      // |E_dir| (number of directed edges)
    int64_t *offsets;       // Array of pointers/indices [0 .. num_vertices]
    int *neighbors;         // Array of neighbors [0 .. num_edges - 1]
} CSRGraph;

// Reads a file with edges separated by space, comma or tabulation
CSRGraph* load_graph(const char *filename);

// Frees the memory allocated for the graph
void free_graph(CSRGraph *g);


#endif