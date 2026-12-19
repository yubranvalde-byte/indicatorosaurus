#ifndef FINANCIAL_ENGINE_H
#define FINANCIAL_ENGINE_H

#include <stddef.h>
#include <stdlib.h>
#include "stock.h"

// Computes the final_score for each stock using a pure weighted dot product.
// Inputs in stock.indicators[] must already be normalized (0-100) by the Python
// FFI layer. Non-finite or negative weights are clamped to 0.0, positive weights
// are scaled by max_weight to avoid overflow, and total effective weight <= 1e-12
// assigns 0.0 scores cleanly.
void compute_scores(Stock* stocks, int num_stocks, const double* weights);

// Deterministically sorts stocks via O(N log N) qsort descending by final_score
// (NaN sorted strictly last), tie-breaking by ticker lexicographically ascending.
void sort_stocks_by_score(Stock* stocks, int num_stocks);

#endif // FINANCIAL_ENGINE_H
