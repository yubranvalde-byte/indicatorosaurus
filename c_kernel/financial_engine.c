#include <math.h>
#include <string.h>
#include "financial_engine.h"

// Calculate the final score for each stock using a pure weighted dot product.
// Inputs in stock.indicators[] are pre-normalized (0-100 scale) by Python.
// Non-finite or negative weights are clamped to 0.0. Weights are scaled by
// max_weight prior to accumulation so huge finite weights (e.g. 1e308) cannot
// overflow to +Inf / +Inf = NaN.
void compute_scores(Stock* stocks, int num_stocks, const double* weights) {
    if (stocks == NULL || weights == NULL || num_stocks <= 0) return;

    double clean_w[NUM_INDICATORS];
    double max_w = 0.0;
    for (int j = 0; j < NUM_INDICATORS; j++) {
        double w = weights[j];
        if (!isfinite(w) || w < 0.0) {
            w = 0.0;
        }
        clean_w[j] = w;
        if (w > max_w) {
            max_w = w;
        }
    }

    // Zero all scores if no positive finite weight exists
    if (max_w <= 0.0) {
        for (int i = 0; i < num_stocks; i++) {
            stocks[i].final_score = 0.0;
        }
        return;
    }

    double scaled_w[NUM_INDICATORS];
    double scaled_total = 0.0;
    for (int j = 0; j < NUM_INDICATORS; j++) {
        double sw = clean_w[j] / max_w;
        scaled_w[j] = sw;
        scaled_total += sw;
    }

    // Guard against non-finite or near-zero effective total weight (<= 1e-12)
    if (!isfinite(scaled_total) || scaled_total <= 0.0 ||
        (max_w < 1.0 && (scaled_total * max_w) <= 1e-12)) {
        for (int i = 0; i < num_stocks; i++) {
            stocks[i].final_score = 0.0;
        }
        return;
    }

    // Pure dot product: cast float -> double and sanitize non-finite elements to 0.0
    for (int i = 0; i < num_stocks; i++) {
        double weighted_sum = 0.0;
        for (int j = 0; j < NUM_INDICATORS; j++) {
            double v = (double)stocks[i].indicators[j];
            if (!isfinite(v)) {
                v = 0.0;
            }
            weighted_sum += v * scaled_w[j];
        }
        stocks[i].final_score = (weighted_sum / scaled_total);
    }
}

// Strict total-order comparator: final_score descending (NaN strictly last),
// tie-breaking by ticker lexicographically ascending (bounded to MAX_TICKER_LEN).
static int compare_stocks(const void* a, const void* b) {
    const Stock* sa = (const Stock*)a;
    const Stock* sb = (const Stock*)b;
    double fa = sa->final_score;
    double fb = sb->final_score;

    int a_nan = isnan(fa);
    int b_nan = isnan(fb);
    if (a_nan != b_nan) {
        return a_nan ? 1 : -1;
    }
    if (!a_nan) {
        if (fa > fb) return -1;
        if (fa < fb) return 1;
    }
    return strncmp(sa->ticker, sb->ticker, MAX_TICKER_LEN);
}

// Public API to sort stocks deterministically descending by final_score, tie-breaking by ticker ascending
void sort_stocks_by_score(Stock* stocks, int num_stocks) {
    if (stocks == NULL || num_stocks <= 1) {
        return;
    }
    qsort(stocks, (size_t)num_stocks, sizeof(Stock), compare_stocks);
}
