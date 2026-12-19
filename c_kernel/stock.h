#ifndef STOCK_H
#define STOCK_H

#include <stddef.h>

#define MAX_TICKER_LEN  8
#define NUM_INDICATORS 16

// Generic fixed-size indicator array layout.
// indicators[0..15] hold pre-normalized (0-100) float values populated by
// the Python FFI layer. The C engine only performs a pure dot product.
//
// Index → Column mapping (matches financial_module.py INDICATOR_COLUMNS order):
//   [0]  TrailingPE       [1]  EV_EBITDA       [2]  FCFYield
//   [3]  RevenueGrowth    [4]  EPSGrowth        [5]  GrossMargin
//   [6]  OperatingMargin  [7]  ROIC             [8]  NetDebt_EBITDA
//   [9]  ShareholderYield [10] FiveYDivGrowth   [11] PayoutRatio
//   [12] Beta             [13] RSI              [14] PriceVs200SMA
//   [15] RelativeStrength
typedef struct {
    char   ticker[MAX_TICKER_LEN];     // e.g. "AAPL\0", fits up to 7-char tickers
    float  indicators[NUM_INDICATORS]; // pre-normalized 0-100 scores from Python
    double final_score;                // weighted dot-product result (0-100 scale)
} Stock;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Stock) == 80, "Stock struct ABI must be exactly 80 bytes");
_Static_assert(offsetof(Stock, ticker) == 0, "Stock.ticker offset must be 0");
_Static_assert(offsetof(Stock, indicators) == 8, "Stock.indicators offset must be 8");
_Static_assert(offsetof(Stock, final_score) == 72, "Stock.final_score offset must be 72");
#endif

#endif // STOCK_H
