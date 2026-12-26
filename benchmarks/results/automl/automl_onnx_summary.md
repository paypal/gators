# AutoGBT prediction time: Python vs ONNX Runtime

macOS-26.7.3-arm64-arm-64bit, 10 cores, Python 3.12.10, gators 2.0.0, polars 2.2.0, xgboost 3.5.0, lightgbm 4.7.0, onnxruntime 1.32.0, onnxmltools 1.17.0. 30 s per fit.

## 1 thread

Median over the datasets of the time per call, in ms.

| Batch size | Python | of which preprocessing | ONNX | preprocessing alone, ONNX | ONNX speedup* | ONNX faster on |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.89 | 1.23 | 0.353 | 0.374 | 4.24x | 12 of 12 |
| 10 | 2.03 | 1.19 | 0.45 | 0.38 | 3.65x | 12 of 12 |
| 100 | 2.74 | 1.19 | 1.69 | 0.612 | 1.70x | 10 of 12 |
| 1,000 | 7.81 | 1.29 | 9.87 | 0.751 | 0.87x | 6 of 12 |
| 10,000 | 45.1 | 2.44 | 89.2 | 1.77 | 0.66x | 5 of 12 |
| 100,000 | 415 | 11.2 | 896 | 11.6 | 0.59x | 4 of 12 |

*Geometric mean over the datasets of Python time / ONNX time.

Python / ONNX time per call in ms, by dataset:

| Dataset | 1 | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---|---:|---:|---:|---:|---:|---:|
| Amazon_employee_access | 0.542 / 0.137 | 0.594 / 0.174 | 1.12 / 1.06 | 4.56 / 11 | 39.5 / 105 | 384 / 1.06e+03 |
| Moneyball | 1.21 / 0.267 | 1.18 / 0.288 | 1.32 / 0.85 | 2.76 / 5.97 | 17.1 / 56.6 | 160 / 563 |
| abalone | 2.75 / 0.222 | 2.67 / 0.236 | 3.3 / 0.692 | 9.81 / 4.76 | 74.5 / 46.6 | 710 / 465 |
| adult | 1.41 / 0.62 | 1.47 / 0.656 | 1.94 / 1.9 | 5.72 / 11.2 | 42.6 / 102 | 413 / 1.03e+03 |
| car | 0.735 / 0.229 | 0.805 / 0.286 | 2.31 / 1.77 | 19.2 / 13.9 | 232 / 134 | 1.83e+03 / 1.33e+03 |
| churn | 1.1 / 0.214 | 1.06 / 0.215 | 1.09 / 0.245 | 1.35 / 0.905 | 4 / 8.38 | 31.1 / 83.2 |
| credit-g | 1.77 / 0.893 | 1.72 / 0.893 | 1.91 / 1.6 | 3.77 / 3.58 | 24.1 / 23 | 218 / 217 |
| diamonds | 2.56 / 0.438 | 2.57 / 0.474 | 3.17 / 1.21 | 5.87 / 8.16 | 32.8 / 76.6 | 297 / 765 |
| eucalyptus | 2.26 / 0.555 | 2.33 / 0.891 | 3.42 / 5.01 | 13 / 44.4 | 109 / 439 | 1.07e+03 / 4.37e+03 |
| house_prices_nominal | 5.76 / 3.29 | 5.67 / 3.37 | 6.07 / 6.07 | 9.74 / 16.9 | 47.5 / 122 | 417 / 1.23e+03 |
| jungle_chess_2pcs_raw_endgame_complete | 2 / 0.191 | 2.35 / 0.425 | 8.18 / 2.87 | 66.9 / 26 | 624 / 258 | 6.15e+03 / 2.57e+03 |
| okcupid-stem | 8.51 / 1.84 | 8.59 / 1.96 | 16.3 / 8.09 | 12.8 / 8.78 | 71.9 / 69.4 | 464 / 647 |

## 10 threads

Median over the datasets of the time per call, in ms.

| Batch size | Python | of which preprocessing | ONNX | preprocessing alone, ONNX | ONNX speedup* | ONNX faster on |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.61 | 1.91 | 0.797 | 0.434 | 2.63x | 11 of 12 |
| 10 | 2.82 | 1.87 | 0.507 | 0.442 | 4.37x | 12 of 12 |
| 100 | 3.29 | 1.87 | 1.63 | 1.29 | 1.56x | 7 of 12 |
| 1,000 | 4.92 | 1.92 | 5.36 | 1.44 | 0.94x | 4 of 12 |
| 10,000 | 14.8 | 2.38 | 22.8 | 2.01 | 0.61x | 3 of 12 |
| 100,000 | 83 | 5.85 | 188 | 10.2 | 0.50x | 3 of 12 |

*Geometric mean over the datasets of Python time / ONNX time.

Python / ONNX time per call in ms, by dataset:

| Dataset | 1 | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---|---:|---:|---:|---:|---:|---:|
| Amazon_employee_access | 0.72 / 0.324 | 0.817 / 0.247 | 1.05 / 0.477 | 1.69 / 2.39 | 8.63 / 18.2 | 72.3 / 192 |
| Moneyball | 1.77 / 0.62 | 1.83 / 0.351 | 1.95 / 1.05 | 2.31 / 2.41 | 5.51 / 14.4 | 34.7 / 118 |
| abalone | 3.7 / 0.55 | 3.87 / 0.315 | 4.02 / 0.84 | 5.46 / 1.96 | 18.8 / 13 | 137 / 98.7 |
| adult | 2.19 / 1.61 | 2.39 / 0.717 | 2.6 / 2.74 | 3.37 / 5.13 | 11.1 / 25.8 | 75 / 184 |
| car | 1.12 / 0.502 | 1.23 / 0.367 | 1.57 / 1.73 | 4.95 / 6.43 | 35.3 / 30.8 | 316 / 290 |
| churn | 1.36 / 0.286 | 1.43 / 0.289 | 1.47 / 0.564 | 1.57 / 1.14 | 2.26 / 4.91 | 8.68 / 47.7 |
| credit-g | 2.55 / 0.974 | 2.71 / 0.988 | 2.7 / 4.35 | 3.29 / 6.51 | 8.93 / 16.1 | 58.6 / 85.7 |
| diamonds | 3.83 / 1.08 | 3.99 / 0.541 | 4.26 / 1.52 | 4.89 / 3.37 | 11.4 / 19.8 | 66.9 / 148 |
| eucalyptus | 2.95 / 1.38 | 3.31 / 0.999 | 3.89 / 2.77 | 6.24 / 10.9 | 30.3 / 80.1 | 197 / 765 |
| house_prices_nominal | 6.54 / 8.46 | 7.25 / 3.34 | 7.44 / 12.5 | 8.56 / 17.8 | 18.1 / 48.3 | 95.1 / 308 |
| jungle_chess_2pcs_raw_endgame_complete | 2.68 / 0.418 | 2.93 / 0.473 | 3.94 / 0.989 | 13.7 / 5.59 | 101 / 49 | 932 / 476 |
| okcupid-stem | 8.8 / 4.89 | 9.83 / 2.13 | 9.34 / 11.8 | 11.3 / 14.7 | 21.6 / 48.3 | 91 / 239 |

## Exported models

| Dataset | Best model | Trees | Raw columns | Model columns | Graph (MB) | Session load (ms) | Max difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| credit-g | lightgbm | 62 | 20 | 61 | 0.39 | 50 | 9.6e-08 |
| churn | xgboost | 47 | 20 | 20 | 0.11 | 36 | 2.4e-07 |
| Amazon_employee_access | xgboost | 408 | 9 | 9 | 2.7 | 89 | 6.0e-07 |
| adult | xgboost | 414 | 14 | 41 | 2.32 | 90 | 1.1e-06 |
| eucalyptus | xgboost | 2840 | 19 | 55 | 2.33 | 95 | 4.2e-07 |
| car | lightgbm | 1040 | 6 | 21 | 0.64 | 79 | 2.5e-07 |
| jungle_chess_2pcs_raw_endgame_complete | lightgbm | 1479 | 6 | 36 | 3.51 | 102 | 6.4e-07 |
| okcupid-stem | xgboost | 321 | 19 | 114 | 3.3 | 122 | 3.0e-07 |
| Moneyball | xgboost | 566 | 14 | 20 | 0.29 | 44 | 1.5e-06 |
| house_prices_nominal | xgboost | 557 | 79 | 256 | 1.8 | 141 | 1.7e-06 |
| abalone | lightgbm | 228 | 8 | 52 | 0.32 | 52 | 1.0e-06 |
| diamonds | xgboost | 311 | 9 | 59 | 6.17 | 190 | 8.3e-06 |
