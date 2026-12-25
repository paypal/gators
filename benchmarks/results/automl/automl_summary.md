# AutoML benchmark results

Generated on macOS-26.7.3-arm64-arm-64bit, Python 3.12.10.

autogluon.tabular 1.6.4, flaml 2.8.0, gators 1.4.0, lightgbm 4.7.0, scikit-learn 1.9.1, xgboost 2.1.4.

## Development datasets, 30 s, 10 threads

12 datasets, 3 outer folds each, 30 s budget, 10 threads.

| Framework | Mean rank | Normalized score | Best on | Failed runs | Median fit (s) | Median predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| gators AutoGBT | 1.92 | 0.989 | 4 | 0 | 29.9 | 0.008 |
| AutoGluon (best_quality) | 2.08 | 0.990 | 4 | 0 | 31.6 | 0.459 |
| AutoGluon (medium_quality) | 2.67 | 0.972 | 2 | 0 | 30.2 | 0.042 |
| FLAML | 4.33 | -0.010 | 0 | 0 | 31.2 | 0.008 |
| XGBoost (default settings) | 4.92 | 0.894 | 1 | 0 | 0.2 | 0.003 |
| Random forest (500 trees) | 5.17 | 0.901 | 1 | 0 | 0.7 | 0.044 |
| Constant predictor | 6.92 | 0.000 | 0 | 0 | 0.0 | 0.000 |

### AutoGBT against each framework

Datasets on which the mean score of AutoGBT is better, equal or worse.

| Framework | Better | Equal | Worse |
|---|---:|---:|---:|
| Constant predictor | 12 | 0 | 0 |
| Random forest (500 trees) | 11 | 0 | 1 |
| XGBoost (default settings) | 11 | 0 | 1 |
| FLAML | 12 | 0 | 0 |
| AutoGluon (medium_quality) | 7 | 0 | 5 |
| AutoGluon (best_quality) | 8 | 0 | 4 |

### Scores

Mean over the folds. AUC: higher is better. Log loss and RMSE: lower is better.

| Dataset | Rows | Metric | Constant predictor | Random forest (500 trees) | XGBoost (default settings) | gators AutoGBT | FLAML | AutoGluon (medium_quality) | AutoGluon (best_quality) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| credit-g | 1,000 | auc | 0.5 | **0.8051** | 0.769 | 0.804 | 0.7852 | 0.7844 | 0.7981 |
| churn | 5,000 | auc | 0.5 | 0.9011 | **0.91** | 0.9098 | 0.9085 | 0.9053 | 0.9091 |
| Amazon_employee_access | 32,769 | auc | 0.5 | 0.8425 | 0.8477 | 0.8808 | 0.8801 | 0.8813 | **0.8841** |
| adult | 48,842 | auc | 0.5 | 0.9141 | 0.9302 | 0.934 | 0.9319 | 0.9339 | **0.9345** |
| eucalyptus | 736 | logloss | 1.564 | 0.7804 | 0.9883 | 0.766 | 0.7776 | 0.7389 | **0.6744** |
| car | 1,728 | logloss | 0.8324 | 0.1402 | 0.02271 | **0.008096** | 9.603 | 0.01728 | 0.01056 |
| jungle_chess_2pcs_raw_endgame_complete | 44,819 | logloss | 0.9349 | 0.4407 | 0.2464 | **0.1392** | 0.2268 | 0.2249 | 0.1633 |
| okcupid-stem | 50,789 | logloss | 0.7789 | 0.594 | 0.6076 | **0.556** | 0.5657 | 0.559 | 0.5606 |
| Moneyball | 1,232 | rmse | 88.56 | 23.83 | 28.61 | 21.36 | 22.02 | 21.22 | **20.91** |
| house_prices_nominal | 1,460 | rmse | 82,396 | 31,044 | 30,704 | 28,269 | 30,998 | **28,039** | 29,020 |
| abalone | 4,177 | rmse | 3.247 | 2.181 | 2.259 | **2.096** | 2.147 | 2.142 | 2.127 |
| diamonds | 53,940 | rmse | 3,990 | 541.9 | 541.7 | 523.6 | 540.4 | **518.9** | 523.8 |

## Development datasets, AutoGBT against the reference, 10 threads

Gap to the best framework of the reference: 0 is that framework, 1 the constant predictor. In the means, a gap below 0 counts as 0, so that a gain on one dataset does not hide a loss on another. The fit time covers the whole fit, with the final refit.

| Budget (s) | Datasets | Folds | Mean gap | Mean gap without the largest | Reference AutoGBT, mean gap | As good as reference AutoGBT on | Median fit (s) | Longest fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 12 | 36 | 0.0359 | 0.0267 | 0.0102 | 2 of 12 | 1.5 | 1.8 |
| 5 | 12 | 36 | 0.0251 | 0.0186 | 0.0102 | 0 of 12 | 5.0 | 5.7 |
| 30 | 12 | 36 | 0.0132 | 0.0051 | 0.0102 | 5 of 12 | 30.0 | 35.3 |

Gap on each dataset, and mean time of the shortest whole fit that is at least as good as the AutoGBT of the reference.

| Dataset | Rows | Folds | Reference AutoGBT | 1.5 s | 5 s | 30 s | Time to match (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| eucalyptus | 736 | 3 | 0.0809 | 0.0958 | 0.0961 | 0.1029 | not reached |
| credit-g | 1,000 | 3 | 0.0000 | 0.0015 | 0.0499 | 0.0149 | not reached |
| Moneyball | 1,232 | 3 | 0.0066 | 0.0102 | 0.0108 | 0.0066 | not reached |
| house_prices_nominal | 1,460 | 3 | 0.0197 | 0.0084 | 0.0262 | 0.0042 | 1.5 |
| car | 1,728 | 3 | 0.0000 | 0.0174 | 0.0169 | 0.0050 | not reached |
| abalone | 4,177 | 3 | 0.0000 | -0.0033 | 0.0039 | 0.0054 | 1.5 |
| churn | 5,000 | 3 | 0.0000 | 0.0059 | 0.0117 | 0.0090 | not reached |
| Amazon_employee_access | 32,769 | 3 | 0.0068 | 0.0307 | 0.0238 | 0.0085 | not reached |
| jungle_chess_2pcs_raw_endgame_complete | 44,819 | 3 | 0.0031 | 0.1014 | 0.0304 | -0.0312 | 32.1 |
| adult | 48,842 | 3 | 0.0016 | 0.0064 | 0.0038 | 0.0010 | 30.0 |
| okcupid-stem | 50,789 | 3 | 0.0000 | 0.1377 | 0.0217 | -0.0029 | 30.0 |
| diamonds | 53,940 | 3 | 0.0036 | 0.0155 | 0.0056 | 0.0014 | 30.5 |

## Unseen datasets, 30 s, 10 threads

12 datasets, 1 outer folds each, 30 s budget, 10 threads.

| Framework | Mean rank | Normalized score | Best on | Failed runs | Median fit (s) | Median predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| gators AutoGBT | 2.17 | 0.953 | 4 | 0 | 30.1 | 0.009 |
| AutoGluon (best_quality) | 2.25 | 0.946 | 4 | 0 | 31.9 | 0.402 |
| AutoGluon (medium_quality) | 2.50 | 0.955 | 3 | 0 | 30.2 | 0.055 |
| FLAML | 4.00 | 0.916 | 0 | 0 | 30.8 | 0.008 |
| Random forest (500 trees) | 4.83 | 0.873 | 1 | 0 | 0.9 | 0.042 |
| XGBoost (default settings) | 5.25 | 0.817 | 0 | 0 | 0.3 | 0.003 |
| Constant predictor | 7.00 | 0.000 | 0 | 0 | 0.0 | 0.000 |

### AutoGBT against each framework

Datasets on which the mean score of AutoGBT is better, equal or worse.

| Framework | Better | Equal | Worse |
|---|---:|---:|---:|
| Constant predictor | 12 | 0 | 0 |
| Random forest (500 trees) | 11 | 0 | 1 |
| XGBoost (default settings) | 12 | 0 | 0 |
| FLAML | 11 | 0 | 1 |
| AutoGluon (medium_quality) | 7 | 0 | 5 |
| AutoGluon (best_quality) | 5 | 0 | 7 |

### Scores

Mean over the folds. AUC: higher is better. Log loss and RMSE: lower is better.

| Dataset | Rows | Metric | Constant predictor | Random forest (500 trees) | XGBoost (default settings) | gators AutoGBT | FLAML | AutoGluon (medium_quality) | AutoGluon (best_quality) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| blood-transfusion-service-center | 748 | auc | 0.5 | 0.6404 | 0.6223 | 0.6433 | 0.6404 | **0.6662** | 0.6106 |
| PhishingWebsites | 11,055 | auc | 0.5 | 0.9981 | 0.9987 | 0.9987 | 0.9985 | 0.9986 | **0.999** |
| bank-marketing | 45,211 | auc | 0.5 | 0.9276 | 0.9286 | 0.935 | 0.9328 | 0.9369 | **0.9381** |
| kick | 72,983 | auc | 0.5 | 0.7743 | 0.7416 | **0.8002** | 0.7897 | 0.792 | 0.7896 |
| yeast | 1,484 | logloss | 1.741 | 1.2 | 1.226 | 1.014 | 1.035 | **0.9966** | 1.004 |
| steel-plates-fault | 1,941 | logloss | 1.672 | 0.6134 | 0.6654 | 0.5688 | 0.6147 | 0.5733 | **0.5341** |
| GesturePhaseSegmentationProcessed | 9,873 | logloss | 1.52 | 0.9083 | 0.8718 | **0.7334** | 0.8842 | 0.8079 | 0.743 |
| connect-4 | 67,557 | logloss | 0.8445 | 0.4928 | 0.4062 | **0.3296** | 0.3692 | 0.3322 | 0.3404 |
| socmob | 1,156 | rmse | 52.15 | **23.15** | 32.75 | 31.6 | 29.08 | 31.68 | 28.18 |
| space_ga | 3,107 | rmse | 0.1968 | 0.1047 | 0.1059 | **0.09061** | 0.09811 | 0.09914 | 0.09532 |
| colleges | 7,063 | rmse | 0.2273 | 0.1583 | 0.18 | 0.1485 | 0.154 | **0.1433** | 0.1447 |
| house_sales | 21,613 | rmse | 341,492 | 117,255 | 113,052 | 103,801 | 105,239 | 101,674 | **101,454** |

## Unseen datasets, AutoGBT against the reference, 10 threads

Gap to the best framework of the reference: 0 is that framework, 1 the constant predictor. In the means, a gap below 0 counts as 0, so that a gain on one dataset does not hide a loss on another. The fit time covers the whole fit, with the final refit.

| Budget (s) | Datasets | Folds | Mean gap | Mean gap without the largest | Reference AutoGBT, mean gap | As good as reference AutoGBT on | Median fit (s) | Longest fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 12 | 12 | 0.0931 | 0.0736 | 0.0475 | 4 of 12 | 1.5 | 1.8 |
| 5 | 12 | 12 | 0.0648 | 0.0408 | 0.0475 | 6 of 12 | 4.9 | 5.6 |
| 30 | 12 | 12 | 0.0499 | 0.0280 | 0.0475 | 8 of 12 | 30.1 | 34.9 |

Gap on each dataset, and mean time of the shortest whole fit that is at least as good as the AutoGBT of the reference.

| Dataset | Rows | Folds | Reference AutoGBT | 1.5 s | 5 s | 30 s | Time to match (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| blood-transfusion-service-center | 748 | 1 | 0.2463 | 0.1114 | 0.1525 | 0.1378 | 1.5 |
| socmob | 1,156 | 1 | 0.1660 | 0.3075 | 0.3285 | 0.2914 | not reached |
| yeast | 1,484 | 1 | 0.0000 | 0.0438 | 0.0296 | 0.0336 | not reached |
| steel-plates-fault | 1,941 | 1 | 0.0341 | 0.0348 | 0.0218 | 0.0305 | 4.5 |
| space_ga | 3,107 | 1 | 0.0000 | -0.0244 | -0.0233 | -0.0090 | 1.4 |
| colleges | 7,063 | 1 | 0.0873 | 0.1458 | 0.0786 | 0.0621 | 4.8 |
| GesturePhaseSegmentationProcessed | 9,873 | 1 | 0.0000 | 0.2048 | 0.0730 | 0.0153 | not reached |
| PhishingWebsites | 11,055 | 1 | 0.0010 | 0.0002 | 0.0007 | 0.0006 | 1.5 |
| house_sales | 21,613 | 1 | 0.0277 | 0.0195 | 0.0112 | 0.0098 | 1.8 |
| bank-marketing | 45,211 | 1 | 0.0072 | 0.0187 | 0.0077 | 0.0070 | 30.5 |
| connect-4 | 67,557 | 1 | 0.0000 | 0.1717 | 0.0364 | 0.0112 | not reached |
| kick | 72,983 | 1 | 0.0000 | 0.0587 | 0.0374 | -0.0013 | 31.0 |
