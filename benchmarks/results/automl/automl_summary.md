# AutoML benchmark results

Generated on macOS-26.7.3-arm64-arm-64bit, Python 3.12.10.

autogluon.tabular 1.6.4, flaml 2.8.0, gators 1.4.0, lightgbm 4.7.0, scikit-learn 1.9.1, xgboost 2.1.4.

## 30 s, 10 threads

12 datasets, 3 outer folds each, 30 s budget, 10 threads.

| Framework | Mean rank | Normalized score | Best on | Failed runs | Median fit (s) | Median predict (s) |
|---|---:|---:|---:|---:|---:|---:|
| AutoGluon (best_quality) | 1.83 | 0.990 | 5 | 0 | 31.6 | 0.459 |
| gators AutoGBT | 2.00 | 0.990 | 5 | 0 | 30.6 | 0.011 |
| AutoGluon (medium_quality) | 2.67 | 0.972 | 2 | 0 | 30.2 | 0.042 |
| FLAML | 4.33 | -0.005 | 0 | 0 | 31.2 | 0.008 |
| XGBoost (default settings) | 5.00 | 0.894 | 0 | 0 | 0.2 | 0.003 |
| Random forest (500 trees) | 5.25 | 0.901 | 0 | 0 | 0.7 | 0.044 |
| Constant predictor | 6.92 | 0.000 | 0 | 0 | 0.0 | 0.000 |

### AutoGBT against each framework

Datasets on which the mean score of AutoGBT is better, equal or worse.

| Framework | Better | Equal | Worse |
|---|---:|---:|---:|
| Constant predictor | 12 | 0 | 0 |
| Random forest (500 trees) | 12 | 0 | 0 |
| XGBoost (default settings) | 12 | 0 | 0 |
| FLAML | 12 | 0 | 0 |
| AutoGluon (medium_quality) | 7 | 0 | 5 |
| AutoGluon (best_quality) | 5 | 0 | 7 |

### Scores

Mean over the folds. AUC: higher is better. Log loss and RMSE: lower is better.

| Dataset | Rows | Metric | Constant predictor | Random forest (500 trees) | XGBoost (default settings) | gators AutoGBT | FLAML | AutoGluon (medium_quality) | AutoGluon (best_quality) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| credit-g | 1,000 | auc | 0.5 | 0.8051 | 0.769 | **0.8086** | 0.7852 | 0.7844 | 0.7981 |
| churn | 5,000 | auc | 0.5 | 0.9011 | 0.91 | **0.9135** | 0.9085 | 0.9053 | 0.9091 |
| Amazon_employee_access | 32,769 | auc | 0.5 | 0.8425 | 0.8477 | 0.8815 | 0.8801 | 0.8813 | **0.8841** |
| adult | 48,842 | auc | 0.5 | 0.9141 | 0.9302 | 0.9338 | 0.9319 | 0.9339 | **0.9345** |
| eucalyptus | 736 | logloss | 1.564 | 0.7804 | 0.9883 | 0.7464 | 0.7776 | 0.7389 | **0.6744** |
| car | 1,728 | logloss | 0.8324 | 0.1402 | 0.02271 | **0.003992** | 9.603 | 0.01728 | 0.01056 |
| jungle_chess_2pcs_raw_endgame_complete | 44,819 | logloss | 0.9349 | 0.4407 | 0.2464 | 0.1657 | 0.2268 | 0.2249 | **0.1633** |
| okcupid-stem | 50,789 | logloss | 0.7789 | 0.594 | 0.6076 | **0.5567** | 0.5657 | 0.559 | 0.5606 |
| Moneyball | 1,232 | rmse | 88.56 | 23.83 | 28.61 | 21.36 | 22.02 | 21.22 | **20.91** |
| house_prices_nominal | 1,460 | rmse | 82,396 | 31,044 | 30,704 | 29,108 | 30,998 | **28,039** | 29,020 |
| abalone | 4,177 | rmse | 3.247 | 2.181 | 2.259 | **2.09** | 2.147 | 2.142 | 2.127 |
| diamonds | 53,940 | rmse | 3,990 | 541.9 | 541.7 | 531.2 | 540.4 | **518.9** | 523.8 |
