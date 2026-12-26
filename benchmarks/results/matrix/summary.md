# Extended benchmark matrix
Generated on macOS-26.7.3-arm64-arm-64bit-Mach-O, Python 3.14.7.

One-factor-at-a-time sweeps around a fixed baseline (8 numeric + 4 categorical columns, cardinality=20, null_frac=0.1); see benchmarks/README.md for why this is OFAT rather than a full factorial grid, and for the row/feature range actually covered versus the original proposal.

## Rows sweep

| transformer | gators_s | sklearn_s | feature_engine_s | speedup_vs_sklearn | speedup_vs_feature_engine | n_rows |
|---:|---:|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.0005 | 0.0008 | 0.0008 | 1.7288 | 1.6783 | 10000 |
| StandardScaler | 0.0003 | 0.0006 | n/a | 1.6964 | n/a | 10000 |
| QuantileClipper | 0.0006 | n/a | 0.0031 | n/a | 5.0533 | 10000 |
| EqualSizeDiscretizer (5 bins) | 0.0013 | 0.0022 | 0.0069 | 1.7034 | 5.3660 | 10000 |
| OneHotEncoder | 0.0029 | 0.0046 | 0.0168 | 1.6126 | 5.8544 | 10000 |
| OrdinalEncoder | 0.0014 | 0.0045 | 0.0077 | 3.2078 | 5.4810 | 10000 |
| TargetEncoder | 0.0014 | 0.0080 | 0.0079 | 5.8261 | 5.7585 | 10000 |
| WOEEncoder | 0.0018 | n/a | 0.0075 | n/a | 4.1173 | 10000 |
| NumericImputer (mean) | 0.0043 | 0.0390 | 0.0189 | 9.1230 | 4.4255 | 1000000 |
| StandardScaler | 0.0061 | 0.0188 | n/a | 3.0775 | n/a | 1000000 |
| QuantileClipper | 0.0092 | n/a | 0.0876 | n/a | 9.5320 | 1000000 |
| EqualSizeDiscretizer (5 bins) | 0.0297 | 0.1728 | 0.2806 | 5.8124 | 9.4373 | 1000000 |
| OneHotEncoder | 0.0424 | 0.4300 | 0.4556 | 10.1514 | 10.7552 | 1000000 |
| OrdinalEncoder | 0.0169 | 0.4040 | 0.6488 | 23.9173 | 38.4069 | 1000000 |
| TargetEncoder | 0.0188 | 0.7186 | 0.4976 | 38.1269 | 26.4009 | 1000000 |
| WOEEncoder | 0.0177 | n/a | 0.5252 | n/a | 29.6559 | 1000000 |
| NumericImputer (mean) | 0.0006 | 0.0023 | 0.0014 | 4.1463 | 2.5478 | 50000 |
| StandardScaler | 0.0006 | 0.0011 | n/a | 1.9072 | n/a | 50000 |
| QuantileClipper | 0.0014 | n/a | 0.0061 | n/a | 4.4001 | 50000 |
| EqualSizeDiscretizer (5 bins) | 0.0022 | 0.0093 | 0.0179 | 4.1737 | 8.0092 | 50000 |
| OneHotEncoder | 0.0041 | 0.0216 | 0.0330 | 5.2414 | 8.0228 | 50000 |
| OrdinalEncoder | 0.0022 | 0.0210 | 0.0343 | 9.4230 | 15.4153 | 50000 |
| TargetEncoder | 0.0023 | 0.0371 | 0.0263 | 15.9639 | 11.3113 | 50000 |
| WOEEncoder | 0.0029 | n/a | 0.0287 | n/a | 9.8465 | 50000 |
| NumericImputer (mean) | 0.0023 | 0.0201 | 0.0100 | 8.8514 | 4.3870 | 500000 |
| StandardScaler | 0.0026 | 0.0095 | n/a | 3.6801 | n/a | 500000 |
| QuantileClipper | 0.0038 | n/a | 0.0446 | n/a | 11.6186 | 500000 |
| EqualSizeDiscretizer (5 bins) | 0.0157 | 0.0862 | 0.1431 | 5.4793 | 9.0987 | 500000 |
| OneHotEncoder | 0.0204 | 0.2178 | 0.2268 | 10.6747 | 11.1181 | 500000 |
| OrdinalEncoder | 0.0091 | 0.2024 | 0.3223 | 22.3264 | 35.5502 | 500000 |
| TargetEncoder | 0.0099 | 0.3567 | 0.2450 | 36.0553 | 24.7666 | 500000 |
| WOEEncoder | 0.0095 | n/a | 0.2577 | n/a | 27.0116 | 500000 |

## Features sweep

| transformer | gators_s | sklearn_s | feature_engine_s | speedup_vs_sklearn | speedup_vs_feature_engine | n_numeric | n_categorical | n_features |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.0006 | 0.0040 | 0.0021 | 6.8753 | 3.5923 | 4 | 2 | 6 |
| StandardScaler | 0.0006 | 0.0018 | n/a | 3.3207 | n/a | 4 | 2 | 6 |
| QuantileClipper | 0.0010 | n/a | 0.0113 | n/a | 11.3756 | 4 | 2 | 6 |
| EqualSizeDiscretizer (5 bins) | 0.0043 | 0.0185 | 0.0330 | 4.3336 | 7.7341 | 4 | 2 | 6 |
| OneHotEncoder | 0.0048 | 0.0424 | 0.0475 | 8.8375 | 9.9016 | 4 | 2 | 6 |
| OrdinalEncoder | 0.0025 | 0.0391 | 0.0644 | 15.3878 | 25.3515 | 4 | 2 | 6 |
| TargetEncoder | 0.0028 | 0.0724 | 0.0523 | 25.6219 | 18.5212 | 4 | 2 | 6 |
| WOEEncoder | 0.0031 | n/a | 0.0531 | n/a | 16.9996 | 4 | 2 | 6 |
| NumericImputer (mean) | 0.0010 | 0.0086 | 0.0043 | 8.9695 | 4.4447 | 8 | 4 | 12 |
| StandardScaler | 0.0011 | 0.0038 | n/a | 3.5540 | n/a | 8 | 4 | 12 |
| QuantileClipper | 0.0015 | n/a | 0.0211 | n/a | 13.9631 | 8 | 4 | 12 |
| EqualSizeDiscretizer (5 bins) | 0.0070 | 0.0366 | 0.0644 | 5.2247 | 9.1945 | 8 | 4 | 12 |
| OneHotEncoder | 0.0100 | 0.0849 | 0.0974 | 8.5037 | 9.7557 | 8 | 4 | 12 |
| OrdinalEncoder | 0.0050 | 0.0794 | 0.1286 | 16.0137 | 25.9458 | 8 | 4 | 12 |
| TargetEncoder | 0.0045 | 0.1407 | 0.1019 | 31.6175 | 22.8950 | 8 | 4 | 12 |
| WOEEncoder | 0.0052 | n/a | 0.1052 | n/a | 20.1127 | 8 | 4 | 12 |
| NumericImputer (mean) | 0.0055 | 0.0434 | 0.0207 | 7.9353 | 3.7839 | 40 | 20 | 60 |
| StandardScaler | 0.0046 | 0.0197 | n/a | 4.2611 | n/a | 40 | 20 | 60 |
| QuantileClipper | 0.0075 | n/a | 0.0956 | n/a | 12.6825 | 40 | 20 | 60 |
| EqualSizeDiscretizer (5 bins) | 0.0253 | 0.1780 | 0.2983 | 7.0264 | 11.7711 | 40 | 20 | 60 |
| OneHotEncoder | 0.0481 | 0.4529 | 0.5516 | 9.4197 | 11.4726 | 40 | 20 | 60 |
| OrdinalEncoder | 0.0195 | 0.4191 | 0.6546 | 21.4377 | 33.4870 | 40 | 20 | 60 |
| TargetEncoder | 0.0198 | 0.7771 | 0.5150 | 39.3238 | 26.0622 | 40 | 20 | 60 |
| WOEEncoder | 0.0207 | n/a | 0.5278 | n/a | 25.4841 | 40 | 20 | 60 |
| NumericImputer (mean) | 0.0091 | 0.0629 | 0.0310 | 6.8862 | 3.3954 | 60 | 20 | 80 |
| StandardScaler | 0.0074 | 0.0298 | n/a | 4.0151 | n/a | 60 | 20 | 80 |
| QuantileClipper | 0.0105 | n/a | 0.1433 | n/a | 13.6051 | 60 | 20 | 80 |
| EqualSizeDiscretizer (5 bins) | 0.0373 | 0.2701 | 0.4531 | 7.2444 | 12.1514 | 60 | 20 | 80 |
| OneHotEncoder | 0.0463 | 0.4432 | 0.5574 | 9.5735 | 12.0414 | 60 | 20 | 80 |
| OrdinalEncoder | 0.0202 | 0.4209 | 0.6756 | 20.8826 | 33.5225 | 60 | 20 | 80 |
| TargetEncoder | 0.0213 | 0.7908 | 0.5146 | 37.0811 | 24.1301 | 60 | 20 | 80 |
| WOEEncoder | 0.0206 | n/a | 0.5334 | n/a | 25.9485 | 60 | 20 | 80 |

## Missingness sweep

| transformer | gators_s | sklearn_s | feature_engine_s | speedup_vs_sklearn | speedup_vs_feature_engine | null_frac |
|---:|---:|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.0006 | 0.0051 | 0.0017 | 8.3632 | 2.7133 | 0.0000 |
| NumericImputer (mean) | 0.0010 | 0.0060 | 0.0035 | 6.2924 | 3.7015 | 0.0100 |
| NumericImputer (mean) | 0.0009 | 0.0081 | 0.0041 | 8.7162 | 4.4278 | 0.1000 |
| NumericImputer (mean) | 0.0010 | 0.0164 | 0.0069 | 16.8660 | 7.0867 | 0.5000 |

## Cardinality sweep

| transformer | gators_s | sklearn_s | feature_engine_s | speedup_vs_sklearn | speedup_vs_feature_engine | cardinality |
|---:|---:|---:|---:|---:|---:|---:|
| OneHotEncoder | 0.0013 | 0.0046 | 0.0026 | 3.5910 | 1.9849 | 5 |
| OrdinalEncoder | 0.0008 | 0.0044 | 0.0083 | 5.4464 | 10.2851 | 5 |
| TargetEncoder | 0.0008 | 0.0088 | 0.0067 | 10.9013 | 8.2150 | 5 |
| WOEEncoder | 0.0011 | n/a | 0.0065 | n/a | 5.9952 | 5 |
| OneHotEncoder | 0.0015 | 0.0054 | 0.0081 | 3.6141 | 5.4678 | 20 |
| OrdinalEncoder | 0.0009 | 0.0052 | 0.0093 | 5.9992 | 10.6552 | 20 |
| TargetEncoder | 0.0009 | 0.0098 | 0.0077 | 11.3560 | 8.9657 | 20 |
| WOEEncoder | 0.0011 | n/a | 0.0081 | n/a | 7.3179 | 20 |
| OneHotEncoder | 0.0026 | 0.0054 | 0.0349 | 2.0605 | 13.2465 | 100 |
| OrdinalEncoder | 0.0009 | 0.0047 | 0.0084 | 5.5355 | 9.9048 | 100 |
| TargetEncoder | 0.0009 | 0.0088 | 0.0070 | 10.0035 | 8.0132 | 100 |
| WOEEncoder | 0.0011 | n/a | 0.0069 | n/a | 6.4158 | 100 |
| OneHotEncoder | 0.0138 | 0.0123 | 0.9897 | 0.8969 | 71.9168 | 1000 |
| OrdinalEncoder | 0.0014 | 0.0063 | 0.0095 | 4.4537 | 6.7361 | 1000 |
| TargetEncoder | 0.0013 | 0.0119 | 0.0083 | 9.2056 | 6.4176 | 1000 |
| WOEEncoder | 0.0017 | n/a | 0.0079 | n/a | 4.5447 | 1000 |

## Threads sweep

| n_rows | transformer | threads | gators_s | sklearn_s | feature_engine_s |
|---:|---:|---:|---:|---:|---:|
| 50000 | NumericImputer (mean) | 1 | 0.0006 | 0.0023 | 0.0014 |
| 50000 | NumericImputer (mean) | default | 0.0006 | 0.0023 | 0.0014 |
| 50000 | OneHotEncoder | 1 | 0.0050 | 0.0216 | 0.0330 |
| 50000 | OneHotEncoder | default | 0.0045 | 0.0216 | 0.0330 |
| 50000 | TargetEncoder | 1 | 0.0043 | 0.0371 | 0.0263 |
| 50000 | TargetEncoder | default | 0.0022 | 0.0371 | 0.0263 |
| 500000 | NumericImputer (mean) | 1 | 0.0048 | 0.0201 | 0.0100 |
| 500000 | NumericImputer (mean) | default | 0.0021 | 0.0201 | 0.0100 |
| 500000 | OneHotEncoder | 1 | 0.0562 | 0.2178 | 0.2268 |
| 500000 | OneHotEncoder | default | 0.0253 | 0.2178 | 0.2268 |
| 500000 | TargetEncoder | 1 | 0.0416 | 0.3567 | 0.2450 |
| 500000 | TargetEncoder | default | 0.0111 | 0.3567 | 0.2450 |
