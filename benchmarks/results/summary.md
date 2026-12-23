# Benchmark results
Generated on macOS-26.7.3-arm64-arm-64bit-Mach-O, Python 3.14.7.

### 50,000 rows

| Transformer | gators (s) | scikit-learn (s) | feature-engine (s) | speedup vs sklearn | speedup vs feature-engine |
|---|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.001 | 0.002 | 0.001 | 4.1x | 2.5x |
| StandardScaler | 0.001 | 0.001 | n/a | 1.9x | n/a |
| QuantileClipper | 0.001 | n/a | 0.006 | n/a | 4.4x |
| EqualSizeDiscretizer (5 bins) | 0.002 | 0.009 | 0.018 | 4.2x | 8.0x |
| OneHotEncoder | 0.004 | 0.022 | 0.033 | 5.2x | 8.0x |
| OrdinalEncoder | 0.002 | 0.021 | 0.034 | 9.4x | 15.4x |
| TargetEncoder | 0.002 | 0.037 | 0.026 | 16.0x | 11.3x |
| WOEEncoder | 0.003 | n/a | 0.029 | n/a | 9.8x |

### 500,000 rows

| Transformer | gators (s) | scikit-learn (s) | feature-engine (s) | speedup vs sklearn | speedup vs feature-engine |
|---|---:|---:|---:|---:|---:|
| NumericImputer (mean) | 0.002 | 0.020 | 0.010 | 8.9x | 4.4x |
| StandardScaler | 0.003 | 0.010 | n/a | 3.7x | n/a |
| QuantileClipper | 0.004 | n/a | 0.045 | n/a | 11.6x |
| EqualSizeDiscretizer (5 bins) | 0.016 | 0.086 | 0.143 | 5.5x | 9.1x |
| OneHotEncoder | 0.020 | 0.218 | 0.227 | 10.7x | 11.1x |
| OrdinalEncoder | 0.009 | 0.202 | 0.322 | 22.3x | 35.6x |
| TargetEncoder | 0.010 | 0.357 | 0.245 | 36.1x | 24.8x |
| WOEEncoder | 0.010 | n/a | 0.258 | n/a | 27.0x |
