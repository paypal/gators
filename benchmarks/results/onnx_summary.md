# ONNX serving benchmark results
Generated on macOS-26.7.3-arm64-arm-64bit-Mach-O, Python 3.14.7.

`gators` 1.4.0, `polars` 2.1.0, `onnx` 1.18.0, `onnxruntime` 1.32.0.

Fit rows: 50,000. Serving rows sampled independently (seed=1) up to 100,000; each batch size is the first N rows of that serving set.

All parity checks (ONNX Runtime vs. native Polars `transform`, atol=0.0001) passed before any timing below was recorded.

### impute_scale

Serialized ONNX graph size: 6,135 bytes.

| Batch size | gators (s) | onnx (s) | onnx vs gators | gators (rows/s) | onnx (rows/s) | gators Δpeak-RSS (MB) | onnx Δpeak-RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000356 | 0.000169 | 2.11x | 2,807 | 5,930 | 0.5 | 0.0 |
| 10 | 0.000337 | 0.000196 | 1.72x | 29,718 | 51,075 | 0.0 | 0.0 |
| 100 | 0.000347 | 0.000195 | 1.79x | 287,873 | 514,139 | 0.1 | 0.0 |
| 1,000 | 0.000302 | 0.000214 | 1.42x | 3,306,233 | 4,678,363 | 0.2 | 0.0 |
| 10,000 | 0.000358 | 0.000287 | 1.25x | 27,913,468 | 34,893,906 | 3.0 | 0.2 |
| 100,000 | 0.000722 | 0.000937 | 0.77x | 138,480,180 | 106,747,396 | 24.5 | 6.2 |

### impute_clip_discretize

Serialized ONNX graph size: 12,377 bytes.

| Batch size | gators (s) | onnx (s) | onnx vs gators | gators (rows/s) | onnx (rows/s) | gators Δpeak-RSS (MB) | onnx Δpeak-RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000755 | 0.000280 | 2.70x | 1,324 | 3,576 | 0.3 | 0.0 |
| 10 | 0.000708 | 0.000333 | 2.13x | 14,121 | 30,053 | 0.0 | 0.0 |
| 100 | 0.000688 | 0.000338 | 2.03x | 145,357 | 295,639 | 0.0 | 0.0 |
| 1,000 | 0.000712 | 0.000372 | 1.92x | 1,404,658 | 2,690,885 | 0.2 | 0.1 |
| 10,000 | 0.000945 | 0.000591 | 1.60x | 10,577,343 | 16,907,343 | 0.1 | 0.0 |
| 100,000 | 0.001744 | 0.002962 | 0.59x | 57,323,015 | 33,764,289 | 21.2 | 14.2 |

### impute_encode_scale

Serialized ONNX graph size: 37,537 bytes.

| Batch size | gators (s) | onnx (s) | onnx vs gators | gators (rows/s) | onnx (rows/s) | gators Δpeak-RSS (MB) | onnx Δpeak-RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.001193 | 0.000443 | 2.69x | 838 | 2,258 | 0.0 | 0.0 |
| 10 | 0.001152 | 0.000485 | 2.37x | 8,683 | 20,599 | 0.0 | 0.0 |
| 100 | 0.001045 | 0.000459 | 2.27x | 95,740 | 217,628 | 0.0 | 0.0 |
| 1,000 | 0.001093 | 0.000540 | 2.02x | 914,879 | 1,851,423 | 0.0 | 0.0 |
| 10,000 | 0.001431 | 0.000830 | 1.72x | 6,987,105 | 12,044,565 | 0.4 | 0.0 |
| 100,000 | 0.004429 | 0.004241 | 1.04x | 22,576,549 | 23,581,196 | 131.9 | 28.7 |
