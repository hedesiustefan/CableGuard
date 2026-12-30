# M1 model comparison

The [published study](https://doi.org/10.1109/JSTARS.2026.3716768) and the [authors’ baseline results](https://github.com/UAH-PSI/das-vessel-detection#baseline-aiml-experiments-supporting-the-jstars-journal) use a 1,000 m threshold. Classification includes all distances. The near class includes vessels at or within 1,000 m. Distance training and evaluation use only this subset.

| Run | Classification cases | Weighted F1 | Near-vessel F1 | Distance cases | MAE (m) |
|---|---:|---:|---:|---:|---:|
| Published reference | — | 90.11% | 84.23% | — | 141 |
| Public protocol reproduced | 74,727 | 90.11% | 84.23% | 24,206 | 141.25 |
| CableGuard ETL | 74,771 | 89.37% | 83.03% | 24,250 | 164.12 |
| M1 CNN | 74,771 | 89.34% | 83.31% | 24,250 | 181.09 |

The reproduced weighted F1 differs from the reference by 0.00 percentage points and near-vessel F1 by 0.00 points. The MAE difference is +0.25 m.
Global F1 uses the combined confusion matrix, weighted by class support. Global MAE divides the total absolute error by the number of distance estimates.

## Protocols

The public protocol takes the natural log of energy floored at 1e-23 and averages all 250 channels. Each example concatenates five consecutive 100-band readings with a stride of one. Classification uses the majority label. Regression filters by distance before grouping and takes the middle target. The public runner assigns groups to their first day. This includes 36 groups spanning midnight in each task, so adjacent folds can share readings. The other nine days are split randomly into 80% training and 20% validation. For evaluation, each test day uses a second sliding group of five predictions and targets, with majority voting for classification and averaging for regression. Grouping removes four cases from the full sequence and smoothing removes four more per test day.

The CableGuard row is the baseline for the CNN. It averages each ten-second ETL matrix over 247 channels, keeping 100 log-energy features. Each fold uses eight training days, the next day after the test day for validation, and one held-out day. Each reading is scored once without smoothing.

The CNN uses the same days and keeps the full 247 × 100 matrix. Its attention weights give an acoustic estimate along the simulated cable. Marlinks-NS supplies no along-cable labels, so position error is unavailable. See the [training instructions](../../training/README.md).

## Reproduction

Use [Marlinks-NS v1.0.0](https://doi.org/10.5281/zenodo.15611778) and the [dataset setup](../dataset.md). Both XGBoost models use 500 trees, depth 10, learning rate 0.05, seed 42 and four CPU threads. The classifier uses binary logistic loss and the regressor uses squared error. Training uses the original class distribution and all 500 rounds.

Python 3.11.18, XGBoost 3.2.0, scikit-learn 1.9.1, NumPy 2.4.6.

```bash
uv sync --locked
make etl-verify
uv run python -m training.m1.baseline
uv run python -m training.m1.report
```

The CNN uses the [Colab notebook](../../training/m1/cnn.ipynb). The [ten-fold summary](m1_cnn.json) records the selected epochs, validation losses and test counts.

Python 3.13.18, PyTorch 2.14.1+cu130, NumPy 2.4.6, pandas 2.2.3, device Tesla T4, CUDA 13.0.

## Public protocol by test day

| Run | Classification cases | Weighted F1 | Near-vessel F1 | Distance cases | MAE (m) |
|---|---:|---:|---:|---:|---:|
| 2023-06-16 | 7,894 | 88.23% | 82.86% | 2,825 | 140.23 |
| 2023-06-17 | 8,612 | 91.04% | 85.57% | 2,794 | 133.43 |
| 2023-06-18 | 8,612 | 91.15% | 85.89% | 2,735 | 140.33 |
| 2023-06-19 | 8,612 | 88.75% | 79.69% | 2,589 | 158.60 |
| 2023-06-20 | 8,612 | 88.36% | 83.18% | 3,140 | 158.43 |
| 2023-06-21 | 7,573 | 92.80% | 86.44% | 2,031 | 134.84 |
| 2023-06-22 | 2,460 | 78.52% | 77.83% | 972 | 160.22 |
| 2023-06-23 | 8,612 | 90.99% | 86.02% | 2,930 | 134.02 |
| 2023-06-24 | 8,612 | 90.70% | 86.31% | 3,008 | 132.36 |
| 2023-06-25 | 5,128 | 93.54% | 85.66% | 1,182 | 116.68 |

## CableGuard ETL by test day

| Run | Classification cases | Weighted F1 | Near-vessel F1 | Distance cases | MAE (m) |
|---|---:|---:|---:|---:|---:|
| 2023-06-16 | 7,898 | 87.45% | 81.96% | 2,829 | 163.28 |
| 2023-06-17 | 8,616 | 90.71% | 85.16% | 2,798 | 159.16 |
| 2023-06-18 | 8,616 | 90.16% | 84.24% | 2,739 | 162.61 |
| 2023-06-19 | 8,616 | 87.77% | 77.74% | 2,593 | 183.74 |
| 2023-06-20 | 8,616 | 87.78% | 82.26% | 3,144 | 178.66 |
| 2023-06-21 | 7,577 | 92.02% | 84.90% | 2,035 | 155.29 |
| 2023-06-22 | 2,464 | 80.38% | 78.76% | 976 | 179.92 |
| 2023-06-23 | 8,616 | 89.44% | 83.59% | 2,934 | 156.61 |
| 2023-06-24 | 8,616 | 89.61% | 84.75% | 3,012 | 156.78 |
| 2023-06-25 | 5,136 | 93.53% | 85.63% | 1,190 | 139.35 |

## M1 CNN by test day

| Run | Classification cases | Weighted F1 | Near-vessel F1 | Distance cases | MAE (m) |
|---|---:|---:|---:|---:|---:|
| 2023-06-16 | 7,898 | 87.55% | 82.63% | 2,829 | 178.67 |
| 2023-06-17 | 8,616 | 89.94% | 84.65% | 2,798 | 186.20 |
| 2023-06-18 | 8,616 | 89.61% | 84.31% | 2,739 | 176.20 |
| 2023-06-19 | 8,616 | 88.79% | 80.01% | 2,593 | 179.70 |
| 2023-06-20 | 8,616 | 88.07% | 82.59% | 3,144 | 191.05 |
| 2023-06-21 | 7,577 | 91.18% | 83.98% | 2,035 | 200.79 |
| 2023-06-22 | 2,464 | 85.03% | 82.94% | 976 | 182.42 |
| 2023-06-23 | 8,616 | 89.63% | 83.78% | 2,934 | 160.46 |
| 2023-06-24 | 8,616 | 88.58% | 83.05% | 3,012 | 179.74 |
| 2023-06-25 | 5,136 | 93.56% | 86.26% | 1,190 | 182.22 |
