# Part E — Cancellation Model Fairness Audit

## Method

The saved cancellation pipeline was evaluated on the held-out imputed test dataset.

- Test rows: 2392
- Decision threshold: 0.1
- Groups: Five cities with the largest test samples.
- Target: Actual cancellation indicator.

## City-wise results

| City | Rows | Actual cancellations | Predicted cancellations | Precision | Recall | FPR | FNR | Prediction rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mumbai | 549 | 48 | 106 | 0.2358 | 0.5208 | 0.1617 | 0.4792 | 0.1931 |
| pune | 483 | 32 | 87 | 0.1379 | 0.3750 | 0.1663 | 0.6250 | 0.1801 |
| delhi | 466 | 22 | 70 | 0.1571 | 0.5000 | 0.1329 | 0.5000 | 0.1502 |
| hyderabad | 449 | 25 | 76 | 0.1711 | 0.5200 | 0.1486 | 0.4800 | 0.1693 |
| bengaluru | 436 | 29 | 82 | 0.1829 | 0.5172 | 0.1646 | 0.4828 | 0.1881 |

## Between-city metric gaps

| Metric | Maximum minus minimum |
|---|---:|
| precision | 0.0979 |
| recall | 0.1458 |
| fpr | 0.0334 |
| fnr | 0.1458 |
| prediction_rate | 0.0429 |

## Interpretation and limitations

Differences in metrics indicate that model performance may vary across cities. They do not by themselves prove unfair treatment or discrimination.

City sample sizes and cancellation rates may differ. Small group sizes can make metrics unstable.

This is a group-level audit, not a causal analysis.

Human review is recommended before using cancellation risk predictions for consequential customer decisions.

No city-specific threshold adjustment was applied.