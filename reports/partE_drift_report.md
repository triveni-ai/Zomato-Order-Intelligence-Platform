# Part E — Data Drift Monitoring Report

## Method

Population Stability Index (PSI) compares feature distributions between training and held-out test data.

Training data: `data/train_imputed.csv`

Comparison data: `data/test_imputed.csv`

## PSI interpretation

- PSI below 0.10: No significant drift.
- PSI from 0.10 to below 0.20: Moderate drift.
- PSI 0.20 or above: Significant drift.

## Results

| Feature | Type | PSI | Interpretation |
|---|---|---:|---|
| items | Numerical | 0.0014 | No significant drift |
| order_value_inr | Numerical | 0.0034 | No significant drift |
| distance_km | Numerical | 0.0037 | No significant drift |
| prep_time_min | Numerical | 0.0041 | No significant drift |
| rider_load | Numerical | 0.0025 | No significant drift |
| delivery_time_min | Numerical | 0.0058 | No significant drift |
| weather | Categorical | 0.0037 | No significant drift |

## Sensitivity check

The test distance feature was artificially increased by 50% to verify whether the PSI detector responds to a distribution shift.

- Shifted distance PSI: 0.3826
- Interpretation: Significant drift
- PSI above 0.20: True

This is a synthetic sensitivity test, not evidence that real production data has drifted.

## Limitations

The held-out test dataset is used as a comparison distribution because production data is unavailable.

PSI detects changes in feature distributions. It does not directly measure model accuracy or concept drift.