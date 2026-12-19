Part A — Data Foundation and Statistical Audit

 1. Project Overview

This part of the Zomato Order Intelligence Platform focuses on preparing the order dataset, checking data quality, identifying outliers, handling missing values and performing statistical analysis.

The dataset used in this project is synthetically generated for educational and project purposes. It is not actual Zomato operational data.

## 2. Dataset Overview

- Original dataset: `data/orders.csv`
- Original rows: 12,400
- Original columns: 16
- Duplicate records identified: 400
- Impossible records removed: 40
- Final cleaned rows: 11,960

## 3. Data Cleaning

The following operations were performed:

1. Loaded and inspected the original dataset.
2. Removed 400 duplicate records.
3. Corrected data types, including date and numeric columns.
4. Standardised text values by removing unnecessary spaces and converting text to lowercase.
5. Removed impossible values, including zero-item orders and negative distances.
6. Validated the cleaned dataset using assertions.

Final cleaned dataset size: **11,960 rows**.

## 4. Train-Test Split

The cleaned dataset was divided into training and testing datasets.

- Training data: 9,568 rows (80%)
- Testing data: 2,392 rows (20%)
- Random state: 42
- Stratification: Cancellation status

The cancellation proportions were approximately 6.54% in training data and 6.56% in testing data.

## 5. Outlier Detection

The Interquartile Range (IQR) method was used to identify outliers.

The outlier boundaries were calculated using training data only and then applied to both datasets.

Outliers were identified but not automatically removed, so potentially meaningful extreme observations were retained.

The outlier report is saved as:

`reports/partA_outlier_report.csv`

## 6. Missing Value Imputation

Missing values were handled using statistics calculated from the training dataset only.

| Column | Imputation method | Training value |
|---|---|---:|
| distance_km | Median | 3.53 |
| prep_time_min | Median | 18.2 |
| rider_load | Median | 2.0 |
| weather | Mode | clear |

The same training-derived values were applied to the testing dataset.

Both imputed datasets passed the missing-value validation checks.

## 7. Statistical Analysis

### Delivery Time Summary

| Statistical measure | Value |
|---|---:|
| Mean | 53.91 minutes |
| Median | 52.10 minutes |
| Standard deviation | 14.63 minutes |
| Minimum | 15.20 minutes |
| Maximum | 146.00 minutes |
| 25th percentile | 43.60 minutes |
| 50th percentile | 52.10 minutes |
| 75th percentile | 62.30 minutes |

### Weather Analysis

| Weather | Average delivery time |
|---|---:|
| Clear | 51.66 minutes |
| Rain | 57.33 minutes |
| Heavy rain | 65.54 minutes |

Heavy rain has the highest average delivery time among the three weather conditions.

### Payment Mode Analysis

Average delivery times were similar across payment modes:

- Card: 53.69 minutes
- COD: 53.81 minutes
- UPI: 54.01 minutes
- Wallet: 54.04 minutes

### Correlation Analysis

| Feature | Correlation with delivery time |
|---|---:|
| distance_km | 0.787 |
| prep_time_min | 0.363 |
| rider_load | 0.183 |
| order_value_inr | 0.009 |
| items | 0.007 |

Distance has a strong positive linear correlation with delivery time. Preparation time has a moderate positive correlation, while rider load has a weaker positive correlation.

Correlation does not establish causation.

### Skewness Analysis

Delivery-time skewness: **0.751**

The positive value indicates a right-skewed distribution, meaning some orders have considerably longer delivery times than most orders.

## 8. Hypothesis Testing

### Research Question

Does heavy rain significantly increase average delivery time compared with clear weather?

### Hypotheses

- Null hypothesis (H0): Heavy rain does not have a higher population mean delivery time than clear weather.
- Alternative hypothesis (H1): Heavy rain has a higher population mean delivery time than clear weather.

### Test Details

- Statistical test: Welch's independent two-sample t-test
- Significance level: 0.05
- Clear weather sample size: 6,833
- Heavy rain sample size: 738
- Clear weather mean: 51.66 minutes
- Heavy rain mean: 65.54 minutes
- Mean difference: 13.88 minutes
- T-statistic: 26.0218
- P-value: 2.144129108607352e-112

### Decision

Since the p-value is smaller than 0.05, the null hypothesis is rejected.

### Conclusion

There is statistically significant evidence that the average delivery time is higher during heavy rain than during clear weather in this synthetic dataset.

This result indicates an association and does not, by itself, prove causation.

## 9. Generated Reports and Datasets

The following outputs were generated:

- `data/train.csv`
- `data/test.csv`
- `data/train_imputed.csv`
- `data/test_imputed.csv`
- `reports/partA_outlier_report.csv`
- `reports/city_analysis.csv`
- `reports/weather_analysis.csv`
- `reports/payment_analysis.csv`
- `reports/correlation_matrix.csv`
- `reports/partA_hypothesis_test.csv`

## 10. Final Summary

Part A established a cleaned and validated dataset, created reproducible training and testing splits, detected outliers, imputed missing values using training data statistics and performed descriptive and inferential statistical analysis.

The prepared datasets and reports will be used in the subsequent machine learning stages of the project.