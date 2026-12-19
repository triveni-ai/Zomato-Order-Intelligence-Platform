# Part C — Customer Intelligence

## 1. Customer Segmentation

### 1.1 Objective

The objective was to identify meaningful customer groups using four behavioural features:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

All four features were standardised using `StandardScaler` before applying K-Means clustering.

K-Means was evaluated for K = 2 to 7, using 10 initialisations and `random_state=42`.

### 1.2 K Selection

The Dunn index was calculated as the minimum distance between observations belonging to different clusters divided by the maximum within-cluster pairwise distance.

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.0425 | 0.174048 |
| 3 | 900.6426 | 0.334182 |
| 4 | 811.7905 | 0.010842 |
| 5 | 741.7513 | 0.013770 |
| 6 | 702.1487 | 0.028165 |
| 7 | 667.2131 | 0.028165 |

**Selected K = 3.**

The WCSS decreases sharply from 3587.0425 at K=2 to 900.6426 at K=3, while further reductions are comparatively smaller. K=3 also produces the highest Dunn index (0.334182), indicating better cluster separation relative to within-cluster spread.

### 1.3 Customer Segment Profiles

The following profiles use the original, unscaled feature values.

| Segment | Customers | Percentage | Monthly Orders | Average Order Value (₹) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 338 | 18.778% | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | 842 | 46.778% | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 34.444% | 9.008 | 421.314 | 0.451 | 0.097 |

### 1.4 Business Interpretation and Actions

**Segment 0 — Late-Night Premium Customers**

These customers have the highest average order value and the highest late-night ordering share.

Business action: Maintain late-night restaurant availability and promote premium meal combinations during late-night hours.

**Segment 1 — Low-Frequency Value Customers**

These customers have the lowest monthly order frequency and lowest average order value.

Business action: Encourage repeat purchases through affordable meal bundles, weekday offers and customer re-engagement campaigns.

**Segment 2 — Promotion-Driven Regulars**

These customers have the highest monthly order frequency and highest promotion usage.

Business action: Provide personalised offers and loyalty rewards while monitoring discount costs and profitability.

## 2. Principal Component Analysis (PCA)

PCA was applied to the four standardised behavioural features.

### 2.1 Explained Variance

| Component | Explained Variance Ratio | Cumulative Variance |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Three principal components are required to retain at least 95% of the total variance.

The sum of all explained variance ratios is approximately 1.0.

### 2.2 Two-Dimensional PCA Cluster Centroids

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

### 2.3 PCA Limitations

PCA captures linear combinations of features and may not represent complex nonlinear customer behaviour. Principal components are also less directly interpretable than the original behavioural features, so the original segment profiles remain important for business decisions.

## 3. Anomaly Detection

### 3.1 Objective and Data

Anomaly detection was performed on the combined cleaned training and test orders.

- Total cleaned orders: 11,960
- Known injected anomalous orders: 120

The three methods evaluated were:

1. Z-score on `order_value_inr`, using an absolute z-score threshold greater than 3.
2. IQR on `order_value_inr`, using 1.5 times the interquartile range.
3. Isolation Forest using `items`, `order_value_inr`, `distance_km`, `prep_time_min` and `rider_load`.

Missing numerical feature values for Isolation Forest were median-imputed.

### 3.2 Anomaly Detection Results

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score (|z| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR (1.5 × IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.01) | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |

### 3.3 Isolation Forest Contamination Sensitivity

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 118 | 0.9833 | 0.9833 | 0.9833 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### 3.4 Method Selection and Distribution Analysis

Z-score performed best on this synthetic dataset, achieving an F1 score of 1.0000 and identifying all 120 injected anomalies without false positives. However, order value has strong right skewness (10.4566), with a mean of ₹1,019.23 and median of ₹710.00. Strong skewness can distort the mean and standard deviation, while multiple extreme observations can mask one another. Although these are known weaknesses of Z-score detection, they did not cause missed detections in this experiment. Isolation Forest at 1% contamination also performed strongly, with an F1 score of 0.9833. Z-score is selected for this dataset, while Isolation Forest remains a useful alternative for detecting unusual combinations of features.

## 4. Item-Based Collaborative Filtering

### 4.1 Dataset and Sparsity

The recommender used `data/interactions.csv`.

- Unique users: 2,996
- Unique restaurants: 80
- Total ratings: 19,694
- Training ratings: 15,755
- Testing ratings: 3,939
- Random seed: 42
- Test proportion: 20%

Matrix sparsity:

**0.917832 (91.7832%)**

This indicates that most possible user-restaurant combinations do not have an observed rating.

### 4.2 Recommendation Method

An item-based collaborative filtering approach was implemented.

1. Ratings were randomly divided into training and testing sets.
2. Each user's mean rating was calculated using training ratings only.
3. Observed ratings were mean-centred by subtracting the corresponding user mean.
4. Missing ratings were represented as zero in the mean-centred matrix.
5. Cosine similarity was calculated between restaurant columns.
6. Predictions used up to the 10 most similar restaurants rated by the user, considering only positive similarities.

The predicted rating was calculated using:

\[
\hat r_{u,i} =
\bar r_u +
\frac{\sum_{j \in N(i;u)} s_{ij}(r_{u,j}-\bar r_u)}
{\sum_{j \in N(i;u)} |s_{ij}|}
\]

Where:

- \(\hat r_{u,i}\) is the predicted rating for user \(u\) and restaurant \(i\).
- \(\bar r_u\) is the user's mean rating.
- \(s_{ij}\) is the cosine similarity between restaurants \(i\) and \(j\).
- \(N(i;u)\) contains at most 10 positively similar restaurants already rated by the user.

If no positive-similarity neighbours are available, the user's mean rating is used. If the user has no training ratings, the global training mean is used.

### 4.3 RMSE Comparison

| Model | RMSE |
|---|---:|
| Global Mean Baseline | 1.175105 |
| Item-Based Collaborative Filtering | 1.005450 |

The item-based recommender achieved a lower RMSE than the global mean baseline, improving prediction error by approximately 14.44%.

This demonstrates that incorporating restaurant-to-restaurant rating similarity improves held-out rating predictions compared with using only the overall average.

### 4.4 Top Five Restaurant Recommendations

After evaluation, the recommender was refitted using all available ratings. Already-rated restaurants were excluded from recommendations.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

## 5. Generated Artifacts

The following files were generated:

### Scripts

- `scripts/partC_customer_segmentation.py`
- `scripts/partC_segment_profiles.py`
- `scripts/partC_anomaly_detection.py`
- `scripts/partC_item_recommender.py`

### Data

- `data/customer_segments.csv`

### Reports

- `reports/partC_k_selection.csv`
- `reports/partC_segment_profiles.csv`
- `reports/partC_pca_variance.csv`
- `reports/partC_pca_centroids.csv`
- `reports/partC_anomaly_comparison.csv`
- `reports/partC_anomaly_sensitivity.csv`
- `reports/partC_recommender_metrics.csv`
- `reports/partC_top5_recommendations.csv`

## 6. Conclusion

Part C successfully implemented customer segmentation, PCA-based dimensionality reduction, three anomaly-detection methods with contamination sensitivity analysis, and item-based collaborative filtering.

Three customer segments were identified and translated into actionable business profiles. Z-score achieved perfect anomaly detection on the injected anomalies in this dataset. The item-based recommender outperformed the global mean baseline, reducing RMSE from 1.175105 to 1.005450.

These results demonstrate how customer behaviour, unusual order patterns and historical restaurant preferences can support customer intelligence and operational decision-making in the synthetic Zomato Order Intelligence Platform.
