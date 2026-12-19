# Part B — Cancellation Risk Modelling

## 1. Objective

The objective is to predict whether a food delivery order will be cancelled.

This is a binary classification problem:

- `0` = Order is not cancelled
- `1` = Order is cancelled

The business goal is to identify potentially cancelled orders early so that appropriate intervention can be taken.

For this project, the intended prediction point is when the customer places the order. Therefore, the model should use information available at or before that time.

## 2. Dataset and Class Imbalance

The training dataset contains 9,568 orders.

Cancellation distribution:

| Class | Number of orders |
|---|---:|
| Not cancelled (0) | 8,942 |
| Cancelled (1) | 626 |
| Total | 9,568 |

Cancellation rate is approximately 6.54%.

The dataset is imbalanced because non-cancelled orders are much more common than cancelled orders.

Therefore, accuracy alone is not sufficient for evaluating the model.

Precision, recall, F1-score and Precision-Recall AUC (PR AUC) are also considered.

## 3. Feature Engineering

Feature engineering was implemented in `src/features.py`.

The following features were created:

- Restaurant information: cuisine, rating, average preparation time and price tier.
- Hour of order.
- Peak-hour indicator (19:00–21:00).
- Cyclic hour features using sine and cosine.
- Restaurant order frequency.
- Distance × rain interaction.
- Distance bands.

Restaurant frequency counts were calculated from the training dataset.

Unknown restaurant IDs receive a frequency value of zero.

### Feature availability audit

The synthetic data generator was inspected to understand how preparation time and rider load are created.

- `prep_time_min` is generated using the restaurant's average preparation time plus random variation.
- `rider_load` is generated using a Poisson distribution.

Their availability at the time of order placement cannot be guaranteed.

Therefore, both `prep_time_min` and `rider_load` were removed from the numerical preprocessing feature list.

The restaurant-level `avg_prep_min` feature was retained because it represents the restaurant's average preparation time rather than the individual order's actual preparation time.

## 4. Data Leakage Prevention

The target variable `cancelled` was excluded from the input features.

The following columns were also excluded:

- `refund_issued`
- `delivery_time_min`

Additionally, the following features were excluded from model preprocessing because they may not be available when an order is placed:

- `prep_time_min`
- `rider_load`

The test dataset was kept separate during model training and threshold selection.

Restaurant frequency counts were obtained from the training dataset.

The final decision threshold was selected using out-of-fold predictions from the training data, not the test data.

## 5. Updated Model Comparison

Five classification approaches were compared using 5-fold stratified cross-validation.

The updated comparison was performed after excluding `prep_time_min` and `rider_load` from preprocessing.

| Model | Precision | Recall | F1 Score | Mean PR AUC | PR AUC Std | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.3946 | 0.0224 | 0.0421 | 0.2150 | 0.0156 | 0.7523 |
| Balanced Logistic Regression | 0.1409 | 0.6501 | 0.2315 | 0.2093 | 0.0168 | 0.7519 |
| Logistic Regression + SMOTE | 0.1416 | 0.6533 | 0.2326 | 0.2044 | 0.0128 | 0.7484 |
| XGBoost | 0.1648 | 0.4536 | 0.2416 | 0.1897 | 0.0101 | 0.7174 |
| Random Forest | 0.3056 | 0.0782 | 0.1245 | 0.1866 | 0.0220 | 0.7296 |

Default Logistic Regression achieved the highest mean PR AUC of 0.2150.

Balanced Logistic Regression achieved substantially higher recall, identifying more cancellation cases, but had slightly lower PR AUC.

The difference between default and balanced Logistic Regression was relatively small compared with their cross-validation variation.

Default Logistic Regression was selected for the final pipeline, with a business-cost-based decision threshold.

## 6. Decision Tree Analysis

Decision tree analysis was previously performed to understand overfitting.

The earlier experiment showed that an unlimited decision tree could memorise training data, while pruning improved generalisation.

However, those earlier results were obtained before the feature-availability update.

Therefore, the decision tree comparison must be rerun using the updated feature set before its results are included as final evidence.

Manual Gini impurity calculation was previously verified against scikit-learn, and both calculations matched.

## 7. Updated Cost-Based Threshold Tuning

Business costs were defined as:

- False Negative (missed cancellation): ₹120
- False Positive (unnecessarily flagged order): ₹15

The threshold was selected using 5-fold out-of-fold predictions on the training dataset.

### Selected threshold

**0.10**

Training out-of-fold results:

| Metric | Result |
|---|---:|
| True Negatives | 7,549 |
| False Positives | 1,393 |
| False Negatives | 311 |
| True Positives | 315 |
| Total estimated cost | ₹58,215 |
| Cost per 1,000 orders | ₹6,084.34 |

The selected threshold minimises the estimated business cost among the tested thresholds from 0.05 to 0.95, in increments of 0.01.

A threshold of 0.10 means that an order is flagged as a potential cancellation when its predicted cancellation probability is at least 10%.

The lower threshold increases the number of orders identified as cancellation risks, while also increasing false positives.

The selected threshold is stored in:

`models/cancel_threshold.json`

## 8. SHAP Explainability
## 8. SHAP Explainability

### Method

SHAP (SHapley Additive exPlanations) was used to explain an XGBoost cancellation-classification model trained using the updated prediction-time feature set.

The model uses 38 processed features. The order-level `prep_time_min` and `rider_load` features were excluded to avoid relying on information that may not be available at order placement.

SHAP additivity was verified:

- Maximum difference between the model's raw prediction and reconstructed SHAP prediction: `0.000002861`
- Required tolerance: `0.0001`
- Result: Passed.

**Note:** This SHAP analysis explains the XGBoost explanation model, not the saved Logistic Regression cancellation pipeline.

### Top five important features

| Feature | Mean absolute SHAP |
|---|---:|
| Distance | 0.485364 |
| Order value | 0.463554 |
| COD payment | 0.399812 |
| Promotion used | 0.257013 |
| Heavy rain | 0.152841 |

Distance and order value had the highest average influence on the XGBoost model's cancellation predictions.

Mean absolute SHAP measures the magnitude of influence, not its direction.

### Individual order explanations

**Lowest-risk order**

- Order ID: `108722`
- Cancellation probability: `0.0041` (0.41%)
- Base raw model score: `-0.0008`
- Top contributions:
  - Distance: `-2.8942`
  - Order value: `-1.2081`
  - Restaurant order frequency: `-0.3733`

**Median-risk order**

- Order ID: `109101`
- Cancellation probability: `0.2506` (25.06%)
- Base raw model score: `-0.0008`
- Top contributions:
  - Order value: `-0.4190`
  - COD payment: `-0.2599`
  - Restaurant order frequency: `-0.2475`

**Highest-risk order**

- Order ID: `105509`
- Cancellation probability: `0.9463` (94.63%)
- Base raw model score: `-0.0008`
- Top contributions:
  - Order value: `+1.3373`
  - Heavy rain: `+1.1283`
  - Promotion used: `+0.2642`

Positive SHAP contributions increase the raw cancellation score, while negative contributions decrease it.

### Saved outputs

- `reports/partB_shap_top_features.csv`
- `reports/partB_shap_order_explanations.csv`

### Conclusion

SHAP provides both global feature importance and individual order-level explanations. The results help interpret how the XGBoost model produces cancellation-risk predictions. These are model-based associations and should not be interpreted as proof of causation.


## 9. Updated Final Test Evaluation

The final Logistic Regression pipeline was trained using the training dataset and evaluated on 2,392 unseen test orders.

The selected decision threshold was 0.10.

### Final metrics

| Metric | Result |
|---|---:|
| PR AUC | 0.2109 |
| Precision | 0.1825 |
| Recall | 0.4904 |
| F1 Score | 0.2660 |
| Accuracy | 0.8223 |
| Selected threshold | 0.10 |

### Confusion matrix

```text
                 Predicted
                 No    Yes
Actual No       1890   345
Actual Yes        80    77
```

Interpretation:

- 1,890 non-cancelled orders were correctly identified.
- 345 non-cancelled orders were incorrectly flagged.
- 80 cancelled orders were missed.
- 77 cancelled orders were correctly identified.

The model detected 77 out of 157 actual cancellations.

The model favours identifying more cancellation cases rather than maintaining very high precision, based on the specified business costs.

The total test business cost was ₹14,775.

Cost per 1,000 test orders was ₹6,176.84.

## 10. Saved Artifacts

The following artifacts were generated:

- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`
- `reports/partB_all_models_comparison.csv`
- `reports/partB_threshold_cost_comparison.csv`
- `reports/partB_shap_top_features.csv`
- `reports/partB_shap_order_explanations.csv`

The saved pipeline includes:

1. Feature engineering using `FunctionTransformer`.
2. Preprocessing using `ColumnTransformer`.
3. Logistic Regression classification.

The updated pipeline was successfully saved and loaded.

Verification was performed using the test dataset.

The verification output confirmed:

- Pipeline loaded successfully.
- Selected threshold was 0.10.
- PR AUC was 0.2109.
- Precision was 0.1825.
- Recall was 0.4904.
- Confusion matrix matched the threshold-tuning results.

All verification checks passed.

## 11. Dummy Baseline Evaluation

A `DummyClassifier` using the most frequent class was used as a baseline.

The training dataset contains approximately:

- 93.46% non-cancelled orders.
- 6.54% cancelled orders.

The dummy classifier predicts every test order as non-cancelled.

### Baseline results

| Metric | Dummy Baseline |
|---|---:|
| Accuracy | 0.9344 |
| Precision | 0.0000 |
| Recall | 0.0000 |
| PR AUC | 0.0656 |

Confusion matrix:

```text
[[2235    0]
 [ 157    0]]
```

### Comparison with updated Logistic Regression

| Metric | Dummy Baseline | Updated Logistic Regression |
|---|---:|---:|
| Accuracy | 0.9344 | 0.8223 |
| Precision | 0.0000 | 0.1825 |
| Recall | 0.0000 | 0.4904 |
| PR AUC | 0.0656 | 0.2109 |

The updated Logistic Regression model achieves approximately 3.21 times the PR AUC of the dummy baseline.

The dummy classifier achieves higher accuracy because it predicts every order as non-cancelled.

However, it fails to identify any cancelled orders.

The updated Logistic Regression model detects 77 of the 157 actual cancellations at the selected threshold of 0.10.

The dummy baseline's total business cost is ₹18,840 because it misses all 157 cancellations.

The updated Logistic Regression model's test business cost is ₹14,775.

This represents an approximately 21.6% reduction in test business cost compared with the dummy baseline.

This demonstrates why accuracy alone is not an appropriate measure for an imbalanced cancellation classification problem.

## 12. Conclusion

A cancellation-risk classification pipeline was developed using Logistic Regression.

The model comparison, feature-availability audit, cost-based threshold tuning and baseline evaluation provide a basis for understanding its predictive behaviour.

Default Logistic Regression achieved the highest mean PR AUC among the five models compared using the updated feature set.

The final threshold of 0.10 was selected using 5-fold out-of-fold predictions on the training dataset.

On the untouched test dataset, the model achieved:

- PR AUC: 0.2109
- Precision: 0.1825
- Recall: 0.4904
- F1 Score: 0.2660
- Business cost: ₹14,775

The updated model also achieved approximately 21.6% lower test business cost than the majority-class dummy baseline.

Further improvements should focus on reducing false positives, improving cancellation detection, completing updated SHAP explainability and rerunning decision tree analysis using the updated feature set.


## 13. PyTorch Neural Network Challenger

A feed-forward neural network was implemented using PyTorch to evaluate whether a neural model could improve cancellation-risk prediction.

### Model architecture
- Input layer: 32 features
- Hidden layer 1: 64 neurons, ReLU activation
- Dropout: 0.25
- Hidden layer 2: 32 neurons, ReLU activation
- Dropout: 0.15
- Output layer: 1 neuron
- Loss: Binary Cross-Entropy with Logits and positive-class weighting
- Optimizer: Adam
- Early stopping based on validation loss

### Data preparation
- Full training data: 9,568 rows
- Model-fitting subset: 7,654 rows
- Validation subset: 1,914 rows
- Test data: 2,392 rows
- Preprocessing was fitted only on the model-fitting subset to prevent validation and test leakage.
- `prep_time_min` and `rider_load` were excluded from the model features.

### Validation threshold selection
The threshold was selected using validation data to minimise the specified business cost.

- Selected threshold: 0.64
- True negatives: 1,563
- False positives: 226
- False negatives: 70
- True positives: 55
- Validation cost: ₹11,790

### Final test results

| Metric | Result |
|---|---:|
| Threshold | 0.64 |
| Accuracy | 84.66% |
| Precision | 18.56% |
| Recall | 39.49% |
| F1-score | 0.2525 |
| PR AUC | 0.1956 |
| False negatives | 95 |
| False positives | 272 |
| Total test cost | ₹15,480 |
| Cost per 1,000 orders | ₹6,471.57 |

### Comparison with Logistic Regression

| Metric | Logistic Regression | PyTorch |
|---|---:|---:|
| PR AUC | 0.2109 | 0.1956 |
| Recall | 49.04% | 39.49% |
| F1-score | 0.2660 | 0.2525 |
| Test cost | ₹14,775 | ₹15,480 |

### Conclusion

The PyTorch neural network successfully learned cancellation-risk patterns, but it did not outperform Logistic Regression on the final test metrics.

Logistic Regression remains the preferred cancellation model because it achieved higher PR AUC and recall, a higher F1-score, and lower business cost.

The neural network is retained as a challenger model for comparison.

### Saved artifacts
- `models/cancel_neural_network.pth`
- `models/cancel_neural_network_preprocessor.joblib`
- `models/cancel_neural_network_metadata.json`
- `reports/partB_neural_network_thresholds.csv`
- `reports/partB_neural_network_predictions.csv`