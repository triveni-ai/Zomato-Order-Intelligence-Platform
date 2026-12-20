# Zomato Order Intelligence Platform

An end-to-end machine learning and AI capstone project for food-delivery operations. The platform combines delivery-time prediction, cancellation-risk prediction, customer intelligence, support-ticket triage, policy retrieval, safety guardrails, and MLOps monitoring.

## 1. Project Overview

This project explores how data science and machine learning can support a food-delivery platform across three major operational areas:

1. **Order intelligence:** Predict delivery time and identify orders at risk of cancellation.
2. **Customer intelligence:** Segment customers, identify anomalous orders, and recommend restaurants.
3. **Customer support intelligence:** Classify support tickets, retrieve relevant help-centre policies, and apply input/output safety checks.

A FastAPI application exposes the saved machine-learning pipelines and support functionality through API endpoints.

## 2. Technology Stack

- Python
- Pandas and NumPy
- SciPy
- Scikit-learn
- XGBoost
- PyTorch
- SHAP
- ChromaDB
- FastAPI
- Uvicorn
- Joblib
- TF-IDF and BM25 retrieval
- Git and GitHub

## 3. Repository Structure

```text
Zomato-Order-Intelligence-Platform/
│
├── app/
│   └── main.py
│
├── data/
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── oos_questions.json
│   ├── anomaly_truth.csv
│   ├── customer_segments.csv
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   ├── test_imputed.csv
│   ├── partB_eta_features.csv
│   ├── partB_eta_target.csv
│   └── generate_data.py
│
├── docs/
│   └── verification_log.md
│
├── guardrails/
│   ├── input_guard.py
│   └── content_policy.md
│
├── logs/
│
├── mlops/
│   ├── drift_monitoring.py
│   ├── fairness_audit.py
│   ├── monitoring.py
│   └── privacy_audit.py
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   └── cancel_threshold.json
│
├── prompts/
│   └── judge_rubric.txt
│
├── reports/
│   ├── Part A statistical and data-quality reports
│   ├── Part B model comparison and explainability reports
│   ├── Part C customer intelligence reports
│   ├── Part D retrieval, RAG, triage and guardrail reports
│   └── Part E monitoring, fairness, privacy and model reports
│
├── scripts/
│   ├── Part A data cleaning and statistical analysis
│   ├── Part B feature engineering and model training
│   ├── Part C customer intelligence
│   ├── Part D retrieval and support evaluation
│   └── Part E model pipeline saving
│
├── src/
│   ├── cleaning.py
│   ├── features.py
│   ├── preprocessing.py
│   └── support_service.py
│
├── tests/
│   └── api_checks.py
│
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Dataset Description

The project uses order, restaurant, customer, interaction, support-ticket and help-centre data.

| File | Description |
|---|---|
| `orders.csv` | Main order dataset containing order details and delivery information |
| `restaurants.csv` | Restaurant information used during feature engineering |
| `customers.csv` | Customer information for customer intelligence |
| `interactions.csv` | Customer-restaurant interaction data for recommendations |
| `tickets.csv` | Customer support-ticket data |
| `help_center.json` | Help-centre policy documents for retrieval |
| `golden_set.json` | Reference questions and expected retrieval information |
| `oos_questions.json` | Out-of-scope questions used for refusal evaluation |
| `anomaly_truth.csv` | Reference labels for anomaly-detection evaluation |
| `customer_segments.csv` | Customer-segmentation data |
| `train.csv`, `test.csv` | Training and testing datasets |
| `train_imputed.csv`, `test_imputed.csv` | Imputed training and testing datasets |
| `partB_eta_features.csv` | ETA model feature dataset |
| `partB_eta_target.csv` | ETA prediction target |

## 5. Project Implementation

### Part A — Data Understanding, Cleaning and Statistical Analysis

Implemented:

- Data inspection and quality auditing.
- Duplicate removal.
- Data-type correction.
- Text standardisation.
- Impossible-value checks.
- Missing-value imputation.
- Outlier detection using training-data-based IQR limits.
- Stratified train-test splitting.
- Descriptive statistics and correlation analysis.
- Hypothesis testing using Welch's t-test.

**Key results:**

- Original orders: 12,400.
- Exact duplicate records removed: 400.
- Impossible records removed: 40.
- Final cleaned records: 11,960.
- Training records: 9,568.
- Testing records: 2,392.

The heavy-rain group had a higher average delivery time than the clear-weather group. Welch's test returned a p-value of approximately `2.144 × 10⁻¹¹²` at a 0.05 significance level.

This is an observed association and does not establish causation.

### Part B — Machine Learning

#### Delivery-Time Prediction

Implemented:

- Feature engineering.
- Numerical and categorical preprocessing.
- Linear Regression pipeline.
- Model evaluation using MAE, RMSE and R².
- Saved preprocessing and prediction pipeline.

**Test results:**

| Metric | Result |
|---|---:|
| MAE | 3.45 minutes |
| RMSE | 4.69 minutes |
| R² | 0.8949 |

The saved ETA pipeline is:

`models/eta_pipeline.joblib`

#### Cancellation-Risk Prediction

Implemented and compared:

- Logistic Regression.
- Class-weighted Logistic Regression.
- SMOTE-based Logistic Regression.
- Random Forest.
- XGBoost.
- A PyTorch neural-network challenger.

The prediction features exclude preparation time and rider load because these values are not assumed to be available at order placement.

The selected cancellation model uses Logistic Regression with a tuned decision threshold of `0.10`.

**Test results at the selected threshold:**

| Metric | Result |
|---|---:|
| PR AUC | 0.2109 |
| Precision | 0.1825 |
| Recall | 0.4904 |
| F1-score | 0.2660 |

The false-negative and false-positive costs were also evaluated to support threshold selection.

The saved cancellation pipeline is:

`models/cancel_pipeline.joblib`

The threshold configuration is:

`models/cancel_threshold.json`

#### Explainability

SHAP was used to examine the contribution of features to cancellation predictions.

Important features included distance, order value, payment mode, promotion usage and weather.

### Part C — Customer Intelligence

#### Customer Segmentation

K-Means clustering was evaluated for multiple cluster counts. Three customer segments were selected using the elbow method and Dunn-index comparison.

The resulting segments were interpreted as:

1. Late-night premium customers.
2. Low-frequency value customers.
3. Promotion-driven regular customers.

PCA was used to examine dimensionality reduction and cluster structure.

#### Anomaly Detection

The project compared:

- Z-score detection.
- IQR-based detection.
- Isolation Forest.

Evaluation included precision, recall and F1-score, along with sensitivity analysis.

#### Restaurant Recommendation

An item-based collaborative-filtering recommender was evaluated against a global-mean baseline.

The item-based approach achieved an RMSE of approximately `1.0055`, compared with `1.1751` for the global-mean baseline.

### Part D — Customer Support Intelligence

Implemented:

- Support-ticket triage.
- Zero-shot and few-shot prompt evaluation.
- Help-centre document indexing.
- Dense retrieval.
- BM25 retrieval.
- Hybrid retrieval.
- Retrieval evaluation.
- RAG-style policy response.
- Out-of-scope question handling.
- Input and output guardrails.
- Judge-based evaluation.
- Human-rating template.

#### Retrieval implementation choices

The project uses TF-IDF and cosine similarity for dense-style retrieval, BM25 for lexical retrieval, and ChromaDB for local vector storage.

A cross-encoder comparison uses a documented fallback rather than a separately trained cross-encoder model.

#### Support-answer implementation choices

A deterministic support-answer stub returns retrieved policy information. This is not a locally hosted or production LLM.

The implementation avoids requiring a large local language model because of the available laptop memory constraints.

#### Safety

Input guardrails check for prompt-injection patterns. Output guardrails apply privacy masking and unsafe-link handling.

The content policy documents handling for