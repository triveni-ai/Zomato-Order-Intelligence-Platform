
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from src.preprocessing import create_preprocessor


# Step 1: Load training data
train = pd.read_csv("data/train_imputed.csv")

features = [
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

X = train[features]
y = train["cancelled"]


# Step 2: Define cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


# Step 3: Define evaluation metrics
scoring = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


# Step 4: Create both models
models = {
    "Default Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
    ),

    "Balanced Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    ),
}


# Step 5: Evaluate both models
results = []

for model_name, classifier in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier),
        ]
    )

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    results.append({
        "Model": model_name,
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "ROC AUC": scores["test_roc_auc"].mean(),
        "PR AUC": scores["test_pr_auc"].mean(),
        "PR AUC Std": scores["test_pr_auc"].std(),
    })


# Step 6: Display comparison
comparison = pd.DataFrame(results)

print("\n--- Logistic Regression Comparison ---")
print(comparison.to_string(index=False))


# Step 7: Save comparison report
comparison.to_csv(
    "reports/partB_logistic_comparison.csv",
    index=False,
)

print("\nComparison report saved successfully!")
