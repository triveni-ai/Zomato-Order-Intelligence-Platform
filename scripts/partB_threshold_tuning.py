
import json
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

from src.features import build_features
from src.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. Load training and test data
# --------------------------------------------------

train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

print("Training shape:", train.shape)
print("Test shape:", test.shape)


# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

excluded_columns = [
    "delivery_time_min",
    "cancelled",
    "refund_issued",
]

X_train = train.drop(columns=excluded_columns)
y_train = train["cancelled"]

X_test = test.drop(columns=excluded_columns)
y_test = test["cancelled"]

print("\nCancellation distribution:")
print(y_train.value_counts())


# --------------------------------------------------
# 3. Learn restaurant frequencies from training data
# --------------------------------------------------

freq_counts = X_train["restaurant_id"].value_counts().to_dict()


# --------------------------------------------------
# 4. Create updated classification pipeline
# --------------------------------------------------

pipeline = Pipeline(
    steps=[
        (
            "feature_engineering",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
            ),
        ),
        ("preprocessing", create_preprocessor(model_type="linear")),
        (
            "model",
            LogisticRegression(max_iter=1000),
        ),
    ]
)


# --------------------------------------------------
# 5. Generate out-of-fold training probabilities
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

oof_probabilities = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
)[:, 1]

print("\nOut-of-fold predictions generated!")
print("Number of predictions:", len(oof_probabilities))


# --------------------------------------------------
# 6. Find the threshold with minimum business cost
# --------------------------------------------------

FN_COST = 120
FP_COST = 15

thresholds = np.arange(0.05, 0.951, 0.01)

results = []

for threshold in thresholds:

    predictions = (oof_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        predictions,
        labels=[0, 1],
    ).ravel()

    total_cost = (fn * FN_COST) + (fp * FP_COST)

    results.append(
        {
            "threshold": round(float(threshold), 2),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "total_cost_inr": int(total_cost),
            "cost_per_1000_orders": total_cost / len(y_train) * 1000,
        }
    )

results_df = pd.DataFrame(results)

best_row = results_df.loc[
    results_df["total_cost_inr"].idxmin()
]

best_threshold = float(best_row["threshold"])

print("\n--- Best Threshold ---")
print(best_row)


# --------------------------------------------------
# 7. Save threshold results
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

results_df.to_csv(
    "reports/partB_threshold_cost_comparison.csv",
    index=False,
)

threshold_data = {
    "threshold": best_threshold,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
    "selection_method": "5-fold out-of-fold training predictions",
    "threshold_range": "0.05 to 0.95 in steps of 0.01",
}

with open("models/cancel_threshold.json", "w") as file:
    json.dump(threshold_data, file, indent=4)


# --------------------------------------------------
# 8. Fit final model on all training data
# --------------------------------------------------

pipeline.fit(X_train, y_train)

test_probabilities = pipeline.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# --------------------------------------------------
# 9. Evaluate once on the untouched test data
# --------------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
).ravel()

print("\n--- Final Test Evaluation ---")

print("Selected threshold:", best_threshold)

print(
    "PR AUC:",
    round(average_precision_score(y_test, test_probabilities), 4),
)

print(
    "Precision:",
    round(precision_score(y_test, test_predictions, zero_division=0), 4),
)

print(
    "Recall:",
    round(recall_score(y_test, test_predictions, zero_division=0), 4),
)

print(
    "F1 Score:",
    round(f1_score(y_test, test_predictions, zero_division=0), 4),
)

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

test_cost = (fn * FN_COST) + (fp * FP_COST)

print("\nTotal test business cost: INR", test_cost)

print(
    "Cost per 1000 test orders:",
    round(test_cost / len(y_test) * 1000, 2),
)

print("\nThreshold tuning completed successfully!")
