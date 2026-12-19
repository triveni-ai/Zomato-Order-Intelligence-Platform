
import pandas as pd
import joblib
import json

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)


# 1. Load the saved pipeline
model_path = Path("models/cancel_pipeline.joblib")

if not model_path.exists():
    raise FileNotFoundError("Saved cancellation pipeline not found!")

pipeline = joblib.load(model_path)

print("Saved cancellation pipeline loaded successfully!")


# 2. Load the test dataset
test = pd.read_csv("data/test_imputed.csv")

X_test = test.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)

y_test = test["cancelled"]

print("\nTest data shape:", X_test.shape)


# 3. Generate cancellation probabilities
predicted_probabilities = pipeline.predict_proba(X_test)[:, 1]


# 4. Load the selected threshold
threshold_path = Path("models/cancel_threshold.json")

if not threshold_path.exists():
    raise FileNotFoundError("Saved cancellation threshold not found!")

with open(threshold_path, "r") as file:
    threshold_data = json.load(file)

print("\nSaved threshold information:")
print(threshold_data)


# Corrected: The JSON file uses the key "threshold"
if isinstance(threshold_data, dict):
    threshold = float(threshold_data["threshold"])
else:
    threshold = float(threshold_data)

print("\nSelected threshold:", threshold)


# 5. Convert probabilities into cancellation predictions
y_pred = (predicted_probabilities >= threshold).astype(int)


# 6. Evaluate predictions
pr_auc = average_precision_score(
    y_test,
    predicted_probabilities
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(y_test, y_pred)


print("\n========== SAVED PIPELINE VERIFICATION ==========")

print("PR AUC:", round(pr_auc, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))

print("\nConfusion Matrix:")
print(cm)


# 7. Verification checks
assert len(predicted_probabilities) == len(test)
assert predicted_probabilities.min() >= 0
assert predicted_probabilities.max() <= 1
assert set(y_pred).issubset({0, 1})

print("\nAll verification checks passed!")
