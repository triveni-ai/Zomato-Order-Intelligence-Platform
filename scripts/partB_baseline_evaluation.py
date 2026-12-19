
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix
)


# 1. Load training and test datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

y_train = train["cancelled"]
y_test = test["cancelled"]

print("Training shape:", train.shape)
print("Test shape:", test.shape)


# 2. Understand class distribution
print("\nTraining cancellation distribution:")
print(y_train.value_counts())

majority_class = y_train.value_counts().idxmax()

print("\nMajority class:", majority_class)
print(
    "Majority class percentage:",
    round((y_train == majority_class).mean() * 100, 2),
    "%"
)


# 3. Create a simple majority-class baseline
dummy_model = DummyClassifier(strategy="most_frequent")

# The dummy model learns only the majority class.
# It does not use order features.
dummy_model.fit(
    train.drop(columns=["cancelled", "refund_issued", "delivery_time_min"]),
    y_train
)


# 4. Predict on the untouched test dataset
y_pred = dummy_model.predict(
    test.drop(columns=["cancelled", "refund_issued", "delivery_time_min"])
)

y_prob = dummy_model.predict_proba(
    test.drop(columns=["cancelled", "refund_issued", "delivery_time_min"])
)[:, 1]


# 5. Calculate baseline metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
pr_auc = average_precision_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)


print("\n========== DUMMY BASELINE RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("PR AUC:", round(pr_auc, 4))

print("\nConfusion Matrix:")
print(cm)


# 6. Compare with the final cancellation pipeline
print("\n========== FINAL MODEL COMPARISON ==========")

import joblib
import json

pipeline = joblib.load("models/cancel_pipeline.joblib")

with open("models/cancel_threshold.json", "r") as file:
    threshold_data = json.load(file)

threshold = float(threshold_data["threshold"])

X_test = test.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)

model_prob = pipeline.predict_proba(X_test)[:, 1]
model_pred = (model_prob >= threshold).astype(int)

print("Final model threshold:", threshold)
print("Final model accuracy:", round(accuracy_score(y_test, model_pred), 4))
print("Final model precision:", round(precision_score(y_test, model_pred, zero_division=0), 4))
print("Final model recall:", round(recall_score(y_test, model_pred, zero_division=0), 4))
print("Final model PR AUC:", round(average_precision_score(y_test, model_prob), 4))

print("\nBaseline evaluation completed successfully!")
