
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from src.features import build_features
from src.preprocessing import create_preprocessor


# Step 1: Load training and test datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")


# Step 2: Calculate restaurant frequencies using training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()


# Step 3: Separate input features and target
X_train = train.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)
y_train = train["cancelled"]

X_test = test.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)
y_test = test["cancelled"]


# Step 4: Create classification pipeline
model = Pipeline(
    steps=[
        (
            "feature_engineering",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False
            )
        ),
        ("preprocessor", create_preprocessor(model_type="linear")),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)


# Step 5: Train the model
model.fit(X_train, y_train)

print("Cancellation classification model trained!")


# Step 6: Predict cancellation probabilities
y_probability = model.predict_proba(X_test)[:, 1]

# Initial classification using the default 0.50 threshold
y_pred = (y_probability >= 0.50).astype(int)


# Step 7: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n--- Cancellation Classification Results ---")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {roc_auc:.4f}")


# Step 8: Display confusion matrix
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, zero_division=0))


# Step 9: Save predictions
results = pd.DataFrame({
    "actual_cancelled": y_test.values,
    "cancellation_probability": y_probability,
    "predicted_cancelled": y_pred,
})

results.to_csv(
    "reports/partB_cancellation_predictions.csv",
    index=False,
)

print("\nCancellation predictions saved successfully!")
