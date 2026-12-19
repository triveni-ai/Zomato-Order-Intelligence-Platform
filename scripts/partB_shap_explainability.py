
import numpy as np
import pandas as pd
import shap

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.preprocessing import FunctionTransformer
from src.features import build_features
from src.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

TARGET = "cancelled"

DROP_COLUMNS = [
    "cancelled",
    "refund_issued",
    "delivery_time_min"
]

X_train = train.drop(columns=DROP_COLUMNS)
y_train = train[TARGET]

X_test = test.drop(columns=DROP_COLUMNS)
y_test = test[TARGET]

# Learn restaurant frequency from training data only
freq_counts = X_train["restaurant_id"].value_counts().to_dict()

print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)


# --------------------------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------------------------

feature_engineering = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

X_train_engineered = feature_engineering.transform(X_train)
X_test_engineered = feature_engineering.transform(X_test)

print("\nEngineered training shape:", X_train_engineered.shape)
print("Engineered test shape:", X_test_engineered.shape)


# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

# Use the project's latest tree preprocessing configuration
preprocessor = create_preprocessor(model_type="tree")

X_train_processed = preprocessor.fit_transform(
    X_train_engineered
)

X_test_processed = preprocessor.transform(
    X_test_engineered
)

feature_names = preprocessor.get_feature_names_out()

X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# Confirm unavailable order-level features are excluded
forbidden_features = ["prep_time_min", "rider_load"]

for feature in forbidden_features:
    assert not any(
        feature in str(name) for name in feature_names
    ), f"{feature} must not be used by the cancellation model!"

print("\nFeature availability check passed.")
print("Processed training shape:", X_train_processed.shape)
print("Processed test shape:", X_test_processed.shape)


# --------------------------------------------------
# 4. TRAIN XGBOOST EXPLANATION MODEL
# --------------------------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nScale positive weight:", scale_pos_weight)

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

model.fit(X_train_processed, y_train)

print("\nXGBoost explanation model trained successfully!")


# --------------------------------------------------
# 5. CALCULATE SHAP VALUES
# --------------------------------------------------

explainer = shap.TreeExplainer(
    model,
    model_output="raw"
)

shap_values = explainer.shap_values(
    X_test_processed
)

# Handle possible SHAP output formats
if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

base_value = float(
    np.asarray(explainer.expected_value).reshape(-1)[0]
)

print("\nSHAP values calculated successfully!")


# --------------------------------------------------
# 6. VERIFY SHAP ADDITIVITY
# --------------------------------------------------

raw_predictions = model.predict(
    X_test_processed,
    output_margin=True
)

reconstructed_predictions = (
    base_value + shap_values.sum(axis=1)
)

max_difference = np.max(
    np.abs(raw_predictions - reconstructed_predictions)
)

print("\n--- SHAP ADDITIVITY CHECK ---")
print("Maximum difference:", max_difference)

assert max_difference < 1e-4

print("SHAP additivity verification passed!")


# --------------------------------------------------
# 7. TOP FIVE IMPORTANT FEATURES
# --------------------------------------------------

mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": mean_abs_shap
})

importance_df = importance_df.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
)

print("\n--- TOP FIVE IMPORTANT FEATURES ---")
print(importance_df.head(5).to_string(index=False))

Path("reports").mkdir(exist_ok=True)

importance_df.head(5).to_csv(
    "reports/partB_shap_top_features.csv",
    index=False
)


# --------------------------------------------------
# 8. FIND LOWEST, MEDIAN AND HIGHEST RISK ORDERS
# --------------------------------------------------

probabilities = model.predict_proba(
    X_test_processed
)[:, 1]

sorted_indices = np.argsort(probabilities)

selected_indices = {
    "Lowest risk": sorted_indices[0],
    "Median risk": sorted_indices[len(sorted_indices) // 2],
    "Highest risk": sorted_indices[-1]
}

explanation_rows = []

print("\n--- INDIVIDUAL ORDER EXPLANATIONS ---")

for risk_name, index in selected_indices.items():

    order_id = test.iloc[index]["order_id"]
    probability = probabilities[index]

    contributions = shap_values[index]

    top_indices = np.argsort(
        np.abs(contributions)
    )[::-1][:3]

    print("\n" + "=" * 60)
    print(risk_name)
    print("Order ID:", order_id)
    print("Cancellation probability:", round(probability, 4))
    print("Base value (raw model score):", round(base_value, 4))

    print("\nTop three feature contributions:")

    for feature_index in top_indices:

        feature_name = feature_names[feature_index]
        contribution = contributions[feature_index]

        feature_value = X_test_processed.iloc[
            index, feature_index
        ]

        print(
            feature_name,
            "| Value:", round(float(feature_value), 4),
            "| SHAP contribution:", round(float(contribution), 4)
        )

        explanation_rows.append({
            "Risk Group": risk_name,
            "Order ID": order_id,
            "Cancellation Probability": probability,
            "Base Value": base_value,
            "Feature": feature_name,
            "Feature Value": feature_value,
            "SHAP Contribution": contribution
        })


# --------------------------------------------------
# 9. SAVE EXPLANATIONS
# --------------------------------------------------

explanation_df = pd.DataFrame(explanation_rows)

explanation_df.to_csv(
    "reports/partB_shap_order_explanations.csv",
    index=False
)

print("\nSHAP reports saved successfully!")
print("1. reports/partB_shap_top_features.csv")
print("2. reports/partB_shap_order_explanations.csv")
