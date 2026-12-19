
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score


# --------------------------------------------------
# 1. LOAD CLEANED TRAIN AND TEST DATA
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

orders = pd.concat([train, test], ignore_index=True)

print("Combined cleaned orders:", orders.shape)

# Each order should appear only once.
assert orders["order_id"].is_unique


# --------------------------------------------------
# 2. LOAD ANOMALY GROUND TRUTH
# --------------------------------------------------

truth = pd.read_csv("data/anomaly_truth.csv")

true_anomaly_ids = set(truth["order_id"])

y_true = orders["order_id"].isin(true_anomaly_ids).astype(int)

print("Actual anomalous orders:", int(y_true.sum()))


# --------------------------------------------------
# 3. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_method(method_name, predictions):

    predictions = np.asarray(predictions).astype(int)

    flagged_count = int(predictions.sum())

    tp = int(((predictions == 1) & (y_true.to_numpy() == 1)).sum())

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    return {
        "Method": method_name,
        "Flagged_Count": flagged_count,
        "True_Positives": tp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# --------------------------------------------------
# 4. Z-SCORE METHOD
# --------------------------------------------------

values = orders["order_value_inr"].astype(float)

mean_value = values.mean()
std_value = values.std()

z_scores = (values - mean_value) / std_value

z_predictions = (z_scores.abs() > 3).astype(int)

z_result = evaluate_method(
    "Z-score (|z| > 3)",
    z_predictions
)


# --------------------------------------------------
# 5. IQR METHOD
# --------------------------------------------------

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)

iqr = q3 - q1

lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

iqr_predictions = (
    (values < lower_fence) |
    (values > upper_fence)
).astype(int)

iqr_result = evaluate_method(
    "IQR (1.5 x IQR)",
    iqr_predictions
)


# --------------------------------------------------
# 6. ISOLATION FOREST
# --------------------------------------------------

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

imputer = SimpleImputer(strategy="median")

X = imputer.fit_transform(orders[ANOMALY_FEATURES])

isolation_model = IsolationForest(
    contamination=0.01,
    random_state=42
)

isolation_predictions = isolation_model.fit_predict(X)

# Isolation Forest returns:
# -1 = anomaly
#  1 = normal

isolation_predictions = (isolation_predictions == -1).astype(int)

if_result = evaluate_method(
    "Isolation Forest (0.01)",
    isolation_predictions
)


# --------------------------------------------------
# 7. COMPARE ALL THREE METHODS
# --------------------------------------------------

comparison = pd.DataFrame([
    z_result,
    iqr_result,
    if_result
])

print("\n======================================")
print("ANOMALY DETECTION COMPARISON")
print("======================================")

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "reports/partC_anomaly_comparison.csv",
    index=False
)


# --------------------------------------------------
# 8. ISOLATION FOREST CONTAMINATION SENSITIVITY
# --------------------------------------------------

sensitivity_results = []

for contamination in [0.005, 0.01, 0.02]:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(X)

    predictions = (predictions == -1).astype(int)

    result = evaluate_method(
        f"Isolation Forest ({contamination})",
        predictions
    )

    result["Contamination"] = contamination

    sensitivity_results.append(result)


sensitivity = pd.DataFrame(sensitivity_results)

print("\n======================================")
print("ISOLATION FOREST SENSITIVITY")
print("======================================")

print(sensitivity.round(4).to_string(index=False))

sensitivity.to_csv(
    "reports/partC_anomaly_sensitivity.csv",
    index=False
)


# --------------------------------------------------
# 9. ORDER VALUE SKEWNESS
# --------------------------------------------------

order_value_skewness = values.skew()

print("\n======================================")
print("ORDER VALUE DISTRIBUTION")
print("======================================")

print("Mean:", round(mean_value, 2))
print("Median:", round(values.median(), 2))
print("Standard deviation:", round(std_value, 2))
print("Order value skewness:", round(order_value_skewness, 4))

print("\nAll anomaly detection reports saved successfully!")
