
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import build_features
from src.preprocessing import create_preprocessor


# Step 1: Load training and test datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

print("Training dataset shape:", train.shape)
print("Test dataset shape:", test.shape)


# Step 2: Calculate restaurant frequencies from training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()


# Step 3: Separate features and target
X_train = train.drop(
    columns=["delivery_time_min", "cancelled", "refund_issued"]
)
y_train = train["delivery_time_min"]

X_test = test.drop(
    columns=["delivery_time_min", "cancelled", "refund_issued"]
)
y_test = test["delivery_time_min"]


# Step 4: Create complete ML pipeline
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
        ("regressor", LinearRegression()),
    ]
)


# Step 5: Train using training data only
model.fit(X_train, y_train)

print("\nModel trained using training data!")


# Step 6: Predict on unseen test data
y_pred = model.predict(X_test)


# Step 7: Evaluate test predictions
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)


# Step 8: Display results
print("\n--- Test Performance ---")
print(f"MAE: {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R2 Score: {r2:.4f}")


# Step 9: Display sample predictions
results = pd.DataFrame({
    "Actual Delivery Time": y_test.values,
    "Predicted Delivery Time": y_pred
})

print("\n--- Sample Predictions ---")
print(results.head(10))


# Step 10: Save predictions
results.to_csv(
    "reports/partB_eta_test_predictions.csv",
    index=False
)

print("\nTest predictions saved successfully!")
