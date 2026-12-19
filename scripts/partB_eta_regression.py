
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import build_features
from src.preprocessing import create_preprocessor


# Step 1: Load training data
orders = pd.read_csv("data/train_imputed.csv")

# Step 2: Calculate restaurant frequencies from training data only
freq_counts = orders["restaurant_id"].value_counts().to_dict()

# Step 3: Separate input data and target
X = orders.drop(columns=["delivery_time_min", "cancelled", "refund_issued"])
y = orders["delivery_time_min"]

# Step 4: Create pipeline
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

# Step 5: Train the model
model.fit(X, y)

print("Linear Regression model trained successfully!")

# Step 6: Predict on training data (diagnostic only)
y_pred = model.predict(X)

# Step 7: Evaluate training performance
mae = mean_absolute_error(y, y_pred)
rmse = mean_squared_error(y, y_pred) ** 0.5
r2 = r2_score(y, y_pred)

print("\n--- Training Performance (Diagnostic) ---")
print(f"MAE: {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R2 Score: {r2:.4f}")

print("\nETA regression training completed!")
