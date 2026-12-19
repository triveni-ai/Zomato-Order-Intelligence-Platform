
import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression

from src.features import build_features
from src.preprocessing import create_preprocessor


def main():
    print("=" * 65)
    print("PART E — SAVE ETA PIPELINE")
    print("=" * 65)

    # 1. Load training data
    orders = pd.read_csv("data/train_imputed.csv")

    # 2. Calculate restaurant frequencies using training data only
    freq_counts = orders["restaurant_id"].value_counts().to_dict()

    # 3. Separate input features and target
    X = orders.drop(
        columns=["delivery_time_min", "cancelled", "refund_issued"]
    )
    y = orders["delivery_time_min"]

    # 4. Build the complete ETA pipeline
    eta_pipeline = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False
                )
            ),
            (
                "preprocessor",
                create_preprocessor(model_type="linear")
            ),
            ("regressor", LinearRegression())
        ]
    )

    # 5. Train the pipeline
    eta_pipeline.fit(X, y)

    # 6. Save the pipeline
    Path("models").mkdir(exist_ok=True)

    output_path = "models/eta_pipeline.joblib"
    joblib.dump(eta_pipeline, output_path)

    # 7. Verify that the saved pipeline can be loaded
    loaded_pipeline = joblib.load(output_path)

    predictions = loaded_pipeline.predict(X.head(5))

    print("\nETA pipeline trained and saved successfully!")
    print(f"Saved file: {output_path}")
    print(f"Training rows: {len(X)}")
    print(f"Verification predictions: {predictions}")

    print("\nETA pipeline verification PASSED.")


if __name__ == "__main__":
    main()
