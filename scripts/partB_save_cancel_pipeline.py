
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression

from src.features import build_features
from src.preprocessing import create_preprocessor


# 1. Load training data
train = pd.read_csv("data/train_imputed.csv")

print("Training data shape:", train.shape)


# 2. Separate features and target
X_train = train.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)

y_train = train["cancelled"]


# 3. Calculate restaurant frequencies using training data
freq_counts = X_train["restaurant_id"].value_counts().to_dict()


# 4. Create the complete pipeline
cancel_pipeline = Pipeline(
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
            "preprocessing",
            create_preprocessor(model_type="linear")
        ),
        (
            "model",
            LogisticRegression(max_iter=1000)
        )
    ]
)


# 5. Train the pipeline
print("\nTraining final cancellation pipeline...")

cancel_pipeline.fit(X_train, y_train)

print("Pipeline training completed!")


# 6. Save the trained pipeline
Path("models").mkdir(exist_ok=True)

model_path = "models/cancel_pipeline.joblib"

joblib.dump(cancel_pipeline, model_path)

print("\nFinal pipeline saved successfully!")
print("Saved location:", model_path)


# 7. Load it again to verify
loaded_pipeline = joblib.load(model_path)

print("Saved pipeline loaded successfully!")

print("\nPipeline steps:")
print(loaded_pipeline.named_steps.keys())
