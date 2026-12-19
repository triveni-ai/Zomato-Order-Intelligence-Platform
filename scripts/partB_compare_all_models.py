
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

from src.features import build_features
from src.preprocessing import create_preprocessor


# 1. LOAD TRAINING DATA
train = pd.read_csv("data/train_imputed.csv")

# Restaurant frequencies calculated only from training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Separate input features and target
X = train.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)
y = train["cancelled"]

print("Training data shape:", X.shape)
print("\nCancellation counts:")
print(y.value_counts())

negative_count = (y == 0).sum()
positive_count = (y == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nScale positive weight:", scale_pos_weight)


# 2. SHARED FEATURE ENGINEERING STEP
feature_engineering = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)


# 3. DEFINE FIVE MODELS

models = {

    "Default Logistic Regression": Pipeline([
        ("feature_engineering", feature_engineering),
        ("preprocessor", create_preprocessor(model_type="linear")),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Balanced Logistic Regression": Pipeline([
        ("feature_engineering", feature_engineering),
        ("preprocessor", create_preprocessor(model_type="linear")),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Logistic Regression with SMOTE": ImbPipeline([
        ("feature_engineering", feature_engineering),
        ("preprocessor", create_preprocessor(model_type="linear")),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": Pipeline([
        ("feature_engineering", feature_engineering),
        ("preprocessor", create_preprocessor(model_type="tree")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("feature_engineering", feature_engineering),
        ("preprocessor", create_preprocessor(model_type="tree")),
        ("model", XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        ))
    ])
}


# 4. STRATIFIED 5-FOLD CROSS VALIDATION

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}


# 5. TRAIN AND EVALUATE EACH MODEL

results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    results.append({
        "Model": model_name,
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "PR AUC": scores["test_pr_auc"].mean(),
        "PR AUC Std": scores["test_pr_auc"].std(ddof=1),
        "ROC AUC": scores["test_roc_auc"].mean()
    })

    print("Mean PR AUC:", round(
        scores["test_pr_auc"].mean(), 4
    ))

    print("PR AUC Standard Deviation:", round(
        scores["test_pr_auc"].std(ddof=1), 4
    ))


# 6. DISPLAY FINAL COMPARISON

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR AUC",
    ascending=False
)

print("\n\nFINAL FIVE-MODEL COMPARISON")
print("=" * 90)

print(results_df.to_string(index=False))


# 7. SAVE RESULTS

results_df.to_csv(
    "reports/partB_all_models_comparison.csv",
    index=False
)

print("\nComparison report saved successfully!")
