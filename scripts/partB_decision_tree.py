
import pandas as pd

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import average_precision_score

from src.features import build_features
from src.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. LOAD TRAIN AND TEST DATA
# --------------------------------------------------

train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

TARGET = "cancelled"

# Frequency counts learned only from training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Remove target and information unavailable after the order
DROP_COLUMNS = [
    "cancelled",
    "refund_issued",
    "delivery_time_min"
]

X_train = train.drop(columns=DROP_COLUMNS)
y_train = train[TARGET]

X_test = test.drop(columns=DROP_COLUMNS)
y_test = test[TARGET]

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


# --------------------------------------------------
# 3. MANUAL ROOT GINI IMPURITY
# --------------------------------------------------

positive = (y_train == 1).sum()
negative = (y_train == 0).sum()
total = len(y_train)

p_positive = positive / total
p_negative = negative / total

manual_gini = 1 - (p_positive ** 2) - (p_negative ** 2)

print("\n--- Manual Root Gini ---")
print("Positive samples:", positive)
print("Negative samples:", negative)
print("Total samples:", total)
print("Manual Gini:", manual_gini)


# Verify using Scikit-learn
gini_check_pipeline = Pipeline([
    ("feature_engineering", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessor", create_preprocessor(model_type="tree")),
    ("model", DecisionTreeClassifier(
        criterion="gini",
        max_depth=1,
        random_state=42
    ))
])

gini_check_pipeline.fit(X_train, y_train)

library_gini = gini_check_pipeline.named_steps[
    "model"
].tree_.impurity[0]

print("Scikit-learn Gini:", library_gini)

assert abs(manual_gini - library_gini) < 1e-10

print("Gini verification passed!")


# --------------------------------------------------
# 4. UNLIMITED DECISION TREE
# --------------------------------------------------

unlimited_tree = Pipeline([
    ("feature_engineering", feature_engineering),
    ("preprocessor", create_preprocessor(model_type="tree")),
    ("model", DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ))
])

unlimited_tree.fit(X_train, y_train)

train_prob_unlimited = unlimited_tree.predict_proba(X_train)[:, 1]
test_prob_unlimited = unlimited_tree.predict_proba(X_test)[:, 1]

train_pr_unlimited = average_precision_score(
    y_train, train_prob_unlimited
)

test_pr_unlimited = average_precision_score(
    y_test, test_prob_unlimited
)

print("\n--- Unlimited Decision Tree ---")
print("Training PR AUC:", train_pr_unlimited)
print("Test PR AUC:", test_pr_unlimited)


# --------------------------------------------------
# 5. PRUNED DECISION TREE
# --------------------------------------------------

pruned_tree = Pipeline([
    ("feature_engineering", FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )),
    ("preprocessor", create_preprocessor(model_type="tree")),
    ("model", DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=20,
        random_state=42
    ))
])

pruned_tree.fit(X_train, y_train)

train_prob_pruned = pruned_tree.predict_proba(X_train)[:, 1]
test_prob_pruned = pruned_tree.predict_proba(X_test)[:, 1]

train_pr_pruned = average_precision_score(
    y_train, train_prob_pruned
)

test_pr_pruned = average_precision_score(
    y_test, test_prob_pruned
)

print("\n--- Pruned Decision Tree ---")
print("Training PR AUC:", train_pr_pruned)
print("Test PR AUC:", test_pr_pruned)


# --------------------------------------------------
# 6. PRINT PRUNED TREE RULES
# --------------------------------------------------

fitted_preprocessor = pruned_tree.named_steps["preprocessor"]
fitted_tree = pruned_tree.named_steps["model"]

feature_names = fitted_preprocessor.get_feature_names_out()

rules = export_text(
    fitted_tree,
    feature_names=list(feature_names),
    max_depth=4
)

print("\n--- Pruned Decision Tree Rules ---")
print(rules)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame([
    {
        "Model": "Unlimited Decision Tree",
        "Training PR AUC": train_pr_unlimited,
        "Test PR AUC": test_pr_unlimited
    },
    {
        "Model": "Pruned Decision Tree",
        "Training PR AUC": train_pr_pruned,
        "Test PR AUC": test_pr_pruned
    }
])

results.to_csv(
    "reports/partB_decision_tree_comparison.csv",
    index=False
)

print("\nDecision Tree comparison saved successfully!")
