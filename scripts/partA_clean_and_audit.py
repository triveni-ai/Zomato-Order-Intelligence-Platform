
from src.cleaning import (
    load_orders,
    inspect_orders,
    remove_duplicate_orders,
    correct_data_types,
    standardise_text,
    remove_impossible_values,
    split_orders,
    detect_outliers,
    impute_missing_values
)

DATA_PATH = "data/orders.csv"

# Step 1: Load raw dataset
orders = load_orders(DATA_PATH)

# Step 2: Inspect raw dataset
inspect_orders(orders)

# Step 3: Remove duplicate rows
orders = remove_duplicate_orders(orders)

# Step 4: Correct data types
orders = correct_data_types(orders)

# Step 5: Standardise text values
orders = standardise_text(orders)

# Step 6: Remove impossible values
orders = remove_impossible_values(orders)

# Step 7: Validate cleaned dataset
print("\n--- Dataset Validation ---")

assert orders["order_id"].is_unique
assert (orders["items"] > 0).all()
assert (orders["distance_km"].dropna() >= 0).all()

print("All validation checks passed!")
print("Validated rows:", len(orders))
print("Validated columns:", len(orders.columns))

# Step 8: Split into training and testing datasets
train_orders, test_orders = split_orders(orders)

# Save original train and test datasets
train_orders.to_csv("data/train.csv", index=False)
test_orders.to_csv("data/test.csv", index=False)

print("\nOriginal train and test files saved successfully!")

# Step 9: Detect outliers
outlier_report = detect_outliers(
    train_orders,
    test_orders
)

outlier_report.to_csv(
    "reports/partA_outlier_report.csv",
    index=False
)

print("\nOutlier report saved successfully!")

# Step 10: Impute missing values
train_imputed, test_imputed = impute_missing_values(
    train_orders,
    test_orders
)

# Save imputed datasets
train_imputed.to_csv(
    "data/train_imputed.csv",
    index=False
)

test_imputed.to_csv(
    "data/test_imputed.csv",
    index=False
)

print("\nImputed datasets saved successfully!")

# Final validation: no missing values in the imputed columns
columns_to_check = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

assert train_imputed[columns_to_check].isnull().sum().sum() == 0
assert test_imputed[columns_to_check].isnull().sum().sum() == 0

print("\nAll imputation checks passed!")
print("Training rows:", len(train_imputed))
print("Testing rows:", len(test_imputed))
