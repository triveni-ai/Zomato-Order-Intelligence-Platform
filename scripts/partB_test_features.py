
import pandas as pd

from src.features import build_features


# 1. Load training data
train = pd.read_csv("data/train_imputed.csv")

# 2. Calculate restaurant frequencies using training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

# 3. Apply feature engineering
featured_data = build_features(train, freq_counts)

# 4. Display results
print("\n--- Original Dataset Shape ---")
print(train.shape)

print("\n--- New Dataset Shape ---")
print(featured_data.shape)

print("\n--- New Engineered Features ---")
new_features = [
    "cuisine",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_frequency",
    "distance_rain_interaction",
    "distance_band",
]

print(featured_data[new_features].head())

# 5. Check missing values in new features
print("\n--- Missing Values in New Features ---")
print(featured_data[new_features].isnull().sum())

# 6. Check restaurant frequency
print("\n--- Restaurant Frequency Check ---")
print(featured_data["restaurant_order_frequency"].describe())

# 7. Final validation
assert len(featured_data) == len(train), "Row count changed!"
assert featured_data["hour"].between(0, 23).all()
assert featured_data["is_peak_hour"].isin([0, 1]).all()
assert featured_data["distance_rain_interaction"].notna().all()

print("\nAll feature engineering checks passed!")
