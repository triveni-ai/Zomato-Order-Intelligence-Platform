
import pandas as pd

# Step 1: Load the training dataset
orders = pd.read_csv("data/train_imputed.csv")

print("Original dataset shape:", orders.shape)

# Step 2: Select input features (X)
features = [
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

X = orders[features]

# Step 3: Select target variable (y)
y = orders["delivery_time_min"]

# Step 4: Display the prepared data
print("\nFeature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

print("\nSelected features:")
print(X.head())

print("\nTarget values:")
print(y.head())

# Step 5: Check missing values
print("\nMissing values in features:")
print(X.isnull().sum())

print("\nMissing values in target:")
print(y.isnull().sum())

# Step 6: Save prepared datasets
X.to_csv("data/partB_eta_features.csv", index=False)
y.to_csv("data/partB_eta_target.csv", index=False)

print("\nETA features and target saved successfully!")
