
import pandas as pd

from src.preprocessing import create_preprocessor


# Step 1: Load training data
orders = pd.read_csv("data/train_imputed.csv")

# Step 2: Select features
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

# Step 3: Create preprocessing pipeline
preprocessor = create_preprocessor()

# Step 4: Fit and transform training data
X_processed = preprocessor.fit_transform(X)

# Step 5: Display results
print("Original feature shape:", X.shape)
print("Processed feature shape:", X_processed.shape)

print("\nFirst 5 processed rows:")
print(X_processed[:5])

print("\nPreprocessing pipeline tested successfully!")
