
import pandas as pd
import numpy as np


# Step 1: Load the imputed training dataset
orders = pd.read_csv("data/train_imputed.csv")

print("\n--- Dataset Loaded ---")
print("Shape:", orders.shape)


# Step 2: Group Analysis

print("\n--- Average Delivery Time by City ---")

city_analysis = orders.groupby("city").agg(
    total_orders=("order_id", "count"),
    average_delivery_time=("delivery_time_min", "mean"),
    average_order_value=("order_value_inr", "mean"),
    cancellation_rate=("cancelled", "mean")
)

print(city_analysis.round(2))


print("\n--- Average Delivery Time by Weather ---")

weather_analysis = orders.groupby("weather").agg(
    total_orders=("order_id", "count"),
    average_delivery_time=("delivery_time_min", "mean")
)

print(weather_analysis.round(2))


print("\n--- Average Delivery Time by Payment Mode ---")

payment_analysis = orders.groupby("payment_mode").agg(
    total_orders=("order_id", "count"),
    average_delivery_time=("delivery_time_min", "mean")
)

print(payment_analysis.round(2))


# Step 3: NumPy Statistical Operations

delivery_times = orders["delivery_time_min"].to_numpy()

print("\n--- NumPy Statistical Analysis ---")

print("Mean:", np.mean(delivery_times))
print("Median:", np.median(delivery_times))
print("Standard Deviation:", np.std(delivery_times))
print("Minimum:", np.min(delivery_times))
print("Maximum:", np.max(delivery_times))

print("25th Percentile:", np.percentile(delivery_times, 25))
print("50th Percentile:", np.percentile(delivery_times, 50))
print("75th Percentile:", np.percentile(delivery_times, 75))


# Step 4: Skewness Analysis

print("\n--- Skewness Analysis ---")

delivery_skewness = orders["delivery_time_min"].skew()

print("Delivery Time Skewness:", delivery_skewness)

if delivery_skewness > 0:
    print("Distribution is positively skewed (right-skewed).")

elif delivery_skewness < 0:
    print("Distribution is negatively skewed (left-skewed).")

else:
    print("Distribution is approximately symmetric.")


# Step 5: Correlation Analysis

numerical_columns = [
    "order_value_inr",
    "distance_km",
    "items",
    "prep_time_min",
    "rider_load",
    "delivery_time_min"
]

correlation_matrix = orders[numerical_columns].corr()

print("\n--- Correlation Matrix ---")
print(correlation_matrix.round(3))

print("\n--- Correlation with Delivery Time ---")

delivery_correlations = (
    correlation_matrix["delivery_time_min"]
    .sort_values(ascending=False)
)

print(delivery_correlations.round(3))


# Step 6: Save reports

city_analysis.to_csv("reports/city_analysis.csv")
weather_analysis.to_csv("reports/weather_analysis.csv")
payment_analysis.to_csv("reports/payment_analysis.csv")

correlation_matrix.to_csv("reports/correlation_matrix.csv")

print("\nAll statistical analysis reports saved successfully!")
