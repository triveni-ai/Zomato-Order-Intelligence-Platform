
import pandas as pd
import numpy as np


# Step 1: Load the dataset
def load_orders(data_path):
    orders = pd.read_csv(data_path)
    return orders


# Step 2: Inspect the raw dataset
def inspect_orders(orders):

    print("\n--- Dataset Shape ---")
    print(orders.shape)

    print("\n--- First 5 Rows ---")
    print(orders.head())

    print("\n--- Column Names ---")
    print(orders.columns)

    print("\n--- Data Types ---")
    print(orders.dtypes)

    print("\n--- Missing Values ---")
    print(orders.isnull().sum())

    print("\n--- Duplicate Rows ---")
    print(orders.duplicated().sum())


# Step 3: Remove duplicate rows
def remove_duplicate_orders(orders):

    before = len(orders)
    orders = orders.drop_duplicates().copy()
    after = len(orders)

    print("\n--- Duplicate Removal ---")
    print("Rows before cleaning:", before)
    print("Rows after cleaning:", after)
    print("Duplicates removed:", before - after)

    return orders


# Step 4: Correct data types and formats
def correct_data_types(orders):

    orders["order_ts"] = pd.to_datetime(
        orders["order_ts"],
        format="mixed",
        dayfirst=True
    )

    orders["order_value_inr"] = (
        orders["order_value_inr"]
        .str.replace("INR ", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    print("\n--- Corrected Data Types ---")
    print(orders.dtypes)

    return orders


# Step 5: Standardise text values
def standardise_text(orders):

    text_columns = orders.select_dtypes(
        include=["object", "str", "string"]
    ).columns

    for column in text_columns:
        orders[column] = (
            orders[column]
            .str.strip()
            .str.lower()
        )

    print("\n--- Text Standardisation Completed ---")

    return orders


# Step 6: Remove impossible values
def remove_impossible_values(orders):

    before = len(orders)

    orders = orders[orders["items"] > 0]

    orders = orders[
        orders["distance_km"].isna()
        | (orders["distance_km"] >= 0)
    ]

    orders = orders[
        orders["prep_time_min"].isna()
        | (orders["prep_time_min"] >= 0)
    ]

    orders = orders[
        orders["rider_load"].isna()
        | (orders["rider_load"] >= 0)
    ]

    orders = orders[orders["order_value_inr"] >= 0]

    orders = orders.copy()

    after = len(orders)

    print("\n--- Impossible Values Removal ---")
    print("Rows before removal:", before)
    print("Rows after removal:", after)
    print("Impossible rows removed:", before - after)

    return orders


# Step 7: Split data into training and testing datasets
def split_orders(orders, test_size=0.20, random_state=42):

    test_orders = orders.groupby(
        "cancelled",
        group_keys=False
    ).sample(
        frac=test_size,
        random_state=random_state
    )

    train_orders = orders.drop(index=test_orders.index)

    train_orders = train_orders.reset_index(drop=True)
    test_orders = test_orders.reset_index(drop=True)

    print("\n--- Train-Test Split ---")
    print("Total rows:", len(orders))
    print("Training rows:", len(train_orders))
    print("Testing rows:", len(test_orders))

    print("\nCancellation proportion in training data:")
    print(train_orders["cancelled"].value_counts(normalize=True))

    print("\nCancellation proportion in testing data:")
    print(test_orders["cancelled"].value_counts(normalize=True))

    return train_orders, test_orders


# Step 8: Detect outliers using IQR
def detect_outliers(train_orders, test_orders):

    numerical_columns = [
        "order_value_inr",
        "distance_km",
        "items",
        "prep_time_min",
        "rider_load",
        "delivery_time_min"
    ]

    outlier_results = []

    for column in numerical_columns:

        Q1 = train_orders[column].quantile(0.25)
        Q3 = train_orders[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_fence = Q1 - (1.5 * IQR)
        upper_fence = Q3 + (1.5 * IQR)

        train_outliers = (
            (train_orders[column] < lower_fence)
            | (train_orders[column] > upper_fence)
        )

        test_outliers = (
            (test_orders[column] < lower_fence)
            | (test_orders[column] > upper_fence)
        )

        outlier_results.append({
            "column": column,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "lower_fence": lower_fence,
            "upper_fence": upper_fence,
            "train_outliers": train_outliers.sum(),
            "test_outliers": test_outliers.sum()
        })

    outlier_report = pd.DataFrame(outlier_results)

    print("\n--- IQR Outlier Detection Report ---")
    print(outlier_report.to_string(index=False))

    return outlier_report


# Step 9: Impute missing values
def impute_missing_values(train_orders, test_orders):

    train_imputed = train_orders.copy()
    test_imputed = test_orders.copy()

    numerical_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    categorical_column = "weather"

    print("\n--- Missing Values Before Imputation ---")

    print("\nTraining dataset:")
    print(train_imputed[numerical_columns + [categorical_column]].isnull().sum())

    print("\nTesting dataset:")
    print(test_imputed[numerical_columns + [categorical_column]].isnull().sum())

    print("\n--- Training Dataset Imputation Values ---")

    # Calculate medians using training data only
    for column in numerical_columns:

        median_value = train_imputed[column].median()

        print(f"{column} median: {median_value}")

        train_imputed[column] = train_imputed[column].fillna(median_value)

        test_imputed[column] = test_imputed[column].fillna(median_value)

    # Calculate mode using training data only
    weather_mode = train_imputed[categorical_column].mode()[0]

    print(f"{categorical_column} mode: {weather_mode}")

    train_imputed[categorical_column] = (
        train_imputed[categorical_column].fillna(weather_mode)
    )

    test_imputed[categorical_column] = (
        test_imputed[categorical_column].fillna(weather_mode)
    )

    print("\n--- Missing Values After Imputation ---")

    print("\nTraining dataset:")
    print(train_imputed.isnull().sum())

    print("\nTesting dataset:")
    print(test_imputed.isnull().sum())

    return train_imputed, test_imputed
