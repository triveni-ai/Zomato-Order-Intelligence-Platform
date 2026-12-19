
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


NUMERICAL_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "rating",
    "avg_prep_min",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_frequency",
    "distance_rain_interaction",
]


CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "price_tier",
    "distance_band",
]


def create_preprocessor(model_type="tree"):

    if model_type not in ["linear", "tree"]:
        raise ValueError("model_type must be 'linear' or 'tree'")

    numerical_transformer = StandardScaler()

    if model_type == "linear":
        categorical_transformer = OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        )
    else:
        categorical_transformer = OneHotEncoder(
            handle_unknown="ignore"
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop"
    )

    return preprocessor


