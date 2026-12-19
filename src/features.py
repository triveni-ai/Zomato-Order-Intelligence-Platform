
import numpy as np
import pandas as pd
from pathlib import Path


def build_features(df, freq_counts):
    """
    Create additional features for ETA and cancellation prediction.

    Parameters
    ----------
    df : pandas DataFrame
        Order data.
    freq_counts : dict
        Restaurant order counts calculated from training data.

    Returns
    -------
    pandas DataFrame
        Original data with additional engineered features.
    """

    # Work on a copy so the original dataset is not changed
    data = df.copy()

    # 1. Join restaurant information
    restaurant_path = Path("data/restaurants.csv")

    if not restaurant_path.exists():
        raise FileNotFoundError(
            "data/restaurants.csv not found. Run this script "
            "from the main Zomato_Project folder."
        )

    restaurants = pd.read_csv(restaurant_path)

    data = data.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract order hour
    order_datetime = pd.to_datetime(
        data["order_ts"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    data["hour"] = order_datetime.dt.hour.fillna(0).astype(int)

    # 3. Identify peak ordering hours (7 PM to 9 PM)
    data["is_peak_hour"] = (
        data["hour"].between(19, 21)
    ).astype(int)

    # 4. Cyclic hour features
    # These help the model understand that 11 PM and midnight are close.
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

    # 5. Restaurant order frequency
    # Frequencies must come from training data only.
    data["restaurant_order_frequency"] = (
        data["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    # 6. Rain indicator
    rain_indicator = (
        data["weather"]
        .astype(str)
        .str.lower()
        .isin(["rain", "heavy_rain"])
        .astype(int)
    )

    # 7. Interaction: distance multiplied by rain indicator
    data["distance_rain_interaction"] = (
        data["distance_km"] * rain_indicator
    )

    # 8. Distance bands
    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-np.inf, 2, 5, 10, np.inf],
        labels=["short", "medium", "long", "very_long"],
        include_lowest=True
    )

    return data
