
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. LOAD INTERACTION DATA
# --------------------------------------------------

ratings = pd.read_csv("data/interactions.csv")

print("Interaction data shape:", ratings.shape)

n_users = ratings["user_id"].nunique()
n_restaurants = ratings["restaurant_id"].nunique()

matrix_size = n_users * n_restaurants
sparsity = 1 - (len(ratings) / matrix_size)

print("Unique users:", n_users)
print("Unique restaurants:", n_restaurants)
print("Matrix sparsity:", round(sparsity, 6))


# --------------------------------------------------
# 2. TRAIN-TEST SPLIT
# --------------------------------------------------

train_ratings, test_ratings = train_test_split(
    ratings,
    test_size=0.20,
    random_state=42
)

print("\nTraining ratings:", len(train_ratings))
print("Testing ratings:", len(test_ratings))


# --------------------------------------------------
# 3. BUILD ITEM-BASED RECOMMENDER
# --------------------------------------------------

def fit_item_model(rating_data, all_users, all_restaurants):

    # User-restaurant rating matrix
    matrix = rating_data.pivot_table(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )

    matrix = matrix.reindex(
        index=all_users,
        columns=all_restaurants
    )

    # Calculate user means using available ratings only
    user_means = matrix.mean(axis=1)

    global_mean = rating_data["rating"].mean()

    # Mean-centre observed ratings.
    # Missing ratings become zero after centring.
    centered = matrix.sub(user_means, axis=0).fillna(0)

    # Item-item cosine similarity
    similarities = cosine_similarity(centered.T)

    similarity_df = pd.DataFrame(
        similarities,
        index=all_restaurants,
        columns=all_restaurants
    )

    return matrix, user_means, global_mean, similarity_df


all_users = sorted(ratings["user_id"].unique())
all_restaurants = sorted(ratings["restaurant_id"].unique())

(
    train_matrix,
    train_user_means,
    train_global_mean,
    train_similarities
) = fit_item_model(
    train_ratings,
    all_users,
    all_restaurants
)


# --------------------------------------------------
# 4. PREDICTION FUNCTION
# --------------------------------------------------

def predict_rating(
    user_id,
    restaurant_id,
    matrix,
    user_means,
    global_mean,
    similarities
):

    # If user has no training ratings, use global mean
    if user_id not in user_means.index:
        return global_mean

    user_mean = user_means.loc[user_id]

    if pd.isna(user_mean):
        return global_mean

    # Restaurants rated by this user
    user_ratings = matrix.loc[user_id].dropna()

    neighbours = []

    for rated_restaurant, rating in user_ratings.items():

        if rated_restaurant == restaurant_id:
            continue

        similarity = similarities.loc[
            restaurant_id, rated_restaurant
        ]

        if similarity > 0:
            neighbours.append(
                (rated_restaurant, similarity, rating)
            )

    # Sort by descending similarity.
    # For equal similarities, smaller restaurant ID first.
    neighbours.sort(
        key=lambda x: (-x[1], x[0])
    )

    # Use at most 10 most similar rated restaurants
    neighbours = neighbours[:10]

    if len(neighbours) == 0:
        return user_mean

    numerator = 0.0
    denominator = 0.0

    for rated_restaurant, similarity, rating in neighbours:

        centered_rating = rating - user_mean

        numerator += similarity * centered_rating
        denominator += abs(similarity)

    if denominator == 0:
        return user_mean

    prediction = user_mean + numerator / denominator

    return prediction


# --------------------------------------------------
# 5. GLOBAL MEAN BASELINE
# --------------------------------------------------

global_predictions = np.full(
    len(test_ratings),
    train_global_mean
)


# --------------------------------------------------
# 6. ITEM-BASED TEST PREDICTIONS
# --------------------------------------------------

item_predictions = []

for row in test_ratings.itertuples(index=False):

    prediction = predict_rating(
        row.user_id,
        row.restaurant_id,
        train_matrix,
        train_user_means,
        train_global_mean,
        train_similarities
    )

    item_predictions.append(prediction)


actual_ratings = test_ratings["rating"].to_numpy()


# --------------------------------------------------
# 7. RMSE COMPARISON
# --------------------------------------------------

global_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        global_predictions
    )
)

item_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        item_predictions
    )
)

print("\n======================================")
print("RECOMMENDER RMSE COMPARISON")
print("======================================")

print("Global mean RMSE:", round(global_rmse, 6))
print("Item-based RMSE:", round(item_rmse, 6))

print(
    "Improvement:",
    round(global_rmse - item_rmse, 6)
)


metrics = pd.DataFrame([
    {
        "Model": "Global Mean",
        "RMSE": global_rmse
    },
    {
        "Model": "Item-Based Collaborative Filtering",
        "RMSE": item_rmse
    }
])

metrics.to_csv(
    "reports/partC_recommender_metrics.csv",
    index=False
)


# --------------------------------------------------
# 8. REFIT USING ALL RATINGS
# --------------------------------------------------

(
    full_matrix,
    full_user_means,
    full_global_mean,
    full_similarities
) = fit_item_model(
    ratings,
    all_users,
    all_restaurants
)


# --------------------------------------------------
# 9. GENERATE TOP-5 RECOMMENDATIONS
# --------------------------------------------------

recommendation_rows = []

for user_id in [1, 2, 3]:

    # Restaurants already rated by the user
    rated_restaurants = set(
        full_matrix.loc[user_id].dropna().index
    )

    candidates = [
        restaurant_id
        for restaurant_id in all_restaurants
        if restaurant_id not in rated_restaurants
    ]

    predictions = []

    for restaurant_id in candidates:

        predicted_rating = predict_rating(
            user_id,
            restaurant_id,
            full_matrix,
            full_user_means,
            full_global_mean,
            full_similarities
        )

        predictions.append(
            (restaurant_id, predicted_rating)
        )

    # Sort by rounded prediction descending.
    # Ties are resolved using smaller restaurant ID.
    predictions.sort(
        key=lambda x: (-round(x[1], 6), x[0])
    )

    top_5 = predictions[:5]

    print(f"\nTop 5 recommendations for User {user_id}")

    for rank, (restaurant_id, predicted_rating) in enumerate(
        top_5, start=1
    ):

        print(
            f"Rank {rank}: Restaurant {restaurant_id} "
            f"| Predicted rating: {predicted_rating:.6f}"
        )

        recommendation_rows.append({
            "user_id": user_id,
            "rank": rank,
            "restaurant_id": restaurant_id,
            "predicted_rating": round(predicted_rating, 6)
        })


# --------------------------------------------------
# 10. SAVE RECOMMENDATIONS
# --------------------------------------------------

recommendations = pd.DataFrame(recommendation_rows)

recommendations.to_csv(
    "reports/partC_top5_recommendations.csv",
    index=False
)

print("\n======================================")
print("RECOMMENDER REPORTS SAVED")
print("======================================")

print("reports/partC_recommender_metrics.csv")
print("reports/partC_top5_recommendations.csv")
