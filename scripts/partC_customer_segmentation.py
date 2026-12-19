
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist


# --------------------------------------------------
# 1. LOAD CUSTOMER DATA
# --------------------------------------------------

customers = pd.read_csv("data/customers.csv")

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[FEATURES].copy()

print("Customer data shape:", customers.shape)
print("\nMissing values:")
print(X.isnull().sum())


# --------------------------------------------------
# 2. STANDARDISE FEATURES
# --------------------------------------------------

if X.isnull().any().any():
    raise ValueError("Missing values found in customer features.")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nStandardisation completed!")
print("Standardised shape:", X_scaled.shape)


# --------------------------------------------------
# 3. CALCULATE PAIRWISE DISTANCES
# --------------------------------------------------

distance_matrix = cdist(X_scaled, X_scaled, metric="euclidean")


# --------------------------------------------------
# 4. DUNN INDEX FUNCTION
# --------------------------------------------------

def calculate_dunn_index(labels, distance_matrix):

    unique_clusters = np.unique(labels)

    minimum_intercluster_distance = np.inf
    maximum_intracluster_diameter = 0

    for i, cluster_a in enumerate(unique_clusters):

        indices_a = np.where(labels == cluster_a)[0]

        # Calculate maximum distance within cluster A
        within_distances = distance_matrix[
            np.ix_(indices_a, indices_a)
        ]

        cluster_diameter = np.max(within_distances)

        maximum_intracluster_diameter = max(
            maximum_intracluster_diameter,
            cluster_diameter
        )

        # Calculate minimum distance between different clusters
        for cluster_b in unique_clusters[i + 1:]:

            indices_b = np.where(labels == cluster_b)[0]

            between_distances = distance_matrix[
                np.ix_(indices_a, indices_b)
            ]

            minimum_distance = np.min(between_distances)

            minimum_intercluster_distance = min(
                minimum_intercluster_distance,
                minimum_distance
            )

    if maximum_intracluster_diameter == 0:
        return np.inf

    return (
        minimum_intercluster_distance
        / maximum_intracluster_diameter
    )


# --------------------------------------------------
# 5. RUN K-MEANS FOR K = 2 TO 7
# --------------------------------------------------

results = []
models = {}

for k in range(2, 8):

    print(f"\nRunning K-Means for K = {k}")

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    wcss = kmeans.inertia_

    dunn_index = calculate_dunn_index(
        labels,
        distance_matrix
    )

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn_index
    })

    models[k] = kmeans

    print("WCSS:", round(wcss, 4))
    print("Dunn Index:", round(dunn_index, 6))


# --------------------------------------------------
# 6. DISPLAY AND SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n======================================")
print("K-MEANS MODEL COMPARISON")
print("======================================")

print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/partC_k_selection.csv",
    index=False
)

print("\nResults saved to reports/partC_k_selection.csv")
