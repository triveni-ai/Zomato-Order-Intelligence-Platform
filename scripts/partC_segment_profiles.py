
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

customers = pd.read_csv("data/customers.csv")

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[FEATURES].copy()

# --------------------------------------------------
# 2. STANDARDISE FEATURES
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# --------------------------------------------------
# 3. FIT FINAL K-MEANS MODEL (K=3)
# --------------------------------------------------

kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    n_init=10,
    random_state=42
)

customers["segment"] = kmeans.fit_predict(X_scaled)

print("K-Means clustering completed!")
print("Number of segments:", customers["segment"].nunique())


# --------------------------------------------------
# 4. CUSTOMER SEGMENT PROFILES
# --------------------------------------------------

profile = customers.groupby("segment").agg(
    customer_count=("customer_id", "count"),
    monthly_orders=("monthly_orders", "mean"),
    avg_order_value_inr=("avg_order_value_inr", "mean"),
    promo_share=("promo_share", "mean"),
    late_night_share=("late_night_share", "mean")
).reset_index()

profile["customer_percentage"] = (
    profile["customer_count"] / len(customers) * 100
)

print("\n======================================")
print("CUSTOMER SEGMENT PROFILES")
print("======================================")

print(profile.round(3).to_string(index=False))

profile.to_csv(
    "reports/partC_segment_profiles.csv",
    index=False
)


# --------------------------------------------------
# 5. SAVE CUSTOMER SEGMENT ASSIGNMENTS
# --------------------------------------------------

customers[["customer_id", "segment"]].to_csv(
    "data/customer_segments.csv",
    index=False
)

print("\nCustomer segment assignments saved!")


# --------------------------------------------------
# 6. PRINCIPAL COMPONENT ANALYSIS
# --------------------------------------------------

pca = PCA()
pca.fit(X_scaled)

explained_variance = pca.explained_variance_ratio_

pca_report = pd.DataFrame({
    "Component": [
        "PC1", "PC2", "PC3", "PC4"
    ],
    "Explained_Variance_Ratio": explained_variance,
    "Cumulative_Variance": np.cumsum(explained_variance)
})

print("\n======================================")
print("PCA EXPLAINED VARIANCE")
print("======================================")

print(pca_report.round(6).to_string(index=False))

components_95 = (
    np.argmax(np.cumsum(explained_variance) >= 0.95) + 1
)

print(
    "\nComponents required for 95% variance:",
    components_95
)

pca_report.to_csv(
    "reports/partC_pca_variance.csv",
    index=False
)


# --------------------------------------------------
# 7. TWO-DIMENSIONAL PCA CLUSTER CENTROIDS
# --------------------------------------------------

pca_2d = PCA(n_components=2)

pca_2d.fit(X_scaled)

centroids_2d = pca_2d.transform(
    kmeans.cluster_centers_
)

centroid_report = pd.DataFrame({
    "segment": range(3),
    "PC1": centroids_2d[:, 0],
    "PC2": centroids_2d[:, 1]
})

print("\n======================================")
print("PCA CLUSTER CENTROIDS")
print("======================================")

print(centroid_report.round(4).to_string(index=False))

centroid_report.to_csv(
    "reports/partC_pca_centroids.csv",
    index=False
)


# --------------------------------------------------
# 8. VERIFY PCA VARIANCE
# --------------------------------------------------

assert abs(explained_variance.sum() - 1.0) < 1e-6

print("\nPCA verification passed!")
print("Explained variance sums to:", explained_variance.sum())

print("\nAll Part C segmentation profile files saved!")
