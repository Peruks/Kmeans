
# =========================================================
# From Scratch Implementation and Analysis of K-Means
# =========================================================
# Author: Perarivalan
# Description:
# Complete end-to-end K-Means clustering implementation
# using NumPy only (no sklearn KMeans).
# Includes:
# - Synthetic data generation
# - Custom K-Means algorithm
# - Elbow Method (SSE)
# - Final cluster visualization
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

# -----------------------------
# 1. Generate Synthetic Dataset
# -----------------------------
np.random.seed(42)

X, true_labels = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.2,
    random_state=42
)

X = np.array(X)

plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], s=30)
plt.title("Synthetic 2D Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# -----------------------------
# 2. Helper Functions
# -----------------------------
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def assign_clusters(X, centroids):
    clusters = []
    for point in X:
        distances = [euclidean_distance(point, centroid) for centroid in centroids]
        clusters.append(np.argmin(distances))
    return np.array(clusters)


def update_centroids(X, clusters, k):
    new_centroids = []
    for i in range(k):
        cluster_points = X[clusters == i]
        if len(cluster_points) == 0:
            new_centroids.append(X[np.random.randint(0, len(X))])
        else:
            new_centroids.append(cluster_points.mean(axis=0))
    return np.array(new_centroids)


def compute_sse(X, clusters, centroids):
    sse = 0
    for i, point in enumerate(X):
        centroid = centroids[clusters[i]]
        sse += np.sum((point - centroid) ** 2)
    return sse

# -----------------------------
# 3. K-Means Algorithm
# -----------------------------
def kmeans(X, k, max_iters=100, tolerance=1e-4, verbose=False):
    random_indices = np.random.choice(len(X), k, replace=False)
    centroids = X[random_indices]

    for iteration in range(max_iters):
        clusters = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, clusters, k)
        shift = np.linalg.norm(new_centroids - centroids)

        if verbose:
            print(f"Iteration {iteration + 1}, centroid shift: {shift:.6f}")

        if shift < tolerance:
            break

        centroids = new_centroids

    return clusters, centroids

# -----------------------------
# 4. Elbow Method
# -----------------------------
sse_values = []
k_range = range(1, 11)

for k in k_range:
    clusters, centroids = kmeans(X, k)
    sse = compute_sse(X, clusters, centroids)
    sse_values.append(sse)

elbow_df = pd.DataFrame({
    "K": list(k_range),
    "SSE": sse_values
})

print("\nElbow Method SSE Values:\n")
print(elbow_df)

plt.figure(figsize=(6, 5))
plt.plot(k_range, sse_values, marker='o')
plt.title("Elbow Method (SSE vs K)")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Sum of Squared Errors (SSE)")
plt.xticks(k_range)
plt.grid(True)
plt.show()

# -----------------------------
# 5. Final K-Means with Optimal K
# -----------------------------
optimal_k = 4

final_clusters, final_centroids = kmeans(
    X,
    optimal_k,
    verbose=True
)

# -----------------------------
# 6. Final Visualization
# -----------------------------
plt.figure(figsize=(6, 5))

for i in range(optimal_k):
    points = X[final_clusters == i]
    plt.scatter(points[:, 0], points[:, 1], s=30, label=f"Cluster {i}")

plt.scatter(
    final_centroids[:, 0],
    final_centroids[:, 1],
    s=200,
    c='black',
    marker='X',
    label="Centroids"
)

plt.title("Final K-Means Clustering Result")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()
