# K-Means Clustering with Auto Generated Mall Customer Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ===== USER INPUT =====
n = int(input("Enter number of customers to generate: "))
k = int(input("Enter number of clusters (K value): "))

# ===== CREATE DATASET AUTOMATICALLY =====
np.random.seed(42)

customer_id = np.arange(1, n+1)
age = np.random.randint(18, 60, n)
annual_income = np.random.randint(15, 150, n)      # in k$
spending_score = np.random.randint(1, 100, n)      # 1–100 score

data = pd.DataFrame({
    "CustomerID": customer_id,
    "Age": age,
    "Annual Income (k$)": annual_income,
    "Spending Score (1-100)": spending_score
})

print("\nGenerated Dataset:\n")
print(data.head())

# ===== SELECT FEATURES FOR CLUSTERING =====
X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

# ===== APPLY K-MEANS =====
kmeans = KMeans(n_clusters=k, random_state=42)
data["Cluster"] = kmeans.fit_predict(X)

# ===== VISUALIZATION =====
plt.figure(figsize=(8,6))

for i in range(k):
    cluster_data = data[data["Cluster"] == i]
    plt.scatter(cluster_data["Annual Income (k$)"],
                cluster_data["Spending Score (1-100)"],
                label=f"Cluster {i+1}")

# Plot centroids
plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=200, c='black', marker='X', label='Centroids')

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()

print("\nClustering Completed Successfully!")