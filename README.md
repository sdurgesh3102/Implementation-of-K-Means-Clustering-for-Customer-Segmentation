# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries (pandas, scikit-learn, matplotlib) and load the `Mall_Customers.csv` dataset.
2. Check the data for null values and select the features Annual Income and Spending Score.
3. Use the Elbow method (WCSS for k = 1 to 10) to find the optimum number of clusters.
4. Train the `KMeans` model with the chosen k, assign a cluster to each customer, and visualize the customer segments with their centroids.

## Program:

```python
"""
Program to implement the K Means Clustering for Customer Segmentation.
Developed by: YOUR NAME
RegisterNumber: YOUR REGISTER NUMBER
"""

import glob
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load the dataset
file = glob.glob("Mall_Customers*.csv")[0]
data = pd.read_csv(file)
print(data.head())
data.info()
print(data.isnull().sum())

# Features: Annual Income and Spending Score
x = data.iloc[:, [3, 4]]

# Elbow method
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(x)
    wcss.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.show()

# Train K-Means with 5 clusters
kmeans = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
data["Cluster"] = kmeans.fit_predict(x)
print(data["Cluster"].value_counts().sort_index())
print("Silhouette score:", silhouette_score(x, data["Cluster"]))
print(kmeans.cluster_centers_)
print(data.head())

# Visualize the clusters
plt.figure(figsize=(10, 6))
colors = ["red", "blue", "green", "cyan", "magenta"]
for i in range(5):
    plt.scatter(x[data["Cluster"] == i].iloc[:, 0],
                x[data["Cluster"] == i].iloc[:, 1],
                s=50, c=colors[i], label=f"Cluster {i}")
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=250, c="yellow", edgecolors="black", label="Centroids")
plt.title("Customer Segments")
plt.xlabel(x.columns[0])
plt.ylabel(x.columns[1])
plt.legend()
plt.show()
```

## Output:
<img width="623" height="526" alt="image" src="https://github.com/user-attachments/assets/8b10f84f-bc83-4ca6-ac61-cbca04d1e4f9" />
<img width="732" height="601" alt="image" src="https://github.com/user-attachments/assets/37680379-d644-4bb6-8490-182461e7d9b8" />

## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
