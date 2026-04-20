# Instagram Users Visit & Spending Behaviour: K-Means Clustering Analysis

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Type](https://img.shields.io/badge/ML%20Type-Unsupervised-orange)

---

## Project Overview

This project applies **K-Means Clustering** an unsupervised machine learning algorithm to segment over 2,600 Instagram users into distinct behavioural groups based on their **Instagram visit score** and **spending rank**. The goal is to uncover hidden patterns in how users engage with the platform and how that engagement correlates with their spending behaviour, without the use of predefined labels.

---

## Dataset

| Feature | Description |
|---|---|
| `User ID` | Unique identifier for each user (0 to 2599) |
| `Instagram visit score` | A score representing the frequency and intensity of Instagram visits |
| `Spending_rank (0 to 100)` | A normalised rank representing the user's spending level on the platform |

- **Total Records:** 2,600 users
- **Missing Values:** None
- **Unique Visit Scores:** 106 distinct values
- **Source:** Kaggle

---

## Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
```

---

## Exploratory Analysis

### Descriptive Statistics
- **Instagram Visit Score** is right-skewed, the median (72) sits above the mean (~63), indicating a concentration of higher visit scores. 25–50% of values fall between 38 and 72.
- **Spending Rank** is left-skewed, the median (28) sits below the mean (~42.8), indicating a concentration of lower spending values. 25–50% of values fall between 19 and 28.

### Correlation Analysis
A correlation matrix was computed across all numeric features:

| | User ID | Visit Score | Spending Rank |
|---|---|---|---|
| User ID | 1.000 | 0.005 | 0.026 |
| Visit Score | 0.005 | 1.000 | 0.052 |
| Spending Rank | 0.026 | 0.052 | 1.000 |

> The near-zero correlation (0.052) between visit score and spending rank confirms that these two features are largely **independent** of each other making them ideal candidates for clustering, as the algorithm can discover non-obvious groupings.

---

## Methodology

### Step 1: Feature Selection
```python
columns = df_ig[['Instagram visit score', 'Spending_rank(0 to 100)']]
```

### Step 2: Optimal K Selection
Two methods were used to determine the optimal number of clusters:

**Elbow Method**: plots inertia (within-cluster sum of squares) against k values. The "elbow" point where inertia stops dropping sharply indicates the optimal k.

**Silhouette Score**: measures how well each data point fits its assigned cluster versus neighbouring clusters. Scores range from -1 to 1; higher is better.

```python
k_range = range(2, 11)
inertias = []
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(columns)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(columns, kmeans.labels_))
```

**Result:** `k=4` produced the **highest silhouette score** and was selected as the optimal number of clusters.

### Step 3: Final Model (k=4)
```python
kmean = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmean.fit_predict(columns)
df_clustered['predicted_clusters'] = cluster_labels
```

---

## Clustering Results (k=4)

### Cluster Distribution
| Cluster | No. of Users |
|---|---|
| Cluster 0 | 1,027 |
| Cluster 2 | 600 |
| Cluster 3 | 573 |
| Cluster 1 | 400 |

### Cluster Characteristics (Mean Values)
| Cluster | Avg Visit Score | Avg Spending Rank | Profile |
|---|---|---|---|
| **0** | 83.24 | 19.87 | High Visitors, Low Spenders |
| **1** | 39.35 | 65.13 | Low Visitors, High Spenders |
| **2** | 79.62 | 85.02 | High Visitors, High Spenders |
| **3** | 27.30 | 24.31 | Low Visitors, Low Spenders |

### What Each Cluster Represents

**Cluster 0 represents the passive Browsers (1,027 users)**
It is the largest group. These users visit Instagram frequently and have high engagement scores but spend very little time or money on the platform. They scroll but do not convert.

**Cluster 1 represents the Selective High-Value Users (400 users)**
Even though they are the smallest group, these users visit Instagram less frequently but when they do, they spend significantly. These are high-value, low-frequency engagers.

**Cluster 2 represents the Power Users (600 users)**
These users visit Instagram often and have high spending ranks they are the most engaged and most valuable segment. They are the platform's ideal users from a monetisation perspective.

**Cluster 3 represents the Disengaged Users (573 users)**
These are the users with low visit scores and low spending ranks. These users show minimal engagement with the platform across both dimensions.

## **RECOMMENDATIONS**
Based on the analysis, these recommendations should be prioritised:
1. Convert Passive Browsers into spenders through targeted in-app promotions and personalised shopping suggestions served during active sessions.
2. Protect Power Users through loyalty incentives and exclusive features, losing this segment would disproportionately impact platform revenue.
3. Re-engage High-Value Low-Frequency Users with personalised notifications and curated content to bring them back more regularly, since they convert when they do visit.
4. Reactivate Disengaged Users through win-back campaigns and interest-based recommendations before they churn entirely.
5. Decouple visit frequency from monetisation strategy entirely because engagement metrics alone are not a reliable measure of user value.

---

## Acknowledgements

- **Hart Ofigwe**: Tutor and Supervisor
- **The TS Academy Scholarship Board**
- **Kaggle**: for the Instagram Visit Dataset
- **GitHub**: for the deployment platform of this project

---

**License:** Apache License 2.0
**Copyright:** © 2026 Princess Emenari Instagram Visit Practice Project

<div align="center">

*Built with precision. Validated with evidence.*

</div>


