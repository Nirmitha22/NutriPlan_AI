"""
NutriPlan AI — K-Means Food Clustering Model
Run this once to train and save the model: python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pickle
import os

# ---- Load dataset ----
df = pd.read_csv("data/indian_meals_dataset.csv")
df = df[["Food","Calories","Protein","Carbs","Fat","Type","Meal"]].dropna()
df.columns = ["name","calories","protein","carbs","fat","type","meal"]
df["name"]  = df["name"].str.lower()
df["type"]  = df["type"].str.lower()
df["meal"]  = df["meal"].str.lower()

# ---- Train K-Means on nutritional features ----
features = df[["calories","protein","carbs","fat"]].values
scaler   = StandardScaler()
X        = scaler.fit_transform(features)

km = KMeans(n_clusters=4, random_state=42, n_init=10)
df["cluster"] = km.fit_predict(X)

# ---- Identify cluster roles by their profiles ----
profiles = df.groupby("cluster")[["calories","protein","carbs","fat"]].mean()

# Highest protein cluster → gain
# Lowest calorie cluster  → lose
# Closest to balanced     → maintain
# Remaining               → heavy (used as fallback)

gain_cluster    = profiles["protein"].idxmax()
lose_cluster    = profiles["calories"].idxmin()
remaining       = [c for c in profiles.index if c not in [gain_cluster, lose_cluster]]
# among remaining, pick balanced = closest calorie to 180
maintain_cluster = min(remaining, key=lambda c: abs(profiles.loc[c,"calories"] - 180))

cluster_roles = {
    "gain":     gain_cluster,
    "lose":     lose_cluster,
    "maintain": maintain_cluster,
}

print("Cluster roles:", cluster_roles)
print("\nCluster profiles:")
print(profiles.round(1))

# ---- Save everything ----
os.makedirs("ml", exist_ok=True)

model_data = {
    "kmeans":        km,
    "scaler":        scaler,
    "cluster_roles": cluster_roles,
    "foods_df":      df,
}

with open("ml/food_clusters.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("\n✅ Model saved to ml/food_clusters.pkl")
print(f"   Total foods clustered: {len(df)}")
print(f"   Gain cluster  ({gain_cluster}):    {len(df[df.cluster==gain_cluster])} foods")
print(f"   Lose cluster  ({lose_cluster}):    {len(df[df.cluster==lose_cluster])} foods")
print(f"   Maintain cluster ({maintain_cluster}): {len(df[df.cluster==maintain_cluster])} foods")