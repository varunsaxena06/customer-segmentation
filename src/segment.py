import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

here = os.path.dirname(__file__)
proj = os.path.abspath(os.path.join(here, ".."))
data_path = os.path.join(proj, "data", "rfm.csv")
reports = os.path.join(proj, "reports")
os.makedirs(reports, exist_ok=True)

df = pd.read_csv(data_path)
df["recency_score"] = 1 / (1 + df["recency_days"])  # invert recency so higher is better
X = df[["recency_score", "frequency", "monetary"]].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Choose k via elbow (1..10)
inertias = []
K_range = range(1, 11)
for k in K_range:
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

# Fit final model (k=4 by default; adjust based on elbow)
k_final = 4
model = KMeans(n_clusters=k_final, n_init=10, random_state=42)
labels = model.fit_predict(X_scaled)

df_segments = df[["customer_id", "recency_days", "frequency", "monetary"]].copy()
df_segments["segment"] = labels
df_segments.to_csv(os.path.join(reports, "segments.csv"), index=False)

# Segment stats
stats = df_segments.groupby("segment")[["recency_days", "frequency", "monetary"]].mean().round(2)
stats.to_csv(os.path.join(reports, "segment_stats.csv"))

# Elbow plot
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(list(K_range), inertias, marker="o")
plt.title("Elbow Method – KMeans")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig(os.path.join(reports, "elbow_plot.png"))
print("Done. Saved segments and stats.")
