import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

st.title("🌳 Hierarchical Clustering – Iris Cluster Prediction")

# Load dataset
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train hierarchical clustering
model = AgglomerativeClustering(n_clusters=3)
clusters = model.fit_predict(X_scaled)

st.subheader("Enter Flower Features")

sepal_length = st.number_input("Sepal Length", float(X.mean()[0]))
sepal_width = st.number_input("Sepal Width", float(X.mean()[1]))
petal_length = st.number_input("Petal Length", float(X.mean()[2]))
petal_width = st.number_input("Petal Width", float(X.mean()[3]))

# Predict cluster manually (nearest centroid style approximation)
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
input_scaled = scaler.transform(input_data)

# Since AgglomerativeClustering has no predict(), use nearest cluster center idea
centers = []
for i in range(3):
    centers.append(X_scaled[clusters == i].mean(axis=0))
centers = np.array(centers)

distances = np.linalg.norm(centers - input_scaled, axis=1)
pred_cluster = np.argmin(distances)

if st.button("Predict Cluster"):
    st.success(f"Assigned to Cluster: {pred_cluster}")