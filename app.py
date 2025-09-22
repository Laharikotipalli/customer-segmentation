# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import io

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("🛍️ Customer Segmentation App (Streamlit)")

@st.cache_data
def load_local_data(path="data/Mall_Customers.csv"):
    try:
        return pd.read_csv(path)
    except Exception:
        return None

uploaded_file = st.file_uploader("Upload CSV (or leave blank to use data/Mall_Customers.csv)", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = load_local_data()

if df is None:
    st.info("No dataset found. Please upload a CSV or place 'Mall_Customers.csv' in the data/ folder.")
    st.stop()

st.write("### Dataset preview", df.head())

# Auto-detect numeric columns
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
if not numeric_cols:
    st.error("No numeric columns found in dataset. Need numeric features for clustering.")
    st.stop()

st.sidebar.header("Settings")
default_features = [c for c in ['Age','Annual Income (k$)','Spending Score (1-100)'] if c in df.columns]
features = st.sidebar.multiselect("Select features for clustering (2 or more)", options=numeric_cols, default=default_features or numeric_cols[:3])

if len(features) < 2:
    st.sidebar.warning("Select at least 2 numeric features")
    st.stop()

# Scaling
X = df[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Option: Elbow method
if st.sidebar.checkbox("Show Elbow Method (compute WCSS)", value=False):
    wcss = []
    rng = range(1,11)
    for k in rng:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        wcss.append(km.inertia_)
    fig, ax = plt.subplots()
    ax.plot(rng, wcss, marker='o')
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("WCSS")
    ax.set_title("Elbow Method")
    st.pyplot(fig)

n_clusters = st.sidebar.slider("Number of clusters (K)", min_value=2, max_value=10, value=5, step=1)

# KMeans clustering
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df['Cluster'] = labels.astype(int)

st.markdown("## Clustered dataset (first rows)")
st.dataframe(df.head())

# Visualization: if user selected exactly 2 features -> scatter them; otherwise reduce to 2D via PCA
if len(features) == 2:
    x_feat, y_feat = features
    fig, ax = plt.subplots(figsize=(8,6))
    sns.scatterplot(data=df, x=x_feat, y=y_feat, hue='Cluster', palette='tab10', ax=ax, s=60)
    ax.set_title(f"{x_feat} vs {y_feat} (by Cluster)")
    st.pyplot(fig)
else:
    # PCA to 2D for plotting
    pca = PCA(n_components=2, random_state=42)
    comp = pca.fit_transform(X_scaled)
    plot_df = pd.DataFrame(comp, columns=['PC1','PC2'])
    plot_df['Cluster'] = labels
    fig, ax = plt.subplots(figsize=(8,6))
    sns.scatterplot(data=plot_df, x='PC1', y='PC2', hue='Cluster', palette='tab10', ax=ax, s=60)
    ax.set_title("PCA projection (2D) of selected features")
    st.pyplot(fig)

# Cluster summary
st.markdown("### Cluster summary (counts and means)")
summary = df.groupby('Cluster')[features].agg(['count','mean']).round(2)
st.dataframe(summary)

# Download segmented CSV
csv_buf = io.StringIO()
df.to_csv(csv_buf, index=False)
csv_bytes = csv_buf.getvalue().encode('utf-8')
st.download_button("Download segmented dataset (CSV)", csv_bytes, file_name="segmented_customers.csv", mime="text/csv")

st.info("Tip: Use the Elbow Method to pick optimal K. Deploy this app to Streamlit Cloud to share a live demo.")
