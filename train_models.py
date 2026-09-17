"""
Shopper Spectrum - Model Training Script
----------------------------------------
Ye script raw transaction data se saare artifacts bana deta hai jo
Streamlit app ko chahiye:

    models/scaler.pkl            -> StandardScaler (RFM ke liye)
    models/kmeans.pkl            -> trained KMeans model
    models/cluster_labels.pkl    -> cluster_id -> "High-Value" / "Regular" / ...
    models/recommendations.pkl   -> product -> top 10 similar products
    models/dashboard.pkl         -> EDA ke chhote aggregates (app ke Insights page ke liye)

Chalane ka tarika:
    python train_models.py --data "online_retail.csv"
    python train_models.py --data "online_retail.xlsx" --clusters 4
"""

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

MODEL_DIR = "models"
REQUIRED_COLS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


# ----------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    print(f"[1/6] Loading data from: {path}")
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")

    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Ye columns dataset me nahi mile: {missing}\n"
            f"Jo mile: {list(df.columns)}"
        )
    print(f"      Raw shape: {df.shape}")
    return df


# ----------------------------------------------------------------------
# 2. Clean
# ----------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Cleaning...")
    before = len(df)

    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.drop_duplicates()

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    df["CustomerID"] = df["CustomerID"].astype(float).astype(int).astype(str)
    df["Description"] = df["Description"].astype(str).str.strip().str.upper()
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    print(f"      {before:,} -> {len(df):,} rows ({before - len(df):,} hata diye)")
    return df


# ----------------------------------------------------------------------
# 3. RFM
# ----------------------------------------------------------------------
def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    print("[3/6] Building RFM table...")
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()

    rfm = rfm[rfm["Monetary"] > 0]
    print(f"      {len(rfm):,} customers")
    print(rfm[["Recency", "Frequency", "Monetary"]].describe().round(2))
    return rfm


# ----------------------------------------------------------------------
# 4. Clustering
# ----------------------------------------------------------------------
def train_clusters(rfm: pd.DataFrame, n_clusters: int):
    print(f"[4/6] Clustering (k={n_clusters})...")

    # Log transform se skew kam hota hai -> better clusters
    X = rfm[["Recency", "Frequency", "Monetary"]].copy()
    X_log = np.log1p(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log.values)  # .values -> app me feature-name warning nahi aayega

    # Elbow + silhouette diagnostics (report ke liye print)
    print("      k  | inertia      | silhouette")
    print("      ---+--------------+-----------")
    diagnostics = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lab = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, lab)
        diagnostics.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        print(f"      {k}  | {km.inertia_:12.1f} | {sil:.4f}")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    # ---- Cluster labelling (data se automatic, hardcode nahi) ----
    profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    profile["Count"] = rfm["Cluster"].value_counts().sort_index()

    def norm(s):
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng else s * 0

    # High F, High M, Low R  => best score
    score = norm(profile["Frequency"]) + norm(profile["Monetary"]) - norm(profile["Recency"])
    order = score.sort_values(ascending=False).index.tolist()

    base = ["High-Value", "Regular", "Occasional", "At-Risk"]
    names = base[:n_clusters] if n_clusters <= 4 else base + [
        f"Segment {i}" for i in range(5, n_clusters + 1)
    ]
    label_map = {cid: names[i] for i, cid in enumerate(order)}

    # Bottom do me se jiska Recency zyada ho wahi asli "At-Risk" hai
    if n_clusters >= 4:
        a, b = order[-2], order[-1]
        if profile.loc[a, "Recency"] > profile.loc[b, "Recency"]:
            label_map[a], label_map[b] = label_map[b], label_map[a]

    profile["Segment"] = profile.index.map(label_map)
    print("\n      Cluster profile:")
    print(profile.round(1).to_string())

    return scaler, kmeans, label_map, profile, diagnostics, rfm


# ----------------------------------------------------------------------
# 5. Item-based collaborative filtering
# ----------------------------------------------------------------------
def build_recommendations(df: pd.DataFrame, top_n: int = 10, min_customers: int = 5):
    print("[5/6] Building item-based recommendations...")

    # Shor kam karne ke liye sirf wahi products jo kai customers ne khareede
    counts = df.groupby("Description")["CustomerID"].nunique()
    keep = counts[counts >= min_customers].index
    sub = df[df["Description"].isin(keep)]
    print(f"      {df['Description'].nunique():,} -> {len(keep):,} products "
          f"(min {min_customers} customers)")

    matrix = sub.pivot_table(
        index="CustomerID", columns="Description",
        values="Quantity", aggfunc="sum", fill_value=0,
    )
    # Binary: "khareeda ya nahi" quantity se zyada reliable signal hai
    matrix = (matrix > 0).astype(np.float32)

    # Cosine similarity = normalized columns ka dot product
    M = matrix.values
    norms = np.linalg.norm(M, axis=0)
    norms[norms == 0] = 1.0
    Mn = M / norms
    sim = Mn.T @ Mn
    np.fill_diagonal(sim, -1.0)  # khud ko recommend mat karo

    products = matrix.columns.to_numpy()
    recs = {}
    for i, p in enumerate(products):
        idx = np.argpartition(-sim[i], top_n)[:top_n]
        idx = idx[np.argsort(-sim[i][idx])]
        recs[p] = [(products[j], float(sim[i][j])) for j in idx if sim[i][j] > 0]

    print(f"      {len(recs):,} products ke recommendations ready")
    return recs


# ----------------------------------------------------------------------
# 6. Dashboard aggregates
# ----------------------------------------------------------------------
def build_dashboard(df: pd.DataFrame, rfm: pd.DataFrame, profile, diagnostics):
    print("[6/6] Building dashboard aggregates...")
    monthly = (
        df.groupby(df["InvoiceDate"].dt.to_period("M"))["TotalPrice"]
          .sum().reset_index()
    )
    monthly["Month"] = monthly["InvoiceDate"].dt.strftime("%b %Y")

    return {
        "kpis": {
            "revenue": float(df["TotalPrice"].sum()),
            "orders": int(df["InvoiceNo"].nunique()),
            "customers": int(df["CustomerID"].nunique()),
            "products": int(df["Description"].nunique()),
            "countries": int(df["Country"].nunique()),
            "date_min": df["InvoiceDate"].min().strftime("%d %b %Y"),
            "date_max": df["InvoiceDate"].max().strftime("%d %b %Y"),
        },
        "top_products": (
            df.groupby("Description")["Quantity"].sum()
              .nlargest(10).reset_index()
        ),
        "top_countries": (
            df.groupby("Country")["TotalPrice"].sum()
              .nlargest(10).reset_index()
        ),
        "monthly_revenue": monthly[["Month", "TotalPrice"]],
        "cluster_profile": profile.reset_index(),
        "rfm_sample": rfm.sample(min(3000, len(rfm)), random_state=42),
        "diagnostics": pd.DataFrame(diagnostics),
    }


def save(obj, name):
    path = os.path.join(MODEL_DIR, name)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    size = os.path.getsize(path) / 1024
    print(f"      saved {path}  ({size:,.0f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV ya Excel dataset ka path")
    ap.add_argument("--clusters", type=int, default=4)
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)

    df = clean_data(load_data(args.data))
    rfm = build_rfm(df)
    scaler, kmeans, label_map, profile, diag, rfm = train_clusters(rfm, args.clusters)
    recs = build_recommendations(df, top_n=args.top_n)
    dash = build_dashboard(df, rfm, profile, diag)

    print("\nSaving artifacts...")
    save(scaler, "scaler.pkl")
    save(kmeans, "kmeans.pkl")
    save(label_map, "cluster_labels.pkl")
    save(recs, "recommendations.pkl")
    save(dash, "dashboard.pkl")
    rfm.to_csv(os.path.join(MODEL_DIR, "rfm_segments.csv"), index=False)

    print("\nDone! Ab chalao:  streamlit run app.py")


if __name__ == "__main__":
    main()
