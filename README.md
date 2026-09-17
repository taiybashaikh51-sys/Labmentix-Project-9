# 🛒 Shopper Spectrum

Customer Segmentation (RFM + KMeans) aur Product Recommendation (Item-based
Collaborative Filtering) ka Streamlit app.

## Setup

Folder structure aisa hona chahiye:

```
Labmentix Project 9/
├── app.py
├── train_models.py
├── requirements.txt
├── online_retail.csv      <- tumhara dataset
└── models/                <- training script khud bana dega
```

Terminal (us folder me `cd` karke):

```bash
pip install -r requirements.txt

# Step 1: models banao (ek baar)
python train_models.py --data "online_retail.csv"

# Step 2: app chalao
streamlit run app.py
```

Dataset agar Excel me hai to `--data "online_retail.xlsx"` de dena.
Alag number of clusters chahiye to `--clusters 5`.

## Training script kya karta hai

1. Data clean — missing CustomerID, cancelled invoices (`C`), negative/zero
   quantity & price, duplicates
2. RFM features — Recency, Frequency, Monetary per customer
3. `log1p` + StandardScaler, phir KMeans (k=2..8 ka elbow + silhouette print hota hai)
4. Clusters ko RFM averages se automatic label — High-Value / Regular / Occasional / At-Risk
5. Customer × Product binary matrix par cosine similarity → har product ke top 10 similar

Output `models/` me: `scaler.pkl`, `kmeans.pkl`, `cluster_labels.pkl`,
`recommendations.pkl`, `dashboard.pkl`, `rfm_segments.csv`.

## App pages

- **Product Recommender** — product select/type karo → 5 similar products
  (typo hone par fuzzy suggestions aate hain)
- **Customer Segmentation** — R, F, M daalo → segment + suggested action + 3D cluster plot
- **Data Insights** — KPIs, top products/countries, monthly revenue, elbow & silhouette curves
- **About** — methodology summary (portfolio visitors ke liye)

## Deploy (portfolio ke liye)

1. GitHub repo banao aur ye files push karo — **`models/` folder bhi push karna**
   (agar `recommendations.pkl` 100MB se bada ho to `--top-n 5` aur
   `min_customers` badha ke chhota kar lo)
2. [share.streamlit.io](https://share.streamlit.io) par repo connect karo,
   main file `app.py` set karo → live link mil jayega
3. Wo link resume/portfolio me daal do
