"""
Shopper Spectrum — Customer Segmentation & Product Recommendations
Streamlit app | run: streamlit run app.py
"""

import difflib
import os
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

MODEL_DIR = "models"
SEGMENT_STYLE = {
    "High-Value": {"emoji": "💎", "color": "#16a34a",
                   "desc": "Aapke best customers — recent, frequent aur high spend.",
                   "action": "Loyalty rewards, early access, premium bundles."},
    "Regular":    {"emoji": "🛍️", "color": "#2563eb",
                   "desc": "Steady buyers, par premium tier nahi.",
                   "action": "Cross-sell aur volume discounts se upgrade karo."},
    "Occasional": {"emoji": "🌙", "color": "#d97706",
                   "desc": "Kabhi-kabhi khareedne wale, low frequency.",
                   "action": "Seasonal offers aur reminder emails."},
    "At-Risk":    {"emoji": "⚠️", "color": "#dc2626",
                   "desc": "Kaafi samay se koi purchase nahi — churn risk.",
                   "action": "Win-back campaign, personalised discount."},
}

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1200px;}
  h1, h2, h3 {letter-spacing: -.02em;}
  .hero {background: linear-gradient(120deg, #4f46e5 0%, #9333ea 100%);
         padding: 2rem 2.2rem; border-radius: 16px; color: #fff; margin-bottom: 1.6rem;}
  .hero h1 {margin: 0 0 .4rem 0; font-size: 2.1rem; color: #fff;}
  .hero p {margin: 0; opacity: .9; font-size: 1.02rem;}
  .rec-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px;
             padding: .9rem 1.1rem; margin-bottom: .6rem;
             display: flex; justify-content: space-between; align-items: center;}
  .rec-name {font-weight: 600;}
  .rec-score {font-size: .82rem; opacity: .7; white-space: nowrap; padding-left: 1rem;}
  .seg-card {border-radius: 14px; padding: 1.6rem 1.8rem; color: #fff;}
  .seg-card h2 {color: #fff; margin: 0 0 .3rem 0;}
  .seg-card p {margin: .2rem 0; opacity: .94;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Artifacts
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Models load ho rahe hain...")
def load_artifacts():
    needed = ["scaler.pkl", "kmeans.pkl", "cluster_labels.pkl", "recommendations.pkl"]
    missing = [f for f in needed if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if missing:
        return None, missing

    art = {}
    for f in needed:
        with open(os.path.join(MODEL_DIR, f), "rb") as fh:
            art[f.replace(".pkl", "")] = pickle.load(fh)

    dash_path = os.path.join(MODEL_DIR, "dashboard.pkl")
    if os.path.exists(dash_path):
        with open(dash_path, "rb") as fh:
            art["dashboard"] = pickle.load(fh)
    return art, []


art, missing = load_artifacts()

if art is None:
    st.error("### Models nahi mile")
    st.write("Ye files `models/` folder me honi chahiye:")
    st.code("\n".join(missing))
    st.write("Pehle training script chalao:")
    st.code('python train_models.py --data "online_retail.csv"', language="bash")
    st.stop()

PRODUCTS = sorted(art["recommendations"].keys())


def predict_segment(recency, frequency, monetary):
    x = np.log1p(np.array([[recency, frequency, monetary]], dtype=float))
    cluster = int(art["kmeans"].predict(art["scaler"].transform(x))[0])
    return cluster, art["cluster_labels"].get(cluster, f"Cluster {cluster}")


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛒 Shopper Spectrum")
    st.caption("Customer Segmentation & Product Recommendations")
    page = st.radio("Navigate", ["🎯 Product Recommender",
                                 "👤 Customer Segmentation",
                                 "📊 Data Insights",
                                 "ℹ️ About"], label_visibility="collapsed")
    st.divider()
    st.metric("Products in catalog", f"{len(PRODUCTS):,}")
    st.metric("Customer segments", len(set(art["cluster_labels"].values())))


# ----------------------------------------------------------------------
# 1. Recommender
# ----------------------------------------------------------------------
if page.startswith("🎯"):
    st.markdown("""<div class="hero"><h1>🎯 Product Recommender</h1>
    <p>Item-based collaborative filtering — jo customers ne saath me khareeda,
    unke purchase patterns se similar products.</p></div>""", unsafe_allow_html=True)

    c1, c2 = st.columns([3, 1])
    with c1:
        mode = st.radio("Input mode", ["Browse catalog", "Type product name"],
                        horizontal=True, label_visibility="collapsed")
        if mode == "Browse catalog":
            product = st.selectbox("Product", PRODUCTS,
                                   index=None, placeholder="Product dhundho...")
        else:
            typed = st.text_input("Product name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER")
            product = None
            if typed:
                key = typed.strip().upper()
                if key in art["recommendations"]:
                    product = key
                else:
                    close = difflib.get_close_matches(key, PRODUCTS, n=5, cutoff=0.4)
                    if close:
                        st.info("Exact match nahi mila. Shayad aap ye dhund rahe ho:")
                        product = st.radio("Did you mean", close, label_visibility="collapsed")
                    else:
                        st.warning("Is naam se koi product nahi mila. Spelling check karo "
                                   "ya 'Browse catalog' use karo.")
    with c2:
        st.write("")
        st.write("")
        go = st.button("Get Recommendations", type="primary", use_container_width=True)

    if go and not product:
        st.warning("Pehle ek product select karo.")
    elif go and product:
        recs = art["recommendations"].get(product, [])
        st.divider()
        st.markdown(f"#### Similar to: `{product}`")
        if not recs:
            st.info("Is product ke liye enough co-purchase data nahi hai.")
        else:
            for i, (name, score) in enumerate(recs[:5], 1):
                st.markdown(
                    f'<div class="rec-card"><span class="rec-name">{i}. {name}</span>'
                    f'<span class="rec-score">similarity {score:.3f}</span></div>',
                    unsafe_allow_html=True,
                )
            with st.expander("Similarity scores chart"):
                d = pd.DataFrame(recs[:5], columns=["Product", "Similarity"])
                fig = px.bar(d, x="Similarity", y="Product", orientation="h",
                             color="Similarity", color_continuous_scale="Purples")
                fig.update_layout(yaxis=dict(autorange="reversed"), height=280,
                                  margin=dict(l=0, r=0, t=10, b=0),
                                  coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------
# 2. Segmentation
# ----------------------------------------------------------------------
elif page.startswith("👤"):
    st.markdown("""<div class="hero"><h1>👤 Customer Segmentation</h1>
    <p>RFM values daalo — KMeans model batayega customer kis segment me aata hai.</p></div>""",
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)",
                              min_value=0, max_value=1000, value=30, step=1)
    frequency = c2.number_input("Frequency (number of purchases)",
                                min_value=1, max_value=500, value=5, step=1)
    monetary = c3.number_input("Monetary (total spend)",
                               min_value=0.0, max_value=500000.0, value=1500.0, step=100.0)

    if st.button("Predict Cluster", type="primary"):
        cid, label = predict_segment(recency, frequency, monetary)
        style = SEGMENT_STYLE.get(label, {"emoji": "🔹", "color": "#475569",
                                          "desc": "", "action": ""})
        st.markdown(
            f'<div class="seg-card" style="background:{style["color"]}">'
            f'<h2>{style["emoji"]} {label}</h2>'
            f'<p>{style["desc"]}</p>'
            f'<p><b>Suggested action:</b> {style["action"]}</p>'
            f'<p style="opacity:.75;font-size:.85rem">Cluster ID: {cid}</p></div>',
            unsafe_allow_html=True,
        )

        if "dashboard" in art:
            prof = art["dashboard"]["cluster_profile"]
            row = prof[prof["Cluster"] == cid]
            if not row.empty:
                r = row.iloc[0]
                st.markdown("##### Is segment ka average profile")
                a, b, c, d = st.columns(4)
                a.metric("Avg Recency", f"{r['Recency']:.0f} days",
                         f"{recency - r['Recency']:+.0f} vs input")
                b.metric("Avg Frequency", f"{r['Frequency']:.1f}",
                         f"{frequency - r['Frequency']:+.1f} vs input")
                c.metric("Avg Monetary", f"{r['Monetary']:,.0f}",
                         f"{monetary - r['Monetary']:+,.0f} vs input")
                d.metric("Customers", f"{int(r['Count']):,}")

    if "dashboard" in art:
        with st.expander("Saare segments ka comparison"):
            prof = art["dashboard"]["cluster_profile"].copy()
            st.dataframe(prof.round(1), use_container_width=True, hide_index=True)
            sample = art["dashboard"]["rfm_sample"].copy()
            sample["Segment"] = sample["Cluster"].map(art["cluster_labels"])
            fig = px.scatter_3d(sample, x="Recency", y="Frequency", z="Monetary",
                                color="Segment", opacity=0.65,
                                color_discrete_map={k: v["color"]
                                                    for k, v in SEGMENT_STYLE.items()})
            fig.update_traces(marker_size=3)
            fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------
# 3. Insights
# ----------------------------------------------------------------------
elif page.startswith("📊"):
    st.markdown("""<div class="hero"><h1>📊 Data Insights</h1>
    <p>Transaction dataset ka EDA summary.</p></div>""", unsafe_allow_html=True)

    if "dashboard" not in art:
        st.info("`models/dashboard.pkl` nahi mila — training script dobara chalao.")
        st.stop()

    d = art["dashboard"]
    k = d["kpis"]
    cols = st.columns(5)
    cols[0].metric("Revenue", f"{k['revenue']:,.0f}")
    cols[1].metric("Orders", f"{k['orders']:,}")
    cols[2].metric("Customers", f"{k['customers']:,}")
    cols[3].metric("Products", f"{k['products']:,}")
    cols[4].metric("Countries", f"{k['countries']:,}")
    st.caption(f"Period: {k['date_min']} – {k['date_max']}")
    st.divider()

    l, r = st.columns(2)
    with l:
        st.markdown("##### Top 10 products (by quantity)")
        fig = px.bar(d["top_products"], x="Quantity", y="Description",
                     orientation="h", color="Quantity",
                     color_continuous_scale="Purples")
        fig.update_layout(yaxis=dict(autorange="reversed", title=""), height=380,
                          margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with r:
        st.markdown("##### Top 10 countries (by revenue)")
        fig = px.bar(d["top_countries"], x="TotalPrice", y="Country",
                     orientation="h", color="TotalPrice",
                     color_continuous_scale="Blues")
        fig.update_layout(yaxis=dict(autorange="reversed", title=""), height=380,
                          margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Monthly revenue trend")
    fig = px.line(d["monthly_revenue"], x="Month", y="TotalPrice", markers=True)
    fig.update_traces(line_color="#7c3aed")
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title="", yaxis_title="Revenue")
    st.plotly_chart(fig, use_container_width=True)

    l, r = st.columns(2)
    with l:
        st.markdown("##### Elbow curve")
        fig = px.line(d["diagnostics"], x="k", y="inertia", markers=True)
        fig.update_traces(line_color="#7c3aed")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with r:
        st.markdown("##### Silhouette score")
        fig = px.line(d["diagnostics"], x="k", y="silhouette", markers=True)
        fig.update_traces(line_color="#16a34a")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Segment distribution")
    prof = d["cluster_profile"].copy()
    prof["Segment"] = prof["Cluster"].map(art["cluster_labels"])
    fig = px.pie(prof, names="Segment", values="Count", hole=0.5,
                 color="Segment",
                 color_discrete_map={k_: v["color"] for k_, v in SEGMENT_STYLE.items()})
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------
# 4. About
# ----------------------------------------------------------------------
else:
    st.markdown("""<div class="hero"><h1>ℹ️ About this project</h1>
    <p>Shopper Spectrum — E-commerce analytics ka end-to-end project.</p></div>""",
                unsafe_allow_html=True)

    st.markdown("""
**Problem.** Online retail transaction data se customers ko unke behaviour ke
hisaab se segment karna aur products ka recommendation engine banana.

**Approach.**

| Stage | Kya kiya |
|---|---|
| Cleaning | Missing CustomerID hataye, cancelled invoices (`C` se start) filter kiye, negative/zero quantity aur price nikaale, duplicates drop kiye |
| Feature engineering | Har customer ke liye Recency, Frequency, Monetary compute kiya |
| Scaling | `log1p` transform (skew kam karne ke liye) + StandardScaler |
| Clustering | KMeans; k ka selection Elbow method aur Silhouette score se |
| Labelling | Cluster centers ke RFM averages se automatic segment naming |
| Recommender | Item-based collaborative filtering, customer×product binary matrix par cosine similarity |

**Tech stack.** Python, pandas, NumPy, scikit-learn, Plotly, Streamlit.

**Files.**
- `train_models.py` — cleaning → RFM → clustering → similarity → artifacts
- `app.py` — ye Streamlit app
- `models/` — trained `.pkl` artifacts
    """)


st.divider()
st.caption("Shopper Spectrum · Built with Streamlit · Item-based CF + RFM KMeans")
