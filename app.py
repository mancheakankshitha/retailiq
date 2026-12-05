import json, joblib, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st

st.set_page_config(page_title="RetailIQ | Customer Intelligence", page_icon="🛒", layout="wide")
st.markdown("""<style>.block-container{padding-top:1.4rem}
.hero{background:linear-gradient(120deg,#0f766e,#2563eb);padding:24px 30px;border-radius:16px;color:#fff;margin-bottom:16px}
.hero h1{margin:0;font-size:2rem}.hero p{margin:4px 0 0;opacity:.92}
div[data-testid="stMetric"]{background:#f8fafc;border:1px solid #e2e8f0;padding:14px;border-radius:12px}
div[data-testid="stMetric"] *{color:#0f172a !important}</style>""", unsafe_allow_html=True)

M = json.load(open("outputs/metrics.json")); model = joblib.load("outputs/model.joblib")
cu = pd.read_csv("outputs/customers.csv"); mo = pd.read_csv("outputs/monthly.csv"); ct = pd.read_csv("outputs/countries.csv"); pairs = pd.read_csv("outputs/pairs.csv")
SEG = ["Champions", "Loyal Customers", "At Risk", "Lost / Hibernating"]; COL = dict(zip(SEG, ["#16a34a", "#2563eb", "#f59e0b", "#dc2626"]))

st.markdown(f"""<div class="hero"><h1>🛒 RetailIQ</h1><p>E-commerce customer intelligence on {M['n_rows']:,} real transactions
({M['start']} → {M['end']}): RFM segmentation · 90-day repurchase prediction · product affinity</p></div>""", unsafe_allow_html=True)
t1, t2, t3, t4 = st.tabs(["📊 Executive Overview", "👥 Customer Segments", "🎯 Repurchase Prediction", "🧺 Product Affinity"])

with t1:
    c = st.columns(4); rev = cu.monetary.sum()
    c[0].metric("Revenue", f"£{rev/1e6:.2f}M"); c[1].metric("Customers", f"{len(cu):,}")
    c[2].metric("Avg order value", f"£{(rev/cu.frequency.sum()):.0f}"); c[3].metric("Top-20% customers' revenue share", f"{cu.monetary.nlargest(int(len(cu)*.2)).sum()/rev:.0%}")
    a, b = st.columns([3, 2])
    mo = mo[mo.month != M["end"][:7]]  # last month is partial (data ends 9 Dec 2011)
    f = go.Figure([go.Bar(x=mo.month, y=mo.revenue, name="Revenue", marker_color="#0f766e"), go.Scatter(x=mo.month, y=mo.customers, name="Active customers", yaxis="y2", line=dict(color="#f59e0b", width=3))])
    a.plotly_chart(f.update_layout(title="Monthly revenue & active customers (Dec 2011 excluded: partial month)", yaxis2=dict(overlaying="y", side="right"), legend=dict(orientation="h")), use_container_width=True)
    b.plotly_chart(px.bar(ct[::-1], x="Revenue", y="Country", orientation="h", title="Top 10 countries by revenue"), use_container_width=True)

with t2:
    g = cu.groupby("segment").agg(customers=("CustomerID", "count"), revenue=("monetary", "sum"), recency=("recency", "mean"), frequency=("frequency", "mean"), aov=("avg_order_value", "mean")).reindex(SEG).reset_index()
    g["revenue_share"] = g.revenue / g.revenue.sum()
    a, b = st.columns(2)
    a.plotly_chart(px.pie(g, names="segment", values="customers", hole=.5, color="segment", color_discrete_map=COL, title="Customers by segment"), use_container_width=True)
    b.plotly_chart(px.bar(g, x="segment", y="revenue_share", color="segment", color_discrete_map=COL, text_auto=".0%", title="Share of revenue by segment").update_layout(showlegend=False, yaxis_tickformat=".0%"), use_container_width=True)
    s = cu.sample(min(2500, len(cu)), random_state=1)
    st.plotly_chart(px.scatter(s, x="recency", y="monetary", size="frequency", color="segment", color_discrete_map=COL, log_y=True, title="Recency vs monetary value (bubble = order frequency)", opacity=.7), use_container_width=True)
    g["revenue_share"] = (g.revenue_share * 100).round(1); g["revenue"] = g.revenue.round(0)
    st.dataframe(g.round(1).rename(columns={"aov": "avg_order_value", "revenue_share": "revenue_share_%"}), use_container_width=True, hide_index=True)
    st.info(f"KMeans (k=4) on log-scaled RFM. Silhouette by k: {M['silhouette']}. k=4 chosen for actionable business segments.")

with t3:
    c = st.columns(5)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1", "roc_auc"]): col.metric(k.replace("_", " ").upper(), f"{M[k]:.3f}")
    st.caption(f"Task: predict whether a customer buys again in the next 90 days (features up to {M['cutoff']}, outcome measured after). Best model: **{M['best_model']}** · "
               f"naive 'recent = loyal' baseline AUC {M['baseline_auc']:.3f} → model AUC {M['roc_auc']:.3f}")
    a, b = st.columns(2)
    a.plotly_chart(go.Figure([go.Scatter(x=M["fpr"], y=M["tpr"], fill="tozeroy", name="Model"), go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="Random")]).update_layout(title="ROC curve", xaxis_title="FPR", yaxis_title="TPR"), use_container_width=True)
    imp = pd.DataFrame(M["importance"], columns=["feature", "importance"])
    b.plotly_chart(px.bar(imp[::-1], x="importance", y="feature", orientation="h", title="Feature importance (permutation, ΔAUC)"), use_container_width=True)
    st.subheader("Try a customer")
    a, b, c, d = st.columns(4)
    r = a.slider("Days since last order", 0, 400, 30); fr = b.slider("Number of orders", 1, 50, 4)
    aov = c.slider("Avg order value (£)", 20, 1500, 300); npd = d.slider("Distinct products bought", 1, 300, 40)
    ten = a.slider("Customer tenure (days)", 0, 400, 200); ipo = b.slider("Items per order", 1, 500, 100)
    x = pd.DataFrame([dict(recency=r, frequency=fr, monetary=fr * aov, n_products=npd, tenure=max(ten, r), avg_order_value=aov, items_per_order=ipo)])[["recency","frequency","monetary","n_products","tenure","avg_order_value","items_per_order"]]
    p = float(model.predict_proba(x)[0, 1])
    c.plotly_chart(go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 34}}, title={"text": "Probability of buying in next 90 days"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#0f766e"}})).update_layout(height=300, margin=dict(t=70, b=10, l=40, r=40)), use_container_width=True)
    st.subheader("Win-back list: valuable customers likely to lapse")
    wb = cu[(cu.repurchase_prob < M["threshold"]) & (cu.monetary > cu.monetary.median())].sort_values("monetary", ascending=False)[["CustomerID", "segment", "recency", "frequency", "monetary", "repurchase_prob"]].round(2)
    st.dataframe(wb.head(25), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download full win-back list", wb.to_csv(index=False), "winback_customers.csv")

with t4:
    st.caption("Market-basket analysis on UK baskets (top 120 products). Lift > 1 means items are bought together more often than chance.")
    pairs["pair"] = pairs.item_a.str.title() + "  +  " + pairs.item_b.str.title()
    st.plotly_chart(px.bar(pairs.head(15)[::-1], x="lift", y="pair", orientation="h", color="baskets", title="Top product pairs by lift").update_layout(height=550), use_container_width=True)
    st.dataframe(pairs.drop(columns="pair"), use_container_width=True, hide_index=True)
