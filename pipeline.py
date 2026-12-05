"""RetailIQ pipeline: clean -> RFM segmentation (KMeans) -> 90-day repurchase model -> market basket -> save outputs."""
import json, os, joblib, numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if not os.path.exists("data/online_retail.csv"):
    import download_data  # noqa
os.makedirs("outputs", exist_ok=True)
raw = pd.read_csv("data/online_retail.csv", encoding="latin-1")
raw["InvoiceDate"] = pd.to_datetime(raw.InvoiceDate, format="%m/%d/%Y %H:%M")
n_raw = len(raw)
df = raw.dropna(subset=["CustomerID"])
df = df[~df.InvoiceNo.astype(str).str.startswith("C") & (df.Quantity > 0) & (df.UnitPrice > 0)].copy()
df["CustomerID"] = df.CustomerID.astype(int); df["Revenue"] = df.Quantity * df.UnitPrice
end = df.InvoiceDate.max(); print(f"Rows: {n_raw:,} -> {len(df):,} after cleaning | customers: {df.CustomerID.nunique():,} | {df.InvoiceDate.min().date()} to {end.date()}")

def features(d, asof):
    g = d.groupby("CustomerID")
    f = pd.DataFrame({"recency": (asof - g.InvoiceDate.max()).dt.days, "frequency": g.InvoiceNo.nunique(), "monetary": g.Revenue.sum(),
                      "n_products": g.StockCode.nunique(), "tenure": (asof - g.InvoiceDate.min()).dt.days, "total_items": g.Quantity.sum()})
    f["avg_order_value"] = f.monetary / f.frequency; f["items_per_order"] = f.total_items / f.frequency
    return f.drop(columns="total_items")

# ---------- 1. RFM segmentation ----------
snap = end + pd.Timedelta(days=1); rfm = features(df, snap)
X = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))
from sklearn.metrics import silhouette_score
sil = {k: round(silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X), sample_size=3000, random_state=42), 3) for k in range(2, 7)}
K = 4; km = KMeans(K, n_init=10, random_state=42).fit(X); rfm["cluster"] = km.labels_
c = rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
order = (c.monetary.rank() + c.frequency.rank() + (-c.recency).rank()).sort_values(ascending=False).index
names = dict(zip(order, ["Champions", "Loyal Customers", "At Risk", "Lost / Hibernating"]))
rfm["segment"] = rfm.cluster.map(names)
print("Silhouette by k:", sil); print(rfm.groupby("segment").agg(customers=("monetary", "size"), revenue=("monetary", "sum")).round(0))

# ---------- 2. 90-day repurchase prediction ----------
cut = end - pd.Timedelta(days=90)
past, fut = df[df.InvoiceDate < cut], df[df.InvoiceDate >= cut]
Xf = features(past, cut); y = Xf.index.isin(fut.CustomerID.unique()).astype(int)
Xtr, Xte, ytr, yte = train_test_split(Xf, y, test_size=.25, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
cands = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
         "Random Forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42),
         "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=.05, random_state=42)}
cvs = {n: round(cross_val_score(m, Xtr, ytr, cv=cv, scoring="roc_auc").mean(), 4) for n, m in cands.items()}; print("CV AUC:", cvs)
best = max(cvs, key=cvs.get); model = cands[best].fit(Xtr, ytr); p = model.predict_proba(Xte)[:, 1]
ths = np.linspace(.2, .9, 71); th = float(ths[np.argmax([recall_score(yte, p >= t) + recall_score(1 - yte, p < t) for t in ths])])  # Youden J (balanced)
pr = (p >= th).astype(int); pr = (p >= th).astype(int)
fpr, tpr, _ = roc_curve(yte, p); pi = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=42)
base_auc = roc_auc_score(yte, -Xte.recency)  # naive baseline: "recent buyers will return"
M = dict(best_model=best, threshold=round(th, 2), accuracy=round(accuracy_score(yte, pr), 4), precision=round(precision_score(yte, pr), 4),
         recall=round(recall_score(yte, pr), 4), f1=round(f1_score(yte, pr), 4), roc_auc=round(roc_auc_score(yte, p), 4),
         baseline_auc=round(base_auc, 4), cv_auc=cvs, silhouette=sil, repeat_rate=round(float(y.mean()), 3),
         fpr=fpr[::max(1, len(fpr) // 150)].tolist(), tpr=tpr[::max(1, len(tpr) // 150)].tolist(),
         importance=sorted([(a, round(float(b), 4)) for a, b in zip(Xf.columns, pi.importances_mean)], key=lambda t: -t[1]),
         n_rows=len(df), n_customers=int(df.CustomerID.nunique()), start=str(df.InvoiceDate.min().date()), end=str(end.date()), cutoff=str(cut.date()))
print({k: M[k] for k in ["best_model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "baseline_auc"]}); print(M["importance"][:4])
rfm["repurchase_prob"] = model.predict_proba(features(df, end)[Xf.columns].reindex(rfm.index))[:, 1]
rfm.reset_index().to_csv("outputs/customers.csv", index=False); joblib.dump(model, "outputs/model.joblib")

# ---------- 3. Market basket (UK, top-120 products) ----------
uk = df[df.Country == "United Kingdom"]; top = uk.groupby("Description").InvoiceNo.nunique().nlargest(120).index
B = (uk[uk.Description.isin(top)].assign(v=1).pivot_table(index="InvoiceNo", columns="Description", values="v", aggfunc="max", fill_value=0)).astype(float)
co = B.T.values @ B.values; N = len(B); sup = np.diag(co) / N; rows = []
for i, a in enumerate(B.columns):
    for j, b in enumerate(B.columns):
        if i < j and co[i, j] >= 50: rows.append((a, b, int(co[i, j]), co[i, j] / co[i, i], (co[i, j] / N) / (sup[i] * sup[j])))
pd.DataFrame(rows, columns=["item_a", "item_b", "baskets", "confidence_a_to_b", "lift"]).sort_values("lift", ascending=False).head(40).round(3).to_csv("outputs/pairs.csv", index=False)

# ---------- 4. Trends ----------
df["month"] = df.InvoiceDate.dt.to_period("M").astype(str)
df.groupby("month").agg(revenue=("Revenue", "sum"), orders=("InvoiceNo", "nunique"), customers=("CustomerID", "nunique")).reset_index().to_csv("outputs/monthly.csv", index=False)
df.groupby("Country").Revenue.sum().nlargest(10).reset_index().to_csv("outputs/countries.csv", index=False)
json.dump(M, open("outputs/metrics.json", "w")); print("Done.")
