# RetailIQ: Customer Intelligence on Real E-commerce Data

End-to-end customer analytics on the real **Online Retail** dataset (UK e-commerce, 541,909 transactions, Dec 2010 - Dec 2011): customer segmentation, repurchase prediction, and product affinity, delivered as an interactive Streamlit dashboard.

## Key results

| Item | Result |
|---|---|
| Data after cleaning | 397,884 transactions, 4,338 customers |
| Customer segments (RFM + K-Means) | 4 segments; top segment (716 customers) drives about 65% of revenue |
| 90-day repurchase model (ROC-AUC) | 0.73 vs 0.68 for a recency-only baseline |
| Accuracy / Precision / Recall | 66.8% / 74.5% / 63.6% |

## What the project does

1. Cleans the data (removes cancellations, missing customer IDs, invalid prices and quantities).
2. Builds RFM (recency, frequency, monetary) features and segments customers with K-Means.
3. Predicts whether a customer buys again in the next 90 days, using only behavior before the cutoff date to prevent data leakage.
4. Finds products that are often bought together with market-basket lift analysis.
5. Presents everything in a 4-tab dashboard with a downloadable win-back customer list.

## Dashboard tabs

Executive Overview, Customer Segments, Repurchase Prediction, Product Affinity.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Plotly, Streamlit.

## Run locally

```
pip install -r requirements.txt
python download_data.py
python pipeline.py
streamlit run app.py
```

`download_data.py` downloads the dataset (about 45 MB), which is not stored in this repo because of its size. The `outputs/` folder already contains the trained results, so `streamlit run app.py` also works right away.

## Notes and limitations

- The repurchase model's ROC-AUC (0.73) is modest, which is expected for predicting purchases from transaction history alone.
- I used 4 segments for business usefulness, although the silhouette score was highest at 2 clusters.
