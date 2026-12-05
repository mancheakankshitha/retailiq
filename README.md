# RetailIQ: Customer Intelligence on Real E-commerce Data
Dataset: UCI/Kaggle "Online Retail" (541,909 transactions, 4,338 customers after cleaning).
Pipeline: cleaning -> RFM + KMeans segmentation -> 90-day repurchase model (LogReg/RF/GB, 5-fold CV) -> market-basket lift -> Streamlit dashboard.

## Run in VS Code
pip install -r requirements.txt
python download_data.py      # or save Kaggle's 'Online Retail' CSV as data/online_retail.csv (latin-1 encoded)
python pipeline.py           # prints metrics, writes outputs/
streamlit run app.py
