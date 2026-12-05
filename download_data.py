"""Downloads the real UCI/Kaggle 'Online Retail' dataset (541,909 transactions, UK e-commerce, 2010-2011)."""
import os, urllib.request
os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/master/data/retail-data/all/online-retail-dataset.csv"
print("Downloading (~45 MB)..."); urllib.request.urlretrieve(url, "data/online_retail.csv"); print("Saved data/online_retail.csv")
