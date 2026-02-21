# src/cleaning.py
import pandas as pd

def _need(df: pd.DataFrame, cols: list[str], name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: colonnes manquantes: {missing}")

def clean_sales(sales: pd.DataFrame) -> pd.DataFrame:
    sales = sales.copy()
    _need(sales, ["date", "produit_id", "quantite"], "Ventes")
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    sales = sales.dropna(subset=["date", "produit_id", "quantite"])
    sales["produit_id"] = sales["produit_id"].astype(str)
    sales["quantite"] = pd.to_numeric(sales["quantite"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    if "prix" in sales.columns:
        sales["prix"] = pd.to_numeric(sales["prix"], errors="coerce")
    if "region" in sales.columns:
        sales["region"] = sales["region"].astype(str)
    return sales

def clean_stock(stock: pd.DataFrame) -> pd.DataFrame:
    stock = stock.copy()
    _need(stock, ["produit_id", "quantite_stock"], "Stock")
    stock["produit_id"] = stock["produit_id"].astype(str)
    stock["quantite_stock"] = pd.to_numeric(stock["quantite_stock"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    return stock

def clean_products(products: pd.DataFrame) -> pd.DataFrame:
    products = products.copy()
    if "produit_id" not in products.columns:
        products = pd.DataFrame({"produit_id": []})
    products["produit_id"] = products["produit_id"].astype(str)
    return products
