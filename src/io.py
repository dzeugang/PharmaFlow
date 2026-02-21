# src/io.py
from __future__ import annotations
import pandas as pd
import numpy as np

CANONICAL_MAP = {
    "Date": "date",
    "Produit_ID": "produit_id",
    "Quantité": "quantite",
    "Prix": "prix",
    "Région": "region",
    "Quantité_Stock": "quantite_stock",
    "Date_Entrée": "date_entree",
    "Date_Péremption": "date_peremption",
}

def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={c: CANONICAL_MAP.get(c, c) for c in df.columns})
    df.columns = [c.lower() for c in df.columns]
    return df

def load_table(file, sheet_name: str | None = None) -> pd.DataFrame:
    name = getattr(file, "name", str(file)).lower()
    if name.endswith(".csv"):
        df = pd.read_csv(file)
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(file, sheet_name=sheet_name)
    else:
        raise ValueError("Format non supporté. Utilise CSV ou Excel.")
    return _canonicalize_columns(df)

def make_fake_data(n_products: int = 30, n_days: int = 365, start_date: str = "2024-01-01", seed: int = 42):
    rng = np.random.default_rng(seed)
    start = pd.to_datetime(start_date)
    dates = pd.date_range(start=start, periods=n_days, freq="D")

    products = pd.DataFrame({
        "produit_id": [f"P{str(i).zfill(3)}" for i in range(1, n_products + 1)],
        "nom": [f"Produit {i}" for i in range(1, n_products + 1)],
        "categorie": rng.choice(["Antalgique", "Antibiotique", "Antipaludéen", "Vitamines"], size=n_products)
    })

    regions = ["Centre", "Littoral", "Ouest", "Nord"]
    rows = []
    for pid in products["produit_id"]:
        base = rng.integers(5, 60)
        trend = rng.normal(0.0005, 0.001)
        season_amp = rng.uniform(0.05, 0.25)
        noise = rng.uniform(0.2, 0.6)
        for t, d in enumerate(dates):
            weekly = 1.0 + 0.1 * np.sin(2 * np.pi * (d.dayofweek / 7))
            yearly = 1.0 + season_amp * np.sin(2 * np.pi * (d.dayofyear / 365))
            mu = base * (1 + trend * t) * weekly * yearly
            q = max(0, int(rng.normal(mu, noise * mu)))
            if q > 0:
                rows.append([d, pid, q, float(rng.uniform(500, 5000)), rng.choice(regions)])

    sales = pd.DataFrame(rows, columns=["date", "produit_id", "quantite", "prix", "region"])

    stock = products[["produit_id"]].copy()
    stock["quantite_stock"] = rng.integers(0, 800, size=n_products)
    today = pd.Timestamp.today().normalize()
    stock["date_entree"] = today
    stock["date_peremption"] = today + pd.to_timedelta(rng.integers(60, 720, size=n_products), unit="D")


    return sales, stock, products
