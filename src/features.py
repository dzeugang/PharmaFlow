# src/features.py
import pandas as pd

def daily_aggregate(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.groupby(["date", "produit_id"], as_index=False)["quantite"].sum()
    return df.sort_values(["produit_id", "date"])

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["t"] = (df["date"] - df["date"].min()).dt.days
    return df
