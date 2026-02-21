# src/kpi.py
import numpy as np
import pandas as pd

def compute_kpis(sales: pd.DataFrame, stock: pd.DataFrame, forecast: pd.DataFrame, lead_time_days: int = 7, lookback_days: int = 30):
    latest_date = sales["date"].max()
    window_start = latest_date - pd.Timedelta(days=lookback_days)

    sales_w = sales[(sales["date"] > window_start) & (sales["date"] <= latest_date)].copy()
    sales_sum = sales_w.groupby("produit_id", as_index=False)["quantite"].sum().rename(columns={"quantite": "ventes_30j"})
    avg_daily = sales_sum.copy()
    avg_daily["demande_jour"] = avg_daily["ventes_30j"] / float(lookback_days)

    df = stock[["produit_id","quantite_stock"]].merge(avg_daily[["produit_id","demande_jour"]], on="produit_id", how="left")
    df["demande_jour"] = df["demande_jour"].fillna(0.0)

    if not forecast.empty:
        f_cut = forecast[forecast["date"] <= (latest_date + pd.Timedelta(days=lead_time_days))]
        f_sum = f_cut.groupby("produit_id", as_index=False)["yhat"].sum().rename(columns={"yhat": "demande_prev_lt"})
        df = df.merge(f_sum, on="produit_id", how="left")
    else:
        df["demande_prev_lt"] = np.nan

    df["demande_prev_lt"] = df["demande_prev_lt"].fillna(df["demande_jour"] * lead_time_days)
    df["couverture_jours"] = np.where(df["demande_jour"] > 0, df["quantite_stock"] / df["demande_jour"], np.inf)

    df["rupture_risque"] = df["quantite_stock"] < df["demande_prev_lt"]
    df["surstock_risque"] = df["couverture_jours"] > 90

    df = df.merge(sales_sum, on="produit_id", how="left")
    df["ventes_30j"] = df["ventes_30j"].fillna(0)
    df["rotation_30j"] = np.where(df["quantite_stock"] > 0, df["ventes_30j"] / df["quantite_stock"], np.nan)

    df["priorite"] = (df["rupture_risque"].astype(int) * 2) + (df["surstock_risque"].astype(int) * 1)
    return df.sort_values(["priorite", "couverture_jours"], ascending=[False, True])
