# src/pipeline.py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from .features import daily_aggregate, add_time_features
from .kpi import compute_kpis


def train_and_forecast(daily: pd.DataFrame, horizon_days: int = 30):
    df = daily.sort_values(["produit_id", "date"]).copy()

    # Garder uniquement produits avec historique suffisant
    counts = df.groupby("produit_id")["date"].nunique()
    good = counts[counts >= 60].index
    df = df[df["produit_id"].isin(good)].copy()

    if df.empty:
        return pd.DataFrame(columns=["date", "produit_id", "yhat"]), {
            "note": "Historique insuffisant"
        }

    max_date = df["date"].max()
    cutoff = max_date - pd.Timedelta(days=14)

    train = df[df["date"] <= cutoff]
    valid = df[df["date"] > cutoff]

    cat = ["produit_id", "dow", "month", "week"]
    num = ["t"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", "passthrough", num),
        ]
    )

    model = Pipeline(steps=[
        ("pre", pre),
        ("reg", Ridge(alpha=1.0))
    ])

    model.fit(train[cat + num], train["quantite"])

    metrics = {"model": "ridge"}

    # Validation simple MAPE
    if len(valid) > 0:
        y_pred = model.predict(valid[cat + num])
        y_true = valid["quantite"].to_numpy()
        denom = np.maximum(1.0, np.abs(y_true))
        metrics["mape_valid_global"] = float(np.mean(np.abs(y_true - y_pred) / denom))

    # Prévision future
    future_dates = pd.date_range(
        start=max_date + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D"
    )

    products = df["produit_id"].unique()
    t0 = df["date"].min()

    future_rows = []
    for pid in products:
        for d in future_dates:
            future_rows.append([
                d,
                pid,
                d.dayofweek,
                d.month,
                int(d.isocalendar().week),
                (d - t0).days
            ])

    future = pd.DataFrame(
        future_rows,
        columns=["date", "produit_id", "dow", "month", "week", "t"]
    )

    future["yhat"] = np.clip(
        model.predict(future[cat + num]),
        0,
        None
    )

    return future[["date", "produit_id", "yhat"]], metrics


def run_pipeline(sales: pd.DataFrame, stock: pd.DataFrame, horizon: int, lead_time: int):
    # 1) Agrégation quotidienne
    daily = daily_aggregate(sales)

    # 2) Ajout features temporelles
    daily = add_time_features(daily)

    # 3) Forecast
    forecast, metrics = train_and_forecast(daily, horizon_days=horizon)

    # 4) KPI Stock
    kpi = compute_kpis(
        sales,
        stock,
        forecast,
        lead_time_days=lead_time,
        lookback_days=30
    )

    return daily, forecast, metrics, kpi