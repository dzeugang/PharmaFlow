import os
import sys

# ✅ Fix robuste: rendre le dossier racine importable (src.*)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.express as px

from src.io import load_table, make_fake_data
from src.cleaning import clean_sales, clean_stock, clean_products
from src.pipeline import run_pipeline

st.set_page_config(page_title="PharmaFlow", layout="wide")
st.title("PharmaFlow — Prévisions & Optimisation Stock")

with st.sidebar:
    st.header("Paramètres")
    mode = st.radio("Mode", ["Fake data (démo)", "Importer fichiers"])
    lead_time = st.slider("Lead time (jours)", 3, 30, 7)
    horizon = st.slider("Horizon prévision (jours)", 7, 90, 30)
    top_n = st.slider("Top N produits", 5, 100, 20)

if mode == "Importer fichiers":
    sales_file = st.sidebar.file_uploader("Ventes (CSV/Excel)", type=["csv", "xlsx", "xls"])
    stock_file = st.sidebar.file_uploader("Stock (CSV/Excel)", type=["csv", "xlsx", "xls"])
    prod_file = st.sidebar.file_uploader("Produits (optionnel)", type=["csv", "xlsx", "xls"])

    if not sales_file or not stock_file:
        st.info("Charge au minimum Ventes + Stock, ou passe en Fake data.")
        st.stop()

    sales = load_table(sales_file)
    stock = load_table(stock_file)
    products = (
        load_table(prod_file)
        if prod_file
        else pd.DataFrame({"produit_id": stock["produit_id"].astype(str).unique()})
    )
else:
    sales, stock, products = make_fake_data()

sales = clean_sales(sales)
stock = clean_stock(stock)
products = clean_products(products)

daily, forecast, metrics, kpi = run_pipeline(sales, stock, horizon=horizon, lead_time=lead_time)
kpi = kpi.merge(products, on="produit_id", how="left")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Stock total", int(stock["quantite_stock"].sum()))
col2.metric("Risque rupture", int(kpi["rupture_risque"].sum()))
col3.metric("Risque surstock", int(kpi["surstock_risque"].sum()))
col4.metric(
    "MAPE",
    f"{metrics.get('mape_valid_global', float('nan')):.2f}" if "mape_valid_global" in metrics else "n/a",
)

st.subheader("Produits prioritaires")
# ✅ Fix warning Streamlit: remplacer use_container_width
st.dataframe(kpi.head(top_n), width="stretch")

st.subheader("Courbe ventes vs prévision")
pid = st.selectbox("Produit", options=sorted(daily["produit_id"].unique()))
hist = daily[daily["produit_id"] == pid][["date", "quantite"]].rename(columns={"quantite": "ventes"})
fut = forecast[forecast["produit_id"] == pid][["date", "yhat"]].rename(columns={"yhat": "prevision"})

fig = px.line(hist, x="date", y="ventes", title=f"Ventes - {pid}")
if not fut.empty:
    fig2 = px.line(fut, x="date", y="prevision")
    for tr in fig2.data:
        fig.add_trace(tr)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Export")
c1, c2, c3 = st.columns(3)
with c1:
    st.download_button("KPI (CSV)", kpi.to_csv(index=False).encode("utf-8"), file_name="kpi.csv")
with c2:
    st.download_button("Prévisions (CSV)", forecast.to_csv(index=False).encode("utf-8"), file_name="forecast.csv")
with c3:
    st.download_button("Ventes agrégées (CSV)", daily.to_csv(index=False).encode("utf-8"), file_name="daily_sales.csv")