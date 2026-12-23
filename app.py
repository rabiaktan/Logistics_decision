\
import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px

from core import IRPData
from optimizer import compare_algorithms, pareto_mask, summary_table

st.set_page_config(page_title="IRP/VMI + CO₂ — Çok Amaçlı Karşılaştırma (PLUS)", layout="wide")
st.title("IRP/VMI + CO₂ — Çok Amaçlı Optimizasyon (Karşılaştırma: NSGA-II, SPEA2, NSGA-III, MOEA/D, Random)")

colA, colB = st.columns(2)
with colA:
    customers_file = st.file_uploader("Müşteri verisi (customers.csv)", type=["csv"])
    fleet_file = st.file_uploader("Filo verisi (fleet.csv)", type=["csv"])
with colB:
    params_file = st.file_uploader("Parametreler (params.json)", type=["json"])

if st.checkbox("Örnek veriyi yükle (sample_data/)", value=True) and not (customers_file and fleet_file and params_file):
    customers = pd.read_csv("sample_data/customers.csv")
    fleet = pd.read_csv("sample_data/fleet.csv")
    with open("sample_data/params.json","r",encoding="utf-8") as f:
        params = json.load(f)
else:
    if not customers_file or not fleet_file or not params_file:
        st.info("Lütfen örneği kullanın veya üç dosyayı da yükleyin.")
        st.stop()
    customers = pd.read_csv(customers_file)
    fleet = pd.read_csv(fleet_file)
    params = json.load(params_file)

periods = int(params.get("periods", 5))
holding = float(params.get("holding_cost_per_unit_per_period", 0.8))
ef = float(params.get("emission_factor_g_per_km", 190.0))
depot = (float(params.get("depot", {}).get("x", 0.0)), float(params.get("depot", {}).get("y", 0.0)))

st.sidebar.header("Optimizasyon Ayarları")
pop = st.sidebar.slider("Popülasyon", 20, 400, int(params.get("population", 120)), step=10)
gens = st.sidebar.slider("İterasyon (nesil)", 10, 300, int(params.get("max_generations", 80)), step=10)
seed = st.sidebar.number_input("Rastgele tohum", value=int(params.get("random_seed", 42)), step=1)

st.sidebar.header("Algoritmalar")
algos = st.sidebar.multiselect(
    "Seç (pymoo kurulmazsa ileri algoritmalar atlanır)",
    ["Random","NSGA-II","SPEA2","NSGA-III","MOEA/D"],
    default=["Random","NSGA-II","SPEA2","NSGA-III","MOEA/D"]
)

st.subheader("Veri")
st.dataframe(customers.head(8))
st.dataframe(fleet)

irp = IRPData(
    depot=depot,
    customers=customers,
    fleet=fleet,
    periods=periods,
    holding_cost_per_unit_per_period=holding,
    emission_factor_g_per_km=ef
)

if st.button("Çalıştır"):
    with st.spinner("Optimizasyonlar çalıştırılıyor..."):
        df = compare_algorithms(irp, algos, pop, gens, seed)

    if df.empty:
        st.error("Hiç sonuç oluşmadı. 'Random' ile tekrar deneyin veya pymoo kurulumunu kontrol edin.")
        st.stop()

    # Global Pareto
    mask = pareto_mask(df)
    pareto = df.loc[mask].copy()

    st.success(f"Toplam {df.shape[0]} çözüm üretildi. Global Pareto seti: {pareto.shape[0]} çözüm.")

    c1, c2 = st.columns(2)
    with c1:
        fig_all = px.scatter_3d(df, x="transport_cost", y="inventory_cost", z="co2_kg",
                                color="algo", opacity=0.75, title="Tüm Çözümler (3D)")
        st.plotly_chart(fig_all, use_container_width=True)
    with c2:
        fig_p = px.scatter_3d(pareto, x="transport_cost", y="inventory_cost", z="co2_kg",
                              color="algo", symbol="algo", title="Global Pareto (3D)")
        st.plotly_chart(fig_p, use_container_width=True)

    st.subheader("Ayrıntılı Karşılaştırma Tablosu")
    summary = summary_table(df)
    st.dataframe(summary)

    st.download_button("Tüm Sonuçlar (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="results_all_algos.csv", mime="text/csv")
    st.download_button("Global Pareto (CSV)", pareto.to_csv(index=False).encode("utf-8"),
                       file_name="global_pareto.csv", mime="text/csv")
else:
    st.info("Sol menüden algoritmaları seçin ve 'Çalıştır' düğmesine basın.")
