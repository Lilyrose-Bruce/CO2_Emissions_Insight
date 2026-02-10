import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from prophet.serialize import model_from_json
from co2insight.utils.ai_summary import generate_dynamic_summary

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

#CONFIG
st.set_page_config(
    page_title="CO₂ Emission Insight Dashboard",
    page_icon="🌍",
    layout="wide"
)

# HEADER
st.title("CO₂ Emissions Insight Dashboard")
st.markdown("""
Welcome to the **CO₂ Emission Insight Dashboard** 🌱  
This app combines forecasting, explainable AI, and generative summaries
to help understand emission trends across African countries.
""")

# LOAD DATA
@st.cache_data
def load_data():
    base = PROJECT_ROOT / "data"
    forecast_df = pd.read_csv(base / "processed" / "co2_emissions_forecast.csv")
    shap_country = pd.read_csv(base / "explain" / "country_shap.csv")
    return forecast_df, shap_country

forecast_df, shap_df = load_data()

# SIDEBAR - Country Selection
st.sidebar.header("🌍 Select a Country")
countries = sorted(forecast_df["country"].unique())
selected_country = st.sidebar.selectbox("Choose a country:", countries)
forecast_horizon = st.sidebar.slider("Year",2021,2022,2023,2024,2025)

#LOAD MODEL
model_path = PROJECT_ROOT / "models" / "prophet" / f"{selected_country}_prophet.json"
if model_path.exists():
    with open(model_path,"r") as fin:
        model_json = fin.read()
        model = model_from_json(model_json)
else:
    st.error(f"No model found for {selected_country}")
    st.stop()

#FORECAST DYNAMICALLY
future = model.make_future_dataframe(periods = forecast_horizon,freq = 'YS')
forecast = model.predict(future)
forecast["country"] = selected_country
forecast["predicted_co2_emission_including_lucf(mt)"] = forecast["yhat"]

# FILTER DATA
country_shap = shap_df[shap_df["country"] == selected_country]

# MAIN CONTENT
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"📈 Forecasted CO₂ Emissions — {selected_country}")
    fig1 = px.line(
        forecast, x="ds", y="yhat",
        title=f"{selected_country} CO₂ Emissions Forecast: ({forecast_horizon} years ahead)",
        labels={"ds": "Year", "yhat": "Predicted CO₂ Emission"}
        )
    st.plotly_chart(fig1, width="content")

with col2:
    st.subheader("🔍 Top Emission Drivers (SHAP)")
    fig2 = px.bar(
        country_shap.sort_values("abs_shap", ascending=True),
        x="abs_shap",
        y="feature",
        orientation="h",
        title="Feature Importance for " + selected_country,
        labels={"abs_shap": "Mean |SHAP| Value", "feature": "Feature"},
    )
    st.plotly_chart(fig2, width="content")

#AI SUMMARY
st.markdown("---")
st.subheader(f"🧠 AI-Generated Summary for {selected_country}")

with st.spinner("Generating AI insight..."):
    ai_summary = generate_dynamic_summary(selected_country,forecast,country_shap)

st.write(ai_summary)

# FOOTER
st.markdown("---")
st.caption("Built with ❤️ by Lilyrose — CO₂ Emission Insight Project (2025)")
