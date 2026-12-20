"""
app.py
Streamlit app for Car Price Prediction.
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

# ---------- Load model & meta ----------
@st.cache_resource
def load_artifacts():
    if not os.path.exists("car_model.pkl") or not os.path.exists("model_meta.pkl"):
        st.error("⚠️ Model files not found! Run `python generate_data.py` then `python train_model.py` first.")
        st.stop()
    model = joblib.load("car_model.pkl")
    meta = joblib.load("model_meta.pkl")
    return model, meta

model, meta = load_artifacts()

st.title("🚗 Car Price Prediction System")
st.markdown("Enter car details to get an estimated price.")
st.divider()

# ---------- Inputs ----------
col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand", meta["brands"])
    year = st.slider("Year", 2005, 2024, 2018)
    fuel = st.selectbox("Fuel Type", meta["fuel_types"])
    transmission = st.selectbox("Transmission", meta["transmissions"])

with col2:
    body = st.selectbox("Body Type", meta["body_types"])
    engine = st.slider("Engine Size (L)", 1.0, 4.0, 2.0, 0.1)
    mileage = st.number_input("Mileage (km)", 0, 250000, 50000, 1000)
    owners = st.slider("Number of Owners", 1, 4, 1)

# Engine size -> horsepower (approximation, matches generator formula)
horsepower = int(engine * np.random.uniform(50, 80))

st.divider()

if st.button("💰 Predict Price", use_container_width=True, type="primary"):
    input_df = pd.DataFrame([{
        "Brand": brand,
        "Year": year,
        "Fuel_Type": fuel,
        "Transmission": transmission,
        "Body_Type": body,
        "Engine_Size": engine,
        "Horsepower": horsepower,
        "Mileage": mileage,
        "Owners": owners,
    }])

    pred = model.predict(input_df)[0]

    st.success(f"### Estimated Price: **${pred:,.2f}**")
    st.caption(f"Model R² = {meta['r2_score']:.4f}")

    # Price range (±8%)
    low, high = pred * 0.92, pred * 1.08
    st.info(f"Expected range: **${low:,.0f} – ${high:,.0f}**")

    with st.expander("📋 Input Summary"):
        st.dataframe(input_df, hide_index=True)

st.divider()
st.caption("Built with Streamlit • scikit-learn • Python")