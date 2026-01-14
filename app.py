import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Clothes Price Prediction",
    page_icon="👕",
    layout="wide"
)

# -----------------------------
# Load Model & Scaler
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -----------------------------
# Load Dataset (for reference)
# -----------------------------
df = pd.read_csv("clothes_price_prediction_data.csv")   # same dataset used in notebook

# -----------------------------
# UI Header
# -----------------------------
st.markdown("""
<h1 style='text-align: center;'>👕 Clothes Price Prediction System</h1>
<p style='text-align: center; font-size:18px;'>
Predict clothing prices using Machine Learning
</p>
<hr>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar - User Inputs
# -----------------------------
st.sidebar.header("🔧 Input Features")

inputs = {}

for col in df.drop("Price", axis=1).columns:
    if df[col].dtype == "object":
        inputs[col] = st.sidebar.selectbox(
            f"{col}",
            sorted(df[col].unique())
        )
    else:
        inputs[col] = st.sidebar.number_input(
            f"{col}",
            min_value=float(df[col].min()),
            max_value=float(df[col].max()),
            value=float(df[col].mean())
        )

# -----------------------------
# Convert Inputs to DataFrame
# -----------------------------
input_df = pd.DataFrame([inputs])

# Encode categorical columns
for col in input_df.columns:
    if input_df[col].dtype == "object":
        input_df[col] = df[col].astype("category") \
                        .cat.categories.get_loc(input_df[col][0])

# Scale Inputs
scaled_input = scaler.transform(input_df)

# -----------------------------
# Prediction Section
# -----------------------------
st.markdown("## 🔮 Price Prediction")

col1, col2, col3 = st.columns([1,2,1])

with col2:
    if st.button("💰 Predict Price", use_container_width=True):
        prediction = model.predict(scaled_input)[0]

        st.success(f"### Estimated Price: $ {prediction:,.2f}")

# -----------------------------
# Model Info Section
# -----------------------------
with st.expander("📊 Model Information"):
    st.write("""
    **Model Used:** Random Forest Regressor  
    **Features:** Derived from dataset  
    **Scaling:** StandardScaler  
    **Evaluation Metrics:** RMSE, R² Score  
    """)


