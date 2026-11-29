import streamlit as st
import pandas as pd
import joblib
import os

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(page_title="Tips Prediction", page_icon="💰")

st.title("Tips Prediction App")

# =====================================
# LOAD FILES
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "best_tips_model.pkl"))

encoder = joblib.load(os.path.join(BASE_DIR, "tips_encoder.pkl"))

scaler = joblib.load(os.path.join(BASE_DIR, "tips_scaler.pkl"))

# =====================================
# USER INPUT
# =====================================

st.subheader("Enter Customer Details")

total_bill = st.number_input("Total Bill (₹)", min_value=300.0, value=300.0, step=50.0)

sex = st.selectbox("Sex", ["Male", "Female"])

smoker = st.selectbox("Smoker", ["Yes", "No"])

day = st.selectbox("Day", ["Thur", "Fri", "Sat", "Sun"])

time = st.selectbox("Time", ["Lunch", "Dinner"])

size = st.number_input("Party Size", min_value=1, max_value=20, value=2)

# =====================================
# PREDICTION
# =====================================

if st.button("Predict Tip"):
    # 1. Categorical Input
    cat_input = pd.DataFrame(
        {"sex": [sex], "smoker": [smoker], "day": [day], "time": [time]}
    )

    # 2. Numerical Input
    num_input = pd.DataFrame({"total_bill": [total_bill], "size": [size]})

    # 3. Encoding
    cat_e = encoder.transform(cat_input)

    cat_e = pd.DataFrame(
        cat_e.toarray() if hasattr(cat_e, "toarray") else cat_e,
        columns=encoder.get_feature_names_out(),
    )

    # 4. Scaling
    num_s = scaler.transform(num_input)

    num_s = pd.DataFrame(num_s, columns=num_input.columns)

    # 5. Combine Data
    final_input = cat_e.join(num_s)

    # 6. Match Model Training Columns
    final_input = final_input.reindex(columns=model.feature_names_in_, fill_value=0)

    # 7. Prediction
    prediction = model.predict(final_input)

    st.success(f"Predicted Tip: ${prediction[0]:.2f}")

    st.write("Input Data:")
    st.dataframe(final_input)
