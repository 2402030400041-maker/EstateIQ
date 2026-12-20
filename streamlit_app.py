
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="EstateIQ | AI Predictor",
    page_icon="🏡",
    layout="wide"
)

with open("House_price_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🏡 EstateIQ")
st.subheader("AI Powered House Price Prediction")
st.write("Find the estimated value of your dream property.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.header("🏠 Property Details")

    area = st.number_input("Area (sq ft)", 500, 10000, 1500)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6])
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5])

    if st.button("Predict House Price", type="primary"):
        prediction = model.predict(
            pd.DataFrame(
                [[area, bedrooms, bathrooms]],
                columns=["Area", "Bedrooms", "Bathrooms"]
            )
        )[0]

        st.session_state["prediction"] = prediction

with col2:
    st.header("📊 Prediction Result")

    if "prediction" in st.session_state:
        price = st.session_state["prediction"]

        st.metric("Estimated Property Price", f"₹ {price:,.0f}")
        st.success("Prediction Generated Successfully!")
    else:
        st.info("Enter property details and click Predict.")

st.divider()
st.caption("EstateIQ | AI & Machine Learning Project")
