
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="EstateIQ | AI Predictor",
    page_icon="🏡",
    layout="wide"
)

@st.cache_resource
def train_model():
    df = pd.read_csv("House_data.csv")

    X = df[["Area", "Bedrooms", "Bathrooms"]]
    y = df["Price"]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)
    return model

model = train_model()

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
        input_data = pd.DataFrame(
            [[area, bedrooms, bathrooms]],
            columns=["Area", "Bedrooms", "Bathrooms"]
        )

        prediction = model.predict(input_data)[0]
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

