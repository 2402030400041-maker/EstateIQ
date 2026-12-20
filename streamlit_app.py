
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Page Configuration
st.set_page_config(
    page_title="EstateIQ",
    page_icon="🏡",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f3f6fb;
}
.hero {
    background: linear-gradient(120deg, #101d38, #24558b);
    color: white;
    padding: 35px;
    border-radius: 18px;
}
.hero h1 {
    color: white;
    font-size: 42px;
}
.hero p {
    color: #e4edf9;
    font-size: 17px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #dce5f0;
}
.result {
    background: #e8f3ff;
    padding: 20px;
    border-radius: 12px;
    border-left: 6px solid #1769aa;
}
</style>
""", unsafe_allow_html=True)


# Create Sample Dataset
@st.cache_data
def create_data():
    rng = np.random.default_rng(42)
    n = 600

    area = rng.integers(500, 4501, n)
    bedrooms = rng.integers(1, 7, n)
    bathrooms = rng.integers(1, 6, n)

    noise = rng.normal(0, 450000, n)

    price = (
        900000
        + area * 2800
        + bedrooms * 450000
        + bathrooms * 300000
        + noise
    )

    price = np.maximum(price, 500000)

    return pd.DataFrame({
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Price": price.round(0)
    })


data = create_data()


# Train Machine Learning Model
X = data[["Area", "Bedrooms", "Bathrooms"]]
y = data["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        max_depth=12
    )
    model.fit(X_train, y_train)
    return model


model = train_model(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)


# Header Section
st.markdown("""
<div class="hero">
    <h1>🏡 EstateIQ</h1>
    <p><b>Smart Property Valuation Powered by Artificial Intelligence</b></p>
    <p>Discover the estimated value of your dream property with AI.</p>
</div>
""", unsafe_allow_html=True)


# Dashboard Overview
st.header("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Properties", len(data))

col2.metric(
    "Average Property Price",
    f"₹ {data['Price'].mean():,.0f}"
)

col3.metric(
    "Average Property Area",
    f"{data['Area'].mean():,.0f} sq ft"
)

st.divider()


# Property Price Prediction
st.header("🏠 AI Property Price Prediction")

st.write(
    "Enter your property information below "
    "to get an estimated property valuation."
)

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.number_input(
            "Property Area (sq ft)",
            min_value=100,
            max_value=20000,
            value=1600,
            step=50
        )

    with col2:
        bedrooms = st.selectbox(
            "Number of Bedrooms",
            [1, 2, 3, 4, 5, 6],
            index=2
        )

    with col3:
        bathrooms = st.selectbox(
            "Number of Bathrooms",
            [1, 2, 3, 4, 5],
            index=1
        )

    submit = st.form_submit_button(
        "✨ Predict House Price",
        use_container_width=True
    )


# Prediction Result
if submit:

    input_data = pd.DataFrame([{
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms
    }])

    predicted_price = model.predict(input_data)[0]

    st.subheader("📈 Prediction Result")

    st.markdown(
        f"""
        <div class="result">
            <h3>Estimated Property Value</h3>
            <h1>₹ {predicted_price:,.0f}</h1>
            <p>Area: {area} sq ft</p>
            <p>Bedrooms: {bedrooms}</p>
            <p>Bathrooms: {bathrooms}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# Property Market Insights
st.divider()

st.header("📊 Property Market Insights")

left, right = st.columns(2)

with left:
    st.subheader("Area vs Price")

    chart_data = data.sort_values("Area")

    st.scatter_chart(
        chart_data,
        x="Area",
        y="Price"
    )

with right:
    st.subheader("Average Price by Bedrooms")

    bedroom_prices = (
        data.groupby("Bedrooms")["Price"]
        .mean()
        .reset_index()
    )

    st.bar_chart(
        bedroom_prices,
        x="Bedrooms",
        y="Price"
    )


# Machine Learning Information
st.divider()

st.header("🤖 Machine Learning Model")

st.write("Algorithm Used: Random Forest Regression")

col1, col2 = st.columns(2)

col1.metric(
    "Mean Absolute Error",
    f"₹ {mae:,.0f}"
)

col2.metric(
    "R2 Score",
    f"{r2:.3f}"
)


# Technology Stack
with st.expander("⚙️ Technology Stack"):

    st.write("🐍 Python")
    st.write("📊 Pandas")
    st.write("🤖 Scikit-learn")
    st.write("🌐 Streamlit")
    st.write("📈 Random Forest")


# Footer
st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;">
        <h3>🏡 EstateIQ</h3>
        <p>AI Powered House Price Prediction System</p>
        <p>© 2026 EstateIQ | All Rights Reserved</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Note: This application uses generated sample data "
    "for demonstration purposes. It does not provide "
    "actual market valuations."
)
