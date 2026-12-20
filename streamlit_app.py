
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="EstateIQ | Smart Property Valuation",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f7fb;
}

[data-testid="stSidebar"] {
    background: #101b32;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #101b32, #244c7c);
    padding: 38px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #d5e4f5;
    font-size: 16px;
}

.section-card {
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #e6eaf0;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(135deg, #e8f4ff, #ffffff);
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #c9e0fa;
}

.result-price {
    font-size: 38px;
    font-weight: 800;
    color: #174c85;
}

.stButton button {
    background: #1765ad;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 20px;
    font-weight: 700;
    width: 100%;
}

.stButton button:hover {
    background: #104b82;
    color: white;
}

.footer {
    text-align: center;
    color: #7b8492;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv("House_data.csv")


# ---------------- TRAIN MODEL ----------------
@st.cache_resource
def train_model():
    df = load_data()

    required = ["Area", "Bedrooms", "Bathrooms", "Price"]

    if not all(col in df.columns for col in required):
        raise ValueError("House_data.csv is missing required columns.")

    df = df[required].dropna()

    X = df[["Area", "Bedrooms", "Bathrooms"]]
    y = df["Price"]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    return model, df


try:
    model, df = train_model()
except Exception as e:
    st.error(f"Unable to load or train the model: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("# 🏡 EstateIQ")
    st.caption("SMART PROPERTY VALUATION")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 Property Prediction")
    st.markdown("📊 Market Insights")
    st.markdown("🤖 AI Technology")

    st.divider()

    st.markdown("### About EstateIQ")
    st.write(
        "EstateIQ uses Machine Learning to estimate "
        "property prices based on property specifications."
    )

    st.divider()
    st.caption("AI & Machine Learning Project")


# ---------------- HERO SECTION ----------------
st.markdown("""
<div class="hero">
    <h1>🏡 Welcome to EstateIQ</h1>
    <p>Smart Property Valuation Powered by Artificial Intelligence</p>
    <p>Discover the estimated value of your dream property with AI.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD METRICS ----------------
st.markdown("### 📊 Dataset Overview")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Total Properties", f"{len(df):,}")

with c2:
    st.metric("Average Property Price", f"₹ {df['Price'].mean():,.0f}")

with c3:
    st.metric("Average Property Area", f"{df['Area'].mean():,.0f} sq ft")


st.divider()


# ---------------- PROPERTY PREDICTION ----------------
st.markdown("## 🏠 Property Price Prediction")
st.write("Enter your property details to generate an AI-based price estimate.")

left, right = st.columns([1, 1], gap="large")

with left:

    st.markdown("### Property Information")

    with st.form("property_form"):

        area = st.number_input(
            "📐 Property Area (sq ft)",
            min_value=500,
            max_value=10000,
            value=1500,
            step=100
        )

        bedrooms = st.selectbox(
            "🛏️ Number of Bedrooms",
            [1, 2, 3, 4, 5, 6],
            index=2
        )

        bathrooms = st.selectbox(
            "🚿 Number of Bathrooms",
            [1, 2, 3, 4, 5],
            index=1
        )

        st.write("")

        predict = st.form_submit_button(
            "✨ Predict Property Price",
            type="primary",
            use_container_width=True
        )

    if predict:
        input_data = pd.DataFrame(
            [[area, bedrooms, bathrooms]],
            columns=["Area", "Bedrooms", "Bathrooms"]
        )

        prediction = model.predict(input_data)[0]

        st.session_state["prediction"] = float(prediction)
        st.session_state["property"] = {
            "Area": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms
        }


# ---------------- RESULT SECTION ----------------
with right:

    st.markdown("### 📈 AI Prediction Result")

    if "prediction" in st.session_state:

        price = st.session_state["prediction"]

        st.markdown(f"""
        <div class="result-card">
            <p style="color:#52677e;font-size:16px;">
                ESTIMATED PROPERTY VALUE
            </p>
            <div class="result-price">₹ {price:,.0f}</div>
            <p style="color:#52677e;">
                AI-generated estimated market value
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.success("Prediction generated successfully!")

        property_info = st.session_state["property"]

        st.markdown("#### Property Summary")

        st.write(f"📐 Area: {property_info['Area']} sq ft")
        st.write(f"🛏️ Bedrooms: {property_info['Bedrooms']}")
        st.write(f"🚿 Bathrooms: {property_info['Bathrooms']}")

    else:

        st.info(
            "Your estimated property price will appear here "
            "after submitting the property details."
        )

        st.image(
            "https://images.unsplash.com/photo-1600596542815-ffad4c1539a9"
            "?auto=format&fit=crop&w=1000&q=80",
            use_container_width=True
        )


# ---------------- MARKET INSIGHTS ----------------
st.divider()

st.markdown("## 📊 Property Market Insights")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("### Area vs Property Price")

    chart_data = df[["Area", "Price"]].sort_values("Area")

    st.scatter_chart(
        chart_data,
        x="Area",
        y="Price"
    )

with chart_col2:
    st.markdown("### Average Price by Bedrooms")

    bedroom_data = (
        df.groupby("Bedrooms")["Price"]
        .mean()
        .reset_index()
    )

    st.bar_chart(
        bedroom_data,
        x="Bedrooms",
        y="Price"
    )


# ---------------- AI MODEL INFORMATION ----------------
st.divider()

st.markdown("## 🤖 About Our AI Technology")

info1, info2 = st.columns(2)

with info1:
    st.markdown("""
    **Machine Learning Algorithm**

    Random Forest Regression is used to predict
    property prices using historical housing data.
    
    **Input Features**
    - Property Area
    - Number of Bedrooms
    - Number of Bathrooms
    """)

with info2:
    st.markdown("""
    **Technology Stack**

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Random Forest Regression

    **Purpose**

    To provide quick, data-driven property price estimates.
    """)


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    <hr>
    <b>EstateIQ</b> | AI Powered House Price Prediction
    <br>
    © 2026 EstateIQ. All Rights Reserved.
</div>
""", unsafe_allow_html=True)
