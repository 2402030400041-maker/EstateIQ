
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EstateIQ | AI Property Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FC;
    color: #172033;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #101B32;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Text visibility */

.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp [data-testid="stMarkdownContainer"] {
    color: #172033;
}

.stApp [data-testid="stMetricLabel"] {
    color: #526176 !important;
}

.stApp [data-testid="stMetricValue"] {
    color: #145DA0 !important;
    font-weight: 800;
}

/* Hero */

.hero {
    background: linear-gradient(120deg, #101B32, #24558A);
    padding: 42px;
    border-radius: 20px;
    margin-bottom: 28px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #E1ECF9 !important;
    font-size: 17px;
}

/* Cards */

.card {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #E1E8F0;
    box-shadow: 0 4px 16px rgba(20, 40, 70, 0.05);
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(135deg, #E7F2FF, #FFFFFF);
    border: 1px solid #C9DDF5;
    padding: 30px;
    border-radius: 18px;
    margin-top: 15px;
}

.result-price {
    color: #145DA0 !important;
    font-size: 36px;
    font-weight: 800;
}

/* Metrics */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(20, 40, 70, 0.04);
}

/* Inputs */

.stNumberInput input {
    background: #FFFFFF !important;
    color: #172033 !important;
    border-radius: 9px;
}

.stSelectbox div[data-baseweb="select"] {
    background: #FFFFFF !important;
    color: #172033 !important;
}

.stSelectbox div[data-baseweb="select"] * {
    color: #172033 !important;
}

/* Buttons */

.stButton button,
.stFormSubmitButton button {
    background: #1765AD !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
    width: 100%;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #104A80 !important;
    color: #FFFFFF !important;
}

/* Footer */

.footer {
    background: #101B32;
    color: #FFFFFF;
    padding: 25px;
    text-align: center;
    border-radius: 14px;
    margin-top: 35px;
}

.footer p {
    color: #D5E3F3 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv("House_data.csv")

    required = ["Area", "Bedrooms", "Bathrooms", "Price"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df[required].dropna()

    return df


# ==========================================
# TRAIN MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def train_model():

    df = load_data()

    X = df[["Area", "Bedrooms", "Bathrooms"]]
    y = df["Price"]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    return model


try:
    df = load_data()
    model = train_model()

except Exception as e:
    st.error(f"Application Error: {e}")
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🏡 EstateIQ")

    st.markdown("### SMART PROPERTY VALUATION")

    st.divider()

    st.markdown("## Navigation")

    st.markdown("🏠 Home")
    st.markdown("📊 Dashboard")
    st.markdown("💰 Price Prediction")
    st.markdown("🤖 About AI")

    st.divider()

    st.markdown("### About EstateIQ")

    st.write(
        "EstateIQ is an AI-powered property valuation "
        "platform that estimates house prices using "
        "Machine Learning."
    )

    st.divider()

    st.caption("Developed using Python & Streamlit")


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">

    <h1>🏡 EstateIQ</h1>

    <p><b>Smart Property Valuation Powered by Artificial Intelligence</b></p>

    <p>
    Discover the estimated value of your dream property
    using advanced Machine Learning technology.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD
# ==========================================

st.markdown("## 📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Properties",
        f"{len(df):,}"
    )

with col2:
    st.metric(
        "Average Property Price",
        f"₹ {df['Price'].mean():,.0f}"
    )

with col3:
    st.metric(
        "Average Property Area",
        f"{df['Area'].mean():,.0f} sq ft"
    )


st.divider()


# ==========================================
# PROPERTY PREDICTION
# ==========================================

st.markdown("## 🏠 AI Property Price Prediction")

st.write(
    "Enter your property information below "
    "to get an estimated property valuation."
)

left, right = st.columns(2, gap="large")


with left:

    st.markdown("""
    <div class="card">
    <h3>🏡 Property Details</h3>
    <p>Enter your property specifications.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):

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

        submitted = st.form_submit_button(
            "✨ Predict House Price",
            use_container_width=True
        )

    if submitted:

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


# ==========================================
# PREDICTION RESULT
# ==========================================

with right:

    st.markdown("### 📈 Prediction Result")

    if "prediction" in st.session_state:

        price = st.session_state["prediction"]

        st.markdown(f"""
        <div class="result-card">

            <p style="color:#526176 !important;">
            ESTIMATED PROPERTY VALUE
            </p>

            <div class="result-price">
            ₹ {price:,.0f}
            </div>

            <p style="color:#526176 !important;">
            AI Generated Property Valuation
            </p>

        </div>
        """, unsafe_allow_html=True)

        st.success("Prediction Generated Successfully!")

        prop = st.session_state["property"]

        st.markdown("### Property Summary")

        st.write(f"📐 Area: {prop['Area']} sq ft")
        st.write(f"🛏️ Bedrooms: {prop['Bedrooms']}")
        st.write(f"🚿 Bathrooms: {prop['Bathrooms']}")

    else:

        st.markdown("""
        <div class="card">

            <h3>💡 Ready to Predict?</h3>

            <p>
            Enter your property details and click
            the Predict House Price button.
            </p>

            <h1 style="font-size:55px;text-align:center;">
            🏡
            </h1>

            <p style="text-align:center;">
            Your AI prediction will appear here.
            </p>

        </div>
        """, unsafe_allow_html=True)


# ==========================================
# MARKET INSIGHTS
# ==========================================

st.divider()

st.markdown("## 📊 Property Market Insights")

chart1, chart2 = st.columns(2)

with chart1:

    st.markdown("### Area vs Price")

    st.scatter_chart(
        df,
        x="Area",
        y="Price"
    )

with chart2:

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


# ==========================================
# AI TECHNOLOGY
# ==========================================

st.divider()

st.markdown("## 🤖 AI Technology")

tech1, tech2 = st.columns(2)

with tech1:

    st.markdown("""
    <div class="card">

    <h3>🧠 Machine Learning Model</h3>

    <p><b>Random Forest Regression</b></p>

    <p>
    Our model learns from historical property
    data to estimate house prices.
    </p>

    <p>✔ Data-based prediction</p>
    <p>✔ Multiple input features</p>
    <p>✔ Machine Learning algorithm</p>

    </div>
    """, unsafe_allow_html=True)


with tech2:

    st.markdown("""
    <div class="card">

    <h3>⚙️ Technology Stack</h3>

    <p>🐍 Python</p>
    <p>📊 Pandas</p>
    <p>🤖 Scikit-learn</p>
    <p>🌐 Streamlit</p>
    <p>📈 Random Forest</p>

    </div>
    """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">

    <h3 style="color:white !important;">
    🏡 EstateIQ
    </h3>

    <p>
    AI Powered House Price Prediction System
    </p>

    <p>
    © 2026 EstateIQ | All Rights Reserved
    </p>

</div>
""", unsafe_allow_html=True)
