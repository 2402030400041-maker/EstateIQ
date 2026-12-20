
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# ESTATEIQ - PROFESSIONAL AI PLATFORM
# ==========================================

st.set_page_config(
    page_title="EstateIQ | Property Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL COLOR THEME
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F7FC !important;
    color: #17243A !important;
}

/* Main content */
[data-testid="stAppViewContainer"] {
    background-color: #F4F7FC !important;
}

[data-testid="stHeader"] {
    background-color: #F4F7FC !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #142B49 !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #425B79 !important;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #142B49 !important;
    font-weight: 750 !important;
}

/* Normal text */
.stApp p,
.stApp label,
.stApp li {
    color: #33445C;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #10213D, #285D91);
    padding: 42px;
    border-radius: 22px;
    margin-bottom: 30px;
    border: 1px solid #365F8C;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 46px;
    font-weight: 800;
}

.hero p {
    color: #E5EDF8 !important;
    font-size: 17px;
    line-height: 1.7;
}

.tag {
    color: #FFD27A !important;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 2px;
}

/* Section headings */
.section-title {
    color: #142B49 !important;
    font-size: 28px;
    font-weight: 800;
    margin-top: 25px;
    margin-bottom: 18px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #DCE5F0 !important;
    border-radius: 16px !important;
    padding: 22px !important;
    box-shadow: 0 5px 18px rgba(20,35,61,0.05);
}

div[data-testid="stMetricLabel"] p {
    color: #586B84 !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #142B49 !important;
    font-weight: 800 !important;
}

div[data-testid="stMetricDelta"] {
    color: #16845B !important;
}

/* Prediction result */
.result-card {
    background: linear-gradient(120deg, #10213D, #285D91);
    padding: 32px;
    border-radius: 20px;
    margin-top: 22px;
    color: #FFFFFF !important;
}

.result-card h1 {
    color: #FFD27A !important;
    font-size: 42px;
    font-weight: 800;
}

.result-card p {
    color: #FFFFFF !important;
    font-size: 16px;
}

/* Information cards */
.info-card {
    background: #FFFFFF !important;
    padding: 24px;
    border: 1px solid #DCE5F0;
    border-radius: 16px;
    margin-bottom: 16px;
}

.info-card h3 {
    color: #174C80 !important;
}

.info-card p {
    color: #53657D !important;
}

/* Input fields */
.stApp input {
    background-color: #FFFFFF !important;
    color: #17243A !important;
    border: 1px solid #B9C9DC !important;
}

[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #17243A !important;
    border-color: #B9C9DC !important;
}

[data-baseweb="select"] * {
    color: #17243A !important;
}

[data-testid="stNumberInput"] button {
    background-color: #EAF0F8 !important;
    color: #142B49 !important;
}

/* Form container */
[data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5F0 !important;
    border-radius: 18px !important;
    padding: 22px !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #1D5C9C !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    min-height: 45px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #123F70 !important;
    color: #FFFFFF !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #263D59 !important;
}

.stTabs [aria-selected="true"] {
    color: #1D5C9C !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border-radius: 12px;
}

/* Expander */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE5F0 !important;
    border-radius: 12px;
}

[data-testid="stExpander"] summary {
    color: #142B49 !important;
}

/* Footer */
.footer {
    text-align: center;
    padding: 30px;
    margin-top: 35px;
    border-top: 1px solid #DCE5F0;
}

.footer h3 {
    color: #142B49 !important;
}

.footer p {
    color: #586B84 !important;
}

/* Responsive */
@media (max-width: 768px) {
    .hero {
        padding: 25px;
    }

    .hero h1 {
        font-size: 34px;
    }

    .section-title {
        font-size: 23px;
    }

    .result-card h1 {
        font-size: 30px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DATASET GENERATION
# ==========================================

@st.cache_data
def create_dataset():

    rng = np.random.default_rng(42)

    n = 800

    area = rng.integers(500, 5001, n)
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


data = create_dataset()


# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

X = data[["Area", "Bedrooms", "Bathrooms"]]
y = data["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)


@st.cache_resource
def build_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


model = build_model(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding:15px 5px 25px;">
        <h1 style="color:#FFD27A !important;font-size:32px;">
            🏙️ EstateIQ
        </h1>
        <p style="color:#D3DFEE !important;font-size:12px;">
            PREMIUM PROPERTY INTELLIGENCE
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### MAIN MENU")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Price Prediction",
            "Market Insights",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div style="
        background:#203B5E;
        padding:18px;
        border-radius:14px;
    ">
        <p style="color:#FFD27A;font-weight:bold;">
            AI SYSTEM STATUS
        </p>
        <p style="color:#FFFFFF;">🟢 Model Trained</p>
        <p style="color:#FFFFFF;">🟢 Prediction Ready</p>
        <p style="color:#FFFFFF;">🟢 Dashboard Active</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <p style="color:#C4D1E2;font-size:12px;margin-top:30px;">
        EstateIQ © 2026<br>
        All Rights Reserved
    </p>
    """, unsafe_allow_html=True)


# ==========================================
# COMMON HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="tag">INTELLIGENT REAL ESTATE PLATFORM</div>

    <h1>EstateIQ</h1>

    <p style="font-size:19px;">
        Smart Property Valuation Powered by Artificial Intelligence
    </p>

    <p>
        Discover smarter property decisions with
        Machine Learning and intelligent market insights.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">📊 Executive Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Welcome to EstateIQ. Explore property statistics "
        "and AI-powered market intelligence."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Total Properties",
            f"{len(data):,}",
            "Dataset records"
        )

    with c2:
        st.metric(
            "Average Property Price",
            f"₹{data['Price'].mean():,.0f}"
        )

    with c3:
        st.metric(
            "Average Property Area",
            f"{data['Area'].mean():,.0f} sq ft"
        )

    st.divider()

    st.markdown(
        '<div class="section-title">📈 Market Performance</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Property Area vs Price")

        st.scatter_chart(
            data,
            x="Area",
            y="Price",
            height=300
        )

    with col2:

        st.markdown("#### Average Price by Bedrooms")

        bedroom_data = (
            data.groupby("Bedrooms")["Price"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            bedroom_data,
            x="Bedrooms",
            y="Price",
            height=300
        )

    st.markdown(
        '<div class="section-title">🏠 Property Records</div>',
        unsafe_allow_html=True
    )

    display_data = data.head(10).copy()

    display_data["Price"] = display_data["Price"].apply(
        lambda x: f"₹{x:,.0f}"
    )

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PRICE PREDICTION
# ==========================================

elif page == "Price Prediction":

    st.markdown(
        '<div class="section-title">🏡 AI Property Valuation</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter your property specifications to receive "
        "an AI-generated estimated valuation."
    )

    with st.container(border=True):

        st.markdown("### Property Information")

        with st.form("property_form"):

            col1, col2 = st.columns(2)

            with col1:

                area = st.number_input(
                    "Property Area (sq ft)",
                    min_value=100,
                    max_value=20000,
                    value=1600,
                    step=50
                )

                bedrooms = st.selectbox(
                    "Number of Bedrooms",
                    [1, 2, 3, 4, 5, 6],
                    index=2
                )

            with col2:

                bathrooms = st.selectbox(
                    "Number of Bathrooms",
                    [1, 2, 3, 4, 5],
                    index=1
                )

                st.info(
                    "Enter your property details carefully "
                    "to generate an estimated valuation."
                )

            submitted = st.form_submit_button(
                "✨ GENERATE PROPERTY VALUATION",
                use_container_width=True
            )

    if submitted:

        input_data = pd.DataFrame([{
            "Area": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms
        }])

        estimated_price = model.predict(input_data)[0]

        st.markdown(
            f"""
            <div class="result-card">
                <p style="font-size:14px;letter-spacing:2px;">
                    AI GENERATED PROPERTY VALUATION
                </p>

                <h1>₹ {estimated_price:,.0f}</h1>

                <p>Estimated Property Market Value</p>

                <hr>

                <p>
                    Area: {area:,} sq ft
                    &nbsp; | &nbsp;
                    Bedrooms: {bedrooms}
                    &nbsp; | &nbsp;
                    Bathrooms: {bathrooms}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success("Property valuation generated successfully!")

        st.markdown("### Valuation Summary")

        a, b, c = st.columns(3)

        a.metric("Property Area", f"{area:,} sq ft")
        b.metric("Bedrooms", bedrooms)
        c.metric("Bathrooms", bathrooms)


# ==========================================
# MARKET INSIGHTS
# ==========================================

elif page == "Market Insights":

    st.markdown(
        '<div class="section-title">📊 Property Market Insights</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze property prices, area distribution "
        "and bedroom-wise market trends."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Area vs Property Price")

        st.scatter_chart(
            data,
            x="Area",
            y="Price",
            height=350
        )

    with col2:

        st.markdown("### Bedroom-wise Price Analysis")

        bedroom_data = (
            data.groupby("Bedrooms")["Price"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            bedroom_data,
            x="Bedrooms",
            y="Price",
            height=350
        )

    st.markdown("### Property Statistics")

    st.dataframe(
        data.describe().round(2),
        use_container_width=True
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">🏙️ About EstateIQ</div>',
        unsafe_allow_html=True
    )

    st.write("""
    EstateIQ is an AI-powered property valuation system
    designed to estimate residential property prices
    using Machine Learning techniques.
    """)

    st.markdown("### 🎯 Project Objectives")

    st.markdown("""
    - Estimate residential property prices.
    - Apply Machine Learning for price prediction.
    - Analyze property market trends.
    - Present property information through an interactive dashboard.
    """)

    st.markdown("### ⚙️ Technology Stack")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h3>🐍 Python</h3>
            <p>Core programming language.</p>
        </div>

        <div class="info-card">
            <h3>📊 Pandas & NumPy</h3>
            <p>Data processing and numerical analysis.</p>
        </div>

        <div class="info-card">
            <h3>🤖 Scikit-learn</h3>
            <p>Machine Learning model development.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h3>🌐 Streamlit</h3>
            <p>Interactive web application development.</p>
        </div>

        <div class="info-card">
            <h3>🌲 Random Forest</h3>
            <p>Property price prediction algorithm.</p>
        </div>

        <div class="info-card">
            <h3>📈 Data Visualization</h3>
            <p>Market insights and graphical analysis.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📉 Model Performance")

    m1, m2 = st.columns(2)

    m1.metric("Mean Absolute Error", f"₹{mae:,.0f}")
    m2.metric("R² Score", f"{r2:.3f}")

    st.info(
        "This project uses generated sample data for demonstration. "
        "Predictions are not verified real-world market valuations."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <h3>🏙️ EstateIQ</h3>
    <p>Intelligent Property Valuation Platform</p>
    <p>Powered by Artificial Intelligence & Machine Learning</p>
    <p>© 2026 EstateIQ | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
