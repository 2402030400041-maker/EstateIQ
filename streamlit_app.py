
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# ESTATEIQ - PREMIUM PROPERTY AI PLATFORM
# ==========================================

st.set_page_config(
    page_title="EstateIQ | Premium Property AI",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL CSS DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f6fa;
}

[data-testid="stSidebar"] {
    background: #101a30;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 15px;
}

.hero {
    background: linear-gradient(120deg, #101a30, #1e4777);
    padding: 42px;
    border-radius: 20px;
    color: white;
    margin-bottom: 30px;
    border: 1px solid #294d79;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.hero p {
    color: #d7e4f5;
    font-size: 16px;
}

.tag {
    color: #e6bd70;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    color: #14233d;
    font-size: 27px;
    font-weight: 800;
    margin-top: 25px;
    margin-bottom: 18px;
}

.metric-card {
    background: white;
    border: 1px solid #e4e9f1;
    border-radius: 16px;
    padding: 22px;
    min-height: 135px;
    box-shadow: 0 5px 18px rgba(20,35,61,0.04);
}

.metric-label {
    color: #718096;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #14233d;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-icon {
    font-size: 23px;
}

.result-card {
    background: linear-gradient(120deg, #101a30, #1e4777);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-top: 20px;
}

.result-card h1 {
    font-size: 38px;
    color: #f1c879;
}

.result-card p {
    color: #dce7f5;
}

.info-card {
    background: white;
    padding: 23px;
    border: 1px solid #e4e9f1;
    border-radius: 16px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #14233d;
}

.info-card p {
    color: #64748b;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #1d5c9c;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #153e6b;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e4e9f1;
    border-radius: 14px;
    padding: 18px;
}

.footer {
    text-align: center;
    color: #7b8798;
    padding: 25px;
    border-top: 1px solid #dce3ec;
    margin-top: 35px;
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
        <h1 style="font-size:30px;color:#e9c47c;">
            🏙️ EstateIQ
        </h1>
        <p style="color:#a9bad2;">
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
    <div style="background:#1c2b45;padding:16px;border-radius:12px;">
        <p style="color:#e9c47c;font-weight:bold;">
            AI SYSTEM STATUS
        </p>
        <p style="color:#ffffff;">
            ● Model Trained
        </p>
        <p style="color:#ffffff;">
            ● Prediction Ready
        </p>
        <p style="color:#ffffff;">
            ● Dashboard Active
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<p style='color:#8fa1bb;font-size:12px;margin-top:30px;'>"
        "EstateIQ © 2026<br>All Rights Reserved"
        "</p>",
        unsafe_allow_html=True
    )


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
# DASHBOARD PAGE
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

    st.markdown(
        '<div class="section-title">📈 Market Performance</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Property Area Distribution")

        st.area_chart(
            data.set_index("Area")[["Price"]].sort_index(),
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
        '<div class="section-title">🏠 Recent Property Records</div>',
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
# PRICE PREDICTION PAGE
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
                    "Enter accurate property details "
                    "for an estimated valuation."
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
# MARKET INSIGHTS PAGE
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
# ABOUT PROJECT PAGE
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
        "Its predictions are not verified real-world market valuations."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <h3 style="color:#14233d;">🏙️ EstateIQ</h3>
    <p>Intelligent Property Valuation Platform</p>
    <p>Powered by Artificial Intelligence & Machine Learning</p>
    <p>© 2026 EstateIQ | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
