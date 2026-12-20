
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="EstateIQ | Premium Real Estate AI",
    page_icon="🏙️",
    layout="wide"
)

# ================= CUSTOM DESIGN =================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #101827;
    color: #F8FAFC;
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: #101827;
}

[data-testid="stSidebar"] {
    background: #17243A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp p, .stApp label,
.stApp li {
    color: #F1F5F9;
}

.hero {
    background: linear-gradient(120deg,#17243A,#244D75);
    padding: 45px 35px;
    border-radius: 22px;
    border: 1px solid #41678F;
    margin-bottom: 30px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 48px;
    font-weight: 800;
}

.hero p {
    color: #D5E2F1 !important;
    font-size: 17px;
}

.gold {
    color: #F4C875;
    font-weight: 800;
    letter-spacing: 3px;
}

.section-title {
    color: #F4C875;
    font-size: 28px;
    font-weight: 800;
    margin: 25px 0 15px;
}

div[data-testid="stMetric"] {
    background: #1C2B42;
    border: 1px solid #354B67;
    border-radius: 16px;
    padding: 22px;
}

div[data-testid="stMetricLabel"] p {
    color: #B9C9DB !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #F4C875 !important;
    font-weight: 800;
}

div[data-testid="stMetricDelta"] {
    color: #62D6A5 !important;
}

[data-testid="stForm"] {
    background: #1C2B42;
    border: 1px solid #405672;
    border-radius: 18px;
    padding: 25px;
}

.stApp input {
    background: #263A55 !important;
    color: white !important;
    border-color: #536D8B !important;
}

[data-baseweb="select"] > div {
    background: #263A55 !important;
    color: white !important;
}

[data-baseweb="select"] * {
    color: white !important;
}

.stButton button,
.stFormSubmitButton button {
    background: #D9A94F !important;
    color: #142238 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    min-height: 45px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #F4C875 !important;
    color: #101827 !important;
}

.result-card {
    background: linear-gradient(120deg,#17243A,#285782);
    padding: 32px;
    border-radius: 20px;
    border: 1px solid #52779C;
    margin-top: 20px;
}

.result-card h1 {
    color: #F4C875 !important;
    font-size: 42px;
}

.result-card p {
    color: #FFFFFF !important;
}

.info-card {
    background: #1C2B42;
    border: 1px solid #405672;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #F4C875 !important;
}

.info-card p {
    color: #D5E2F1 !important;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    border-top: 1px solid #405672;
    padding: 25px;
    margin-top: 40px;
}

.footer p {
    color: #AABBD0 !important;
}

@media(max-width:768px) {
    .hero { padding: 25px; }
    .hero h1 { font-size: 34px; }
    .result-card h1 { font-size: 30px; }
}
</style>
""", unsafe_allow_html=True)


# ================= DATASET =================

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

    return pd.DataFrame({
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Price": np.maximum(price, 500000).round(0)
    })


data = create_dataset()

X = data[["Area", "Bedrooms", "Bathrooms"]]
y = data["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

@st.cache_resource
def train_model():
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

model = train_model()

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)


# ================= SIDEBAR =================

with st.sidebar:
    st.markdown("""
    <h1 style="color:#F4C875 !important;">
    🏙️ EstateIQ
    </h1>
    <p style="color:#B9C9DB !important;">
    PREMIUM REAL ESTATE INTELLIGENCE
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "MAIN NAVIGATION",
        [
            "Dashboard",
            "Price Prediction",
            "Market Insights",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("""
    <div class="info-card">
    <h3>AI SYSTEM STATUS</h3>
    <p>🟢 Model Trained</p>
    <p>🟢 Prediction Ready</p>
    <p>🟢 Dashboard Active</p>
    </div>
    """, unsafe_allow_html=True)


# ================= HERO SECTION =================

st.markdown("""
<div class="hero">
    <div class="gold">INTELLIGENT REAL ESTATE PLATFORM</div>
    <h1>EstateIQ</h1>
    <p style="font-size:21px;">
    Smart Property Valuation Powered by Artificial Intelligence
    </p>
    <p>
    Discover smarter property decisions with Machine Learning,
    property analytics and intelligent market insights.
    </p>
</div>
""", unsafe_allow_html=True)


# ================= DASHBOARD =================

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

    c1.metric("Total Properties", f"{len(data):,}")
    c2.metric("Average Property Price",
              f"₹{data['Price'].mean():,.0f}")
    c3.metric("Average Area",
              f"{data['Area'].mean():,.0f} sq ft")

    st.markdown(
        '<div class="section-title">🏡 Featured Properties</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    houses = [
        (
            "Modern Luxury Villa",
            "https://images.unsplash.com/photo-1613490493576-7fde63acd811?w=900",
            "Premium modern villa"
        ),
        (
            "Contemporary Residence",
            "https://images.unsplash.com/photo-1600585154340-be6161a56a0c?w=900",
            "Elegant family residence"
        ),
        (
            "Modern Architecture",
            "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?w=900",
            "Contemporary architecture"
        )
    ]

    for col, house in zip([col1, col2, col3], houses):
        with col:
            st.image(house[1], use_container_width=True)
            st.markdown(f"**{house[0]}**")
            st.caption(house[2])

    st.markdown(
        '<div class="section-title">📈 Market Performance</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        st.markdown("#### Property Area vs Price")
        st.scatter_chart(
            data,
            x="Area",
            y="Price",
            height=300
        )

    with right:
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


# ================= PRICE PREDICTION =================

elif page == "Price Prediction":

    st.markdown(
        '<div class="section-title">🏡 AI Property Valuation</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter your property specifications to generate "
        "an estimated property valuation."
    )

    with st.form("property_form"):

        st.markdown("### PROPERTY INFORMATION")

        col1, col2 = st.columns(2)

        with col1:
            area = st.number_input(
                "Property Area (sq ft)",
                min_value=100,
                max_value=20000,
                value=1700,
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
                "Provide accurate property details "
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

        st.markdown(f"""
        <div class="result-card">
            <p style="letter-spacing:2px;">
            AI GENERATED PROPERTY VALUATION
            </p>
            <h1>₹ {estimated_price:,.0f}</h1>
            <p>Estimated Property Market Value</p>
            <hr>
            <p>Area: {area:,} sq ft</p>
            <p>Bedrooms: {bedrooms}</p>
            <p>Bathrooms: {bathrooms}</p>
        </div>
        """, unsafe_allow_html=True)

        st.success("Property valuation generated successfully!")

        st.markdown("### VALUATION SUMMARY")

        a, b, c = st.columns(3)

        a.metric("Property Area", f"{area:,} sq ft")
        b.metric("Bedrooms", bedrooms)
        c.metric("Bathrooms", bathrooms)


# ================= MARKET INSIGHTS =================

elif page == "Market Insights":

    st.markdown(
        '<div class="section-title">📊 Market Intelligence</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Analyze residential property pricing and "
        "market trends through data visualization."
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


# ================= ABOUT PROJECT =================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">🏙️ About EstateIQ</div>',
        unsafe_allow_html=True
    )

    st.write("""
    EstateIQ is an AI-powered real estate platform designed
    to estimate residential property prices using
    Machine Learning algorithms.
    """)

    st.markdown("### 🎯 PROJECT OBJECTIVES")

    st.markdown("""
    - Estimate residential property prices.
    - Apply Machine Learning algorithms.
    - Analyze property market trends.
    - Provide interactive data visualization.
    """)

    st.markdown("### ⚙️ TECHNOLOGY STACK")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h3>🐍 Python</h3>
        <p>Core programming language.</p>
        </div>
        <div class="info-card">
        <h3>📊 Pandas & NumPy</h3>
        <p>Data processing and analysis.</p>
        </div>
        <div class="info-card">
        <h3>🤖 Scikit-learn</h3>
        <p>Machine Learning development.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h3>🌐 Streamlit</h3>
        <p>Interactive web application.</p>
        </div>
        <div class="info-card">
        <h3>🌲 Random Forest</h3>
        <p>Property price prediction.</p>
        </div>
        <div class="info-card">
        <h3>📈 Data Visualization</h3>
        <p>Market insights and analytics.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 📉 MODEL PERFORMANCE")

    m1, m2 = st.columns(2)

    m1.metric("Mean Absolute Error", f"₹{mae:,.0f}")
    m2.metric("R² Score", f"{r2:.3f}")

    st.info(
        "This demonstration uses generated sample data. "
        "Predictions are not verified real-world market valuations."
    )


# ================= FOOTER =================

st.markdown("""
<div class="footer">
    <h3 style="color:#F4C875;">🏙️ EstateIQ</h3>
    <p>Intelligent Property Valuation Platform</p>
    <p>Powered by Artificial Intelligence & Machine Learning</p>
    <p>© 2026 EstateIQ | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
