import streamlit as st
import pandas as pd
import joblib
from xgboost import XGBClassifier

# Page config
st.set_page_config(
    page_title="CodeX Beverage Predictor",
    page_icon="🧋",
    layout="wide"
)

# Custom CSS for beautiful styling
st.markdown("""
    <style>
    /* Background styling */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #f093fb 50%, #4facfe 75%, #00f2fe 100%);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }

    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Semi-transparent container for content */
    .main {
        padding: 1rem;
        max-width: 1400px;
        margin: 0 auto;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
    }

    .stTitle {
        color: #FF6B6B;
        text-align: center;
        font-size: 2.2rem !important;
        margin-bottom: 0.25rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1rem;
        margin-bottom: 1rem;
    }
    .section-header {
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        margin: 0.75rem 0 0.5rem 0;
        font-weight: 600;
        font-size: 0.95rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton {
        display: flex;
        justify-content: center;
        margin-top: 1rem;
    }
    .stButton>button {
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.6rem 2rem;
        border-radius: 10px;
        border: none;
        width: auto;
        min-width: 300px;
        transition: transform 0.2s;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
    }
    div[data-testid="stSuccess"] {
        background: rgba(255, 255, 255, 0.98) !important;
        border: 3px solid #28a745 !important;
        border-radius: 15px;
        padding: 2rem !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
        text-align: center;
        color: #28a745 !important;
        box-shadow: 0 8px 16px rgba(0,0,0,0.3) !important;
    }
    div[data-testid="stSuccess"] > div {
        color: #28a745 !important;
        font-size: 2rem !important;
    }
    div[data-testid="stSuccess"] * {
        color: #28a745 !important;
    }
    div[data-testid="stInfo"] {
        background: rgba(255, 255, 255, 0.95);
        border: 2px solid #4ECDC4;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    /* Compact form elements */
    .stSelectbox, .stNumberInput {
        margin-bottom: 0.5rem;
    }
    div[data-baseweb="select"] > div {
        min-height: 38px;
    }
    .predicted-box {
    background: linear-gradient(135deg, #4ECDC4 0%, #556270 100%);
    color: white;
    border-radius: 18px;
    padding: 1.1rem;
    text-align: center;
    font-size: 1.2rem;
    font-weight: 600;
    box-shadow: 0 6px 12px rgba(0,0,0,0.25);
    margin-top: 1.2rem;
    }

    .predicted-text {
    display: inline-block;
    margin-top: 0.4rem;
    background: white;
    color: #2C3E50;
    padding: 0.4rem 1.1rem;
    border-radius: 10px;
    font-weight: 800;
    font-size: 1.65rem;
    box-shadow: 0 3px 6px rgba(0,0,0,0.25);
    }


    </style>
""", unsafe_allow_html=True)

# Load artifacts
model = XGBClassifier()
model.load_model("artifacts/best_model.json")
encoder = joblib.load("artifacts/onehot_encoder.pkl")

# Header
st.title("🧋 CodeX Beverage: Price Prediction")

# Demographics Section
st.markdown('<div class="section-header">👤 Demographics & Profile</div>', unsafe_allow_html=True)
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    age = st.number_input("Age", min_value=18, max_value=73, value=30)

with col2:
    gender = st.selectbox("Gender", ['M', 'F'], index=1)

with col3:
    zone = st.selectbox("Zone", ['Rural', 'Semi-Urban', 'Urban', 'Metro'], index=1)

with col4:
    occupation = st.selectbox("Occupation", ['Working Professional', 'Student', 'Entrepreneur', 'Retired'], index=1)

with col5:
    income_levels = st.selectbox("Income Level",
                                 ['Not Reported', '<10L', '10L - 15L', '16L - 25L', '26L - 35L', '> 35L'],
                                 index=1)

# Consumption Habits Section
st.markdown('<div class="section-header">🥤 Consumption Habits</div>', unsafe_allow_html=True)
col4, col5, col6, col7, col8 = st.columns(5)

with col4:
    consume_frequency = st.selectbox("Weekly Frequency",
                                     ['0-2 times', '3-4 times', '5-7 times'],
                                     index=1)

with col5:
    preferable_consumption_size = st.selectbox("Preferred Size",
                                               ['Small (250 ml)', 'Medium (500 ml)', 'Large (1 L)'],
                                               index=1)

with col6:
    typical_consumption_situations = st.selectbox("Consumption Situation",
                                                  ['Active (eg. Sports, gym)',
                                                   'Social (eg. Parties)',
                                                   'Casual (eg. At home)'],
                                                  index=1)
with col7:
    health_concerns = st.selectbox("Health Consciousness",
                                   ['Low (Not very concerned)',
                                    'Medium (Moderately health-conscious)',
                                    'High (Very health-conscious)'],
                                   index=0)

with col8:
    flavor_preference = st.selectbox("Flavor Type", ['Traditional', 'Exotic'], index=1)

# Brand Preferences Section
st.markdown('<div class="section-header">🏷️ Brand & Purchase Preferences</div>', unsafe_allow_html=True)
col9, col10, col11, col12, col13 = st.columns(5)

with col9:
    current_brand = st.selectbox("Current Brand Status", ['Newcomer', 'Established'], index=1)

with col10:
    awareness_of_other_brands = st.selectbox("Brand Awareness",
                                             ['0 to 1', '2 to 4', 'above 4'],
                                             index=1)

with col11:
    reasons_for_choosing_brands = st.selectbox("Decision Factor",
                                               ['Price', 'Quality', 'Availability', 'Brand Reputation'],
                                               index=1)

with col12:
    packaging_preference = st.selectbox("Packaging Style",
                                        ['Simple', 'Premium', 'Eco-Friendly'],
                                        index=1)

with col13:
    purchase_channel = st.selectbox("Purchase Channel", ['Online', 'Retail Store'], index=1)

# Create DataFrame
df = pd.DataFrame({
    'age': [age],
    'gender': [gender],
    'zone': [zone],
    'occupation': [occupation],
    'income_levels': [income_levels],
    'consume_frequency(weekly)': [consume_frequency],
    'current_brand': [current_brand],
    'preferable_consumption_size': [preferable_consumption_size],
    'awareness_of_other_brands': [awareness_of_other_brands],
    'reasons_for_choosing_brands': [reasons_for_choosing_brands],
    'flavor_preference': [flavor_preference],
    'purchase_channel': [purchase_channel],
    'packaging_preference': [packaging_preference],
    'health_concerns': [health_concerns],
    'typical_consumption_situations': [typical_consumption_situations]
})

# Feature engineering
df['age_group'] = df.age.apply(
    lambda x: '18-25' if (x >= 18 and x < 26) else '26-35' if (x >= 26 and x < 36) else '36-45' if (
                x >= 36 and x < 46) else '46-55' if (x >= 46 and x < 56) else '56-70' if (
                x >= 56 and x <= 70) else '70+')
df.drop(columns='age', inplace=True)

df['consume_frequency(weekly)'] = df['consume_frequency(weekly)'].apply(lambda x: 1 if x == '0-2 times' else
                                                                       2 if x == '3-4 times' else
                                                                       3 if x == '5-7 times' else
                                                                       x).astype(int)

df['awareness_of_other_brands'] = df['awareness_of_other_brands'].apply(lambda x: 1 if x == '0 to 1' else
                                                                         2 if x == '2 to 4' else
                                                                         3 if x == 'above 4' else
                                                                         x).astype(int)
df['cf_ab_score'] = df.apply(lambda row: round(
    row['consume_frequency(weekly)'] / (row['consume_frequency(weekly)'] + row['awareness_of_other_brands']), 2),
                             axis=1)

df['zone'] = df['zone'].map(lambda x: 3 if x == 'Urban' else 4 if x == 'Metro' else 1 if x == 'Rural' else 2)
df['income_levels'] = df['income_levels'].map(lambda
                                                  x: 1 if x == '<10L' else 2 if x == '10L - 15L' else 3 if x == '16L - 25L' else 4 if x == '26L - 35L' else 5 if x == '> 35L' else 0)
df['zas_score'] = df['zone'] * df['income_levels']

df['BSI'] = (
        (df['current_brand'] != "Established") &
        (df['reasons_for_choosing_brands'].isin(["Price", "Quality"]))
).astype(int)

# Feature Encoding
df['age_group'] = df['age_group'].apply(lambda
                                            x: 1 if x == '18-25' else 2 if x == '26-35' else 3 if x == '36-45' else 4 if '46-55' else 5 if '56-70' else 6)
df['health_concerns'] = df['health_concerns'].apply(
    lambda x: 1 if x == 'Low (Not very concerned)' else 2 if x == 'Medium (Moderately health-conscious)' else 3)
df['preferable_consumption_size'] = df['preferable_consumption_size'].apply(
    lambda x: 1 if x == 'Small (250 ml)' else 2 if x == 'Medium (500 ml)' else 3)

# One-hot encoding
cols_to_encode = ['gender', 'occupation', 'current_brand', 'reasons_for_choosing_brands', 'flavor_preference',
                  'packaging_preference', 'purchase_channel', 'typical_consumption_situations']

encoded_columns = encoder.transform(df[cols_to_encode])
encoded_df = pd.DataFrame(
    encoded_columns,
    columns=encoder.get_feature_names_out(cols_to_encode),
    index=df.index
)

df_encoded = pd.concat(
    [df.drop(cols_to_encode, axis=1), encoded_df],
    axis=1
)

# Format dataframe
data = df_encoded[['zone', 'income_levels', 'consume_frequency(weekly)',
                   'preferable_consumption_size', 'awareness_of_other_brands',
                   'health_concerns', 'age_group', 'cf_ab_score', 'zas_score', 'BSI',
                   'gender_M', 'occupation_Retired', 'occupation_Student',
                   'occupation_Working Professional', 'current_brand_Newcomer',
                   'reasons_for_choosing_brands_Brand Reputation',
                   'reasons_for_choosing_brands_Price',
                   'reasons_for_choosing_brands_Quality', 'flavor_preference_Traditional',
                   'packaging_preference_Premium', 'packaging_preference_Simple',
                   'purchase_channel_Retail Store',
                   'typical_consumption_situations_Casual (eg. At home)',
                   'typical_consumption_situations_Social (eg. Parties)']]

#st.divider()

# Prediction button
if st.button("🎯 Predict Price Range"):
    with st.spinner("Analyzing consumer profile..."):
        prediction = model.predict(data)
        predicted_val = prediction[0]

        price_ranges = {
            0: "₹50-100",
            1: "₹100-150",
            2: "₹150-200",
            3: "₹200-250"
        }

        predicted_price = price_ranges.get(predicted_val, 'Unknown')

        st.markdown(f"""
            <div class="predicted-box">
                💰 Predicted Price Range:<br>
                <span class="predicted-text">{predicted_price}</span>
            </div>
        """, unsafe_allow_html=True)