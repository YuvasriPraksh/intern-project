import streamlit as st
import pandas as pd
import joblib
import os
import sys

# Define base directory to dynamically find src/ and models/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.preprocessing import preprocess_data
from src.feature_engineering import generate_features

# Load Model Configuration
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_model.pkl')
COLS_PATH = os.path.join(BASE_DIR, 'models', 'train_columns.pkl')

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(COLS_PATH):
        model = joblib.load(MODEL_PATH)
        cols = joblib.load(COLS_PATH)
        return model, cols
    else:
        st.error("Model artifacts not found. Please train the model first.")
        return None, None

def make_prediction(model, train_cols, input_data):
    # Convert input to dataframe
    df = pd.DataFrame([input_data])
    
    # Process
    df = generate_features(df)
    df = preprocess_data(df, is_training=False)
    
    # Align Columns
    for col in train_cols:
        if col not in df.columns:
            df[col] = 0
            
    df = df[train_cols]
    
    # Predict
    predict = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else (1.0 if predict else 0.0)
    
    return predict, prob

# Streamlit App UI
st.set_page_config(page_title="Customer Retention Intelligence", page_icon="🎯", layout="wide")

st.markdown("""
    <style>
    .main {background-color: #f7f9fc;}
    .stButton>button {width: 100%; border-radius: 8px; font-weight: bold;}
    .reportview-container {background: #f7f9fc;}
    .sidebar .sidebar-content {background: #ffffff;}
    </style>
""", unsafe_allow_html=True)

st.title("🎯 Customer Churn Prediction & Retention Intelligence System")

model, train_cols = load_model()

# Create tabs
tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📊 Model Insights", "ℹ️ About"])

with tab1:
    st.markdown("### Enter Customer Details to Predict Churn")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", ["Yes", "No"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            
        with col2:
            st.subheader("Service Details")
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=24)
            phone_serv = st.selectbox("Phone Service", ["Yes", "No"])
            internet_serv = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_sec = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            tech_sup = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            
        with col3:
            st.subheader("Billing Details")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            pay_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=1200.0)
            
        submit = st.form_submit_button("Predict Churn Risk")
        
    if submit and model is not None:
        input_data = {
            'gender': gender,
            'SeniorCitizen': 1 if senior == "Yes" else 0,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_serv,
            'MultipleLines': 'No', # Defaulting for simplicity
            'InternetService': internet_serv,
            'OnlineSecurity': online_sec,
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': tech_sup,
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': contract,
            'PaperlessBilling': paperless,
            'PaymentMethod': pay_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }
        
        with st.spinner('Analyzing...'):
            pred, prob = make_prediction(model, train_cols, input_data)
        
        if pred == 1:
            st.error(f"🚨 High Risk of Churn! (Probability: {prob*100:.2f}%)")
            st.markdown("""
                **Retention Strategy Recommendations:**
                - Offer a discount for upgrading to a 1-year contract.
                - Provide free Technical Support.
                - Analyze recent service disruptions.
            """)
        else:
            st.success(f"✅ Low Risk of Churn. (Probability: {prob*100:.2f}%)")
            st.markdown("Loyal customer detected. Consider upsell opportunities.")

with tab2:
    st.header("Model Performance & Insights")
    
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.subheader("ROC Curve")
        roc_path = os.path.join(BASE_DIR, 'results', 'roc_curve.png')
        if os.path.exists(roc_path):
            st.image(roc_path, use_column_width=True)
            
    with col_img2:
        st.subheader("Confusion Matrix")
        cm_path = os.path.join(BASE_DIR, 'results', 'confusion_matrix.png')
        if os.path.exists(cm_path):
            st.image(cm_path, use_column_width=True)
            
    st.subheader("Feature Importance (SHAP)")
    shap_path = os.path.join(BASE_DIR, 'results', 'shap_summary.png')
    if os.path.exists(shap_path):
        st.image(shap_path, use_column_width=True)

with tab3:
    st.markdown("""
    ### About this System
    This system predicts the required customer churn risk based on telecom data. 
    It includes:
    - **Advanced Feature Engineering** (CLV, Risk Scoring)
    - **Machine Learning**: Random Forest / XGBoost / Logistic Regression Model Selection.
    - **Explainability**: SHAP Values feature reasoning.
    
    *Built with Python, Scikit-Learn, SHAP, and Streamlit.*
    """)
