import pandas as pd
import numpy as np
import joblib
import os
from src.preprocessing import preprocess_data
from src.feature_engineering import generate_features

def predict_single(data_dict):
    """
    Predict churn for a single customer.
    Args:
        data_dict (dict): Dictionary with customer features
    Returns:
        prediction (int): 1 for Churn, 0 for No Churn
        probability (float): Probability of Churn
    """
    df = pd.DataFrame([data_dict])
    
    # Generate features
    df = generate_features(df)
    
    # Preprocess
    df = preprocess_data(df, is_training=False)
    
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')
    cols_path = os.path.join(base_dir, 'models', 'train_columns.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train the model first.")
        
    model = joblib.load(model_path)
    train_columns = joblib.load(cols_path)
    
    # Align dataframe columns with training columns
    # Missing columns will be filled with 0
    # Extra columns will be dropped
    for col in train_columns:
        if col not in df.columns:
            df[col] = 0
            
    df = df[train_columns]
    
    prediction = model.predict(df)[0]
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(df)[0][1]
    else:
        probability = 1.0 if prediction == 1 else 0.0
        
    return prediction, probability

if __name__ == "__main__":
    sample_customer = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 24,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.5,
        'TotalCharges': 2000.0
    }
    
    pred, prob = predict_single(sample_customer)
    print(f"Prediction: {'Churn' if pred else 'No Churn'}, Probability: {prob:.4f}")
