import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def preprocess_data(df, is_training=True):
    """
    Preprocess the data:
    - Handle missing values
    - Convert Target to 0/1
    - Drop unnecessary columns
    - Categorical Encoding
    - Scaling
    """
    df = df.copy()
    
    # 1. Handle missing values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # Drop customerID as it's not useful for prediction
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
        
    # Convert 'Churn' to 0/1 if it exists
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
    # Separate numeric and categorical columns
    target = 'Churn'
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if target in categorical_cols:
        categorical_cols.remove(target)
        
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if target in numerical_cols:
        numerical_cols.remove(target)
        
    # One-Hot Encoding for categorical features
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Feature Scaling
    # Assuming models directory exists two levels up from src? No, one level up.
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(models_dir, exist_ok=True)
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    
    # Update numerical_cols after get_dummies (some might have been added or removed? No.)
    # Let's be careful to only scale original numerical cols
    if is_training:
        scaler = StandardScaler()
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
        joblib.dump(scaler, scaler_path)
    else:
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            # Ensure columns exist before transforming
            cols_to_scale = [c for c in numerical_cols if c in df.columns]
            df[cols_to_scale] = scaler.transform(df[cols_to_scale])
        else:
            print("Warning: Scaler file not found. Skipping scaling.")
            
    return df

if __name__ == "__main__":
    df = pd.read_csv('../data/telecom_churn.csv')
    df_preprocessed = preprocess_data(df)
    print("Preprocessing complete. Shape:", df_preprocessed.shape)
