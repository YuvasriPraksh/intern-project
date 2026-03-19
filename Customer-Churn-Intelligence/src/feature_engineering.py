import pandas as pd
import numpy as np

def generate_features(df):
    """
    Generate new features as required:
    - Avg revenue per month
    - Customer lifetime value
    - Service count per user
    - Contract risk score
    """
    df = df.copy()
    
    # TotalCharges can be ' ', let's fix it first so we can use it
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    
    # 1. Avg revenue per month
    # We can use MonthlyCharges directly, or TotalCharges / tenure
    # Using TotalCharges / tenure (avoiding div by zero)
    df['AvgRevenuePerMonth'] = df.apply(
        lambda row: row['TotalCharges'] / row['tenure'] if row['tenure'] > 0 else row['MonthlyCharges'], 
        axis=1
    )
    
    # 2. Customer lifetime value (TotalCharges is a proxy, but let's define as tenure * MonthlyCharges)
    df['CLV'] = df['tenure'] * df['MonthlyCharges']
    
    # 3. Service count per user
    # Count of services like PhoneService, MultipleLines, InternetService (not No), OnlineSecurity, etc.
    services = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    def count_services(row):
        count = 0
        for svc in services:
            if svc in row and row[svc] == 'Yes':
                count += 1
        return count
        
    df['ServiceCount'] = df.apply(count_services, axis=1)
    
    # 4. Contract risk score
    # Month-to-month = 3, One year = 2, Two year = 1
    risk_map = {'Month-to-month': 3, 'One year': 2, 'Two year': 1}
    df['ContractRiskScore'] = df['Contract'].map(risk_map)
    
    return df

if __name__ == "__main__":
    df = pd.read_csv('../data/telecom_churn.csv')
    df = generate_features(df)
    print("Feature engineering complete. Shape:", df.shape)
