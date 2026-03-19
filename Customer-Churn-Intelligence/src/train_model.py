import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import os

from preprocessing import preprocess_data
from feature_engineering import generate_features

def train_and_evaluate():
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'telecom_churn.csv')
    df = pd.read_csv(data_path)
    
    # 1. Feature Engineering
    df = generate_features(df)
    
    # 2. Preprocessing
    df = preprocess_data(df, is_training=True)
    
    # 3. Split features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn'].replace({'Yes': 1, 'No': 0}) 
    # replace yes/no is handled in preprocess_data if 'Churn' is there. Let's ensure it's int
    y = y.astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Save test set for later evaluation script if needed
    test_data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'test_data.csv')
    X_test_df = X_test.copy()
    X_test_df['Churn'] = y_test
    X_test_df.to_csv(test_data_path, index=False)
    
    models = {
        'LogisticRegression': (LogisticRegression(max_iter=1000, random_state=42), {
            'C': [0.1, 1.0, 10.0]
        }),
        'RandomForest': (RandomForestClassifier(random_state=42), {
            'n_estimators': [50, 100],
            'max_depth': [5, 10, None]
        }),
        'XGBoost': (XGBClassifier(random_state=42, eval_metric='logloss'), {
            'n_estimators': [50, 100],
            'learning_rate': [0.01, 0.1],
            'max_depth': [3, 5]
        })
    }
    
    best_model = None
    best_score = 0
    best_model_name = ""
    
    print("Training models with GridSearchCV...")
    for name, (model, params) in models.items():
        print(f"Training {name}...")
        grid = GridSearchCV(model, params, cv=5, scoring='roc_auc', n_jobs=-1)
        grid.fit(X_train, y_train)
        print(f"Best ROC-AUC for {name}: {grid.best_score_:.4f}")
        
        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_model = grid.best_estimator_
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with ROC-AUC = {best_score:.4f}")
    
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'best_model.pkl')
    
    joblib.dump(best_model, model_path)
    
    # Save column names for SHAP and prediction mapping
    cols_path = os.path.join(models_dir, 'train_columns.pkl')
    joblib.dump(list(X_train.columns), cols_path)
    print(f"Model and columns saved successfully.")

if __name__ == "__main__":
    train_and_evaluate()
