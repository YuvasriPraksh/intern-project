import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, roc_curve
import joblib
import shap
import os

def evaluate(model_path, test_data_path, results_dir):
    model = joblib.load(model_path)
    df_test = pd.read_csv(test_data_path)
    
    # Separation
    X_test = df_test.drop('Churn', axis=1)
    y_test = df_test['Churn']
    
    # Prediction
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred # fallback
        
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob)
    }
    
    print("\n--- Model Evaluation ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'))
    plt.close()
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='blue', label=f'ROC Curve (AUC = {metrics["ROC-AUC"]:.4f})')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'roc_curve.png'))
    plt.close()
    
    # 3. SHAP Explainability
    print("\nGenerating SHAP Summary Plot...")
    
    # For tree-based models
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        
        plt.figure(figsize=(10, 8))
        # Handle different SHAP output formats (binary vs multiclass)
        if isinstance(shap_values, list):
            shap.summary_plot(shap_values[1], X_test, show=False)
        else:
            shap.summary_plot(shap_values, X_test, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'shap_summary.png'))
        plt.close()
        print("SHAP explanation saved.")
    except Exception as e:
        print(f"SHAP explanation failed or model not supported: {e}")
        # Use KernelExplainer as fallback if possible (usually slow, skip for large datasets)

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')
    test_data_path = os.path.join(base_dir, 'data', 'test_data.csv')
    results_dir = os.path.join(base_dir, 'results')
    
    evaluate(model_path, test_data_path, results_dir)
