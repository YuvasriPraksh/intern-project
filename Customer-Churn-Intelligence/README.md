# 🎯 Customer Churn Prediction & Retention Intelligence System

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-171515?style=for-the-badge&logo=xgboost&logoColor=white)

An industry-grade, end-to-end Machine Learning project designed to predict customer churn in the telecom sector and provide actionable insights and retention strategies. 

## 📌 Project Overview
The **Customer Churn Intelligence System** goes beyond basic ML by integrating predictive modeling, explainable AI (SHAP), and an interactive UI. The main aim is to identify at-risk customers *before* they churn, allowing businesses to launch proactive retention campaigns.

**Key Features:**
- **Robust Data Pipeline**: Data ingestion, missing value imputation, and robust preprocessing.
- **Advanced Feature Engineering**: Customer Lifetime Value (CLV), Avg Revenue Per Month, Service Count, and Contract Risk Scores.
- **Ensemble Model Training**: Tested Logistic Regression, Random Forest, and XGBoost with GridSearchCV hyperparameter tuning.
- **Explainable AI (XAI)**: SHAP values explain *why* individuals are churning.
- **Interactive UI**: A sleek, dynamic Streamlit dashboard to predict real-time churn probabilities based on input variables.

---

## 📂 Project Structure

```text
Customer-Churn-Intelligence/
│
├── data/
│   └── telecom_churn.csv            # Original dataset
│   └── test_data.csv                # Extracted holdout set for evaluation
│
├── notebooks/
│   └── churn_analysis.ipynb         # EDA, Insights and Prototype Pipeline
│
├── src/
│   ├── preprocessing.py             # Data loading, encoding, scaling 
│   ├── feature_engineering.py       # Extracting advanced features
│   ├── train_model.py               # Model training script
│   ├── evaluate_model.py            # Evaluation & metrics generation
│   └── predict.py                   # Single inference script function
│
├── models/                          # Serialized Joblib assets 
│   ├── best_model.pkl               # Optimized classifier (XGBoost/RF)
│   ├── scaler.pkl                   # StandardScaler object
│   └── train_columns.pkl            # Columns order tracker
│
├── results/                         # Generated visualizations and metric plots
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── shap_summary.png
│
├── dashboard/
│   └── app.py                       # Streamlit web application
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Details
The model uses the **Telco Customer Churn Database**:
- **Rows**: ~7,043
- **Objective Feature**: `Churn` (Target)
- **Feature Set**: Customer Demographics, Subscription Services Setup, and Account Financial Information.

---

## 💻 Tech Stack
- **Language**: Python 3.9+
- **Data Wrangling**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Machine Learning**: Scikit-Learn, XGBoost
- **Explainability**: SHAP (SHapley Additive exPlanations)
- **Web Dashboard**: Streamlit

---

## 🧠 Machine Learning Pipeline

1. **Preprocessing**: 
   - Cleaned `TotalCharges` (handled blanks to 0).
   - Removed highly correlating or non-predictive variables (e.g., `customerID`).
   - Standard Scaled numeric data and One-Hot Encoded categoricals.
2. **Modeling**: 
   - Utilized `GridSearchCV` to validate optimal models.
   - Tuned `max_depth`, `learning_rate` and `estimators`.
   - The primary objective metric optimized was **ROC-AUC** to balance True Positive/False Positive rates.
3. **Evaluation**:
   - Monitored Precision, Recall, Accuracy, and F1 Score on the holdout test set. 

---

## 💡 Key Business Insights
- Customers utilizing **Month-to-month contracts** are the most prone to churn. Migrating them to long-term commitments significantly mitigates churn risk.
- Lack of additional utility services (e.g. **Online Security** and **Tech Support**) is highly predictive of leaving.
- High monthly charges directly impact churn. Targeted temporary promotional discounts for expensive plans boost retention strategies.
- **Tenure** shows an inverse relationship with churn. Retaining a customer in the initial 12 months is the paramount hurdle to ensuring long-term lifetime value (CLV).

---

## 🚀 How to Run the Project Locally

### 1. Clone & Set Up the Environment
```bash
git clone https://github.com/your-username/Customer-Churn-Intelligence.git
cd Customer-Churn-Intelligence

# Recommended: Create a virtual environment
python -m venv venv
venv\Scripts\activate   # For Windows

# Install libraries
pip install -r requirements.txt
```

### 2. Download the Dataset
The dataset will be saved internally inside `data/telecom_churn.csv` (using the Powershell script or by simply downloading via given links from the IBM/Kaggle dataset repository).

### 3. Build & Train the Model
This will automatically extract features, encode, train via GridSearch, and save assets.
```bash
python src/train_model.py
```

### 4. Evaluate the Model (Optional)
Generate the `results/` metrics: Accuracy, ROC, SHAP value plots.
```bash
python src/evaluate_model.py
```

### 5. Launch the Dashboard
Start the local Streamlit application:
```bash
streamlit run dashboard/app.py
```

---
*Developed as a high-performance framework. Resume / Internship Ready Showcase.*
