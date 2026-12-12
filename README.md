# 📉 ChurnSense: An End-to-End Customer Churn Prediction & Analytics System

ChurnSense takes raw telecom customer data and turns it into a trained model, an interactive
dashboard, business insights and an auto-generated report. The whole project is pure Python.

**Dataset:** IBM Telco Customer Churn (7,043 customers, 20 features, 26.5% churn rate).

## ✨ Features

| Module | What it does | File |
|---|---|---|
| Data acquisition | Loads and cleans the CSV (blank `TotalCharges`, Yes/No fields) and caches it | `src/data_loader.py` |
| EDA | Shape, nulls, duplicates, class imbalance, 5 saved charts | `src/eda.py` |
| Feature engineering | One-hot encoding, stratified split, scaling, **SMOTE on the training set only** | `src/preprocessing.py` |
| Machine learning | Logistic Regression, Random Forest and XGBoost compared on 5 metrics; best model saved with joblib | `src/train_models.py` |
| Explainability | Feature importance plus a **SHAP** summary plot | `src/train_models.py` |
| Inference | Churn probability, risk level and rule-based retention actions for one customer | `src/predict.py` |
| Business insights | Insights computed from the data, plus revenue-at-risk | `src/insights.py` |
| Report | Self-contained HTML report with embedded charts | `src/report.py` |
| Dashboard | 4-tab Streamlit app | `app.py` |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[telco_churn.csv] --> B[data_loader]
    B --> C[eda: stats + charts]
    B --> D[preprocessing: encode, scale, SMOTE]
    D --> E[train_models: LR / RF / XGBoost]
    E --> F[(models/best_model.pkl)]
    E --> G[metrics, ROC, SHAP charts]
    B --> H[insights]
    F --> I[predict]
    C & G & H --> J[report.html]
    F & I & C & G & H --> K[Streamlit dashboard: app.py]
```

## 🗂️ Folder structure

```
ChurnSense/
├── data/telco_churn.csv
├── src/
│   ├── config.py          # paths and constants
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train_models.py
│   ├── predict.py
│   ├── insights.py
│   └── report.py
├── models/best_model.pkl   # created by main.py
├── outputs/
│   ├── charts/             # 9 PNG charts
│   ├── model_metrics.csv
│   └── report.html
├── tests/test_pipeline.py
├── main.py                 # runs the full pipeline
├── app.py                  # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🚀 How to run

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run the whole pipeline (EDA -> training -> report), about 1 minute
python main.py

# 4. launch the dashboard
streamlit run app.py

# 5. (optional) run the tests
pytest -q
```

The dashboard trains the model automatically on first launch if `models/best_model.pkl` is missing.

## 📈 Results (20% held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.783 | 0.583 | 0.636 | 0.609 | **0.839** |
| XGBoost | 0.779 | 0.577 | 0.634 | 0.604 | 0.836 |
| Random Forest | 0.756 | 0.531 | 0.682 | 0.597 | 0.835 |

The best model is chosen by ROC-AUC. The three models score very close together, which is typical for this
dataset. Most of the signal is in a few simple features (contract, tenure, internet service), so a regularised
linear model does as well as the tree ensembles. The tree models are still used for the SHAP plot.

## 💡 Key business findings

* Month-to-month customers churn at about **43%**, versus about **3%** on two-year contracts.
* Fiber optic customers churn at about **42%**, versus about **19%** for DSL.
* Electronic-check payers churn at about **45%**, versus about **15-19%** for other payment methods.
* Customers without Tech Support or Online Security churn at about **42%**, versus about **15%** with them.
* Churned customers accounted for roughly **$139K of monthly revenue (about 30%)**.

The dashboard and report calculate these figures from the data, so they stay correct if the dataset changes.

## 🎤 Viva cheat-sheet

**Why SMOTE only on the training set?**
Applying it before the split would put synthetic copies of test-set neighbours into training, which is data
leakage and inflates the scores. The test set here stays untouched and keeps the real 26.5% churn rate.

**Why ROC-AUC and F1 and not only accuracy?**
About 73% of customers stay, so a model that always says "stay" would score 73% accuracy and be useless.
ROC-AUC measures ranking quality and F1 balances precision with recall on the churn class.

**Why did Logistic Regression win?**
The signal is mostly simple and nearly linear. Ensembles gain little here, and a linear model is easier to
explain to a business audience.

**How is the prediction tab computed?**
The form values are one-hot encoded with the same column order as training, the numeric columns go through the
saved `StandardScaler`, and the saved model returns `predict_proba`.

**Limitations and future work:**
SMOTE interpolates between one-hot columns, so synthetic rows contain fractional values (SMOTE-NC would handle
this better). The data is a single static snapshot with no time dimension. Next steps are hyperparameter search
with cross-validation, threshold tuning for a chosen cost of a missed churner, and deployment on Streamlit
Community Cloud.

## ☁️ Deploy for free

1. Push this folder to a GitHub repository (keep `models/` and `outputs/` so the app starts instantly).
2. Go to https://share.streamlit.io, connect the repo and set the main file to `app.py`.

## 📚 Dataset credit

IBM Telco Customer Churn sample dataset (public).
