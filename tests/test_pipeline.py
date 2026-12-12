"""Smoke tests:  pytest -q   (run `python main.py` once first)."""
import pandas as pd

from src.data_loader import load_data
from src.insights import compute_insights
from src.predict import predict_churn
from src.preprocessing import prepare_data


def test_data_loads_clean():
    df = load_data()
    assert df.shape == (7043, 21)
    assert df["TotalCharges"].isna().sum() == 0


def test_smote_balances_training_only():
    d = prepare_data(load_data())
    assert d["y_train"].mean() == 0.5          # balanced after SMOTE
    assert abs(d["y_test"].mean() - 0.265) < 0.01  # test set untouched


def test_prediction_is_probability():
    cust = {"gender": "Male", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
            "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0}
    res = predict_churn(cust)
    assert 0.0 <= res["probability"] <= 1.0
    safe = dict(cust, tenure=60, Contract="Two year", PaymentMethod="Credit card (automatic)",
                InternetService="DSL", MonthlyCharges=45.0, TechSupport="Yes")
    assert predict_churn(safe)["probability"] < res["probability"]


def test_insights_generated():
    assert len(compute_insights(load_data())) >= 6
