"""Inference module: load the saved model and score a single customer."""
import joblib
import pandas as pd

from .config import MODEL_PATH
from .preprocessing import transform_input

_BUNDLE = None


def load_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Run `python main.py` first.")
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def risk_level(prob: float) -> str:
    return "Low" if prob < 0.30 else "Medium" if prob < 0.60 else "High"


def retention_actions(c: dict) -> list:
    """Simple rule-based retention suggestions derived from the EDA findings."""
    actions = []
    if c.get("Contract") == "Month-to-month":
        actions.append("Offer a discount to move the customer to a 1- or 2-year contract.")
    if c.get("InternetService") != "No" and c.get("TechSupport") == "No":
        actions.append("Bundle free/discounted Tech Support for the first months.")
    if c.get("InternetService") != "No" and c.get("OnlineSecurity") == "No":
        actions.append("Offer an Online Security trial - protected customers churn less.")
    if c.get("PaymentMethod") == "Electronic check":
        actions.append("Incentivise switching to automatic payment (card / bank transfer).")
    if c.get("InternetService") == "Fiber optic" and float(c.get("MonthlyCharges", 0)) > 85:
        actions.append("Review pricing - high-bill fiber customers are a flight risk.")
    if int(c.get("tenure", 0)) <= 12:
        actions.append("Enrol in an onboarding / first-year loyalty programme.")
    return actions or ["Customer looks stable - continue standard engagement."]


def predict_churn(customer: dict) -> dict:
    """Return churn probability, predicted label, risk level and suggested actions."""
    b = load_bundle()
    row = dict(customer)
    row.setdefault("TotalCharges", float(row["tenure"]) * float(row["MonthlyCharges"]))
    X = transform_input(pd.DataFrame([row]), b["feature_columns"], b["scaler"])
    prob = float(b["model"].predict_proba(X)[0, 1])
    return {"probability": prob, "will_churn": prob >= 0.5,
            "risk": risk_level(prob), "actions": retention_actions(row),
            "model": b["model_name"]}
