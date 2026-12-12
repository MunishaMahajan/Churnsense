"""ChurnSense - interactive Streamlit dashboard.   Run:  streamlit run app.py"""
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (CHARTS_DIR, EDA_SUMMARY_PATH, METRICS_PATH, MODEL_PATH,
                        REPORT_PATH, ROC_PATH)
from src.data_loader import load_data
from src.eda import churn_rate_by
from src.insights import compute_insights, revenue_at_risk
from src.predict import load_bundle, predict_churn

st.set_page_config(page_title="ChurnSense", page_icon="📉", layout="wide")


# ---------- make sure the pipeline artefacts exist (first run only) ----------
def _ready() -> bool:
    return MODEL_PATH.exists() and METRICS_PATH.exists() and ROC_PATH.exists()


if not _ready():
    with st.spinner("First run: training models and generating charts (about a minute)..."):
        from main import run_pipeline
        run_pipeline(verbose=False)


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data()


df = get_data()
bundle = load_bundle()
metrics = pd.read_csv(METRICS_PATH)
summary = json.loads(EDA_SUMMARY_PATH.read_text())

st.title("📉 ChurnSense")
st.caption("End-to-end customer churn prediction & analytics system  ·  Telco Customer Churn dataset")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview & EDA", "🤖 Model comparison", "🔮 Predict churn", "💡 Business insights"])

# ============================ TAB 1: OVERVIEW =============================
with tab1:
    c = st.columns(5)
    c[0].metric("Customers", f"{summary['rows']:,}")
    c[1].metric("Columns", summary["columns"])
    c[2].metric("Churn rate", f"{summary['churn_rate_pct']}%")
    c[3].metric("Missing values", summary["missing_values"])
    c[4].metric("Imbalance (stay:churn)", f"{summary['imbalance_ratio']}:1")

    st.subheader("Dataset preview")
    st.dataframe(df.head(50), width="stretch", height=250)

    st.subheader("Explore churn by feature")
    feat = st.selectbox("Choose a feature", [c for c in df.columns if c not in ("customerID", "Churn", "MonthlyCharges", "TotalCharges")],
                        index=list(df.columns).index("Contract") - 1)
    st.bar_chart(churn_rate_by(df, feat), y_label="Churn rate (%)")

    st.subheader("Generated EDA charts")
    left, right = st.columns(2)
    left.image(str(CHARTS_DIR / "01_class_balance.png"))
    right.image(str(CHARTS_DIR / "05_tenure_churn.png"))
    st.image(str(CHARTS_DIR / "02_numeric_distributions.png"))
    st.image(str(CHARTS_DIR / "03_churn_by_categories.png"))
    st.image(str(CHARTS_DIR / "04_correlation_heatmap.png"))

# ========================== TAB 2: MODEL COMPARISON =======================
with tab2:
    st.success(f"🏆 Best model (by ROC-AUC): **{bundle['model_name']}**")
    st.dataframe(
        metrics.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                    color="#cdeccd").format({c: "{:.3f}" for c in metrics.columns[1:]}),
        width="stretch", hide_index=True)
    st.caption("All metrics are computed on a held-out 20% test set. SMOTE was applied to the training set only.")

    roc = json.loads(ROC_PATH.read_text())
    a, b = st.columns(2)
    with a:
        st.subheader("ROC curves")
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, d in roc.items():
            ax.plot(d["fpr"], d["tpr"], lw=2, label=f"{name} ({d['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(loc="lower right")
        st.pyplot(fig)
    with b:
        st.subheader("Feature importance")
        st.image(str(CHARTS_DIR / "08_feature_importance.png"))
    st.subheader("Confusion matrices")
    st.image(str(CHARTS_DIR / "07_confusion_matrices.png"))
    shap_path = CHARTS_DIR / "09_shap_summary.png"
    if shap_path.exists():
        st.subheader("SHAP explainability")
        st.image(str(shap_path))

# ============================ TAB 3: PREDICT ==============================
with tab3:
    st.subheader("Enter customer details")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Profile**")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
    with c2:
        st.markdown("**Services**")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multi = st.selectbox("Multiple lines", ["No", "Yes"]) if phone == "Yes" else "No phone service"
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        addons = {}
        for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]:
            addons[col] = (st.selectbox(col, ["No", "Yes"]) if internet != "No"
                           else "No internet service")
    with c3:
        st.markdown("**Contract & billing**")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0, 0.05)
        st.caption(f"Total charges (estimated): ${tenure * monthly:,.2f}")

    if st.button("🔮 Predict churn", type="primary"):
        customer = {"gender": gender, "SeniorCitizen": senior, "Partner": partner,
                    "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
                    "MultipleLines": multi, "InternetService": internet, **addons,
                    "Contract": contract, "PaperlessBilling": paperless,
                    "PaymentMethod": payment, "MonthlyCharges": monthly,
                    "TotalCharges": tenure * monthly}
        res = predict_churn(customer)
        r1, r2 = st.columns([1, 2])
        r1.metric("Churn probability", f"{res['probability'] * 100:.1f}%")
        r1.progress(min(max(res["probability"], 0.0), 1.0))
        msg = f"{res['risk']} risk - model predicts the customer will {'**churn**' if res['will_churn'] else '**stay**'}."
        {"Low": r2.success, "Medium": r2.warning, "High": r2.error}[res["risk"]](msg)
        r2.markdown("**Suggested retention actions**")
        for a in res["actions"]:
            r2.markdown(f"- {a}")
        st.caption(f"Scored with: {res['model']}")

# =========================== TAB 4: INSIGHTS ==============================
with tab4:
    rev = revenue_at_risk(df)
    k = st.columns(3)
    k[0].metric("Monthly revenue lost to churn", f"${rev['monthly_lost']:,.0f}")
    k[1].metric("Share of monthly revenue", f"{rev['pct_lost']:.1f}%")
    k[2].metric("Annualised impact", f"${rev['annual_lost']:,.0f}")
    st.divider()
    for ins in compute_insights(df):
        with st.container(border=True):
            st.markdown(f"**{ins['title']}**")
            st.write(ins["text"])
            st.caption(f"➡️ Recommended action: {ins['action']}")
    st.divider()
    if st.button("📄 Regenerate HTML report"):
        from src.report import build_report
        build_report()
        st.success("Report regenerated.")
    if REPORT_PATH.exists():
        st.download_button("⬇️ Download full report (HTML)", REPORT_PATH.read_bytes(),
                           file_name="churnsense_report.html", mime="text/html")
