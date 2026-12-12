"""Central configuration for ChurnSense (paths, constants)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.csv"
ROC_PATH = OUTPUTS_DIR / "roc_data.json"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"
REPORT_PATH = OUTPUTS_DIR / "report.html"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Churn"
ID_COL = "customerID"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

for _d in (MODELS_DIR, OUTPUTS_DIR, CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
