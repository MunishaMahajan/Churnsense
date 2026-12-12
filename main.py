"""ChurnSense pipeline runner:  python main.py"""
from src.data_loader import load_data
from src.eda import run_eda
from src.report import build_report
from src.train_models import train_and_evaluate


def run_pipeline(verbose: bool = True):
    log = print if verbose else (lambda *a, **k: None)
    log("[1/4] Loading data ...")
    df = load_data()
    log(f"      {df.shape[0]} rows x {df.shape[1]} columns")
    log("[2/4] Running EDA and saving charts ...")
    run_eda(df)
    log("[3/4] Preprocessing + training models ...")
    metrics, _ = train_and_evaluate(verbose=verbose)
    log("\n" + metrics.to_string(index=False) + "\n")
    log("[4/4] Building HTML report ...")
    path = build_report()
    log(f"Done. Report: {path}\nLaunch the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    run_pipeline()
