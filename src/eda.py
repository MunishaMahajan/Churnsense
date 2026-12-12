"""Exploratory Data Analysis module: statistics + charts saved to outputs/charts."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CHARTS_DIR, EDA_SUMMARY_PATH, ID_COL, NUMERIC_COLS, TARGET

sns.set_theme(style="whitegrid")
PALETTE = {"No": "#4C78A8", "Yes": "#E45756"}
KEY_CATEGORICALS = ["Contract", "InternetService", "PaymentMethod",
                    "TechSupport", "OnlineSecurity", "PaperlessBilling"]


def summarize(df: pd.DataFrame) -> dict:
    """Auto-generate headline statistics (shape, nulls, class imbalance...)."""
    churned = int((df[TARGET] == "Yes").sum())
    retained = int((df[TARGET] == "No").sum())
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "churned": churned,
        "retained": retained,
        "churn_rate_pct": round(100 * churned / len(df), 2),
        "imbalance_ratio": round(retained / churned, 2),
        "numeric_summary": df[NUMERIC_COLS].describe().round(2).to_dict(),
    }
    EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    return summary


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.Series:
    """Churn rate (%) per category of `col` (also used by the dashboard)."""
    if col == "tenure":
        bins = [-1, 12, 24, 36, 48, 60, 72]
        labels = ["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
        key = pd.cut(df["tenure"], bins=bins, labels=labels)
    else:
        key = df[col]
    return (df[TARGET].eq("Yes").groupby(key, observed=True).mean() * 100).round(2)


def _save(fig, name: str) -> str:
    path = CHARTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_class_balance(df):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.countplot(data=df, x=TARGET, hue=TARGET, palette=PALETTE, legend=False, ax=ax)
    total = len(df)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.0f}\n({100 * p.get_height() / total:.1f}%)",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=10)
    ax.set_title("Class balance: Churn vs Retained")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    return _save(fig, "01_class_balance.png")


def plot_numeric_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(data=df, x=col, hue=TARGET, palette=PALETTE, kde=True,
                     stat="density", common_norm=False, ax=ax)
        ax.set_title(f"{col} by churn")
    return _save(fig, "02_numeric_distributions.png")


def plot_churn_by_category(df):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), KEY_CATEGORICALS):
        rates = churn_rate_by(df, col)
        ax.bar(rates.index.astype(str), rates.values, color="#E45756")
        for i, v in enumerate(rates.values):
            ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
        ax.set_title(f"Churn rate by {col}")
        ax.set_ylabel("Churn rate (%)")
        ax.set_ylim(0, max(rates.values) * 1.2)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
    return _save(fig, "03_churn_by_categories.png")


def plot_correlation_heatmap(df):
    enc = pd.get_dummies(df.drop(columns=[ID_COL]), drop_first=True, dtype=int)
    target_col = f"{TARGET}_Yes"
    top = enc.corr()[target_col].abs().sort_values(ascending=False).head(14).index
    corr = enc[top].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Correlation heatmap (features most correlated with churn)")
    return _save(fig, "04_correlation_heatmap.png")


def plot_tenure_churn(df):
    rates = churn_rate_by(df, "tenure")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rates.index.astype(str), rates.values, marker="o", color="#E45756", lw=2.5)
    for i, v in enumerate(rates.values):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_title("Churn rate by tenure (months)")
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, max(rates.values) * 1.2)
    return _save(fig, "05_tenure_churn.png")


def run_eda(df: pd.DataFrame) -> dict:
    """Run the full EDA: summary JSON + all charts."""
    summary = summarize(df)
    paths = [plot_class_balance(df), plot_numeric_distributions(df),
             plot_churn_by_category(df), plot_correlation_heatmap(df),
             plot_tenure_churn(df)]
    summary["charts"] = paths
    return summary
