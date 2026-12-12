"""Machine learning module: trains, compares and saves the best churn model."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from .config import (CHARTS_DIR, METRICS_PATH, MODEL_PATH, NUMERIC_COLS,
                     RANDOM_STATE, ROC_PATH)
from .data_loader import load_data
from .preprocessing import prepare_data

TREE_MODELS = {"Random Forest", "XGBoost", "Gradient Boosting"}


def get_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_STATE),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1)
    except ImportError:  # graceful fallback if xgboost is not installed
        models["Gradient Boosting"] = GradientBoostingClassifier(random_state=RANDOM_STATE)
    return models


def _save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _feature_importance(model, columns) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    else:
        vals = np.abs(model.coef_[0])
    return pd.Series(vals, index=columns).sort_values(ascending=False)


def plot_roc(roc_data):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, d in roc_data.items():
        ax.plot(d["fpr"], d["tpr"], lw=2, label=f"{name} (AUC = {d['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves - model comparison")
    ax.legend(loc="lower right")
    _save_fig(fig, "06_roc_curves.png")


def plot_confusion_matrices(cms):
    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 4.2))
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    _save_fig(fig, "07_confusion_matrices.png")


def plot_feature_importance(model, columns, name):
    imp = _feature_importance(model, columns).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color="#4C78A8")
    kind = "|coefficient|" if not hasattr(model, "feature_importances_") else "importance"
    ax.set_title(f"Top 15 features ({kind}) - {name}")
    _save_fig(fig, "08_feature_importance.png")


def plot_shap(model, X_test, name) -> bool:
    """SHAP explainability chart (bonus). Returns False if shap is unavailable."""
    try:
        import shap
        sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
        sv = shap.TreeExplainer(model).shap_values(sample)
        if isinstance(sv, list):
            sv = sv[1]
        elif getattr(sv, "ndim", 2) == 3:
            sv = sv[:, :, 1]
        plt.figure()
        shap.summary_plot(sv, sample, show=False, max_display=15)
        plt.title(f"SHAP summary - {name}")
        plt.savefig(CHARTS_DIR / "09_shap_summary.png", dpi=130, bbox_inches="tight")
        plt.close("all")
        return True
    except Exception as exc:  # noqa: BLE001 - explainability is optional
        print(f"  [skip] SHAP chart not generated: {exc}")
        plt.close("all")
        return False


def train_and_evaluate(save: bool = True, verbose: bool = True):
    df = load_data()
    data = prepare_data(df)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    if verbose:
        s = data["smote_info"]
        print(f"  SMOTE: minority class {s['minority_before']} -> {s['minority_after']}")

    rows, roc_data, cms, fitted = [], {}, {}, {}
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred),
                     "Recall": recall_score(y_test, pred),
                     "F1": f1_score(y_test, pred),
                     "ROC-AUC": auc})
        roc_data[name] = {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist(), "auc": float(auc)}
        cms[name] = confusion_matrix(y_test, pred)
        fitted[name] = model
        if verbose:
            print(f"  trained {name:<20} F1={rows[-1]['F1']:.3f}  ROC-AUC={auc:.3f}")

    metrics = pd.DataFrame(rows).round(4).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    best_name = metrics.loc[0, "Model"]
    best_model = fitted[best_name]

    plot_roc(roc_data)
    plot_confusion_matrices(cms)
    plot_feature_importance(best_model, X_train.columns, best_name)
    explain_name = best_name if best_name in TREE_MODELS else next(
        n for n in metrics["Model"] if n in TREE_MODELS)
    plot_shap(fitted[explain_name], X_test, explain_name)

    bundle = {"model": best_model, "model_name": best_name, "scaler": data["scaler"],
              "feature_columns": data["feature_columns"], "numeric_cols": NUMERIC_COLS,
              "metrics": metrics.set_index("Model").loc[best_name].to_dict()}
    if save:
        joblib.dump(bundle, MODEL_PATH)
        metrics.to_csv(METRICS_PATH, index=False)
        ROC_PATH.write_text(json.dumps(roc_data))
    if verbose:
        print(f"  best model: {best_name} (saved to {MODEL_PATH.name})")
    return metrics, bundle
