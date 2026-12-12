"""Auto-generated report: a self-contained HTML file with charts embedded."""
import base64
import datetime as dt

import pandas as pd

from .config import CHARTS_DIR, METRICS_PATH, REPORT_PATH
from .data_loader import load_data
from .eda import summarize
from .insights import compute_insights, revenue_at_risk
from .predict import load_bundle

CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f6fa;color:#1f2933}
header{background:linear-gradient(120deg,#1f3a93,#4C78A8);color:#fff;padding:36px 48px}
header h1{margin:0 0 6px;font-size:30px} header p{margin:0;opacity:.85}
main{max-width:1100px;margin:auto;padding:24px 32px}
section{background:#fff;border-radius:10px;padding:22px 28px;margin:20px 0;box-shadow:0 1px 4px rgba(0,0,0,.08)}
h2{color:#1f3a93;border-bottom:2px solid #e4e9f2;padding-bottom:6px}
.kpis{display:flex;gap:14px;flex-wrap:wrap}
.kpi{flex:1;min-width:150px;background:#eef2fb;border-radius:8px;padding:14px;text-align:center}
.kpi b{display:block;font-size:24px;color:#1f3a93}
table{border-collapse:collapse;width:100%;font-size:14px} th,td{padding:8px 10px;border-bottom:1px solid #e4e9f2;text-align:right}
th{background:#eef2fb} th:first-child,td:first-child{text-align:left}
img{max-width:100%;border:1px solid #e4e9f2;border-radius:6px;margin:8px 0}
.ins{border-left:4px solid #E45756;padding:6px 14px;margin:12px 0;background:#fff7f7}
.ins small{color:#52606d} footer{text-align:center;color:#7b8794;padding:20px}
"""


def _img(name: str, caption: str) -> str:
    p = CHARTS_DIR / name
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'


def build_report() -> str:
    df = load_data()
    s = summarize(df)
    metrics = pd.read_csv(METRICS_PATH)
    bundle = load_bundle()
    rev = revenue_at_risk(df)
    best = bundle["model_name"]

    kpis = "".join(f'<div class="kpi"><b>{v}</b>{k}</div>' for k, v in [
        ("Customers", f"{s['rows']:,}"), ("Features", s["columns"] - 2),
        ("Churn rate", f"{s['churn_rate_pct']}%"), ("Missing values", s["missing_values"]),
        ("Best model", best), ("Best ROC-AUC", f"{bundle['metrics']['ROC-AUC']:.3f}")])

    insights = "".join(
        f'<div class="ins"><b>{i["title"]}</b><br>{i["text"]}<br><small>Recommended action: {i["action"]}</small></div>'
        for i in compute_insights(df))

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>ChurnSense Report</title><style>{CSS}</style></head><body>
<header><h1>ChurnSense - Customer Churn Analytics Report</h1>
<p>Generated {dt.datetime.now():%d %b %Y, %H:%M} &middot; Dataset: Telco Customer Churn</p></header><main>
<section><h2>1. Executive summary</h2><div class="kpis">{kpis}</div>
<p>{s['churned']:,} of {s['rows']:,} customers churned ({s['churn_rate_pct']}%), putting
<b>${rev['monthly_lost']:,.0f}/month</b> of recurring revenue at risk. The best model
(<b>{best}</b>) was selected on ROC-AUC using a held-out 20% test set.</p></section>
<section><h2>2. Exploratory data analysis</h2>
<p>Shape: {s['rows']:,} rows x {s['columns']} columns &middot; Missing values: {s['missing_values']}
&middot; Duplicates: {s['duplicate_rows']} &middot; Class imbalance: {s['imbalance_ratio']}:1 (retained : churned).</p>
{_img('01_class_balance.png', 'Class balance')}{_img('02_numeric_distributions.png', 'Numeric distributions by churn')}
{_img('03_churn_by_categories.png', 'Churn rate by key categorical features')}
{_img('05_tenure_churn.png', 'Churn rate by tenure')}{_img('04_correlation_heatmap.png', 'Correlation heatmap')}</section>
<section><h2>3. Model comparison</h2>
{metrics.to_html(index=False, float_format=lambda x: f'{x:.3f}')}
{_img('06_roc_curves.png', 'ROC curves')}{_img('07_confusion_matrices.png', 'Confusion matrices')}
{_img('08_feature_importance.png', 'Feature importance (best model)')}{_img('09_shap_summary.png', 'SHAP explainability')}</section>
<section><h2>4. Business insights</h2>{insights}</section>
</main><footer>ChurnSense &middot; end-to-end churn prediction &amp; analytics system</footer></body></html>"""
    REPORT_PATH.write_text(html, encoding="utf-8")
    return str(REPORT_PATH)
