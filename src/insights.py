"""Business intelligence layer: turns the data into plain-English insights."""
import pandas as pd

from .config import TARGET


def _rate(df, mask) -> float:
    sub = df[mask]
    return float((sub[TARGET] == "Yes").mean() * 100) if len(sub) else float("nan")


def revenue_at_risk(df: pd.DataFrame) -> dict:
    churned = df[df[TARGET] == "Yes"]
    lost = float(churned["MonthlyCharges"].sum())
    total = float(df["MonthlyCharges"].sum())
    return {"monthly_lost": lost, "monthly_total": total,
            "pct_lost": 100 * lost / total, "annual_lost": 12 * lost}


def compute_insights(df: pd.DataFrame) -> list:
    """Each insight is computed from the data, so the text always matches reality."""
    ins = []
    mtm, two = _rate(df, df.Contract == "Month-to-month"), _rate(df, df.Contract == "Two year")
    ins.append({"title": "Contract type is the strongest churn driver",
                "text": f"Month-to-month customers churn at {mtm:.1f}% vs {two:.1f}% on two-year "
                        f"contracts - about {mtm / two:.0f}x more.",
                "action": "Incentivise annual plans for month-to-month customers."})

    new, old = _rate(df, df.tenure <= 12), _rate(df, df.tenure > 12)
    ins.append({"title": "The first year is the danger zone",
                "text": f"Customers in their first 12 months churn at {new:.1f}% vs {old:.1f}% afterwards.",
                "action": "Invest in onboarding and early-life loyalty offers."})

    fib, dsl = _rate(df, df.InternetService == "Fiber optic"), _rate(df, df.InternetService == "DSL")
    ins.append({"title": "Fiber optic customers leave more often",
                "text": f"Fiber optic churn is {fib:.1f}% compared with {dsl:.1f}% for DSL - "
                        f"likely a price/quality expectation gap.",
                "action": "Audit fiber pricing and service quality."})

    echeck = _rate(df, df.PaymentMethod == "Electronic check")
    others = _rate(df, df.PaymentMethod != "Electronic check")
    ins.append({"title": "Electronic-check payers are high risk",
                "text": f"Electronic check users churn at {echeck:.1f}% vs {others:.1f}% for all other methods.",
                "action": "Nudge customers toward automatic payments."})

    net = df[df.InternetService != "No"]
    no_ts, ts = _rate(net, net.TechSupport == "No"), _rate(net, net.TechSupport == "Yes")
    ins.append({"title": "Tech support protects against churn",
                "text": f"Internet customers without Tech Support churn at {no_ts:.1f}% vs {ts:.1f}% with it.",
                "action": "Bundle support services in retention offers."})

    churn_avg = df[df[TARGET] == "Yes"].MonthlyCharges.mean()
    stay_avg = df[df[TARGET] == "No"].MonthlyCharges.mean()
    ins.append({"title": "Churners pay more per month",
                "text": f"Average monthly bill: ${churn_avg:.2f} for churners vs ${stay_avg:.2f} for retained customers.",
                "action": "Offer value-based plans to high-bill customers."})

    sen, non = _rate(df, df.SeniorCitizen == "Yes"), _rate(df, df.SeniorCitizen == "No")
    ins.append({"title": "Senior citizens churn more",
                "text": f"Senior citizens churn at {sen:.1f}% vs {non:.1f}% for non-seniors.",
                "action": "Design simpler plans and assisted-support options for seniors."})

    r = revenue_at_risk(df)
    ins.append({"title": "Revenue impact",
                "text": f"Churned customers represented ${r['monthly_lost']:,.0f} of monthly recurring "
                        f"revenue ({r['pct_lost']:.1f}% of the total), about ${r['annual_lost']:,.0f} per year.",
                "action": "Even a modest reduction in churn pays for a retention programme."})
    return ins
