"""Data acquisition module: loads the Telco Customer Churn CSV and caches it."""
from functools import lru_cache

import pandas as pd

from .config import DATA_PATH


@lru_cache(maxsize=1)
def _load_and_clean(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)
    # TotalCharges contains blank strings for customers with tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    # Make SeniorCitizen a Yes/No categorical like the other binary columns
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Return a cleaned copy of the dataset (the parsed file is cached in memory)."""
    if not DATA_PATH.exists() and str(path) == str(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download the Telco Customer Churn CSV "
            "and save it as data/telco_churn.csv (see README)."
        )
    return _load_and_clean(str(path)).copy()
