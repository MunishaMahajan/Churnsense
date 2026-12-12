"""Feature engineering module: encoding, train/test split, scaling, SMOTE."""
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import ID_COL, NUMERIC_COLS, RANDOM_STATE, TARGET, TEST_SIZE


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode every categorical column (target and ID are removed)."""
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    return pd.get_dummies(X, dtype=int)


def prepare_data(df: pd.DataFrame, apply_smote: bool = True) -> dict:
    """Split -> scale numeric columns -> SMOTE (training set only, to avoid leakage)."""
    y = (df[TARGET] == "Yes").astype(int)
    X = encode_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    scaler = StandardScaler().fit(X_train[NUMERIC_COLS])
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train[NUMERIC_COLS] = scaler.transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    n_before = int(y_train.sum())
    if apply_smote:
        X_train, y_train = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "scaler": scaler, "feature_columns": list(X.columns),
        "smote_info": {"applied": apply_smote,
                       "minority_before": n_before,
                       "minority_after": int(y_train.sum())},
    }


def transform_input(raw: pd.DataFrame, feature_columns, scaler) -> pd.DataFrame:
    """Apply the exact training-time transformation to new raw customer rows."""
    X = pd.get_dummies(raw.drop(columns=[TARGET, ID_COL], errors="ignore"), dtype=int)
    X = X.reindex(columns=feature_columns, fill_value=0)
    X[NUMERIC_COLS] = scaler.transform(X[NUMERIC_COLS])
    return X
