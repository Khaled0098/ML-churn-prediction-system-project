"""
Feature Engineering & Preprocessing Pipeline
---------------------------------------------
Produces a ready-to-train (X_train, X_test, y_train, y_test) split plus
a fitted sklearn ColumnTransformer that can be saved and reused in the API.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ── 1. Column groups ──────────────────────────────────────────────────────────
# These match the IBM Telco dataset exactly.
NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",   # already 0/1 integer in raw data
]

BINARY_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

MULTI_CAT_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

TARGET = "Churn"
DROP_COLS = ["customerID"]  # unique ID — no predictive value


# ── 2. Raw cleaning ───────────────────────────────────────────────────────────
def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known data-quality issues in the Telco dataset before sklearn sees it.

    Issues:
    - TotalCharges is object dtype because new customers have a blank string
      instead of 0. We coerce to float; blanks become NaN and are later
      imputed by the numeric pipeline.
    - Churn column contains 'Yes'/'No' strings → encode to 1/0.
    - customerID has no predictive value → drop.
    """
    df = df.copy()

    # TotalCharges: " " → NaN → float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Target encoding
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    # Drop useless columns
    df = df.drop(columns=DROP_COLS)

    logger.info(
        f"After cleaning: {df.shape[0]} rows | "
        f"TotalCharges NaNs: {df['TotalCharges'].isna().sum()}"
    )
    return df


# ── 3. Build the ColumnTransformer ───────────────────────────────────────────
def build_preprocessor() -> ColumnTransformer:
    """
    Returns an *unfitted* ColumnTransformer.

    Numeric pipeline:
      - Impute with median  → handles the TotalCharges blanks
      - StandardScaler      → zero mean, unit variance
        Why StandardScaler? Logistic Regression and SVM are sensitive to scale.
        Tree models (XGBoost) are NOT, but scaling never hurts them either.

    Categorical pipeline (both binary and multi-class):
      - Impute with most_frequent (safety net)
      - OneHotEncoder with handle_unknown='ignore'
        Why OHE? XGBoost can handle label-encoded cats, but OHE is safer
        for models that assume numeric ordinality (LogReg).
        drop='first' on binary cols removes one redundant column.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
    ])

    multi_cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num",   numeric_pipeline,   NUMERIC_COLS),
            ("bin",   binary_pipeline,    BINARY_COLS),
            ("cat",   multi_cat_pipeline, MULTI_CAT_COLS),
        ],
        remainder="drop",   # drops any column not listed above
    )
    return preprocessor


# ── 4. Main entry-point ───────────────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Full pipeline:
      1. Clean raw dataframe
      2. Split into train / test  (stratified on Churn so both splits keep 26% churn)
      3. Fit preprocessor on train, transform both splits

    Returns
    -------
    X_train, X_test : np.ndarray  — feature matrices
    y_train, y_test : pd.Series   — target vectors
    preprocessor    : fitted ColumnTransformer (save this for the API)
    feature_names   : list[str]   — column names after OHE (needed for SHAP plots)
    """
    df = clean_raw(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stratified split → preserves ~26% churn rate in both train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
    logger.info(
        f"Train churn rate: {y_train.mean():.3f} | "
        f"Test churn rate:  {y_test.mean():.3f}"
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc  = preprocessor.transform(X_test)

    # Recover feature names after OHE expansion
    feature_names = _get_feature_names(preprocessor)
    logger.info(f"Features after preprocessing: {len(feature_names)}")

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor, feature_names


# ── 5. Helper: feature names after OHE ───────────────────────────────────────
def _get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Extract feature names from a fitted ColumnTransformer."""
    names = []
    for name, transformer, cols in preprocessor.transformers_:
        if isinstance(transformer, str):  # "drop" or "passthrough" remainder
            continue
        if name == "num":
            names.extend(cols)
        else:
            ohe = transformer.named_steps["ohe"]
            names.extend(ohe.get_feature_names_out(cols).tolist())
    return names


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_loader import load_raw_data

    df = load_raw_data()
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_data(df)

    print(f"\nX_train shape : {X_train.shape}")
    print(f"X_test shape  : {X_test.shape}")
    print(f"Feature count : {len(feature_names)}")
    print(f"\nFirst 5 features: {feature_names[:5]}")
    print(f"Last  5 features: {feature_names[-5:]}")
