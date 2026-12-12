import pandas as pd

TARGET = "loan_status"
ID_COLUMN = "loan_id"

NUMERIC_FEATURES = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

CATEGORICAL_FEATURES = [
    "education",
    "self_employed",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and text values without changing source records."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].astype(str).str.strip()

    return df


def prepare_input(data: dict) -> pd.DataFrame:
    """Create one prediction row in the exact training feature order."""
    row = pd.DataFrame([data])
    row = clean_dataset(row)
    return row[FEATURES]
