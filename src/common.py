"""Shared constants and helpers for the CENG463 take-home midterm.

Every notebook imports from this module, so the seed, paths, cleaning rules,
the train/validation/test partition and the preprocessing pipeline are defined
in exactly one place. The functions below reproduce Question 1 exactly.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 463  # single global seed used for every split, CV shuffle and model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

BANK_CSV = DATA / "bank-additional-full.csv"
TARGET = "y"


# ----------------------------------------------------------------------------
# Loading and rule-based cleaning (Question 1a-b)
# ----------------------------------------------------------------------------
def load_bank_raw() -> pd.DataFrame:
    """Read the UCI Bank Marketing (additional, full) file exactly as distributed."""
    return pd.read_csv(BANK_CSV, sep=";")


def clean_bank(raw: pd.DataFrame) -> pd.DataFrame:
    """Fixed, row-wise cleaning rules (no statistics learned). Order matters."""
    df = raw.drop_duplicates().reset_index(drop=True)        # 1) 12 exact duplicates
    df = df.drop(columns=["duration"])                         # 2) target leakage
    df["previously_contacted"] = (df["previous"] > 0).astype(int)  # 3) prior contact
    df["pdays"] = df["pdays"].replace(999, np.nan)             # 4) sentinel -> missing
    df[TARGET] = (df[TARGET] == "yes").astype(int)             # 5) yes = 1
    return df


def get_bank_splits():
    """Stratified 60/20/20 partition with the global seed (identical to Question 1b).

    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    df = clean_bank(load_bank_raw())
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


BANK_NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate",
                "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
                "previously_contacted"]
BANK_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                    "contact", "month", "day_of_week", "poutcome"]


# ----------------------------------------------------------------------------
# Leakage-safe preprocessing (Question 1c)
# ----------------------------------------------------------------------------
def make_preprocessor(scale: bool = True,
                      numeric_cols=BANK_NUMERIC,
                      categorical_cols=BANK_CATEGORICAL) -> ColumnTransformer:
    """Numeric: median imputation + missing indicator (+ optional standardisation).
    Categorical: one-hot encoding; categories unseen in training become all zeros."""
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), list(numeric_cols)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(categorical_cols)),
    ])


# ----------------------------------------------------------------------------
# Saving results
# ----------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, index: bool = True) -> None:
    """Save a result table as CSV and as a LaTeX fragment for the report."""
    df.to_csv(TABLES / f"{name}.csv", index=index)
    df.to_latex(TABLES / f"{name}.tex", index=index, escape=True, float_format="%.4f")
