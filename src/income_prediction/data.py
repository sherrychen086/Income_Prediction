from pathlib import Path

import pandas as pd


COLUMN_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]


def load_train_data(path: str | Path) -> pd.DataFrame:
    """Load the Adult training split."""
    return pd.read_csv(
        path,
        header=None,
        names=COLUMN_NAMES,
        na_values="?",
        skipinitialspace=True,
    )


def load_test_data(path: str | Path) -> pd.DataFrame:
    """Load the Adult test split, skipping the first metadata line."""
    return pd.read_csv(
        path,
        header=None,
        skiprows=1,
        names=COLUMN_NAMES,
        na_values="?",
        skipinitialspace=True,
    )

