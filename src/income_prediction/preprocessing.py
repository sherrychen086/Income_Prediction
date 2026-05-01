from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from joblib import dump, load
from sklearn.preprocessing import StandardScaler


DROP_COLUMNS = ["fnlwgt", "capital-gain", "capital-loss"]
NUMERICAL_COLUMNS = ["age", "education-num", "hours-per-week"]
CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
FILL_COLUMNS = ["workclass", "occupation", "native-country"]
TARGET_COLUMN = "income"


@dataclass
class PreprocessingArtifacts:
    fill_values: dict[str, str]
    scaler: StandardScaler
    feature_columns: list[str]
    encoded_columns: list[str]


def normalize_target(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.rstrip(".")
    return cleaned.map({"<=50K": 0, ">50K": 1}).astype(int)


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.drop(columns=DROP_COLUMNS)
    return cleaned


def preprocess_train(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, PreprocessingArtifacts]:
    clean_df = clean_raw_data(df)
    fill_values = {col: clean_df[col].mode()[0] for col in FILL_COLUMNS}
    clean_df = clean_df.fillna(fill_values)

    y = normalize_target(clean_df[TARGET_COLUMN])

    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(clean_df[NUMERICAL_COLUMNS]),
        columns=NUMERICAL_COLUMNS,
        index=clean_df.index,
    )

    encoded = pd.get_dummies(clean_df[CATEGORICAL_COLUMNS], drop_first=True).astype(int)
    X = pd.concat([scaled, encoded], axis=1)

    artifacts = PreprocessingArtifacts(
        fill_values=fill_values,
        scaler=scaler,
        feature_columns=X.columns.tolist(),
        encoded_columns=encoded.columns.tolist(),
    )
    return X, y, artifacts


def preprocess_test(
    df: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
) -> tuple[pd.DataFrame, pd.Series]:
    clean_df = clean_raw_data(df)
    clean_df = clean_df.fillna(artifacts.fill_values)

    y = normalize_target(clean_df[TARGET_COLUMN])

    scaled = pd.DataFrame(
        artifacts.scaler.transform(clean_df[NUMERICAL_COLUMNS]),
        columns=NUMERICAL_COLUMNS,
        index=clean_df.index,
    )

    encoded = pd.get_dummies(clean_df[CATEGORICAL_COLUMNS], drop_first=True).astype(int)
    encoded = encoded.reindex(columns=artifacts.encoded_columns, fill_value=0)
    X = pd.concat([scaled, encoded], axis=1)
    X = X.reindex(columns=artifacts.feature_columns, fill_value=0)
    return X, y


def save_processed_data(
    X: pd.DataFrame,
    y: pd.Series,
    output_dir: str | Path,
    feature_name: str,
    label_name: str,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    X.to_csv(output_path / feature_name, index=False)
    y.to_csv(output_path / label_name, index=False)


def save_artifacts(artifacts: PreprocessingArtifacts, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    dump(artifacts, path)


def load_artifacts(path: str | Path) -> PreprocessingArtifacts:
    return load(path)
