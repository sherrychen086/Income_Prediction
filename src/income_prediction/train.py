import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import NUMERICAL_COLUMNS


@dataclass
class TrainResult:
    model_name: str
    model: object
    validation_accuracy: float
    train_time_seconds: float
    params: dict | None = None


@dataclass
class NaiveBayesBundle:
    models: dict[str, object]
    scaler: MinMaxScaler
    numerical_features: list[str]
    categorical_features: list[str]


def split_train_validation(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = 42,
) -> TrainResult:
    param_combinations = [
        {
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
        }
        for max_depth in [3, 5, 7, 10]
        for min_samples_split in [2, 5, 10]
        for min_samples_leaf in [1, 2, 4]
    ]

    best_model = None
    best_params = None
    best_score = -1.0
    total_time = 0.0

    for params in param_combinations:
        model = DecisionTreeClassifier(random_state=random_state, **params)
        start = time.time()
        model.fit(X_train, y_train)
        total_time += time.time() - start

        score = accuracy_score(y_val, model.predict(X_val))
        if score > best_score:
            best_model = model
            best_params = params
            best_score = score

    return TrainResult(
        model_name="Decision Tree",
        model=best_model,
        validation_accuracy=best_score,
        train_time_seconds=total_time,
        params=best_params,
    )


def _prepare_nb_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame | None = None,
):
    numerical_features = NUMERICAL_COLUMNS
    categorical_features = [col for col in X_train.columns if col not in numerical_features]

    scaler = MinMaxScaler()
    X_train_num = scaler.fit_transform(X_train[numerical_features])
    X_train_nb = np.hstack([X_train_num, X_train[categorical_features].to_numpy()])

    if X_val is None:
        return X_train_nb, None, scaler, numerical_features, categorical_features

    X_val_num = scaler.transform(X_val[numerical_features])
    X_val_nb = np.hstack([X_val_num, X_val[categorical_features].to_numpy()])
    return X_train_nb, X_val_nb, scaler, numerical_features, categorical_features


def train_naive_bayes_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict[str, TrainResult], NaiveBayesBundle]:
    X_train_nb, X_val_nb, scaler, numerical_features, categorical_features = _prepare_nb_features(
        X_train,
        X_val,
    )

    candidates = {
        "GaussianNB": GaussianNB(),
        "BernoulliNB": BernoulliNB(),
        "MultinomialNB": MultinomialNB(),
        "ComplementNB": ComplementNB(),
    }

    results: dict[str, TrainResult] = {}
    for name, model in candidates.items():
        start = time.time()
        model.fit(X_train_nb, y_train)
        train_time = time.time() - start
        score = accuracy_score(y_val, model.predict(X_val_nb))
        results[name] = TrainResult(
            model_name=name,
            model=model,
            validation_accuracy=score,
            train_time_seconds=train_time,
        )

    bundle = NaiveBayesBundle(
        models={name: result.model for name, result in results.items()},
        scaler=scaler,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )
    return results, bundle


def transform_for_naive_bayes(X: pd.DataFrame, bundle: NaiveBayesBundle) -> np.ndarray:
    X_num = bundle.scaler.transform(X[bundle.numerical_features])
    return np.hstack([X_num, X[bundle.categorical_features].to_numpy()])


def save_model(model: object, path: str) -> None:
    dump(model, path)

