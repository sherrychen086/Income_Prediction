import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)


def evaluate_model(model, X_test, y_test) -> dict:
    start = time.time()
    y_pred = model.predict(X_test)
    prediction_time = time.time() - start

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = y_pred

    fpr, tpr, _ = roc_curve(y_test, y_score)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_score)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": auc(fpr, tpr),
        "pr_auc": auc(recall_curve[::-1], precision_curve[::-1]),
        "prediction_time_seconds": prediction_time,
        "fpr": fpr,
        "tpr": tpr,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
    }


def metrics_table(metrics: dict[str, dict]) -> pd.DataFrame:
    rows = {
        name: {
            key: value
            for key, value in values.items()
            if key not in {"fpr", "tpr", "precision_curve", "recall_curve"}
        }
        for name, values in metrics.items()
    }
    return pd.DataFrame(rows).T


def save_metrics(metrics: dict[str, dict], output_dir: str | Path) -> pd.DataFrame:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    table = metrics_table(metrics)
    table.to_csv(output_path / "metrics.csv")

    serializable = table.to_dict(orient="index")
    with (output_path / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    return table


def save_curves(metrics: dict[str, dict], output_dir: str | Path) -> None:
    figure_dir = Path(output_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for name, values in metrics.items():
        plt.plot(values["fpr"], values["tpr"], label=f"{name} (AUC={values['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "roc_curve.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 6))
    for name, values in metrics.items():
        plt.plot(
            values["recall_curve"],
            values["precision_curve"],
            label=f"{name} (AUC={values['pr_auc']:.3f})",
        )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "pr_curve.png", dpi=160)
    plt.close()

