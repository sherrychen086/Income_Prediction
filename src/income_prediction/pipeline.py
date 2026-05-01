from pathlib import Path

from joblib import dump

from .data import load_test_data, load_train_data
from .evaluate import evaluate_model, save_curves, save_metrics
from .preprocessing import (
    preprocess_test,
    preprocess_train,
    save_artifacts,
    save_processed_data,
)
from .train import (
    save_model,
    split_train_validation,
    train_decision_tree,
    train_naive_bayes_models,
    transform_for_naive_bayes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def run_pipeline() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_train_data(RAW_DATA_DIR / "adult.data.csv")
    test_df = load_test_data(RAW_DATA_DIR / "adult.test.csv")

    X, y, artifacts = preprocess_train(train_df)
    X_test, y_test = preprocess_test(test_df, artifacts)

    save_processed_data(
        X,
        y,
        PROCESSED_DATA_DIR,
        "train_features.csv",
        "train_labels.csv",
    )
    save_processed_data(
        X_test,
        y_test,
        PROCESSED_DATA_DIR,
        "test_features.csv",
        "test_labels.csv",
    )
    save_artifacts(artifacts, MODELS_DIR / "preprocessing_artifacts.joblib")

    X_train, X_val, y_train, y_val = split_train_validation(X, y)
    save_processed_data(
        X_train,
        y_train,
        PROCESSED_DATA_DIR,
        "train_split_features.csv",
        "train_split_labels.csv",
    )
    save_processed_data(
        X_val,
        y_val,
        PROCESSED_DATA_DIR,
        "validation_features.csv",
        "validation_labels.csv",
    )

    decision_tree_result = train_decision_tree(X_train, y_train, X_val, y_val)
    nb_results, nb_bundle = train_naive_bayes_models(X_train, y_train, X_val, y_val)

    save_model(decision_tree_result.model, str(MODELS_DIR / "decision_tree.joblib"))
    dump(nb_bundle, MODELS_DIR / "naive_bayes_bundle.joblib")

    metrics = {
        "Decision Tree": evaluate_model(decision_tree_result.model, X_test, y_test),
    }
    X_test_nb = transform_for_naive_bayes(X_test, nb_bundle)
    for name, model in nb_bundle.models.items():
        metrics[name] = evaluate_model(model, X_test_nb, y_test)

    metrics_df = save_metrics(metrics, REPORTS_DIR)
    save_curves(metrics, REPORTS_DIR)

    print("Pipeline finished successfully.")
    print(f"Best decision tree params: {decision_tree_result.params}")
    print(f"Decision tree validation accuracy: {decision_tree_result.validation_accuracy:.4f}")
    print("Naive Bayes validation accuracy:")
    for name, result in nb_results.items():
        print(f"  {name}: {result.validation_accuracy:.4f}")
    print("\nTest metrics:")
    print(metrics_df.round(4).to_string())


if __name__ == "__main__":
    run_pipeline()

