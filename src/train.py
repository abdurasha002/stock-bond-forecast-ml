from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import matplotlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "reports" / ".matplotlib"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import RAW_DATA_PATH, load_or_create_market_data
from features import TARGET, add_market_features, get_feature_columns


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "market_direction_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"


def load_feature_frame() -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        raw_data = pd.read_csv(RAW_DATA_PATH)
    else:
        raw_data = load_or_create_market_data()
    return add_market_features(raw_data)


def chronological_split(frame: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(frame) * (1 - test_size))
    return frame.iloc[:split_index].copy(), frame.iloc[split_index:].copy()


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "gradient_boosting": Pipeline(
            steps=[("model", GradientBoostingClassifier(random_state=42, max_depth=2))]
        ),
    }


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    return {
        "roc_auc": roc_auc_score(y_test, probabilities),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }


def plot_confusion_matrix(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> None:
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)

    sns.set_theme(style="whitegrid")
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Down/Flat", "Up"])
    display.plot(cmap="Greens", values_format="d")
    plt.title("Confusion Matrix - Best Market Direction Model")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=160)
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    frame = load_feature_frame()
    feature_columns = get_feature_columns(frame)
    train_frame, test_frame = chronological_split(frame)

    x_train = train_frame[feature_columns]
    y_train = train_frame[TARGET]
    x_test = test_frame[feature_columns]
    y_test = test_frame[TARGET]

    results = {}
    trained_models = {}
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        results[name] = evaluate_model(model, x_test, y_test)
        trained_models[name] = model

    best_model_name = max(results, key=lambda model_name: results[model_name]["roc_auc"])
    best_model = trained_models[best_model_name]

    artifact = {
        "model": best_model,
        "feature_columns": feature_columns,
        "target": TARGET,
        "best_model_name": best_model_name,
    }
    joblib.dump(artifact, MODEL_PATH)
    plot_confusion_matrix(best_model, x_test, y_test)

    output = {
        "best_model": best_model_name,
        "train_period": {
            "start": str(train_frame["date"].min().date()),
            "end": str(train_frame["date"].max().date()),
        },
        "test_period": {
            "start": str(test_frame["date"].min().date()),
            "end": str(test_frame["date"].max().date()),
        },
        "test_size": len(test_frame),
        "metrics": results,
    }
    METRICS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(f"Best model: {best_model_name}")
    print(json.dumps(results[best_model_name], indent=2))
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()

