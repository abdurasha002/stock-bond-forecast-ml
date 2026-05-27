from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from data import RAW_DATA_PATH
from features import add_market_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "market_direction_model.joblib"


def predict_latest_signal() -> dict[str, object]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train.py` first.")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError("Market data not found. Run `python src/data.py` first.")

    artifact = joblib.load(MODEL_PATH)
    raw_data = pd.read_csv(RAW_DATA_PATH)
    feature_frame = add_market_features(raw_data, include_target=False)

    latest_row = feature_frame.iloc[-1]
    features = latest_row[artifact["feature_columns"]].to_frame().T
    probability_up = artifact["model"].predict_proba(features)[0, 1]

    return {
        "date": str(latest_row["date"].date()),
        "probability_spy_up_5d": float(probability_up),
        "signal": "risk-on" if probability_up >= 0.5 else "risk-off",
        "best_model": artifact["best_model_name"],
    }


def main() -> None:
    signal = predict_latest_signal()
    print(f"Date: {signal['date']}")
    print(f"Best model: {signal['best_model']}")
    print(f"Probability SPY up over next 5 trading days: {signal['probability_spy_up_5d']:.1%}")
    print(f"Signal: {signal['signal']}")


if __name__ == "__main__":
    main()
