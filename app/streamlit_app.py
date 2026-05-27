from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "market_direction_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "market_prices.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"


st.set_page_config(page_title="Stock and Bond Forecast", page_icon="📈", layout="wide")
st.title("Stock and Bond Market Movement Forecast")

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.warning("Run `python src/data.py` and `python src/train.py` before opening the dashboard.")
    st.stop()

artifact = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])

st.line_chart(data.set_index("date")[["SPY_close", "TLT_close"]])

from sys import path

path.append(str(PROJECT_ROOT / "src"))
from features import add_market_features

feature_frame = add_market_features(data, include_target=False)
latest_row = feature_frame.iloc[-1]
latest_features = latest_row[artifact["feature_columns"]].to_frame().T
probability_up = artifact["model"].predict_proba(latest_features)[0, 1]

left, middle, right = st.columns(3)
left.metric("Latest date", str(latest_row["date"].date()))
middle.metric("Probability SPY up next 5 days", f"{probability_up:.1%}")
right.metric("Signal", "Risk-on" if probability_up >= 0.5 else "Risk-off")

if METRICS_PATH.exists():
    st.subheader("Model Metrics")
    st.json(METRICS_PATH.read_text(encoding="utf-8"))

st.caption("Educational project only. This dashboard is not investment advice.")
