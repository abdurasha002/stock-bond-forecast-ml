# Stock and Bond Market Movement Forecasting

An educational machine learning project for forecasting 5-trading-day market direction using equity and bond ETF data. The project uses SPY as a proxy for U.S. equities and TLT as a proxy for long-term U.S. Treasury bonds.

This is not financial advice. The goal is to demonstrate time-series-aware feature engineering, model validation, and risk-oriented interpretation.

## Business Problem

Investors and portfolio managers often need to understand whether the near-term market environment is likely to be risk-on or risk-off. This project predicts whether SPY will close higher over the next 5 trading days using recent equity, bond, volatility, momentum, and cross-asset relationship features.

## Project Structure

```text
stock-bond-forecast-ml/
├── app/
│   └── streamlit_app.py
├── data/
│   └── generated after running the data pipeline
├── models/
│   └── generated after training
├── reports/
│   ├── project_summary.md
│   └── generated metrics and plots
├── src/
│   ├── data.py
│   ├── features.py
│   ├── predict.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Methods

- Downloaded historical SPY and TLT market data with `yfinance`.
- Added a fallback synthetic market dataset to keep the project reproducible if live data access is unavailable.
- Engineered lagged returns, rolling volatility, moving-average distance, rolling correlation, and relative stock-vs-bond strength features.
- Used a time-based train/test split to avoid look-ahead bias.
- Compared Logistic Regression, Random Forest, and Gradient Boosting classifiers.
- Evaluated results with ROC-AUC, accuracy, precision, recall, F1-score, and confusion matrix analysis.

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download or generate data:

```bash
python src/data.py
```

Train the model:

```bash
python src/train.py
```

Run a latest-signal prediction:

```bash
python src/predict.py
```

Launch the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Results

The training script writes model comparison results to `reports/metrics.json` and saves a confusion matrix plot to `reports/confusion_matrix.png`.

Current chronological test-set results:

- Best model by ROC-AUC: Logistic Regression
- Test period: `2023-07-19` to `2026-05-18`
- ROC-AUC: `0.514`
- Accuracy: `0.568`
- Precision: `0.637`
- Recall: `0.708`
- F1-score: `0.671`

Financial market prediction is noisy by nature, so the project emphasizes disciplined validation, realistic expectations, and explainable signals rather than unrealistic accuracy claims.

## Visual Reports

Generate all report images with:

```bash
python src/visualize.py
```

### Dashboard Preview

![Stock and bond dashboard preview](reports/dashboard_preview.png)

### Market Overview

![Stock and bond market overview](reports/market_overview.png)

### Model Comparison

![Stock and bond model comparison](reports/model_comparison.png)

### Confusion Matrix

![Stock and bond confusion matrix](reports/confusion_matrix.png)

## Resume Bullets

- Built a time-series-aware ML pipeline to forecast 5-trading-day SPY direction using equity, bond, momentum, volatility, and cross-asset features.
- Compared Logistic Regression, Random Forest, and Gradient Boosting models using a chronological train/test split to reduce look-ahead bias.
- Packaged the best model into reusable batch inference and Streamlit dashboard workflows for latest market signal analysis.

## Tech Stack

Python, pandas, NumPy, scikit-learn, yfinance, matplotlib, seaborn, joblib, Streamlit.
