from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "market_prices.csv"

TICKERS = ["SPY", "TLT"]
START_DATE = "2012-01-01"


def _flatten_yfinance_columns(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data.columns, pd.MultiIndex):
        return data

    close = data["Close"].copy()
    close.columns = [f"{ticker}_close" for ticker in close.columns]
    volume = data["Volume"].copy()
    volume.columns = [f"{ticker}_volume" for ticker in volume.columns]
    return pd.concat([close, volume], axis=1)


def download_market_data() -> pd.DataFrame:
    import yfinance as yf

    data = yf.download(
        TICKERS,
        start=START_DATE,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    data = _flatten_yfinance_columns(data)
    data = data.reset_index().rename(columns={"Date": "date"})
    data["date"] = pd.to_datetime(data["date"]).dt.date
    data = data.dropna()
    required_columns = {"date", "SPY_close", "TLT_close", "SPY_volume", "TLT_volume"}
    if data.empty or not required_columns.issubset(data.columns):
        raise ValueError("Downloaded market data is empty or incomplete.")
    return data


def generate_synthetic_market_data(n_days: int = 3500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    stock_returns = rng.normal(0.00035, 0.011, size=n_days)
    bond_returns = rng.normal(0.00012, 0.0065, size=n_days)

    stress = rng.binomial(1, 0.06, size=n_days)
    stock_returns -= stress * rng.uniform(0.01, 0.035, size=n_days)
    bond_returns += stress * rng.uniform(0.002, 0.014, size=n_days)

    spy_close = 180 * np.exp(np.cumsum(stock_returns))
    tlt_close = 95 * np.exp(np.cumsum(bond_returns))
    spy_volume = rng.integers(35_000_000, 130_000_000, size=n_days)
    tlt_volume = rng.integers(8_000_000, 55_000_000, size=n_days)

    return pd.DataFrame(
        {
            "date": dates.date,
            "SPY_close": spy_close.round(2),
            "TLT_close": tlt_close.round(2),
            "SPY_volume": spy_volume,
            "TLT_volume": tlt_volume,
        }
    )


def load_or_create_market_data() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        data = download_market_data()
        source = "Yahoo Finance"
    except Exception as exc:
        print(f"Could not download live market data: {exc}")
        print("Using synthetic fallback dataset.")
        data = generate_synthetic_market_data()
        source = "synthetic fallback"

    data.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved {len(data):,} rows from {source} to {RAW_DATA_PATH}")
    return data


def main() -> None:
    load_or_create_market_data()


if __name__ == "__main__":
    main()
