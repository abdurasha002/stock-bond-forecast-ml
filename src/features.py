from __future__ import annotations

import pandas as pd


TARGET = "spy_next_5d_up"


def add_market_features(data: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date")

    frame["spy_return_1d"] = frame["SPY_close"].pct_change()
    frame["tlt_return_1d"] = frame["TLT_close"].pct_change()
    frame["spy_volume_change"] = frame["SPY_volume"].pct_change()
    frame["tlt_volume_change"] = frame["TLT_volume"].pct_change()

    for window in [3, 5, 10, 20, 60]:
        frame[f"spy_return_{window}d"] = frame["SPY_close"].pct_change(window)
        frame[f"tlt_return_{window}d"] = frame["TLT_close"].pct_change(window)
        frame[f"spy_volatility_{window}d"] = frame["spy_return_1d"].rolling(window).std()
        frame[f"tlt_volatility_{window}d"] = frame["tlt_return_1d"].rolling(window).std()
        frame[f"spy_ma_gap_{window}d"] = frame["SPY_close"] / frame["SPY_close"].rolling(window).mean() - 1
        frame[f"tlt_ma_gap_{window}d"] = frame["TLT_close"] / frame["TLT_close"].rolling(window).mean() - 1

    frame["stock_bond_return_spread_5d"] = frame["spy_return_5d"] - frame["tlt_return_5d"]
    frame["stock_bond_return_spread_20d"] = frame["spy_return_20d"] - frame["tlt_return_20d"]
    frame["stock_bond_corr_20d"] = frame["spy_return_1d"].rolling(20).corr(frame["tlt_return_1d"])

    if include_target:
        frame["spy_forward_5d_return"] = frame["SPY_close"].shift(-5) / frame["SPY_close"] - 1
        frame[TARGET] = (frame["spy_forward_5d_return"] > 0).astype(int)
    frame = frame.dropna().reset_index(drop=True)
    return frame


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"date", "SPY_close", "TLT_close", "spy_forward_5d_return", TARGET}
    return [column for column in frame.columns if column not in excluded]
