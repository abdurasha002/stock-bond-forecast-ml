# Project Summary

## Goal

Forecast whether SPY is likely to close higher over the next 5 trading days using stock and bond ETF market features.

## Why Stocks and Bonds

Stocks and long-term Treasury bonds often behave differently across risk-on and risk-off environments. Combining SPY and TLT allows the model to use both equity momentum and bond-market defensive signals.

## Modeling Approach

The target is `spy_next_5d_up`, where `1` means SPY closed higher over the next 5 trading days.

The pipeline includes:

- Historical market data download with yfinance.
- Fallback synthetic data generation for reproducibility.
- Lagged returns, rolling volatility, moving-average gaps, volume changes, and stock-bond correlation features.
- Chronological train/test split to reduce look-ahead bias.
- Comparison of Logistic Regression, Random Forest, and Gradient Boosting.

## Limitations

Financial markets are noisy, non-stationary, and affected by information that is not present in historical price data. This project should be treated as a portfolio-quality ML workflow, not as a trading system.

## Next Improvements

- Add macro indicators such as interest rates, inflation, and unemployment.
- Add volatility index data such as VIX.
- Backtest a simple rule-based allocation strategy.
- Use walk-forward validation.
- Add SHAP-based explainability for feature impact.
