from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "reports" / ".matplotlib"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = PROJECT_ROOT / "data" / "market_prices.csv"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
REPORTS_DIR = PROJECT_ROOT / "reports"


def plot_market_overview(data: pd.DataFrame) -> None:
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["SPY_indexed"] = frame["SPY_close"] / frame["SPY_close"].iloc[0] * 100
    frame["TLT_indexed"] = frame["TLT_close"] / frame["TLT_close"].iloc[0] * 100
    frame["SPY_return"] = frame["SPY_close"].pct_change()
    frame["TLT_return"] = frame["TLT_close"].pct_change()
    frame["rolling_corr_60d"] = frame["SPY_return"].rolling(60).corr(frame["TLT_return"])

    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes[0, 0].plot(frame["date"], frame["SPY_indexed"], label="SPY", color="#1d3557")
    axes[0, 0].plot(frame["date"], frame["TLT_indexed"], label="TLT", color="#2a9d8f")
    axes[0, 0].set_title("Indexed ETF Performance")
    axes[0, 0].set_ylabel("Start = 100")
    axes[0, 0].legend()

    axes[0, 1].plot(frame["date"], frame["rolling_corr_60d"], color="#6a4c93")
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set_title("60-Day Stock-Bond Return Correlation")

    sns.histplot(frame["SPY_return"].dropna(), bins=60, ax=axes[1, 0], color="#457b9d")
    axes[1, 0].set_title("SPY Daily Return Distribution")
    axes[1, 0].set_xlabel("Daily return")

    sns.histplot(frame["TLT_return"].dropna(), bins=60, ax=axes[1, 1], color="#40916c")
    axes[1, 1].set_title("TLT Daily Return Distribution")
    axes[1, 1].set_xlabel("Daily return")

    figure.suptitle("Stock and Bond Market Dataset Overview", fontsize=16, fontweight="bold")
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "market_overview.png", dpi=160)
    plt.close(figure)


def plot_model_comparison() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    rows = []
    for model_name, model_metrics in metrics["metrics"].items():
        for metric_name, value in model_metrics.items():
            rows.append({"model": model_name, "metric": metric_name, "value": value})
    frame = pd.DataFrame(rows)
    frame = frame[frame["metric"].isin(["roc_auc", "precision", "recall", "f1"])]

    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(data=frame, x="metric", y="value", hue="model", ax=axis)
    axis.set_title("Model Comparison on Chronological Test Set")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_xlabel("")
    axis.legend(title="Model", loc="lower right")
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "model_comparison.png", dpi=160)
    plt.close(figure)


def plot_dashboard_preview(data: pd.DataFrame) -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    best_name = metrics["best_model"]
    best_metrics = metrics["metrics"][best_name]

    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["SPY_indexed"] = frame["SPY_close"] / frame["SPY_close"].iloc[0] * 100
    frame["TLT_indexed"] = frame["TLT_close"] / frame["TLT_close"].iloc[0] * 100
    frame["SPY_return"] = frame["SPY_close"].pct_change()
    frame["TLT_return"] = frame["TLT_close"].pct_change()
    frame["rolling_corr_60d"] = frame["SPY_return"].rolling(60).corr(frame["TLT_return"])

    sns.set_theme(style="whitegrid")
    figure = plt.figure(figsize=(14, 8))
    grid = figure.add_gridspec(3, 4, height_ratios=[0.7, 1, 2.5], hspace=0.45, wspace=0.35)

    title_axis = figure.add_subplot(grid[0, :])
    title_axis.axis("off")
    title_axis.text(0, 0.65, "Stock and Bond Market Forecast Dashboard", fontsize=24, fontweight="bold")
    title_axis.text(0, 0.15, "5-trading-day SPY direction signal using equity and Treasury ETF features", fontsize=13)

    latest_date = frame["date"].max().date()
    cards = [
        ("Latest date", str(latest_date)),
        ("Best model", best_name.replace("_", " ").title()),
        ("Accuracy", f"{best_metrics['accuracy']:.3f}"),
        ("F1-score", f"{best_metrics['f1']:.3f}"),
    ]
    for index, (label, value) in enumerate(cards):
        axis = figure.add_subplot(grid[1, index])
        axis.set_facecolor("#f8fafc")
        value_size = 15 if len(value) > 12 else 18
        axis.text(0.06, 0.65, value, fontsize=value_size, fontweight="bold", transform=axis.transAxes)
        axis.text(0.06, 0.28, label, fontsize=11, color="#475569", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#cbd5e1")

    left_axis = figure.add_subplot(grid[2, :2])
    left_axis.plot(frame["date"], frame["SPY_indexed"], label="SPY", color="#1d3557")
    left_axis.plot(frame["date"], frame["TLT_indexed"], label="TLT", color="#2a9d8f")
    left_axis.set_title("Indexed SPY vs TLT Performance")
    left_axis.set_ylabel("Start = 100")
    left_axis.legend()

    right_axis = figure.add_subplot(grid[2, 2:])
    right_axis.plot(frame["date"], frame["rolling_corr_60d"], color="#6a4c93")
    right_axis.axhline(0, color="black", linewidth=1)
    right_axis.set_title("60-Day Stock-Bond Correlation")
    right_axis.set_ylabel("Correlation")

    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "dashboard_preview.png", dpi=160)
    plt.close(figure)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    plot_market_overview(data)
    plot_model_comparison()
    plot_dashboard_preview(data)
    print("Saved market_overview.png, model_comparison.png and dashboard_preview.png")


if __name__ == "__main__":
    main()
