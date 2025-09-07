from __future__ import annotations
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def plot_price(ts: pd.Series, outdir: Path, title: str):
    plt.figure(figsize=(10,4))
    ts.plot()
    plt.title(title)
    plt.ylabel("Price")
    plt.tight_layout()
    fp = outdir / "price.png"
    plt.savefig(fp, dpi=150); plt.close()
    return fp

def plot_returns(ret: pd.Series, outdir: Path, title: str):
    plt.figure(figsize=(10,4))
    ret.plot()
    plt.title(title)
    plt.ylabel("Log returns (%)")
    plt.tight_layout()
    fp = outdir / "returns.png"
    plt.savefig(fp, dpi=150); plt.close()
    return fp

def plot_forecast(y_train: pd.Series, y_test: pd.Series, yhat: pd.Series, outdir: Path, title: str):
    plt.figure(figsize=(10,4))
    y_train[-200:].plot(label="Train")
    y_test.plot(label="Test", alpha=0.7)
    yhat.plot(label="Forecast (1-step)", alpha=0.8)
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    fp = outdir / "forecast_backtest.png"
    plt.savefig(fp, dpi=150); plt.close()
    return fp

def plot_vol_forecast(vol: pd.Series, outdir: Path, title: str):
    plt.figure(figsize=(10,4))
    vol.plot()
    plt.title(title)
    plt.ylabel("Volatility (σ, %)")
    plt.tight_layout()
    fp = outdir / "vol_forecast.png"
    plt.savefig(fp, dpi=150); plt.close()
    return fp
