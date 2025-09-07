# main.py
from __future__ import annotations
import argparse
import time
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pandas.tseries.offsets import BDay

from src.utils import ensure_dir
from src.data_loader import load_prices, slice_ticker, list_tickers
from src.preprocessing import make_features, choose_d, train_test_split
from src.model_arima import fit_select_sarimax, diagnose_residuals
from src.model_garch import fit_garch_on_returns, forecast_vol
from src.backtesting import backtest_arima_fast
from src.plots import plot_price, plot_returns, plot_forecast, plot_vol_forecast
from src.report import write_report


def load_config():
    p = Path("config.yaml")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    ap = argparse.ArgumentParser("Timeseries ARIMA+SARIMA+GARCH")
    ap.add_argument("--ticker", type=str, help="Ticker symbol (e.g., AAPL or EURUSD)")
    ap.add_argument("--horizon", type=int, help="Forecast horizon (business days)")
    ap.add_argument("--list_tickers", action="store_true", help="List available tickers (symbols) and exit")
    # optional overrides
    ap.add_argument("--data_dir", type=str, help="Directory containing CSVs")
    ap.add_argument("--prices_file", type=str, help="Prices CSV filename")
    ap.add_argument("--seasonal_period", type=int, help="Seasonal period (e.g., 5 for weekly trading)")
    ap.add_argument("--test_ratio", type=float, help="Test split ratio")
    ap.add_argument("--min_train", type=int, help="Minimum training length")
    # speed knobs
    ap.add_argument("--fast", action="store_true",
                    help="Faster (smaller) SARIMAX grid search")
    ap.add_argument("--no_exog", action="store_true",
                    help="Disable exogenous dummies (faster if not needed)")
    return ap.parse_args()


def build_future_exog_from_template(template_exog: pd.DataFrame,
                                    last_date: pd.Timestamp,
                                    horizon: int) -> pd.DataFrame | None:
    if template_exog is None or template_exog.shape[1] == 0:
        return None
    future_idx = pd.bdate_range(start=last_date + BDay(), periods=horizon)
    tmp = pd.DataFrame(index=future_idx)
    tmp["dow"] = tmp.index.dayofweek
    tmp["month"] = tmp.index.month
    fut = pd.get_dummies(tmp[["dow", "month"]].astype("category"), drop_first=True)
    fut = fut.reindex(columns=template_exog.columns, fill_value=0.0).astype("float64")
    return fut


def main():
    t0 = time.perf_counter()
    def lap(msg: str):
        print(f"[T+{time.perf_counter() - t0:.2f}s] {msg}")

    cfg = load_config()
    args = parse_args()

    ticker = (args.ticker or cfg.get("ticker", "AAPL")).upper()
    horizon = int(args.horizon or cfg.get("horizon", 20))

    data_dir = args.data_dir or cfg["data_dir"]
    prices_file = args.prices_file or cfg["prices_file"]
    s = int(args.seasonal_period or cfg.get("seasonal_period", 5))
    test_ratio = float(args.test_ratio or cfg.get("test_ratio", 0.2))
    min_train = int(args.min_train or cfg.get("min_train", 500))

    print(f"[INFO] Loading prices from {data_dir}/{prices_file} ...")
    prices = load_prices(data_dir, prices_file)
    lap("Prices loaded")

    if args.list_tickers:
        print("AVAILABLE TICKERS:")
        print(", ".join(list_tickers(prices)))
        return

    tickers = set(list_tickers(prices))
    if ticker not in tickers:
        sample = sorted(list(tickers))[:10]
        raise SystemExit(f"[ERROR] Ticker '{ticker}' not found. Available sample: {sample} ...")

    # Slice series & features
    ts = slice_ticker(prices, ticker)  # index = BusinessDay
    feats = make_features(ts["price"])
    feats = feats.replace([np.inf, -np.inf], np.nan).dropna(subset=["price", "log_price"]).copy()
    y = feats["log_price"]

    if args.no_exog:
        exog = pd.DataFrame(index=y.index)  # boş
    else:
        exog = feats.drop(columns=["price", "log_price", "ret"]).astype("float64")
    lap("Feature engineering done")

    # Differencing order by ADF
    d = choose_d(feats["log_price"])
    print(f"[INFO] Suggested differencing order d={d} (ADF on log-price).")

    # Train/Test split
    train_df, test_df = train_test_split(feats, test_ratio=test_ratio, min_train=min_train)
    y_train, y_test = train_df["log_price"], test_df["log_price"]
    exog_train, exog_test = exog.loc[y_train.index], exog.loc[y_test.index]
    lap(f"Split: train={len(y_train)}, test={len(y_test)}")

    # Model selection: SARIMAX grid
    print("[INFO] Fitting SARIMAX grid ...")
    fit_start = time.perf_counter()
    try:
        if args.fast:
            best = fit_select_sarimax(y_train, exog_train, d=d, s=s,
                                      p_range=(0, 1), q_range=(0, 1),
                                      P_range=(0,), Q_range=(0,),
                                      try_D=(0, 1))
        else:
            best = fit_select_sarimax(y_train, exog_train, d=d, s=s)
        res = best["res"]
    except Exception as e:
        print(f"[WARN] Grid search failed ({e}). Falling back to non-seasonal ARIMA(1,{d},1).")
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        res = SARIMAX(y_train, exog=exog_train if exog_train.shape[1] else None,
                      order=(1, d, 1),
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        best = {"order": (1, d, 1), "seasonal_order": (0, 0, 0, 0), "aic": res.aic, "bic": res.bic}
    lap(f"SARIMAX fitted in {time.perf_counter() - fit_start:.2f}s")
    print(f"[INFO] Best SARIMAX order={best['order']} seasonal_order={best['seasonal_order']} AIC={best['aic']:.2f}")

    # Residual diagnostics
    lb_p, arch_p = diagnose_residuals(res)
    print(f"[INFO] Ljung–Box p-value={lb_p:.4f} | Engle ARCH p-value={arch_p:.4f}")
    lap("Diagnostics computed")

    # Backtest (fast)
    yhat_test, scores = backtest_arima_fast(res, y_train, y_test, exog_train, exog_test, m_for_mase=s)
    print("[INFO] Backtest scores:", scores)
    lap("Backtest done")

    # Refit on full data with the CHOSEN ORDER ONLY (no grid again)
    print("[INFO] Refitting on full data for h-step forecast ...")
    refit_start = time.perf_counter()
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    res_full = SARIMAX(y, exog=exog if exog.shape[1] else None,
                       order=best["order"], seasonal_order=best["seasonal_order"],
                       enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)

    future_exog = build_future_exog_from_template(exog if exog.shape[1] else None, y.index[-1], horizon)
    f = res_full.get_forecast(steps=horizon, exog=future_exog)
    point_fc = f.predicted_mean
    point_fc.index = pd.bdate_range(start=y.index[-1] + BDay(), periods=horizon)
    point_fc.name = "log_price_fc"
    price_fc = np.exp(point_fc)  # back-transform to price scale
    lap(f"Refit+forecast done in {time.perf_counter() - refit_start:.2f}s")

    # GARCH on returns
    print("[INFO] Fitting GARCH(1,1) on returns ...")
    garch_start = time.perf_counter()
    ret = feats["ret"].dropna()
    from src.model_garch import fit_garch_on_returns, forecast_vol
    garch_res = fit_garch_on_returns(ret)
    vol = forecast_vol(garch_res, horizon=horizon)
    vol_ser = pd.Series(vol, index=point_fc.index, name="sigma_%")
    last_vol = float(garch_res.conditional_volatility[-1])
    lap(f"GARCH fitted in {time.perf_counter() - garch_start:.2f}s")

    # Outputs (sanitize ticker for Windows path safety)
    safe_ticker = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker)
    outdir = ensure_dir(Path("outputs") / safe_ticker)
    price_png = plot_price(ts["price"], outdir, f"{ticker} Price")
    ret_png = plot_returns(ret, outdir, f"{ticker} Log Returns (%)")
    fc_png = plot_forecast(y_train, y_test, yhat_test, outdir, f"{ticker} Backtest (log-price)")
    vol_png = plot_vol_forecast(vol_ser, outdir, f"{ticker} GARCH(1,1) Volatility Forecast (σ, %)")
    lap("Plots saved")

    # Save forecasts CSV (price scale)
    fc_csv = outdir / "point_forecast.csv"
    pd.DataFrame({"date": price_fc.index, "price_fc": price_fc.values}).to_csv(fc_csv, index=False)

    # Report
    info = {
        "ticker": ticker,
        "start": str(ts.index.min().date()), "end": str(ts.index.max().date()), "n": len(ts),
        "n_train": len(y_train), "n_test": len(y_test), "h": horizon,
        "order": best["order"], "seasonal_order": best["seasonal_order"],
        "aic": best["aic"], "bic": best["bic"],
        "lb_p": lb_p, "arch_p": arch_p,
        "rmse": scores["RMSE"], "mae": scores["MAE"], "mape": scores["MAPE"], "mase": scores["MASE"],
        "last_vol": last_vol, "mean_vol": float(vol_ser.mean()),
        "price_png": price_png.name, "ret_png": ret_png.name,
        "fc_png": fc_png.name, "vol_png": vol_png.name, "fc_csv": fc_csv.name,
        "ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    report = write_report(info, outdir)
    lap("Report written")

    # ======== Final English console summary ========
    print("\n================= SUMMARY =================")
    print(f"Ticker: {ticker}")
    print(f"Data span: {info['start']} to {info['end']} (n={info['n']})")
    print(f"Train/Test: {info['n_train']}/{info['n_test']}  |  Horizon: {horizon}")
    print(f"SARIMAX order={info['order']} seasonal={info['seasonal_order']}  AIC={info['aic']:.2f} BIC={info['bic']:.2f}")
    print(f"Residuals: Ljung–Box p={info['lb_p']:.4f} | Engle ARCH p={info['arch_p']:.4f}")
    print("Backtest (1-step): RMSE={RMSE:.4f} MAE={MAE:.4f} MAPE={MAPE:.2f}% MASE={MASE:.4f}".format(**scores))
    print(f"GARCH(1,1): last σ={info['last_vol']:.4f}% | mean σ(h)={info['mean_vol']:.4f}%")
    print(f"Outputs saved to: {outdir.resolve()}")
    total_sec = time.perf_counter() - t0
    print(f"Total runtime: {total_sec:.2f}s")
    print("===========================================\n")


if __name__ == "__main__":
    main()
