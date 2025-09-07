# FX Time-Series: ARIMA / SARIMA + GARCH (EUR/USD)

This project builds a “not-so-basic” forecasting and risk pipeline for financial time series using:

- **SARIMAX** for the log-price (ARIMA with optional seasonality and exogenous regressors),
- **GARCH(1,1)** for conditional volatility on log returns,
- Diagnostics: **ADF** stationarity test, **Ljung–Box** (residual autocorrelation), **Engle ARCH** (conditional heteroskedasticity),
- Fast backtesting and a reproducible report with plots and metrics.

The example below uses the **EURO AREA – EURO/US$** series from the *Foreign_Exchange_Rates* dataset.

---

## Project Structure (excerpt)

```
your-project/
├─ data/
│  └─ Foreign_Exchange_Rates.csv
├─ outputs/
│  └─ EURO_AREA_-_EURO_US_/        # auto-created (sanitized ticker name)
│     ├─ forecast_backtest.png
│     ├─ price.png
│     ├─ returns.png
│     ├─ vol_forecast.png
│     ├─ point_forecast.csv
│     └─ report.md
├─ src/
│  ├─ data_loader.py       # wide→long handling for FX; robust column detection
│  ├─ preprocessing.py     # features (log price, returns, DOW/MONTH dummies)
│  ├─ model_arima.py       # SARIMAX grid selection + diagnostics
│  ├─ model_garch.py       # AR(1)-GARCH(1,1) with t-errors
│  ├─ backtesting.py       # fast one-step backtest
│  ├─ plots.py             # matplotlib figures
│  ├─ report.py            # Markdown report writer
│  └─ utils.py
├─ config.yaml             # defaults (data location, seasonal period, etc.)
├─ requirements.txt
└─ main.py
```

---

## How to Reproduce These Exact Figures

1) **Install dependencies**
```bash
python -m venv .venv
# Windows PowerShell
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

2) **Put the data** at:
```
data/Foreign_Exchange_Rates.csv
```

3) **Run the pipeline**
```bash
python main.py --ticker "EURO AREA - EURO/US$" --horizon 20 --fast --no_exog
```
- `--fast` uses a compact SARIMAX grid (faster).
- `--no_exog` disables day-of-week / month dummies (they weren’t helpful for this pair and it’s faster).
- Results are written to: `outputs/EURO_AREA_-_EURO_US_/`

> Tip: list available tickers
>
> ```bash
> python main.py --list_tickers
> ```

---

## What the Pipeline Does

1. **Load & Normalize** — FX table (wide format: one column per currency) → long form (`date, symbol, price`), align to business days, forward-fill holidays.
2. **Feature Engineering** — `log_price = log(price)`, `ret = 100 * diff(log_price)`, optional DOW/MONTH dummies.
3. **Stationarity & Differencing** — ADF suggests `d=1` for the log price.
4. **Model Selection (SARIMAX)** — grid over `(p,d,q) × (P,D,Q,s)`, `s=5` (weekly trading). Chosen here: `(0,1,0)(0,0,0,5)` → **random walk** on log price.
5. **Diagnostics** — Ljung–Box p≈0.48 (no residual autocorrelation), Engle ARCH p≈0.00 (volatility clustering → GARCH justified).
6. **Backtest (1-step)** — fast in-sample filtering to emulate one-step rolling forecasts on the test split; e.g., **MASE ≈ 0.291** (<1 beats seasonal-naïve).
7. **Volatility (GARCH)** — AR(1)-GARCH(1,1), Student-t errors; latest daily σ ≈ 0.288%, mean 20-day σ ≈ 0.291% (≈ 1.30% over 20 business days via √h scaling).
8. **Forecasts & Report** — refit on full history with selected order, forecast `h=20` business days, generate plots & Markdown report.

---

## Figures

> The two images below are included in this folder under `images/` for convenience.
> In your project they would normally live under `outputs/EURO_AREA_-_EURO_US_/`.

**Backtest (log-price, 1-step ahead)**  
![Backtest (log price)](images/forecast_backtest.png)

**Price history**  
![Price](images/price.png)

---

## CLI Options (quick reference)

- `--ticker` (string): symbol in your file (e.g., `"EURO AREA - EURO/US$"`)
- `--horizon` (int): forecast horizon in **business days**
- `--fast`: compact SARIMAX grid (faster)
- `--no_exog`: disable DOW/MONTH dummies
- `--seasonal_period` (int): seasonal period `s` (default `5`)
- `--data_dir`, `--prices_file`: override data location
- `--test_ratio`, `--min_train`: backtest split controls

**Examples**
```bash
# Larger grid (may take longer)
python main.py --ticker "EURO AREA - EURO/US$" --horizon 20

# If you normalized names to ISO like EURUSD
python main.py --ticker EURUSD --horizon 20 --fast
```

---

*Generated: 2025-09-06 16:55:52*
