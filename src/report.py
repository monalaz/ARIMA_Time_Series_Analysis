from __future__ import annotations
from pathlib import Path
from datetime import datetime
import pandas as pd

TEMPLATE = """# Forecast Report — {ticker}

**Data span:** {start} → {end}  (n={n})  
**Train/Test split:** {n_train} / {n_test}  
**Forecast horizon:** {h} business days

## Chosen SARIMAX
- order = {order}
- seasonal_order = {seasonal_order}
- AIC = {aic:.2f} | BIC = {bic:.2f}

## Residual Diagnostics
- Ljung–Box p-value (no autocorr H0): {lb_p:.4f}  (higher is better)  
- Engle ARCH p-value (no ARCH H0): {arch_p:.4f}  (higher is better)

## Backtest (1-step ahead)
- RMSE = {rmse:.4f}
- MAE  = {mae:.4f}
- MAPE = {mape:.2f} %
- MASE = {mase:.4f}

## GARCH(1,1) on returns
- dist = Student-t; mean = AR(1)
- Last in-sample volatility (σ): {last_vol:.4f} %
- Mean of h-step σ forecast: {mean_vol:.4f} %

## Files
- Price plot: {price_png}
- Returns plot: {ret_png}
- Backtest plot: {fc_png}
- Volatility forecast: {vol_png}
- Point forecasts CSV: {fc_csv}

*Generated at {ts}*
"""

def write_report(info: dict, outdir: Path) -> Path:
    text = TEMPLATE.format(**info)
    out = outdir / "report.md"
    out.write_text(text, encoding="utf-8")
    return out
