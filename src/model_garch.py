from __future__ import annotations
import warnings
import pandas as pd
from arch import arch_model  # :contentReference[oaicite:9]{index=9}

def fit_garch_on_returns(ret: pd.Series):
    """Fit AR(1)-GARCH(1,1) with t-errors on returns (%)."""
    warnings.filterwarnings("ignore")
    am = arch_model(ret.dropna(), mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(disp="off")
    return res

def forecast_vol(res, horizon: int):
    """h-step-ahead volatility forecast (annualize not applied; returns scale in %)."""
    fc = res.forecast(horizon=horizon, reindex=False)
    var = fc.variance.values[-1, :]
    vol = (var ** 0.5)
    return vol
