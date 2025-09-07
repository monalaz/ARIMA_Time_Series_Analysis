from __future__ import annotations
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller  # ADF unit root test
from scipy import stats

def make_features(ts: pd.Series) -> pd.DataFrame:
    """Create exogenous regressors: day-of-week and month dummies (helps with weekly/annual seasonality)."""
    df = ts.to_frame("price")
    df["log_price"] = np.log(df["price"])
    # returns as % (log diff)
    df["ret"] = 100 * df["log_price"].diff()
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month
    exog = pd.get_dummies(df[["dow", "month"]].astype("category"), drop_first=True)
    return df.join(exog)

def adf_pvalue(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 20:
        return 1.0
    return float(adfuller(x, autolag="AIC")[1])

def choose_d(log_price: pd.Series) -> int:
    """Heuristic differencing order using ADF on level vs. diff."""
    p_level = adf_pvalue(log_price)
    p_diff1 = adf_pvalue(log_price.diff())
    if p_level < 0.05:
        return 0
    if p_diff1 < 0.05:
        return 1
    return 2  # worst case

def train_test_split(df: pd.DataFrame, test_ratio: float, min_train: int = 500):
    n = len(df)
    test_n = max(int(n * test_ratio), 1)
    split = max(n - test_n, min_train)
    split = min(split, n - 1)
    return df.iloc[:split].copy(), df.iloc[split:].copy()
