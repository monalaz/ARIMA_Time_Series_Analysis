from __future__ import annotations
import numpy as np
import pandas as pd

def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))

def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))

def mape(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    eps = 1e-9
    return float(np.mean(np.abs((y - yhat) / (y + eps))) * 100.0)

def mase(y_train, y_test, yhat_test, m: int = 1):
    """MASE per Hyndman: scale by in-sample naive seasonal error. :contentReference[oaicite:6]{index=6}"""
    y_train = np.asarray(y_train); y_test = np.asarray(y_test); yhat_test = np.asarray(yhat_test)
    if len(y_train) <= m:
        return np.nan
    denom = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    if denom == 0:
        return np.nan
    return float(np.mean(np.abs(y_test - yhat_test)) / denom)
