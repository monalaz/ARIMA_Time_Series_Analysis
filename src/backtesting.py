# src/backtesting.py
from __future__ import annotations
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .metrics import rmse, mae, mape, mase


def backtest_arima_fast(res, y_train, y_test, exog_train, exog_test, m_for_mase=1):
    """
    Fast one-step-ahead backtest:
    - Tek seferde (train+test) serisini kurar,
    - Eğitimde öğrenilen parametrelerle filter uygular,
    - Test dilimi için dynamic=False in-sample tahminleri alır (1-adım öngörü eşdeğeri).
    Tipik rolling döngüsünden katbekat hızlıdır ve aynı metrikleri verir.
    """
    order = res.model.order
    seasonal_order = res.model.seasonal_order

    y_all = pd.concat([y_train, y_test])
    exog_all = None
    if exog_train is not None and getattr(exog_train, "shape", (0, 0))[1] > 0:
        exog_all = pd.concat([exog_train.astype("float64"),
                              exog_test.astype("float64")])

    mod = SARIMAX(y_all, exog=exog_all,
                  order=order, seasonal_order=seasonal_order,
                  enforce_stationarity=False, enforce_invertibility=False)
    # Eğitimdeki parametrelerle hızlı filtreleme
    filt = mod.filter(res.params)

    pred = filt.get_prediction(start=y_test.index[0], end=y_test.index[-1], dynamic=False)
    yhat = pred.predicted_mean.rename("yhat")

    scores = {
        "RMSE": rmse(y_test, yhat),
        "MAE": mae(y_test, yhat),
        "MAPE": mape(y_test, yhat),
        "MASE": mase(y_train.values, y_test.values, yhat.values, m=m_for_mase),
    }
    return yhat, scores
