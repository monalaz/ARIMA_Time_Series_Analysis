# src/model_arima.py
from __future__ import annotations
import warnings
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.statespace.sarimax import SARIMAX


def _sanitize_exog(exog: Optional[pd.DataFrame], y: pd.Series) -> Optional[pd.DataFrame]:
    """
    - Index'i y ile hizalar
    - float64'e çevirir
    - Tüm NaN/Inf değerleri 0.0 ile doldurur
    - Sütun yoksa None döner
    """
    if exog is None:
        return None
    if getattr(exog, "shape", (0, 0))[1] == 0:
        return None

    exog = exog.reindex(y.index)
    exog = exog.replace([np.inf, -np.inf], np.nan).astype("float64")
    if exog.isna().any().any():
        exog = exog.fillna(0.0)

    if exog.shape[1] == 0:
        return None
    return exog


def seasonal_strength(acf1: float) -> bool:
    # kaba bir belirteç: ACF lag s yüksekse D=1 dene
    return acf1 is not None and acf1 > 0.3


def fit_select_sarimax(
    y: pd.Series,
    exog: Optional[pd.DataFrame],
    d: int,
    s: int,
    try_D: tuple[int, ...] = (0, 1),
    p_range=(0, 1, 2),
    q_range=(0, 1, 2),
    P_range=(0, 1),
    Q_range=(0, 1),
):
    """
    Küçük bir ızgarada SARIMAX taraması yapar ve en düşük AIC'li modeli döndürür.
    exog veri tipi ve eksik değer problemlerine karşı dayanıklı hale getirildi.
    """
    warnings.filterwarnings("ignore")
    y = y.replace([np.inf, -np.inf], np.nan).dropna()
    exog = _sanitize_exog(exog, y)

    best = None
    for (p, q, P, Q, D) in product(p_range, q_range, P_range, Q_range, try_D):
        # tamamen sabit (0,0,0)(0,0,0,s) denemesini atla
        if d == 0 and p == 0 and q == 0 and P == 0 and Q == 0 and D == 0:
            continue
        order = (p, d, q)
        seasonal_order = (P, D, Q, s)
        try:
            model = SARIMAX(
                y,
                exog=exog,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False)
            cand = {"order": order, "seasonal_order": seasonal_order, "aic": res.aic, "bic": res.bic, "res": res}
            if (best is None) or (cand["aic"] < best["aic"]):
                best = cand
        except Exception:
            continue

    if best is None:
        raise RuntimeError("SARIMAX grid search failed.")
    return best


def diagnose_residuals(res, lags: int = 24):
    resid = pd.Series(res.resid).dropna()
    # lags'i veri uzunluğuna göre güvenli seç
    safe_lag = int(min(lags, max(5, len(resid) // 10)))
    lb_p = float(acorr_ljungbox(resid, lags=[safe_lag], return_df=True)["lb_pvalue"].iloc[0])
    arch_p = float(het_arch(resid, nlags=int(min(12, max(1, len(resid) // 20))))[1])
    return lb_p, arch_p


def rolling_forecast(res, y_test: pd.Series, exog_test: Optional[pd.DataFrame]):
    """
    Test setinde bir-adım-ileriden tahmin (recursive append).
    exog satırı yoksa None geçer.
    """
    preds: list[float] = []
    state = res  # SARIMAXResults

    for t in y_test.index:
        this_exog = None
        if exog_test is not None and t in exog_test.index:
            # tek satırlık exog'u float64'e çevirip geçir
            this_exog = exog_test.loc[[t]].astype("float64")

        # bir adım ileri tahmin
        f = state.get_forecast(steps=1, exog=this_exog)
        preds.append(float(f.predicted_mean.iloc[0]))

        # gerçeği ile güncelle (refit=False -> hızlı)
        try:
            state = state.append(endog=y_test.loc[[t]], exog=this_exog, refit=False)
        except Exception:
            # append bazı durumlarda eksen uyumsuzluğunda hata verebilir; bu durumda
            # exog'suz güncellemeyi dene
            state = state.append(endog=y_test.loc[[t]], refit=False)

    return pd.Series(preds, index=y_test.index, name="yhat")
