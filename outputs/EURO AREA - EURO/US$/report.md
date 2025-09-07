# Forecast Report — EURO AREA - EURO/US$

**Data span:** 2000-01-03 → 2019-12-31  (n=5217)  
**Train/Test split:** 4174 / 1043  
**Forecast horizon:** 20 business days

## Chosen SARIMAX
- order = (0, 1, 0)
- seasonal_order = (0, 0, 0, 5)
- AIC = -30416.22 | BIC = -30302.17

## Residual Diagnostics
- Ljung–Box p-value (no autocorr H0): 1.0000  (higher is better)  
- Engle ARCH p-value (no ARCH H0): 1.0000  (higher is better)

## Backtest (1-step ahead)
- RMSE = 0.0043
- MAE  = 0.0032
- MAPE = 2.91 %
- MASE = 0.2908

## GARCH(1,1) on returns
- dist = Student-t; mean = AR(1)
- Last in-sample volatility (σ): 0.2879 %
- Mean of h-step σ forecast: 0.2910 %

## Files
- Price plot: price.png
- Returns plot: returns.png
- Backtest plot: forecast_backtest.png
- Volatility forecast: vol_forecast.png
- Point forecasts CSV: point_forecast.csv

*Generated at 2025-09-06 19:45:38*
