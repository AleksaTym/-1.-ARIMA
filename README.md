@@ -0,0 +1,107 @@
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score

for f in ['train.csv', 'test.csv']:
    if not os.path.exists(f):
        raise FileNotFoundError(f"{f} not found in {os.getcwd()}")

train = pd.read_csv('train.csv', parse_dates=['Date'])
test = pd.read_csv('test.csv', parse_dates=['Date'])

daily_train = train.groupby('Date')['number_sold'].sum().sort_index()
HAS_TEST_TARGET = 'number_sold' in test.columns
daily_test = (test.groupby('Date')['number_sold'].sum().sort_index()
              if HAS_TEST_TARGET else
              pd.Series(index=sorted(test['Date'].unique()), dtype=float))

monthly_train = daily_train.resample('MS').sum()
monthly_test_dates = pd.date_range(
    daily_test.index.min().replace(day=1),
    daily_test.index.max().replace(day=1), freq='MS'
)

def adf_test(s, name):
    r = adfuller(s.dropna(), autolag='AIC')
    print(f"ADF [{name}]: stat={r[0]:.3f}, p={r[1]:.4f}")
    return r[1]

adf_test(monthly_train, 'level')
adf_test(monthly_train.diff().dropna(), 'diff(1)')

val_size = 12
if len(monthly_train) > val_size + 24:
    y_train, y_val = monthly_train.iloc[:-val_size], monthly_train.iloc[-val_size:]
else:
    y_train, y_val = monthly_train, None

best_aic, best_order = np.inf, None
for d in [0, 1, 2]:
    for p in range(0, 6):
        for q in range(0, 6):
            try:
                m = ARIMA(y_train, order=(p, d, q)).fit()
                if m.aic < best_aic:
                    best_aic, best_order = m.aic, (p, d, q)
            except Exception:
                continue

print(f"ARIMA{best_order}  AIC={best_aic:.2f}")

fit = ARIMA(y_train, order=best_order).fit()

resid = pd.Series(fit.resid).dropna()
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(resid); ax[0].set_title('residuals')
ax[1].hist(resid, bins=20); ax[1].set_title('hist')
plot_acf(resid, lags=min(24, max(1, len(resid)//2 - 1)), ax=ax[2])
ax[2].set_title('ACF')
plt.tight_layout(); plt.show()
print(acorr_ljungbox(resid, lags=[12, 24], return_df=True))

def evaluate(y_true, y_pred, tag):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"[{tag}] MAPE={mape:.2f}%  RMSE={rmse:.1f}  R2={r2:.4f}")

if y_val is not None:
    fc_val = fit.get_forecast(steps=len(y_val))
    pred_val = fc_val.predicted_mean
    evaluate(y_val.values, pred_val.values, 'val')

full = ARIMA(monthly_train, order=best_order).fit()
fc_test = full.get_forecast(steps=len(monthly_test_dates))
pred_test = fc_test.predicted_mean
ci_test = fc_test.conf_int()

lower = ci_test.iloc[:, 0].values
upper = ci_test.iloc[:, 1].values
if len(lower) and lower.mean() > upper.mean():
    lower, upper = upper, lower

if HAS_TEST_TARGET:
    monthly_test = daily_test.resample('MS').sum()
    evaluate(monthly_test.values, pred_test.values, 'test')

result = pd.DataFrame({
    'Date': monthly_test_dates,
    'forecast': pred_test.values,
    'lower_95': lower,
    'upper_95': upper,
})
result.to_csv('arima_forecast_2019.csv', index=False)
print(result.round(1))
