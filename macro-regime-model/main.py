import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
from fredapi import Fred
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")
plt.ion()

# SETUP

FRED_API_KEY = "6844ae9f11dac2efa42cb8ec2146e361"
fred = Fred(api_key=FRED_API_KEY)

print("Fetching data...")

# DATA

df = pd.DataFrame({
    'GDP': fred.get_series('GDP'),
    'Unemployment': fred.get_series('UNRATE'),
    'CPI': fred.get_series('CPIAUCSL'),
    'Interest': fred.get_series('FEDFUNDS'),
    'YieldCurve': fred.get_series('T10Y2Y'),
    'Recession': fred.get_series('USREC')
})

df = df.dropna()

# TRANSFORM

df['Inflation'] = df['CPI'].pct_change() * 100
df['GDP_growth'] = df['GDP'].pct_change() * 100

# 🔥 KEY ADDITIONS (MAKE MODEL ACTUALLY WORK)
df['Yield_Inverted'] = (df['YieldCurve'] < 0).astype(int)
df['Unemployment_Change'] = df['Unemployment'].diff()

# Lags
df['Unemployment_lag1'] = df['Unemployment'].shift(1)
df['Inflation_lag1'] = df['Inflation'].shift(1)
df['YieldCurve_lag1'] = df['YieldCurve'].shift(1)

# TARGET 

forecast_horizon = 6  # months ahead
df['Future_Recession'] = df['Recession'].shift(-forecast_horizon)

df = df.dropna()

# NORMALIZED PLOT

df_normalized = (df - df.mean()) / df.std()

plt.figure(figsize=(12,6))
plt.plot(df_normalized.index, df_normalized['GDP'], label='GDP')
plt.plot(df_normalized.index, df_normalized['Unemployment'], label='Unemployment')
plt.plot(df_normalized.index, df_normalized['Inflation'], label='Inflation')
plt.legend()
plt.title("Macroeconomic Trends (Normalized)")
plt.show(block=True)

# FEATURES (IMPROVED)

features = [
    'Unemployment',
    'Inflation',
    'YieldCurve',
    'Interest',
    'Yield_Inverted',
    'Unemployment_Change'
]

X = df[features]
y = df['Recession']

# predictive version
X_pred = df[features]
y_pred = df['Future_Recession']

# SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

X_pred_train, X_pred_test, y_pred_train, y_pred_test = train_test_split(
    X_pred, y_pred, test_size=0.2, shuffle=False
)

# MODELS (STRONGER)

model = RandomForestClassifier(n_estimators=400, max_depth=8, class_weight='balanced')
model_pred = RandomForestClassifier(n_estimators=400, max_depth=8, class_weight='balanced')

model.fit(X_train, y_train)
model_pred.fit(X_pred_train, y_pred_train)

# PROBABILITIES (FIXED ALIGNMENT)

reactive_prob = model.predict_proba(X_test)[:, 1]
predictive_prob = model_pred.predict_proba(X_pred_test)[:, 1]

# RESULTS (FIXED INDEX BUG)

results = pd.DataFrame(index=X_test.index)
results['Reactive_Prob'] = reactive_prob

results_pred = pd.DataFrame(index=X_pred_test.index)
results_pred['Predictive_Prob'] = predictive_prob

results = results.join(results_pred, how='inner')

results['Recession_Prob'] = (
    0.4 * results['Reactive_Prob'] +
    0.6 * results['Predictive_Prob']
)

# PLOT: RECESSION PROBABILITY

plt.figure(figsize=(12,6))
plt.plot(results.index, results['Recession_Prob'], label='Recession Probability')

# 🔥 FIXED (no crash)
recession_aligned = df['Recession'].reindex(results.index).fillna(0)

plt.fill_between(
    results.index,
    0,
    1,
    where=recession_aligned > 0,
    alpha=0.1
)

plt.axhline(0.6, linestyle='--', label='High Risk')
plt.legend()
plt.title("Recession Probability (Forward-Looking)")
plt.show(block=True)

# FUTURE FORECAST

future_steps = 12
last_features = X_pred.iloc[[-1]].copy()

future_probs = []
for _ in range(future_steps):
    prob = model_pred.predict_proba(last_features)[0][1]
    future_probs.append(prob)

future_dates = pd.date_range(
    start=results.index[-1],
    periods=future_steps+1,
    freq='ME'
)[1:]

future_df = pd.DataFrame(index=future_dates)
future_df['Future_Prob'] = future_probs

# PLOT: FUTURE

plt.figure(figsize=(12,6))
plt.plot(results.index, results['Recession_Prob'], label='Historical')
plt.plot(future_df.index, future_df['Future_Prob'], label='Forecast', color='red')
plt.legend()
plt.title("Recession Forecast")
plt.show(block=True)

# BACKTEST (FIXED + WORKING)

print("\nRunning backtest...")

sp500 = fred.get_series('SP500').resample('ME').last()
results_bt = results['Recession_Prob'].resample('ME').mean()

bt = pd.DataFrame()
bt['SP500'] = sp500
bt['Signal'] = results_bt

bt = bt.dropna()

bt['Returns'] = bt['SP500'].pct_change()

threshold = 0.6
bt['Position'] = (bt['Signal'] < threshold).astype(int)

bt['Strategy_Returns'] = bt['Returns'] * bt['Position']

bt['Market'] = (1 + bt['Returns']).cumprod()
bt['Strategy'] = (1 + bt['Strategy_Returns']).cumprod()

plt.figure(figsize=(12,6))
plt.plot(bt.index, bt['Market'], label='Market')
plt.plot(bt.index, bt['Strategy'], label='Strategy')
plt.legend()
plt.title("Backtest")
plt.show(block=True)

# METRICS

print("\nAccuracy:", accuracy_score(y_test, model.predict(X_test))*100)