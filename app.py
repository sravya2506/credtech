# app.py
# Streamlit LSTM Stock Forecaster (Next-N-Day)
# -------------------------------
# Features:
# - Fetch data from yfinance
# - Train/validation split
# - LSTM model (fast, small)
# - RMSE/MAPE metrics
# - Next-N-day recursive forecast
# - Matplotlib charts (Streamlit friendly)
# -------------------------------

import warnings
warnings.filterwarnings("ignore")

import os
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import date, timedelta

# Lightweight scaler to avoid sklearn dependency
class MinMaxScaler1D:
    def fit(self, x):
        x = np.asarray(x).astype(np.float32).reshape(-1)
        self.min_ = float(np.nanmin(x))
        self.max_ = float(np.nanmax(x))
        if self.max_ == self.min_:
            self.max_ += 1e-9
        return self
    def transform(self, x):
        x = np.asarray(x).astype(np.float32)
        return (x - self.min_) / (self.max_ - self.min_)
    def inverse_transform(self, x):
        x = np.asarray(x).astype(np.float32)
        return x * (self.max_ - self.min_) + self.min_

# Try to import TensorFlow; show a helpful hint if missing
_tf_err = None
try:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    tf.get_logger().setLevel("ERROR")
except Exception as e:
    _tf_err = e

# Try to import yfinance; handle if missing
_yf_err = None
try:
    import yfinance as yf
except Exception as e:
    _yf_err = e

st.set_page_config(page_title="LSTM Stock Forecaster", page_icon="📈", layout="wide")
st.title("📈 Stock Price Forecasting (LSTM)")

with st.expander("ℹ️ What this app does"):
    st.markdown(
        """
- Downloads daily OHLCV data for a ticker (e.g., AAPL, TSLA, INFY) via **yfinance**  
- Trains a compact **LSTM** model on closing prices  
- Reports **RMSE** and **MAPE** on validation data  
- Generates **Next-N-Day** forecasts (recursive)  
- Displays historical vs. predicted chart  
        """
    )

# ---- Sidebar Controls ----
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Ticker", value="AAPL")
start_date = st.sidebar.date_input("Start date", value=date(2015, 1, 1))
end_date = st.sidebar.date_input("End date", value=date.today())
window = st.sidebar.slider("Lookback window (days)", min_value=20, max_value=200, value=60, step=5)
forecast_horizon = st.sidebar.slider("Forecast days (N)", min_value=1, max_value=30, value=7)
val_ratio = st.sidebar.slider("Validation ratio", min_value=0.05, max_value=0.4, value=0.2, step=0.05)
epochs = st.sidebar.slider("Training epochs", min_value=3, max_value=50, value=12)
batch_size = st.sidebar.selectbox("Batch size", [16, 32, 64], index=1)
learning_rate = st.sidebar.selectbox("Learning rate", [0.001, 0.0005, 0.0001], index=0)
use_log_returns = st.sidebar.checkbox("Model on log-returns (instead of price)", value=False)

st.sidebar.caption("Tip: Reduce epochs if you need a super quick run.")

# ---- Dependency checks ----
if _tf_err:
    st.error(
        f"TensorFlow is required but not installed.\n\nError: {_tf_err}\n\n"
        "Install it with:\n\n"
        "    pip install tensorflow\n"
    )
    st.stop()

if _yf_err:
    st.error(
        f"yfinance is required but not installed.\n\nError: {_yf_err}\n\n"
        "Install it with:\n\n"
        "    pip install yfinance\n"
    )
    st.stop()

# ---- Load Data ----
@st.cache_data(show_spinner=True)
def load_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    df = df.reset_index()
    return df[["Date", "Close"]]

df = load_data(ticker, start_date, end_date)

# Ensure Date column is datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.rename(columns={"Close": "ClosingPrice"})

# print(df)

price_series = df["ClosingPrice"].astype("float32").copy()
# print(price_series)


if use_log_returns:
    # log return: ln(P_t / P_{t-1}); fill first as 0
    ser = np.log(price_series / price_series.shift(1)).fillna(0.0).values
else:
    ser = price_series.values

scaler = MinMaxScaler1D().fit(ser)
ser_scaled = scaler.transform(ser)

def make_sequences(ts, lookback):
    Xs, ys = [], []
    for i in range(lookback, len(ts)):
        Xs.append(ts[i-lookback:i])
        ys.append(ts[i])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)
    # reshape for LSTM: (samples, timesteps, features)
    return Xs.reshape((Xs.shape[0], Xs.shape[1], 1)), ys

X_all, y_all = make_sequences(ser_scaled, window)
if len(X_all) < 50:
    st.error("Not enough data after lookback. Use a longer date range or smaller lookback window.")
    st.stop()

# ---- Train/Validation Split ----
split_idx = int(len(X_all) * (1 - val_ratio))
X_train, y_train = X_all[:split_idx], y_all[:split_idx]
X_val, y_val = X_all[split_idx:], y_all[split_idx:]

# ---- Build Model ----
def build_model(lookback, lr=0.001):
    model = Sequential([
        LSTM(64, input_shape=(lookback, 1), return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    model.compile(optimizer=opt, loss="mse", metrics=["mae"])
    return model

model = build_model(window, learning_rate)

# ---- Train ----
with st.spinner("Training LSTM…"):
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )

# ---- Evaluate ----
val_pred_scaled = model.predict(X_val, verbose=0).reshape(-1)
val_true_scaled = y_val.reshape(-1)

# Convert back
val_pred = scaler.inverse_transform(val_pred_scaled)
val_true = scaler.inverse_transform(val_true_scaled)

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mape(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    denom = np.where(y_true == 0, 1e-8, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

metric_rmse = rmse(val_true, val_pred)
metric_mape = mape(val_true, val_pred)

col1, col2 = st.columns(2)
with col1:
    st.metric("Validation RMSE", f"{metric_rmse:,.4f}")
with col2:
    st.metric("Validation MAPE", f"{metric_mape:,.2f}%")

# ---- Plot Fit on Validation ----
st.subheader("Validation Fit (Last Portion of Series)")
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(val_true, label="Actual (val)")
ax1.plot(val_pred, label="Predicted (val)")
ax1.set_title("Validation: Actual vs Predicted")
ax1.set_xlabel("Time")
ax1.set_ylabel("Price" if not use_log_returns else "Log-return")
ax1.legend()
st.pyplot(fig1)

# ---- Next-N-Day Forecast (Recursive) ----
st.subheader(f"Next {forecast_horizon} Day Forecast")

def forecast_next_n(model, last_window_scaled, n_steps, scaler_obj):
    # last_window_scaled shape: (lookback,) values scaled
    window_seq = last_window_scaled.copy().reshape(1, -1, 1)
    preds_scaled = []
    for _ in range(n_steps):
        p = model.predict(window_seq, verbose=0)[0, 0]
        preds_scaled.append(p)
        # slide window
        new_window = np.concatenate([window_seq[0, 1:, 0], [p]], axis=0)
        window_seq = new_window.reshape(1, -1, 1)
    preds = scaler_obj.inverse_transform(np.array(preds_scaled))
    return preds

last_window_scaled = ser_scaled[-window:]
future_pred = forecast_next_n(model, last_window_scaled, forecast_horizon, scaler)

# If modeling returns, roll forward from last price to get price path
if use_log_returns:
    last_price = float(price_series.iloc[-1])
    # apply exp(cumsum(logreturns)) path
    price_path = [last_price]
    for r in future_pred:
        price_path.append(price_path[-1] * math.exp(float(r)))
    forecast_prices = np.array(price_path[1:])
else:
    forecast_prices = future_pred

# ---- Plot History + Forecast ----
hist_days = 200  # show last 200 days for context
hist_series = df[["Date", "ClosingPrice"]].iloc[-hist_days:].reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(10, 4))
# Plot historical closing prices
ax2.plot(hist_series["Date"], hist_series["ClosingPrice"], label="Historical Close")
future_index = pd.date_range(start=hist_series["Date"].iloc[-1] + timedelta(days=1), periods=forecast_horizon, freq="B")
ax2.plot(future_index, forecast_prices, label="Forecast")
ax2.set_title(f"{ticker} - History & {forecast_horizon}-Day Forecast")
ax2.set_xlabel("Date")
ax2.set_ylabel("Price")
ax2.legend()
plt.xticks(rotation=15)
st.pyplot(fig2)
# ---- Show Table ----
st.subheader("Forecast Table")
forecast_df = pd.DataFrame({"Date": future_index, "Forecast": forecast_prices})
st.dataframe(forecast_df.set_index("Date"))
st.success("Done ✅ Tip: tweak epochs/lookback to balance speed vs accuracy.")
