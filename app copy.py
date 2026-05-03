import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
import warnings
import os

# Suppress system and TensorFlow signal warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
warnings.filterwarnings("ignore")

from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- 1. Load & Cache Data ---
@st.cache_data
def load_data(file_path):
    df = pd.read_excel(file_path, parse_dates=['Date'], index_col='Date')
    df = df.sort_index()
    products = df['Barang'].unique().tolist()
    return df, products

# --- 2. Sidebar & Navigation ---
st.set_page_config(page_title="Product Forecasting Suite", layout="wide")
st.sidebar.title("Product Selection")
file_path = 'sales_2023_2025_2.xlsx'

try:
    df_full, barang_list = load_data(file_path)
    selected_product = st.sidebar.selectbox("Select Product Page", barang_list[:7])
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

st.title(f"📈 Forecasting Suite: {selected_product}")

# Data Splitting (80/20)
df_p = df_full[df_full['Barang'] == selected_product].copy()
train_size = int(len(df_p) * 0.8)
train, test = df_p.iloc[:train_size], df_p.iloc[train_size:]

if st.button(f"Run All Models & Predict Future"):
    results = {}

    # --- PHASE A: ARIMA ---
    with st.spinner("Optimizing ARIMA..."):
        best_mape, best_cfg = float("inf"), (1,1,1)
        for p, d, q in itertools.product(range(0,3), range(0,2), range(0,3)):
            try:
                m = ARIMA(train['Penjualan'], order=(p,d,q)).fit()
                f = m.get_forecast(steps=len(test)).predicted_mean
                mape = mean_absolute_percentage_error(test['Penjualan'], f)
                if mape < best_mape:
                    best_mape, best_cfg = mape, (p,d,q)
            except: continue
        
        best_arima = ARIMA(train['Penjualan'], order=best_cfg).fit()
        results['ARIMA_TEST'] = best_arima.get_forecast(steps=len(test)).predicted_mean.values
        results['ARIMA_MAPE'] = best_mape

    # --- PHASE B: LSTM ---
    with st.spinner("Training LSTM Only..."):
        scaler_raw = MinMaxScaler()
        scaled_raw = scaler_raw.fit_transform(train[['Penjualan']])
        
        X_l, y_l = [], []
        for i in range(len(scaled_raw)-3):
            X_l.append(scaled_raw[i:i+3, 0])
            y_l.append(scaled_raw[i+3, 0])
        X_l = np.array(X_l).reshape(-1, 3, 1)
        
        m_lstm = Sequential([LSTM(64, activation='relu', input_shape=(3, 1)), Dense(1)])
        m_lstm.compile(optimizer='adam', loss='mse')
        m_lstm.fit(X_l, np.array(y_l), epochs=50, batch_size=4, verbose=0)

        # Test Set Prediction
        lstm_preds_test = []
        curr_win = scaled_raw[-3:].reshape((1, 3, 1))
        for _ in range(len(test)):
            p = m_lstm.predict(curr_win, verbose=0)
            lstm_preds_test.append(p[0,0])
            curr_win = np.append(curr_win[:, 1:, :], [[p[0]]], axis=1)
        
        results['LSTM_TEST'] = scaler_raw.inverse_transform(np.array(lstm_preds_test).reshape(-1, 1)).flatten()
        results['LSTM_MAPE'] = mean_absolute_percentage_error(test['Penjualan'], results['LSTM_TEST'])

    # --- PHASE C: ARIMA-LSTM HYBRID ---
    with st.spinner("Training Hybrid Correction..."):
        train_res = (train['Penjualan'] - best_arima.fittedvalues).values.reshape(-1, 1)
        scaler_res = MinMaxScaler()
        scaled_res = scaler_res.fit_transform(train_res)

        Xr, yr = [], []
        for i in range(len(scaled_res)-3):
            Xr.append(scaled_res[i:i+3, 0])
            yr.append(scaled_res[i+3, 0])
        Xr = np.array(Xr).reshape(-1, 3, 1)

        m_hyb = Sequential([LSTM(64, activation='relu', input_shape=(3, 1)), Dense(1)])
        m_hyb.compile(optimizer='adam', loss='huber')
        m_hyb.fit(Xr, np.array(yr), epochs=200, batch_size=4, verbose=0)

        res_preds_test = []
        curr_win_h = scaled_res[-3:].reshape((1, 3, 1))
        for _ in range(len(test)):
            p_h = m_hyb.predict(curr_win_h, verbose=0)
            res_preds_test.append(p_h[0,0])
            curr_win_h = np.append(curr_win_h[:, 1:, :], [[p_h[0]]], axis=1)
        
        res_test_final = scaler_res.inverse_transform(np.array(res_preds_test).reshape(-1, 1)).flatten()
        results['HYBRID_TEST'] = results['ARIMA_TEST'] + res_test_final
        results['HYBRID_MAPE'] = mean_absolute_percentage_error(test['Penjualan'], results['HYBRID_TEST'])

    # --- PHASE D: FUTURE FORECAST (6 MONTHS) ---
    with st.spinner("Projecting 6 Months into the future..."):
        future_dates = pd.date_range(start=test.index[-1], periods=7, freq='MS')[1:]
        
        # 1. ARIMA Future
        arima_future = best_arima.get_forecast(steps=len(test) + 6).predicted_mean.values[-6:]
        
        # 2. LSTM Future (Pure)
        # Ambil window terakhir dari data test aktual untuk prediksi murni
        scaled_full = scaler_raw.transform(df_p[['Penjualan']])
        curr_win_lstm = scaled_full[-3:].reshape((1, 3, 1))
        lstm_future_preds = []
        for _ in range(6):
            pf = m_lstm.predict(curr_win_lstm, verbose=0)
            lstm_future_preds.append(pf[0,0])
            curr_win_lstm = np.append(curr_win_lstm[:, 1:, :], [[pf[0]]], axis=1)
        lstm_future = scaler_raw.inverse_transform(np.array(lstm_future_preds).reshape(-1, 1)).flatten()

        # 3. Hybrid Future (ARIMA + LSTM Residual Correction)
        # Ambil window residu terakhir dari periode test
        future_res_preds = []
        curr_win_hyb = curr_win_h # Window terakhir dari loop testing residual
        for _ in range(6):
            pfh = m_hyb.predict(curr_win_hyb, verbose=0)
            future_res_preds.append(pfh[0,0])
            curr_win_hyb = np.append(curr_win_hyb[:, 1:, :], [[pfh[0]]], axis=1)
        
        res_future_final = scaler_res.inverse_transform(np.array(future_res_preds).reshape(-1, 1)).flatten()
        hybrid_future = arima_future + res_future_final

        # 4. Safety Stock Calculation
        rmse = np.sqrt(mean_squared_error(test['Penjualan'], results['HYBRID_TEST']))
        safety_stock = 1.645 * rmse # Service Level 95%

    # --- 3. UI Results & Plotting ---
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("ARIMA MAPE", f"{results['ARIMA_MAPE']:.2%}")
    m2.metric("LSTM MAPE", f"{results['LSTM_MAPE']:.2%}")
    m3.metric("Hybrid MAPE", f"{results['HYBRID_MAPE']:.2%}")

    fig, ax = plt.subplots(figsize=(14, 7))
    # History
    ax.plot(df_p.index, df_p['Penjualan'], label="History (Actual)", color="black", alpha=0.3)
    
    # Future Lines
    ax.plot(future_dates, arima_future, label="Future ARIMA", linestyle="--", color="blue", alpha=0.6)
    ax.plot(future_dates, lstm_future, label="Future LSTM", linestyle=":", color="orange", alpha=0.6)
    ax.plot(future_dates, hybrid_future, label="Future Hybrid", marker='o', color="green", linewidth=2.5)
    
    # Safety Stock Area
    ax.fill_between(future_dates, 
                    (hybrid_future - safety_stock).clip(min=0), 
                    (hybrid_future + safety_stock), 
                    color='green', alpha=0.1, label="Safety Stock Range (Hybrid)")
    
    ax.set_title(f"6-Month Projection Comparison: {selected_product}")
    ax.set_ylabel("Quantity Sold")
    ax.legend()
    st.pyplot(fig)

    # --- Tables ---
    st.subheader("Future Prediction Details")
    future_summary = pd.DataFrame({
        "ARIMA": arima_future,
        "LSTM": lstm_future,
        "Hybrid": hybrid_future,
        "Stock Cadangan": [safety_stock] * 6,
        "Total Stok Disarankan": hybrid_future + safety_stock
    }, index=future_dates).round(0)
    
    st.dataframe(future_summary.style.highlight_max(axis=1, color='lightgreen', subset=['ARIMA', 'LSTM', 'Hybrid']))

    st.info(f"💡 **Analisis:** Berdasarkan MAPE terkecil, model terbaik saat ini adalah **{'Hybrid' if results['HYBRID_MAPE'] < results['ARIMA_MAPE'] else 'ARIMA'}**. Stock cadangan sebesar **{safety_stock:.2f}** disarankan untuk memitigasi risiko lonjakan permintaan.")

else:
    st.info("Pilih produk di sidebar dan klik tombol untuk menjalankan analisis lengkap.")