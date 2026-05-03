import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
import warnings
import os

# Menghilangkan peringatan sistem
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
warnings.filterwarnings("ignore")

# Library Forecasting

from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


# --- 1. Load Data ---
@st.cache_data
def load_data(file_path):
    df = pd.read_excel(file_path, parse_dates=['Date'], index_col='Date')
    df = df.sort_index()
    products = df['Barang'].unique().tolist()
    return df, products

# --- 2. Konfigurasi Halaman ---
st.set_page_config(page_title="Forecasting Suite 80/20", layout="wide")
st.sidebar.title("Opsi Produk")
file_path = 'sales_2023_2025_2.xlsx'

try:
    df_full, barang_list = load_data(file_path)
    selected_product = st.sidebar.selectbox("Pilih Produk", barang_list[:7])
except Exception as e:
    st.error(f"Gagal memuat file: {e}")
    st.stop()

st.title(f"📈 Analisis Peramalan: {selected_product}")

# --- 3. Pembagian Data 80% Training & 20% Testing ---
df_p = df_full[df_full['Barang'] == selected_product].copy()
train_size = int(len(df_p) * 0.8) # Pembagian 80% data
train, test = df_p.iloc[:train_size], df_p.iloc[train_size:] # Pembagian 20% data

if st.button("Jalankan Semua Model & Plot Prediksi"):
    results = {}

    # --- PHASE A: ARIMA (Optimasi Grid Search) ---
    with st.spinner("Melatih ARIMA..."):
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
        results['ARIMA_CONFIG'] = best_cfg  # Menyimpan parameter p,d,q terbaik

    # --- PHASE B: LSTM ---
    with st.spinner("Melatih LSTM..."):
        scaler_raw = MinMaxScaler(feature_range=(0, 1))
        scaled_raw = scaler_raw.fit_transform(train[['Penjualan']])
        look_back = 6  # Reduced to 6 to keep more training data if monthly

        X_l, y_l = [], []
        for i in range(look_back, len(scaled_raw)):
            X_l.append(scaled_raw[i-look_back:i, 0])
            y_l.append(scaled_raw[i, 0])
        X_l, y_l = np.array(X_l), np.array(y_l)
        X_l = np.reshape(X_l, (X_l.shape[0], X_l.shape[1], 1))

       
        

        m_lstm = Sequential([
            # Layer 1: GPU-optimized LSTM
            LSTM(64, return_sequences=True, input_shape=(look_back, 1), activation='tanh', recurrent_activation='sigmoid'),
            Dropout(0.2),
            
            # Layer 2
            LSTM(32, return_sequences=False, activation='tanh', recurrent_activation='sigmoid'),
            Dropout(0.2),
            
            # Dense Layers
            Dense(16, activation='relu'),
            Dense(1)
        ])
        m_lstm.compile(optimizer='adam', loss='huber')
        m_lstm.fit(X_l, np.array(y_l), epochs=200, batch_size=4, verbose=0)

        # Prediksi Testing
        lstm_preds_test = []
        curr_win = scaled_raw[-3:].reshape((1, 3, 1))
        for _ in range(len(test)):
            p = m_lstm.predict(curr_win, verbose=0)
            lstm_preds_test.append(p[0,0])
            curr_win = np.append(curr_win[:, 1:, :], [[p[0]]], axis=1)
        
        results['LSTM_TEST'] = scaler_raw.inverse_transform(np.array(lstm_preds_test).reshape(-1, 1)).flatten()
        results['LSTM_MAPE'] = mean_absolute_percentage_error(test['Penjualan'], results['LSTM_TEST'])

    # --- PHASE C: HYBRID ---
    with st.spinner("Melatih Hybrid..."):
        train_res = (train['Penjualan'] - best_arima.fittedvalues).values.reshape(-1, 1)
        scaler_res = MinMaxScaler(feature_range=(0, 1))
        scaled_res = scaler_res.fit_transform(train_res)


        window = 3 
        

        Xr, yr = [], []
        for i in range(len(scaled_res)-3):
            Xr.append(scaled_res[i:i+3, 0])
            yr.append(scaled_res[i+3, 0])
        Xr, yr = np.array(Xr), np.array(yr)
        Xr = Xr.reshape((Xr.shape[0], Xr.shape[1], 1))


        m_hyb = Sequential([
            LSTM(64, activation='relu', input_shape=(window, 1), return_sequences=False),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        m_hyb.compile(optimizer='adam', loss='mse')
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

    # --- PHASE D: PREDIKSI 6 BULAN (FUTURE) ---
    future_dates = pd.date_range(start=test.index[-1], periods=7, freq='MS')[1:] # Prediksi 6 bulan ke depan
    
    # 1. Future ARIMA
    arima_f = best_arima.get_forecast(steps=len(test) + 6).predicted_mean.values[-6:]
    
    # 2. Future LSTM
    scaled_full = scaler_raw.transform(df_p[['Penjualan']])
    curr_win_f = scaled_full[-3:].reshape((1, 3, 1))
    lstm_f_list = []
    for _ in range(6):
        pf = m_lstm.predict(curr_win_f, verbose=0)
        lstm_f_list.append(pf[0,0])
        curr_win_f = np.append(curr_win_f[:, 1:, :], [[pf[0]]], axis=1)
    lstm_f = scaler_raw.inverse_transform(np.array(lstm_f_list).reshape(-1, 1)).flatten()

    # 3. Future Hybrid
    res_f_list = []
    curr_win_rh = curr_win_h
    for _ in range(6):
        pfh = m_hyb.predict(curr_win_rh, verbose=0)
        res_f_list.append(pfh[0,0])
        curr_win_rh = np.append(curr_win_rh[:, 1:, :], [[pfh[0]]], axis=1)
    res_f = scaler_res.inverse_transform(np.array(res_f_list).reshape(-1, 1)).flatten()
    hybrid_f = arima_f + res_f

    # 4. Stock Cadangan

    mapes = {
        "ARIMA": results['ARIMA_MAPE'],
        "LSTM": results['LSTM_MAPE'],
        "Hybrid": results['HYBRID_MAPE']
    }
    
    # Mencari nama model dengan nilai MAPE terkecil
    best_model_name = min(mapes, key=mapes.get)


    if best_model_name == "ARIMA":
        best_test_preds = results['ARIMA_TEST']
        main_future_forecast = arima_f
    elif best_model_name == "LSTM":
        best_test_preds = results['LSTM_TEST']
        main_future_forecast = lstm_f
    else:
        best_test_preds = results['HYBRID_TEST']
        main_future_forecast = hybrid_f

    rmse = np.sqrt(mean_squared_error(test['Penjualan'], best_test_preds))
    safety_stock = 1.645 * rmse # Stock cadangan

    # --- UI & PLOT ---
    st.divider()
    # Menampilkan Parameter ARIMA di baris metrik
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Parameter ARIMA (p,d,q)", f"{results['ARIMA_CONFIG']}")
    m2.metric("ARIMA MAPE", f"{results['ARIMA_MAPE']:.2%}")
    m3.metric("LSTM MAPE", f"{results['LSTM_MAPE']:.2%}")
    m4.metric("Hybrid MAPE", f"{results['HYBRID_MAPE']:.2%}")


    

    fig, ax = plt.subplots(figsize=(14, 7))
    # Plot Data History
    ax.plot(df_p.index, df_p['Penjualan'], label="History (Aktual)", color="black", alpha=0.3)
    
    # Plot Prediksi 6 Bulan Ke Depan (Semua Model)
    ax.plot(future_dates, arima_f, label="Prediksi ARIMA (6 bln)", linestyle="--", color="blue")
    ax.plot(future_dates, lstm_f, label="Prediksi LSTM (6 bln)", linestyle=":", color="orange")
    ax.plot(future_dates, hybrid_f, label="Prediksi Hybrid (6 bln)", marker='o', color="green", linewidth=2.5)
    
    # Visualisasi Safety Stock pada Plot
    ax.fill_between(future_dates, (hybrid_f - safety_stock).clip(min=0), (hybrid_f + safety_stock), 
                    color='green', alpha=0.1, label="Rentang Safety Stock")
    
    ax.set_title(f"Visualisasi Perbandingan Prediksi 6 Bulan: {selected_product}")
    ax.set_xlabel("Tahun-Bulan")
    ax.set_ylabel("Jumlah Penjualan")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Data Rencana Stok (6 Bulan Ke Depan)")
    st.dataframe(pd.DataFrame({
        "Prediksi ARIMA": arima_f,
        "Prediksi LSTM": lstm_f,
        "Prediksi Hybrid": hybrid_f,
        "Safety Stock": [safety_stock] * 6,
        "Total Stok Disarankan": main_future_forecast + safety_stock
    }, index=future_dates).round(0))

else:
    st.info("Klik tombol di atas untuk melihat pembagian data 80/20 dan plot prediksi masa depan.")