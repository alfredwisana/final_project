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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --- 1. Konfigurasi Halaman ---
st.set_page_config(page_title="Forecasting Suite 80/20", layout="wide")

# --- 2. Fungsi Load Data ---
def load_uploaded_data(file):
    try:
        df = pd.read_excel(file, parse_dates=['Date'], index_col='Date')
        df = df.sort_index()
        products = df['Barang'].unique().tolist()
        return df, products
    except Exception as e:
        st.error(f"Format file tidak sesuai. Error: {e}")
        return None, None

# --- 3. Sidebar: Upload & Konfigurasi ---
st.sidebar.title("📁 Pengaturan Data")
uploaded_file = st.sidebar.file_uploader("Unggah File Excel Sales", type=["xlsx"])

if uploaded_file is not None:
    df_full, barang_list = load_uploaded_data(uploaded_file)
    
    if df_full is not None:
        st.sidebar.divider()
        st.sidebar.title("⚙️ Konfigurasi Prediksi")
        selected_product = st.sidebar.selectbox("Pilih Produk", barang_list)
        forecast_steps = st.sidebar.slider("Jumlah bulan ke depan", 1, 12, 6)
        
        st.title(f"📈 Analisis Peramalan: {selected_product}")

        # --- 4. Preprocessing Data ---
        df_p = df_full[df_full['Barang'] == selected_product].copy()
        
        if len(df_p) < 10:
            st.warning("Data terlalu sedikit untuk melakukan peramalan.")
            st.stop()
            
        train_size = int(len(df_p) * 0.8)
        train, test = df_p.iloc[:train_size], df_p.iloc[train_size:]
        LOOK_BACK = 3 

        if st.button(f"Jalankan Analisis & Prediksi {forecast_steps} Bulan"):
            results = {}

            # --- PHASE A: ARIMA ---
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

            # --- PHASE B: LSTM ---
            with st.spinner("Melatih LSTM..."):
                scaler_raw = MinMaxScaler(feature_range=(0, 1))
                scaled_train = scaler_raw.fit_transform(train[['Penjualan']])

                lr_reducer = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=10, min_lr=1e-5)
                early_stop = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
                
                X_l, y_l = [], []
                for i in range(LOOK_BACK, len(scaled_train)):
                    X_l.append(scaled_train[i-LOOK_BACK:i, 0])
                    y_l.append(scaled_train[i, 0])
                X_l, y_l = np.array(X_l), np.array(y_l)
                X_l = np.reshape(X_l, (X_l.shape[0], X_l.shape[1], 1))
                
                look_back = 6  # Reduced to 6 to keep more training data if monthly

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
                m_lstm.fit(X_l, y_l, epochs=200, batch_size=4, verbose=0, callbacks=[lr_reducer, early_stop])

                lstm_preds_test = []
                curr_win = scaled_train[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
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

                Xr, yr = [], []
                for i in range(LOOK_BACK, len(scaled_res)):
                    Xr.append(scaled_res[i-LOOK_BACK:i, 0])
                    yr.append(scaled_res[i, 0])
                Xr, yr = np.array(Xr), np.array(yr)
                Xr = np.reshape(Xr, (Xr.shape[0], Xr.shape[1], 1))

                m_hyb = Sequential([LSTM(20, activation='relu', input_shape=(LOOK_BACK, 1)), Dense(1)])
                m_hyb.compile(optimizer='adam', loss='mse')
                m_hyb.fit(Xr, yr, epochs=100, batch_size=4, verbose=0)

                res_preds_test = []
                curr_win_h = scaled_res[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                for _ in range(len(test)):
                    p_h = m_hyb.predict(curr_win_h, verbose=0)
                    res_preds_test.append(p_h[0,0])
                    curr_win_h = np.append(curr_win_h[:, 1:, :], [[p_h[0]]], axis=1)
                
                res_test_final = scaler_res.inverse_transform(np.array(res_preds_test).reshape(-1, 1)).flatten()
                results['HYBRID_TEST'] = results['ARIMA_TEST'] + res_test_final
                results['HYBRID_MAPE'] = mean_absolute_percentage_error(test['Penjualan'], results['HYBRID_TEST'])

            # --- PHASE D: FUTURE PREDICTION ---
            future_dates = pd.date_range(start=test.index[-1], periods=forecast_steps + 1, freq='MS')[1:]
            
            # Future ARIMA
            arima_f = best_arima.get_forecast(steps=len(test) + forecast_steps).predicted_mean.values[-forecast_steps:]
            
            # Future LSTM
            scaled_full = scaler_raw.transform(df_p[['Penjualan']])
            curr_f = scaled_full[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
            lstm_f_list = []
            for _ in range(forecast_steps):
                pf = m_lstm.predict(curr_f, verbose=0)
                lstm_f_list.append(pf[0,0])
                curr_f = np.append(curr_f[:, 1:, :], [[pf[0]]], axis=1)
            lstm_f = scaler_raw.inverse_transform(np.array(lstm_f_list).reshape(-1, 1)).flatten()

            # Future Hybrid
            full_res = (df_p['Penjualan'] - best_arima.predict(start=0, end=len(df_p)-1)).values.reshape(-1, 1)
            scaled_full_res = scaler_res.transform(full_res)
            curr_h_f = scaled_full_res[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
            res_f_list = []
            for _ in range(forecast_steps):
                ph = m_hyb.predict(curr_h_f, verbose=0)
                res_f_list.append(ph[0,0])
                curr_h_f = np.append(curr_h_f[:, 1:, :], [[ph[0]]], axis=1)
            hybrid_f = arima_f + scaler_res.inverse_transform(np.array(res_f_list).reshape(-1, 1)).flatten()

            # --- PHASE E: SELECTION & SAFETY STOCK ---
            mapes = {"ARIMA": results['ARIMA_MAPE'], "LSTM": results['LSTM_MAPE'], "Hybrid": results['HYBRID_MAPE']}
            best_model_name = min(mapes, key=mapes.get)
            
            if best_model_name == "ARIMA":
                best_test_preds = results['ARIMA_TEST']
                best_future_f = arima_f
            elif best_model_name == "LSTM":
                best_test_preds = results['LSTM_TEST']
                best_future_f = lstm_f
            else:
                best_test_preds = results['HYBRID_TEST']
                best_future_f = hybrid_f

            rmse = np.sqrt(mean_squared_error(test['Penjualan'], best_test_preds))
            safety_stock = 1.645 * rmse # Service Level 95%

            # --- UI OUTPUT ---
            st.divider()
            st.success(f"Model Terbaik: **{best_model_name}** (MAPE: {mapes[best_model_name]:.2%})")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("MAPE ARIMA", f"{results['ARIMA_MAPE']:.2%}")
            c2.metric("MAPE LSTM", f"{results['LSTM_MAPE']:.2%}")
            c3.metric("MAPE Hybrid", f"{results['HYBRID_MAPE']:.2%}")

            

            # Plot
            # --- GRAFIK TRAINING & TESTING ---
            st.subheader("1. Hasil Training vs Testing (80/20)")
            fig1, ax1 = plt.subplots(figsize=(12, 5))
            ax1.plot(train.index, train['Penjualan'], label="Data Training", color="blue", alpha=0.6)
            ax1.plot(test.index, test['Penjualan'], label="Data Testing (Aktual)", color="black", linewidth=2)
            ax1.plot(test.index, results['ARIMA_TEST'], label="Prediksi ARIMA", linestyle="--")
            ax1.plot(test.index, results['LSTM_TEST'], label="Prediksi LSTM", linestyle="--")
            ax1.plot(test.index, results['HYBRID_TEST'], label="Prediksi Hybrid", color="red")
            ax1.axvline(train.index[-1], color='green', linestyle='--', label="Batas 80%")
            ax1.legend()
            st.pyplot(fig1)



            df_compare = pd.DataFrame({
                "Aktual": test['Penjualan'].values,
                "Prediksi ARIMA": results['ARIMA_TEST'],
                "Prediksi LSTM": results['LSTM_TEST'],
                "Prediksi Hybrid": results['HYBRID_TEST']
            }, index=test.index.strftime('%B %Y'))

            # Menampilkan tabel dengan pembulatan
            st.dataframe(df_compare.round(0), use_container_width=True)

            # --- GRAFIK MASA DEPAN ---
            st.divider()
            st.subheader(f"2. Prediksi {forecast_steps} Bulan Ke Depan")
            fig2, ax2 = plt.subplots(figsize=(12, 5))
            ax2.plot(df_p.index[-12:], df_p['Penjualan'].iloc[-12:], label="Histori Terakhir", color="black")
            ax2.plot(future_dates, arima_f, label="Masa Depan ARIMA", marker='s', linestyle="--")
            ax2.plot(future_dates, lstm_f, label="Masa Depan LSTM", marker='^', linestyle=":")
            ax2.plot(future_dates, hybrid_f, label="Masa Depan Hybrid", marker='o', linewidth=3, color="red")
            ax2.set_title(f"Proyeksi Penjualan Hingga {future_dates[-1].strftime('%B %Y')}")
            ax2.legend()
            st.pyplot(fig2)

            st.write(f"**Data Prediksi Ke Depan:**")
            st.table(pd.DataFrame({
                "ARIMA": arima_f,
                "LSTM": lstm_f,
                "Hybrid": hybrid_f,
                "Safety Stock": [safety_stock] * forecast_steps,
                "Total Stok Disarankan": best_future_f + safety_stock
            }, index=future_dates.strftime('%B %Y')).round(0).astype(int))

            # # Tabel Rencana Stok
            # st.subheader(f"📋 Rencana Stok ({best_model_name} + Safety Stock)")
            # df_final = pd.DataFrame({
            #     "Prediksi Peramalan": best_future_f,
            #     "Safety Stock": [safety_stock] * forecast_steps,
            #     "Total Stok Disarankan": best_future_f + safety_stock
            # }, index=future_dates.strftime('%B %Y')).round(0)
            # st.table(df_final)

else:
    st.info("Silakan unggah file Excel di sidebar untuk memulai.")