import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
import warnings
import os
import random

# Library Forecasting
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow as tf

# Menghilangkan peringatan sistem
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
warnings.filterwarnings("ignore")

# --- 1. Konfigurasi Halaman ---
st.set_page_config(page_title="Forecasting Suite Pro: Multi-Model & Aggregation", layout="wide")

# --- 2. Fungsi Helper ---
def load_uploaded_data(file):
    try:
        df = pd.read_excel(file, parse_dates=['Date'], index_col='Date')
        df = df.sort_index()
        products = df['Barang'].unique().tolist()
        return df, products
    except Exception as e:
        st.error(f"Format file tidak sesuai. Error: {e}")
        return None, None
    
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'

# --- 3. Sidebar: Upload & Konfigurasi ---
st.sidebar.title("📁 Pengaturan Data")
st.sidebar.write("File Excel harus memiliki minimal kolom: [Date, Barang, Penjualan, Penjualan_dalam_berat]")

uploaded_file = st.sidebar.file_uploader("Unggah File Excel Sales", type=["xlsx"])

if uploaded_file is not None:
    df_full, barang_list = load_uploaded_data(uploaded_file)
    
    if df_full is not None:
        st.sidebar.divider()
        st.sidebar.title("⚙️ Konfigurasi Analisis")
        
        # --- Opsi Cakupan Data (Agregasi) ---
        analysis_mode = st.sidebar.radio(
            "Cakupan Data:", 
            ["Produk Tunggal", "Beberapa Produk (Agregat Kustom)", "Seluruh Produk (Agregat Total)"]
        )
        
        target_col = 'Penjualan' 
        
        if analysis_mode == "Produk Tunggal":
            selected_product = st.sidebar.selectbox("Pilih Produk", barang_list)
            numeric_cols = df_full.select_dtypes(include=np.number).columns.tolist()
            target_col = st.sidebar.selectbox("Pilih Metrik Target:", numeric_cols, index=numeric_cols.index('Penjualan') if 'Penjualan' in numeric_cols else 0)
            df_p = df_full[df_full['Barang'] == selected_product].copy()
            title_name = selected_product
            
        elif analysis_mode == "Beberapa Produk (Agregat Kustom)":
            selected_products = st.sidebar.multiselect(
                "Pilih Produk untuk Diagregasi:", 
                barang_list, 
                default=barang_list[:2] if len(barang_list) > 1 else barang_list
            )
            if not selected_products:
                st.sidebar.warning("Silakan pilih minimal satu produk.")
                st.stop()
            numeric_cols = df_full.select_dtypes(include=np.number).columns.tolist()
            target_col = st.sidebar.selectbox("Pilih Metrik Target:", numeric_cols, index=numeric_cols.index('Penjualan') if 'Penjualan' in numeric_cols else 0)
            df_filtered = df_full[df_full['Barang'].isin(selected_products)]
            df_p = df_filtered.groupby(df_filtered.index).agg({target_col: 'sum'})
            title_name = f"Agregasi {len(selected_products)} Produk"

        else: # Seluruh Produk
            numeric_cols = df_full.select_dtypes(include=np.number).columns.tolist()
            target_col = st.sidebar.selectbox("Pilih Metrik Target:", numeric_cols, index=numeric_cols.index('Penjualan') if 'Penjualan' in numeric_cols else 0)
            df_p = df_full.groupby(df_full.index).agg({target_col: 'sum'})
            title_name = "Total Keseluruhan Produk"

        seasonal_period = st.sidebar.number_input("Periode Musiman", value=12)
        forecast_steps = st.sidebar.slider("Jumlah bulan ke depan", 1, 12, 6)

        st.title(f"📈 Analisis Peramalan: {title_name}")

        # --- 4. Preprocessing Data ---
        if len(df_p) < 10:
            st.warning("Data terlalu sedikit untuk melakukan peramalan.")
            st.stop()
            
        train_size = int(len(df_p) * 0.8)
        train, test = df_p.iloc[:train_size], df_p.iloc[train_size:]
        LOOK_BACK = 3

        if st.button(f"Jalankan Analisis & Prediksi {forecast_steps} Bulan"):
            results = {}

            # --- PHASE A: ARIMA ---
            with st.spinner("Melatih ARIMA (80/20)..."):
                best_mape, best_cfg = float("inf"), (1,1,1)
                for p, d, q in itertools.product(range(0,3), range(0,2), range(0,3)):
                    try:
                        m = ARIMA(train[target_col], order=(p,d,q)).fit()
                        f = m.get_forecast(steps=len(test)).predicted_mean
                        mape = mean_absolute_percentage_error(test[target_col], f)
                        if mape < best_mape:
                            best_mape, best_cfg = mape, (p,d,q)
                    except: continue
                best_arima = ARIMA(train[target_col], order=best_cfg).fit()
                results['ARIMA_TEST'] = best_arima.get_forecast(steps=len(test)).predicted_mean.values
                results['ARIMA_MAPE'] = best_mape

            # --- PHASE B: LSTM ---
            with st.spinner("Melatih LSTM (80/20)..."):
                set_seed(42)
                scaler_raw = MinMaxScaler(feature_range=(0, 1))
                scaled_train = scaler_raw.fit_transform(train[[target_col]])
                lr_reducer = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=10, min_lr=1e-5)
                early_stop = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
                X_l, y_l = [], []
                for i in range(LOOK_BACK, len(scaled_train)):
                    X_l.append(scaled_train[i-LOOK_BACK:i, 0])
                    y_l.append(scaled_train[i, 0])
                X_l, y_l = np.array(X_l), np.array(y_l)
                X_l = np.reshape(X_l, (X_l.shape[0], X_l.shape[1], 1))
                m_lstm = Sequential([
                    LSTM(64, return_sequences=True, input_shape=(LOOK_BACK, 1), activation='tanh'),
                    Dropout(0.2),
                    LSTM(32, return_sequences=False, activation='tanh'),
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
                results['LSTM_MAPE'] = mean_absolute_percentage_error(test[target_col], results['LSTM_TEST'])

            # --- PHASE C: HYBRID ARIMA-LSTM ---
            with st.spinner("Melatih Hybrid ARIMA-LSTM..."):
                train_res = (train[target_col] - best_arima.fittedvalues).values.reshape(-1, 1)
                scaler_res = MinMaxScaler(feature_range=(0, 1))
                scaled_res = scaler_res.fit_transform(train_res)
                Xr, yr = [], []
                for i in range(LOOK_BACK, len(scaled_res)):
                    Xr.append(scaled_res[i-LOOK_BACK:i, 0])
                    yr.append(scaled_res[i, 0])
                Xr = np.reshape(np.array(Xr), (len(Xr), LOOK_BACK, 1))
                m_hyb = Sequential([LSTM(64, input_shape=(LOOK_BACK, 1)), Dense(1)])
                m_hyb.compile(optimizer='adam', loss='mse')
                m_hyb.fit(Xr, np.array(yr), epochs=100, batch_size=4, verbose=0)
                res_preds_test = []
                curr_win_h = scaled_res[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                for _ in range(len(test)):
                    p_h = m_hyb.predict(curr_win_h, verbose=0)
                    res_preds_test.append(p_h[0,0])
                    curr_win_h = np.append(curr_win_h[:, 1:, :], [[p_h[0]]], axis=1)
                res_test_final = scaler_res.inverse_transform(np.array(res_preds_test).reshape(-1, 1)).flatten()
                results['HYBRID_TEST'] = results['ARIMA_TEST'] + res_test_final
                results['HYBRID_MAPE'] = mean_absolute_percentage_error(test[target_col], results['HYBRID_TEST'])

            # --- PHASE D: SARIMA ---
            with st.spinner("Melatih SARIMA..."):
                best_mape_sarima, best_cfg_s = float("inf"), None
                pdq = list(itertools.product(range(0, 2), range(0, 2), range(0, 2)))
                s_pdq = [(x[0], x[1], x[2], seasonal_period) for x in list(itertools.product(range(0, 2), range(0, 2), range(0, 2)))]
                for param in pdq:
                    for param_seasonal in s_pdq:
                        try:
                            mod = SARIMAX(train[target_col], order=param, seasonal_order=param_seasonal, enforce_stationarity=False, enforce_invertibility=False)
                            res = mod.fit(disp=False)
                            f = res.forecast(steps=len(test))
                            mape = mean_absolute_percentage_error(test[target_col], f)
                            if mape < best_mape_sarima:
                                best_mape_sarima, best_cfg_s = mape, (param, param_seasonal)
                        except: continue
                best_sarima = SARIMAX(train[target_col], order=best_cfg_s[0], seasonal_order=best_cfg_s[1], enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                results['SARIMA_TEST'] = best_sarima.get_forecast(steps=len(test)).predicted_mean.values
                results['SARIMA_MAPE'] = best_mape_sarima

            # --- PHASE E: HYBRID SARIMA-LSTM ---
            with st.spinner("Melatih Hybrid SARIMA-LSTM..."):
                train_res_s = (train[target_col] - best_sarima.fittedvalues).values.reshape(-1, 1)
                scaler_res_s = MinMaxScaler(feature_range=(-1, 1))
                scaled_res_s = scaler_res_s.fit_transform(train_res_s)
                X_s, y_s = [], []
                for i in range(LOOK_BACK, len(scaled_res_s)):
                    X_s.append(scaled_res_s[i-LOOK_BACK:i, 0])
                    y_s.append(scaled_res_s[i, 0])
                X_s = np.reshape(np.array(X_s), (len(X_s), LOOK_BACK, 1))
                m_hyb_s = Sequential([LSTM(64, input_shape=(LOOK_BACK, 1)), Dense(1)])
                m_hyb_s.compile(optimizer='adam', loss='mse')
                m_hyb_s.fit(X_s, np.array(y_s), epochs=100, verbose=0)
                res_preds_s = []
                curr_win_s = scaled_res_s[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                for _ in range(len(test)):
                    p_s = m_hyb_s.predict(curr_win_s, verbose=0)
                    res_preds_s.append(p_s[0,0])
                    curr_win_s = np.append(curr_win_s[:, 1:, :], [[p_s[0]]], axis=1)
                res_test_s_final = scaler_res_s.inverse_transform(np.array(res_preds_s).reshape(-1, 1)).flatten()
                results['HYB_SARIMA_TEST'] = results['SARIMA_TEST'] + res_test_s_final
                results['HYB_SARIMA_MAPE'] = mean_absolute_percentage_error(test[target_col], results['HYB_SARIMA_TEST'])


           
            # --- PHASE F: FUTURE PREDICTION ---
            # ==========================================
            with st.spinner(f"Memproyeksikan {forecast_steps} bulan ke depan..."):
                future_dates = pd.date_range(start=test.index[-1], periods=forecast_steps + 1, freq='MS')[1:]
                
                # 1. Future ARIMA
                arima_f = best_arima.get_forecast(steps=forecast_steps).predicted_mean.values
                
                # 2. Future LSTM
                scaled_full = scaler_raw.transform(df_p[[target_col]])
                curr_f = scaled_full[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                lstm_f_list = []
                for _ in range(forecast_steps):
                    pf = m_lstm.predict(curr_f, verbose=0)
                    lstm_f_list.append(pf[0,0])
                    curr_f = np.append(curr_f[:, 1:, :], [[pf[0]]], axis=1)
                lstm_f = scaler_raw.inverse_transform(np.array(lstm_f_list).reshape(-1, 1)).flatten()

                # 3. Future Hybrid ARIMA-LSTM
                full_res = (df_p[target_col] - best_arima.predict(start=0, end=len(df_p)-1)).values.reshape(-1, 1)
                scaled_full_res = scaler_res.transform(full_res)
                curr_h_f = scaled_full_res[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                res_f_list = []
                for _ in range(forecast_steps):
                    ph = m_hyb.predict(curr_h_f, verbose=0)
                    res_f_list.append(ph[0,0])
                    curr_h_f = np.append(curr_h_f[:, 1:, :], [[ph[0]]], axis=1)
                hybrid_f = arima_f + scaler_res.inverse_transform(np.array(res_f_list).reshape(-1, 1)).flatten()

                # 4. Future SARIMA
                sarima_f = best_sarima.get_forecast(steps=forecast_steps).predicted_mean.values

                # 5. Future Hybrid SARIMA-LSTM
                full_res_s = (df_p[target_col] - best_sarima.predict(start=0, end=len(df_p)-1)).values.reshape(-1, 1)
                # Gunakan scaler yang sesuai (scaler_res_s jika berbeda)
                scaled_full_res_s = scaler_res_s.transform(full_res_s) 
                curr_h_f_s = scaled_full_res_s[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                res_f_list_s = []
                for _ in range(forecast_steps):
                    ph_s = m_hyb_s.predict(curr_h_f_s, verbose=0)
                    res_f_list_s.append(ph_s[0,0])
                    curr_h_f_s = np.append(curr_h_f_s[:, 1:, :], [[ph_s[0]]], axis=1)
                hybrid_sf = sarima_f + scaler_res_s.inverse_transform(np.array(res_f_list_s).reshape(-1, 1)).flatten()

            # --- LOGIKA PENENTUAN PREDIKSI TERBAIK ---
            mapes = {"ARIMA": results['ARIMA_MAPE'], "LSTM": results['LSTM_MAPE'], "Hybrid_ARIMA-LSTM": results['HYBRID_MAPE'], "SARIMA":results['SARIMA_MAPE'], "Hybrid_SARIMA-LSTM":results['HYB_SARIMA_MAPE']}
            best_model_name = min(mapes, key=mapes.get)
            
            if best_model_name == "ARIMA":
                best_test_preds = results['ARIMA_TEST']
                best_future_f = arima_f
            elif best_model_name == "LSTM":
                best_test_preds = results['LSTM_TEST']
                best_future_f = lstm_f
            elif best_model_name == "SARIMA":
                best_test_preds = results['SARIMA_TEST']
                best_future_f = sarima_f
            elif best_model_name == "Hybrid_SARIMA-LSTM":
                best_test_preds = results['HYB_SARIMA_TEST']
                best_future_f = hybrid_sf
            else:
                best_test_preds = results['HYBRID_TEST']
                best_future_f = hybrid_f


            # Kalkulasi Safety Stock sederhana (95% Service Level)
            rmse_test = np.sqrt(mean_squared_error(test[target_col], best_test_preds))
            safety_stock = 1.645 * rmse_test

            cols = st.columns(5)
            for i, (m, v) in enumerate(mapes.items()):
                cols[i].metric(m, f"{v:.2%}")

            c1, c2 = st.columns(2)
            c1.metric("Parameter  ARIMA", f"{best_cfg}")
            c2.metric("Paremater SARIMA", f"{best_cfg_s[0]}x{best_cfg_s[1]}")    


            # Grafik Hasil Test
            # --- UI OUTPUT 80/20 ---
            st.divider()
            st.success(f"Model Terbaik (80/20 Split): **{best_model_name}** (MAPE: {mapes[best_model_name]:.2%})")

            # --- GRAFIK TRAINING & TESTING (ALL MODELS) ---
            st.subheader("1. Perbandingan Prediksi Seluruh Model (Split 80/20)")
            fig1, ax1 = plt.subplots(figsize=(12, 6))
            
            # Data Historis
            ax1.plot(train.index, train[target_col], label="Data Training", color="blue", alpha=0.3)
            ax1.plot(test.index, test[target_col], label="Data Testing (Aktual)", color="black", linewidth=2.5)
            
            # Seluruh Model Prediksi
            ax1.plot(test.index, results['ARIMA_TEST'], label=f"ARIMA (MAPE: {results['ARIMA_MAPE']:.2%})", linestyle="--", alpha=0.8)
            ax1.plot(test.index, results['LSTM_TEST'], label=f"LSTM (MAPE: {results['LSTM_MAPE']:.2%})", linestyle="--", alpha=0.8)
            ax1.plot(test.index, results['SARIMA_TEST'], label=f"SARIMA (MAPE: {results['SARIMA_MAPE']:.2%})", linestyle="-.", alpha=0.8)
            ax1.plot(test.index, results['HYBRID_TEST'], label=f"Hybrid ARIMA-LSTM (MAPE: {results['HYBRID_MAPE']:.2%})", linewidth=2)
            ax1.plot(test.index, results['HYB_SARIMA_TEST'], label=f"Hybrid SARIMA-LSTM (MAPE: {results['HYB_SARIMA_MAPE']:.2%})", linewidth=2)

            # Garis Batas
            ax1.axvline(train.index[-1], color='green', linestyle=':', label="Batas Train/Test", linewidth=2)
            
            ax1.set_title(f"Visualisasi Hasil Uji Coba: {title_name}", fontsize=14)
            ax1.set_ylabel(target_col)
            ax1.legend(loc='upper left', bbox_to_anchor=(1, 1))
            st.pyplot(fig1)

            # --- TABEL PERBANDINGAN NILAI ---
            
            # Membuat DataFrame untuk tabel
            df_compare = pd.DataFrame({
                "Aktual": test[target_col].values,
                "ARIMA": results['ARIMA_TEST'],
                "LSTM": results['LSTM_TEST'],
                "SARIMA": results['SARIMA_TEST'],
                "ARIMA-LSTM": results['HYBRID_TEST'],
                "SARIMA-LSTM": results['HYB_SARIMA_TEST']
            }, index=test.index.strftime('%d %B %Y'))

            # Menampilkan tabel dengan highlight warna pada nilai aktual
            st.dataframe(
                df_compare.round(2).style.highlight_max(axis=0, color='#e6f3ff', subset=['Aktual']), 
                use_container_width=True
            )


            # --- GRAFIK MASA DEPAN ---
            st.divider()
            st.subheader(f"2. Prediksi {forecast_steps} Bulan Ke Depan (Berdasarkan Split 80/20)")
            fig2, ax2 = plt.subplots(figsize=(12, 5))
            ax2.plot(df_p.index[-12:], df_p[target_col].iloc[-12:], label="Histori Terakhir", color="black")
            ax2.plot(future_dates, arima_f, label="Masa Depan ARIMA", marker='s', linestyle="--")
            ax2.plot(future_dates, lstm_f, label="Masa Depan LSTM", marker='^', linestyle=":")
            ax2.plot(future_dates, hybrid_f, label="Masa Depan ARIMA-LSTM", marker='o', linewidth=3, color="red")
            ax2.plot(future_dates, sarima_f, label="Masa Depan SARIMA", marker='o', linewidth=3, color="purple")
            ax2.plot(future_dates, hybrid_sf, label="Masa Depan SARIMA-LSTM", marker='s', linewidth=3, color="orange")

            ax2.set_title(f"Proyeksi Penjualan Hingga {future_dates[-1].strftime('%B %Y')}")
            ax2.legend()
            st.pyplot(fig2)

            st.write(f"**Data Prediksi Ke Depan:**")
            st.table(pd.DataFrame({
                "ARIMA": arima_f,
                "LSTM": lstm_f,
                "ARIMA-LSTM": hybrid_f,
                "SARIMA": sarima_f,
                "SARIMA-LSTM" : hybrid_sf,
                "Safety Stock": [safety_stock] * forecast_steps,
                "Total Stok Disarankan": best_future_f + safety_stock
            }, index=future_dates.strftime('%B %Y')).round(0).astype(int))

            # ==========================================
            # --- PHASE G: IN-SAMPLE (FULL DATA) ---
            # ==========================================
            st.divider()
            st.subheader("3. Analisis In-Sample (Kesesuaian Model terhadap Data Historis)")
            st.write("Bagian ini membandingkan data aktual dengan nilai yang 'dipelajari' oleh model (Fitted Values) pada seluruh dataset.")

            with st.spinner("Menghitung In-Sample..."):
                # Fit Model pada Seluruh Data menggunakan Parameter Terbaik dari Phase sebelumnya
                full_model_arima = ARIMA(df_p[target_col], order=best_cfg).fit()
                full_model_sarima = SARIMAX(df_p[target_col], order=best_cfg_s[0], seasonal_order=best_cfg_s[1]).fit(disp=False)
                
                # 1. Hitung MAPE In-Sample
                mape_arima_in = mean_absolute_percentage_error(df_p[target_col], full_model_arima.fittedvalues)
                mape_sarima_in = mean_absolute_percentage_error(df_p[target_col], full_model_sarima.fittedvalues)
                rmse_arima_in = np.sqrt(mean_squared_error(df_p[target_col], full_model_arima.fittedvalues))
                rmse_sarima_in = np.sqrt(mean_squared_error(df_p[target_col], full_model_sarima.fittedvalues))

                col_in1, col_in2 = st.columns(2)
            with col_in1:
                st.info(f"**BEST ARIMA (In-Sample): {best_cfg}**\n\nMAPE: {mape_arima_in:.2%} | RMSE: {rmse_arima_in:.2f}")
            with col_in2:
                st.info(f"**BEST SARIMA (In-Sample): {best_cfg_s[0]}x{best_cfg_s[1]}**\n\nMAPE: {mape_sarima_in:.2%} | RMSE: {rmse_sarima_in:.2f}")

                # 3. Visualisasi In-Sample
            fig2, ax2 = plt.subplots(figsize=(12, 5))
            ax2.plot(df_p.index, df_p[target_col], label="Data Aktual", color="steelblue", marker='o', markersize=3, alpha=0.7)
            
            # Plot Fitted Values dengan keterangan MAPE di legenda
            ax2.plot(df_p.index, full_model_arima.fittedvalues, 
                        label=f"Fitted ARIMA {best_cfg} (MAPE: {mape_arima_in:.2%})", 
                        color="red", linestyle="--")
            
            ax2.plot(df_p.index, full_model_sarima.fittedvalues, 
                        label=f"Fitted SARIMA {best_cfg_s[0]}x{best_cfg_s[1]} (MAPE: {mape_sarima_in:.2%})", 
                        color="crimson", linestyle=":")
            
            ax2.set_title("Perbandingan Data Aktual vs Fitted Values (In-Sample)", fontsize=14)
            ax2.set_xlabel("Tanggal")
            ax2.set_ylabel(target_col)
            ax2.legend(loc='best')
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig2)

else:
    st.info("Silakan unggah file Excel di sidebar untuk memulai.")