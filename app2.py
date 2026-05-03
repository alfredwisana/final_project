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
st.set_page_config(page_title="Forecasting Suite 80/20 & In-Sample", layout="wide")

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
    
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # Memaksa TensorFlow menggunakan operasi deterministik (opsional)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'

# --- 3. Sidebar: Upload & Konfigurasi ---
st.sidebar.title("📁 Pengaturan Data")
st.sidebar.write(f"File yang diupload merupakan file excel dengan kolom [Date, Barang, Penjualan]")
uploaded_file = st.sidebar.file_uploader("Unggah File Excel Sales", type=["xlsx"])

if uploaded_file is not None:
    df_full, barang_list = load_uploaded_data(uploaded_file)
    
    if df_full is not None:
        st.sidebar.divider()
        st.sidebar.title("⚙️ Konfigurasi Prediksi")
        selected_product = st.sidebar.selectbox("Pilih Produk", barang_list)
        seasonal_period = st.sidebar.number_input("Periode Musiman (Misal: 12 untuk tahunan)", value=12)
        forecast_steps = st.sidebar.slider("Jumlah bulan ke depan", 1, 12, 6)
        st.sidebar.warning(f"NB: Semakin banyak bulan, hasil akan semakin kurang bagus")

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
            with st.spinner("Melatih ARIMA (80/20)..."):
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
            with st.spinner("Melatih LSTM (80/20)..."):
                set_seed(42)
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
                
                look_back = 6  

                m_lstm = Sequential([
                    LSTM(64, return_sequences=True, input_shape=(look_back, 1), activation='tanh', recurrent_activation='sigmoid'),
                    Dropout(0.2),
                    LSTM(32, return_sequences=False, activation='tanh', recurrent_activation='sigmoid'),
                    Dropout(0.2),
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
            with st.spinner("Melatih Hybrid (80/20)..."):
                set_seed(42)
                train_res = (train['Penjualan'] - best_arima.fittedvalues).values.reshape(-1, 1)
                scaler_res = MinMaxScaler(feature_range=(0, 1))
                scaled_res = scaler_res.fit_transform(train_res)

                Xr, yr = [], []
                for i in range(LOOK_BACK, len(scaled_res)):
                    Xr.append(scaled_res[i-LOOK_BACK:i, 0])
                    yr.append(scaled_res[i, 0])
                
                Xr, yr = np.array(Xr), np.array(yr)
                Xr = np.reshape(Xr, (Xr.shape[0], Xr.shape[1], 1))
                window = 3
                m_hyb = Sequential([
                        LSTM(64, activation='relu', input_shape=(LOOK_BACK, 1), return_sequences=False),
                        Dense(32, activation='relu'),
                        Dense(1)
                    ])
                m_hyb.compile(optimizer='adam', loss='mse')
                m_hyb.fit(Xr, yr, epochs=100, batch_size=4, verbose=0,callbacks=[lr_reducer, early_stop])

                res_preds_test = []
                curr_win_h = scaled_res[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
                for _ in range(len(test)):
                    p_h = m_hyb.predict(curr_win_h, verbose=0)
                    res_preds_test.append(p_h[0,0])
                    curr_win_h = np.append(curr_win_h[:, 1:, :], [[p_h[0]]], axis=1)
                
                res_test_final = scaler_res.inverse_transform(np.array(res_preds_test).reshape(-1, 1)).flatten()
                results['HYBRID_TEST'] = results['ARIMA_TEST'] + res_test_final
                results['HYBRID_MAPE'] = mean_absolute_percentage_error(test['Penjualan'], results['HYBRID_TEST'])

            # --- PHASE D: SARIMA ---
            with st.spinner("Melatih SARIMA (80/20)..."):
                best_mape_sarima, best_cfg_s = float("inf"), None
                pdq = list(itertools.product(range(0, 2), range(0, 2), range(0, 2)))
                seasonal_pdq_list = [(x[0], x[1], x[2], seasonal_period) for x in list(itertools.product(range(0, 2), range(0, 2), range(0, 2)))]
                
                for param in pdq:
                    for param_seasonal in seasonal_pdq_list:
                        try:
                            mod = SARIMAX(train['Penjualan'],order=param,seasonal_order=param_seasonal,enforce_stationarity=False,enforce_invertibility=False)
                            res = mod.fit(disp=False)
                            f = res.forecast(steps=len(test))
                            mape = mean_absolute_percentage_error(test['Penjualan'], f)
                            if mape < best_mape_sarima:
                                best_mape_sarima, best_cfg_s = mape, (param, param_seasonal)
                        except: continue
                
                best_sarima = SARIMAX(train['Penjualan'],order=best_cfg_s[0], seasonal_order=best_cfg_s[1],enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
                results['SARIMA_TEST'] = best_sarima.get_forecast(steps=len(test)).predicted_mean.values
                results['SARIMA_MAPE'] = best_mape_sarima

            # --- PHASE E: SARIMA-LSTM ---
            with st.spinner("Melatih Hybrid SARIMA-LSTM (80/20)..."):
                train_res_s = (train['Penjualan'] - best_sarima.fittedvalues).values.reshape(-1, 1)
                scaler_res_s = MinMaxScaler(feature_range=(-1, 1))
                scaled_res_s = scaler_res_s.fit_transform(train_res_s)
                set_seed(42)

                def create_windowed_data(data, window_size):
                    X, y = [], []
                    for i in range(len(data) - window_size):
                        X.append(data[i:(i + window_size), 0])
                        y.append(data[i + window_size, 0])
                    return np.array(X), np.array(y)

                WINDOW_SIZE = 6 
                X_train, y_train = create_windowed_data(scaled_res_s, WINDOW_SIZE)
                X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

                m_hyb_s = Sequential([
                    LSTM(64, activation='relu', input_shape=(WINDOW_SIZE, 1), return_sequences=False),
                    Dropout(0.1),
                    Dense(1)
                ])
                m_hyb_s.compile(optimizer='adam', loss='mse')
                m_hyb_s.fit(X_train, y_train, epochs=150, batch_size=8, verbose=0)

                res_preds_s = []
                curr_win_s = list(scaled_res_s[-WINDOW_SIZE:].flatten())

                for _ in range(len(test)):
                    X_input = np.array(curr_win_s[-WINDOW_SIZE:]).reshape(1, WINDOW_SIZE, 1)
                    p_h = m_hyb_s.predict(X_input, verbose=0)             
                    pred_value = p_h[0, 0]
                    res_preds_s.append(pred_value)
                    curr_win_s.append(pred_value)
                
                res_test_s_final = scaler_res_s.inverse_transform(np.array(res_preds_s).reshape(-1, 1)).flatten()
                results['HYB_SARIMA_TEST'] = results['SARIMA_TEST'] + res_test_s_final
                results['HYB_SARIMA_MAPE'] = mean_absolute_percentage_error(test['Penjualan'], results['HYB_SARIMA_TEST'])

            # --- PHASE F: FUTURE PREDICTION ---
            future_dates = pd.date_range(start=test.index[-1], periods=forecast_steps + 1, freq='MS')[1:]
            
            # Future ARIMA
            arima_f = best_arima.get_forecast(steps=forecast_steps).predicted_mean.values
            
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

            # Future SARIMA
            sarima_f = best_sarima.get_forecast(steps=forecast_steps).predicted_mean.values

            # Future SARIMA-LSTM
            full_res_s = (df_p['Penjualan'] - best_sarima.predict(start=0, end=len(df_p)-1)).values.reshape(-1, 1)
            scaled_full_res_s = scaler_res.transform(full_res_s)
            curr_h_f_s = scaled_full_res_s[-LOOK_BACK:].reshape((1, LOOK_BACK, 1))
            res_f_list_s = []
            for _ in range(forecast_steps):
                ph_s = m_hyb_s.predict(curr_h_f_s, verbose=0)
                res_f_list_s.append(ph_s[0,0])
                curr_h_f_s = np.append(curr_h_f_s[:, 1:, :], [[ph_s[0]]], axis=1)
            hybrid_sf = sarima_f + scaler_res.inverse_transform(np.array(res_f_list_s).reshape(-1, 1)).flatten()

            # --- PHASE G: SELECTION & SAFETY STOCK ---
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

            rmse = np.sqrt(mean_squared_error(test['Penjualan'], best_test_preds))
            safety_stock = 1.645 * rmse # Service Level 95%

            # --- UI OUTPUT 80/20 ---
            st.divider()
            st.success(f"Model Terbaik (80/20 Split): **{best_model_name}** (MAPE: {mapes[best_model_name]:.2%})")
            
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("MAPE ARIMA", f"{results['ARIMA_MAPE']:.2%}")
            c2.metric("MAPE LSTM", f"{results['LSTM_MAPE']:.2%}")
            c3.metric("MAPE ARIMA-LSTM", f"{results['HYBRID_MAPE']:.2%}")
            c4.metric("MAPE SARIMA", f"{results['SARIMA_MAPE']:.2%}")
            c5.metric("MAPE SARIMA-LSTM", f"{results['HYB_SARIMA_MAPE']:.2%}")

            # --- GRAFIK TRAINING & TESTING ---
            st.subheader("1. Hasil Training vs Testing (Split 80/20)")
            fig1, ax1 = plt.subplots(figsize=(12, 5))
            ax1.plot(train.index, train['Penjualan'], label="Data Training", color="blue", alpha=0.6)
            ax1.plot(test.index, test['Penjualan'], label="Data Testing (Aktual)", color="black", linewidth=2)
            ax1.plot(test.index, results['ARIMA_TEST'], label="Prediksi ARIMA", linestyle="--")
            ax1.plot(test.index, results['LSTM_TEST'], label="Prediksi LSTM", linestyle="--")
            ax1.plot(test.index, results['HYBRID_TEST'], label="Prediksi ARIMA-LSTM", color="red")
            ax1.plot(test.index, results['SARIMA_TEST'], label="Prediksi SARIMA", color="purple")
            ax1.plot(test.index, results['HYB_SARIMA_TEST'], label="Prediksi SARIMA-LSTM", color="orange")

            ax1.axvline(train.index[-1], color='green', linestyle='--', label="Batas 80%")
            ax1.legend()
            st.pyplot(fig1)

            df_compare = pd.DataFrame({
                "Aktual": test['Penjualan'].values,
                "Prediksi ARIMA": results['ARIMA_TEST'],
                "Prediksi LSTM": results['LSTM_TEST'],
                "Prediksi ARIMA-LSTM": results['HYBRID_TEST'],
                "Prediksi SARIMA": results['SARIMA_TEST'],
                "Prediksi SARIMA-LSTM": results['HYB_SARIMA_TEST']
            }, index=test.index.strftime('%B %Y'))

            st.dataframe(df_compare.round(0), use_container_width=True)

            # --- GRAFIK MASA DEPAN ---
            st.divider()
            st.subheader(f"2. Prediksi {forecast_steps} Bulan Ke Depan (Berdasarkan Split 80/20)")
            fig2, ax2 = plt.subplots(figsize=(12, 5))
            ax2.plot(df_p.index[-12:], df_p['Penjualan'].iloc[-12:], label="Histori Terakhir", color="black")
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
            # --- PHASE H: IN-SAMPLE EVALUATION (FULL DATA) ---
            # ==========================================
            st.divider()
            st.subheader("3. Analisis In-Sample (Menggunakan Seluruh Dataset)")
            st.write("Bagian ini melatih model ARIMA dan SARIMA menggunakan **keseluruhan data** (tanpa split) untuk melihat seberapa baik model menyesuaikan diri terhadap data historis (Fitted Values).")

            train_full = df_p.copy()

            # --- 1. In-Sample ARIMA ---
            with st.spinner("Melatih ARIMA (In-Sample Full Data)..."):
                p_values = range(0, 3) 
                d_values = range(0, 2) 
                q_values = range(0, 3)
                pdq_combinations = list(itertools.product(p_values, d_values, q_values))

                best_mape_ARIMA_full, best_cfg_ARIMA_full = float("inf"), None

                for params in pdq_combinations:
                    try:
                        model = ARIMA(train_full['Penjualan'], order=params)
                        model_fit = model.fit()
                        predictions = model_fit.fittedvalues
                        current_mape_ARIMA = mean_absolute_percentage_error(train_full['Penjualan'], predictions)
                        
                        if current_mape_ARIMA < best_mape_ARIMA_full:
                            best_mape_ARIMA_full = current_mape_ARIMA
                            best_cfg_ARIMA_full = params
                    except:
                        continue
                
                final_model_arima_full = ARIMA(train_full['Penjualan'], order=best_cfg_ARIMA_full).fit()
                final_predictions_ARIMA_full = final_model_arima_full.fittedvalues
                final_rmse_arima_full = mean_squared_error(train_full['Penjualan'], final_predictions_ARIMA_full)**0.5

            # --- 2. In-Sample SARIMA ---
            with st.spinner("Melatih SARIMA (In-Sample Full Data)..."):
                p = d = q = range(0, 2)
                P = D = Q = range(0, 2)

                pdq = list(itertools.product(p, d, q))
                seasonal_pdq = [(x[0], x[1], x[2], seasonal_period) for x in list(itertools.product(P, D, Q))]

                best_mape_SARIMA_full, best_cfg_SARIMA_full, best_seasonal_cfg_full = float("inf"), None, None

                for param in pdq:
                    for param_seasonal in seasonal_pdq:
                        try:
                            model = SARIMAX(train_full['Penjualan'], order=param, seasonal_order=param_seasonal, enforce_stationarity=False, enforce_invertibility=False)
                            results_sarima = model.fit(disp=False)
                            predictions = results_sarima.fittedvalues
                            current_mape_SARIMA = mean_absolute_percentage_error(train_full['Penjualan'], predictions)
                            
                            if current_mape_SARIMA < best_mape_SARIMA_full:
                                best_mape_SARIMA_full = current_mape_SARIMA
                                best_cfg_SARIMA_full = param
                                best_seasonal_cfg_full = param_seasonal
                        except:
                            continue

                final_model_sarima_full = SARIMAX(train_full['Penjualan'], order=best_cfg_SARIMA_full, seasonal_order=best_seasonal_cfg_full, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                final_predictions_SARIMA_full = final_model_sarima_full.fittedvalues
                final_rmse_sarima_full = mean_squared_error(train_full['Penjualan'], final_predictions_SARIMA_full)**0.5

            # Tampilkan metrik In-Sample
            col_in1, col_in2 = st.columns(2)
            with col_in1:
                st.info(f"**BEST ARIMA (In-Sample): {best_cfg_ARIMA_full}**\n\nMAPE: {best_mape_ARIMA_full:.2%} | RMSE: {final_rmse_arima_full:.2f}")
            with col_in2:
                st.info(f"**BEST SARIMA (In-Sample): {best_cfg_SARIMA_full}x{best_seasonal_cfg_full}**\n\nMAPE: {best_mape_SARIMA_full:.2%} | RMSE: {final_rmse_sarima_full:.2f}")

            # Plotting In-Sample
            fig3, ax3 = plt.subplots(figsize=(14, 7))
            ax3.plot(train_full.index, train_full['Penjualan'], label='Actual Data (Seluruh Data)', color='steelblue', marker='o', markersize=4)
            ax3.plot(train_full.index, final_predictions_ARIMA_full, label=f'Fitted ARIMA {best_cfg_ARIMA_full} (MAPE: {best_mape_ARIMA_full:.2%})', color='red', linestyle='--')
            ax3.plot(train_full.index, final_predictions_SARIMA_full, label=f'Fitted SARIMA {best_cfg_SARIMA_full}x{best_seasonal_cfg_full} (MAPE: {best_mape_SARIMA_full:.2%})', color='crimson', linestyle='--')
            
            ax3.set_title('ARIMA & SARIMA In-Sample Performance (Entire Dataset Used for Training & Eval)', fontsize=14)
            ax3.set_xlabel('Date')
            ax3.set_ylabel('Penjualan')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            st.pyplot(fig3)

else:
    st.info("Silakan unggah file Excel di sidebar untuk memulai.")