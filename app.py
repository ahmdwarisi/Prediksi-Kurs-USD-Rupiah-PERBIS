import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error

# Konfigurasi halaman
st.set_page_config(page_title="Prediksi Kurs JISDOR - ARIMA", layout="wide")
st.title("📈 Prediksi Kurs JISDOR Menggunakan ARIMA")
st.write("Upload file Excel data historis untuk melatih model dan melihat hasil peramalan.")

# 1. Sidebar untuk input & parameter
with st.sidebar:
    st.header("Pengaturan")
    uploaded_file = st.file_uploader("Upload file Excel (.xlsx)", type=["xlsx"])
    is_jisdor = st.checkbox("Format asli Kurs JISDOR (BI)", value=True)
    n_forecast = st.slider("Jumlah hari prediksi ke depan", min_value=1, max_value=30, value=10)
    train_size_pct = st.slider("Persentase data latih (%)", min_value=60, max_value=90, value=80)

# Fungsi caching untuk melatih model agar tidak mengulang proses saat slider digeser
@st.cache_resource
def train_arima_model(train_series):
    model = auto_arima(
        train_series,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore"
    )
    return model

if uploaded_file is not None:
    # 2. Load & Preprocessing Data
    if is_jisdor:
        df = pd.read_excel(uploaded_file, sheet_name="Informasi Kurs Jisdor", skiprows=4)
        df = df[["NO", "Tanggal", "Kurs"]].dropna(subset=["Tanggal", "Kurs"]).copy()

        # Konversi Tanggal & format angka Indonesia (15.572,00 -> 15572.00)
        df["Tanggal"] = pd.to_datetime(df["Tanggal"], format="%m/%d/%Y %I:%M:%S %p")
        df["Kurs_USD"] = (
            df["Kurs"].astype(str)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False)
            .astype(float)
        )

        st.subheader("1. Preview Data")
        st.dataframe(df[["Tanggal", "Kurs_USD"]].head(10), use_container_width=True)

        data = df[["Tanggal", "Kurs_USD"]].sort_values(by="Tanggal").set_index("Tanggal")
        value_col = "Kurs_USD"
    else:
        df = pd.read_excel(uploaded_file)

        st.subheader("1. Preview Data")
        st.dataframe(df.head(10), use_container_width=True)

        cols = df.columns.tolist()
        col1, col2 = st.columns(2)
        with col1:
            date_col = st.selectbox("Pilih kolom Tanggal", cols, index=0)
        with col2:
            value_col = st.selectbox("Pilih kolom Kurs/Nilai", cols, index=min(1, len(cols) - 1))

        data = df[[date_col, value_col]].copy()
        data[date_col] = pd.to_datetime(data[date_col])
        data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
        data = data.dropna().sort_values(by=date_col).set_index(date_col)

    # 3. Split Data Train & Test
    split_idx = int(len(data) * (train_size_pct / 100))
    train = data[value_col].iloc[:split_idx]
    test = data[value_col].iloc[split_idx:]

    # 4. Training Model ARIMA (kirim .values agar tidak membawa DatetimeIndex)
    with st.spinner("Sedang melatih model Auto-ARIMA..."):
        model = train_arima_model(train.values)

    st.success(f"Model terbaik ditemukan: **ARIMA{model.order}**")

    # 5. Evaluasi pada Data Test
    test_pred = model.predict(n_periods=len(test))
    mape = mean_absolute_percentage_error(test, test_pred) * 100
    rmse = root_mean_squared_error(test, test_pred)

    st.subheader("2. Evaluasi Model (Data Test)")
    m1, m2 = st.columns(2)
    m1.metric("MAPE", f"{mape:.2f}%")
    m2.metric("RMSE", f"Rp {rmse:,.2f}")

    # 6. Peramalan ke Depan (Forecast)
    full_model = train_arima_model(data[value_col].values)
    forecast_values, conf_int = full_model.predict(n_periods=n_forecast, return_conf_int=True)

    last_date = data.index[-1]
    forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast)

    df_forecast = pd.DataFrame({
        "Tanggal": forecast_dates,
        "Prediksi Kurs": np.round(forecast_values, 2),
        "Batas Bawah (95%)": np.round(conf_int[:, 0], 2),
        "Batas Atas (95%)": np.round(conf_int[:, 1], 2),
    })

    # 7. Visualisasi Grafik
    st.subheader(f"3. Grafik Prediksi {n_forecast} Hari Kerja ke Depan")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(data.index[-60:], data[value_col].iloc[-60:], label="Data Aktual (60 Hari Terakhir)", color="blue")
    ax.plot(df_forecast["Tanggal"], df_forecast["Prediksi Kurs"], label="Prediksi", color="red", marker="o", linestyle="--")
    ax.fill_between(
        df_forecast["Tanggal"],
        df_forecast["Batas Bawah (95%)"],
        df_forecast["Batas Atas (95%)"],
        color="pink",
        alpha=0.3,
        label="Confidence Interval 95%"
    )
    ax.set_title("Peramalan Kurs JISDOR")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Kurs (IDR)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig)

    # 8. Tabel Hasil Prediksi & Tombol Download
    st.subheader("4. Tabel Hasil Peramalan")
    st.dataframe(df_forecast, use_container_width=True)

    csv = df_forecast.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Hasil Prediksi (.csv)",
        data=csv,
        file_name="hasil_prediksi_jisdor.csv",
        mime="text/csv"
    )

else:
    st.info("Silakan upload file Excel Kurs JISDOR di sidebar sebelah kiri untuk memulai.")