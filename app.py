from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import scipy.stats as stats

st.set_page_config(page_title="ARIMA Forecast Studio - Kurs JISDOR", layout="wide")

# Muat file CSS desain terpisah (styles.css)
css_path = Path(__file__).parent / "styles.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 📁 Sumber Model")
    uploaded_model = st.file_uploader("Unggah file model alternatif (opsional)", type=["pkl", "pickle"])
    
    model_paket = None
    default_order = (2, 1, 0)
    default_df = None

    if uploaded_model is not None:
        model_paket = joblib.load(uploaded_model)
        st.success("Model alternatif berhasil dimuat")
    else:
        try:
            model_paket = joblib.load("model_arima_jisdor.pkl")
            st.success("Model lokal terdeteksi\n\nOtomatis dibaca: `model_arima_jisdor.pkl`")
        except FileNotFoundError:
            st.warning("File `model_arima_jisdor.pkl` tidak ditemukan. Silakan unggah model atau data.")

    if isinstance(model_paket, dict):
        default_order = model_paket.get("order", (2, 1, 0))
        default_df = model_paket.get("data", None)

    st.divider()
    st.markdown("### 📊 Data Kurs JISDOR")
    sumber_data = st.radio(
        "Pilih sumber data",
        ["Data dari model", "Unggah CSV/Excel", "Input manual"]
    )

    df = None
    if sumber_data == "Data dari model":
        if default_df is not None:
            df = default_df.copy()
        else:
            st.error("Data bawaan tidak tersedia di model.")
    elif sumber_data == "Unggah CSV/Excel":
        uploaded_data = st.file_uploader("Unggah file JISDOR (.xlsx / .csv)", type=["xlsx", "csv"])
        if uploaded_data is not None:
            if uploaded_data.name.endswith(".csv"):
                df = pd.read_csv(uploaded_data)
            else:
                raw_df = pd.read_excel(uploaded_data, sheet_name="Informasi Kurs Jisdor", skiprows=4)
                df = raw_df[['Tanggal', 'Kurs']].dropna().copy()
                df['Tanggal'] = pd.to_datetime(df['Tanggal'], format='%m/%d/%Y %I:%M:%S %p')
                df['Kurs_USD'] = (
                    df['Kurs'].astype(str)
                    .str.replace('.', '', regex=False)
                    .str.replace(',', '.', regex=False)
                    .astype(float)
                )
            df = df[['Tanggal', 'Kurs_USD']].sort_values('Tanggal').reset_index(drop=True)
    else:
        manual_text = st.text_area(
            "Masukkan deret nilai kurs (pisahkan dengan koma)",
            "16200, 16215, 16190, 16230, 16250, 16240, 16275, 16290, 16310, 16305"
        )
        try:
            vals = [float(x.strip()) for x in manual_text.replace("\n", ",").split(",") if x.strip()]
            if vals:
                dates = pd.bdate_range(end=pd.Timestamp.today(), periods=len(vals))
                df = pd.DataFrame({"Tanggal": dates, "Kurs_USD": vals})
        except ValueError:
            st.error("Format input manual tidak valid. Pastikan hanya memasukkan angka yang dipisahkan koma.")

    st.divider()
    st.markdown("### ⚙️ Pengaturan Model")
    split_opsi = st.selectbox("Pembagian data latih : data uji", ["80:20", "70:30", "90:10"])
    rasio_train = int(split_opsi.split(":")[0]) / 100.0

    p = st.number_input("Parameter p (AR)", min_value=0, max_value=10, value=int(default_order[0]), step=1)
    d = st.number_input("Parameter d (differencing)", min_value=0, max_value=3, value=int(default_order[1]), step=1)
    q = st.number_input("Parameter q (MA)", min_value=0, max_value=10, value=int(default_order[2]), step=1)

    n_forecast = st.slider("Jumlah hari kerja untuk diramalkan", min_value=1, max_value=60, value=10)
    st.button("🔄 Terapkan Model dan Evaluasi", type="primary", use_container_width=True)

# --- HALAMAN UTAMA ---
st.markdown("""
<div class="banner">
    <small>TIME SERIES ANALYTICS • BANK INDONESIA JISDOR (USD/IDR)</small>
    <h1>ARIMA Forecast Studio</h1>
    <p>Eksplorasi parameter model, evaluasi prediksi, dan proyeksi nilai tukar USD terhadap Rupiah dalam satu dashboard.</p>
</div>
""", unsafe_allow_html=True)

if df is None or len(df) < 10:
    st.info("Silakan pastikan sumber data valid dan memiliki minimal 10 observasi untuk memulai evaluasi.")
    st.stop()

# Pembagian Train & Test
train_size = int(len(df) * rasio_train)
train = df['Kurs_USD'].iloc[:train_size]
test = df['Kurs_USD'].iloc[train_size:]

# Ringkasan Model
st.caption("KONFIGURASI AKTIF")
st.subheader("Ringkasan model")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model ARIMA", f"ARIMA({p}, {d}, {q})")
c2.metric("Skenario", split_opsi)
c3.metric("Data latih", f"{len(train)} observasi")
c4.metric("Data uji", f"{len(test)} observasi")

st.info(f"Model aktif **ARIMA({p}, {d}, {q})**. Evaluasi menggunakan skenario **{split_opsi}**. Ubah parameter pada panel kiri lalu tekan tombol evaluasi untuk memperbarui hasil.")

# Fitting Model Evaluasi (Train -> Test)
try:
    model_eval = ARIMA(train, order=(p, d, q)).fit()
    pred_test = model_eval.forecast(steps=len(test))

    mae = mean_absolute_error(test, pred_test)
    rmse = np.sqrt(mean_squared_error(test, pred_test))
    mape = mean_absolute_percentage_error(test, pred_test) * 100
    r2 = r2_score(test, pred_test) if len(test) >= 2 else float("nan")

    # Hasil Evaluasi
    st.caption("PERFORMA MODEL")
    st.subheader(f"Hasil evaluasi ARIMA({p}, {d}, {q})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"Rp {mae:,.2f}")
    m2.metric("RMSE", f"Rp {rmse:,.2f}")
    m3.metric("MAPE", f"{mape:.2f}%")
    r2_str = f"{r2:.4f}" if not np.isnan(r2) else "N/A"
    m4.metric("R² / AIC", f"{r2_str} | {model_eval.aic:.1f}")

    # Fitting Model Final pada Seluruh Data untuk Forecast ke Depan
    model_full = ARIMA(df['Kurs_USD'], order=(p, d, q)).fit()
    forecast_res = model_full.get_forecast(steps=n_forecast)
    forecast_mean = forecast_res.predicted_mean
    forecast_ci = forecast_res.conf_int(alpha=0.05)

    last_date = pd.to_datetime(df['Tanggal'].max())
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast)

    df_forecast = pd.DataFrame({
        "Tanggal": future_dates,
        "Prediksi_Kurs_USD": np.round(forecast_mean.values, 2),
        "Batas_Bawah_95%": np.round(forecast_ci.iloc[:, 0].values, 2),
        "Batas_Atas_95%": np.round(forecast_ci.iloc[:, 1].values, 2)
    })

    # Tab Visualisasi
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Aktual vs Prediksi",
        "🔮 Proyeksi Ke Depan",
        "🔬 Diagnostik Residual",
        "📋 Tabel Data & Unduh"
    ])

    with tab1:
        st.subheader(f"Aktual vs prediksi ARIMA({p}, {d}, {q})")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=df['Tanggal'].iloc[:train_size], y=train,
            mode='lines', name='Data Latih (Aktual)', line=dict(color='#94a3b8', width=1.5)
        ))
        fig1.add_trace(go.Scatter(
            x=df['Tanggal'].iloc[train_size:], y=test,
            mode='lines', name='Data Uji (Aktual)', line=dict(color='#0d9488', width=2.2)
        ))
        fig1.add_trace(go.Scatter(
            x=df['Tanggal'].iloc[train_size:], y=pred_test,
            mode='lines', name='Prediksi ARIMA', line=dict(color='#ea580c', width=2, dash='dot')
        ))
        fig1.update_layout(
            height=430, hovermode="x unified",
            paper_bgcolor="#FFFDF8", plot_bgcolor="#FFFDF8",
            font=dict(color="#1E2028"),
            xaxis=dict(title="Tanggal", gridcolor="#E5E0D5"),
            yaxis=dict(title="Kurs (Rp / USD)", gridcolor="#E5E0D5"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        st.plotly_chart(fig1, use_container_width=True, theme=None)

    with tab2:
        st.subheader(f"Proyeksi {n_forecast} Hari Kerja Ke Depan")
        recent_df = df.tail(60)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=recent_df['Tanggal'], y=recent_df['Kurs_USD'],
            mode='lines', name='Historis (60 Hari Terakhir)', line=dict(color='#0f2942', width=2)
        ))
        fig2.add_trace(go.Scatter(
            x=df_forecast['Tanggal'], y=df_forecast['Prediksi_Kurs_USD'],
            mode='lines+markers', name='Proyeksi Kurs', line=dict(color='#ea580c', width=2.5)
        ))
        fig2.add_trace(go.Scatter(
            x=list(df_forecast['Tanggal']) + list(df_forecast['Tanggal'][::-1]),
            y=list(df_forecast['Batas_Atas_95%']) + list(df_forecast['Batas_Bawah_95%'][::-1]),
            fill='toself', fillcolor='rgba(234, 88, 12, 0.15)',
            line=dict(color='rgba(255,255,255,0)'), name='Confidence Interval 95%'
        ))
        fig2.update_layout(
            height=430, hovermode="x unified",
            paper_bgcolor="#FFFDF8", plot_bgcolor="#FFFDF8",
            font=dict(color="#1E2028"),
            xaxis=dict(title="Tanggal", gridcolor="#E5E0D5"),
            yaxis=dict(title="Kurs (Rp / USD)", gridcolor="#E5E0D5"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        st.plotly_chart(fig2, use_container_width=True, theme=None)

    with tab3:
        st.subheader("Diagnostik Residual Model")
        residuals = model_full.resid.iloc[1:]
        fig_diag, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor="#FFFDF8")
        for ax_item in axes:
            ax_item.set_facecolor("#FFFDF8")
        
        axes[0].plot(residuals, color='#0d9488', linewidth=1)
        axes[0].axhline(0, color='red', linestyle='--')
        axes[0].set_title("Standardized Residuals")

        n_bins = min(25, max(5, len(residuals) // 2))
        axes[1].hist(residuals, bins=n_bins, density=True, alpha=0.6, color='#0f2942')
        mu, std = stats.norm.fit(residuals)
        if std > 0:
            xmin, xmax = axes[1].get_xlim()
            x_norm = np.linspace(xmin, xmax, 100)
            axes[1].plot(x_norm, stats.norm.pdf(x_norm, mu, std), 'r', linewidth=2)
        axes[1].set_title("Distribusi Residual")

        max_lags = max(1, min(25, len(residuals) - 1))
        plot_acf(residuals, lags=max_lags, ax=axes[2], title="Correlogram (ACF)")
        plt.tight_layout()
        st.pyplot(fig_diag)
        plt.close(fig_diag)

    with tab4:
        st.subheader(f"Tabel Hasil Peramalan ({n_forecast} Hari Kerja)")
        st.dataframe(df_forecast, use_container_width=True)
        csv_data = df_forecast.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Unduh Hasil Peramalan (.CSV)",
            data=csv_data,
            file_name=f"forecast_jisdor_ARIMA_{p}_{d}_{q}.csv",
            mime="text/csv"
        )

except Exception as e:
    st.error(f"Terjadi kesalahan saat melatih model ARIMA({p}, {d}, {q}): {e}")