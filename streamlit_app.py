import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Zonasi Stunting Jabar",
    page_icon="👶",
    layout="wide"
)

# --- FUNGSI LOAD DATA & MODEL ---
@st.cache_data
def load_data():
    df = pd.read_csv('hasil_clustering_stunting_jabar.csv')
    return df

@st.cache_resource
def train_model(df):
    features = ['prevalensi_balita_stunting', 'persentase_penduduk_miskin', 
                'persentase_sanitasi_layak', 'persentase_sarana_air', 
                'persentase_kunjungan_ibu_hamil']
    
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means 3 Cluster
    model = KMeans(n_clusters=3, random_state=42)
    model.fit(X_scaled)
    
    return model, scaler, features

# Load Data
try:
    df = load_data()
    model, scaler, feature_cols = train_model(df)
    
    # Mapping Nama Cluster 
    cluster_names = {
        0: "Zona Hijau (Aman & Maju)",
        1: "Zona Merah (Krisis Infrastruktur)",
        2: "Zona Kuning (Masalah Gizi/Pola Asuh)"
    }
    df['label_cluster'] = df['cluster'].map(cluster_names).fillna("Cluster Lain")
    
except Exception as e:
    st.error(f"Error: {e}. Pastikan file 'hasil_clustering_stunting_jabar.csv' sudah ada.")
    st.stop()

# --- SIDEBAR---
st.sidebar.header("🎛️ Simulasi Kebijakan Daerah")
st.sidebar.write("Ubah parameter untuk melihat prediksi zonasi:")

in_stunting = st.sidebar.slider("Angka Stunting (%)", 0.0, 50.0, 20.0)
in_miskin = st.sidebar.slider("Angka Kemiskinan (%)", 0.0, 30.0, 10.0)
in_sanitasi = st.sidebar.slider("Akses Sanitasi Layak (%)", 0.0, 100.0, 80.0)
in_air = st.sidebar.slider("Akses Air Minum (%)", 0.0, 100.0, 70.0)
in_ibu = st.sidebar.slider("Kunjungan Ibu Hamil (K4) (%)", 50.0, 120.0, 90.0)

if st.sidebar.button("Cek Zonasi Wilayah"):
    input_data = [[in_stunting, in_miskin, in_sanitasi, in_air, in_ibu]]
    input_scaled = scaler.transform(input_data)
    pred_cluster = model.predict(input_scaled)[0]
    pred_label = cluster_names.get(pred_cluster, f"Cluster {pred_cluster}")
    
    st.sidebar.success(f"Masuk Kategori: **{pred_label}**")
    
    if pred_cluster == 1:
        st.sidebar.warning("⚠️ Rekomendasi: Prioritaskan pembangunan air bersih & bansos.")
    elif pred_cluster == 2:
        st.sidebar.warning("⚠️ Rekomendasi: Fokus edukasi gizi & PMT (Pemberian Makanan Tambahan).")
    else:
        st.sidebar.success("✅ Rekomendasi: Pertahankan program, jadikan percontohan.")

# --- HALAMAN UTAMA ---
st.title("👶 Dashboard Prioritas Penanganan Stunting Jabar")
st.markdown("Aplikasi ini mengelompokkan 27 Kab/Kota berdasarkan **faktor penyebab stunting** (Lingkungan vs Ekonomi) menggunakan *K-Means Clustering*.")

# 1. KPI / METRICS
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rata-rata Stunting", f"{df['prevalensi_balita_stunting'].mean():.1f}%")
col2.metric("Rata-rata Kemiskinan", f"{df['persentase_penduduk_miskin'].mean():.1f}%")
col3.metric("Akses Air Bersih", f"{df['persentase_sarana_air'].mean():.1f}%")
col4.metric("Sanitasi Layak", f"{df['persentase_sanitasi_layak'].mean():.1f}%")

st.divider()

# 2. CHART VISUALIZATION
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("🗺️ Peta Masalah: Stunting vs Ekonomi")
    # Scatter Plot: Sumbu X=Kemiskinan, Sumbu Y=Stunting
    fig_scatter = px.scatter(
        df,
        x="persentase_penduduk_miskin",
        y="prevalensi_balita_stunting",
        color="label_cluster",
        size="prevalensi_balita_stunting", # Makin besar bola, makin parah stuntingnya
        hover_data=["nama_kabupaten_kota", "persentase_sarana_air"],
        title="Hubungan Kemiskinan vs Stunting (Warna = Zonasi)",
        labels={
            "persentase_penduduk_miskin": "Persentase Penduduk Miskin (%)",
            "prevalensi_balita_stunting": "Angka Stunting (%)"
        }
    )
    # garis rata-rata (Benchmark)
    fig_scatter.add_hline(y=20, line_dash="dot", annotation_text="Target Nasional (14-20%)", annotation_position="bottom right")
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_right:
    st.subheader("📊 Jumlah Daerah per Zona")
    counts = df['label_cluster'].value_counts().reset_index()
    counts.columns = ['Zona', 'Jumlah Daerah']
    fig_bar = px.bar(counts, x='Zona', y='Jumlah Daerah', color='Zona')
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

# 3. PERBANDINGAN KARAKTERISTIK (Radar Chart/Bar Group)
st.subheader("📈 Profil Penyebab per Zona")
# Group by cluster and calculate mean
avg_cluster = df.groupby('label_cluster')[feature_cols].mean().reset_index()
# Melt for visualization
avg_melt = avg_cluster.melt(id_vars='label_cluster', var_name='Indikator', value_name='Nilai Rata-rata')

fig_comp = px.bar(
    avg_melt, 
    x='Indikator', 
    y='Nilai Rata-rata', 
    color='label_cluster', 
    barmode='group',
    title="Apa bedanya Zona Merah, Kuning, dan Hijau?"
)
st.plotly_chart(fig_comp, use_container_width=True)

# 4. TABEL DATA
st.subheader("📂 Detail Data Kabupaten/Kota")
st.dataframe(df[['nama_kabupaten_kota', 'label_cluster'] + feature_cols].sort_values('prevalensi_balita_stunting', ascending=False))