import json
import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image, UnidentifiedImageError
import streamlit as st

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    cv2 = None
    CV2_AVAILABLE = False

try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
except Exception:
    rembg_remove = None
    REMBG_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
    TF_IMPORT_ERROR = None
except Exception as exc:
    tf = None
    TF_AVAILABLE = False
    TF_IMPORT_ERROR = str(exc)


# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="Sistem Cerdas E-Commerce | UAS Machine Learning",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = "models"

CLUSTER_PROFILES: Dict[int, Dict[str, str]] = {
    0: {
        "nama": "Klaster 0 — The Window Shoppers (Penjelajah Reguler)",
        "ringkasan": (
            "Segmen terbesar (74,1% sesi) dengan aktivitas penelusuran produk menengah "
            "(rata-rata ~26 halaman produk, durasi ~960 detik), bounce rate dan exit rate rendah."
        ),
        "konversi": "14,93%",
        "aksi": (
            "Terapkan retargeting iklan, pengingat keranjang belanja (abandoned cart email), "
            "dan penawaran diskon ringan untuk mendorong konversi menjadi pembelian."
        ),
        "warna": "#3B82F6",
    },
    1: {
        "nama": "Klaster 1 — The Shoppers (Pengunjung Aktif & Bernilai Tinggi)",
        "ringkasan": (
            "Klaster terpenting dengan aktivitas tertinggi di seluruh jenis halaman "
            "(rata-rata ~66 halaman produk, durasi ~2.609 detik) serta rasio keluar paling rendah."
        ),
        "konversi": "23,98% (Tertinggi)",
        "aksi": (
            "Prioritaskan kampanye konversi langsung: rekomendasi produk personal "
            "(upselling/cross-selling), flash sale, voucher checkout, dan penyederhanaan proses bayar."
        ),
        "warna": "#10B981",
    },
    2: {
        "nama": "Klaster 2 — The Bouncers (Pengunjung Sekilas / Cepat Keluar)",
        "ringkasan": (
            "Memiliki BounceRates (0,17) dan ExitRates (0,18) paling tinggi dengan interaksi "
            "halaman produk sangat minim (rata-rata ~2,4 halaman, durasi ~37 detik)."
        ),
        "konversi": "0,47% (Terendah)",
        "aksi": (
            "Perbaiki kecepatan muat halaman dan tata letak UI/UX landing page, serta tampilkan "
            "exit-intent pop-up berisi produk unggulan sebelum pengunjung meninggalkan situs."
        ),
        "warna": "#F59E0B",
    },
}

PRESET_SCENARIOS: Dict[str, Dict] = {
    "Input Kustom": None,
    "Skenario 1: Pengunjung Aktif (Potensi Beli Tinggi)": {
        "Administrative": 5,
        "Administrative_Duration": 140.0,
        "Informational": 2,
        "Informational_Duration": 65.0,
        "ProductRelated": 55,
        "ProductRelated_Duration": 2400.0,
        "BounceRates": 0.005,
        "ExitRates": 0.015,
        "SpecialDay": 0.0,
        "Weekend": False,
        "Month": "Nov",
        "VisitorType": "Returning_Visitor",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
    },
    "Skenario 2: Pengunjung Sekilas (High Bounce)": {
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 2,
        "ProductRelated_Duration": 25.0,
        "BounceRates": 0.18,
        "ExitRates": 0.20,
        "SpecialDay": 0.0,
        "Weekend": True,
        "Month": "May",
        "VisitorType": "New_Visitor",
        "OperatingSystems": 3,
        "Browser": 2,
        "Region": 3,
        "TrafficType": 3,
    },
    "Skenario 3: Penjelajah Reguler (Window Shopper)": {
        "Administrative": 2,
        "Administrative_Duration": 60.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 24,
        "ProductRelated_Duration": 900.0,
        "BounceRates": 0.015,
        "ExitRates": 0.035,
        "SpecialDay": 0.4,
        "Weekend": False,
        "Month": "Dec",
        "VisitorType": "Returning_Visitor",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 1,
    },
}

MONTH_OPTIONS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_OPTIONS = ["Returning_Visitor", "New_Visitor", "Other"]
OS_OPTIONS = list(range(1, 9))
BROWSER_OPTIONS = list(range(1, 14))
REGION_OPTIONS = list(range(1, 10))
TRAFFIC_OPTIONS = list(range(1, 21))

CLUSTERING_VARS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
]
LOG_COLS = CLUSTERING_VARS[:6]


# ==============================================================================
# PEMUATAN MODEL & DATA (CACHED)
# ==============================================================================
@st.cache_resource
def load_tabular_models():
    scaler_tab = joblib.load(os.path.join(MODELS_DIR, "scaler_tabular.joblib"))
    mlp_clf = joblib.load(os.path.join(MODELS_DIR, "mlp_classifier_best.joblib"))
    return scaler_tab, mlp_clf


@st.cache_resource
def load_clustering_models():
    scaler_clus = joblib.load(os.path.join(MODELS_DIR, "scaler_clustering.joblib"))
    kmeans = joblib.load(os.path.join(MODELS_DIR, "kmeans_model_best.joblib"))
    return scaler_clus, kmeans


@st.cache_data
def load_bundling_rules() -> pd.DataFrame:
    df_rules = pd.read_csv(os.path.join(MODELS_DIR, "rules_bundling.csv"))
    return df_rules


@st.cache_resource
def load_cnn_model():
    with open(os.path.join(MODELS_DIR, "label_kelas.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    if not TF_AVAILABLE:
        return None, meta
    model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "cnn_fashion.keras"))
    return model, meta


# ==============================================================================
# FUNGSI BANTU PREPROCESSING & VALIDASI
# ==============================================================================
def validate_session_inputs(inputs: Dict) -> List[str]:
    """Memvalidasi konsistensi input sesi agar tidak memproses data yang tidak wajar."""
    errors: List[str] = []
    for col in ["Administrative", "Informational", "ProductRelated"]:
        dur_col = f"{col}_Duration"
        if inputs[col] == 0 and inputs[dur_col] > 0:
            errors.append(
                f"`{dur_col}` bernilai {inputs[dur_col]:.1f} detik, tetapi jumlah halaman `{col}` adalah 0. "
                f"Sesuai struktur data, durasi > 0 memerlukan jumlah halaman minimal 1."
            )
    for rate_col in ["BounceRates", "ExitRates", "SpecialDay"]:
        if not (0.0 <= inputs[rate_col] <= 1.0):
            errors.append(f"`{rate_col}` harus berada di rentang 0.0 hingga 1.0.")
    if inputs["BounceRates"] > inputs["ExitRates"] + 1e-6:
        errors.append(
            "`BounceRates` tidak lazim melebihi `ExitRates` karena setiap sesi bounce juga dihitung sebagai exit."
        )
    return errors


def build_tabular_vector(inputs: Dict, feature_names: np.ndarray) -> pd.DataFrame:
    """Menyusun DataFrame 1 baris dengan 67 fitur persis seperti saat pelatihan Soal 2."""
    row = {col: 0.0 for col in feature_names}
    numeric_keys = [
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "SpecialDay",
    ]
    for k in numeric_keys:
        if k in row:
            row[k] = float(inputs[k])
    if "Weekend" in row:
        row["Weekend"] = 1.0 if inputs["Weekend"] else 0.0

    dummy_mappings = {
        f"Month_{inputs['Month']}": 1.0,
        f"VisitorType_{inputs['VisitorType']}": 1.0,
        f"OperatingSystems_{inputs['OperatingSystems']}": 1.0,
        f"Browser_{inputs['Browser']}": 1.0,
        f"Region_{inputs['Region']}": 1.0,
        f"TrafficType_{inputs['TrafficType']}": 1.0,
    }
    for dummy_col, val in dummy_mappings.items():
        if dummy_col in row:
            row[dummy_col] = val

    return pd.DataFrame([row], columns=feature_names)


def predict_cluster(inputs: Dict, scaler_clus, kmeans) -> Tuple[int, np.ndarray]:
    """Menerapkan log1p pada 6 fitur halaman/durasi lalu StandardScaler dan KMeans (Soal 3)."""
    df_in = pd.DataFrame([{k: float(inputs[k]) for k in CLUSTERING_VARS}], columns=CLUSTERING_VARS)
    df_log = df_in.copy()
    df_log[LOG_COLS] = np.log1p(df_in[LOG_COLS])
    x_scaled = scaler_clus.transform(df_log)
    cluster_id = int(kmeans.predict(x_scaled)[0])
    return cluster_id, x_scaled[0]


def build_tabular_batch(df_raw: pd.DataFrame, feature_names: np.ndarray) -> pd.DataFrame:
    """Menyusun matriks fitur 67 kolom secara batch untuk banyak baris CSV sekaligus."""
    rows = [build_tabular_vector(row.to_dict(), feature_names).iloc[0] for _, row in df_raw.iterrows()]
    return pd.DataFrame(rows, columns=feature_names)


def predict_cluster_batch(df_raw: pd.DataFrame, scaler_clus, kmeans) -> np.ndarray:
    """Memprediksi segmen klaster untuk seluruh baris DataFrame batch."""
    df_in = df_raw[CLUSTERING_VARS].astype(float).copy()
    df_in[LOG_COLS] = np.log1p(df_in[LOG_COLS].clip(lower=0.0))
    x_scaled = scaler_clus.transform(df_in)
    return kmeans.predict(x_scaled)


def classify_bundling_strategy(lift: float, conf: float) -> str:
    """Memberikan label rekomendasi strategi promo berdasarkan Lift dan Confidence."""
    if lift >= 10.0 and conf >= 0.60:
        return "🔥 Paket Bundling Utama (Diskon Paket)"
    if lift >= 3.0 and conf >= 0.40:
        return "✨ Cross-Sell Halaman Produk"
    return "💡 Pelengkap / Checkout Upsell"


def remove_background_to_white(img: Image.Image) -> Tuple[Image.Image, str]:
    """Menghapus latar belakang menjadi putih polos agar menyerupai foto katalog model."""
    if REMBG_AVAILABLE:
        rgba = rembg_remove(img.convert("RGBA"))
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
        return composited, "rembg (AI Segmentation)"

    if not CV2_AVAILABLE:
        return img.convert("RGB"), "Asli (OpenCV/rembg tidak tersedia)"

    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    max_side = 320
    scale = min(max_side / max(h, w), 1.0)
    work_w, work_h = max(16, int(w * scale)), max(16, int(h * scale))
    work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)

    mask = np.full((work_h, work_w), cv2.GC_PR_BGD, dtype=np.uint8)
    bh, bw = max(1, int(work_h * 0.04)), max(1, int(work_w * 0.04))
    mask[:bh, :] = cv2.GC_BGD
    mask[-bh:, :] = cv2.GC_BGD
    mask[:, :bw] = cv2.GC_BGD
    mask[:, -bw:] = cv2.GC_BGD

    ch0, ch1 = int(work_h * 0.20), int(work_h * 0.80)
    cw0, cw1 = int(work_w * 0.20), int(work_w * 0.80)
    mask[ch0:ch1, cw0:cw1] = cv2.GC_PR_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(work_rgb, mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return img.convert("RGB"), "Asli (fallback)"

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg_ratio = float(fg_mask.mean())
    if fg_ratio < 0.05 or fg_ratio > 0.95:
        return img.convert("RGB"), "Asli (latar belakang sudah dominan/penuh)"

    fg_mask_full = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_mask_full = cv2.GaussianBlur(fg_mask_full, (5, 5), 0)[..., np.newaxis]
    out = rgb.astype(np.float32) * fg_mask_full + 255.0 * (1.0 - fg_mask_full)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), "OpenCV GrabCut"


def pad_to_aspect_white(img: Image.Image, target_w: int, target_h: int, margin: float = 0.06) -> Image.Image:
    """Menempatkan gambar pada kanvas putih berasio target (3:4) agar produk tidak gepeng saat di-resize."""
    src = img.convert("RGB")
    sw, sh = src.size
    target_ratio = target_w / target_h
    src_ratio = sw / sh

    if src_ratio > target_ratio:
        canvas_w = int(round(sw * (1 + 2 * margin)))
        canvas_h = int(round(canvas_w / target_ratio))
    else:
        canvas_h = int(round(sh * (1 + 2 * margin)))
        canvas_w = int(round(canvas_h * target_ratio))

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    offset_x = (canvas_w - sw) // 2
    offset_y = (canvas_h - sh) // 2
    canvas.paste(src, (offset_x, offset_y))
    return canvas


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.title("🛍️ Sistem Cerdas E-Commerce")
    st.caption("Project UAS AIC01 Machine Learning — Kelompok 1")

    PAGES = [
        "📊 Prediksi Pembelian & Segmen (Soal 2 & 3)",
        "🛒 Rekomendasi Bundling Produk (Soal 4)",
        "👕 Pengenalan Gambar Fashion (Soal 5)",
    ]
    selected_page = st.radio("Navigasi Modul", PAGES, index=0)

    st.divider()
    st.markdown(
        """
        Empat kemampuan utama sistem:
        1. **Klasifikasi (`MLP`)** — prediksi potensi `Revenue`.
        2. **Segmentasi (`K-Means`)** — 3 profil pengunjung.
        3. **Bundling (`FP-Growth`)** — rekomendasi pasangan produk.
        4. **Gambar (`CNN`)** — klasifikasi 10 kategori fashion.
        """
    )
    st.divider()
    st.subheader("Status Artefak Model")
    expected_files = [
        "mlp_classifier_best.joblib",
        "scaler_tabular.joblib",
        "kmeans_model_best.joblib",
        "scaler_clustering.joblib",
        "rules_bundling.csv",
        "cnn_fashion.keras",
        "label_kelas.json",
    ]
    for fname in expected_files:
        exists = os.path.exists(os.path.join(MODELS_DIR, fname))
        icon = "✅" if exists else "❌"
        st.text(f"{icon} {fname}")
    if not TF_AVAILABLE:
        st.warning("TensorFlow belum terpasang di environment ini. Halaman CNN akan aktif setelah `pip install tensorflow`.")


# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("🛍️ Sistem Cerdas Analitik & Rekomendasi E-Commerce")
st.markdown(
    "Pilih modul pada menu **Navigasi Modul** di sidebar kiri untuk memprediksi potensi pembelian & segmen sesi, "
    "menemukan rekomendasi *bundling* produk, atau mengenali kategori produk dari gambar."
)


# ==============================================================================
# HALAMAN 1: KLASIFIKASI PEMBELIAN (SOAL 2) & SEGMENTASI KLASTER (SOAL 3)
# ==============================================================================
if selected_page == PAGES[0]:
    st.subheader("Prediksi Pembelian & Segmentasi Sesi E-Commerce (Soal 2 & 3)")
    st.write(
        "Analisis potensi pembelian (**MLP Classifier**) sekaligus pengelompokan segmen pengunjung (**K-Means K=3**), "
        "baik untuk satu sesi maupun banyak sesi sekaligus via CSV."
    )

    with st.expander("⚙️ Pengaturan Threshold Keputusan (Simulasi Biaya Kesalahan Negatif Palsu)", expanded=False):
        decision_threshold = st.slider(
            "Batas Probabilitas untuk Diprediksi 'Berpotensi Membeli':",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            format="%.2f",
        )
        st.caption(
            "Sesuai Soal 2, **Negatif Palsu** (calon pembeli lolos) lebih mahal daripada Positif Palsu. "
            "Menurunkan threshold di bawah 0.50 membuat model lebih sensitif menjaring calon pembeli potensial."
        )

    mode_tab1, mode_tab2 = st.tabs(["🧍 Simulasi Sesi Tunggal", "📂 Prediksi Massal (Upload CSV)"])

    with mode_tab1:
        with st.expander("ℹ️ Panduan Singkat Parameter Input (Soal 2 & 3)", expanded=False):
            st.markdown(
                """
                - **Aktivitas Halaman (`Administrative`, `Informational`, `ProductRelated` & durasinya):** Mengukur seberapa aktif pengunjung menelusuri akun, info toko, dan katalog produk.
                - **Rasio Keluar (`BounceRates`, `ExitRates`):** Nilai tinggi menandakan pengunjung cepat meninggalkan situs tanpa interaksi mendalam.
                - **Konteks & Perangkat (`SpecialDay`, `Weekend`, `Month`, `VisitorType`, kode OS/Browser/Region/Traffic):** Dipakai oleh model **MLP (Soal 2)**, sedangkan **K-Means (Soal 3)** hanya memakai 8 variabel numerik aktivitas & rasio keluar.
                - *Tip:* Arahkan kursor ke ikon **`?`** di sebelah tiap label untuk melihat arti spesifiknya.
                """
            )

        preset_choice = st.selectbox(
            "Pilih Skenario Preset (opsional untuk demo cepat):",
            options=list(PRESET_SCENARIOS.keys()),
            index=1,
        )
        preset = PRESET_SCENARIOS[preset_choice] or PRESET_SCENARIOS["Skenario 3: Penjelajah Reguler (Window Shopper)"]

        with st.form("form_sesi_pelanggan"):
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                st.markdown("##### 1. Aktivitas Halaman")
                admin_pages = st.number_input("Administrative (halaman)", min_value=0, max_value=100, value=int(preset["Administrative"]), step=1, help="Jumlah halaman akun, profil, atau pelacakan pesanan yang dibuka.")
                admin_dur = st.number_input("Administrative Duration (detik)", min_value=0.0, max_value=10000.0, value=float(preset["Administrative_Duration"]), step=10.0, help="Total waktu (detik) di halaman administratif.")
                info_pages = st.number_input("Informational (halaman)", min_value=0, max_value=100, value=int(preset["Informational"]), step=1, help="Jumlah halaman informasi toko, kontak, atau ketentuan layanan yang dibuka.")
                info_dur = st.number_input("Informational Duration (detik)", min_value=0.0, max_value=10000.0, value=float(preset["Informational_Duration"]), step=10.0, help="Total waktu (detik) di halaman informasional.")
                prod_pages = st.number_input("ProductRelated (halaman)", min_value=0, max_value=1000, value=int(preset["ProductRelated"]), step=1, help="Jumlah halaman produk yang dilihat. Makin tinggi biasanya makin besar niat beli.")
                prod_dur = st.number_input("ProductRelated Duration (detik)", min_value=0.0, max_value=70000.0, value=float(preset["ProductRelated_Duration"]), step=30.0, help="Total waktu (detik) menelusuri halaman produk.")

            with col_b:
                st.markdown("##### 2. Rasio Kunjungan & Hari Khusus")
                bounce_rate = st.slider("BounceRates (0.0 – 1.0)", min_value=0.0, max_value=0.25, value=float(preset["BounceRates"]), step=0.005, format="%.3f", help="Persentase pengunjung yang masuk lalu langsung keluar tanpa klik apa pun.")
                exit_rate = st.slider("ExitRates (0.0 – 1.0)", min_value=0.0, max_value=0.25, value=float(preset["ExitRates"]), step=0.005, format="%.3f", help="Seberapa sering halaman yang dikunjungi menjadi halaman terakhir sebelum keluar.")
                special_day = st.slider("SpecialDay (kedekatan hari libur)", min_value=0.0, max_value=1.0, value=float(preset["SpecialDay"]), step=0.2, format="%.1f", help="Kedekatan tanggal kunjungan dengan hari spesial/libur (0 = hari biasa, 1 = tepat hari spesial).")
                weekend = st.checkbox("Kunjungan Akhir Pekan (Weekend)", value=bool(preset["Weekend"]), help="Centang jika kunjungan terjadi pada Sabtu/Minggu.")
                month = st.selectbox("Bulan (Month)", MONTH_OPTIONS, index=MONTH_OPTIONS.index(preset["Month"]), help="Bulan terjadinya sesi kunjungan.")

            with col_c:
                st.markdown("##### 3. Profil & Perangkat Pengunjung")
                visitor_type = st.selectbox("Tipe Pengunjung (VisitorType)", VISITOR_OPTIONS, index=VISITOR_OPTIONS.index(preset["VisitorType"]), help="Pengunjung lama (Returning_Visitor), baru (New_Visitor), atau lainnya.")
                os_code = st.selectbox("Kode OS (OperatingSystems)", OS_OPTIONS, index=OS_OPTIONS.index(preset["OperatingSystems"]), help="Kode sistem operasi perangkat pengunjung (1–8).")
                browser_code = st.selectbox("Kode Browser", BROWSER_OPTIONS, index=BROWSER_OPTIONS.index(preset["Browser"]), help="Kode browser yang digunakan pengunjung (1–13).")
                region_code = st.selectbox("Kode Wilayah (Region)", REGION_OPTIONS, index=REGION_OPTIONS.index(preset["Region"]), help="Kode wilayah geografis asal pengunjung (1–9).")
                traffic_code = st.selectbox("Sumber Trafik (TrafficType)", TRAFFIC_OPTIONS, index=TRAFFIC_OPTIONS.index(preset["TrafficType"]), help="Kode saluran asal kunjungan, misalnya iklan, pencarian, atau langsung (1–20).")

            submitted = st.form_submit_button("🔍 Analisis & Prediksi Sesi", type="primary", use_container_width=True)

        user_inputs = {
            "Administrative": admin_pages,
            "Administrative_Duration": admin_dur,
            "Informational": info_pages,
            "Informational_Duration": info_dur,
            "ProductRelated": prod_pages,
            "ProductRelated_Duration": prod_dur,
            "BounceRates": bounce_rate,
            "ExitRates": exit_rate,
            "SpecialDay": special_day,
            "Weekend": weekend,
            "Month": month,
            "VisitorType": visitor_type,
            "OperatingSystems": os_code,
            "Browser": browser_code,
            "Region": region_code,
            "TrafficType": traffic_code,
        }

        validation_errors = validate_session_inputs(user_inputs)
        if validation_errors:
            for err in validation_errors:
                st.warning(f"⚠️ Input perlu diperbaiki: {err}")
        elif submitted or preset_choice != "Input Kustom":
            try:
                scaler_tab, mlp_clf = load_tabular_models()
                scaler_clus, kmeans = load_clustering_models()

                X_tab = build_tabular_vector(user_inputs, scaler_tab.feature_names_in_)
                X_tab_scaled = scaler_tab.transform(X_tab)
                pred_proba = float(mlp_clf.predict_proba(X_tab_scaled)[0][1])
                pred_class = 1 if pred_proba >= decision_threshold else 0

                cluster_id, x_clus_scaled = predict_cluster(user_inputs, scaler_clus, kmeans)
                prof = CLUSTER_PROFILES[cluster_id]

                st.divider()
                res_col1, res_col2 = st.columns(2)

                with res_col1:
                    st.markdown("#### 🎯 Prediksi Pembelian (Soal 2 — MLP Classifier)")
                    if pred_class == 1:
                        st.success(f"**HASIL: BERPOTENSI MEMBELI (Prob ≥ {decision_threshold:.2f})**")
                    else:
                        st.info(f"**HASIL: TIDAK MEMBELI (Prob < {decision_threshold:.2f})**")

                    st.metric("Probabilitas Transaksi (Revenue = True)", f"{pred_proba * 100:.1f}%")
                    st.progress(min(max(pred_proba, 0.0), 1.0))

                    if pred_class == 1:
                        st.markdown(
                            "**Tindakan Marketing:** Pengunjung diprediksi akan bertransaksi. "
                            "Segera fasilitasi dengan layanan *live chat*, rekomendasi *cross-sell*, atau "
                            "insentif *free shipping* agar tidak batal di tahap akhir."
                        )
                    elif pred_proba >= 0.30:
                        st.markdown(
                            "**Catatan Biaya Kesalahan (Negatif Palsu):** Meski di bawah threshold aktif, "
                            "probabilitas cukup tinggi (≥ 30%). Pertimbangkan pemberian voucher ringan atau *retargeting* "
                            "agar calon pembeli potensial tidak lolos."
                        )
                    else:
                        st.markdown(
                            "**Tindakan Marketing:** Peluang transaksi saat ini masih rendah. "
                            "Hindari promo agresif yang mahal; cukup tampilkan katalog populer atau *newsletter*."
                        )

                with res_col2:
                    st.markdown("#### 👥 Segmentasi Pengunjung (Soal 3 — K-Means K=3)")
                    st.markdown(f"##### {prof['nama']}")
                    st.metric("Tingkat Konversi Historis Segmen", prof["konversi"])
                    st.write(f"**Karakteristik:** {prof['ringkasan']}")
                    st.write(f"**Rekomendasi Aksi Bisnis:** {prof['aksi']}")

                st.markdown("##### Perbandingan Profil Sesi Ini vs Rata-rata 3 Klaster (Skala Standardisasi)")
                comp_df = pd.DataFrame(
                    {
                        "Variabel": CLUSTERING_VARS,
                        "Sesi Input": x_clus_scaled,
                        "Klaster 0 (Window Shoppers)": kmeans.cluster_centers_[0],
                        "Klaster 1 (The Shoppers)": kmeans.cluster_centers_[1],
                        "Klaster 2 (The Bouncers)": kmeans.cluster_centers_[2],
                    }
                )
                comp_melt = comp_df.melt(id_vars="Variabel", var_name="Profil", value_name="Nilai Z-Score")
                fig_clus = px.bar(
                    comp_melt,
                    x="Variabel",
                    y="Nilai Z-Score",
                    color="Profil",
                    barmode="group",
                    height=380,
                )
                fig_clus.update_layout(xaxis_tickangle=-25, margin=dict(t=20, b=40))
                st.plotly_chart(fig_clus, use_container_width=True)

            except Exception as exc:
                st.error(f"Terjadi kesalahan saat memproses prediksi: {exc}")

    with mode_tab2:
        st.write(
            "Unggah berkas `.csv` berisi banyak sesi pengunjung sekaligus untuk mendapatkan prediksi pembelian, "
            "segmen klaster, ringkasan grafik, serta ekspor hasil ke CSV."
        )

        sample_rows = [
            PRESET_SCENARIOS["Skenario 1: Pengunjung Aktif (Potensi Beli Tinggi)"],
            PRESET_SCENARIOS["Skenario 2: Pengunjung Sekilas (High Bounce)"],
            PRESET_SCENARIOS["Skenario 3: Penjelajah Reguler (Window Shopper)"],
        ]
        sample_df = pd.DataFrame(sample_rows)
        st.download_button(
            "📥 Unduh Contoh Template CSV (3 Sesi)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="template_sesi_ecommerce.csv",
            mime="text/csv",
        )

        csv_file = st.file_uploader("Unggah File CSV Sesi Pengunjung:", type=["csv"], key="batch_csv")
        if csv_file is not None:
            try:
                df_batch = pd.read_csv(csv_file)
                required_cols = CLUSTERING_VARS
                missing = [c for c in required_cols if c not in df_batch.columns]
                if missing:
                    st.error(f"⚠️ Kolom wajib tidak ditemukan pada CSV: {', '.join(missing)}")
                elif df_batch.empty:
                    st.warning("⚠️ File CSV kosong.")
                else:
                    defaults = {
                        "SpecialDay": 0.0,
                        "Weekend": False,
                        "Month": "Nov",
                        "VisitorType": "Returning_Visitor",
                        "OperatingSystems": 2,
                        "Browser": 2,
                        "Region": 1,
                        "TrafficType": 2,
                    }
                    for col_name, def_val in defaults.items():
                        if col_name not in df_batch.columns:
                            df_batch[col_name] = def_val

                    scaler_tab, mlp_clf = load_tabular_models()
                    scaler_clus, kmeans = load_clustering_models()

                    X_batch_tab = build_tabular_batch(df_batch, scaler_tab.feature_names_in_)
                    probs = mlp_clf.predict_proba(scaler_tab.transform(X_batch_tab))[:, 1]
                    preds = (probs >= decision_threshold).astype(int)
                    clusters = predict_cluster_batch(df_batch, scaler_clus, kmeans)

                    out_df = df_batch.copy()
                    out_df["Probabilitas_Beli"] = np.round(probs, 4)
                    out_df["Prediksi_Membeli"] = np.where(preds == 1, "Ya (Berpotensi Beli)", "Tidak")
                    out_df["Klaster"] = clusters
                    out_df["Nama_Segmen"] = [CLUSTER_PROFILES[int(c)]["nama"] for c in clusters]
                    out_df["Saran_Aksi"] = [CLUSTER_PROFILES[int(c)]["aksi"] for c in clusters]

                    n_total = len(out_df)
                    n_buy = int((preds == 1).sum())
                    top_seg = out_df["Nama_Segmen"].value_counts().idxmax()

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Total Sesi", f"{n_total:,}")
                    k2.metric("Diprediksi Membeli", f"{n_buy:,} ({n_buy / n_total * 100:.1f}%)")
                    k3.metric("Rata-rata Probabilitas", f"{probs.mean() * 100:.1f}%")
                    k4.metric("Segmen Dominan", top_seg.split("—")[0].strip())

                    c1, c2 = st.columns(2)
                    with c1:
                        seg_counts = out_df["Nama_Segmen"].value_counts().reset_index()
                        seg_counts.columns = ["Segmen", "Jumlah"]
                        fig_seg = px.pie(seg_counts, names="Segmen", values="Jumlah", title="Distribusi Segmen Sesi", hole=0.4)
                        st.plotly_chart(fig_seg, use_container_width=True)
                    with c2:
                        buy_counts = out_df["Prediksi_Membeli"].value_counts().reset_index()
                        buy_counts.columns = ["Status", "Jumlah"]
                        fig_buy = px.bar(buy_counts, x="Status", y="Jumlah", color="Status", title=f"Hasil Klasifikasi (Threshold {decision_threshold:.2f})")
                        st.plotly_chart(fig_buy, use_container_width=True)

                    st.dataframe(out_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "📥 Download Hasil Prediksi & Segmen (CSV)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_segmen.csv",
                        mime="text/csv",
                        type="primary",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses CSV: {exc}")


# ==============================================================================
# HALAMAN 2: REKOMENDASI BUNDLING PRODUK (SOAL 4)
# ==============================================================================
elif selected_page == PAGES[1]:
    st.subheader("Rekomendasi Bundling Produk (Association Rules — Soal 4)")
    st.write(
        "Cari berdasarkan **item produk** atau **kata kunci bebas** untuk menemukan rekomendasi pasangan produk "
        "(*bundling*) terbaik beserta angka **Support**, **Confidence**, **Lift**, dan **strategi promo**."
    )

    with st.expander("ℹ️ Panduan Singkat Membaca Support, Confidence, dan Lift", expanded=False):
        st.markdown(
            """
            - **Support**: Seberapa sering kombinasi item tersebut muncul bersamaan di seluruh transaksi.
            - **Confidence**: Peluang pelanggan membeli item rekomendasi (`Consequent`) jika mereka sudah membeli item awal (`Antecedent`).
            - **Lift**: Seberapa kuat keterkaitan kedua item dibanding kebetulan semata. Nilai **Lift > 1** menandakan asosiasi positif yang layak dijadikan paket *bundling*.
            """
        )

    try:
        df_rules = load_bundling_rules()
        all_items = sorted(
            {
                item.strip()
                for row in df_rules["antecedents_txt"].dropna()
                for item in str(row).split(" + ")
            }
        )

        scol1, scol2 = st.columns([2, 1])
        with scol1:
            selected_items = st.multiselect(
                "Pilih Item Produk Spesifik (Antecedent):",
                options=all_items,
                default=["POPPY'S PLAYHOUSE BEDROOM"] if "POPPY'S PLAYHOUSE BEDROOM" in all_items else all_items[:1],
                placeholder="Ketik nama produk...",
            )
        with scol2:
            keyword_query = st.text_input(
                "Atau Cari Kata Kunci (opsional):",
                value="",
                placeholder="Contoh: MUG, CHRISTMAS, BAG",
            ).strip()

        fcol1, fcol2, fcol3, fcol4 = st.columns(4)
        with fcol1:
            search_scope = st.selectbox("Arah Pencarian Kata Kunci", ["Keduanya", "Antecedent saja", "Consequent saja"], help="Cari kata kunci di produk awal (Antecedent), produk rekomendasi (Consequent), atau keduanya.")
        with fcol2:
            min_lift = st.slider("Minimum Lift", min_value=1.0, max_value=45.0, value=1.5, step=0.5, help="Kekuatan hubungan produk dibanding kebetulan (Lift > 1 = berkaitan positif).")
        with fcol3:
            min_conf = st.slider("Minimum Confidence", min_value=0.2, max_value=0.9, value=0.3, step=0.05, help="Peluang pelanggan ikut membeli item rekomendasi setelah membeli item awal.")
        with fcol4:
            sort_by = st.selectbox("Urutkan Berdasarkan", ["lift", "confidence", "support"], help="Metrik utama untuk mengurutkan rekomendasi terbaik.")

        if not selected_items and not keyword_query:
            st.info("Silakan pilih minimal satu item produk atau masukkan kata kunci pencarian di atas.")
        else:
            mask = (df_rules["lift"] >= min_lift) & (df_rules["confidence"] >= min_conf)

            if selected_items:
                sel_set = set(selected_items)

                def matches_selected(ant_txt: str) -> bool:
                    parts = {p.strip() for p in str(ant_txt).split(" + ")}
                    return bool(parts & sel_set)

                mask = mask & df_rules["antecedents_txt"].apply(matches_selected)

            if keyword_query:
                q_low = keyword_query.lower()
                in_ant = df_rules["antecedents_txt"].astype(str).str.lower().str.contains(q_low, regex=False)
                in_con = df_rules["consequents_txt"].astype(str).str.lower().str.contains(q_low, regex=False)
                if search_scope == "Antecedent saja":
                    mask = mask & in_ant
                elif search_scope == "Consequent saja":
                    mask = mask & in_con
                else:
                    mask = mask & (in_ant | in_con)

            matched = df_rules[mask].sort_values(sort_by, ascending=False).reset_index(drop=True)

            if matched.empty:
                st.warning(
                    "Tidak ditemukan aturan bundling yang memenuhi filter saat ini. "
                    "Coba turunkan batas minimum Lift/Confidence atau ubah item/kata kunci."
                )
            else:
                matched["Strategi_Promo"] = [
                    classify_bundling_strategy(float(r["lift"]), float(r["confidence"]))
                    for _, r in matched.iterrows()
                ]
                st.success(f"Ditemukan **{len(matched)}** aturan bundling yang relevan. Menampilkan hingga 10 teratas:")

                top_n = matched.head(10).copy()
                best = top_n.iloc[0]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Rekomendasi Utama", str(best["consequents_txt"])[:32] + ("..." if len(str(best["consequents_txt"])) > 32 else ""))
                m2.metric("Lift", f"{best['lift']:.2f}x")
                m3.metric("Confidence", f"{best['confidence'] * 100:.1f}%")
                m4.metric("Support", f"{best['support'] * 100:.2f}%")
                st.info(f"**Rekomendasi Strategi Utama:** {best['Strategi_Promo']}")

                display_df = top_n.rename(
                    columns={
                        "antecedents_txt": "Jika Pelanggan Membeli (Antecedent)",
                        "consequents_txt": "Rekomendasikan (Consequent)",
                        "support": "Support",
                        "confidence": "Confidence",
                        "lift": "Lift",
                        "Strategi_Promo": "Strategi Promo",
                    }
                )
                st.dataframe(
                    display_df.style.format({"Support": "{:.4f}", "Confidence": "{:.2%}", "Lift": "{:.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    f"📥 Download Semua ({len(matched)}) Rekomendasi Bundling (CSV)",
                    data=matched.to_csv(index=False).encode("utf-8"),
                    file_name="rekomendasi_bundling_manajemen.csv",
                    mime="text/csv",
                )

                top_n["Aturan"] = top_n["antecedents_txt"] + " → " + top_n["consequents_txt"]
                fig_rules = px.bar(
                    top_n.iloc[::-1],
                    x=sort_by,
                    y="Aturan",
                    orientation="h",
                    color="confidence",
                    color_continuous_scale="Teal",
                    title=f"Top {len(top_n)} Aturan Bundling (diurutkan berdasarkan {sort_by.capitalize()})",
                    height=max(320, 42 * len(top_n)),
                )
                fig_rules.update_layout(margin=dict(l=10, r=20, t=40, b=20))
                st.plotly_chart(fig_rules, use_container_width=True)
    except Exception as exc:
        st.error(f"Gagal memuat aturan bundling: {exc}")


# ==============================================================================
# HALAMAN 3: PENGENALAN GAMBAR PRODUK FASHION (SOAL 5 - NILAI TAMBAH)
# ==============================================================================
elif selected_page == PAGES[2]:
    st.subheader("Klasifikasi Gambar Produk Fashion (CNN — Soal 5)")
    st.write(
        "Unggah gambar produk fashion (`.jpg`, `.jpeg`, `.png`) untuk diklasifikasikan otomatis oleh model "
        "**CNN (2 blok konvolusi & pooling)** ke dalam 10 kategori produk."
    )

    try:
        cnn_model, meta = load_cnn_model()
        class_names = meta["class_names"]
        img_h = int(meta["img_height"])
        img_w = int(meta["img_width"])

        st.caption(
            f"Kelas yang dikenali ({len(class_names)} kelas): " + ", ".join(f"`{c}`" for c in class_names)
        )

        if not TF_AVAILABLE:
            st.warning(
                "Model CNN (`models/cnn_fashion.keras`) membutuhkan **TensorFlow**, yang belum terpasang "
                "di environment Python saat ini.\n\n"
                "Jalankan `pip install -r requirements.txt` (atau `pip install tensorflow`) lalu muat ulang aplikasi "
                "untuk mengaktifkan fitur pengenalan gambar."
            )
            if TF_IMPORT_ERROR:
                st.caption(f"Detail teknis: `{TF_IMPORT_ERROR}`")
        else:
            opt_col1, opt_col2 = st.columns(2)
            with opt_col1:
                auto_white_bg = st.checkbox(
                    "Otomatis ubah latar belakang ke putih",
                    value=True,
                    help="Memisahkan objek produk di tengah dan mengganti latar belakang menjadi putih polos seperti foto katalog.",
                )
            with opt_col2:
                keep_aspect = st.checkbox(
                    "Jaga rasio 3:4 dengan padding putih",
                    value=True,
                    help="Menambahkan bingkai putih agar produk tidak gepeng saat di-resize ke 48x64 piksel.",
                )

            bg_engine = "rembg (AI)" if REMBG_AVAILABLE else ("OpenCV GrabCut" if CV2_AVAILABLE else "Tidak tersedia")
            st.caption(f"Mesin penghapus latar aktif: **{bg_engine}**" + ("" if REMBG_AVAILABLE else " *(opsional: `pip install rembg` untuk hasil lebih rapi pada latar sangat ramai)*"))

            uploaded_file = st.file_uploader(
                "Pilih gambar produk fashion:",
                type=["jpg", "jpeg", "png"],
            )

            if uploaded_file is not None:
                try:
                    img = Image.open(uploaded_file).convert("RGB")
                except (UnidentifiedImageError, OSError):
                    st.error("⚠️ Berkas yang diunggah bukan gambar yang valid atau berkas rusak. Silakan unggah ulang file JPG/PNG.")
                    img = None

                if img is not None:
                    proc_img = img
                    engine_used = "Tidak diubah"
                    if auto_white_bg:
                        proc_img, engine_used = remove_background_to_white(proc_img)
                    if keep_aspect:
                        proc_img = pad_to_aspect_white(proc_img, img_w, img_h)

                    img_resized = proc_img.resize((img_w, img_h), Image.BILINEAR)
                    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
                    batch = np.expand_dims(arr, axis=0)

                    probs = cnn_model.predict(batch, verbose=0)[0]
                    top_idx = int(np.argmax(probs))
                    top_label = class_names[top_idx]
                    top_conf = float(probs[top_idx])

                    gcol1, gcol2 = st.columns([1, 1.5])
                    with gcol1:
                        st.image(img, caption="Gambar Asli", use_container_width=True)
                        if auto_white_bg or keep_aspect:
                            st.image(
                                proc_img,
                                caption=f"Hasil Penyesuaian Katalog ({engine_used})",
                                use_container_width=True,
                            )
                    with gcol2:
                        st.success(f"**Prediksi Kategori: {top_label}**")
                        st.metric("Tingkat Keyakinan Model", f"{top_conf * 100:.1f}%")

                        if top_conf < 0.60:
                            st.warning(
                                "⚠️ Tingkat keyakinan model di bawah 60%. Pastikan foto produk jelas, "
                                "tidak terlalu gelap/terpotong, dan termasuk dalam 10 kategori yang didukung."
                            )
                        if top_label == "Tshirts":
                            st.info(
                                "ℹ️ Catatan evaluasi model: kategori `Tshirts` memiliki recall 0,750 karena "
                                "kemiripan visual dengan `Shirts` dan `Tops`."
                            )

                        prob_df = pd.DataFrame(
                            {"Kategori": class_names, "Probabilitas": probs}
                        ).sort_values("Probabilitas", ascending=True)
                        fig_cnn = px.bar(
                            prob_df,
                            x="Probabilitas",
                            y="Kategori",
                            orientation="h",
                            title="Distribusi Probabilitas per Kategori",
                            height=360,
                        )
                        fig_cnn.update_layout(xaxis_tickformat=".0%", margin=dict(t=40, b=20))
                        st.plotly_chart(fig_cnn, use_container_width=True)

    except Exception as exc:
        st.error(f"Gagal memuat atau menjalankan model CNN: {exc}")
