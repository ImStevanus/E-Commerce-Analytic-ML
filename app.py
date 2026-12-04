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
    st.markdown(
        """
        Aplikasi demo ini mengintegrasikan empat modul machine learning:
        1. **Klasifikasi Pembelian (`MLP`)** — memprediksi potensi `Revenue`.
        2. **Segmentasi Sesi (`K-Means`)** — mengelompokkan profil pengunjung (`K=3`).
        3. **Rekomendasi Bundling (`Association Rules`)** — pasangan produk bernilai lift tinggi.
        4. **Pengenalan Gambar (`CNN`)** — klasifikasi 10 kategori produk fashion.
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
        st.warning("TensorFlow belum terpasang di environment ini. Tab CNN akan aktif setelah `pip install tensorflow`.")


# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("🛍️ Sistem Cerdas Analitik & Rekomendasi E-Commerce")
st.markdown(
    "Gunakan tab di bawah ini untuk memprediksi potensi pembelian & segmen sesi pengunjung, "
    "menemukan rekomendasi *bundling* produk, serta mengenali kategori produk dari gambar."
)

tab1, tab2, tab3 = st.tabs(
    [
        "📊 Prediksi Pembelian & Segmen Sesi (Soal 2 & 3)",
        "🛒 Rekomendasi Bundling Produk (Soal 4)",
        "👕 Pengenalan Gambar Fashion (Soal 5)",
    ]
)


# ==============================================================================
# TAB 1: KLASIFIKASI PEMBELIAN (SOAL 2) & SEGMENTASI KLASTER (SOAL 3)
# ==============================================================================
with tab1:
    st.subheader("Simulasi Sesi Pengunjung E-Commerce")
    st.write(
        "Isi karakteristik aktivitas pengunjung di bawah ini atau pilih skenario preset untuk melihat "
        "prediksi **potensi pembelian (MLP)** sekaligus **segmen pelanggan (K-Means)**."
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
            admin_pages = st.number_input("Administrative (halaman)", min_value=0, max_value=100, value=int(preset["Administrative"]), step=1)
            admin_dur = st.number_input("Administrative Duration (detik)", min_value=0.0, max_value=10000.0, value=float(preset["Administrative_Duration"]), step=10.0)
            info_pages = st.number_input("Informational (halaman)", min_value=0, max_value=100, value=int(preset["Informational"]), step=1)
            info_dur = st.number_input("Informational Duration (detik)", min_value=0.0, max_value=10000.0, value=float(preset["Informational_Duration"]), step=10.0)
            prod_pages = st.number_input("ProductRelated (halaman)", min_value=0, max_value=1000, value=int(preset["ProductRelated"]), step=1)
            prod_dur = st.number_input("ProductRelated Duration (detik)", min_value=0.0, max_value=70000.0, value=float(preset["ProductRelated_Duration"]), step=30.0)

        with col_b:
            st.markdown("##### 2. Rasio Kunjungan & Hari Khusus")
            bounce_rate = st.slider("BounceRates (0.0 – 1.0)", min_value=0.0, max_value=0.25, value=float(preset["BounceRates"]), step=0.005, format="%.3f")
            exit_rate = st.slider("ExitRates (0.0 – 1.0)", min_value=0.0, max_value=0.25, value=float(preset["ExitRates"]), step=0.005, format="%.3f")
            special_day = st.slider("SpecialDay (kedekatan hari libur)", min_value=0.0, max_value=1.0, value=float(preset["SpecialDay"]), step=0.2, format="%.1f")
            weekend = st.checkbox("Kunjungan Akhir Pekan (Weekend)", value=bool(preset["Weekend"]))
            month = st.selectbox("Bulan (Month)", MONTH_OPTIONS, index=MONTH_OPTIONS.index(preset["Month"]))

        with col_c:
            st.markdown("##### 3. Profil & Perangkat Pengunjung")
            visitor_type = st.selectbox("Tipe Pengunjung (VisitorType)", VISITOR_OPTIONS, index=VISITOR_OPTIONS.index(preset["VisitorType"]))
            os_code = st.selectbox("Kode OS (OperatingSystems)", OS_OPTIONS, index=OS_OPTIONS.index(preset["OperatingSystems"]))
            browser_code = st.selectbox("Kode Browser", BROWSER_OPTIONS, index=BROWSER_OPTIONS.index(preset["Browser"]))
            region_code = st.selectbox("Kode Wilayah (Region)", REGION_OPTIONS, index=REGION_OPTIONS.index(preset["Region"]))
            traffic_code = st.selectbox("Sumber Trafik (TrafficType)", TRAFFIC_OPTIONS, index=TRAFFIC_OPTIONS.index(preset["TrafficType"]))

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
            pred_class = int(mlp_clf.predict(X_tab_scaled)[0])
            pred_proba = float(mlp_clf.predict_proba(X_tab_scaled)[0][1])

            cluster_id, x_clus_scaled = predict_cluster(user_inputs, scaler_clus, kmeans)
            prof = CLUSTER_PROFILES[cluster_id]

            st.divider()
            res_col1, res_col2 = st.columns(2)

            with res_col1:
                st.markdown("#### 🎯 Prediksi Pembelian (Soal 2 — MLP Classifier)")
                if pred_class == 1:
                    st.success(f"**HASIL: BERPOTENSI MEMBELI (Revenue = True)**")
                else:
                    st.info(f"**HASIL: TIDAK MEMBELI (Revenue = False)**")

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
                        "**Catatan Biaya Kesalahan (Negatif Palsu):** Meski belum terklasifikasi positif, "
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

            # Visualisasi posisi sesi terhadap 3 centroid klaster (nilai terstandardisasi)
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


# ==============================================================================
# TAB 2: REKOMENDASI BUNDLING PRODUK (SOAL 4)
# ==============================================================================
with tab2:
    st.subheader("Rekomendasi Bundling Produk (Association Rules — Soal 4)")
    st.write(
        "Pilih satu atau lebih item produk yang sedang dilihat/dibeli pelanggan untuk melihat rekomendasi "
        "pasangan produk (*bundling*) terbaik berdasarkan angka **Support**, **Confidence**, dan **Lift**."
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

        fcol1, fcol2, fcol3, fcol4 = st.columns([2.2, 1, 1, 1])
        with fcol1:
            selected_items = st.multiselect(
                "Pilih Item Produk (Antecedent):",
                options=all_items,
                default=["POPPY'S PLAYHOUSE BEDROOM"] if "POPPY'S PLAYHOUSE BEDROOM" in all_items else all_items[:1],
                placeholder="Ketik nama produk...",
            )
        with fcol2:
            min_lift = st.slider("Minimum Lift", min_value=1.0, max_value=45.0, value=1.5, step=0.5)
        with fcol3:
            min_conf = st.slider("Minimum Confidence", min_value=0.2, max_value=0.9, value=0.3, step=0.05)
        with fcol4:
            sort_by = st.selectbox("Urutkan Berdasarkan", ["lift", "confidence", "support"])

        if not selected_items:
            st.info("Silakan pilih minimal satu item produk pada kotak di atas untuk melihat rekomendasi bundling.")
        else:
            sel_set = set(selected_items)

            def matches_selected(ant_txt: str) -> bool:
                parts = {p.strip() for p in str(ant_txt).split(" + ")}
                return bool(parts & sel_set)

            mask = (
                df_rules["antecedents_txt"].apply(matches_selected)
                & (df_rules["lift"] >= min_lift)
                & (df_rules["confidence"] >= min_conf)
            )
            matched = df_rules[mask].sort_values(sort_by, ascending=False).reset_index(drop=True)

            if matched.empty:
                st.warning(
                    "Tidak ditemukan aturan bundling yang memenuhi filter minimum Lift/Confidence saat ini. "
                    "Coba turunkan batas minimum Lift atau Confidence, atau pilih item lain."
                )
            else:
                st.success(f"Ditemukan **{len(matched)}** aturan bundling yang relevan. Menampilkan hingga 10 teratas:")

                top_n = matched.head(10).copy()
                best = top_n.iloc[0]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Rekomendasi Utama", str(best["consequents_txt"])[:32] + ("..." if len(str(best["consequents_txt"])) > 32 else ""))
                m2.metric("Lift", f"{best['lift']:.2f}x")
                m3.metric("Confidence", f"{best['confidence'] * 100:.1f}%")
                m4.metric("Support", f"{best['support'] * 100:.2f}%")

                display_df = top_n.rename(
                    columns={
                        "antecedents_txt": "Jika Pelanggan Membeli (Antecedent)",
                        "consequents_txt": "Rekomendasikan (Consequent)",
                        "support": "Support",
                        "confidence": "Confidence",
                        "lift": "Lift",
                    }
                )
                st.dataframe(
                    display_df.style.format({"Support": "{:.4f}", "Confidence": "{:.2%}", "Lift": "{:.2f}"}),
                    use_container_width=True,
                    hide_index=True,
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

                with st.expander("ℹ️ Panduan Singkat Membaca Support, Confidence, dan Lift"):
                    st.markdown(
                        """
                        - **Support**: Seberapa sering kombinasi item tersebut muncul bersamaan di seluruh transaksi.
                        - **Confidence**: Peluang pelanggan membeli item rekomendasi (`Consequent`) jika mereka sudah membeli item awal (`Antecedent`).
                        - **Lift**: Seberapa kuat keterkaitan kedua item dibanding kebetulan semata. Nilai **Lift > 1** menandakan asosiasi positif yang layak dijadikan paket *bundling*.
                        """
                    )
    except Exception as exc:
        st.error(f"Gagal memuat aturan bundling: {exc}")


# ==============================================================================
# TAB 3: PENGENALAN GAMBAR PRODUK FASHION (SOAL 5 - NILAI TAMBAH)
# ==============================================================================
with tab3:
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
