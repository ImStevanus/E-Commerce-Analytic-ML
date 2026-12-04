# Sistem Cerdas E-Commerce — Aplikasi Demo UAS Machine Learning (Kelompok 1)

Aplikasi interaktif berbasis **Streamlit** yang mengintegrasikan hasil pemodelan dari keempat modul pada notebook `AIC01_UAS_Kelompok1.ipynb`:

1. **Prediksi Pembelian (Soal 2 — MLP Classifier)**: Memprediksi apakah sesi kunjungan berakhir dengan pembelian (`Revenue`) beserta probabilitas dan rekomendasi tindakan marketing.
2. **Segmentasi Sesi Pengunjung (Soal 3 — K-Means, K=3)**: Mengelompokkan sesi ke dalam segmen *The Window Shoppers*, *The Shoppers*, atau *The Bouncers* beserta profil dan aksi bisnisnya.
3. **Rekomendasi Bundling Produk (Soal 4 — Association Rules)**: Menampilkan rekomendasi pasangan produk berdasarkan item yang dipilih beserta nilai *Support*, *Confidence*, dan *Lift*.
4. **Pengenalan Gambar Produk Fashion (Soal 5 — CNN)**: Mengklasifikasikan gambar produk yang diunggah ke dalam 10 kategori fashion.

## Struktur Folder

- `app.py` — Kode utama aplikasi Streamlit
- `requirements.txt` — Daftar pustaka Python yang dibutuhkan
- `models/` — Artefak model & aturan hasil pelatihan notebook:
  - `mlp_classifier_best.joblib`
  - `scaler_tabular.joblib`
  - `kmeans_model_best.joblib`
  - `scaler_clustering.joblib`
  - `rules_bundling.csv`
  - `cnn_fashion.keras`
  - `label_kelas.json`

## Cara Menjalankan Aplikasi

1. Pastikan Python 3.10+ sudah terpasang.
2. Buat dan aktifkan virtual environment (`.venv`) di folder proyek (disarankan agar versi library konsisten di berbagai device):
   ```bash
   python -m venv .venv
   ```
   - **Windows (PowerShell/CMD):**
     ```bash
     .venv\Scripts\activate
     ```
   - **Mac / Linux:**
     ```bash
     source .venv/bin/activate
     ```
3. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi Streamlit dari folder proyek:
   ```bash
   streamlit run app.py
   ```
5. Buka tautan lokal yang muncul di terminal (biasanya `http://localhost:8501`) di browser.

> **Catatan untuk Notebook di VS Code:** Jika ingin menjalankan `AIC01_UAS_Kelompok1.ipynb` di VS Code pada device lain, buka folder proyek via **File → Open Folder...**, aktifkan `.venv`, instal juga `ipykernel`, `mlxtend`, `kagglehub`, `openpyxl`, dan `seaborn`, lalu pilih kernel `.venv` di pojok kanan atas notebook.
