# Sistem Cerdas E-Commerce — Aplikasi Demo UAS Machine Learning (Kelompok 1)

Aplikasi interaktif berbasis **Streamlit** yang mengintegrasikan hasil pemodelan dari keempat modul pada notebook `AIC01_UAS_Kelompok1.ipynb`:

1. **Prediksi Pembelian (Soal 2 — MLP Classifier)**: Memprediksi apakah sesi kunjungan berakhir dengan pembelian (`Revenue`) beserta probabilitas dan rekomendasi tindakan marketing.
2. **Segmentasi Sesi Pengunjung (Soal 3 — K-Means, K=4)**: Mengelompokkan sesi ke dalam segmen *The Window Shoppers*, *The Shoppers*, atau *The Bouncers* beserta profil dan aksi bisnisnya.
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

## Cara Mengunduh dari GitHub (Download ZIP)

1. Buka halaman repositori GitHub proyek ini.
2. Klik tombol hijau **`<> Code`** di kanan atas daftar file, lalu pilih **`Download ZIP`**.
3. Setelah file `E-Commerce-Analytic-ML-main.zip` selesai diunduh, klik kanan file tersebut dan pilih **`Extract All...`** (Windows) atau ekstrak ke folder pilihan Anda.
4. **Penting (perhatikan folder ganda saat ekstrak di Windows):**
   Saat mengekstrak ZIP dari GitHub, Windows biasanya membuat dua lapis folder bernama `E-Commerce-Analytic-ML-main\E-Commerce-Analytic-ML-main\`.
   Pastikan Anda **masuk ke folder bagian dalam** yang langsung berisi file `app.py`, `requirements.txt`, dan folder `models/` sebelum membuka terminal atau VS Code.

## Cara Menjalankan Aplikasi

1. Pastikan **Python 3.10+** sudah terpasang (saat instalasi Python di Windows, centang opsi *Add Python to PATH*).
2. Buka terminal (PowerShell / CMD / Terminal) **di dalam folder proyek** yang berisi `app.py` (misalnya via klik kanan di folder → *Open in Terminal*, atau `cd` ke folder tersebut).
   - *Contoh jika hasil ekstrak berada di folder Downloads (sesuaikan jika lokasi berbeda):*
     ```bash
     cd Downloads\E-Commerce-Analytic-ML-main\E-Commerce-Analytic-ML-main
     ```
3. Buat dan aktifkan virtual environment (`.venv`) di folder proyek (disarankan agar versi library konsisten di berbagai device):
   ```bash
   python -m venv .venv
   ```
   - **Windows (PowerShell/CMD):**
     ```bash
     .venv\Scripts\activate
     ```
     *(Jika PowerShell menolak menjalankan script aktivasi, jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` terlebih dahulu, lalu ulangi `.venv\Scripts\activate`.)*
   - **Mac / Linux:**
     ```bash
     source .venv/bin/activate
     ```
4. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
5. Jalankan aplikasi Streamlit dari folder proyek:
   ```bash
   streamlit run app.py
   ```
6. Buka tautan lokal yang muncul di terminal (biasanya `http://localhost:8501`) di browser.

> **Catatan untuk Notebook di VS Code:** Jika ingin menjalankan `AIC01_UAS_Kelompok1.ipynb` di VS Code pada device lain, buka folder proyek via **File → Open Folder...**, aktifkan `.venv`, instal juga `ipykernel`, `mlxtend`, `kagglehub`, `openpyxl`, dan `seaborn`, lalu pilih kernel `.venv` di pojok kanan atas notebook.
