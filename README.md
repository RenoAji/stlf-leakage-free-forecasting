# Short-Term Load Forecasting (STLF) — Leakage-Free & Non-Stationary Time Series Validation

## 📖 Ringkasan Proyek

Repositori ini mengimplementasikan **peramalan beban listrik jangka pendek (Short-Term Load Forecasting / STLF)** tingkat rumah tangga dengan pendekatan **bebas kebocoran data (leakage-free)** dan **validasi deret waktu non-stasioner**.

Tujuan utama:
1. **Audit Data** — Memverifikasi kualitas dataset *Individual Household Electric Power Consumption* (UCI/Kaggle).
2. **Pencegahan Data Leakage** — Menerapkan protokol ketat: pembagian kronologis (80/20) **sebelum** imputasi, *resampling*, dan rekayasa fitur.
3. **Reproduksi Baseline** — Membangun dan mengevaluasi model *baseline* (Persistence, Seasonal Naive, Ridge Regression) dengan metrik terpisah untuk kondisi **Beban Normal** dan **Beban Puncak (Peak Demand)**.

---

## 📁 Struktur Repositori

```
stlf-leakage-free-forecasting/
├── notebooks/
│   └── 01_audit_and_baseline.ipynb   # Notebook utama Minggu 2: Audit Data & Reproduksi Baseline
├── src/
│   └── __init__.py                   # Paket Python (siap untuk modul helper Minggu 3+)
├── data/
│   └── raw/                          # Folder dataset mentah (TIDAK di-commit ke Git)
│       └── household_power_consumption.txt   # (di-ignore oleh .gitignore)
├── environment.yml                   # Konfigurasi environment Conda `stlf` (direkomendasikan)
├── requirements.txt                  # Daftar dependensi Python (fallback pip/Colab)
├── .gitignore                        # Pola file yang dikecualikan dari version control
└── README.md                         # Dokumentasi proyek (file ini)
```

| Folder/File | Deskripsi |
|-------------|-----------|
| `notebooks/` | Berisi *notebook* Jupyter untuk setiap tahap penelitian (Minggu 2, 3, dst.). |
| `src/` | Modul Python *reusable* (pipeline preprocessing, feature engineering, modeling, evaluation). |
| `data/raw/` | Dataset mentah (`household_power_consumption.txt`). **Dikecualikan dari Git** via `.gitignore`. |
| `environment.yml` | Konfigurasi environment Conda bernama `stlf` (Python 3.11, dependensi inti). **Direkomendasikan** untuk reproduksi identik. |
| `requirements.txt` | Daftar pustaka Python minimal (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`, `jupyter`, `ipykernel`). Untuk pip/virtualenv/Colab. |
| `.gitignore` | Mencegah *commit* file data besar, virtual environment, cache, dan *checkpoint* Jupyter. |

---

## 📊 Sumber Data & Audit Provenance

### Dataset
- **Nama:** *Individual Household Electric Power Consumption*
- **Sumber:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) / [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
- **Berkas:** `household_power_consumption.txt` (pemisah `;`, *missing* ditandai `?`)
- **Resolusi:** 1 menit
- **Periode:** Desember 2006 – November 2010 (47 bulan)
- **Jumlah Baris:** 2.075.259
- **Variabel Target:** `Global_active_power` (kW)

### Variabel (9 kolom pengukuran)
| Kolom | Deskripsi | Satuan |
|-------|-----------|--------|
| `Global_active_power` | Daya aktif global (target) | kW |
| `Global_reactive_power` | Daya reaktif global | kW |
| `Voltage` | Tegangan | V |
| `Global_intensity` | Arus global | A |
| `Sub_metering_1` | Sub-metering 1 (kitchen) | Wh |
| `Sub_metering_2` | Sub-metering 2 (laundry) | Wh |
| `Sub_metering_3` | Sub-metering 3 (water heater/AC) | Wh |

---

### Ringkasan Hasil Audit (dari `notebooks/01_audit_and_baseline.ipynb`)

| Aspek | Hasil |
|-------|-------|
| **Dimensi Data** | 2.075.259 baris × 9 kolom pengukuran |
| **Rentang Waktu** | 2006-12-16 17:24:00 → 2010-11-26 21:02:00 (1.441 hari) |
| **Missing Values** | 25.979 baris (~1,25%) memiliki minimal 1 nilai hilang (tersebar merata di 7 kolom numerik) |
| **Duplikasi Timestamp** | 0 |
| **Duplikasi Baris** | 168.560 baris duplikat (akan dihapus otomatis saat `drop_duplicates()` atau di-handle saat resampling) |
| **Timestamp Hilang (gap)** | 0 (indeks 1 menit kontinu penuh setelah parsing) |

> **Catatan:** Audit dilakukan pada data mentah **sebelum** pembagian train/test untuk memastikan pemahaman karakteristik data yang utuh.

---

### Detail Pembagian Data & Parameter *Peak Demand*

| Parameter | Nilai |
|-----------|-------|
| **Split Kronologis** | 80% Train (1.660.207 baris, 2006-12-16 s.d. 2010-02-11) / 20% Test (415.052 baris, 2010-02-11 s.d. 2010-11-26) |
| **Resampling 30 menit** | Train: 55.342 sampel → Test: 13.836 sampel |
| **Setelah Feature Engineering & `dropna()`** | X_train: (55.006, 68 fitur) · X_test: (13.500, 68 fitur) |
| **Ambang Peak Demand (P80 dari `y_train`)** | **1.8017 kW** |
| **Distribusi Data Uji** | Normal (≤P80): 11.696 sampel (86,6%) · Peak (>P80): 1.804 sampel (13,4%) |

---

### Protokol *Leakage-Free* (Pencegahan Kebocoran Data)

Semua langkah preprocessing dieksekusi **terpisah per partisi** setelah *split* kronologis:

| Tahap | Deskripsi | Alasan Anti-Leakage |
|-------|-----------|---------------------|
| **1. Split Kronologis** | 80% train / 20% test pada data mentah 1 menit, `shuffle=False` | Mencegah informasi masa depan bocor ke latih |
| **2. Imputasi Kausal** | `ffill()` lalu `bfill()` (hanya baris awal) **per partisi** | Tidak menggunakan info test untuk mengisi train |
| **3. Resampling 30 menit** | `.resample("30min").mean()` dengan label jendela tertutup kanan | Agregasi kausal, tidak "melihat ke depan" |
| **4. Fitur Lag & Rolling** | Semua fitur historis `shift(1)` minimal; rolling pakai `shifted_target` | Fitur pada $t$ tidak mengandung $y_t$ |
| **5. Ambang Peak Demand** | Persentil ke-80 dihitung **hanya dari `y_train`** | Distribusi test tidak mempengaruhi definisi peak |

---

### Catatan Repositori Referensi

> **Repositori referensi awal (`gabrielhaw/timeseries-project`) berstatus 404 (tidak ditemukan).**  
> Oleh karena itu, **seluruh *pipeline* prapemrosesan, rekayasa fitur, dan evaluasi model dibangun ulang secara mandiri (*from scratch*)** berdasarkan prinsip *leakage-free STLF* (acuan: Jalal & Al-Mejibli, 2026; Cerqueira et al., 2020).

---

## 📈 Hasil Reproduksi Baseline (Minggu 2)

### Model Baseline yang Dievaluasi

| Model | Deskripsi |
|-------|-----------|
| **Persistence (t-1)** | $\hat{y}_t = y_{t-1}$ (nilai 30 menit sebelumnya) |
| **Seasonal Naive (t-48 / 24h)** | $\hat{y}_t = y_{t-48}$ (nilai jam sama 1 hari sebelumnya) |
| **Ridge Regression (Shifted Lags)** | Regresi linier terregularisasi ($\alpha=1.0$) pada seluruh fitur *lag* & *rolling* yang sudah di-*shift* |

### Metrik Evaluasi

| Metrik | Definisi |
|--------|----------|
| **MAE_Overall** | Mean Absolute Error keseluruhan data uji |
| **RMSE_Overall** | Root Mean Squared Error keseluruhan data uji |
| **R²_Overall** | Koefisien determinasi keseluruhan |
| **RMSE_Normal** | RMSE pada sampel $y \le P_{80}$ (Beban Normal) |
| **RMSE_Peak_P80** | RMSE pada sampel $y > P_{80}$ (Beban Puncak, ambang dari `y_train`) |

### Tabel Perbandingan Hasil (Minggu 2 — Hasil Reproduksi)

| Model | MAE_Overall | RMSE_Overall | R²_Overall | RMSE_Normal | RMSE_Peak_P80 |
|-------|-------------|--------------|------------|-------------|---------------|
| **Persistence (t-1)** | **0.3320** | **0.5458** | **0.5036** | **0.4408** | **0.9847** |
| **Seasonal Naive (t-48 / 24h)** | **0.5686** | **0.8611** | **−0.2356** | **0.7312** | **1.4433** |
| **Ridge Regression (Shifted Lags)** | **0.3145** | **0.4797** | **0.6166** | **0.3578** | **0.9445** |

> **Catatan:** Hasil di atas diperoleh dari eksekusi `notebooks/01_audit_and_baseline.ipynb` dengan protokol *leakage-free* penuh (split kronologis → imputasi kausal per partisi → resampling 30 menit → fitur `shift(1)` → ambang peak dari `y_train` saja). **Ridge Regression mengungguli kedua baseline naif** pada semua metrik, termasuk pada rejim *Peak Demand* (RMSE_Peak_P80 terendah = 0.9445).

---

## 🚀 Panduan Instalasi & Menjalankan Notebook

### 1. Prasyarat
- **Conda** (Miniconda/Anaconda) — **direkomendasikan** untuk reproduksi environment identik
- Atau: Python **≥ 3.10** + `pip` + `virtualenv`
- Git
- (Opsional) GitHub CLI `gh` untuk manajemen repositori

---

### 2. Kloning Repositori
```bash
git clone https://github.com/<USERNAME>/stlf-leakage-free-forecasting.git
cd stlf-leakage-free-forecasting
```

---

### 3. Setup Environment — **Pilih Satu Opsi**

#### 🟢 Opsi 1 — Conda `stlf` (Direkomendasikan)
Menggunakan `environment.yml` untuk reproduksi **identik** (Python 3.11, versi pustaka terkunci):
```bash
# Buat environment dari file konfigurasi
conda env create -f environment.yml

# Aktifkan environment
conda activate stlf

# Registrasi kernel Jupyter (supaya kernel "Python (stlf)" muncul di JupyterLab/Notebook)
python -m ipykernel install --user --name stlf --display-name "Python (stlf)"
```

#### 🔵 Opsi 2 — Pip / Virtualenv / Google Colab
Menggunakan `requirements.txt` (versi pustaka fleksibel, cocok untuk Colab/venv ringan):
```bash
# Buat virtual environment (Linux/macOS)
python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

# Install dependensi
pip install --upgrade pip
pip install -r requirements.txt

# Registrasi kernel Jupyter (opsional)
python -m ipykernel install --user --name=stlf-env --display-name "Python (stlf-env)"
```

> **Catatan:** File `requirements.txt` **tidak** mengunci versi patch (mis. `numpy` bukan `numpy==1.26.4`). Untuk reproduksi bit-for-bit, gunakan **Opsi 1 (Conda)**.

---

### 4. Menyiapkan Dataset
1. Unduh `household_power_consumption.txt` dari [Kaggle](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set) atau [UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
2. Letakkan file di folder `data/raw/`:
   ```bash
   mkdir -p data/raw
   mv ~/Downloads/household_power_consumption.txt data/raw/
   ```
   > File ini **tidak akan di-commit** karena sudah terdaftar di `.gitignore`.

---

### 5. Menjalankan Notebook
```bash
# Pastikan environment aktif
conda activate stlf        # Jika pakai Opsi 1
# source .venv/bin/activate # Jika pakai Opsi 2

# Jalankan Jupyter
jupyter lab
# atau
jupyter notebook
```
Buka `notebooks/01_audit_and_baseline.ipynb` dan jalankan sel-sel secara berurutan (**Run All**). Notebook sudah dieksekusi dan hasilnya tercatat di `notebooks/01_audit_and_baseline_executed.ipynb` (output cell berisi metrik baseline aktual).

> **Alternatif (Headless / CI):** Gunakan `papermill` untuk eksekusi non-interaktif:
> ```bash
> conda activate stlf
> papermill notebooks/01_audit_and_baseline.ipynb notebooks/01_audit_and_baseline_output.ipynb
> ```

---

## 🗓️ Rencana Minggu Depan (Ringkas)

| Minggu | Fokus |
|--------|-------|
| **Minggu 3** | *Feature Engineering* lanjutan (interaksi, dekomposisi, eksogen cuaca/kalender), *Hyperparameter Tuning* (XGBoost, LightGBM, MLP), *Walk-Forward Validation* (expanding/sliding window). |
| **Minggu 4** | Analisis *residual* & *error decomposition*, *conformal prediction* untuk *prediction intervals*, laporan akhir & presentasi. |

---

## 📄 Lisensi

Proyek ini untuk keperluan penelitian/pembelajaran. Dataset milik UCI/Kaggle — gunakan sesuai ketentuan sumbernya.

---

## 🤝 Kontribusi & Pertanyaan

Jika menemukan *bug*, memiliki saran perbaikan pipeline *leakage-free*, atau pertanyaan metodologis, silakan buka **Issue** atau *Pull Request*.