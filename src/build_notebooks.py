"""Generate notebooks 02 & 03 secara programatik dengan nbformat.

Tidak menulis JSON mentah secara manual. Notebook 02 memuat EDA harian +
stasioneritas (eksekusi ringan). Notebook 03 memuat eksperimen: menyusun ulang
data harian, menampilkan tabel metrik & grafik dari hasil pipeline tersimpan,
plus verifikasi cepat walk-forward.

Jalankan: python -m src.build_notebooks
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
KERNEL = {"display_name": "Python (stlf)", "language": "python", "name": "stlf"}


def _meta():
    return {
        "kernelspec": KERNEL,
        "language_info": {"name": "python"},
    }


def build_02() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = _meta()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Minggu 3 — EDA Harian & Uji Stasioneritas (STLF)\n"
        "**Dataset:** UCI Individual Household Electric Power Consumption  \n"
        "**Resolusi:** Harian (kWh/hari)  \n\n"
        "Notebook ini menyajikan agregasi harian, kebijakan missing value kausal, "
        "profil energi, serta uji ADF/KPSS pada `y_train` bersih. Seluruh pipeline "
        "100% kausal (split kronologis sebelum imputasi, fitur `shift(1)`)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "import sys, warnings\n"
        "warnings.filterwarnings('ignore')\n"
        "sys.path.insert(0, '..')\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from statsmodels.graphics.tsaplots import plot_acf, plot_pacf\n"
        "from src import preprocessing as pp\n"
        "from src import evaluation as ev\n"
        "plt.rcParams.update({'figure.dpi': 110})\n"
        "%matplotlib inline"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Muat Data Mentah & Partisi Kronologis\n"
        "Pembagian Train/Val/Test dilakukan pada data mentah 1 menit **sebelum** "
        "imputasi dan agregasi."
    ))

    cells.append(nbf.v4.new_code_cell(
        "raw = pp.load_raw()\n"
        "parts = pp.partition_raw(raw)\n"
        "for n, p in parts.items():\n"
        "    print(f'{n:>10}: {p.index.min()} .. {p.index.max()} ({len(p):,} baris)')"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Sensitivitas Ambang Missing Value `X%` (Train -> Validation)\n"
        "Model referensi Ridge + Skenario C. Pilih X dengan MAE Validation minimum "
        "(tie -> X terkecil)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "x_best, sens_tbl = pp.sensitivity_threshold(parts)\n"
        "print('X terpilih =', x_best, '%')\n"
        "sens_tbl"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Agregasi Harian + Kebijakan Missing Kausal\n"
        "`ffill` per partisi, konversi kW -> kWh/hari. Hari dengan "
        "`missing_pct > X%` diberi `is_valid_target=False`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "daily = {n: pp.impute_and_aggregate(p, x_best) for n, p in parts.items()}\n"
        "for n, d in daily.items():\n"
        "    print(f'{n:>10}: hari={len(d)}  dibuang={int((~d[\"is_valid_target\"]).sum())}  '\n"
        "          f'mean_kwh={d[\"energy_kwh\"].mean():.3f}')"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Profil Energi Harian per Partisi + Blok Missing"
    ))

    cells.append(nbf.v4.new_code_cell(
        "fig, ax = plt.subplots(figsize=(13, 4))\n"
        "for name, color in [('train','#1f77b4'),('validation','#ff7f0e'),('test','#2ca02c')]:\n"
        "    ax.plot(daily[name].index, daily[name]['energy_kwh'], color=color, lw=0.7, label=name)\n"
        "    bad = daily[name][~daily[name]['is_valid_target']]\n"
        "    ax.scatter(bad.index, bad['energy_kwh'], color='red', s=12, zorder=5)\n"
        "ax.set_title('Profil energi harian (kWh/hari) + blok missing (merah)')\n"
        "ax.set_ylabel('kWh/hari'); ax.legend(); plt.tight_layout(); plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 5. `y_train` Bersih & Uji Stasioneritas (ADF + KPSS)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "cols = pp.feature_columns('C')\n"
        "f_tr = pp.build_features(daily['train'], 'C')\n"
        "train_c = f_tr[f_tr['is_valid_target'] & f_tr[cols].notna().all(axis=1)]\n"
        "y_train = train_c['energy_kwh'].to_numpy(float)\n"
        "print('n_train_clean =', len(y_train))\n"
        "stat = ev.stationarity_tests(y_train)\n"
        "print('ADF :', stat['adf'])\n"
        "print('KPSS:', stat['kpss'])\n"
        "print('Kesimpulan:', stat['conclusion'])"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 6. ACF & PACF Energi Harian `y_train`"
    ))

    cells.append(nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(2, 1, figsize=(11, 6))\n"
        "plot_acf(y_train, lags=40, ax=axes[0]); axes[0].set_title('ACF')\n"
        "plot_pacf(y_train, lags=40, ax=axes[1], method='ywm'); axes[1].set_title('PACF')\n"
        "plt.tight_layout(); plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 7. Ambang Peak Demand P80 (eksklusif dari `y_train`)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "p80 = ev.compute_p80(y_train)\n"
        "print(f'P80 = {p80:.4f} kWh/hari')\n"
        "print(f'Proporsi peak di train: {(y_train > p80).mean()*100:.2f}%')"
    ))

    nb["cells"] = cells
    return nb


def build_03() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = _meta()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Minggu 3 — Eksperimen Harian: Walk-Forward, Repeated Holdout & Random Split\n\n"
        "Notebook ini menampilkan hasil eksperimen utama yang dihasilkan oleh "
        "`src/run_experiments.py` (tersimpan di `results/`), disertai verifikasi "
        "cepat walk-forward pada subset hari uji.\n\n"
        "Skenario: **B0** Naif, **B1** Seasonal Naif, **A/B/C** (Ridge/RF/XGB), "
        "**C Repeated Holdout**, **D Random Split** (kontrol negatif)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "import sys, json, warnings\n"
        "warnings.filterwarnings('ignore')\n"
        "sys.path.insert(0, '..')\n"
        "from pathlib import Path\n"
        "import numpy as np, pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import Image, display\n"
        "from src import preprocessing as pp\n"
        "from src import evaluation as ev\n"
        "plt.rcParams.update({'figure.dpi': 110})\n"
        "ROOT = Path('..').resolve()\n"
        "%matplotlib inline"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Muat Artefak Hasil Pipeline"
    ))

    cells.append(nbf.v4.new_code_cell(
        "metrics = pd.read_csv(ROOT/'results'/'metrics.csv')\n"
        "audit = json.load(open(ROOT/'results'/'audit_and_stationarity.json'))\n"
        "print('X terpilih:', audit['config']['threshold_X_pct_selected'], '%')\n"
        "print('P80:', round(audit['p80_daily_kwh'],4), 'kWh/hari')\n"
        "metrics"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Ringkasan Uji Hipotesis H1 & H2\n"
        "- **H1:** Model terbaik Skenario C mengungguli B1 Seasonal Naive.\n"
        "- **H2:** Random Split (D) vs kronologis (C) — kuantifikasi bias optimistis."
    ))

    cells.append(nbf.v4.new_code_cell(
        "print('H1:', json.dumps(audit['hypotheses']['H1'], indent=2))\n"
        "print('H2:', json.dumps(audit['hypotheses']['H2'], indent=2))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Tabel Metrik Test (Walk-Forward)\n"
        "MAE/RMSE/R2 Overall, serta MAE/RMSE Normal (<=P80) dan Peak (>P80)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "show = metrics.copy()\n"
        "pd.set_option('display.width', 200, 'display.max_columns', 20)\n"
        "show"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Verifikasi Walk-Forward pada Subset Hari Uji\n"
        "Menjalankan ulang walk-forward untuk 15 hari uji pertama (Skenario C, Ridge) "
        "sebagai sanity check protokol expanding-window bebas kebocoran."
    ))

    cells.append(nbf.v4.new_code_cell(
        "raw = pp.load_raw(); parts = pp.partition_raw(raw)\n"
        "X = audit['config']['threshold_X_pct_selected']\n"
        "daily = {n: pp.impute_and_aggregate(p, X) for n, p in parts.items()}\n"
        "cols = pp.feature_columns('C')\n"
        "def clean(f):\n"
        "    return f[f['is_valid_target'] & f[cols].notna().all(axis=1)]\n"
        "tr = clean(pp.build_features(daily['train'], 'C'))\n"
        "te = clean(pp.build_features(daily['test'], 'C')).iloc[:15]\n"
        "pred, _, dates = ev.walk_forward_expanding(tr, te, cols,\n"
        "    lambda s: ev._make_model('ridge', {'alpha': 100.0}, s), seeds=None)\n"
        "wf = pd.DataFrame({'date': dates, 'actual': te['energy_kwh'].to_numpy(),\n"
        "                   'pred': pred, 'abs_err': np.abs(te['energy_kwh'].to_numpy()-pred)})\n"
        "print('MAE subset (15 hari):', round(wf['abs_err'].mean(),4))\n"
        "wf"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Grafik Hasil (dari `figures/`)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "for f in ['fig03_walkforward_actual_vs_pred.png',\n"
        "          'fig04_residual_and_peak_demand_error.png',\n"
        "          'fig05_chronological_vs_random_split_bias.png']:\n"
        "    print(f); display(Image(filename=str(ROOT/'figures'/f)))"
    ))

    nb["cells"] = cells
    return nb


def main():
    NB_DIR.mkdir(exist_ok=True)
    nbf.write(build_02(), NB_DIR / "02_daily_eda_and_stationarity.ipynb")
    nbf.write(build_03(), NB_DIR / "03_daily_experiments.ipynb")
    print("Wrote:", NB_DIR / "02_daily_eda_and_stationarity.ipynb")
    print("Wrote:", NB_DIR / "03_daily_experiments.ipynb")


if __name__ == "__main__":
    main()
