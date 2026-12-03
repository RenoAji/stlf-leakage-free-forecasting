"""Agregasi harian, kebijakan missing value, dan rekayasa fitur kausal (Minggu 3).

Pipeline ini 100% kausal: pembagian partisi dilakukan pada data mentah 1 menit
SEBELUM imputasi dan agregasi, imputasi memakai ``ffill`` per partisi (tanpa
``bfill`` lintas masa depan), dan seluruh fitur historis memakai ``shift(1)``.

Satuan target: ``energy_kwh`` = kWh/hari (daya aktif kW dijumlahkan per menit
setelah dikonversi ke energi per menit dengan ``kW * (1/60)``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "household_power_consumption.txt"

TARGET_COL = "Global_active_power"

# Batas partisi kronologis (inklusif), sesuai spesifikasi Minggu 3.
PARTITION_BOUNDS = {
    "train": ("2006-12-16", "2008-11-30"),
    "validation": ("2008-12-01", "2009-11-30"),
    "test": ("2009-12-01", "2010-11-26"),
}

MINUTES_PER_DAY = 1440


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Baca dataset mentah, gabungkan Date+Time menjadi DatetimeIndex.

    Duplikat timestamp dibuang (dataset UCI mengandung baris duplikat); nilai
    ``?`` dipetakan ke NaN.
    """
    df = pd.read_csv(
        path,
        sep=";",
        na_values=["?"],
        usecols=["Date", "Time", TARGET_COL],
    )
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df = df.drop_duplicates(subset="datetime").set_index("datetime").sort_index()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    return df[[TARGET_COL]]


def partition_raw(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bagi data mentah menjadi Train/Val/Test kronologis (``shuffle=False``).

    Dilakukan SEBELUM imputasi dan agregasi agar tidak ada informasi masa depan
    yang bocor antar partisi.
    """
    parts: dict[str, pd.DataFrame] = {}
    for name, (start, end) in PARTITION_BOUNDS.items():
        mask = (df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end) + pd.Timedelta(days=1))
        parts[name] = df.loc[mask]
    return parts


def daily_profile(partition_df: pd.DataFrame) -> pd.DataFrame:
    """Hitung jumlah menit valid per hari dan persentase menit hilang.

    Menit valid dibandingkan terhadap 1440 menit/hari; selisihnya mencerminkan
    hari parsial maupun blok data hilang. Baris (hari) dihasilkan untuk SETIAP
    hari kalender dalam rentang partisi, termasuk hari tanpa observasi sama
    sekali (missing_pct = 100%).
    """
    if partition_df.empty:
        return pd.DataFrame(columns=["valid_minutes", "missing_pct", "energy_kwh_raw"])

    full_index = pd.date_range(
        partition_df.index.min().normalize(),
        partition_df.index.max().normalize(),
        freq="D",
    )
    valid = partition_df[TARGET_COL].notna()
    valid_minutes = valid.resample("D").sum().reindex(full_index, fill_value=0).astype(int)

    # Energi mentah per hari (tanpa imputasi) hanya untuk keperluan audit.
    energy_raw = (
        partition_df[TARGET_COL].mul(1.0 / 60.0).resample("D").sum().reindex(full_index)
    )

    profile = pd.DataFrame(
        {
            "valid_minutes": valid_minutes,
            "energy_kwh_raw": energy_raw,
        }
    )
    profile["missing_pct"] = (1.0 - profile["valid_minutes"] / MINUTES_PER_DAY).clip(lower=0.0)
    profile.index.name = "date"
    return profile


def impute_and_aggregate(partition_df: pd.DataFrame, threshold_pct: float) -> pd.DataFrame:
    """Imputasi kausal per partisi lalu agregasi ke kWh/hari.

    - ``ffill`` memakai nilai lampau terakhir (tidak ada ``bfill`` lintas masa
      depan). ``ffill`` hanya mengisi baris setelah observasi pertama yang valid.
    - Energi per menit = ``kW * (1/60)``; target harian = jumlah per hari.
    - Hari dengan ``missing_pct > threshold_pct`` ditandai ``is_valid_target=False``
      dan dikeluarkan dari target evaluasi.
    """
    profile = daily_profile(partition_df)
    if profile.empty:
        return profile

    filled = partition_df[TARGET_COL].ffill()
    energy_per_min = filled * (1.0 / 60.0)
    energy_daily = energy_per_min.resample("D").sum().reindex(profile.index)

    out = profile.copy()
    out["energy_kwh"] = energy_daily
    # missing_pct disimpan sebagai fraksi (0-1); threshold_pct dalam persen.
    out["is_valid_target"] = (out["missing_pct"] * 100.0 <= threshold_pct) & out["energy_kwh"].notna()
    return out


def build_features(daily: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Bangun fitur kausal untuk skenario A/B/C.

    Semua fitur historis memakai ``shift(1)`` sehingga prediksi hari ``t`` hanya
    memakai data hingga ``t-1``.

    - A: kalender (``day_of_week``, ``month``, ``is_weekend``).
    - B: A + ``lag_1`` (y_{t-1}) + ``lag_7`` (y_{t-7}).
    - C: B + ``rolling_mean_7`` (mean y_{t-7..t-1}) + ``rolling_mean_14``
      (mean y_{t-14..t-1}).
    """
    scenario = scenario.upper()
    df = daily.copy()
    y = df["energy_kwh"]

    feats = pd.DataFrame(index=df.index)
    feats["day_of_week"] = df.index.dayofweek
    feats["month"] = df.index.month
    feats["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    if scenario in {"B", "C"}:
        feats["lag_1"] = y.shift(1)
        feats["lag_7"] = y.shift(7)

    if scenario == "C":
        # Rolling pada y yang sudah di-shift(1): window menutup di t-1.
        shifted = y.shift(1)
        feats["rolling_mean_7"] = shifted.rolling(7).mean()
        feats["rolling_mean_14"] = shifted.rolling(14).mean()
    elif scenario not in {"A", "B"}:
        raise ValueError(f"Unknown scenario: {scenario}")

    feats["energy_kwh"] = y
    feats["is_valid_target"] = df["is_valid_target"]
    feats["missing_pct"] = df["missing_pct"]
    return feats


def feature_columns(scenario: str) -> list[str]:
    """Daftar nama kolom fitur untuk skenario tertentu."""
    base = ["day_of_week", "month", "is_weekend"]
    if scenario.upper() == "A":
        return base
    if scenario.upper() == "B":
        return base + ["lag_1", "lag_7"]
    if scenario.upper() == "C":
        return base + ["lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"]
    raise ValueError(f"Unknown scenario: {scenario}")


def sensitivity_threshold(
    parts_raw: dict[str, pd.DataFrame],
    candidates: Iterable[float] = (5.0, 10.0, 20.0),
) -> tuple[float, pd.DataFrame]:
    """Uji sensitivitas ambang missing X% hanya pada Train -> Validation.

    Model referensi: Ridge + fitur Skenario C. Metrik: MAE Validation.
    Pilih X dengan MAE Validation minimum; bila tie, pilih X terkecil
    (lebih konservatif). Mengembalikan (X_terpilih, tabel_hasil).

    Catatan: tuning ``alpha`` di sini sengaja dikecualikan; referensi memakai
    ``alpha=1.0`` tetap. ``ponytail:`` referensi ringan; upgrade ke grid alpha
    bila sensitivitas ambang perlu diisolasi dari tuning model.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    rows = []
    for x in candidates:
        train = impute_and_aggregate(parts_raw["train"], x)
        val = impute_and_aggregate(parts_raw["validation"], x)

        tr = build_features(train, "C")
        va = build_features(val, "C")
        cols = feature_columns("C")

        tr_ok = tr[tr["is_valid_target"] & tr[cols].notna().all(axis=1)]
        va_ok = va[va["is_valid_target"] & va[cols].notna().all(axis=1)]

        if tr_ok.empty or va_ok.empty:
            rows.append(
                {
                    "X_pct": x,
                    "train_dropped": int((~train["is_valid_target"]).sum()),
                    "val_dropped": int((~val["is_valid_target"]).sum()),
                    "test_dropped": int(
                        (~impute_and_aggregate(parts_raw["test"], x)["is_valid_target"]).sum()
                    ),
                    "val_mae": np.nan,
                }
            )
            continue

        scaler = StandardScaler().fit(tr_ok[cols])
        model = Ridge(alpha=1.0).fit(scaler.transform(tr_ok[cols]), tr_ok["energy_kwh"])
        pred = model.predict(scaler.transform(va_ok[cols]))
        mae = float(np.mean(np.abs(va_ok["energy_kwh"].to_numpy() - pred)))

        test = impute_and_aggregate(parts_raw["test"], x)
        rows.append(
            {
                "X_pct": x,
                "train_dropped": int((~train["is_valid_target"]).sum()),
                "val_dropped": int((~val["is_valid_target"]).sum()),
                "test_dropped": int((~test["is_valid_target"]).sum()),
                "val_mae": mae,
            }
        )

    table = pd.DataFrame(rows).sort_values(["val_mae", "X_pct"]).reset_index(drop=True)
    best_x = float(table.iloc[0]["X_pct"])
    return best_x, table


if __name__ == "__main__":
    raw = load_raw()
    parts = partition_raw(raw)
    for name, p in parts.items():
        print(f"{name:>10}: {p.index.min()} .. {p.index.max()} ({len(p)} baris)")
    x_best, tbl = sensitivity_threshold(parts)
    print(f"X terpilih = {x_best}%")
    print(tbl.to_string(index=False))
