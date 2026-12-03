"""Uji stasioneritas, ambang peak P80, metrik, dan protokol validasi (Minggu 3).

Seluruh evaluasi Test memakai Walk-Forward Validation (expanding window): untuk
memprediksi hari uji ``t``, model dan ``StandardScaler`` di-fit ulang hanya pada
data valid hingga ``t-1`` (bebas kebocoran masa depan).
"""

from __future__ import annotations

import warnings
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

SEEDS = [42, 123, 456, 789, 2026]


# --------------------------------------------------------------------------- #
# Stasioneritas & ambang peak
# --------------------------------------------------------------------------- #
def stationarity_tests(y: np.ndarray, alpha: float = 0.05) -> dict:
    """Jalankan ADF dan KPSS pada deret ``y`` (mis. ``y_train`` bersih).

    ADF H0: unit root (tak stasioner). KPSS H0: stasioner.
    - ADF: stasioner bila p-value < alpha.
    - KPSS: stasioner bila p-value > alpha.
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    y = np.asarray(y, dtype=float)
    adf_stat, adf_p, adf_usedlag, adf_nobs, adf_crit, _ = adfuller(y, autolag="AIC")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(y, regression="c", nlags="auto")

    adf_stationary = bool(adf_p < alpha)
    kpss_stationary = bool(kpss_p > alpha)

    return {
        "adf": {
            "statistic": float(adf_stat),
            "pvalue": float(adf_p),
            "used_lag": int(adf_usedlag),
            "nobs": int(adf_nobs),
            "critical_values": {k: float(v) for k, v in adf_crit.items()},
            "is_stationary": adf_stationary,
        },
        "kpss": {
            "statistic": float(kpss_stat),
            "pvalue": float(kpss_p),
            "lags": int(kpss_lags),
            "critical_values": {k: float(v) for k, v in kpss_crit.items()},
            "is_stationary": kpss_stationary,
        },
        "alpha": alpha,
        "conclusion": (
            "stasioner" if (adf_stationary and kpss_stationary)
            else "tidak stasioner" if (not adf_stationary and not kpss_stationary)
            else "ambigu (uji tidak sepakat)"
        ),
    }


def compute_p80(y_train_clean: np.ndarray) -> float:
    """Persentil ke-80 eksklusif dari ``y_train`` bersih."""
    return float(np.percentile(np.asarray(y_train_clean, dtype=float), 80))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, p80: float) -> dict:
    """Metrik Overall, Normal (``y <= P80``), dan Peak (``y > P80``)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    normal = y_true <= p80
    peak = y_true > p80

    def _rmse(y_t, y_p):
        return float(np.sqrt(mean_squared_error(y_t, y_p)))

    metrics = {
        "MAE_Overall": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_Overall": _rmse(y_true, y_pred),
        "R2_Overall": float(r2_score(y_true, y_pred)),
        "MAE_Normal": float(mean_absolute_error(y_true[normal], y_pred[normal])) if normal.any() else np.nan,
        "RMSE_Normal": _rmse(y_true[normal], y_pred[normal]) if normal.any() else np.nan,
        "MAE_Peak": float(mean_absolute_error(y_true[peak], y_pred[peak])) if peak.any() else np.nan,
        "RMSE_Peak": _rmse(y_true[peak], y_pred[peak]) if peak.any() else np.nan,
    }
    return metrics


# --------------------------------------------------------------------------- #
# Walk-forward expanding window
# --------------------------------------------------------------------------- #
def walk_forward_expanding(
    history: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    model_factory: Callable[[int | None], object],
    seeds: Iterable[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Walk-forward expanding untuk model sklearn.

    ``history``: baris valid hingga ``t-1`` untuk titik uji pertama.
    ``test``: baris uji berurutan (index tanggal). Untuk tiap baris uji i, data
    latih = ``history`` + ``test[:i]`` (semua data valid hingga hari sebelum t),
    scaler & model di-fit ulang, lalu prediksi hari t.

    Bila ``seeds`` diberikan (stokastik), model di-fit per seed; prediksi akhir
    adalah rata-rata antar-seed dan juga dikembalikan matriks per-seed untuk
    pelaporan std. Sebaliknya ``seeds=None`` -> satu model deterministik.
    """
    cols = list(feature_cols)
    test = test.reset_index()
    date_col = test.columns[0]

    if seeds is None:
        seeds_list = [None]
    else:
        seeds_list = list(seeds)

    n = len(test)
    preds_per_seed = np.full((len(seeds_list), n), np.nan)

    hist = history[cols + ["energy_kwh"]].copy()
    for i in range(n):
        row = test.iloc[[i]]
        X_tr = hist[cols].to_numpy(dtype=float)
        y_tr = hist["energy_kwh"].to_numpy(dtype=float)
        X_te = row[cols].to_numpy(dtype=float)

        scaler = StandardScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr)
        X_te_s = scaler.transform(X_te)

        for s_idx, seed in enumerate(seeds_list):
            model = model_factory(seed)
            model.fit(X_tr_s, y_tr)
            preds_per_seed[s_idx, i] = float(model.predict(X_te_s)[0])

        # tambahkan hari aktual ke history untuk titik berikutnya
        hist = pd.concat([hist, hist.iloc[[-1]]], ignore_index=False)
        hist.iloc[-1, hist.columns.get_loc("energy_kwh")] = row["energy_kwh"].iloc[0]
        for c in cols:
            hist.iloc[-1, hist.columns.get_loc(c)] = row[c].iloc[0]

    pred_mean = np.nanmean(preds_per_seed, axis=0)
    return pred_mean, preds_per_seed, pd.DatetimeIndex(test[date_col])


def walk_forward_baseline(
    history: pd.DataFrame,
    test: pd.DataFrame,
    lag: int,
) -> tuple[np.ndarray, None, pd.DatetimeIndex]:
    """Baseline walk-forward: Naif (``lag=1``) atau Seasonal Naif (``lag=7``).

    Prediksi ``y_t = y_{t-lag}`` memakai nilai aktual yang tersedia hingga sebelum
    ``t`` (walk-forward), sehingga tetap bebas kebocoran.
    """
    test = test.reset_index()
    date_col = test.columns[0]
    series = pd.concat([history["energy_kwh"], test.set_index(date_col)["energy_kwh"]])
    series = series[~series.index.duplicated(keep="last")].sort_index()

    preds = np.array(
        [float(series.shift(lag).loc[test.iloc[i][date_col]]) for i in range(len(test))]
    )
    return preds, None, pd.DatetimeIndex(test[date_col])


# --------------------------------------------------------------------------- #
# Tuning ringan pada Validation
# --------------------------------------------------------------------------- #
def tune_validation(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str,
    seeds: Iterable[int] = SEEDS,
) -> tuple[dict, float]:
    """Grid ringan hyperparameter pada Validation (bukan Test).

    Metadata kausal: tuning memakai Train sebagai latih dan Validation sebagai
    validasi kronologis (Validation datang setelah Train). Tidak menyentuh Test.
    Mengembalikan (params_terbaik, mae_val).
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor

    cols = list(feature_cols)
    tr = train[cols + ["energy_kwh"]]
    va = val[cols + ["energy_kwh"]]
    X_tr, y_tr = tr[cols].to_numpy(float), tr["energy_kwh"].to_numpy(float)
    X_va, y_va = va[cols].to_numpy(float), va["energy_kwh"].to_numpy(float)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s = scaler.transform(X_tr), scaler.transform(X_va)
    seed_list = list(seeds)

    def _score(grid_params):
        preds = np.zeros((len(seed_list), len(y_va)))
        for si, seed in enumerate(seed_list):
            m = _make_model(model_name, grid_params, seed)
            m.fit(X_tr_s, y_tr)
            preds[si] = m.predict(X_va_s)
        return float(np.mean(np.abs(y_va - preds.mean(axis=0))))

    if model_name == "ridge":
        grid = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)]
    elif model_name == "random_forest":
        grid = [
            {"max_depth": d, "n_estimators": n}
            for d in (5, 10)
            for n in (200, 400)
        ]
    elif model_name == "xgboost":
        grid = [
            {"max_depth": d, "n_estimators": n}
            for d in (3, 5)
            for n in (200, 400)
        ]
    else:
        raise ValueError(model_name)

    best_params, best_mae = None, np.inf
    for params in grid:
        mae = _score(params)
        if mae < best_mae:
            best_params, best_mae = params, mae
    return best_params, best_mae


def _make_model(model_name: str, params: dict, seed: int | None):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor

    if model_name == "ridge":
        return Ridge(alpha=params.get("alpha", 1.0))
    if model_name == "random_forest":
        return RandomForestRegressor(
            max_depth=params.get("max_depth", 10),
            n_estimators=params.get("n_estimators", 200),
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "xgboost":
        return XGBRegressor(
            max_depth=params.get("max_depth", 5),
            n_estimators=params.get("n_estimators", 200),
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(model_name)


# --------------------------------------------------------------------------- #
# Repeated Holdout (kronologis) & Random Split (kontrol negatif)
# --------------------------------------------------------------------------- #
def repeated_holdout(
    data: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str,
    params: dict,
    p80: float,
    n_repeats: int = 20,
    seeds: Iterable[int] = SEEDS,
) -> dict:
    """Repeated Holdout: 20 pengulangan blok kronologis kontinu acak.

    Untuk tiap pengulangan dan tiap seed, dataset harian bersih (berurutan)
    dibagi menjadi satu blok test kontinu acak (~20% hari) dan sisanya train,
    dengan menjaga urutan waktu (train = semua di luar blok test). Prediksi test
    memakai model yang di-fit pada train; metrik dilaporkan mean & std across
    semua (repeat x seed) untuk MAE/RMSE Overall.
    """
    cols = list(feature_cols)
    data = data.reset_index(drop=True)
    n = len(data)
    test_size = max(1, int(round(n * 0.2)))
    seed_list = list(seeds)
    rng = np.random.default_rng(seeds[0] if isinstance(seeds, (list, tuple)) else 42)

    mae_list, rmse_list = [], []
    for _ in range(n_repeats):
        start = int(rng.integers(0, n - test_size + 1))
        idx_test = np.arange(start, start + test_size)
        idx_train = np.setdiff1d(np.arange(n), idx_test)
        tr, te = data.iloc[idx_train], data.iloc[idx_test]
        X_tr, y_tr = tr[cols].to_numpy(float), tr["energy_kwh"].to_numpy(float)
        X_te, y_te = te[cols].to_numpy(float), te["energy_kwh"].to_numpy(float)
        scaler = StandardScaler().fit(X_tr)
        X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
        preds = np.zeros((len(seed_list), len(y_te)))
        for si, seed in enumerate(seed_list):
            m = _make_model(model_name, params, seed)
            m.fit(X_tr_s, y_tr)
            preds[si] = m.predict(X_te_s)
        pred = preds.mean(axis=0)
        mae_list.append(mean_absolute_error(y_te, pred))
        rmse_list.append(np.sqrt(mean_squared_error(y_te, pred)))

    return {
        "MAE_Overall_mean": float(np.mean(mae_list)),
        "MAE_Overall_std": float(np.std(mae_list)),
        "RMSE_Overall_mean": float(np.mean(rmse_list)),
        "RMSE_Overall_std": float(np.std(rmse_list)),
        "n_repeats": n_repeats,
        "n_seeds": len(seed_list),
    }


def random_split_control(
    data: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str,
    params: dict,
    p80: float,
    seeds: Iterable[int] = SEEDS,
) -> dict:
    """Skenario D: kontrol negatif Random Split (``shuffle=True``, 80:20).

    Sengaja melanggar kausalitas (data masa depan masuk train) untuk
    mengkuantifikasi bias optimistis (uji H2). Dilaporkan mean & std antar-seed.
    """
    from sklearn.model_selection import train_test_split

    cols = list(feature_cols)
    data = data.reset_index(drop=True)
    seed_list = list(seeds)
    metrics_list = []
    for seed in seed_list:
        tr, te = train_test_split(data, test_size=0.2, random_state=seed, shuffle=True)
        X_tr, y_tr = tr[cols].to_numpy(float), tr["energy_kwh"].to_numpy(float)
        X_te, y_te = te[cols].to_numpy(float), te["energy_kwh"].to_numpy(float)
        scaler = StandardScaler().fit(X_tr)
        m = _make_model(model_name, params, seed)
        m.fit(scaler.transform(X_tr), y_tr)
        pred = m.predict(scaler.transform(X_te))
        metrics_list.append(compute_metrics(y_te, pred, p80))

    keys = ["MAE_Overall", "RMSE_Overall", "R2_Overall", "MAE_Normal", "RMSE_Normal", "MAE_Peak", "RMSE_Peak"]
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metrics_list], dtype=float)
        out[f"{k}_mean"] = float(np.nanmean(vals))
        out[f"{k}_std"] = float(np.nanstd(vals))
    return out
