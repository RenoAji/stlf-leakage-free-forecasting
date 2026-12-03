"""Skrip utama eksperimen Minggu 3 (resolusi harian kWh/hari).

Menjalankan seluruh pipeline: agregasi harian + kebijakan missing + fitur kausal,
uji stasioneritas, tuning Validation, evaluasi Walk-Forward pada Test untuk
B0/B1/A/B/C, Repeated Holdout (C), Random Split kontrol negatif (D), lalu
menyimpan ``results/metrics.csv``, ``results/audit_and_stationarity.json``, dan
5 grafik 300 dpi di ``figures/``.

Jalankan: ``python -m src.run_experiments`` (environment ``stlf``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import evaluation as ev
from . import preprocessing as pp

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

MODELS = ["ridge", "random_forest", "xgboost"]
MODEL_LABEL = {"ridge": "Ridge", "random_forest": "RandomForest", "xgboost": "XGBoost"}


def _clean(feat: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return feat[feat["is_valid_target"] & feat[cols].notna().all(axis=1)]


def _fmt(mean: float, std: float | None) -> str:
    return f"{mean:.4f}" if std is None else f"{mean:.4f} ± {std:.4f}"


def main() -> int:
    print("=" * 78)
    print("EKSPERIMEN STLF MINGGU 3 — RESOLUSI HARIAN kWh/hari")
    print("=" * 78)

    # 1. Muat & partisi kronologis SEBELUM imputasi ---------------------------
    raw = pp.load_raw()
    parts = pp.partition_raw(raw)
    print("\n[1] Partisi kronologis (sebelum imputasi):")
    for n, p in parts.items():
        print(f"    {n:>10}: {p.index.min()} .. {p.index.max()}  ({len(p):,} baris)")

    # 2. Sensitivitas ambang X% (Train -> Validation) -------------------------
    x_best, sens_tbl = pp.sensitivity_threshold(parts)
    print(f"\n[2] Uji sensitivitas ambang missing X%: terpilih X = {x_best}%")
    print(sens_tbl.to_string(index=False))

    # 3. Agregasi harian + fitur per partisi ---------------------------------
    daily = {n: pp.impute_and_aggregate(p, x_best) for n, p in parts.items()}
    feats = {
        n: {s: pp.build_features(d, s) for s in ["A", "B", "C"]}
        for n, d in daily.items()
    }

    def clean(scenario: str, part: str) -> pd.DataFrame:
        return _clean(feats[part][scenario], pp.feature_columns(scenario))

    train_c, val_c, test_c = clean("C", "train"), clean("C", "validation"), clean("C", "test")
    y_train_clean = train_c["energy_kwh"].to_numpy(float)
    print(
        f"\n[3] Hari bersih (valid, fitur lengkap): "
        f"Train={len(train_c)}  Val={len(val_c)}  Test={len(test_c)}"
    )

    # 4. Stasioneritas & P80 --------------------------------------------------
    stat = ev.stationarity_tests(y_train_clean)
    p80 = ev.compute_p80(y_train_clean)
    print(f"\n[4] Stasioneritas y_train (n={len(y_train_clean)}):")
    print(
        f"    ADF : stat={stat['adf']['statistic']:.4f}  p={stat['adf']['pvalue']:.4f}  "
        f"-> {'stasioner' if stat['adf']['is_stationary'] else 'tidak stasioner'}"
    )
    print(
        f"    KPSS: stat={stat['kpss']['statistic']:.4f}  p={stat['kpss']['pvalue']:.4f}  "
        f"-> {'stasioner' if stat['kpss']['is_stationary'] else 'tidak stasioner'}"
    )
    print(f"    Kesimpulan: {stat['conclusion']}")
    print(f"    P80 (peak threshold, dari y_train): {p80:.4f} kWh/hari")

    # 5. Tuning ringan pada Validation ---------------------------------------
    print("\n[5] Tuning hyperparameter ringan (hanya Validation):")
    best_params: dict[str, dict] = {}
    tuning_log = {}
    for scen in ["A", "B", "C"]:
        tr = clean(scen, "train")
        va = clean(scen, "validation")
        cols = pp.feature_columns(scen)
        for m in MODELS:
            params, mae = ev.tune_validation(tr, va, cols, m)
            best_params[(scen, m)] = params
            tuning_log[f"{scen}_{m}"] = {"params": params, "val_mae": mae}
            print(f"    Skenario {scen} · {MODEL_LABEL[m]:<13} {params}  (MAE_val={mae:.4f})")

    # 6. Walk-Forward pada Test: B0, B1, A, B, C -----------------------------
    print("\n[6] Walk-Forward Validation (expanding window) pada Test:")
    metrics_rows: list[dict] = []
    predictions: dict[str, dict] = {}

    history = train_c  # data valid hingga t-1 untuk titik uji pertama

    # B0 Naif t-1 & B1 Seasonal Naif t-7
    for name, lag in [("B0_Naive_t1", 1), ("B1_SeasonalNaive_t7", 7)]:
        pred, _, dates = ev.walk_forward_baseline(history, test_c, lag)
        yt = test_c["energy_kwh"].to_numpy(float)
        met = ev.compute_metrics(yt, pred, p80)
        metrics_rows.append({"scenario": name, "model": name, "n_test": len(yt), **met, "_std": None})
        predictions[name] = {"dates": dates, "actual": yt, "pred": pred}

    for scen in ["A", "B", "C"]:
        cols = pp.feature_columns(scen)
        tr = clean(scen, "train")
        te = clean(scen, "test")
        yt = te["energy_kwh"].to_numpy(float)
        for m in MODELS:
            params = best_params[(scen, m)]
            seeds = ev.SEEDS if m in {"random_forest", "xgboost"} else None
            pred, per_seed, dates = ev.walk_forward_expanding(
                tr, te, cols, lambda s, m=m, p=params: ev._make_model(m, p, s), seeds=seeds
            )
            met = ev.compute_metrics(yt, pred, p80)
            std = None
            if per_seed is not None:
                seed_maes = [
                    ev.compute_metrics(yt, per_seed[i], p80)["MAE_Overall"]
                    for i in range(per_seed.shape[0])
                ]
                std = float(np.std(seed_maes))
            metrics_rows.append(
                {
                    "scenario": f"{scen}_{MODEL_LABEL[m]}",
                    "model": MODEL_LABEL[m],
                    "n_test": len(yt),
                    **met,
                    "_std": std,
                }
            )
            predictions[f"{scen}_{m}"] = {"dates": dates, "actual": yt, "pred": pred}
            print(f"    {scen} · {MODEL_LABEL[m]:<13} MAE={met['MAE_Overall']:.4f}"
                  + (f" ± {std:.4f}" if std is not None else ""))

    # Model terbaik Skenario C (berdasarkan MAE Overall pada Test di antara C)
    c_rows = [r for r in metrics_rows if r["scenario"].startswith("C_") and r["model"] != "B1_SeasonalNaive_t7"]
    best_c = min(c_rows, key=lambda r: r["MAE_Overall"])
    best_c_model = {v: k for k, v in MODEL_LABEL.items()}[best_c["model"]]
    print(f"\n    Model terbaik Skenario C: {best_c['model']} (MAE={best_c['MAE_Overall']:.4f})")

    # 7. Repeated Holdout (C) ------------------------------------------------
    cols_c = pp.feature_columns("C")
    rh = ev.repeated_holdout(
        _all_clean_c(feats, "C", daily),
        cols_c,
        best_c_model,
        best_params[("C", best_c_model)],
        p80,
        n_repeats=20,
        seeds=ev.SEEDS,
    )
    print(f"\n[7] Repeated Holdout C ({best_c['model']}, 20 repeat x 5 seed): "
          f"MAE={rh['MAE_Overall_mean']:.4f} ± {rh['MAE_Overall_std']:.4f}")
    metrics_rows.append(
        {
            "scenario": f"C_RepeatedHoldout_{best_c['model']}",
            "model": best_c["model"],
            "n_test": rh["n_repeats"] * rh["n_seeds"],
            "MAE_Overall": rh["MAE_Overall_mean"],
            "RMSE_Overall": rh["RMSE_Overall_mean"],
            "R2_Overall": np.nan,
            "MAE_Normal": np.nan, "RMSE_Normal": np.nan,
            "MAE_Peak": np.nan, "RMSE_Peak": np.nan,
            "_std": rh["MAE_Overall_std"],
        }
    )

    # 8. Skenario D: Random Split kontrol negatif ----------------------------
    print("\n[8] Skenario D: kontrol negatif Random Split (shuffle=True, 80:20):")
    full_c = _all_clean_c(feats, "C", daily)
    d_metrics = {}
    for m in MODELS:
        res = ev.random_split_control(full_c, cols_c, m, best_params[("C", m)], p80, ev.SEEDS)
        d_metrics[m] = res
        metrics_rows.append(
            {
                "scenario": f"D_RandomSplit_{MODEL_LABEL[m]}",
                "model": MODEL_LABEL[m],
                "n_test": int(round(len(full_c) * 0.2)),
                "MAE_Overall": res["MAE_Overall_mean"],
                "RMSE_Overall": res["RMSE_Overall_mean"],
                "R2_Overall": res["R2_Overall_mean"],
                "MAE_Normal": res["MAE_Normal_mean"], "RMSE_Normal": res["RMSE_Normal_mean"],
                "MAE_Peak": res["MAE_Peak_mean"], "RMSE_Peak": res["RMSE_Peak_mean"],
                "_std": res["MAE_Overall_std"],
            }
        )
        print(f"    D · {MODEL_LABEL[m]:<13} MAE={res['MAE_Overall_mean']:.4f} ± {res['MAE_Overall_std']:.4f}")

    # 9. Simpan metrics.csv ---------------------------------------------------
    metrics_df = pd.DataFrame(metrics_rows)
    cols_out = ["scenario", "model", "n_test", "MAE_Overall", "RMSE_Overall", "R2_Overall",
                "MAE_Normal", "RMSE_Normal", "MAE_Peak", "RMSE_Peak"]
    metrics_df["MAE_std"] = metrics_df["_std"]
    metrics_df = metrics_df[cols_out + ["MAE_std"]]
    metrics_df.to_csv(RESULTS / "metrics.csv", index=False)
    print(f"\n[9] Tersimpan: {RESULTS / 'metrics.csv'}")

    # 10. Uji hipotesis H1 & H2 ----------------------------------------------
    # H1: model terbaik Skenario C mengungguli B1 Seasonal Naive (MAE lebih rendah).
    b1_row = next(r for r in metrics_rows if r["scenario"] == "B1_SeasonalNaive_t7")
    h1 = {
        "description": "H1: model terbaik Skenario C (walk-forward) mengungguli Seasonal Naive y_{t-7}.",
        "best_C_model": best_c["model"],
        "best_C_MAE": float(best_c["MAE_Overall"]),
        "B1_MAE": float(b1_row["MAE_Overall"]),
        "C_beats_B1": bool(best_c["MAE_Overall"] < b1_row["MAE_Overall"]),
        "MAE_reduction_pct": float(
            (b1_row["MAE_Overall"] - best_c["MAE_Overall"]) / b1_row["MAE_Overall"] * 100.0
        ),
    }
    # H2: Random Split (D) menghasilkan galat optimistis vs kronologis (C).
    c_overall = {r["model"]: r for r in metrics_rows
                 if r["scenario"].startswith("C_") and r["model"] in MODEL_LABEL.values()
                 and "RepeatedHoldout" not in r["scenario"]}
    h2 = {
        "description": "H2: Random Split (D) menghasilkan MAE optimistis vs kronologis (C).",
        "per_model": {},
    }
    for m in MODELS:
        lab = MODEL_LABEL[m]
        if lab not in c_overall:
            continue
        c_mae = float(c_overall[lab]["MAE_Overall"])
        d_mae = float(d_metrics[m]["MAE_Overall_mean"])
        h2["per_model"][lab] = {
            "C_chronological_MAE": c_mae,
            "D_random_split_MAE": d_mae,
            "optimism_abs": float(c_mae - d_mae),
            "optimism_pct": float((c_mae - d_mae) / c_mae * 100.0) if c_mae else np.nan,
            "D_more_optimistic": bool(d_mae < c_mae),
        }

    # 11. Simpan audit & stationarity JSON ------------------------------------
    audit = {
        "config": {
            "resolution": "daily kWh/day",
            "partitions": pp.PARTITION_BOUNDS,
            "threshold_X_pct_selected": x_best,
            "threshold_candidates_pct": [5.0, 10.0, 20.0],
            "seeds": ev.SEEDS,
            "n_days_clean": {
                "train": int(len(train_c)),
                "validation": int(len(val_c)),
                "test": int(len(test_c)),
            },
        },
        "stationarity": stat,
        "p80_daily_kwh": p80,
        "threshold_sensitivity": sens_tbl.to_dict(orient="records"),
        "tuning_validation": tuning_log,
        "hypotheses": {"H1": h1, "H2": h2},
    }
    with open(RESULTS / "audit_and_stationarity.json", "w") as f:
        json.dump(audit, f, indent=2)
    print(f"[11] Tersimpan: {RESULTS / 'audit_and_stationarity.json'}")

    # 12. Grafik --------------------------------------------------------------
    _make_figures(daily, train_c, val_c, test_c, feats, best_c, best_c_model, predictions,
                  d_metrics, p80)
    print(f"[12] Grafik tersimpan di: {FIGURES}")

    # 13. Ringkasan terminal --------------------------------------------------
    _print_summary(stat, x_best, p80, metrics_df, h1, h2)
    return 0


def _all_clean_c(feats: dict, scenario: str, daily: dict) -> pd.DataFrame:
    """Gabungkan seluruh hari bersih (train+val+test) untuk Repeated Holdout & D.

    Dipakai hanya oleh prosedur yang MENGHORMATI atau sengaja MELANGGAR urutan
    waktu untuk tujuan kontrol negatif; tidak dipakai untuk pelaporan Test utama.
    """
    cols = pp.feature_columns(scenario)
    frames = [_clean(feats[n][scenario], cols) for n in ["train", "validation", "test"]]
    out = pd.concat(frames)
    return out.reset_index().rename(columns={"index": "date"})


def _make_figures(daily, train_c, val_c, test_c, feats, best_c, best_c_model,
                  predictions, d_metrics, p80):
    plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300, "font.size": 9})

    # fig01: profil harian + blok missing
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for name, color in [("train", "#1f77b4"), ("validation", "#ff7f0e"), ("test", "#2ca02c")]:
        d = daily[name]
        ax.plot(d.index, d["energy_kwh"], color=color, lw=0.7, label=name.capitalize())
    for name in ["train", "validation", "test"]:
        d = daily[name]
        bad = d[~d["is_valid_target"]]
        ax.scatter(bad.index, bad["energy_kwh"], color="red", s=14, zorder=5,
                   label="Dropped (missing>X%)" if name == "train" else None)
    ax.axhline(p80, color="k", ls="--", lw=1, label=f"P80={p80:.2f}")
    ax.set_title("Profil energi harian (kWh/hari) per partisi + blok missing")
    ax.set_ylabel("kWh/hari")
    ax.legend(ncol=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig01_daily_kwh_and_missing_blocks.png")
    plt.close(fig)

    # fig02: ACF & PACF
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    y = train_c["energy_kwh"].to_numpy(float)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6))
    plot_acf(y, lags=40, ax=axes[0])
    axes[0].set_title("ACF energi harian y_train")
    plot_pacf(y, lags=40, ax=axes[1], method="ywm")
    axes[1].set_title("PACF energi harian y_train")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig02_stationarity_acf_pacf.png")
    plt.close(fig)

    # fig03: walk-forward aktual vs prediksi (best C & B1)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    key_c = f"C_{best_c_model}"
    pc = predictions[key_c]
    pb1 = predictions["B1_SeasonalNaive_t7"]
    ax.plot(pc["dates"], pc["actual"], color="k", lw=1.1, label="Aktual")
    ax.plot(pc["dates"], pc["pred"], color="#1f77b4", lw=1.0,
            label=f"C {MODEL_LABEL[best_c_model]} (pred)")
    ax.plot(pb1["dates"], pb1["pred"], color="#d62728", lw=0.9, alpha=0.8,
            label="B1 Seasonal Naive (pred)")
    ax.set_title("Walk-Forward Test: aktual vs prediksi (Skenario C terbaik & B1)")
    ax.set_ylabel("kWh/hari")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig03_walkforward_actual_vs_pred.png")
    plt.close(fig)

    # fig04: residual + MAE/RMSE Normal vs Peak
    resid = pc["actual"] - pc["pred"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(resid, bins=50, color="#1f77b4", alpha=0.8)
    axes[0].axvline(0, color="k", ls="--")
    axes[0].set_title(f"Distribusi residual — C {MODEL_LABEL[best_c_model]}")
    axes[0].set_xlabel("residual (kWh/hari)")
    labels = ["MAE_Normal", "MAE_Peak", "RMSE_Normal", "RMSE_Peak"]
    vals = [best_c[l] for l in labels]
    colors = ["#2ca02c", "#d62728", "#2ca02c", "#d62728"]
    axes[1].bar(range(4), vals, color=colors, alpha=0.85)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=8)
    axes[1].set_title(f"Galat Normal (<=P80) vs Peak (>P80)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig04_residual_and_peak_demand_error.png")
    plt.close(fig)

    # fig05: kronologis (C) vs random split (D) — bias H2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    c_mae = [best_c["MAE_Overall"] if m == best_c_model else np.nan for m in MODELS]
    # gunakan MAE kronologis per model dari predictions
    c_vals, d_vals, labels = [], [], []
    for m in MODELS:
        lab = MODEL_LABEL[m]
        key = f"C_{m}"
        if key in predictions:
            cmae = float(np.mean(np.abs(predictions[key]["actual"] - predictions[key]["pred"])))
            c_vals.append(cmae)
            d_vals.append(d_metrics[m]["MAE_Overall_mean"])
            labels.append(lab)
    xpos = np.arange(len(labels))
    ax.bar(xpos - 0.2, c_vals, width=0.4, label="C Kronologis (walk-forward)", color="#1f77b4")
    ax.bar(xpos + 0.2, d_vals, width=0.4, label="D Random Split (shuffle)", color="#ff7f0e")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE Overall (kWh/hari)")
    ax.set_title("Bias Optimistis: Kronologis (C) vs Random Split (D) — uji H2")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig05_chronological_vs_random_split_bias.png")
    plt.close(fig)


def _print_summary(stat, x_best, p80, metrics_df, h1, h2):
    print("\n" + "=" * 78)
    print("RINGKASAN AKHIR")
    print("=" * 78)
    print(f"ADF : p={stat['adf']['pvalue']:.4f} (stat={stat['adf']['statistic']:.4f}) -> "
          f"{'stasioner' if stat['adf']['is_stationary'] else 'tidak stasioner'}")
    print(f"KPSS: p={stat['kpss']['pvalue']:.4f} (stat={stat['kpss']['statistic']:.4f}) -> "
          f"{'stasioner' if stat['kpss']['is_stationary'] else 'tidak stasioner'}")
    print(f"Kesimpulan stasioneritas: {stat['conclusion']}")
    print(f"Ambang X terpilih: {x_best}%  |  P80: {p80:.4f} kWh/hari")
    print(f"H1 (C beats B1): {h1['C_beats_B1']} (reduksi MAE {h1['MAE_reduction_pct']:.2f}%)")
    for lab, d in h2["per_model"].items():
        print(f"H2 {lab}: C={d['C_chronological_MAE']:.4f} vs D={d['D_random_split_MAE']:.4f} "
              f"(optimisme {d['optimism_pct']:.1f}%)")
    print("\nTABEL METRIK LENGKAP:")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", lambda v: f"{v:.4f}"):
        print(metrics_df.to_string(index=False))
    print("=" * 78)


if __name__ == "__main__":
    sys.exit(main())
