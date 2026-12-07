"""Single-entry reproducible training, validation, error-analysis, and prediction pipeline.

Usage (from repository root):
    python -m src.run
    python -m src.run --fast   # skips rolling/cold-start CV, runs primary holdout + final fit
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from . import features as F
    from . import models as M
    from . import validation as V
except ImportError:
    import features as F
    import models as M
    import validation as V

SEED = 42


def validate_submission_outputs(
    pred_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    template_path: Path,
) -> None:
    """Enforce the exact same format & value checks as score.py."""
    template = pd.read_csv(template_path)
    assert list(pred_df.columns) == ["load_id", "predicted_rate"], "Invalid prediction columns"
    assert len(pred_df) == 12_000, f"Expected 12,000 rows, got {len(pred_df)}"
    assert (pred_df["load_id"].astype(str) == template["load_id"].astype(str)).all(), "load_id order/set mismatch"
    assert pred_df["predicted_rate"].notna().all() and np.isfinite(pred_df["predicted_rate"]).all()
    assert (pred_df["predicted_rate"] > 0).all(), "Predictions must be strictly positive"

    expected_dec_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert list(dec_df.columns) == expected_dec_cols, "Invalid December columns"
    assert len(dec_df) == 31, f"Expected 31 December rows, got {len(dec_df)}"
    assert dec_df["predicted_rate"].notna().all() and np.isfinite(dec_df["predicted_rate"]).all()
    assert (dec_df["predicted_rate"] > 0).all(), "December predictions must be strictly positive"


def run_benchmark(train_flagged: pd.DataFrame, fast: bool = False) -> pd.DataFrame:
    """Evaluate the Baseline Ladder across Primary, Rolling, and Time+Cold-Start splits."""
    primary = V.primary_holdout(train_flagged)
    rolling = V.rolling_origin_splits(train_flagged)
    if fast:
        splits = [primary]
    else:
        time_cold = V.cold_start_folds(
            train_flagged,
            n_folds=3,
            n_cities=8,
            train_months=range(1, 9),
            val_months=(9, 10),
            seed=SEED,
            name_prefix="time_cold",
        )
        splits = [primary] + rolling[:-1] + time_cold

    ladder = [
        ("0_quote_signal_x_dist", M.predict_baseline_quote_signal),
        ("1_bucket_x_equip_median", M.predict_baseline_bucket_median),
        ("2_spline_ridge_with_trend", M.make_spline_predictor(include_time_trend=True, robust_trim=True, random_state=SEED)),
        ("3_hgbr_stationary_l1", M.make_hgbr_predictor(enriched=True, loss="absolute_error", trim_outliers_in_train=True, random_state=SEED)),
        ("4_hybrid_trend_hgbr", M.make_hybrid_predictor(include_time_trend=True, gbdt_loss="squared_error", trim_outliers_in_train=True, random_state=SEED)),
        ("5_dec_date_route_spline", M.make_spline_predictor(include_market_index=False, include_time_trend=False, robust_trim=True, random_state=SEED)),
    ]

    rows = []
    for name, fn in ladder:
        t0 = time.time()
        res = V.run_splits(fn, train_flagged, splits)
        p_all = res[(res["split"] == primary.name) & (res["group"] == "All rows")].iloc[0]
        p_core = res[(res["split"] == primary.name) & (res["group"] == "Clean core")].iloc[0]

        row = {
            "model": name,
            "prim_MAPE_%": p_all["MAPE_%"],
            "prim_MdAPE_%": p_all["MdAPE_%"],
            "prim_MAE": p_all["MAE"],
            "prim_RMSE": p_all["RMSE"],
            "prim_core_MAPE_%": p_core["MAPE_%"],
            "prim_core_RMSE": p_core["RMSE"],
        }
        if not fast:
            roll_sub = res[res["split"].str.startswith("rolling") | (res["split"] == primary.name)]
            cold_sub = res[res["split"].str.startswith("time_cold")]
            r_all = V.summarize_folds(roll_sub, group="All rows")
            r_core = V.summarize_folds(roll_sub, group="Clean core")
            c_all = V.summarize_folds(cold_sub, group="All rows")
            c_core = V.summarize_folds(cold_sub, group="Clean core")
            row.update({
                "roll_MAPE_%": r_all["MAPE_%_mean"],
                "roll_core_MAPE_%": r_core["MAPE_%_mean"],
                "roll_RMSE": r_all["RMSE_mean"],
                "cold_MAPE_%": c_all["MAPE_%_mean"],
                "cold_core_MAPE_%": c_core["MAPE_%_mean"],
            })
        row["elapsed_s"] = time.time() - t0
        rows.append(row)
        print(
            f"  [{name:25s}] prim MAPE={p_all['MAPE_%']:6.3f}% (core {p_core['MAPE_%']:5.3f}%, ${p_core['RMSE']:5.2f}) | "
            f"RMSE=${p_all['RMSE']:6.2f} [{row['elapsed_s']:.1f}s]",
            flush=True,
        )

    return pd.DataFrame(rows)


def run_error_analysis(train_flagged: pd.DataFrame, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Produce detailed error breakdowns on Primary Holdout (Jan-Aug -> Sep-Oct) for the winning model."""
    winner_fn = M.make_hybrid_predictor(
        include_time_trend=True, gbdt_loss="squared_error", trim_outliers_in_train=True, random_state=SEED
    )
    primary = V.primary_holdout(train_flagged)
    _, preds = V.run_split(winner_fn, train_flagged, primary)

    va = train_flagged.iloc[primary.val_idx].copy()
    va["pred"] = preds
    va["abs_err"] = (va["pred"] - va["posted_rate"]).abs()
    va["ape_%"] = 100.0 * va["abs_err"] / va["posted_rate"]
    va["pct_bias_%"] = 100.0 * (va["pred"] - va["posted_rate"]) / va["posted_rate"]
    va["dist_bucket"] = pd.cut(
        va["distance"],
        bins=[0, 200, 400, 600, 800, 1200, 2000, 5000],
        labels=["0-200", "200-400", "400-600", "600-800", "800-1200", "1200-2000", "2000+"],
    )

    core = va[~va["is_label_outlier"]]
    tables = {}
    for prefix, sub in [("all", va), ("core", core)]:
        tables[f"{prefix}_by_equipment"] = sub.groupby("equipment").agg(
            n=("ape_%", "size"),
            MAPE=("ape_%", "mean"),
            MdAPE=("ape_%", "median"),
            MAE=("abs_err", "mean"),
            RMSE=("abs_err", lambda s: np.sqrt((s**2).mean())),
            Med_Bias=("pct_bias_%", "median"),
        ).round(3)
        tables[f"{prefix}_by_distance"] = sub.groupby("dist_bucket", observed=True).agg(
            n=("ape_%", "size"),
            MAPE=("ape_%", "mean"),
            MdAPE=("ape_%", "median"),
            MAE=("abs_err", "mean"),
            RMSE=("abs_err", lambda s: np.sqrt((s**2).mean())),
        ).round(3)
        tables[f"{prefix}_by_month"] = sub.groupby("month").agg(
            n=("ape_%", "size"),
            MAPE=("ape_%", "mean"),
            MdAPE=("ape_%", "median"),
            MAE=("abs_err", "mean"),
            RMSE=("abs_err", lambda s: np.sqrt((s**2).mean())),
            Med_Bias=("pct_bias_%", "median"),
        ).round(3)

    # Save clean error-analysis plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    db_core = tables["core_by_distance"]
    db_all = tables["all_by_distance"]
    x = np.arange(len(db_core))
    w = 0.38
    axes[0].bar(x - w / 2, db_all["MAPE"], width=w, color="#D4442A", alpha=0.85, label="All rows (incl. 1.4% label outliers)")
    axes[0].bar(x + w / 2, db_core["MAPE"], width=w, color="#064A56", alpha=0.90, label="Clean core (98.5%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(db_core.index.astype(str), rotation=30)
    axes[0].set_ylabel("MAPE (%)")
    axes[0].set_title("Primary Holdout MAPE by Distance Bucket")
    axes[0].legend(fontsize=8.5)
    axes[0].spines[["top", "right"]].set_visible(False)

    eq_core = tables["core_by_equipment"]
    eq_all = tables["all_by_equipment"]
    xe = np.arange(len(eq_core))
    axes[1].bar(xe - w / 2, eq_all["MAPE"], width=w, color="#D4442A", alpha=0.85, label="All rows")
    axes[1].bar(xe + w / 2, eq_core["MAPE"], width=w, color="#064A56", alpha=0.90, label="Clean core")
    axes[1].set_xticks(xe)
    axes[1].set_xticklabels(eq_core.index.astype(str))
    axes[1].set_ylabel("MAPE (%)")
    axes[1].set_title("Primary Holdout MAPE by Equipment")
    axes[1].legend(fontsize=8.5)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "error_analysis.png", dpi=150)
    plt.close(fig)
    return tables


def save_december_comparison_plot(
    dec_df: pd.DataFrame,
    pred_date_route: np.ndarray,
    pred_main_val_mi: np.ndarray,
    out_dir: Path,
) -> None:
    """Save side-by-side comparison of Date+Route vs Market-Index-driven December curves."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=150)
    ax.plot(dec_df["date_dt"], pred_date_route, color="#064A56", lw=2.4, marker="o", ms=3.5,
            label="Date+Route Spline (no market_index — chart primary)")
    ax.plot(dec_df["date_dt"], pred_main_val_mi, color="#D4442A", lw=2.0, ls="--", marker="s", ms=3.0,
            label="Main Hybrid + validation.csv Dec market_index (reference)")
    ax.set_title("December 2025 Sensitivity: Date+Route Extrapolation vs. Observed Market Index", loc="left", fontweight="bold")
    ax.set_ylabel("Predicted rate ($)")
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "december_sensitivity.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freight Rate Prediction End-to-End Pipeline")
    parser.add_argument("--fast", action="store_true", help="Skip rolling and cold-start CV folds")
    args = parser.parse_args()

    root = F.find_root()
    out_dir = root / "outputs" / "modeling"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("  1. Loading & Cleaning Data")
    print("=" * 78)
    D = F.load_all(root)
    train, val, dec_raw, dec = D["train"], D["val"], D["dec_raw"], D["dec"]
    train_flagged = train.join(V.flag_label_outliers(train, random_state=SEED))
    print(f"Loaded train={train.shape}, val={val.shape}, dec={dec.shape}")

    print("\n" + "=" * 78)
    print("  2. Running Validation & Baseline Ladder")
    print("=" * 78)
    bench = run_benchmark(train_flagged, fast=args.fast)
    bench.to_csv(out_dir / "benchmark_ladder.csv", index=False)

    print("\n" + "=" * 78)
    print("  3. Error Analysis (Primary Holdout: Jan-Aug -> Sep-Oct)")
    print("=" * 78)
    ea_tables = run_error_analysis(train_flagged, out_dir)
    for k, tbl in ea_tables.items():
        tbl.to_csv(out_dir / f"error_{k}.csv")
    print("Core MAPE by Equipment:\n", ea_tables["core_by_equipment"].to_string())
    print("\nCore MAPE by Distance Bucket:\n", ea_tables["core_by_distance"].to_string())

    print("\n" + "=" * 78)
    print("  4. Refitting Final Models on All 48,000 Training Loads")
    print("=" * 78)
    main_fn = M.make_hybrid_predictor(
        include_time_trend=True, gbdt_loss="squared_error", trim_outliers_in_train=True, random_state=SEED
    )
    dec_fn = M.make_spline_predictor(
        include_market_index=False, include_time_trend=False, robust_trim=True, random_state=SEED
    )

    val_preds = main_fn(train, val)
    dec_preds_chart = dec_fn(train, dec)
    dec_preds_ref_mi = main_fn(train, dec)
    save_december_comparison_plot(dec, dec_preds_chart, dec_preds_ref_mi, out_dir)

    # Save validation_predictions.csv aligned with template
    template_path = F.find_data_file(root, "val").parent / "validation-predictions-template.csv"
    if not template_path.is_file():
        template_path = F.find_data_file(root, "val").parent / "validation_predictions_template.csv"
    template = pd.read_csv(template_path)
    pred_map = dict(zip(val["load_id"].astype(str), val_preds))
    sub_df = template[["load_id"]].copy()
    sub_df["predicted_rate"] = np.round(sub_df["load_id"].astype(str).map(pred_map).to_numpy(dtype=float), 2)

    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = np.round(dec_preds_chart, 2)

    validate_submission_outputs(sub_df, dec_out, template_path)

    sub_path = root / "validation_predictions.csv"
    dec_path = root / "december_predictions.csv"
    sub_df.to_csv(sub_path, index=False)
    dec_out.to_csv(dec_path, index=False)

    print(f"Saved {sub_path} ({len(sub_df):,} rows, mean=${sub_df['predicted_rate'].mean():,.2f}, "
          f"min=${sub_df['predicted_rate'].min():,.2f}, max=${sub_df['predicted_rate'].max():,.2f})")
    print(f"Saved {dec_path} (31 rows, mean=${dec_out['predicted_rate'].mean():,.2f}, "
          f"min=${dec_out['predicted_rate'].min():,.2f}, max=${dec_out['predicted_rate'].max():,.2f})")
    print(f"Saved modeling artifacts to {out_dir}")
    print("\nNext step: python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv")


if __name__ == "__main__":
    main()
