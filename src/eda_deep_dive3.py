"""
Deep-Dive EDA Part 3: Uncovering `quote_signal` Regime Shifts,
Daily Dynamics, True Rate Physics, and Outlier Structure
==============================================================
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

train = pd.read_csv(DATA / "train-test.csv")
val   = pd.read_csv(DATA / "validation.csv")
train["date_dt"] = pd.to_datetime(train["date"])
val["date_dt"]   = pd.to_datetime(val["date"])

train["rpm"] = train["posted_rate"] / train["distance"]
train["qs_pred"] = train["quote_signal"] * train["distance"]
train["ratio_to_qs"] = train["posted_rate"] / train["qs_pred"]

print("="*75)
print("1. DAILY TIME SERIES OF quote_signal, rpm, ratio_to_qs (FINDING REGIME WINDOWS)")
print("="*75)
daily = train.groupby("date_dt").agg(
    n=("posted_rate", "size"),
    med_rpm=("rpm", "median"),
    mean_rpm=("rpm", "mean"),
    med_qs=("quote_signal", "median"),
    mean_qs=("quote_signal", "mean"),
    med_ratio=("ratio_to_qs", "median"),
    p25_ratio=("ratio_to_qs", lambda s: s.quantile(0.25)),
    p75_ratio=("ratio_to_qs", lambda s: s.quantile(0.75)),
    pct_exact=("ratio_to_qs", lambda s: ((s >= 0.98) & (s <= 1.02)).mean() * 100),
    mean_mi=("market_index", "mean"),
)
# Find dates where pct_exact < 30% vs >= 30%
print(f"Total train days: {len(daily)}")
print(f"Days with pct_exact (>=30% within ±2% of qs*dist): {(daily['pct_exact'] >= 30).sum()}")
print(f"Days with pct_exact (<30% within ±2% of qs*dist): {(daily['pct_exact'] < 30).sum()}")

# Print contiguous date runs where pct_exact < 30% vs >= 30%
daily["regime"] = np.where(daily["pct_exact"] >= 30, "EXACT_QS", "SHIFTED_QS")
daily["run_id"] = (daily["regime"] != daily["regime"].shift()).cumsum()
runs = daily.groupby(["run_id", "regime"]).agg(
    start=("med_rpm", lambda s: s.index.min().strftime("%Y-%m-%d")),
    end=("med_rpm", lambda s: s.index.max().strftime("%Y-%m-%d")),
    days=("n", "size"),
    avg_pct_exact=("pct_exact", "mean"),
    avg_med_ratio=("med_ratio", "mean"),
    avg_med_qs=("med_qs", "mean"),
    avg_med_rpm=("med_rpm", "mean"),
    avg_mi=("mean_mi", "mean"),
).round(3)
print("\nContiguous date regimes for quote_signal accuracy:")
print(runs.to_string())

print("\n" + "="*75)
print("2. WHAT IS DIFFERENT INSIDE EXACT_QS vs SHIFTED_QS DAYS?")
print("="*75)
train = train.merge(daily[["regime"]], left_on="date_dt", right_index=True)
for reg in ["EXACT_QS", "SHIFTED_QS"]:
    sub = train[train["regime"] == reg]
    print(f"\n--- Regime: {reg} (n={len(sub)}) ---")
    print("  ratio_to_qs quantiles:", sub["ratio_to_qs"].quantile([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(4).to_dict())
    print("  By equipment (median ratio_to_qs, mean qs, mean rpm):")
    print(sub.groupby("equipment").agg(
        n=("posted_rate", "size"),
        med_qs=("quote_signal", "median"),
        med_rpm=("rpm", "median"),
        med_ratio=("ratio_to_qs", "median"),
        pct_exact=("ratio_to_qs", lambda s: ((s >= 0.98) & (s <= 1.02)).mean()*100),
    ).round(4).to_string())

print("\n" + "="*75)
print("3. CHECK VALIDATION quote_signal DAILY STATS (IS THERE ANY SHIFT IN NOV-DEC?)")
print("="*75)
val_daily = val.groupby("date_dt").agg(
    n=("load_id", "size"),
    mean_qs=("quote_signal", "mean"),
    med_qs=("quote_signal", "median"),
    std_qs=("quote_signal", "std"),
    p10_qs=("quote_signal", lambda s: s.quantile(0.1)),
    p90_qs=("quote_signal", lambda s: s.quantile(0.9)),
    mean_mi=("market_index", "mean"),
)
print("Val daily summary across all 61 days:")
print(val_daily.describe().round(4).to_string())

# Print weekly summary of val quote_signal & market_index
val["week"] = val["date_dt"].dt.to_period("W")
print("\nVal weekly quote_signal & market_index:")
print(val.groupby("week").agg(
    n=("load_id", "size"),
    med_qs=("quote_signal", "median"),
    std_qs=("quote_signal", "std"),
    mean_mi=("market_index", "mean"),
).round(4).to_string())

# Also check train weekly quote_signal & market_index & rpm
train["week"] = train["date_dt"].dt.to_period("W")
print("\nTrain weekly quote_signal, rpm, med_ratio, pct_exact, market_index:")
print(train.groupby("week").agg(
    med_qs=("quote_signal", "median"),
    std_qs=("quote_signal", "std"),
    med_rpm=("rpm", "median"),
    med_ratio=("ratio_to_qs", "median"),
    pct_exact=("ratio_to_qs", lambda s: ((s >= 0.98) & (s <= 1.02)).mean()*100),
    mean_mi=("market_index", "mean"),
).round(3).to_string())

print("\n" + "="*75)
print("4. INSPECTING ROWS IN EXACT_QS DAYS WHERE ratio_to_qs IS NOT 1.0")
print("="*75)
ex = train[train["regime"] == "EXACT_QS"]
print(f"In EXACT_QS days: within [0.98, 1.02]: {((ex['ratio_to_qs'] >= 0.98) & (ex['ratio_to_qs'] <= 1.02)).mean()*100:.2f}%")
print(f"In EXACT_QS days: < 0.98: {(ex['ratio_to_qs'] < 0.98).mean()*100:.2f}%, > 1.02: {(ex['ratio_to_qs'] > 1.02).mean()*100:.2f}%")
print("\nIn EXACT_QS days, breakdown by equipment of ratio_to_qs quantiles:")
print(ex.groupby("equipment")["ratio_to_qs"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().round(4).to_string())

print("\nIn EXACT_QS days, breakdown by distance bin of ratio_to_qs quantiles:")
ex_bins = pd.cut(ex["distance"], [0, 150, 300, 500, 1000, 2000, 4000])
print(ex.groupby(ex_bins, observed=True)["ratio_to_qs"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().round(4).to_string())

print("\n" + "="*75)
print("5. WHAT DRIVES TRUE RATE PER MILE (IGNORING quote_signal)?")
print("="*75)
# Fit a quick linear/tree probe on log(rpm) WITHOUT quote_signal to see R^2 and top drivers
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_percentage_error

# Exclude extreme outlier rows just to see underlying signal R^2 cleanly, and also check full
tr_sub = train[train["date_dt"] < "2025-09-01"].copy()
va_sub = train[train["date_dt"] >= "2025-09-01"].copy()

for df_ in [tr_sub, va_sub]:
    df_["log_dist"] = np.log(df_["distance"])
    df_["clean_wt"] = df_["weight"].abs()
    df_["dow"] = df_["date_dt"].dt.dayofweek
    df_["month"] = df_["date_dt"].dt.month
    df_["equip_code"] = df_["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2})

base_feats = ["distance", "log_dist", "clean_wt", "equip_code", "pickup_lat", "pickup_lon",
              "delivery_lat", "delivery_lon", "dow", "month"]

for label, feats in [
    ("No market_index, No quote_signal (like Dec chart)", base_feats),
    ("+ market_index (no quote_signal)", base_feats + ["market_index"]),
    ("+ market_index + quote_signal", base_feats + ["market_index", "quote_signal"]),
]:
    m = HistGradientBoostingRegressor(max_iter=200, random_state=42, categorical_features=["equip_code"])
    m.fit(tr_sub[feats], np.log(tr_sub["rpm"]))
    pred_rpm = np.exp(m.predict(va_sub[feats]))
    pred_rate = pred_rpm * va_sub["distance"]
    mape = mean_absolute_percentage_error(va_sub["posted_rate"], pred_rate) * 100
    rmse = np.sqrt(np.mean((va_sub["posted_rate"] - pred_rate) ** 2))
    r2_log = r2_score(np.log(va_sub["posted_rate"]), np.log(pred_rate))
    print(f"  {label:52s} | MAPE: {mape:6.2f}% | RMSE: ${rmse:7.2f} | R2(log rate): {r2_log:.4f}")
