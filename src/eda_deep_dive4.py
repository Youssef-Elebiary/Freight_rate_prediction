"""
Deep-Dive EDA Part 4: Dissecting `quote_signal` by Month (1..12)
and Reverse-Engineering True Freight Rate Drivers & Label Noise
===================================================================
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

train["month"] = train["date_dt"].dt.month
val["month"]   = val["date_dt"].dt.month
train["rpm"]   = train["posted_rate"] / train["distance"]
train["ratio_to_qs"] = train["posted_rate"] / (train["quote_signal"] * train["distance"])

print("="*80)
print("1. MONTH-BY-MONTH ANATOMY OF `quote_signal` (MONTHS 1-10 TRAIN, 11-12 VAL)")
print("="*80)
rows = []
for name, d in [("Train", train), ("Val", val)]:
    for m, g in d.groupby("month"):
        # Check quote_signal by equipment, corr with distance, corr with market_index, corr with lat/lon, corr with weight
        eq_means = g.groupby("equipment")["quote_signal"].mean().to_dict()
        row = {
            "split": name,
            "month": m,
            "n": len(g),
            "qs_mean": g["quote_signal"].mean(),
            "qs_std": g["quote_signal"].std(),
            "qs_DV": eq_means.get("Dry Van", np.nan),
            "qs_FB": eq_means.get("Flatbed", np.nan),
            "qs_RF": eq_means.get("Reefer", np.nan),
            "corr_qs_logdist": g["quote_signal"].corr(np.log(g["distance"])),
            "corr_qs_mi": g["quote_signal"].corr(g["market_index"]),
            "corr_qs_wt": g["quote_signal"].corr(g["weight"].abs()),
            "corr_qs_rpm": g["quote_signal"].corr(g["rpm"]) if "rpm" in g else np.nan,
            "pct_exact_2pct": ((g["ratio_to_qs"] >= 0.98) & (g["ratio_to_qs"] <= 1.02)).mean()*100 if "ratio_to_qs" in g else np.nan,
        }
        rows.append(row)

anatomy = pd.DataFrame(rows)
print(anatomy.round(4).to_string(index=False))

print("\n" + "="*80)
print("2. WHAT ABOUT `posted_rate` AND `rpm` MONTH-BY-MONTH IN TRAIN?")
print("="*80)
rpm_rows = []
for m, g in train.groupby("month"):
    eq_rpm = g.groupby("equipment")["rpm"].median().to_dict()
    rpm_rows.append({
        "month": m,
        "rpm_med": g["rpm"].median(),
        "rpm_mean": g["rpm"].mean(),
        "rpm_DV": eq_rpm["Dry Van"],
        "rpm_FB": eq_rpm["Flatbed"],
        "rpm_RF": eq_rpm["Reefer"],
        "corr_rpm_logdist": g["rpm"].corr(np.log(g["distance"])),
        "corr_rpm_mi": g["rpm"].corr(g["market_index"]),
        "corr_rpm_wt": g["rpm"].corr(g["weight"].abs()),
        "mi_mean": g["market_index"].mean(),
    })
print(pd.DataFrame(rpm_rows).round(4).to_string(index=False))

print("\n" + "="*80)
print("3. CHECKING `quote_signal` RESIDUALS IN MONTHS 4,5,7,8,10 & 11,12")
print("="*80)
# Wait: in month 8, corr_qs_logdist vs corr_qs_rpm? Let's inspect what quote_signal actually equals in month 4,5,7,8,10!
# Fit a quick RF/GBM predicting quote_signal from all other features (excluding posted_rate) in Month 1 vs Month 4 vs Month 8 vs Month 11!
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

for m_label, df_m in [
    ("Train M1-3 (EXACT)", train[train["month"].isin([1,2,3])]),
    ("Train M4-5 (SHIFTED)", train[train["month"].isin([4,5])]),
    ("Train M6 (EXACT)", train[train["month"] == 6]),
    ("Train M7 (SHIFTED)", train[train["month"] == 7]),
    ("Train M8 (SHIFTED-AUG)", train[train["month"] == 8]),
    ("Train M9 (EXACT)", train[train["month"] == 9]),
    ("Train M10 (SHIFTED)", train[train["month"] == 10]),
    ("Val M11 (NOV)", val[val["month"] == 11]),
    ("Val M12 (DEC)", val[val["month"] == 12]),
]:
    d = df_m.copy()
    d["log_dist"] = np.log(d["distance"])
    d["clean_wt"] = d["weight"].abs()
    d["dow"] = d["date_dt"].dt.dayofweek
    d["eq"] = d["equipment"].map({"Dry Van":0, "Flatbed":1, "Reefer":2})
    feats = ["distance", "log_dist", "clean_wt", "eq", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "dow"]
    n_tr = int(len(d) * 0.7)
    mod = HistGradientBoostingRegressor(max_iter=100, random_state=42, categorical_features=["eq"])
    mod.fit(d[feats].iloc[:n_tr], d["quote_signal"].iloc[:n_tr])
    pred = mod.predict(d[feats].iloc[n_tr:])
    r2_qs = r2_score(d["quote_signal"].iloc[n_tr:], pred)
    print(f"  {m_label:24s} | n={len(d):5d} | Predictability R2 of quote_signal from features: {r2_qs:7.4f}")

print("\n" + "="*80)
print("4. ARE THE ~1.5% EXTREME OUTLIERS IN `posted_rate` PREDICTABLE OR PURE NOISE?")
print("="*80)
# First compute an out-of-fold baseline model WITHOUT quote_signal across all train to inspect residuals
d = train.copy()
d["log_dist"] = np.log(d["distance"])
d["clean_wt"] = d["weight"].abs()
d["dow"] = d["date_dt"].dt.dayofweek
d["doy"] = d["date_dt"].dt.dayofyear
d["eq"] = d["equipment"].map({"Dry Van":0, "Flatbed":1, "Reefer":2})
feats = ["distance", "log_dist", "clean_wt", "eq", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "dow", "doy"]

from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=False)
oof = np.zeros(len(d))
for tr_idx, va_idx in kf.split(d):
    m = HistGradientBoostingRegressor(max_iter=200, random_state=42, categorical_features=["eq"])
    m.fit(d[feats].iloc[tr_idx], np.log(d["rpm"].iloc[tr_idx]))
    oof[va_idx] = np.exp(m.predict(d[feats].iloc[va_idx])) * d["distance"].iloc[va_idx]

d["model_pred"] = oof
d["model_ratio"] = d["posted_rate"] / d["model_pred"]
d["model_log_err"] = np.log(d["posted_rate"]) - np.log(d["model_pred"])

print("Model (WITHOUT quote_signal) ratio posted_rate / pred quantiles:")
for q in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]:
    print(f"  q={q:5.3f}: {d['model_ratio'].quantile(q):.4f}")

# Compare outlier rate inside EXACT_QS vs SHIFTED_QS using the model WITHOUT quote_signal!
print("\nExtreme model_ratio (<0.5 or >2.0) by regime:")
print("  EXACT_QS   (<0.5): {:.3f}% | (>2.0): {:.3f}%".format(
    (d.loc[d["month"].isin([1,2,3,6,9]), "model_ratio"] < 0.5).mean()*100,
    (d.loc[d["month"].isin([1,2,3,6,9]), "model_ratio"] > 2.0).mean()*100,
))
print("  SHIFTED_QS (<0.5): {:.3f}% | (>2.0): {:.3f}%".format(
    (d.loc[d["month"].isin([4,5,7,8,10]), "model_ratio"] < 0.5).mean()*100,
    (d.loc[d["month"].isin([4,5,7,8,10]), "model_ratio"] > 2.0).mean()*100,
))

# Look at rows where model_ratio > 2.5 or < 0.4!
ext_hi = d[d["model_ratio"] > 2.5]
ext_lo = d[d["model_ratio"] < 0.4]
print(f"\nRows with model_ratio > 2.5: {len(ext_hi)} ({len(ext_hi)/len(d)*100:.2f}%)")
print(f"Rows with model_ratio < 0.4: {len(ext_lo)} ({len(ext_lo)/len(d)*100:.2f}%)")
print("\nSample ext_hi (check if quote_signal ALSO jumped on these rows or stayed normal!):")
cols = ["load_id", "date", "pickup", "delivery", "distance", "equipment", "quote_signal", "rpm", "model_pred", "posted_rate", "model_ratio"]
print(ext_hi[cols].head(15).to_string(index=False))

print("\nSample ext_lo (check if quote_signal ALSO dropped or stayed normal!):")
print(ext_lo[cols].head(15).to_string(index=False))

# Check distribution of model_ratio on the clean 98% core (between q01 and q99):
core = d[(d["model_ratio"] >= 0.6) & (d["model_ratio"] <= 1.6)]
print(f"\nClean core [0.6, 1.6]: {len(core)}/{len(d)} ({len(core)/len(d)*100:.2f}%)")
print("Core RMSE:", np.sqrt(np.mean((core["posted_rate"] - core["model_pred"])**2)))
print("Core MAPE:", np.mean(np.abs(core["posted_rate"] - core["model_pred"]) / core["posted_rate"])*100)
print("Full RMSE:", np.sqrt(np.mean((d["posted_rate"] - d["model_pred"])**2)))
print("Full MAPE:", np.mean(np.abs(d["posted_rate"] - d["model_pred"]) / d["posted_rate"])*100)
