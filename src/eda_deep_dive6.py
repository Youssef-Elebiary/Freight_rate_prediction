"""
Deep-Dive EDA Part 6: Exact Time/Market/Geo/Outlier Structure on Clean Core
=========================================================================
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.model_selection import KFold, cross_val_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

train = pd.read_csv(DATA / "train-test.csv")
val   = pd.read_csv(DATA / "validation.csv")
train["date_dt"] = pd.to_datetime(train["date"])
val["date_dt"]   = pd.to_datetime(val["date"])

train["rpm"] = train["posted_rate"] / train["distance"]
train["month"] = train["date_dt"].dt.month
train["dow"]   = train["date_dt"].dt.dayofweek
train["doy"]   = train["date_dt"].dt.dayofyear
train["clean_wt"] = train["weight"].abs()
train["log_dist"] = np.log(train["distance"])
train["eq"] = train["equipment"].map({"Dry Van":0, "Flatbed":1, "Reefer":2})

# Clean core detection using robust Huber/L1 model
feats = ["distance", "log_dist", "clean_wt", "eq", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "dow", "doy"]
mod = HistGradientBoostingRegressor(max_iter=200, loss="absolute_error", random_state=42, categorical_features=["eq"])
mod.fit(train[feats], np.log(train["rpm"]))
train["core_ratio"] = train["rpm"] / np.exp(mod.predict(train[feats]))

core = train[(train["core_ratio"] >= 0.6) & (train["core_ratio"] <= 1.6)].copy()
print(f"Core size: {len(core)}/{len(train)} ({len(core)/len(train)*100:.2f}%)")
print("Core core_ratio min / p01 / p50 / p99 / max:",
      core["core_ratio"].min(), core["core_ratio"].quantile(0.01),
      core["core_ratio"].median(), core["core_ratio"].quantile(0.99), core["core_ratio"].max())

# 1. Check city vs lat/lon on core
# Build design matrix with distance spline/poly + equip + weight + time + market_index
from sklearn.preprocessing import SplineTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

core["wt_fill"] = core["clean_wt"].fillna(core["clean_wt"].median())
core["mi_fill"] = core["market_index"].fillna(core.groupby("date_dt")["market_index"].transform("mean"))
core["mi_fill"] = core["mi_fill"].fillna(core["mi_fill"].median())

# Test: (A) lat/lon only vs (B) pickup/delivery city dummies vs (C) both, using 5-fold shuffled CV on core
y_core = np.log(core["rpm"]).values

def eval_linear(cols_num, cols_cat, name):
    ct = ColumnTransformer([
        ("num", SplineTransformer(n_knots=6, degree=3), cols_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cols_cat),
    ])
    pipe = make_pipeline(ct, Ridge(alpha=1.0))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(core))
    for tr, va in kf.split(core):
        pipe.fit(core.iloc[tr], y_core[tr])
        oof[va] = pipe.predict(core.iloc[va])
    resid = y_core - oof
    mape = np.mean(np.abs(np.exp(oof) * core["distance"] - core["posted_rate"]) / core["posted_rate"]) * 100
    print(f"  {name:42s} | log_std={resid.std():.5f} | Core MAPE={mape:.3f}%")
    return resid

print("\n1. Geographic & Temporal Variance Decomposition on Core:")
r_base = eval_linear(["log_dist", "wt_fill", "mi_fill", "doy"], ["equipment", "dow"], "Base (no geo)")
r_ll   = eval_linear(["log_dist", "wt_fill", "mi_fill", "doy", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"], ["equipment", "dow"], "+ Lat/Lon splines")
r_city = eval_linear(["log_dist", "wt_fill", "mi_fill", "doy"], ["equipment", "dow", "pickup", "delivery"], "+ City OneHot (no lat/lon)")
r_both = eval_linear(["log_dist", "wt_fill", "mi_fill", "doy", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"], ["equipment", "dow", "pickup", "delivery"], "+ Lat/Lon + City OneHot")

# Also test GBDT on core with lat/lon vs city!
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_gb = np.zeros(len(core))
for tr, va in kf.split(core):
    m = HistGradientBoostingRegressor(max_iter=300, max_depth=6, random_state=42, categorical_features=["eq"])
    m.fit(core[feats].iloc[tr], y_core[tr])
    oof_gb[va] = m.predict(core[feats].iloc[va])
resid_gb = y_core - oof_gb
mape_gb = np.mean(np.abs(np.exp(oof_gb) * core["distance"] - core["posted_rate"]) / core["posted_rate"]) * 100
print(f"  {'GBDT (lat/lon, no city names)':42s} | log_std={resid_gb.std():.5f} | Core MAPE={mape_gb:.3f}%")

# 2. Inspect time residual (removing dist, equip, wt, lat/lon) vs date_dt and market_index!
print("\n2. Time & Market Index Dynamics (removing dist, equip, wt, lat/lon):")
ct_notime = ColumnTransformer([
    ("num", SplineTransformer(n_knots=6, degree=3), ["log_dist", "wt_fill", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
])
m_notime = make_pipeline(ct_notime, Ridge(alpha=1.0)).fit(core, y_core)
core["time_resid"] = y_core - m_notime.predict(core)

daily_t = core.groupby("date_dt").agg(
    n=("time_resid", "size"),
    mean_resid=("time_resid", "mean"),
    mean_mi=("mi_fill", "mean"),
    dow=("dow", "first"),
    month=("month", "first"),
)
print("Daily correlation between mean_resid and mean_mi:", daily_t["mean_resid"].corr(daily_t["mean_mi"]).round(4))
print("Daily correlation between mean_resid and doy:", daily_t["mean_resid"].corr(pd.Series(daily_t.index.dayofyear, index=daily_t.index)).round(4))

# Fit linear regression of daily mean_resid on mean_mi + doy + sin/cos(doy) + dow
from sklearn.linear_model import LinearRegression
dt_X = pd.DataFrame({
    "mi": daily_t["mean_mi"],
    "log_mi": np.log(daily_t["mean_mi"]),
    "doy": daily_t.index.dayofyear / 365.0,
    "sin1": np.sin(2 * np.pi * daily_t.index.dayofyear / 365.0),
    "cos1": np.cos(2 * np.pi * daily_t.index.dayofyear / 365.0),
    "sin2": np.sin(4 * np.pi * daily_t.index.dayofyear / 365.0),
    "cos2": np.cos(4 * np.pi * daily_t.index.dayofyear / 365.0),
})
for d_i in range(1, 7):
    dt_X[f"dow_{d_i}"] = (daily_t["dow"] == d_i).astype(float)

lr_mi = LinearRegression().fit(dt_X[["mi"]], daily_t["mean_resid"])
lr_all = LinearRegression().fit(dt_X, daily_t["mean_resid"])
print(f"Daily time_resid R2 from market_index alone: {lr_mi.score(dt_X[['mi']], daily_t['mean_resid']):.4f} (slope={lr_mi.coef_[0]:.4f})")
print(f"Daily time_resid R2 from mi + seasonality + dow: {lr_all.score(dt_X, daily_t['mean_resid']):.4f}")

# Print monthly mean of time_resid vs predicted from market_index alone vs residual!
daily_t["pred_all"] = lr_all.predict(dt_X)
daily_t["unexplained"] = daily_t["mean_resid"] - daily_t["pred_all"]
print("\nMonthly summary of time_resid, market_index, and unexplained daily residual:")
print(daily_t.groupby("month").agg(
    mean_resid=("mean_resid", "mean"),
    mean_mi=("mean_mi", "mean"),
    pred_all=("pred_all", "mean"),
    unexplained=("unexplained", "mean"),
).round(4).to_string())

# Check largest daily residual spikes (could they be holidays?)
print("\nTop 10 positive and bottom 10 negative daily residuals (after mi + seasonality + dow):")
print(daily_t.sort_values("unexplained", ascending=False)[["mean_resid", "mean_mi", "dow", "unexplained"]].head(10).round(4).to_string())
print(daily_t.sort_values("unexplained", ascending=True)[["mean_resid", "mean_mi", "dow", "unexplained"]].head(10).round(4).to_string())

# 3. Check negative weight hypothesis precisely!
print("\n3. Negative weight verification on core:")
# Compare residual of negative weight rows using abs(weight) vs raw negative/imputed!
core["has_neg_wt"] = core["weight"] < 0
print("Mean residual (r_ll) for neg weight rows using clean_wt = abs(weight):",
      r_ll[core["has_neg_wt"].values].mean().round(5),
      "std:", r_ll[core["has_neg_wt"].values].std().round(5))
print("Mean residual (r_ll) for pos weight rows:",
      r_ll[~core["has_neg_wt"].values].mean().round(5),
      "std:", r_ll[~core["has_neg_wt"].values].std().round(5))
# Check correlation between residual (without weight) and abs(weight) specifically on the negative weight rows!
ct_nowt = ColumnTransformer([
    ("num", SplineTransformer(n_knots=6, degree=3), ["log_dist", "mi_fill", "doy", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment", "dow"]),
])
m_nowt = make_pipeline(ct_nowt, Ridge(alpha=1.0)).fit(core, y_core)
core["resid_nowt"] = y_core - m_nowt.predict(core)
neg_sub = core[core["weight"] < 0]
pos_sub = core[core["weight"] > 0]
print("Corr(resid_nowt, abs(weight)) on POSITIVE weight rows:", pos_sub["resid_nowt"].corr(pos_sub["weight"]).round(4))
print("Corr(resid_nowt, abs(weight)) on NEGATIVE weight rows:", neg_sub["resid_nowt"].corr(neg_sub["clean_wt"]).round(4))
print("Mean resid_nowt on MISSING weight rows:", core[core["weight"].isna()]["resid_nowt"].mean().round(5))

# 4. Check what drives market_index in train + val (helpful for December chart!)
print("\n4. Modeling `market_index` from Date alone (for understanding Dec chart):")
all_mi = pd.concat([
    train[["date_dt", "market_index"]].assign(split="train"),
    val[["date_dt", "market_index"]].assign(split="val"),
]).dropna()
daily_mi = all_mi.groupby(["split", "date_dt"])["market_index"].agg(["mean", "std"]).reset_index()
daily_mi["dow"] = daily_mi["date_dt"].dt.dayofweek
daily_mi["month"] = daily_mi["date_dt"].dt.month
print("Val vs Train market_index by DOW:")
print(daily_mi.pivot_table(index="dow", columns="split", values="mean", aggfunc="mean").round(4).to_string())
print("Monthly market_index mean & std (Train 1-10, Val 11-12):")
print(daily_mi.groupby(["split", "month"])["mean"].agg(["mean", "min", "max"]).round(4).to_string())
