"""
Deep-Dive EDA Part 7:
1. Quarter-end, month-end, and holiday spikes on `time_resid`
2. Is within-day `market_index` variation signal or pure measurement noise?
3. Interaction effects (e.g. equipment × market_index, equipment × distance, weight × equipment, etc.)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import SplineTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

train = pd.read_csv(DATA / "train-test.csv")
train["date_dt"] = pd.to_datetime(train["date"])
train["rpm"] = train["posted_rate"] / train["distance"]
train["clean_wt"] = train["weight"].abs()
train["log_dist"] = np.log(train["distance"])
train["eq"] = train["equipment"].map({"Dry Van":0, "Flatbed":1, "Reefer":2})
train["dow"] = train["date_dt"].dt.dayofweek
train["doy"] = train["date_dt"].dt.dayofyear

# Core rows
feats = ["distance", "log_dist", "clean_wt", "eq", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "dow", "doy"]
mod = HistGradientBoostingRegressor(max_iter=200, loss="absolute_error", random_state=42, categorical_features=["eq"])
mod.fit(train[feats], np.log(train["rpm"]))
train["core_ratio"] = train["rpm"] / np.exp(mod.predict(train[feats]))
core = train[(train["core_ratio"] >= 0.6) & (train["core_ratio"] <= 1.6)].copy()

# Daily market_index mean vs row-level deviation
core["mi_daily_mean"] = core.groupby("date_dt")["market_index"].transform("mean")
core["mi_row_dev"] = core["market_index"] - core["mi_daily_mean"]

core["wt_fill"] = core["clean_wt"].fillna(core["clean_wt"].median())
y_core = np.log(core["rpm"]).values

ct_notime = ColumnTransformer([
    ("num", SplineTransformer(n_knots=6, degree=3), ["log_dist", "wt_fill", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
])
m_notime = make_pipeline(ct_notime, Ridge(alpha=1.0)).fit(core, y_core)
core["time_resid"] = y_core - m_notime.predict(core)

print("="*75)
print("1. IS WITHIN-DAY market_index VARIATION SIGNAL OR MEASUREMENT NOISE?")
print("="*75)
# Check correlation of mi_row_dev with time_resid minus daily mean of time_resid!
core["time_resid_daily"] = core.groupby("date_dt")["time_resid"].transform("mean")
core["within_day_rate_dev"] = core["time_resid"] - core["time_resid_daily"]
valid_dev = core.dropna(subset=["mi_row_dev"])
print("Corr(mi_row_dev, within_day_rate_dev):", valid_dev["mi_row_dev"].corr(valid_dev["within_day_rate_dev"]).round(5))
print("Std of mi_row_dev:", valid_dev["mi_row_dev"].std().round(5))

# Also check if mi_row_dev correlates with pickup_lat/lon!
for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "clean_wt"]:
    print(f"  Corr(mi_row_dev, {c:12s}): {valid_dev['mi_row_dev'].corr(valid_dev[c]):.4f}")

print("\n" + "="*75)
print("2. MONTH-END, QUARTER-END, HOLIDAY & SEASONAL PATTERNS IN time_resid")
print("="*75)
daily = core.groupby("date_dt").agg(
    mean_resid=("time_resid", "mean"),
    mi=("mi_daily_mean", "first"),
    dow=("dow", "first"),
).sort_index()

daily["dom"] = daily.index.day
daily["month"] = daily.index.month
daily["days_in_month"] = daily.index.days_in_month
daily["days_from_month_end"] = daily["days_in_month"] - daily["dom"]
daily["is_q_month"] = daily["month"].isin([3, 6, 9, 12])
daily["doy"] = daily.index.dayofyear

# Fit regression controlling for mi + dow + harmonic seasonality
X_t = pd.DataFrame({
    "mi": daily["mi"],
    "sin1": np.sin(2*np.pi*daily["doy"]/365),
    "cos1": np.cos(2*np.pi*daily["doy"]/365),
    "sin2": np.sin(4*np.pi*daily["doy"]/365),
    "cos2": np.cos(4*np.pi*daily["doy"]/365),
    "trend": daily["doy"] / 365.0,
})
for k in range(1, 7):
    X_t[f"dow_{k}"] = (daily["dow"] == k).astype(float)
lr = LinearRegression().fit(X_t, daily["mean_resid"])
daily["resid_after_trend_mi"] = daily["mean_resid"] - lr.predict(X_t)

print("Mean residual by days_from_month_end (Non-Quarter vs Quarter months):")
daily["days_to_me_bin"] = np.where(daily["days_from_month_end"] <= 5, daily["days_from_month_end"], 99)
print(daily.pivot_table(index="days_to_me_bin", columns="is_q_month", values="resid_after_trend_mi", aggfunc="mean").round(4).to_string())

print("\nMean residual on days_from_month_end == 0..5 across ALL months individually:")
for m in range(1, 11):
    sub = daily[daily["month"] == m]
    end_vals = sub[sub["days_from_month_end"] <= 4]["resid_after_trend_mi"].mean()
    mid_vals = sub[sub["days_from_month_end"] > 4]["resid_after_trend_mi"].mean()
    print(f"  Month {m:2d}: last-5-days mean={end_vals:+.4f}, rest={mid_vals:+.4f}, diff={end_vals-mid_vals:+.4f}")

# Check specific holidays: New Year, MLK, Presidents, Memorial Day, Juneteenth, July 4, Labor Day, Columbus
holidays_2025 = {
    "NewYear": "2025-01-01",
    "Memorial": "2025-05-26",
    "July4": "2025-07-04",
    "Labor": "2025-09-01",
}
print("\nHoliday residuals (resid_after_trend_mi) +/- 2 days:")
for hname, hdate in holidays_2025.items():
    hd = pd.to_datetime(hdate)
    sub = daily.loc[(daily.index >= hd - pd.Timedelta(days=2)) & (daily.index <= hd + pd.Timedelta(days=2)),
                    ["mean_resid", "mi", "dow", "resid_after_trend_mi"]]
    print(f"\n{hname} ({hdate}):")
    print(sub.round(4).to_string())

print("\n" + "="*75)
print("3. CHECKING RESIDUAL STD AFTER ACCOUNTING FOR TIME & INTERACTIONS")
print("="*75)
# Check if residual correlates with distance*equipment, weight*equipment, etc.
# Merge daily mean_resid back
core["daily_time_effect"] = core["date_dt"].map(daily["mean_resid"])
core["pure_resid"] = core["time_resid"] - core["daily_time_effect"]
print(f"Pure residual std (after additive spline(log_dist, wt, lat/lon) + equip + daily time): {core['pure_resid'].std():.5f}")
print("By equipment mean & std of pure_resid:")
print(core.groupby("equipment")["pure_resid"].agg(["mean", "std"]).round(5).to_string())

# Check if pure_resid varies by (pickup, delivery) lane!
lane_means = core.groupby(["pickup", "delivery"])["pure_resid"].agg(["count", "mean"])
print(f"Mean absolute lane residual (count >= 10): {lane_means[lane_means['count']>=10]['mean'].abs().mean():.5f}")
print(f"Std of lane residual (count >= 15): {lane_means[lane_means['count']>=15]['mean'].std():.5f}")
print("Expected random std of mean for n=15 if pure noise ~ 0.019 / sqrt(15) =", round(0.019/np.sqrt(15), 5))
