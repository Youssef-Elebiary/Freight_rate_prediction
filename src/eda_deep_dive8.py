"""
Deep-Dive EDA Part 8: Shape of Quarter-End Effect, Directional Lane Effect, and Interactions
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

feats = ["distance", "log_dist", "clean_wt", "eq", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "dow", "doy"]
mod = HistGradientBoostingRegressor(max_iter=200, loss="absolute_error", random_state=42, categorical_features=["eq"])
mod.fit(train[feats], np.log(train["rpm"]))
train["core_ratio"] = train["rpm"] / np.exp(mod.predict(train[feats]))
core = train[(train["core_ratio"] >= 0.6) & (train["core_ratio"] <= 1.6)].copy()

core["wt_fill"] = core["clean_wt"].fillna(core["clean_wt"].median())
core["mi_daily_mean"] = core.groupby("date_dt")["market_index"].transform("mean")
y_core = np.log(core["rpm"]).values

ct_notime = ColumnTransformer([
    ("num", SplineTransformer(n_knots=6, degree=3), ["log_dist", "wt_fill", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
])
m_notime = make_pipeline(ct_notime, Ridge(alpha=1.0)).fit(core, y_core)
core["time_resid"] = y_core - m_notime.predict(core)

daily = core.groupby("date_dt").agg(mean_resid=("time_resid", "mean"), mi=("mi_daily_mean", "first"), dow=("dow", "first")).sort_index()
daily["month"] = daily.index.month
daily["dom"]   = daily.index.day
daily["doy"]   = daily.index.dayofyear

X_t = pd.DataFrame({
    "mi": daily["mi"],
    "sin1": np.sin(2*np.pi*daily["doy"]/365), "cos1": np.cos(2*np.pi*daily["doy"]/365),
    "sin2": np.sin(4*np.pi*daily["doy"]/365), "cos2": np.cos(4*np.pi*daily["doy"]/365),
    "trend": daily["doy"] / 365.0,
})
for k in range(1, 7):
    X_t[f"dow_{k}"] = (daily["dow"] == k).astype(float)
lr = LinearRegression().fit(X_t, daily["mean_resid"])
daily["r"] = daily["mean_resid"] - lr.predict(X_t)

print("=== Daily residual `r` in Month 3, Month 6, Month 9 by day-of-month ===")
piv_q = daily[daily["month"].isin([3, 6, 9])].pivot(index="dom", columns="month", values="r")
piv_non = daily[~daily["month"].isin([3, 6, 9])].groupby("dom")["r"].mean()
piv_q["Non-Q Mean"] = piv_non
print(piv_q.round(4).to_string())

print("\n=== Checking what `pure_resid` correlates with ===")
core["daily_time_effect"] = core["date_dt"].map(daily["mean_resid"])
core["pure_resid"] = core["time_resid"] - core["daily_time_effect"]

# Check haversine, dist_ratio, delta_lat, delta_lon, abs(delta_lat)
def hav(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

core["hav"] = hav(core["pickup_lat"], core["pickup_lon"], core["delivery_lat"], core["delivery_lon"])
core["circuity"] = core["distance"] / core["hav"]
core["dlat"] = core["delivery_lat"] - core["pickup_lat"]
core["dlon"] = core["delivery_lon"] - core["pickup_lon"]
core["mi_dev"] = core["market_index"] - core["mi_daily_mean"]

for col in ["hav", "circuity", "dlat", "dlon", "mi_dev", "distance", "clean_wt"]:
    print(f"  corr(pure_resid, {col:10s}) = {core['pure_resid'].corr(core[col]):.5f}")

# Check pickup_city vs delivery_city vs lane mean pure_resid
p_mean = core.groupby("pickup")["pure_resid"].mean()
d_mean = core.groupby("delivery")["pure_resid"].mean()
print(f"\nPickup city pure_resid std: {p_mean.std():.5f}, Delivery city pure_resid std: {d_mean.std():.5f}")

# Check if pure_resid(A->B) correlates with pure_resid(B->A) or -pure_resid(B->A)!
lane_m = core.groupby(["pickup", "delivery"])["pure_resid"].agg(["count", "mean"]).reset_index()
lane_m = lane_m[lane_m["count"] >= 10]
rev = lane_m.merge(lane_m, left_on=["pickup", "delivery"], right_on=["delivery", "pickup"], suffixes=("_fwd", "_rev"))
print(f"Lane fwd vs rev mean pure_resid correlation (n={len(rev)} pairs): {rev['mean_fwd'].corr(rev['mean_rev']):.4f}")

# Check equipment * month interaction!
print("\nEquipment × Month mean pure_resid:")
print(core.pivot_table(index=core["date_dt"].dt.month, columns="equipment", values="pure_resid", aggfunc="mean").round(4).to_string())
