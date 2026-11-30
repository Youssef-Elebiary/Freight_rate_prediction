"""
Deep-Dive EDA Part 5: Reverse-Engineering the True Rate Physics,
Geographic Structure (incl. 8 Unseen Val Cities), Temporal / Holiday Effects,
and Month-8 / Month-11-12 `quote_signal` Verification
============================================================================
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
train["month"] = train["date_dt"].dt.month
train["dow"]   = train["date_dt"].dt.dayofweek
train["doy"]   = train["date_dt"].dt.dayofyear
train["clean_wt"] = train["weight"].abs()

val["month"] = val["date_dt"].dt.month
val["dow"]   = val["date_dt"].dt.dayofweek
val["doy"]   = val["date_dt"].dt.dayofyear
val["clean_wt"] = val["weight"].abs()

print("="*80)
print("1. VERIFYING THAT MONTH 8 AND VAL MONTHS 11-12 quote_signal HAVE ZERO SIGNAL")
print("="*80)
m8 = train[train["month"] == 8].copy()
print(f"Month 8: corr(quote_signal, rpm)        = {m8['quote_signal'].corr(m8['rpm']):.5f}")
print(f"Month 8: corr(quote_signal, posted_rate)= {m8['quote_signal'].corr(m8['posted_rate']):.5f}")
# Check against residual of rpm!
m8_med_eq = m8.groupby("equipment")["rpm"].transform("median")
print(f"Month 8: corr(quote_signal, rpm/med_eq) = {m8['quote_signal'].corr(m8['rpm'] / m8_med_eq):.5f}")

# Also check if quote_signal in Month 8 or Val correlates with pickup or delivery city!
for name, dsub in [("Train M8", m8), ("Val M11-12", val)]:
    p_std = dsub.groupby("pickup")["quote_signal"].mean().std()
    d_std = dsub.groupby("delivery")["quote_signal"].mean().std()
    dt_std = dsub.groupby("date_dt")["quote_signal"].mean().std()
    print(f"  {name:10s}: std of mean qs across pickup={p_std:.4f}, delivery={d_std:.4f}, date={dt_std:.4f} (expected random ~ {0.22/np.sqrt(180):.4f})")

print("\n" + "="*80)
print("2. WHAT DRIVES THE CORE RATE (ON CLEAN 98.5% ROWS)?")
print("="*80)
# First fit a clean model to identify the ~1.3% extreme corrupted targets cleanly
from sklearn.ensemble import HistGradientBoostingRegressor
d = train.copy()
d["log_dist"] = np.log(d["distance"])
d["eq"] = d["equipment"].map({"Dry Van":0, "Flatbed":1, "Reefer":2})
feats = ["distance", "log_dist", "clean_wt", "eq", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "dow", "doy"]
mod = HistGradientBoostingRegressor(max_iter=150, loss="absolute_error", random_state=42, categorical_features=["eq"])
mod.fit(d[feats], np.log(d["rpm"]))
pred_rpm = np.exp(mod.predict(d[feats]))
d["core_ratio"] = d["rpm"] / pred_rpm

core = d[(d["core_ratio"] >= 0.7) & (d["core_ratio"] <= 1.4)].copy()
outliers = d[(d["core_ratio"] < 0.7) | (d["core_ratio"] > 1.4)].copy()
print(f"Core rows: {len(core)} ({len(core)/len(d)*100:.2f}%), Outlier rows: {len(outliers)} ({len(outliers)/len(d)*100:.2f}%)")
print("Outlier core_ratio histogram bins:")
print(pd.cut(outliers["core_ratio"], [0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.4, 2.0, 3.0, 4.0, 6.0, 20.0]).value_counts().sort_index().to_string())

# Now examine functional relationships inside `core`!
print("\n--- 2A. Rate & RPM vs Distance (Dry Van, clean_wt 25k-35k) ---")
sub_dv = core[(core["equipment"] == "Dry Van") & (core["clean_wt"].between(25000, 35000))].copy()
sub_dv["dbin"] = pd.cut(sub_dv["distance"], [0, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 2500, 3500])
print(sub_dv.groupby("dbin", observed=True).agg(
    n=("posted_rate", "size"),
    mean_dist=("distance", "mean"),
    mean_rate=("posted_rate", "mean"),
    mean_rpm=("rpm", "mean"),
    std_rpm=("rpm", "std"),
).round(3).to_string())

print("\n--- 2B. Equipment multiplier controlling for distance (core) ---")
# Compare rpm across equipment within distance bins
core["dbin5"] = pd.cut(core["distance"], [0, 250, 500, 1000, 1800, 3500])
piv = core.pivot_table(index="dbin5", columns="equipment", values="rpm", aggfunc="median", observed=True)
piv["FB / DV"] = piv["Flatbed"] / piv["Dry Van"]
piv["RF / DV"] = piv["Reefer"] / piv["Dry Van"]
print(piv.round(4).to_string())

print("\n--- 2C. Weight effect controlling for distance & equipment (core) ---")
core["wt_bin"] = pd.cut(core["clean_wt"], [0, 15000, 25000, 30000, 35000, 40000, 45000, 48000])
piv_wt = core.pivot_table(index="wt_bin", columns="equipment", values="rpm", aggfunc="median", observed=True)
print(piv_wt.round(4).to_string())
# Also check exact 47,500 vs 40k-45k, and missing weight vs non-missing weight!
print("\nCore median RPM when weight is missing vs negative vs normal vs ==47500:")
core["wt_grp"] = np.where(core["weight"].isna(), "missing",
                 np.where(core["weight"] < 0, "negative",
                 np.where(core["weight"] == 47500, "==47500", "normal_pos")))
print(core.groupby("wt_grp").agg(n=("rpm","size"), med_rpm=("rpm","median"), mean_wt=("clean_wt","mean"), med_dist=("distance","median")).round(4).to_string())

print("\n--- 2D. Market Index vs RPM over time (core) ---")
# Compute a "normalized" rpm removing distance & equipment effects, then check against market_index, month, dow, holidays!
# Simple log regression on log(dist) + equip to get residual
from sklearn.linear_model import Ridge
X_base = pd.get_dummies(core[["equipment"]], drop_first=False).astype(float)
X_base["log_d"] = np.log(core["distance"])
X_base["inv_d"] = 1.0 / core["distance"]
X_base["wt"] = core["clean_wt"].fillna(core["clean_wt"].median()) / 10000.0
reg = Ridge(alpha=1.0).fit(X_base, np.log(core["rpm"]))
core["geo_time_resid"] = np.log(core["rpm"]) - reg.predict(X_base)

print("Correlation of geo_time_resid (rate after removing dist/equip/wt) with:")
for col in ["market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dow", "doy", "month"]:
    print(f"  {col:15s}: {core['geo_time_resid'].corr(core[col]):.4f}")

print("\nMonthly mean geo_time_resid vs mean market_index (core):")
print(core.groupby("month").agg(
    resid_mean=("geo_time_resid", "mean"),
    exp_resid=("geo_time_resid", lambda s: np.exp(s.mean())),
    mi_mean=("market_index", "mean"),
).round(4).to_string())

print("\nDay-of-week mean geo_time_resid vs market_index (core):")
print(core.groupby("dow").agg(
    resid_mean=("geo_time_resid", "mean"),
    exp_resid=("geo_time_resid", lambda s: np.exp(s.mean())),
    mi_mean=("market_index", "mean"),
).round(4).to_string())

print("\n" + "="*80)
print("3. GEOGRAPHIC / CITY EFFECT ANALYSIS (INCLUDING 8 UNSEEN CITIES!)")
print("="*80)
# After removing distance, equipment, weight, AND market_index/date, how much variance is explained by pickup/delivery city vs smooth (lat, lon)?
X_wt = X_base.copy()
X_wt["mi"] = core["market_index"].fillna(core["market_index"].median())
X_wt["log_mi"] = np.log(X_wt["mi"])
reg2 = Ridge(alpha=1.0).fit(X_wt, np.log(core["rpm"]))
core["geo_resid"] = np.log(core["rpm"]) - reg2.predict(X_wt)

pickup_eff = core.groupby("pickup").agg(
    n=("geo_resid", "size"),
    mean_resid=("geo_resid", "mean"),
    std_resid=("geo_resid", "std"),
    lat=("pickup_lat", "first"),
    lon=("pickup_lon", "first"),
).sort_values("mean_resid")
print("Pickup city residual effects (bottom 10 and top 10):")
print(pickup_eff.head(10).round(4).to_string())
print(pickup_eff.tail(10).round(4).to_string())
print(f"Between-pickup-city std of mean_resid: {pickup_eff['mean_resid'].std():.4f}")

deliv_eff = core.groupby("delivery").agg(
    n=("geo_resid", "size"),
    mean_resid=("geo_resid", "mean"),
    lat=("delivery_lat", "first"),
    lon=("delivery_lon", "first"),
).sort_values("mean_resid")
print("\nDelivery city residual effects (bottom 5 and top 5):")
print(deliv_eff.head(5).round(4).to_string())
print(deliv_eff.tail(5).round(4).to_string())
print(f"Between-delivery-city std of mean_resid: {deliv_eff['mean_resid'].std():.4f}")

# Test spatial smoothness: can pickup_lat, pickup_lon predict pickup_eff['mean_resid'] via KNN / GBDT?
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
knn = KNeighborsRegressor(n_neighbors=5, weights="distance")
cv_r2 = cross_val_score(knn, pickup_eff[["lat", "lon"]], pickup_eff["mean_resid"], cv=8, scoring="r2")
print(f"\nSpatial smoothness test (KNN CV R2 predicting pickup city effect from lat/lon): {cv_r2.mean():.4f}")

# Also check total std of core['geo_resid'] vs explained by pickup/delivery/lane
print(f"Total std of core log(rpm) after dist/eq/wt/mi: {core['geo_resid'].std():.4f}")
lane_std = core.groupby(["pickup", "delivery"])["geo_resid"].mean().std()
print(f"Lane-level mean geo_resid std: {lane_std:.4f}")

# Check where the 8 unseen val cities lie relative to the 64 train cities!
unseen = sorted(set(val["pickup"].unique()) - set(train["pickup"].unique()))
val_coords = val.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
tr_coords  = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
print("\n8 Unseen validation cities and their nearest training city (by coordinate):")
for c in unseen:
    clat, clon = val_coords.loc[c]
    dists = np.sqrt((tr_coords["pickup_lat"] - clat)**2 + (tr_coords["pickup_lon"] - clon)**2)
    nearest = dists.idxmin()
    print(f"  {c:12s} ({clat:6.2f}, {clon:7.2f}) -> nearest train city: {nearest:15s} (deg_dist={dists.min():.3f})")
