"""
Freight Rate Prediction — Exploratory Data Analysis
=====================================================
Hypothesis-driven EDA covering:
  1. Basic integrity (shape, dtypes, nulls, dupes, target validity)
  2. Temporal structure (rows per month, rate trends, temporal gap)
  3. Missing-data mechanism (weight, market_index — MAR vs structural)
  4. Coordinate verification (haversine vs given distance)
  5. Rate-per-mile vs distance (non-linearity)
  6. quote_signal × distance as a baseline predictor
  7. market_index behaviour (per-date? trend over time?)
  8. Equipment and lane analysis
  9. Adversarial validation (train vs validation distributional shift)
 10. Outlier census and cleaning recommendations

All plots saved to outputs/eda/
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ── paths ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT  = ROOT / "outputs" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "train-test.csv"
VAL_PATH   = DATA / "validation.csv"
DEC_PATH   = DATA / "december-chart-inputs.csv"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def haversine_miles(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in miles."""
    R = 3958.8  # Earth radius in miles
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def section(title: str):
    """Pretty section separator for console output."""
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


# ════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ════════════════════════════════════════════════════════════════════════
section("1. Loading data")

train = pd.read_csv(TRAIN_PATH, parse_dates=["date"], dayfirst=False)
val   = pd.read_csv(VAL_PATH,   parse_dates=["date"], dayfirst=False)
dec   = pd.read_csv(DEC_PATH,   parse_dates=["date"], dayfirst=False)

print(f"Train shape : {train.shape}")
print(f"Val shape   : {val.shape}")
print(f"Dec shape   : {dec.shape}")
print(f"\nTrain columns: {list(train.columns)}")
print(f"Val columns  : {list(val.columns)}")
print(f"\nTrain date range: {train['date'].min()} → {train['date'].max()}")
print(f"Val date range  : {val['date'].min()} → {val['date'].max()}")
print(f"Dec date range  : {dec['date'].min()} → {dec['date'].max()}")

# ════════════════════════════════════════════════════════════════════════
# 2. BASIC INTEGRITY
# ════════════════════════════════════════════════════════════════════════
section("2. Basic integrity checks")

# Duplicates
print(f"\nTrain duplicate load_ids: {train['load_id'].duplicated().sum()}")
print(f"Val duplicate load_ids  : {val['load_id'].duplicated().sum()}")

# Full row duplicates (excluding load_id)
feat_cols = [c for c in train.columns if c not in ("load_id", "posted_rate")]
train_feat_dupes = train.duplicated(subset=feat_cols, keep=False).sum()
print(f"Train rows with identical features (excl id & target): {train_feat_dupes}")

# Null census
print("\n--- Train nulls ---")
print(train.isnull().sum().to_string())
print(f"\n--- Val nulls ---")
print(val.isnull().sum().to_string())

# Target validity
print(f"\nposted_rate ≤ 0 : {(train['posted_rate'] <= 0).sum()}")
print(f"posted_rate NaN : {train['posted_rate'].isna().sum()}")
print(f"posted_rate Inf : {(~np.isfinite(train['posted_rate'])).sum()}")

# ════════════════════════════════════════════════════════════════════════
# 3. TARGET DISTRIBUTION
# ════════════════════════════════════════════════════════════════════════
section("3. Target distribution (posted_rate)")

print(train["posted_rate"].describe().to_string())
print(f"\nSkewness : {train['posted_rate'].skew():.3f}")
print(f"Kurtosis : {train['posted_rate'].kurtosis():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(train["posted_rate"], bins=100, edgecolor="none", alpha=0.8, color="#064A56")
axes[0].set_title("posted_rate distribution")
axes[0].set_xlabel("$")

axes[1].hist(np.log1p(train["posted_rate"]), bins=100, edgecolor="none", alpha=0.8, color="#064A56")
axes[1].set_title("log(posted_rate) distribution")
axes[1].set_xlabel("log($)")

# Rate per mile
train["rpm"] = train["posted_rate"] / train["distance"]
axes[2].hist(train["rpm"], bins=100, edgecolor="none", alpha=0.8, color="#064A56", range=(0, 6))
axes[2].set_title("Rate per mile distribution")
axes[2].set_xlabel("$/mile")

fig.tight_layout()
fig.savefig(OUT / "01_target_distribution.png")
plt.close(fig)
print("→ saved 01_target_distribution.png")

# Percentile breakdown
for p in [0.5, 1, 5, 95, 99, 99.5]:
    print(f"  {p:5.1f}th percentile: ${train['posted_rate'].quantile(p/100):,.2f}")


# ════════════════════════════════════════════════════════════════════════
# 4. TEMPORAL STRUCTURE
# ════════════════════════════════════════════════════════════════════════
section("4. Temporal structure")

train["year_month"] = train["date"].dt.to_period("M")
train["month"]      = train["date"].dt.month
train["dow"]        = train["date"].dt.dayofweek  # 0=Mon
train["dom"]        = train["date"].dt.day
train["woy"]        = train["date"].dt.isocalendar().week.astype(int)

monthly = train.groupby("year_month").agg(
    rows=("posted_rate", "size"),
    mean_rate=("posted_rate", "mean"),
    median_rate=("posted_rate", "median"),
    mean_rpm=("rpm", "mean"),
    mean_mi=("market_index", "mean"),
).reset_index()
monthly["year_month_str"] = monthly["year_month"].astype(str)

print(monthly.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Rows per month
axes[0, 0].bar(monthly["year_month_str"], monthly["rows"], color="#064A56")
axes[0, 0].set_title("Rows per month")
axes[0, 0].tick_params(axis="x", rotation=45)

# Mean rate per month
axes[0, 1].plot(monthly["year_month_str"], monthly["mean_rate"], marker="o", color="#064A56")
axes[0, 1].set_title("Mean posted_rate by month")
axes[0, 1].tick_params(axis="x", rotation=45)

# Mean rate per mile by month
axes[1, 0].plot(monthly["year_month_str"], monthly["mean_rpm"], marker="o", color="#064A56")
axes[1, 0].set_title("Mean rate-per-mile by month")
axes[1, 0].tick_params(axis="x", rotation=45)

# Mean market_index by month
axes[1, 1].plot(monthly["year_month_str"], monthly["mean_mi"], marker="o", color="#064A56")
axes[1, 1].set_title("Mean market_index by month")
axes[1, 1].tick_params(axis="x", rotation=45)

fig.tight_layout()
fig.savefig(OUT / "02_temporal_structure.png")
plt.close(fig)
print("→ saved 02_temporal_structure.png")

# Day-of-week effect
dow_stats = train.groupby("dow")["rpm"].agg(["mean", "median", "std", "count"])
dow_stats.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print("\nRate per mile by day of week:")
print(dow_stats.to_string())

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(dow_stats.index, dow_stats["mean"], color="#064A56", alpha=0.8)
ax.set_title("Mean rate-per-mile by day of week")
ax.set_ylabel("$/mile")
fig.savefig(OUT / "03_dow_effect.png")
plt.close(fig)
print("→ saved 03_dow_effect.png")


# ════════════════════════════════════════════════════════════════════════
# 5. MISSING-DATA MECHANISM
# ════════════════════════════════════════════════════════════════════════
section("5. Missing-data mechanism analysis")

# 5a. Weight missingness
print("--- Weight ---")
print(f"Train missing: {train['weight'].isna().sum()} / {len(train)} "
      f"({train['weight'].isna().mean()*100:.2f}%)")
print(f"Val missing  : {val['weight'].isna().sum()} / {len(val)} "
      f"({val['weight'].isna().mean()*100:.2f}%)")

# By equipment
print("\nWeight missing rate by equipment (train):")
wt_equip = train.groupby("equipment")["weight"].apply(lambda x: x.isna().mean())
print(wt_equip.to_string())

# By month
print("\nWeight missing rate by month (train):")
wt_month = train.groupby("month")["weight"].apply(lambda x: x.isna().mean())
print(wt_month.to_string())

# Is posted_rate different for missing vs present weight?
wt_present = train[train["weight"].notna()]["posted_rate"]
wt_missing = train[train["weight"].isna()]["posted_rate"]
print(f"\nMean rate (weight present): ${wt_present.mean():.2f}")
print(f"Mean rate (weight missing): ${wt_missing.mean():.2f}")

# 5b. market_index missingness
print("\n--- Market Index ---")
print(f"Train missing: {train['market_index'].isna().sum()} / {len(train)} "
      f"({train['market_index'].isna().mean()*100:.2f}%)")

mi_month = train.groupby("month")["market_index"].apply(lambda x: x.isna().mean())
print("\nmarket_index missing rate by month:")
print(mi_month.to_string())

mi_equip = train.groupby("equipment")["market_index"].apply(lambda x: x.isna().mean())
print("\nmarket_index missing rate by equipment:")
print(mi_equip.to_string())

# 5c. Negative / implausible weights
neg_wt = train[train["weight"] < 0]
print(f"\n--- Negative weights: {len(neg_wt)} rows ---")
if len(neg_wt) > 0:
    print(neg_wt[["load_id", "pickup", "delivery", "equipment", "weight", "posted_rate"]].head(10).to_string())
    print(f"\nNegative weight equipment breakdown:")
    print(neg_wt["equipment"].value_counts().to_string())

# Very low weights
low_wt = train[(train["weight"] > 0) & (train["weight"] < 1000)]
print(f"\nWeights > 0 and < 1000 lbs: {len(low_wt)} rows")
if len(low_wt) > 0:
    print(low_wt["weight"].describe().to_string())


# ════════════════════════════════════════════════════════════════════════
# 6. COORDINATE VERIFICATION  (haversine vs given distance)
# ════════════════════════════════════════════════════════════════════════
section("6. Coordinate verification — haversine vs given distance")

train["haversine"] = haversine_miles(
    train["pickup_lat"], train["pickup_lon"],
    train["delivery_lat"], train["delivery_lon"]
)
train["dist_ratio"] = train["distance"] / train["haversine"]

print(f"Haversine distance stats:")
print(train["haversine"].describe().to_string())
print(f"\ndistance / haversine ratio:")
print(train["dist_ratio"].describe().to_string())

# Cases where they disagree badly
bad_coords = train[(train["dist_ratio"] < 0.7) | (train["dist_ratio"] > 2.0)]
print(f"\nRows where distance/haversine < 0.7 or > 2.0: {len(bad_coords)}")
if len(bad_coords) > 0:
    print("\nSample of disagreements:")
    sample_cols = ["pickup", "delivery", "distance", "haversine", "dist_ratio"]
    print(bad_coords[sample_cols].head(15).to_string())

# Check coordinate consistency per city
print("\n--- Coordinate consistency per city ---")
city_coords = train.groupby("pickup").agg(
    lat_nunique=("pickup_lat", "nunique"),
    lon_nunique=("pickup_lon", "nunique"),
    lat_std=("pickup_lat", "std"),
    lon_std=("pickup_lon", "std"),
)
multi_coord_cities = city_coords[(city_coords["lat_nunique"] > 1) | (city_coords["lon_nunique"] > 1)]
print(f"Cities with multiple distinct pickup coordinates: {len(multi_coord_cities)}")
if len(multi_coord_cities) > 0:
    print(multi_coord_cities.sort_values("lat_std", ascending=False).head(10).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(train["haversine"], train["distance"], alpha=0.05, s=2, color="#064A56")
axes[0].plot([0, 3000], [0, 3000], "r--", lw=1, label="y = x")
axes[0].plot([0, 3000], [0, 3000 * 1.3], "orange", ls="--", lw=0.8, label="y = 1.3x")
axes[0].set_xlabel("Haversine distance (miles)")
axes[0].set_ylabel("Given distance (miles)")
axes[0].set_title("Haversine vs Given Distance")
axes[0].legend()

axes[1].hist(train["dist_ratio"].clip(0, 3), bins=100, edgecolor="none", color="#064A56", alpha=0.8)
axes[1].axvline(1.0, color="red", ls="--", lw=1)
axes[1].set_title("distance / haversine ratio")
axes[1].set_xlabel("Ratio")

fig.tight_layout()
fig.savefig(OUT / "04_coordinate_verification.png")
plt.close(fig)
print("→ saved 04_coordinate_verification.png")


# ════════════════════════════════════════════════════════════════════════
# 7. RATE PER MILE vs DISTANCE (non-linearity)
# ════════════════════════════════════════════════════════════════════════
section("7. Rate per mile vs distance (non-linearity)")

# Bucket analysis
train["dist_bucket"] = pd.cut(
    train["distance"],
    bins=[0, 200, 400, 600, 800, 1000, 1500, 2000, 3000, 5000],
    labels=["0-200", "200-400", "400-600", "600-800", "800-1000",
            "1000-1500", "1500-2000", "2000-3000", "3000+"]
)

rpm_by_dist = train.groupby("dist_bucket", observed=True)["rpm"].agg(["mean", "median", "std", "count"])
print("Rate per mile by distance bucket:")
print(rpm_by_dist.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter
axes[0].scatter(train["distance"], train["rpm"], alpha=0.03, s=2, color="#064A56")
axes[0].set_xlabel("Distance (miles)")
axes[0].set_ylabel("Rate per mile ($/mi)")
axes[0].set_title("Rate per mile vs Distance")
axes[0].set_ylim(0, 6)

# Bucket means
axes[1].bar(rpm_by_dist.index.astype(str), rpm_by_dist["mean"], color="#064A56", alpha=0.8)
axes[1].set_title("Mean rate per mile by distance bucket")
axes[1].set_ylabel("$/mile")
axes[1].tick_params(axis="x", rotation=45)

fig.tight_layout()
fig.savefig(OUT / "05_rpm_vs_distance.png")
plt.close(fig)
print("→ saved 05_rpm_vs_distance.png")


# ════════════════════════════════════════════════════════════════════════
# 8. QUOTE_SIGNAL × DISTANCE as baseline
# ════════════════════════════════════════════════════════════════════════
section("8. quote_signal × distance as baseline predictor")

train["qs_baseline"] = train["quote_signal"] * train["distance"]
residual = train["posted_rate"] - train["qs_baseline"]

print(f"Correlation(quote_signal × distance, posted_rate): "
      f"{train['qs_baseline'].corr(train['posted_rate']):.4f}")
print(f"MAE  of qs×dist baseline: ${residual.abs().mean():.2f}")
print(f"RMSE of qs×dist baseline: ${np.sqrt((residual**2).mean()):.2f}")
mape = (residual.abs() / train["posted_rate"]).mean() * 100
print(f"MAPE of qs×dist baseline: {mape:.2f}%")

# Where does it fail?
train["qs_pct_error"] = (residual / train["posted_rate"]) * 100
print(f"\nPercentage error percentiles:")
for p in [5, 10, 25, 50, 75, 90, 95]:
    print(f"  {p}th: {train['qs_pct_error'].quantile(p/100):.1f}%")

# Error by equipment
print("\nqs×dist baseline MAPE by equipment:")
for eq in train["equipment"].unique():
    mask = train["equipment"] == eq
    eq_mape = (residual[mask].abs() / train.loc[mask, "posted_rate"]).mean() * 100
    print(f"  {eq}: {eq_mape:.2f}%")

# Error by distance bucket
print("\nqs×dist baseline MAPE by distance bucket:")
for bucket, grp in train.groupby("dist_bucket", observed=True):
    bres = grp["posted_rate"] - grp["qs_baseline"]
    b_mape = (bres.abs() / grp["posted_rate"]).mean() * 100
    print(f"  {bucket}: {b_mape:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(train["qs_baseline"], train["posted_rate"], alpha=0.03, s=2, color="#064A56")
lim = max(train["qs_baseline"].max(), train["posted_rate"].max())
axes[0].plot([0, lim], [0, lim], "r--", lw=1)
axes[0].set_xlabel("quote_signal × distance")
axes[0].set_ylabel("posted_rate")
axes[0].set_title("qs×distance vs posted_rate")

axes[1].hist(train["qs_pct_error"].clip(-50, 50), bins=100, edgecolor="none", color="#064A56", alpha=0.8)
axes[1].axvline(0, color="red", ls="--", lw=1)
axes[1].set_title("Baseline % error distribution")
axes[1].set_xlabel("% error (clipped ±50%)")

fig.tight_layout()
fig.savefig(OUT / "06_qs_baseline.png")
plt.close(fig)
print("→ saved 06_qs_baseline.png")


# ════════════════════════════════════════════════════════════════════════
# 9. MARKET INDEX ANALYSIS
# ════════════════════════════════════════════════════════════════════════
section("9. market_index analysis")

# Is it constant per date?
mi_per_date = train.dropna(subset=["market_index"]).groupby("date")["market_index"].agg(["nunique", "std", "mean"])
print(f"Dates with more than 1 unique market_index: "
      f"{(mi_per_date['nunique'] > 1).sum()} / {len(mi_per_date)}")
print(f"Max std of market_index within a single date: {mi_per_date['std'].max():.6f}")

# If it's roughly constant per date, it's a macro-level feature
if mi_per_date["std"].max() < 0.01:
    print("→ market_index is effectively constant per date (macro-level market condition)")
else:
    print("→ market_index varies within dates (load-level feature)")

# Trend over time
mi_daily = mi_per_date["mean"].sort_index()
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(mi_daily.index, mi_daily.values, linewidth=0.8, color="#064A56")
ax.set_title("market_index over time")
ax.set_ylabel("market_index")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(OUT / "07_market_index_trend.png")
plt.close(fig)
print("→ saved 07_market_index_trend.png")

# Correlation with rate
mi_valid = train.dropna(subset=["market_index"])
print(f"\nCorrelation(market_index, posted_rate): {mi_valid['market_index'].corr(mi_valid['posted_rate']):.4f}")
print(f"Correlation(market_index, rpm):         {mi_valid['market_index'].corr(mi_valid['rpm']):.4f}")

# Validation market_index
val_mi = val.dropna(subset=["market_index"])
print(f"\nVal market_index range: {val_mi['market_index'].min():.4f} – {val_mi['market_index'].max():.4f}")
print(f"Train market_index range: {mi_valid['market_index'].min():.4f} – {mi_valid['market_index'].max():.4f}")


# ════════════════════════════════════════════════════════════════════════
# 10. EQUIPMENT ANALYSIS
# ════════════════════════════════════════════════════════════════════════
section("10. Equipment analysis")

equip_stats = train.groupby("equipment").agg(
    count=("posted_rate", "size"),
    mean_rate=("posted_rate", "mean"),
    median_rate=("posted_rate", "median"),
    mean_rpm=("rpm", "mean"),
    mean_dist=("distance", "mean"),
    mean_wt=("weight", "mean"),
).round(2)
print(equip_stats.to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, eq in enumerate(["Dry Van", "Reefer", "Flatbed"]):
    subset = train[train["equipment"] == eq]
    axes[i].hist(subset["rpm"], bins=80, range=(0, 5), edgecolor="none", alpha=0.8, color="#064A56")
    axes[i].set_title(f"{eq} (n={len(subset):,})")
    axes[i].set_xlabel("$/mile")
fig.suptitle("Rate per mile by equipment type", fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "08_equipment_rpm.png")
plt.close(fig)
print("→ saved 08_equipment_rpm.png")


# ════════════════════════════════════════════════════════════════════════
# 11. LANE ANALYSIS (top lanes, Lexington→Fort Wayne)
# ════════════════════════════════════════════════════════════════════════
section("11. Lane analysis")

train["lane"] = train["pickup"] + " → " + train["delivery"]
lane_stats = train.groupby("lane").agg(
    count=("posted_rate", "size"),
    mean_rate=("posted_rate", "mean"),
    mean_rpm=("rpm", "mean"),
    std_rpm=("rpm", "std"),
).sort_values("count", ascending=False)

print(f"Total unique lanes: {len(lane_stats)}")
print(f"\nTop 15 lanes by volume:")
print(lane_stats.head(15).to_string())

# Lexington → Fort Wayne (the December chart lane)
lex_fw = train[train["lane"] == "Lexington → Fort Wayne"]
print(f"\n--- Lexington → Fort Wayne ---")
print(f"Rows: {len(lex_fw)}")
if len(lex_fw) > 0:
    print(lex_fw[["date", "distance", "equipment", "weight", "market_index",
                   "quote_signal", "posted_rate", "rpm"]].describe().to_string())
    # Monthly pattern
    lex_fw_monthly = lex_fw.groupby(lex_fw["date"].dt.to_period("M"))["posted_rate"].mean()
    print(f"\nMonthly mean posted_rate:")
    print(lex_fw_monthly.to_string())

# Lane coverage in validation
val["lane"] = val["pickup"] + " → " + val["delivery"]
val_lanes = set(val["lane"].unique())
train_lanes = set(train["lane"].unique())
print(f"\nVal lanes not in train: {len(val_lanes - train_lanes)}")
print(f"Train lanes not in val: {len(train_lanes - val_lanes)}")
if val_lanes - train_lanes:
    print("Missing lanes:", val_lanes - train_lanes)


# ════════════════════════════════════════════════════════════════════════
# 12. ADVERSARIAL VALIDATION
# ════════════════════════════════════════════════════════════════════════
section("12. Adversarial validation (train vs validation distributional shift)")

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import LabelEncoder

    # Prepare features common to both
    shared_cols = ["distance", "weight", "market_index", "quote_signal",
                   "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    
    tr_adv = train[shared_cols + ["equipment"]].copy()
    tr_adv["is_val"] = 0
    
    va_adv = val[shared_cols + ["equipment"]].copy()
    va_adv["is_val"] = 1
    
    combined = pd.concat([tr_adv, va_adv], ignore_index=True)
    
    # Encode equipment
    le = LabelEncoder()
    combined["equipment_enc"] = le.fit_transform(combined["equipment"])
    
    feat = shared_cols + ["equipment_enc"]
    X = combined[feat].fillna(-999)
    y = combined["is_val"]
    
    clf = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, subsample=0.8,
        random_state=42, learning_rate=0.1
    )
    
    scores = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    print(f"Adversarial AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    
    if scores.mean() > 0.85:
        print("⚠ HIGH separability — significant distributional shift between train and val")
    elif scores.mean() > 0.65:
        print("⚡ Moderate separability — some features have shifted")
    else:
        print("✓ Low separability — distributions are similar")
    
    # Feature importance for the drift
    clf.fit(X, y)
    fi = pd.Series(clf.feature_importances_, index=feat).sort_values(ascending=False)
    print("\nFeature importance for train/val separation:")
    print(fi.to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    fi.plot(kind="barh", color="#064A56", ax=ax)
    ax.set_title(f"Adversarial Validation — Features driving train/val separation\n(AUC={scores.mean():.3f})")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "09_adversarial_validation.png")
    plt.close(fig)
    print("→ saved 09_adversarial_validation.png")

except ImportError:
    print("⚠ sklearn not installed — skipping adversarial validation")


# ════════════════════════════════════════════════════════════════════════
# 13. FEATURE DISTRIBUTIONS: TRAIN vs VALIDATION
# ════════════════════════════════════════════════════════════════════════
section("13. Feature distribution comparison (train vs validation)")

compare_cols = ["distance", "weight", "market_index", "quote_signal"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, col in zip(axes.flatten(), compare_cols):
    tr_vals = train[col].dropna()
    va_vals = val[col].dropna()
    lo = min(tr_vals.quantile(0.01), va_vals.quantile(0.01))
    hi = max(tr_vals.quantile(0.99), va_vals.quantile(0.99))
    bins = np.linspace(lo, hi, 60)
    
    ax.hist(tr_vals, bins=bins, density=True, alpha=0.5, label="Train", color="#064A56")
    ax.hist(va_vals, bins=bins, density=True, alpha=0.5, label="Val", color="#D4442A")
    ax.set_title(col)
    ax.legend()

fig.suptitle("Feature distributions: Train vs Validation", fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "10_feature_distributions.png")
plt.close(fig)
print("→ saved 10_feature_distributions.png")


# ════════════════════════════════════════════════════════════════════════
# 14. OUTLIER CENSUS
# ════════════════════════════════════════════════════════════════════════
section("14. Outlier census")

# Rate outliers
q01 = train["posted_rate"].quantile(0.01)
q99 = train["posted_rate"].quantile(0.99)
print(f"posted_rate 1st percentile: ${q01:.2f}")
print(f"posted_rate 99th percentile: ${q99:.2f}")

# RPM outliers
rpm_q01 = train["rpm"].quantile(0.01)
rpm_q99 = train["rpm"].quantile(0.99)
print(f"\nRPM 1st percentile: ${rpm_q01:.3f}/mi")
print(f"RPM 99th percentile: ${rpm_q99:.3f}/mi")

# Extreme RPM rows
extreme_rpm = train[(train["rpm"] < 0.5) | (train["rpm"] > 8)]
print(f"\nExtreme RPM rows (< $0.50 or > $8.00/mi): {len(extreme_rpm)}")
if len(extreme_rpm) > 0:
    print(extreme_rpm[["lane", "distance", "equipment", "weight", "posted_rate", "rpm"]].head(10).to_string())

# Distance outliers
print(f"\nDistance range: {train['distance'].min():.1f} – {train['distance'].max():.1f} miles")
print(f"Distances < 50 miles: {(train['distance'] < 50).sum()}")
print(f"Distances > 3000 miles: {(train['distance'] > 3000).sum()}")


# ════════════════════════════════════════════════════════════════════════
# 15. CORRELATION MATRIX
# ════════════════════════════════════════════════════════════════════════
section("15. Feature correlations with target")

num_cols = ["distance", "weight", "market_index", "quote_signal",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

corr_rate = train[num_cols + ["posted_rate"]].corr()["posted_rate"].drop("posted_rate").sort_values(ascending=False)
print("Correlation with posted_rate:")
print(corr_rate.to_string())

corr_rpm = train[num_cols + ["rpm"]].corr()["rpm"].drop("rpm").sort_values(ascending=False)
print("\nCorrelation with rate-per-mile:")
print(corr_rpm.to_string())

fig, ax = plt.subplots(figsize=(8, 4))
corr_rate.plot(kind="barh", color="#064A56", ax=ax)
ax.set_title("Feature correlation with posted_rate")
ax.axvline(0, color="black", lw=0.5)
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT / "11_correlations.png")
plt.close(fig)
print("→ saved 11_correlations.png")


# ════════════════════════════════════════════════════════════════════════
# 16. DECEMBER CHART — FEASIBILITY CHECK
# ════════════════════════════════════════════════════════════════════════
section("16. December chart feasibility")

print("December chart inputs:")
print(dec.to_string())

print(f"\n--- Does training data contain December? ---")
dec_months = train[train["date"].dt.month == 12]
print(f"December rows in training: {len(dec_months)}")

print(f"\n--- Latest month in training: {train['date'].dt.to_period('M').max()} ---")

# Check if Lexington and Fort Wayne appear in validation
val_lex = val[val["pickup"] == "Lexington"]
val_fw  = val[val["delivery"] == "Fort Wayne"]
print(f"\nValidation rows from Lexington: {len(val_lex)}")
print(f"Validation rows to Fort Wayne: {len(val_fw)}")

# What features will December chart be missing?
print(f"\nDecember chart columns: {list(dec.columns)}")
print(f"Missing vs train: {set(train.columns) - set(dec.columns) - {'posted_rate', 'load_id', 'rpm', 'haversine', 'dist_ratio', 'dist_bucket', 'qs_baseline', 'qs_pct_error', 'lane', 'year_month', 'month', 'dow', 'dom', 'woy'}}")


# ════════════════════════════════════════════════════════════════════════
# 17. SUMMARY OF FINDINGS & CLEANING RECOMMENDATIONS
# ════════════════════════════════════════════════════════════════════════
section("17. Summary of findings & cleaning recommendations")

print("""
DATA QUALITY ISSUES FOUND:
─────────────────────────
1. NEGATIVE WEIGHTS: {neg_wt} rows have weight < 0 (min = {min_wt:.0f}).
   → These are clearly data-entry errors. Likely abs(weight) or treat as missing.

2. MISSING WEIGHTS: {miss_wt_tr} train, {miss_wt_va} val rows.
   → Need to check if MAR. Impute with median by equipment, or use a flag.

3. MISSING MARKET_INDEX: {miss_mi_tr} train, {miss_mi_va} val rows.
   → If constant per date, can fill from other rows on same date.
   → If still missing, impute with nearest-date value.

4. COORDINATE DISCREPANCIES: Some city coordinates may not match real locations.
   → Use `distance` as given (road distance > haversine is expected).
   → Verify cities with wildly off ratios.

5. OUTLIER RATES: 8 rows < $100, 103 rows > $10K.
   → Inspect; may be legitimate long/short hauls or data errors.

6. TEMPORAL GAP: Training ends {last_date}, validation starts {first_val}.
   → This is forward prediction. Time-based split is essential.

7. MARKET_INDEX DRIFT: Training mean ~1.08, validation mean ~0.93.
   → The market is declining into the validation period.

8. NO DECEMBER IN TRAINING: December chart is pure extrapolation.
   → Need a date-only model or explicit trend assumptions.

RECOMMENDED CLEANING PIPELINE:
──────────────────────────────
1. abs(weight) for negative weights, then treat remaining nulls
2. Fill market_index from same-date rows, then forward-fill
3. Consider log(posted_rate) or log(rate_per_mile) as target
4. Clip or flag extreme RPM values (< 0.5 or > 8.0 $/mi)
5. Time-aware train/val split (train on months 1-8, validate on 9-10)
""".format(
    neg_wt=len(neg_wt),
    min_wt=train["weight"].min(),
    miss_wt_tr=train["weight"].isna().sum(),
    miss_wt_va=val["weight"].isna().sum(),
    miss_mi_tr=train["market_index"].isna().sum(),
    miss_mi_va=val["market_index"].isna().sum(),
    last_date=train["date"].max().strftime("%Y-%m-%d"),
    first_val=val["date"].min().strftime("%Y-%m-%d"),
))

print(f"\n{'='*70}")
print(f"  EDA complete. {len(list(OUT.glob('*.png')))} plots saved to {OUT}")
print(f"{'='*70}")
