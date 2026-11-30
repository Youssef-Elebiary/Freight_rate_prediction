"""
Deep-Dive EDA: Investigating Specific Hypotheses & Hidden Structure
==================================================================
Questions to answer:
1. Are there unseen cities in validation.csv vs train-test.csv? Which ones?
2. Why does haversine disagree with distance for some cities (e.g. New Orleans, Shreveport)? Are ALL city coordinates real or synthetic/corrupted?
3. Why does the same city pair have slightly varying `distance`? And is distance floored at 70?
4. What drives `market_index` within a single day? (pickup city? delivery city? equipment? noise?)
5. What drives `quote_signal`? How does `posted_rate - quote_signal * distance` behave?
6. What are the extreme RPM rows (<0.5 or >8.0 $/mi) and extreme `posted_rate` rows? Are they corrupted targets (10x/0.1x), corrupted quote_signal, or real features?
7. What do negative weights look like in BOTH train and validation? Are there extreme high weights (>45,000)? Does `weight` actually affect `posted_rate` when controlling for distance/quote_signal?
8. What does `posted_rate / (quote_signal * distance)` look like across equipment, distance, weight, month, day-of-week, holidays, cities?
9. Check validation.csv temporal breakdown (Nov vs Dec, daily row counts, market_index trajectory in Nov-Dec, Lexington/Fort Wayne in val).
10. Check for trailing/leading spaces, weird strings, NaN-like strings, or subtle data issues.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

train = pd.read_csv(DATA / "train-test.csv")
val   = pd.read_csv(DATA / "validation.csv")
dec   = pd.read_csv(DATA / "december-chart-inputs.csv")

train["date_dt"] = pd.to_datetime(train["date"])
val["date_dt"]   = pd.to_datetime(val["date"])
dec["date_dt"]   = pd.to_datetime(dec["date"])

def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

train["hav"] = haversine_miles(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
val["hav"]   = haversine_miles(val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"])
train["rpm"] = train["posted_rate"] / train["distance"]

print("="*75)
print("1. CITY & LANE OVERLAP BETWEEN TRAIN AND VALIDATION")
print("="*75)
tr_pickups = set(train["pickup"].unique())
tr_delivs  = set(train["delivery"].unique())
tr_cities  = tr_pickups | tr_delivs

va_pickups = set(val["pickup"].unique())
va_delivs  = set(val["delivery"].unique())
va_cities  = va_pickups | va_delivs

print(f"Train unique pickups: {len(tr_pickups)}, deliveries: {len(tr_delivs)}, union: {len(tr_cities)}")
print(f"Val   unique pickups: {len(va_pickups)}, deliveries: {len(va_delivs)}, union: {len(va_cities)}")
print(f"Cities in Val but NOT in Train ({len(va_cities - tr_cities)}): {sorted(va_cities - tr_cities)}")
print(f"Cities in Train but NOT in Val ({len(tr_cities - va_cities)}): {sorted(tr_cities - va_cities)}")

# How many rows in val involve unseen cities?
unseen_cities = va_cities - tr_cities
val_unseen_pickup = val["pickup"].isin(unseen_cities).sum()
val_unseen_deliv  = val["delivery"].isin(unseen_cities).sum()
val_unseen_either = (val["pickup"].isin(unseen_cities) | val["delivery"].isin(unseen_cities)).sum()
print(f"Val rows with unseen pickup city: {val_unseen_pickup} ({val_unseen_pickup/len(val)*100:.2f}%)")
print(f"Val rows with unseen delivery city: {val_unseen_deliv} ({val_unseen_deliv/len(val)*100:.2f}%)")
print(f"Val rows with EITHER city unseen: {val_unseen_either} ({val_unseen_either/len(val)*100:.2f}%)")

# What about city counts per city in train vs val?
tr_city_counts = train["pickup"].value_counts()
va_city_counts = val["pickup"].value_counts()
print("\nTrain pickup city count summary:", tr_city_counts.describe().to_dict())
print("Val   pickup city count summary:", va_city_counts.describe().to_dict())

print("\n" + "="*75)
print("2. CITY COORDINATES & DISTANCE CHECK")
print("="*75)
# Combine pickup/delivery coords across train and val to see all cities and their coords
c1 = pd.concat([
    train[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup":"city", "pickup_lat":"lat", "pickup_lon":"lon"}),
    val[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup":"city", "pickup_lat":"lat", "pickup_lon":"lon"}),
    train[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery":"city", "delivery_lat":"lat", "delivery_lon":"lon"}),
    val[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery":"city", "delivery_lat":"lat", "delivery_lon":"lon"}),
]).drop_duplicates()
print(f"Unique (city, lat, lon) rows across train+val: {len(c1)}, unique cities: {c1['city'].nunique()}")
print("\nSample cities and coordinates (including New Orleans, Shreveport, Austin, Lubbock, Lexington, Fort Wayne):")
check_cities = ["New Orleans", "Shreveport", "Austin", "Lubbock", "Lexington", "Fort Wayne",
                "Chicago", "Los Angeles", "Miami", "New York", "Atlanta", "Dallas", "Denver",
                "Charlotte", "Norfolk", "Allentown", "San Diego", "Jackson", "Knoxville", "Laredo"]
print(c1[c1["city"].isin(check_cities)].sort_values("city").to_string(index=False))

print("\nCities with extreme latitudes or longitudes:")
print(c1.sort_values("lat").head(5).to_string(index=False))
print(c1.sort_values("lat", ascending=False).head(5).to_string(index=False))
print(c1.sort_values("lon").head(5).to_string(index=False))
print(c1.sort_values("lon", ascending=False).head(5).to_string(index=False))

# Check distance variation within identical (pickup, delivery) pairs
lane_dist = train.groupby(["pickup", "delivery"])["distance"].agg(["count", "mean", "std", "min", "max"])
print("\nWithin-lane distance std summary:")
print(lane_dist["std"].dropna().describe().to_string())
print("\nSame city pickup==delivery?:", (train["pickup"] == train["delivery"]).sum(), (val["pickup"] == val["delivery"]).sum())
print("Minimum distance in train:", train["distance"].min(), "count == 70.0:", (train["distance"] == 70.0).sum())
print("Minimum distance in val:", val["distance"].min(), "count == 70.0:", (val["distance"] == 70.0).sum())
print("\nRows with distance == 70.0 in train (top 10):")
print(train[train["distance"] == 70.0][["pickup", "delivery", "distance", "hav", "posted_rate", "quote_signal"]].head(10).to_string())

print("\n" + "="*75)
print("3. WHAT DRIVES MARKET_INDEX WITHIN A DAY?")
print("="*75)
# Check market_index std within (date, pickup) or (date, equipment) or (date, lane)
d_std = train.groupby("date_dt")["market_index"].std().mean()
dp_std = train.groupby(["date_dt", "pickup"])["market_index"].std().mean()
de_std = train.groupby(["date_dt", "equipment"])["market_index"].std().mean()
print(f"Mean std within date: {d_std:.6f}")
print(f"Mean std within (date, pickup): {dp_std:.6f}")
print(f"Mean std within (date, equipment): {de_std:.6f}")

# Check if market_index correlates with pickup lat/lon or equipment
print("\nMean market_index by equipment (train):")
print(train.groupby("equipment")["market_index"].agg(["mean", "std"]).to_string())
print("\nSample single day (2025-05-15) market_index across rows:")
print(train[train["date_dt"] == "2025-05-15"][["pickup", "delivery", "equipment", "distance", "market_index", "quote_signal", "posted_rate"]].head(15).to_string())

# Is market_index correlated with pickup city?
mi_by_city = train.groupby("pickup")["market_index"].mean().sort_values()
print("\nLowest 5 and highest 5 pickup cities by mean market_index:")
print(mi_by_city.head(5).to_string())
print(mi_by_city.tail(5).to_string())

print("\n" + "="*75)
print("4. EXTREME RPM / TARGET OUTLIERS & QUOTE_SIGNAL RELATIONSHIP")
print("="*75)
train["qs_pred"] = train["quote_signal"] * train["distance"]
train["ratio_to_qs"] = train["posted_rate"] / train["qs_pred"]
train["diff_to_qs"] = train["posted_rate"] - train["qs_pred"]

print("Ratio posted_rate / (quote_signal * distance) quantiles:")
for q in [0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999]:
    print(f"  q={q:5.3f}: {train['ratio_to_qs'].quantile(q):.4f}")

print("\nInspect top 15 HIGHEST ratio_to_qs rows:")
cols = ["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "qs_pred", "posted_rate", "rpm", "ratio_to_qs"]
print(train.sort_values("ratio_to_qs", ascending=False)[cols].head(15).to_string(index=False))

print("\nInspect top 15 LOWEST ratio_to_qs rows:")
print(train.sort_values("ratio_to_qs", ascending=True)[cols].head(15).to_string(index=False))

print("\nInspect rows where posted_rate < 100:")
print(train[train["posted_rate"] < 100][cols].to_string(index=False))

print("\nInspect top 15 HIGHEST posted_rate rows:")
print(train.sort_values("posted_rate", ascending=False)[cols].head(15).to_string(index=False))

print("\nHow many rows have ratio_to_qs > 3.0 or < 0.35?")
print(f"  ratio_to_qs > 3.0 : {(train['ratio_to_qs'] > 3.0).sum()}")
print(f"  ratio_to_qs > 2.5 : {(train['ratio_to_qs'] > 2.5).sum()}")
print(f"  ratio_to_qs < 0.35: {(train['ratio_to_qs'] < 0.35).sum()}")
print(f"  ratio_to_qs < 0.50: {(train['ratio_to_qs'] < 0.50).sum()}")

# Check if ratio_to_qs correlates with anything (e.g. distance, equipment, month, etc.)
print("\nMedian & Mean ratio_to_qs by equipment:")
print(train.groupby("equipment")["ratio_to_qs"].agg(["median", "mean", "std"]).to_string())

train["dist_bin"] = pd.cut(train["distance"], [0, 150, 300, 500, 800, 1200, 2000, 4000])
print("\nMedian & Mean ratio_to_qs by distance bin:")
print(train.groupby("dist_bin", observed=True)["ratio_to_qs"].agg(["count", "median", "mean", "std"]).to_string())

print("\nMedian & Mean diff (posted_rate - qs*dist) by distance bin:")
print(train.groupby("dist_bin", observed=True)["diff_to_qs"].agg(["count", "median", "mean", "std"]).to_string())

print("\n" + "="*75)
print("5. WEIGHT ANOMALIES IN TRAIN AND VAL")
print("="*75)
for name, d in [("Train", train), ("Val", val)]:
    w = d["weight"]
    print(f"--- {name} ---")
    print(f"  Null: {w.isna().sum()}")
    print(f"  < 0 : {(w < 0).sum()} (min={w.min()})")
    print(f"  == 0: {(w == 0).sum()}")
    print(f"  0 < w < 1000: {((w > 0) & (w < 1000)).sum()}")
    print(f"  > 45000: {(w > 45000).sum()} (max={w.max()})")
    print(f"  > 50000: {(w > 50000).sum()}")
    print(f"  Quantiles (non-null, >0): {w[w > 0].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()}")

# Do negative weight rows have normal posted_rate compared to abs(weight)?
neg_w = train[train["weight"] < 0]
pos_w = train[train["weight"] > 0]
print(f"\nNeg weight rows: mean ratio_to_qs={neg_w['ratio_to_qs'].mean():.4f}, median={neg_w['ratio_to_qs'].median():.4f}")
print(f"Pos weight rows: mean ratio_to_qs={pos_w['ratio_to_qs'].mean():.4f}, median={pos_w['ratio_to_qs'].median():.4f}")
print("Correlation of weight (when >0) with ratio_to_qs:", pos_w["weight"].corr(pos_w["ratio_to_qs"]))
print("Correlation of weight (when >0) with rpm:", pos_w["weight"].corr(pos_w["rpm"]))
# Also check weight effect within distance/equipment
pos_w_dv = pos_w[pos_w["equipment"] == "Dry Van"]
print("Dry Van weight bin mean ratio_to_qs:")
print(pos_w_dv.groupby(pd.qcut(pos_w_dv["weight"], 5))["ratio_to_qs"].agg(["count", "mean", "median"]).to_string())

print("\n" + "="*75)
print("6. VALIDATION.CSV TEMPORAL BREAKDOWN & DATA QUALITY")
print("="*75)
val["year_month"] = val["date_dt"].dt.to_period("M")
print("Validation monthly stats:")
print(val.groupby("year_month").agg(
    rows=("load_id", "size"),
    min_date=("date_dt", "min"),
    max_date=("date_dt", "max"),
    mean_dist=("distance", "mean"),
    mean_mi=("market_index", "mean"),
    null_mi=("market_index", lambda s: s.isna().sum()),
    mean_qs=("quote_signal", "mean"),
    null_wt=("weight", lambda s: s.isna().sum()),
    neg_wt=("weight", lambda s: (s < 0).sum()),
).to_string())

print("\nValidation quote_signal quantiles vs Train:")
print("Train qs:", train["quote_signal"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict())
print("Val   qs:", val["quote_signal"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict())

print("\nValidation Lexington -> Fort Wayne rows:")
val_lfw = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
print(val_lfw[["load_id", "date", "equipment", "distance", "weight", "market_index", "quote_signal"]].to_string(index=False))

print("\n" + "="*75)
print("7. CHECKING DATE & STRING FORMATTING / WHITESPACE / SORTING")
print("="*75)
for col in ["pickup", "delivery", "equipment"]:
    tr_strip = train[col].str.strip() != train[col]
    va_strip = val[col].str.strip() != val[col]
    print(f"Column {col}: train leading/trailing spaces={tr_strip.sum()}, val={va_strip.sum()}")

print("\nIs train sorted by date?", train["date_dt"].is_monotonic_increasing)
print("Is val sorted by date?", val["date_dt"].is_monotonic_increasing)
print("Train daily row count min/mean/max:", train.groupby("date_dt").size().agg(["min", "mean", "max"]).to_dict())
print("Val   daily row count min/mean/max:", val.groupby("date_dt").size().agg(["min", "mean", "max"]).to_dict())

# Check quote_signal <= 0 or weird values
print("\nquote_signal <= 0 in train:", (train["quote_signal"] <= 0).sum(), "in val:", (val["quote_signal"] <= 0).sum())
print("distance <= 0 in train:", (train["distance"] <= 0).sum(), "in val:", (val["distance"] <= 0).sum())
