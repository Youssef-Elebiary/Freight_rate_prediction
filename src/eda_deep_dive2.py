"""
Deep-Dive EDA Part 2: Understanding Data Generating Process, Outliers, and Signals
==================================================================================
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
train["log_ratio_qs"] = np.log(train["ratio_to_qs"])

print("="*75)
print("1. DETAILED DISTRIBUTION OF ratio_to_qs = posted_rate / (quote_signal * distance)")
print("="*75)
bins = [0, 0.25, 0.5, 0.75, 0.85, 0.95, 0.98, 0.995, 1.005, 1.02, 1.05, 1.15, 1.3, 1.5, 2.0, 3.0, 5.0, 20.0]
counts = pd.cut(train["ratio_to_qs"], bins=bins).value_counts().sort_index()
for interval, cnt in counts.items():
    print(f"  {str(interval):18s}: {cnt:6d} ({cnt/len(train)*100:5.2f}%)")

# Look closely at rows where ratio_to_qs is around 1.0 vs > 1.05 vs < 0.95
print("\nRows with ratio_to_qs between 0.97 and 1.03:", ((train["ratio_to_qs"] >= 0.97) & (train["ratio_to_qs"] <= 1.03)).sum(), f"({((train['ratio_to_qs'] >= 0.97) & (train['ratio_to_qs'] <= 1.03)).mean()*100:.2f}%)")
print("Rows with ratio_to_qs > 1.5:", (train["ratio_to_qs"] > 1.5).sum(), f"({(train['ratio_to_qs'] > 1.5).mean()*100:.2f}%)")
print("Rows with ratio_to_qs < 0.7:", (train["ratio_to_qs"] < 0.7).sum(), f"({(train['ratio_to_qs'] < 0.7).mean()*100:.2f}%)")

# Sample 20 random rows with 0.95 < ratio < 1.05 vs > 1.5 vs < 0.7
print("\nSample 15 random rows with ratio_to_qs > 1.5:")
cols = ["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm", "ratio_to_qs"]
print(train[train["ratio_to_qs"] > 1.5][cols].sample(15, random_state=42).to_string(index=False))

print("\nSample 15 random rows with ratio_to_qs < 0.7:")
print(train[train["ratio_to_qs"] < 0.7][cols].sample(15, random_state=42).to_string(index=False))

print("\nSample 15 random rows with 1.05 < ratio_to_qs < 1.5:")
print(train[(train["ratio_to_qs"] > 1.05) & (train["ratio_to_qs"] < 1.5)][cols].sample(15, random_state=42).to_string(index=False))

print("\n" + "="*75)
print("2. WHAT PREDICTS quote_signal AND WHAT DOES posted_rate ADD OVER quote_signal?")
print("="*75)
# Check monthly evolution of posted_rate/dist vs quote_signal vs market_index
train["month"] = train["date_dt"].dt.month
print("Monthly comparison of rpm, quote_signal, ratio_to_qs, market_index:")
print(train.groupby("month").agg(
    n=("posted_rate", "size"),
    mean_rpm=("rpm", "mean"),
    median_rpm=("rpm", "median"),
    mean_qs=("quote_signal", "mean"),
    median_qs=("quote_signal", "median"),
    mean_ratio=("ratio_to_qs", "mean"),
    median_ratio=("ratio_to_qs", "median"),
    mean_mi=("market_index", "mean"),
).round(4).to_string())

# Correlation of quote_signal with other variables
print("\nCorrelation of quote_signal with numerical features (train):")
num = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "rpm", "posted_rate"]
print(train[num + ["quote_signal"]].corr()["quote_signal"].round(4).to_string())

print("\nCorrelation of log_ratio_qs = log(posted_rate / (qs*dist)) with features (train):")
train["log_dist"] = np.log(train["distance"])
train["clean_weight"] = train["weight"].abs()
print(train[["distance", "log_dist", "clean_weight", "market_index", "quote_signal",
             "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "log_ratio_qs"]].corr()["log_ratio_qs"].round(4).to_string())

print("\nMean & median quote_signal by equipment:")
print(train.groupby("equipment")[["quote_signal", "rpm", "ratio_to_qs"]].agg(["mean", "median", "std"]).round(4).to_string())

print("\n" + "="*75)
print("3. INVESTIGATING WEIGHT BOUNDARIES & ANOMALIES")
print("="*75)
for name, d in [("Train", train), ("Val", val)]:
    w = d["weight"]
    print(f"--- {name} ---")
    print("  count == 47500 :", (w == 47500).sum())
    print("  count == -47500:", (w == -47500).sum())
    print("  count == 5000  :", (w == 5000).sum())
    print("  count < 0      :", (w < 0).sum())
    print("  abs(neg_w) min/max:", w[w < 0].abs().min(), w[w < 0].abs().max())
    print("  pos_w min/max     :", w[w > 0].min(), w[w > 0].max())
    # Top 5 most frequent exact weights
    print("  top 5 repeated weight values:\n", w.value_counts().head(5).to_string())

print("\n" + "="*75)
print("4. INVESTIGATING EXTREME OUTLIERS IN posted_rate / ratio_to_qs")
print("="*75)
# Are extreme ratio_to_qs rows (say > 2.5 or < 0.5) concentrated in specific months, cities, equipment, or quote_signal?
outliers_hi = train[train["ratio_to_qs"] > 2.5]
outliers_lo = train[train["ratio_to_qs"] < 0.5]
normal      = train[(train["ratio_to_qs"] >= 0.7) & (train["ratio_to_qs"] <= 1.5)]

print(f"Count normal [0.7, 1.5]: {len(normal)} ({len(normal)/len(train)*100:.2f}%)")
print(f"Count high (>2.5)      : {len(outliers_hi)} ({len(outliers_hi)/len(train)*100:.2f}%)")
print(f"Count low (<0.5)       : {len(outliers_lo)} ({len(outliers_lo)/len(train)*100:.2f}%)")

print("\nHigh outliers (>2.5) by month (% of month):")
print((outliers_hi.groupby("month").size() / train.groupby("month").size() * 100).round(2).to_string())

print("\nLow outliers (<0.5) by month (% of month):")
print((outliers_lo.groupby("month").size() / train.groupby("month").size() * 100).round(2).to_string())

print("\nHigh outliers (>2.5) by equipment (% of equip):")
print((outliers_hi.groupby("equipment").size() / train.groupby("equipment").size() * 100).round(2).to_string())

print("\nLow outliers (<0.5) by equipment (% of equip):")
print((outliers_lo.groupby("equipment").size() / train.groupby("equipment").size() * 100).round(2).to_string())

print("\nMean distance, weight, quote_signal, market_index for normal vs high vs low:")
summary = pd.DataFrame({
    "normal": normal[["distance", "clean_weight", "quote_signal", "market_index", "rpm", "posted_rate"]].mean(),
    "high_outlier (>2.5)": outliers_hi[["distance", "clean_weight", "quote_signal", "market_index", "rpm", "posted_rate"]].mean(),
    "low_outlier (<0.5)": outliers_lo[["distance", "clean_weight", "quote_signal", "market_index", "rpm", "posted_rate"]].mean(),
}).round(3)
print(summary.to_string())

# Check if high/low outliers correlate with missing weight, negative weight, or missing market_index!
print("\nOutlier rate when weight is negative vs positive vs missing:")
train["wt_status"] = np.where(train["weight"].isna(), "missing", np.where(train["weight"] < 0, "negative", "positive"))
print(train.groupby("wt_status").agg(
    n=("posted_rate", "size"),
    hi_pct=("ratio_to_qs", lambda s: (s > 2.5).mean() * 100),
    lo_pct=("ratio_to_qs", lambda s: (s < 0.5).mean() * 100),
    median_ratio=("ratio_to_qs", "median"),
    mean_ratio=("ratio_to_qs", "mean"),
).round(3).to_string())

print("\nOutlier rate when market_index is missing vs present:")
train["mi_status"] = np.where(train["market_index"].isna(), "missing", "present")
print(train.groupby("mi_status").agg(
    n=("posted_rate", "size"),
    hi_pct=("ratio_to_qs", lambda s: (s > 2.5).mean() * 100),
    lo_pct=("ratio_to_qs", lambda s: (s < 0.5).mean() * 100),
    median_ratio=("ratio_to_qs", "median"),
    mean_ratio=("ratio_to_qs", "mean"),
).round(3).to_string())

print("\n" + "="*75)
print("5. INVESTIGATING WHEN ratio_to_qs IS > 1.05 (NOT EXTREME, E.G. 1.05 - 2.0)")
print("="*75)
# Wait: earlier we saw 25%=0.99, 50%=1.004, 75%=1.091, 90%=1.365!
# Why are rows between 1.05 and 2.0 elevated?
mod_hi = train[(train["ratio_to_qs"] > 1.05) & (train["ratio_to_qs"] <= 2.5)]
exact_ish = train[(train["ratio_to_qs"] >= 0.95) & (train["ratio_to_qs"] <= 1.05)]
print(f"Count [0.95, 1.05]: {len(exact_ish)} ({len(exact_ish)/len(train)*100:.2f}%)")
print(f"Count (1.05, 2.50]: {len(mod_hi)} ({len(mod_hi)/len(train)*100:.2f}%)")
print("Mean features comparison:")
print(pd.DataFrame({
    "exact [0.95, 1.05]": exact_ish[["distance", "clean_weight", "quote_signal", "market_index", "rpm"]].mean(),
    "mod_hi (1.05, 2.5]": mod_hi[["distance", "clean_weight", "quote_signal", "market_index", "rpm"]].mean(),
}).round(3).to_string())

print("\nEquipment breakdown in exact vs mod_hi:")
print("exact:\n", exact_ish["equipment"].value_counts(normalize=True).round(3).to_string())
print("mod_hi:\n", mod_hi["equipment"].value_counts(normalize=True).round(3).to_string())

# Check day-of-week & holiday effects on rpm, market_index, quote_signal, ratio_to_qs
print("\n" + "="*75)
print("6. DAILY TIME SERIES: HOLIDAYS & WEEKLY PATTERNS (TRAIN + VAL)")
print("="*75)
train["dow"] = train["date_dt"].dt.dayofweek
print("Train by day-of-week (0=Mon .. 6=Sun):")
print(train.groupby("dow").agg(
    mean_rpm=("rpm", "mean"),
    median_rpm=("rpm", "median"),
    mean_qs=("quote_signal", "mean"),
    mean_mi=("market_index", "mean"),
    mean_ratio=("ratio_to_qs", "mean"),
    median_ratio=("ratio_to_qs", "median"),
).round(4).to_string())

# Check major 2025 US holidays in train: Jan 1, May 26 (Memorial Day), Jul 4, Sep 1 (Labor Day)
holidays = ["2025-01-01", "2025-05-26", "2025-07-04", "2025-09-01"]
print("\nAround major holidays in train (+/- 2 days):")
for h in holidays:
    hd = pd.to_datetime(h)
    sub = train[(train["date_dt"] >= hd - pd.Timedelta(days=2)) & (train["date_dt"] <= hd + pd.Timedelta(days=2))]
    print(f"\nHoliday {h}:")
    print(sub.groupby("date_dt").agg(
        n=("posted_rate", "size"),
        mean_rpm=("rpm", "mean"),
        mean_qs=("quote_signal", "mean"),
        mean_mi=("market_index", "mean"),
        median_ratio=("ratio_to_qs", "median"),
    ).round(4).to_string())

# Check Nov-Dec holidays in val (Thanksgiving 2025-11-27, Christmas 2025-12-25)
print("\nValidation around Thanksgiving (2025-11-27) and Christmas (2025-12-25):")
for h in ["2025-11-27", "2025-12-25"]:
    hd = pd.to_datetime(h)
    sub = val[(val["date_dt"] >= hd - pd.Timedelta(days=3)) & (val["date_dt"] <= hd + pd.Timedelta(days=3))]
    print(f"\nVal Holiday {h}:")
    print(sub.groupby("date_dt").agg(
        n=("load_id", "size"),
        mean_qs=("quote_signal", "mean"),
        mean_mi=("market_index", "mean"),
    ).round(4).to_string())
