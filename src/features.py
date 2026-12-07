"""Cleaning + leak-free feature construction for the freight-rate assessment.

Design rules (each one exists to prevent a specific mistake found in the EDA):

* ``quote_signal`` is kept in the cleaned frame (Baseline 0 needs it) but is NEVER
  emitted by :class:`FeatureBuilder` -- it is exact in some months, inverted in
  others and pure noise in Aug / Nov-Dec.
* Raw ``month`` / ``doy`` are NEVER model features. Train has no Nov/Dec rows, so
  tree models cannot extrapolate on them. Only extrapolatable calendar features
  (day-of-week, quarter-end ramp, day-of-quarter) are produced.
* Anything *learned from labels or from a training fold* (weight medians per
  equipment) lives in ``FeatureBuilder.fit`` and is applied unchanged to other
  folds. Anything that is a pure function of *features of the same dataset*
  (same-date market_index mean) is computed once in :func:`clean_frame`, exactly
  as it can be computed at inference time on ``validation.csv``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
TARGET = "posted_rate"

EQUIPMENT_CANON = {"dry van": "Dry Van", "flatbed": "Flatbed", "reefer": "Reefer"}
EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

# Columns that must never reach a model's feature matrix.
FORBIDDEN_MODEL_COLS = frozenset(
    {"quote_signal", "month", "doy", TARGET, "rpm", "log_rpm", "load_id", "date", "date_dt"}
)

# Columns derived from the label; hidden from validation-fold frames by the harness.
TARGET_DERIVED_COLS = (TARGET, "rpm", "log_rpm")

# Fixed December-chart inputs (mirrors score.py).
DEC_DATES = pd.date_range("2025-12-01", "2025-12-31", freq="D")
DEC_FIXED = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360.0,
    "equipment": "Dry Van",
    "weight": 32_000.0,
}
DEC_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]

_REQUIRED_NUMERIC = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"]
_OPTIONAL_NUMERIC = ["weight", "market_index", "quote_signal"]

_FILE_NAMES = {
    "train": ["train-test.csv", "train_test.csv"],
    "val": ["validation.csv"],
    "dec": ["december-chart-inputs.csv", "december_chart_inputs.csv"],
}

# Expected calendar coverage (from the EDA). Hard-checked so a mis-parsed date
# (e.g. day-first vs month-first) fails loudly instead of silently corrupting splits.
TRAIN_DATE_RANGE = ("2025-01-01", "2025-10-31")
VAL_DATE_RANGE = ("2025-11-01", "2025-12-31")


# --------------------------------------------------------------------------- #
# Paths / IO
# --------------------------------------------------------------------------- #
def find_root(start: Path | None = None) -> Path:
    """Repository root, whether launched from ``src/`` or from the root."""
    cwd = (start or Path.cwd()).resolve()
    return cwd.parent if cwd.name == "src" else cwd


def find_data_file(root: Path, key: str) -> Path:
    """Locate a raw CSV under ``<root>/data`` (preferred) or ``<root>``."""
    searched = []
    for folder in (root / "data", root):
        for name in _FILE_NAMES[key]:
            path = folder / name
            searched.append(str(path))
            if path.is_file():
                return path
    raise FileNotFoundError(f"Could not find {key!r} data file. Looked for:\n  " + "\n  ".join(searched))


def read_raw(root: Path | None = None) -> dict[str, pd.DataFrame]:
    root = find_root() if root is None else Path(root)
    return {key: pd.read_csv(find_data_file(root, key)) for key in ("train", "val", "dec")}


# --------------------------------------------------------------------------- #
# Market-index helpers
# --------------------------------------------------------------------------- #
def daily_market_index_series(df: pd.DataFrame, col: str = "market_index") -> tuple[pd.Series, int]:
    """Date-level mean of ``col`` over a continuous daily calendar.

    Days with no observed value (every row missing, or no rows at all) are filled
    from the nearest observed days (time interpolation, edges carried outward).
    Returns ``(series, n_days_filled)``.
    """
    dates = df["date_dt"].dt.normalize()
    daily = df[col].groupby(dates).mean()  # skipna -> NaN only if all rows missing
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx)
    n_filled = int(daily.isna().sum())
    daily = daily.interpolate(method="time").ffill().bfill()
    if daily.isna().any():
        raise ValueError(f"'{col}' is entirely missing; cannot build a daily series.")
    daily.index.name = "date_dt"
    return daily, n_filled


def add_market_index_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same-date-mean imputation (nearest-date fallback), keeping the raw column.

    Adds ``market_index_raw``, ``market_index_was_missing``,
    ``daily_mean_market_index``; overwrites ``market_index`` with the imputed
    value and adds ``market_index_dev`` (= imputed - daily mean, so 0 for imputed rows).
    Uses only market_index values from the same dataset -- no labels involved.
    """
    out = df.copy()
    out["market_index_raw"] = out["market_index"]
    out["market_index_was_missing"] = out["market_index"].isna().astype(int)
    daily, _ = daily_market_index_series(out, "market_index_raw")
    out["daily_mean_market_index"] = out["date_dt"].dt.normalize().map(daily).astype(float)
    out["market_index"] = out["market_index_raw"].fillna(out["daily_mean_market_index"])
    out["market_index_dev"] = out["market_index"] - out["daily_mean_market_index"]
    if out[["market_index", "daily_mean_market_index", "market_index_dev"]].isna().any().any():
        raise ValueError("market_index imputation left NaNs.")
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features that extrapolate to Nov/Dec (no raw month / day-of-year)."""
    out = df.copy()
    d = out["date_dt"]
    out["day_of_month"] = d.dt.day
    out["is_quarter_end_month"] = (d.dt.month % 3 == 0).astype(int)  # Mar, Jun, Sep, Dec
    out["quarter_end_progress"] = np.where(
        out["is_quarter_end_month"] == 1,
        (d.dt.day - 1) / (d.dt.days_in_month - 1),
        0.0,
    )
    quarter_start = d.dt.to_period("Q").dt.start_time
    out["day_of_quarter"] = (d - quarter_start).dt.days + 1
    return out


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _canonical_equipment(series: pd.Series, name: str) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map(EQUIPMENT_CANON)
    if mapped.isna().any():
        bad = sorted(series[mapped.isna()].astype(str).unique())
        raise ValueError(f"{name}: unknown equipment labels {bad}; expected {sorted(EQUIPMENT_CANON.values())}.")
    return mapped


def _to_float(series: pd.Series, col: str, name: str) -> pd.Series:
    coerced = pd.to_numeric(series, errors="coerce")
    newly_nan = coerced.isna() & series.notna()
    if newly_nan.any():
        raise ValueError(f"{name}: {int(newly_nan.sum())} non-numeric values in '{col}'.")
    coerced = coerced.astype(float)
    if np.isinf(coerced).any():
        raise ValueError(f"{name}: infinite values in '{col}'.")
    return coerced


def clean_frame(df: pd.DataFrame, *, has_target: bool, name: str) -> pd.DataFrame:
    """Row-level cleaning. Stateless: nothing here is learned from labels."""
    required = (
        ["load_id", "pickup", "delivery", "equipment", "date"]
        + _REQUIRED_NUMERIC
        + _OPTIONAL_NUMERIC
        + ([TARGET] if has_target else [])
    )
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}: missing columns {missing_cols}.")

    out = df.copy()
    if out["load_id"].isna().any() or out["load_id"].duplicated().any():
        raise ValueError(f"{name}: load_id has missing or duplicate values.")

    for col in ("pickup", "delivery"):
        out[col] = out[col].astype(str).str.strip()
    out["equipment"] = _canonical_equipment(out["equipment"], name)

    for col in _REQUIRED_NUMERIC + _OPTIONAL_NUMERIC + ([TARGET] if has_target else []):
        out[col] = _to_float(out[col], col, name)
    for col in _REQUIRED_NUMERIC + ([TARGET] if has_target else []):
        if out[col].isna().any():
            raise ValueError(f"{name}: unexpected missing values in '{col}'.")
    if (out["distance"] <= 0).any():
        raise ValueError(f"{name}: non-positive distance values.")
    if has_target and (out[TARGET] <= 0).any():
        raise ValueError(f"{name}: non-positive {TARGET} values.")

    out["date_dt"] = pd.to_datetime(out["date"], format="mixed", dayfirst=False).dt.normalize()

    # Sign-flipped weights: keep magnitude + flag. Missing weight stays NaN here;
    # it is imputed fold-safely inside FeatureBuilder.
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight_is_missing"] = out["weight"].isna().astype(int)
    out["weight_clean"] = out["weight"].abs()

    out["month"] = out["date_dt"].dt.month  # diagnostics / splitting only
    out["dow"] = out["date_dt"].dt.dayofweek
    out["doy"] = out["date_dt"].dt.dayofyear  # diagnostics only (never a model feature)
    out["lane"] = out["pickup"] + " -> " + out["delivery"]
    if has_target:
        out["rpm"] = out[TARGET] / out["distance"]

    out = add_market_index_features(out)
    out = add_calendar_features(out)
    return out.reset_index(drop=True)


def city_coordinate_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city across all frames; raises if a city has two."""
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    allc = pd.concat(parts, ignore_index=True)
    allc[["lat", "lon"]] = allc[["lat", "lon"]].round(5)
    allc = allc.drop_duplicates()
    dup = allc.groupby("city").size()
    if (dup > 1).any():
        raise ValueError(f"Cities with more than one coordinate pair: {sorted(dup[dup > 1].index)}")
    return allc.set_index("city").sort_index()


# --------------------------------------------------------------------------- #
# Leak-free feature builder
# --------------------------------------------------------------------------- #
@dataclass
class FeatureBuilder:
    """Turns a *cleaned* frame into a numeric, NaN-free model matrix.

    ``fit`` learns only the per-equipment median weight from the frame it is given
    (call it on the training fold). ``transform`` applies those medians anywhere.
    Set ``include_market_index=False`` for the December date+route chart model.
    """

    include_market_index: bool = True
    weight_medians_: dict | None = None
    global_weight_median_: float | None = None

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        known = df.loc[df["weight_clean"].notna()]
        if known.empty:
            raise ValueError("No non-missing weights to fit medians on.")
        self.weight_medians_ = known.groupby("equipment")["weight_clean"].median().to_dict()
        self.global_weight_median_ = float(known["weight_clean"].median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.weight_medians_ is None:
            raise RuntimeError("FeatureBuilder is not fitted.")
        X = pd.DataFrame(index=df.index)
        X["distance"] = df["distance"].astype(float)
        X["log_distance"] = np.log(X["distance"])

        fill = df["equipment"].map(self.weight_medians_).astype(float).fillna(self.global_weight_median_)
        X["weight"] = df["weight_clean"].astype(float).fillna(fill)
        X["weight_was_negative"] = df["weight_was_negative"].astype(int)
        X["weight_is_missing"] = df["weight_is_missing"].astype(int)

        X["eq_code"] = df["equipment"].map(EQUIPMENT_CODES).astype(int)
        X["eq_flatbed"] = (df["equipment"] == "Flatbed").astype(int)
        X["eq_reefer"] = (df["equipment"] == "Reefer").astype(int)

        for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
            X[col] = df[col].astype(float)
        X["delta_lat"] = X["delivery_lat"] - X["pickup_lat"]
        X["delta_lon"] = X["delivery_lon"] - X["pickup_lon"]

        if self.include_market_index:
            for col in ("market_index", "daily_mean_market_index", "market_index_dev", "market_index_was_missing"):
                X[col] = df[col]

        X["dow"] = df["dow"].astype(int)
        X["is_quarter_end_month"] = df["is_quarter_end_month"].astype(int)
        X["quarter_end_progress"] = df["quarter_end_progress"].astype(float)
        X["day_of_quarter"] = df["day_of_quarter"].astype(int)

        leaked = FORBIDDEN_MODEL_COLS & set(X.columns)
        if leaked:
            raise AssertionError(f"Forbidden columns in feature matrix: {sorted(leaked)}")
        values = X.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad = X.columns[~np.isfinite(values).all(axis=0)].tolist()
            raise ValueError(f"Non-finite values in feature columns: {bad}")
        return X

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def make_log_rpm(df: pd.DataFrame) -> pd.Series:
    """Modeling target: log of rate per mile."""
    return np.log(df[TARGET] / df["distance"])


def rate_from_log_rpm(log_rpm: Iterable[float], distance: Iterable[float]) -> np.ndarray:
    """Back-transform predictions to dollars."""
    return np.exp(np.asarray(log_rpm, dtype=float)) * np.asarray(distance, dtype=float)


# --------------------------------------------------------------------------- #
# December chart frame
# --------------------------------------------------------------------------- #
def build_december_frame(dec_raw: pd.DataFrame, coords: pd.DataFrame, val_clean: pd.DataFrame) -> pd.DataFrame:
    """Feature-ready December frame (the raw 7-column file is left untouched).

    * Lexington / Fort Wayne coordinates come from the train+val city table.
    * ``market_index`` / ``daily_mean_market_index`` are the *observed* daily means
      for the same dates in ``validation.csv`` (features only, no labels). They are
      NaN if a December date is not covered; ``FeatureBuilder(include_market_index=False)``
      ignores them for the date+route model.
    """
    if list(dec_raw.columns) != DEC_COLUMNS:
        raise ValueError(f"December file columns must be exactly {DEC_COLUMNS}.")
    d = dec_raw.copy()
    for col in ("pickup", "delivery"):
        d[col] = d[col].astype(str).str.strip()
    d["equipment"] = _canonical_equipment(d["equipment"], "december")
    for col in ("distance", "weight"):
        d[col] = _to_float(d[col], col, "december")
    d["date_dt"] = pd.to_datetime(d["date"], format="mixed", dayfirst=False).dt.normalize()

    if len(d) != 31 or d["date_dt"].duplicated().any() or set(d["date_dt"]) != set(DEC_DATES):
        raise ValueError("December file must have one row for each day 2025-12-01 .. 2025-12-31.")
    for col, expected in DEC_FIXED.items():
        ok = np.isclose(d[col], expected).all() if isinstance(expected, float) else (d[col] == expected).all()
        if not ok:
            raise ValueError(f"December '{col}' must be {expected!r} for every row.")

    for side in ("pickup", "delivery"):
        unknown = sorted(set(d[side]) - set(coords.index))
        if unknown:
            raise ValueError(f"No coordinates for December {side} city {unknown}.")
        d[f"{side}_lat"] = d[side].map(coords["lat"]).astype(float)
        d[f"{side}_lon"] = d[side].map(coords["lon"]).astype(float)

    d["weight_clean"] = d["weight"].abs()
    d["weight_was_negative"] = 0
    d["weight_is_missing"] = 0
    d["month"] = d["date_dt"].dt.month
    d["dow"] = d["date_dt"].dt.dayofweek
    d["doy"] = d["date_dt"].dt.dayofyear
    d["lane"] = d["pickup"] + " -> " + d["delivery"]

    val_daily, _ = daily_market_index_series(val_clean, "market_index_raw")
    d["daily_mean_market_index"] = d["date_dt"].map(val_daily).astype(float)
    d["market_index"] = d["daily_mean_market_index"]
    d["market_index_dev"] = np.where(d["market_index"].notna(), 0.0, np.nan)
    d["market_index_was_missing"] = 0
    return add_calendar_features(d).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# One-call loader
# --------------------------------------------------------------------------- #
def _check_date_range(df: pd.DataFrame, lo_hi: tuple[str, str], name: str) -> None:
    lo, hi = pd.Timestamp(lo_hi[0]), pd.Timestamp(lo_hi[1])
    if df["date_dt"].min() < lo or df["date_dt"].max() > hi:
        raise ValueError(
            f"{name}: dates span {df['date_dt'].min().date()} .. {df['date_dt'].max().date()}, "
            f"expected within {lo.date()} .. {hi.date()}. Check month/day parsing."
        )


def load_all(root: Path | None = None) -> dict:
    """Read, clean and validate everything. Returns a dict of frames."""
    raw = read_raw(root)
    train = clean_frame(raw["train"], has_target=True, name="train-test")
    val = clean_frame(raw["val"], has_target=False, name="validation")
    _check_date_range(train, TRAIN_DATE_RANGE, "train-test")
    _check_date_range(val, VAL_DATE_RANGE, "validation")
    if len(val) != 12_000:
        raise ValueError(f"validation has {len(val)} rows; score.py expects 12,000.")
    coords = city_coordinate_table(train, val)
    dec = build_december_frame(raw["dec"], coords, val)
    return {"train": train, "val": val, "dec_raw": raw["dec"], "dec": dec, "coords": coords}
