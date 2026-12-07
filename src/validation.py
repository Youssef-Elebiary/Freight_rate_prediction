"""Time-aware validation harness for the freight-rate assessment.

Why these splits (validation.csv = Nov-Dec 2025, trained on Jan-Oct 2025):

* ``primary_holdout``      Train Jan-Aug -> validate Sep-Oct. Forward in time, two months.
* ``rolling_origin_splits``Expanding-window folds so choices aren't tuned to one split.
* ``cold_start_folds``     Hold out 8 cities (train never sees them) -> mimics the 8
                           unseen cities (12.06% of rows) in validation.csv.
* time + cold-start        Both shifts at once (the closest mimic of the real test).

Safety guarantees enforced by code (not by convention):

* ``validate_split`` asserts no row overlap, strict time ordering for time splits and
  that held-out cities never touch the training rows.
* ``run_split`` hands ``predict_fn`` a validation frame with the label (and label-derived
  columns) REMOVED, and strips the label-derived outlier diagnostics from both frames.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

try:
    from .features import EQUIPMENT_CODES, TARGET, TARGET_DERIVED_COLS
except ImportError:
    from features import EQUIPMENT_CODES, TARGET, TARGET_DERIVED_COLS

# Diagnostic columns computed with the help of labels over the WHOLE training file.
# They are for error analysis only and are hidden from predict_fn.
OUTLIER_DIAGNOSTIC_COLS = ("core_ratio", "is_label_outlier", "outlier_side")

DEFAULT_COLD_START_FRAC = 0.1206  # 1,447 / 12,000 validation rows touch an unseen city


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    name: str
    kind: str  # "time" | "cold_start" | "time_cold_start"
    train_idx: np.ndarray
    val_idx: np.ndarray
    meta: dict = field(default_factory=dict)


def _months(df: pd.DataFrame) -> np.ndarray:
    if df["date_dt"].dt.year.nunique() != 1:
        raise ValueError("Month-based splits assume a single calendar year.")
    return df["date_dt"].dt.month.to_numpy()


def time_split(df: pd.DataFrame, train_months: Sequence[int], val_months: Sequence[int], name: str) -> Split:
    if max(train_months) >= min(val_months):
        raise ValueError("Train months must all precede validation months.")
    m = _months(df)
    return Split(
        name=name,
        kind="time",
        train_idx=np.flatnonzero(np.isin(m, list(train_months))),
        val_idx=np.flatnonzero(np.isin(m, list(val_months))),
        meta={"train_months": tuple(train_months), "val_months": tuple(val_months)},
    )


def primary_holdout(df: pd.DataFrame) -> Split:
    """Jan-Aug -> Sep-Oct."""
    return time_split(df, range(1, 9), (9, 10), "primary_Jan-Aug_to_Sep-Oct")


def rolling_origin_splits(
    df: pd.DataFrame,
    val_month_groups: Sequence[Sequence[int]] = ((6,), (7,), (8,), (9, 10)),
    first_train_month: int = 1,
) -> list[Split]:
    """Expanding-window folds: train on every month from ``first_train_month`` up to the fold."""
    splits = []
    for group in val_month_groups:
        label = "-".join(f"M{g}" for g in group)
        splits.append(
            time_split(df, range(first_train_month, min(group)), tuple(group), f"rolling_val_{label}")
        )
    return splits


def choose_cold_start_cities(
    df: pd.DataFrame,
    *,
    n_cities: int = 8,
    target_frac: float = DEFAULT_COLD_START_FRAC,
    window_mask: np.ndarray | None = None,
    exclude: Sequence[str] = (),
    seed: int = 42,
    n_restarts: int = 8,
    max_passes: int = 6,
    tolerance: float = 0.02,
) -> tuple[list[str], float]:
    """Pick ``n_cities`` whose rows (pickup OR delivery) make up ~``target_frac`` of the window.

    Randomised restarts + best-swap local search; deterministic for a given seed.
    Warns if the achieved fraction misses ``target_frac`` by more than ``tolerance``
    (then lower/raise ``n_cities``). Returns ``(sorted_cities, achieved_fraction)``.
    """
    cities = sorted((set(df["pickup"]) | set(df["delivery"])) - set(exclude))
    if len(cities) < n_cities:
        raise ValueError("Not enough candidate cities left to hold out.")
    window = np.ones(len(df), dtype=bool) if window_mask is None else np.asarray(window_mask, dtype=bool)
    if not window.any():
        raise ValueError("Empty evaluation window for cold-start city selection.")
    pickup, delivery = df["pickup"].to_numpy(), df["delivery"].to_numpy()
    touch = np.stack([((pickup == c) | (delivery == c))[window] for c in cities]).astype(np.int16)  # (C, n_window)

    def frac_of(counts: np.ndarray) -> float:
        return float((counts > 0).mean())

    rng = np.random.default_rng(seed)
    best_gap, best_pick, best_frac = np.inf, None, np.nan
    for _ in range(n_restarts):
        pick = list(rng.choice(len(cities), size=n_cities, replace=False))
        counts = touch[pick].sum(axis=0)
        gap = abs(frac_of(counts) - target_frac)
        for _ in range(max_passes):
            improved = False
            for slot in range(n_cities):
                base = counts - touch[pick[slot]]
                chosen = set(pick)
                for cand in range(len(cities)):
                    if cand in chosen:
                        continue
                    g = abs(frac_of(base + touch[cand]) - target_frac)
                    if g < gap - 1e-12:
                        gap, improved = g, True
                        pick[slot] = cand
                        counts = base + touch[cand]
                        base = counts - touch[cand]
                        chosen = set(pick)
            if not improved or gap < 1e-4:
                break
        if gap < best_gap:
            best_gap, best_pick, best_frac = gap, list(pick), frac_of(counts)
        if best_gap < 1e-4:
            break
    if best_gap > tolerance:
        warnings.warn(
            f"Cold-start selection reached {best_frac:.1%} of rows touching {n_cities} held-out cities "
            f"(target {target_frac:.1%}). Adjust n_cities if you need a closer match.",
            stacklevel=2,
        )
    return sorted(cities[i] for i in best_pick), float(best_frac)


def cold_start_split(
    df: pd.DataFrame,
    held_cities: Sequence[str],
    *,
    train_months: Sequence[int] | None = None,
    val_months: Sequence[int] | None = None,
    name: str,
    meta: dict | None = None,
) -> Split:
    """Train on rows touching NO held-out city; validate on rows touching at least one.

    With ``train_months``/``val_months`` the split is also forward in time.
    """
    if (train_months is None) != (val_months is None):
        raise ValueError("Pass both train_months and val_months, or neither.")
    held = set(held_cities)
    touches = (df["pickup"].isin(held) | df["delivery"].isin(held)).to_numpy()
    if train_months is None:
        train_ok = val_ok = np.ones(len(df), dtype=bool)
        kind = "cold_start"
    else:
        if max(train_months) >= min(val_months):
            raise ValueError("Train months must all precede validation months.")
        m = _months(df)
        train_ok, val_ok = np.isin(m, list(train_months)), np.isin(m, list(val_months))
        kind = "time_cold_start"
    info = {"held_cities": sorted(held), "train_months": train_months, "val_months": val_months}
    info.update(meta or {})
    return Split(name, kind, np.flatnonzero(~touches & train_ok), np.flatnonzero(touches & val_ok), info)


def cold_start_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = 4,
    n_cities: int = 8,
    target_frac: float = DEFAULT_COLD_START_FRAC,
    train_months: Sequence[int] | None = None,
    val_months: Sequence[int] | None = None,
    seed: int = 42,
    name_prefix: str = "cold",
) -> list[Split]:
    """Several cold-start splits with DISJOINT held-out city sets.

    City selection targets ``target_frac`` of the *validation window* so the share of
    unseen-city rows matches validation.csv.
    """
    window = None if val_months is None else np.isin(_months(df), list(val_months))
    used: list[str] = []
    splits = []
    for k in range(n_folds):
        held, frac = choose_cold_start_cities(
            df, n_cities=n_cities, target_frac=target_frac, window_mask=window, exclude=used, seed=seed + k
        )
        used += held
        splits.append(
            cold_start_split(
                df, held, train_months=train_months, val_months=val_months,
                name=f"{name_prefix}_fold{k + 1}", meta={"achieved_val_frac": frac},
            )
        )
    return splits


def validate_split(df: pd.DataFrame, split: Split) -> None:
    """Hard guards. Raises AssertionError on any leakage-shaped mistake."""
    tr, va = split.train_idx, split.val_idx
    assert len(tr) > 0 and len(va) > 0, f"{split.name}: empty train or validation set"
    assert len(np.unique(tr)) == len(tr) and len(np.unique(va)) == len(va), f"{split.name}: duplicate indices"
    assert tr.max() < len(df) and va.max() < len(df), f"{split.name}: index out of range"
    assert np.intersect1d(tr, va).size == 0, f"{split.name}: train/validation rows overlap"
    if split.kind in ("time", "time_cold_start"):
        last_train = df["date_dt"].iloc[tr].max()
        first_val = df["date_dt"].iloc[va].min()
        assert last_train < first_val, f"{split.name}: training dates ({last_train.date()}) not before validation ({first_val.date()})"
    if split.kind in ("cold_start", "time_cold_start"):
        held = set(split.meta["held_cities"])
        train_rows = df.iloc[tr]
        assert not (train_rows["pickup"].isin(held) | train_rows["delivery"].isin(held)).any(), (
            f"{split.name}: held-out cities appear in training rows"
        )
        val_rows = df.iloc[va]
        assert (val_rows["pickup"].isin(held) | val_rows["delivery"].isin(held)).all(), (
            f"{split.name}: validation rows without a held-out city"
        )


def split_summary(df: pd.DataFrame, splits: Sequence[Split]) -> pd.DataFrame:
    """One row per split: sizes, date ranges and the share of validation rows with a city unseen in train."""
    rows = []
    for s in splits:
        validate_split(df, s)
        tr, va = df.iloc[s.train_idx], df.iloc[s.val_idx]
        train_cities = set(tr["pickup"]) | set(tr["delivery"])
        unseen_rows = ~(va["pickup"].isin(train_cities) & va["delivery"].isin(train_cities))
        unseen_cities = (set(va["pickup"]) | set(va["delivery"])) - train_cities
        rows.append(
            {
                "split": s.name,
                "kind": s.kind,
                "n_train": len(tr),
                "n_val": len(va),
                "train_dates": f"{tr['date_dt'].min().date()} .. {tr['date_dt'].max().date()}",
                "val_dates": f"{va['date_dt'].min().date()} .. {va['date_dt'].max().date()}",
                "n_unseen_cities": len(unseen_cities),
                "val_rows_unseen_city_%": round(100 * unseen_rows.mean(), 2),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Label-outlier diagnostics (error analysis only)
# --------------------------------------------------------------------------- #
def flag_label_outliers(
    df: pd.DataFrame, *, low: float = 0.6, high: float = 1.6, n_splits: int = 5, random_state: int = 42
) -> pd.DataFrame:
    """Reproduce the EDA's out-of-fold L1 diagnostic to flag injected label outliers.

    Returns a frame (same index as ``df``) with ``core_ratio`` (= posted_rate / OOF prediction),
    ``is_label_outlier`` and ``outlier_side``. Uses labels over the whole file, so it is
    for the clean-core vs outlier breakdown ONLY -- never for choosing features, training
    rows or hyper-parameters.
    """
    X = pd.DataFrame(
        {
            "distance": df["distance"],
            "log_dist": np.log(df["distance"]),
            "clean_wt": df["weight_clean"],
            "eq_code": df["equipment"].map(EQUIPMENT_CODES).astype(int),
            "pickup_lat": df["pickup_lat"],
            "pickup_lon": df["pickup_lon"],
            "delivery_lat": df["delivery_lat"],
            "delivery_lon": df["delivery_lon"],
            "market_index": df["market_index_raw"],
            "dow": df["dow"],
            "doy": df["doy"],
        }
    )
    y = np.log(df[TARGET] / df["distance"]).to_numpy()
    oof = np.zeros(len(df))
    for tr, va in KFold(n_splits=n_splits, shuffle=False).split(X):
        model = HistGradientBoostingRegressor(
            max_iter=200, loss="absolute_error", random_state=random_state, categorical_features=["eq_code"]
        )
        model.fit(X.iloc[tr], y[tr])
        oof[va] = model.predict(X.iloc[va])
    ratio = df[TARGET].to_numpy() / (np.exp(oof) * df["distance"].to_numpy())
    is_out = (ratio < low) | (ratio > high)
    side = np.where(ratio < low, "low", np.where(ratio > high, "high", "none"))
    return pd.DataFrame(
        {"core_ratio": ratio, "is_label_outlier": is_out, "outlier_side": side}, index=df.index
    )


# --------------------------------------------------------------------------- #
# Metrics + harness
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict:
    """MAPE / median APE / MAE / RMSE on raw dollar targets."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if len(y_true) == 0:
        return {"n": 0, "MAPE_%": np.nan, "MdAPE_%": np.nan, "MAE": np.nan, "RMSE": np.nan}
    if not np.isfinite(y_pred).all():
        raise ValueError("Predictions contain NaN/inf.")
    if (y_true <= 0).any():
        raise ValueError("MAPE needs strictly positive targets.")
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "n": int(len(y_true)),
        "MAPE_%": float(100 * ape.mean()),
        "MdAPE_%": float(100 * np.median(ape)),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
    }


def evaluate_predictions(val_df: pd.DataFrame, y_pred: np.ndarray, flag_col: str = "is_label_outlier") -> pd.DataFrame:
    """Metrics on raw, unfiltered targets, plus a clean-core vs outlier breakdown if flags exist."""
    y_true = val_df[TARGET].to_numpy()
    y_pred = np.asarray(y_pred, dtype=float)
    rows = [{"group": "All rows", **regression_metrics(y_true, y_pred)}]
    if flag_col in val_df.columns:
        out = val_df[flag_col].to_numpy(dtype=bool)
        rows.append({"group": "Clean core", **regression_metrics(y_true[~out], y_pred[~out])})
        rows.append({"group": "Label outliers", **regression_metrics(y_true[out], y_pred[out])})
    return pd.DataFrame(rows)


PredictFn = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def run_split(predict_fn: PredictFn, df: pd.DataFrame, split: Split) -> tuple[pd.DataFrame, np.ndarray]:
    """Evaluate ``predict_fn(train_df, val_df) -> predicted_rate`` on one split.

    ``val_df`` has the label and label-derived columns removed; outlier diagnostics are
    removed from both frames. Predictions must be finite and strictly positive
    (score.py rejects non-positive rates).
    """
    validate_split(df, split)
    train_df = df.iloc[split.train_idx].drop(columns=[c for c in OUTLIER_DIAGNOSTIC_COLS if c in df.columns]).copy()
    val_full = df.iloc[split.val_idx]
    hidden = [c for c in (*TARGET_DERIVED_COLS, *OUTLIER_DIAGNOSTIC_COLS) if c in df.columns]
    val_df = val_full.drop(columns=hidden).copy()
    assert TARGET not in val_df.columns, "label leaked into validation frame"

    preds = np.asarray(predict_fn(train_df, val_df), dtype=float).ravel()
    if preds.shape[0] != len(val_df):
        raise ValueError(f"{split.name}: predict_fn returned {preds.shape[0]} predictions for {len(val_df)} rows")
    if not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError(f"{split.name}: predictions must be finite and > 0")

    metrics = evaluate_predictions(val_full, preds)
    metrics.insert(0, "kind", split.kind)
    metrics.insert(0, "split", split.name)
    return metrics, preds


def run_splits(predict_fn: PredictFn, df: pd.DataFrame, splits: Sequence[Split]) -> pd.DataFrame:
    """Run several splits and stack the per-split metric tables."""
    return pd.concat([run_split(predict_fn, df, s)[0] for s in splits], ignore_index=True)


def summarize_folds(metrics: pd.DataFrame, group: str = "All rows") -> pd.Series:
    """Mean and std of each metric across folds for one group."""
    sub = metrics[metrics["group"] == group]
    cols = ["MAPE_%", "MdAPE_%", "MAE", "RMSE"]
    return pd.concat([sub[cols].mean().add_suffix("_mean"), sub[cols].std(ddof=0).add_suffix("_std")])
