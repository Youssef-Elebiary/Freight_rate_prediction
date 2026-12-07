"""Model definitions, feature enrichment, and Baseline Ladder predictors.

Every predictor follows the ``validation.py`` contract:
    predict_fn(train_df, val_df) -> np.ndarray of strictly positive dollar rates.
Nothing is ever fitted on ``val_df`` labels, and ``quote_signal`` is used ONLY
in Baseline 0 to demonstrate its regime-switching failure mode.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

try:
    from .features import FeatureBuilder, make_log_rpm, rate_from_log_rpm
except ImportError:
    from features import FeatureBuilder, make_log_rpm, rate_from_log_rpm

MIN_PREDICTED_RATE = 1.0  # safety floor (> 0 as required by score.py)

DIST_BUCKET_EDGES = [0.0, 150.0, 300.0, 500.0, 800.0, 1200.0, 2000.0, 10_000.0]


# --------------------------------------------------------------------------- #
# Baseline 0 & 1: Simple domain baselines
# --------------------------------------------------------------------------- #
def predict_baseline_quote_signal(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
    """Baseline 0: naive quote_signal * distance (no training needed)."""
    preds = val_df["quote_signal"].to_numpy(dtype=float) * val_df["distance"].to_numpy(dtype=float)
    return np.clip(preds, MIN_PREDICTED_RATE, None)


def predict_baseline_bucket_median(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
    """Baseline 1: median rate-per-mile by (distance_bucket, equipment), times distance."""
    tr_b = pd.cut(train_df["distance"], bins=DIST_BUCKET_EDGES, labels=False)
    va_b = pd.cut(val_df["distance"], bins=DIST_BUCKET_EDGES, labels=False)

    tr_rpm = train_df["posted_rate"] / train_df["distance"]
    eq_medians = tr_rpm.groupby(train_df["equipment"]).median().to_dict()
    global_med = float(tr_rpm.median())

    pair_medians = tr_rpm.groupby([tr_b, train_df["equipment"]]).median()
    va_keys = list(zip(va_b, val_df["equipment"]))
    pred_rpm = np.array(
        [pair_medians.get(k, eq_medians.get(k[1], global_med)) for k in va_keys],
        dtype=float,
    )
    return np.clip(pred_rpm * val_df["distance"].to_numpy(dtype=float), MIN_PREDICTED_RATE, None)


# --------------------------------------------------------------------------- #
# Feature enrichment (purely row-level transforms of FeatureBuilder output)
# --------------------------------------------------------------------------- #
def _haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 3958.8
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def enrich_features(X_base: pd.DataFrame) -> pd.DataFrame:
    """Add physics-informed geometric, distance-taper, and interaction features."""
    X = X_base.copy()
    dist = X["distance"].to_numpy(dtype=float)
    X["inv_distance"] = 1.0 / dist
    X["sqrt_distance"] = np.sqrt(dist)

    plat = X["pickup_lat"].to_numpy(dtype=float)
    plon = X["pickup_lon"].to_numpy(dtype=float)
    dlat_col = X["delivery_lat"].to_numpy(dtype=float)
    dlon_col = X["delivery_lon"].to_numpy(dtype=float)

    hav = _haversine_miles(plat, plon, dlat_col, dlon_col)
    X["haversine_distance"] = hav
    X["circuity"] = dist / np.maximum(hav, 1.0)
    X["abs_delta_lat"] = np.abs(X["delta_lat"])
    X["abs_delta_lon"] = np.abs(X["delta_lon"])

    # Bearing angle (smooth directional signal)
    d_lon_rad = np.radians(dlon_col - plon)
    p_lat_r, d_lat_r = np.radians(plat), np.radians(dlat_col)
    bx = np.sin(d_lon_rad) * np.cos(d_lat_r)
    by = np.cos(p_lat_r) * np.sin(d_lat_r) - np.sin(p_lat_r) * np.cos(d_lat_r) * np.cos(d_lon_rad)
    bearing = np.arctan2(bx, by)
    X["bearing_sin"] = np.sin(bearing)
    X["bearing_cos"] = np.cos(bearing)

    # Quarter-end x equipment interaction (discovered in EDA Section 14)
    X["qend_x_flatbed"] = X["quarter_end_progress"] * X["eq_flatbed"]
    X["qend_x_reefer"] = X["quarter_end_progress"] * X["eq_reefer"]
    X["qend_month_x_flatbed"] = X["is_quarter_end_month"] * X["eq_flatbed"]
    X["qend_month_x_reefer"] = X["is_quarter_end_month"] * X["eq_reefer"]

    # Smooth day-of-week harmonics
    dow = X["dow"].to_numpy(dtype=float)
    X["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    X["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    X["is_weekend"] = (dow >= 5).astype(int)

    if "market_index" in X.columns:
        X["log_market_index"] = np.log(np.maximum(X["market_index"].to_numpy(dtype=float), 1e-3))
        X["log_daily_mean_mi"] = np.log(np.maximum(X["daily_mean_market_index"].to_numpy(dtype=float), 1e-3))

    return X


# --------------------------------------------------------------------------- #
# Helper: in-fold outlier trimming (uses train_df ONLY, never val_df)
# --------------------------------------------------------------------------- #
def _in_fold_core_mask(X_tr: pd.DataFrame, y_tr: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Identify clean-core training rows (~98.6%) strictly inside train_df via fast L1 scout."""
    scout = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=150,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        categorical_features=["eq_code"],
        random_state=random_state,
    )
    scout.fit(X_tr, y_tr)
    ratio = np.exp(y_tr - scout.predict(X_tr))
    return (ratio >= 0.6) & (ratio <= 1.6)


def _add_time_trend(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Continuous linear time index in years since 2025-01-01 (for linear trend extrapolation only)."""
    out = X.copy()
    out["time_years"] = (df["date_dt"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float) / 365.0
    return out


# --------------------------------------------------------------------------- #
# Baseline 2: Regularized Spline Linear / Robust Model
# --------------------------------------------------------------------------- #
def _build_spline_pipeline(*, include_market_index: bool, include_time_trend: bool, alpha: float = 2.0):
    spline_cols = [
        "log_distance", "inv_distance", "weight",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    ]
    if include_market_index:
        spline_cols += ["market_index", "daily_mean_market_index"]

    passthrough_num = [
        "quarter_end_progress", "is_quarter_end_month",
        "qend_x_flatbed", "qend_x_reefer",
        "qend_month_x_flatbed", "qend_month_x_reefer",
        "weight_was_negative", "weight_is_missing",
    ]
    if include_time_trend:
        passthrough_num.append("time_years")
    cat_cols = ["eq_code", "dow"]

    ct = ColumnTransformer([
        ("spl", make_pipeline(SplineTransformer(n_knots=6, degree=3), StandardScaler()), spline_cols),
        ("num", StandardScaler(), passthrough_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return make_pipeline(ct, Ridge(alpha=alpha))


def make_spline_predictor(
    *,
    include_market_index: bool = True,
    include_time_trend: bool = True,
    robust_trim: bool = True,
    alpha: float = 2.0,
    random_state: int = 42,
):
    """Regularized spline Ridge model on log(rate_per_mile) (optionally trimmed on train core)."""

    def _predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fb = FeatureBuilder(include_market_index=include_market_index).fit(train_df)
        X_tr = enrich_features(fb.transform(train_df))
        X_va = enrich_features(fb.transform(val_df))
        if include_time_trend:
            X_tr = _add_time_trend(X_tr, train_df)
            X_va = _add_time_trend(X_va, val_df)
        y_tr = make_log_rpm(train_df).to_numpy()

        if robust_trim:
            keep = _in_fold_core_mask(X_tr.drop(columns=["time_years"], errors="ignore"), y_tr, random_state)
            X_fit, y_fit = X_tr.loc[keep], y_tr[keep]
        else:
            X_fit, y_fit = X_tr, y_tr

        pipe = _build_spline_pipeline(
            include_market_index=include_market_index,
            include_time_trend=include_time_trend,
            alpha=alpha,
        )
        pipe.fit(X_fit, y_fit)
        preds = rate_from_log_rpm(pipe.predict(X_va), val_df["distance"].to_numpy())
        return np.clip(preds, MIN_PREDICTED_RATE, None)

    return _predict


# --------------------------------------------------------------------------- #
# Model 4: Hybrid Extrapolating Linear-Trend Spline + GBDT Residual Corrector
# --------------------------------------------------------------------------- #
def make_hybrid_predictor(
    *,
    include_market_index: bool = True,
    include_time_trend: bool = True,
    gbdt_loss: str = "absolute_error",
    max_iter: int = 400,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 63,
    min_samples_leaf: int = 30,
    l2_regularization: float = 1.0,
    trim_outliers_in_train: bool = True,
    spline_alpha: float = 2.0,
    random_state: int = 42,
):
    """Two-stage Hybrid Model on log(rate_per_mile):
    1) Stage 1: Regularized spline + linear time trend (extrapolates secular trend &
       quarter-end ramp cleanly into unseen future months).
    2) Stage 2: HistGradientBoostingRegressor fitted on Stage-1 residuals using
       stationary load, coordinate, and market features (no raw time_years in trees).
    """

    def _fit_and_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fb = FeatureBuilder(include_market_index=include_market_index).fit(train_df)
        X_tr_tree = enrich_features(fb.transform(train_df))
        X_va_tree = enrich_features(fb.transform(val_df))

        X_tr_lin = _add_time_trend(X_tr_tree, train_df) if include_time_trend else X_tr_tree
        X_va_lin = _add_time_trend(X_va_tree, val_df) if include_time_trend else X_va_tree
        y_tr = make_log_rpm(train_df).to_numpy()

        if trim_outliers_in_train:
            keep = _in_fold_core_mask(X_tr_tree, y_tr, random_state)
            X_fit_lin, X_fit_tree, y_fit = X_tr_lin.loc[keep], X_tr_tree.loc[keep], y_tr[keep]
        else:
            X_fit_lin, X_fit_tree, y_fit = X_tr_lin, X_tr_tree, y_tr

        # Stage 1: Extrapolating spline + linear time base
        stage1 = _build_spline_pipeline(
            include_market_index=include_market_index,
            include_time_trend=include_time_trend,
            alpha=spline_alpha,
        )
        stage1.fit(X_fit_lin, y_fit)
        resid_fit = y_fit - stage1.predict(X_fit_lin)

        # Stage 2: GBDT residual corrector (stationary features only)
        stage2 = HistGradientBoostingRegressor(
            loss=gbdt_loss,
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            categorical_features=["eq_code"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=random_state,
        )
        stage2.fit(X_fit_tree, resid_fit)

        pred_log_rpm = stage1.predict(X_va_lin) + stage2.predict(X_va_tree)
        preds = rate_from_log_rpm(pred_log_rpm, val_df["distance"].to_numpy())
        return np.clip(preds, MIN_PREDICTED_RATE, None)

    return _fit_and_predict


# --------------------------------------------------------------------------- #
# Model 3+: Histogram Gradient Boosted Trees (with optional in-fold core trim)
# --------------------------------------------------------------------------- #
def make_hgbr_predictor(
    *,
    include_market_index: bool = True,
    enriched: bool = True,
    loss: str = "absolute_error",
    max_iter: int = 400,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 63,
    min_samples_leaf: int = 30,
    l2_regularization: float = 1.0,
    trim_outliers_in_train: bool = False,
    random_state: int = 42,
):
    """HistGradientBoostingRegressor on log(rate_per_mile).

    If ``trim_outliers_in_train=True``, performs a fast L1 pass strictly inside
    ``train_df`` to exclude extreme training-label outliers (ratio outside [0.6, 1.6])
    before fitting the final model. ``val_df`` is never touched.
    """

    def _fit_and_predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        fb = FeatureBuilder(include_market_index=include_market_index).fit(train_df)
        X_tr = fb.transform(train_df)
        X_va = fb.transform(val_df)
        if enriched:
            X_tr = enrich_features(X_tr)
            X_va = enrich_features(X_va)

        y_tr = make_log_rpm(train_df).to_numpy()
        cat_cols = ["eq_code"]

        if trim_outliers_in_train:
            scout = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=150,
                max_leaf_nodes=31,
                min_samples_leaf=30,
                categorical_features=cat_cols,
                random_state=random_state,
            )
            scout.fit(X_tr, y_tr)
            ratio = np.exp(y_tr - scout.predict(X_tr))
            keep = (ratio >= 0.6) & (ratio <= 1.6)
            X_fit, y_fit = X_tr.loc[keep], y_tr[keep]
        else:
            X_fit, y_fit = X_tr, y_tr

        model = HistGradientBoostingRegressor(
            loss=loss,
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            categorical_features=cat_cols,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=random_state,
        )
        model.fit(X_fit, y_fit)
        pred_log_rpm = model.predict(X_va)
        preds = rate_from_log_rpm(pred_log_rpm, val_df["distance"].to_numpy())
        return np.clip(preds, MIN_PREDICTED_RATE, None)

    return _fit_and_predict


def make_blended_predictor(predictors: list, weights: list[float] | None = None):
    """Weighted blend in dollar space (or log space) across sub-predictors."""
    if weights is None:
        weights = [1.0 / len(predictors)] * len(predictors)

    def _predict(train_df: pd.DataFrame, val_df: pd.DataFrame) -> np.ndarray:
        log_preds = np.zeros(len(val_df), dtype=float)
        for fn, w in zip(predictors, weights):
            p = fn(train_df, val_df)
            log_preds += w * np.log(p)
        return np.clip(np.exp(log_preds), MIN_PREDICTED_RATE, None)

    return _predict
