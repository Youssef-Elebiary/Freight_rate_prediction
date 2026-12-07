# 2–3 Minute Loom Video Walkthrough Script

**Target Duration:** ~2:30 (approx. 360–400 words at natural speaking pace, camera on)  
**Tabs / Files to Have Open:**
1. `src/EDA.ipynb` (charts: `06_quote_signal_regimes.png`, `10_outlier_bimodal_structure.png`, `11_quarter_end_surge.png`)
2. `src/features.py` & `src/validation.py`
3. `src/models.py` & `src/run.py`
4. `scorer_results/candidate_december.png`

---

### [0:00–0:40] 1. Key Findings from Exploring the Data
> "Hi, I'm [Name], and I'll walk through my freight rate prediction solution.
>
> First, exploring the 48,000 Jan–Oct training rows against the 12,000 Nov–Dec validation rows revealed three structural drivers:
> - **True rate physics:** Rate per mile tapers concavely with distance (`~$2.88/mi` under 200 miles down to `~$1.90/mi` over 3,000 miles), with stable multiplicative equipment spreads (`+8.2%` Flatbed, `+12.9%` Reefer over Dry Van) and a monotonic weight premium.
> - **Smooth continuous geography + cold-start cities:** Validation introduces **8 completely unseen cities** affecting **12.06% of rows**. Fortunately, coordinate splines on `(pickup_lat/lon, delivery_lat/lon)` explain virtually 100% of city-level pricing (`1.612%` vs `1.609%` core MAPE with city dummies), so continuous coordinates generalize cleanly to unseen cities.
> - **Upward secular trend & quarter-end surge:** Beyond `market_index`, rates exhibit a `+6.1%/yr` upward linear trend and a progressive **+4.1% quarter-end surge** in Months 3, 6, and 9."

### [0:40–1:20] 2. Data-Quality Issues & How We Addressed Them
> "We uncovered four key data-quality issues in `src/EDA.ipynb` and fixed them cleanly in `src/features.py`:
> 1. **The `quote_signal` trap:** `quote_signal` switches across three regimes—near-exact target leakage in Months 1–3, 6, and 9; an inverted formula in Months 4, 5, 7, and 10; and **pure uncorrelated noise ($R^2 < 0$)** in August and across the entire Nov–Dec validation set. We dropped `quote_signal` from all predictive models so we wouldn't overfit to it.
> 2. **Negative weights:** `292` train and `145` validation rows had negative weights down to `-47,500 lb`. Controlling for route and equipment proved `abs(weight)` restores the exact `0.746` correlation with residuals, so we take `abs(weight)` plus a flag, and impute missing weights using training-fold equipment medians.
> 3. **Missing `market_index`:** Imputed via same-date mean with nearest-date fallback.
> 4. **1.41% bimodal target outliers:** `337` low (`~0.25x`) and `340` high (`~3.5x`) injected label outliers separated from the 98.6% clean core by an empty gap. We trim extreme training residuals strictly inside each training fold, while always scoring validation on raw unfiltered targets."

### [1:20–1:55] 3. Validation Split & Model Selection Reasoning
> "Because `validation.csv` forecasts two months forward AND introduces 8 unseen cities (Adversarial AUC = `0.811`), `src/validation.py` evaluates every model across:
> - A **Primary 2-month holdout** (`Jan–Aug → Sep–Oct`),
> - **4 Rolling-Origin folds** (`M6, M7, M8, M9–10`), and
> - **Disjoint 8-city Cold-Start & Time+Cold-Start folds**.
>
> On our Baseline Ladder, standalone tree models underpredicted future months by `-3.6%` because trees cannot extrapolate a linear time trend beyond August. So I chose a **two-stage Hybrid model** in `src/models.py`: Stage 1 fits regularized cubic splines plus linear time and quarter-end progress to extrapolate smoothly; Stage 2 fits `HistGradientBoostingRegressor` on Stage-1 residuals to capture non-linear 2D corridors. This beats every baseline, dropping Primary MAPE from `12.11%` (`quote_signal × dist`) and `6.25%` (bucket medians) down to **`3.97%` all-rows MAPE** (**`1.45%` clean-core MAPE**, `$49.42` core RMSE), and `1.58%` core MAPE on 100% unseen cities."

### [1:55–2:30] 4. Code Walkthrough & December Extrapolation
> "To keep the pipeline reproducible:
> - `src/features.py` handles stateless cleaning and leak-free `FeatureBuilder` fitting inside each fold.
> - `src/validation.py` enforces strict time and city-isolation assertions.
> - `src/models.py` defines the Baseline Ladder and Hybrid model.
> - `src/run.py` (`python -m src.run`) runs the full ladder, error analysis, refits on all 48,000 rows, generates `validation_predictions.csv` and `december_predictions.csv` (using a dedicated **Date+Route Spline** without `market_index` since December chart inputs omit it, landing cleanly at `$814–$854` with Q4 weekly and quarter-end structure), and validates against `score.py`. Thanks for watching!"
