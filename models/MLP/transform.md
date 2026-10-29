<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

# Proposed transformations, grouped by type

**"Scale"** means `StandardScaler`. It's needed for linear models, KNN and neural networks (MLP). For tree models such as HistGradientBoosting, skip the scaling and keep the other steps.

Every fitted step (imputation, caps, encoders, scalers, metro centres) is **fitted on the training split only** and then applied to validation and test.

The reasons refer to the analysis in [MileStone1.md](MileStone1.md).

## Summary

| # | Group | Columns |
|---|---|---|
| 1 | Drop: identifier or unreliable | 2 |
| 2 | Drop: near-constant or no signal | 7 |
| 3 | Drop: mostly missing | 1 |
| 4 | Drop: redundant | 20 |
| 5 | Replace with derived features, then drop raw | 6 |
| 6 | Map yes/no to 1/0 | 1 |
| 7 | One-hot encoding | 4 |
| 8 | Group rare values, then one-hot | 1 |
| 9 | Target encoding | 1 |
| 10 | Multi-hot encoding | 1 |
| 11 | Bin, then one-hot | 1 |
| 12 | Impute, then scale | 3 |
| 13 | Impute, cap, then scale | 4 |
| 14 | `log1p`, then scale | 5 |
| 15 | Convert to a share, then scale | 2 |
| 16 | Target: no transform | 1 |
| | **Total** | **60** |

## 1. Drop: identifier or unreliable

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `space_id` | int64 (ID) | Drop from features; keep for the submission file | Row identifier, no information |
| `operator_ref` | object (name) | Drop | Not a unique ID (name collisions), and 33.6% of test rows have unseen names |

## 2. Drop: near-constant or no signal

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `operator_platform_age_months` | float64 | Drop | Leftover months (0–11). Almost no signal (MI 0.002) |
| `operator_active_months` | float64 | Drop | Low signal |
| `operator_has_avatar` | object (t/f) | Drop | 95.8% one value, V = 0.03 |
| `operator_id_verified` | object (t/f) | Drop | 98.6% one value, V = 0.03 |
| `bookable` | object (t/f) | Drop | 99.3% one value, V = 0.02 |
| `score_onboarding` | float64 | Drop | No signal (ρ = 0.00) |
| `operator_metro_shared` | int64 | Drop | 98.2% zeros |

## 3. Drop: mostly missing

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `borough` | object (55 values) | Drop | 76.7% missing; covered by `metro` and `zone` |

## 4. Drop: redundant (another column carries the same information)

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `operator_active_years` | float64 | Drop | Redundant with `operator_platform_age_years` (ρ = 0.75) |
| `min_term_floor` | float64 | Drop | Identical to `min_term_days` (ρ = 1.00) |
| `min_term_ceiling` | float64 | Drop | Redundant with `min_term_days` (ρ = 0.76) |
| `min_term_avg` | float64 | Drop | Redundant with `min_term_days` (ρ = 0.85) |
| `max_term_floor` | float64 | Drop | Redundant with `max_term_days` (ρ = 0.89) |
| `max_term_ceiling` | float64 | Drop | Identical to `max_term_days` (ρ = 1.00) |
| `max_term_avg` | float64 | Drop | Redundant with `max_term_days` (ρ = 0.97) |
| `open_slots_b` | int64 | Drop | Redundant with `open_slots_c` (ρ = 0.97), VIF 20.8 |
| `open_slots_c` | int64 | Drop | Redundant with `open_slots_a` and `_b` (ρ ≥ 0.88) |
| `open_slots_e` | int64 | Drop | Meaning unclear and redundant (ρ ≈ 0.81) |
| `review_count_12m` | int64 | Drop | Redundant with `review_count` (ρ = 0.81), VIF 10 |
| `review_count_30d` | int64 | Drop | Redundant, and 61.5% zeros |
| `review_count_prev_yr` | int64 | Drop | Redundant with `review_count` (ρ = 0.83) |
| `booked_load` | int64 | Drop | Derived from the review counts (0 exactly when `review_count_12m` is 0) |
| `score_accuracy` | float64 | Drop | Redundant with `score_overall` (ρ = 0.81) |
| `score_condition` | float64 | Drop | Redundant with `score_overall` (ρ = 0.73) |
| `score_support` | float64 | Drop | Redundant with `score_overall` (ρ = 0.71) |
| `score_value` | float64 | Drop | Redundant with `score_overall` (ρ = 0.78) |
| `operator_metro_units` | int64 | Drop | Redundant with `operator_portfolio_size` (ρ = 0.96) |
| `operator_metro_whole` | int64 | Drop | Redundant with `operator_portfolio_size` (ρ ≈ 0.72) |

## 5. Replace with derived features, then drop the raw column

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `geo_lat` | float64 | Replace with `dist_from_centre` (distance from the train-set metro median) → scale | Shifted per metro, so it only repeats `metro` (η = 1.0). Distance within a metro carries the real signal |
| `geo_lon` | float64 | Used for `dist_from_centre`, then dropped | Same as `geo_lat` |
| `snapshot_start_date` | object (date) | Extract `snapshot_month` → drop raw | Raw dates are meaningless to a model. The month allows for seasonality |
| `snapshot_end_date` | object (date) | `snapshot_length_days` (end − start) → drop raw | Keeps any information in the window length |
| `first_review_date` | object (date) | `years_since_first_review` (from 2024-07-31) + `has_reviews` flag, missing → −1 → scale | Measures how established a listing is. A fixed date because reviews end in July 2024 |
| `last_review_date` | object (date) | `days_since_last_review` (from 2024-07-31), missing → −1 → scale | Measures recent activity |

## 6. Map yes/no to 1/0

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `operator_certified` | object (t/f) | Map to 1/0, missing → 0, plus `operator_missing` flag | Already yes/no. The 604 missing operator rows are a strong tier-4 signal |

## 7. One-hot encoding

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `metro` | object (16 values) | One-hot | 2nd most important. Few values, each with its own price level |
| `access_type` | object (4 values) | One-hot (keep all 4) | Strong signal even in rare values: shared rooms are 84.9% tier 1 |
| `compliance_status` | object (4 values) | One-hot | Unordered. Licensed listings are pricier |
| `operator_class` | object (3 values) | One-hot | Few unordered values. Managed operators lean towards tier 4 |

## 8. Group rare values, then one-hot

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `space_class` | object (131 values) | Group values under 1% into "Other" → one-hot | 10 types cover 92.2% of rows, and the rare ones are too thin to learn |

## 9. Target encoding

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `zone` | object (1,380 values) | Target encoding on `metro` + `zone` key, cross-fitted and smoothed | Strongest feature. Too many values for one-hot, and the combined key separates codes shared by two metros |

## 10. Multi-hot encoding

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `facilities` | object (JSON list) | Multi-hot of the 144 amenity codes + `facility_count` (scaled) | A list, not a category. The count rises with tier (ρ = 0.28) and single codes shift the tier by up to about 0.9 |

## 11. Bin, then one-hot

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `max_term_days` | float64 | Cap at 1,125 → bin (≤ 30, 31–365, 366–1,124, 1,125 = no limit) → one-hot | Values above 1,125 are placeholders, and the rest are a few policy values |

## 12. Impute, then scale

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `operator_platform_age_years` | float64 | Median impute → scale | Operator tenure. Clean and roughly flat, so no transform needed |
| `score_overall` | float64 | Median impute (with `has_reviews` flag) → scale | Represents the score group. Bounded 0–10, so no transform |
| `score_access` | float64 | Median impute → scale | The one score with some signal (ρ = 0.11) |

## 13. Impute, cap, then scale

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `max_seats` | int64 | Cap at 99th percentile (12) → scale | Strongest size signal (ρ = 0.50). No missing values. Cap removes rare extremes |
| `zones` | float64 | Missing flag → median impute by `access_type` + `max_seats` → cap at 5 → scale | 17.3% missing, strongly linked to tier. Extremes up to 50 |
| `workstations` | float64 | Missing flag → grouped median impute → cap at 8 → scale | 6.7% missing. Extremes up to 60 |
| `utility_rooms` | float64 | Missing flag → grouped median impute → cap at 4.5 → scale | 10.7% missing and predictive. Extremes up to 50 are rare |

## 14. `log1p`, then scale

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `min_term_days` | float64 | Cap at 365 → `monthly_min` flag (≥ 28) → `log1p` → scale | 3rd most important. Monthly minimums are cheaper in every metro |
| `operator_portfolio_size` | float64 | Median impute → `log1p` → scale | Heavy right skew (16.1), reduced to 1.1 by log |
| `operator_metro_private` | int64 | `log1p` → scale | Independent negative signal (ρ = −0.31). Skew 8.8 |
| `review_count` | int64 | `log1p` → scale | Skew 5.4, reduced to 0.1 by log. 0 means no reviews |
| `reviews_per_month` | float64 | Missing → 0 → `log1p` → scale | Missing means no reviews. Skew 9.9, reduced to 0.6 by log |

## 15. Convert to a share, then scale

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `open_slots_a` | int64 | Divide by 30 (share free) + `fully_available` flag → scale | Short-term availability. Bounded, so no outliers |
| `open_slots_d` | int64 | Divide by 365 → scale | Year-ahead availability. Least redundant of the group |

## 16. Target: no transform

| Column | Type | Proposed transformation | Reason |
|---|---|---|---|
| `price_tier` | int64 (target) | No transform; encode as 0–3 only if a library requires it | Labels to predict |

## New features created along the way

| Feature | Built from | Purpose |
|---|---|---|
| `dist_from_centre` | `geo_lat`, `geo_lon`, `metro` | How central a listing is within its own metro |
| `facility_count` | `facilities` | Number of amenities |
| `monthly_min` | `min_term_days` | Flags monthly-stay listings (minimum ≥ 28 days) |
| `fully_available` | `open_slots_a` | Flags listings free for the whole next 30 days |
| `snapshot_month` | `snapshot_start_date` | Possible seasonality |
| `snapshot_length_days` | Both snapshot dates | Length of the snapshot window |
| `years_since_first_review` | `first_review_date` | How established the listing is |
| `days_since_last_review` | `last_review_date` | How recently it was active |
| `has_reviews` | `first_review_date` | Separates "no reviews" from old reviews |
| `operator_missing` | Operator columns | Flags the 604 rows with no operator profile |
| `utility_rooms_missing`, `zones_missing`, `workstations_missing` | Room columns | Keep the predictive signal in their missingness |

## Order of steps for each numeric column

**Impute → cap → log → scale.** Capping and logging come before scaling, so extreme values don't distort the mean and standard deviation the scaler learns.
