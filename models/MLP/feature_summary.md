<style>
table { border-collapse: collapse; font-size: 12px; }
th, td { border: 1px solid #888; padding: 3px 6px; vertical-align: top; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

# Feature summary

One row per column: what it is, its statistics, and the preprocessing decision with the reason.

- **Statistics** are computed on `train.csv` (279,746 rows). Min, max and IQR outliers ignore missing values and apply to numeric columns only. IQR outliers = values outside Q1 − 1.5×IQR … Q3 + 1.5×IQR.
- **Actions:** **Drop** = remove · **Scale** = impute if needed, then `StandardScaler` · **Log + scale** = `log1p`, then `StandardScaler` · **Cap + scale** = cap at a limit learned on train, then `StandardScaler` · **Encode** = convert a category to numbers · **Convert** = replace with new features · **Keep** = new 0/1 flag or already-scaled feature · **Target** = the label.
- **Scaling only matters for linear models, KNN and neural networks.** For tree models, skip the scaling and keep the other steps.
- Every learned step (medians, caps, centres, encoders, scalers) is **fitted on the training split only**.
- Details: [transform.md](transform.md) · Analysis: [MileStone1.md](MileStone1.md), [Milestone2.md](Milestone2.md).

## Summary of actions (original columns)

| Action | Columns |
|---|---|
| Drop | 30 |
| Encode | 7 |
| Convert | 7 |
| Scale | 5 |
| Log + scale | 5 |
| Cap + scale | 5 |
| Target | 1 |
| **Total** | **60** |

## Columns grouped by action, with the preprocessing steps in order

The groups are listed in the order they run in the pipeline. Steps are separated by **→**. A step marked *(train)* learns its values from the training split only and reuses them for validation and test.

| Order | Action | Columns | Count | Preprocessing steps (in order) |
|---|---|---|---|---|
| 1 | **Drop** | `space_id`, `operator_ref`, `operator_platform_age_months`, `operator_active_months`, `operator_active_years`, `operator_has_avatar`, `operator_id_verified`, `bookable`, `borough`, `score_onboarding`, `score_accuracy`, `score_condition`, `score_support`, `score_value`, `operator_metro_shared`, `operator_metro_units`, `operator_metro_whole`, `min_term_floor`, `min_term_ceiling`, `min_term_avg`, `max_term_floor`, `max_term_ceiling`, `max_term_avg`, `open_slots_b`, `open_slots_c`, `open_slots_e`, `review_count_12m`, `review_count_30d`, `review_count_prev_yr`, `booked_load` | 30 | Save `space_id` from test for the submission → remove all 30 columns |
| 2a | **Convert** (review dates) | `first_review_date`, `last_review_date` | 2 | Parse to dates → `has_reviews` flag → years / days before 2024-07-31 → drop raw columns |
| 2b | **Convert** (snapshot dates) | `snapshot_start_date`, `snapshot_end_date` | 2 | Parse to dates → `snapshot_month`, `snapshot_length_days` → drop raw columns |
| 2c | **Convert** (coordinates) | `geo_lat`, `geo_lon` | 2 | Learn each metro's median position *(train)* → `dist_from_centre` → drop raw columns |
| 2d | **Convert** (amenity list) | `facilities` | 1 | Fill missing with `'[]'` → `facility_count` → multi-hot of codes in ≥ 1% of listings *(train)*, 125 columns → drop raw column |
| 3a | **Encode** (yes/no) | `operator_certified` | 1 | `operator_missing` flag → map `t`/`f` to 1/0 → missing → 0 |
| 3b | **Encode** (one-hot) | `metro`, `access_type`, `compliance_status`, `operator_class` | 4 | `OneHotEncoder(handle_unknown='ignore')` *(train)* → 27 columns |
| 3c | **Encode** (rare-grouped one-hot) | `space_class` | 1 | `OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist')` *(train)* → 11 columns |
| 3d | **Encode** (target) | `zone` | 1 | Build `metro_zone` key → `TargetEncoder`, cross-fitted and smoothed *(train)* → `zone_te` → drop `zone` |
| 4a | **Cap + scale** | `max_seats` | 1 | Cap at 99th percentile *(train)*, 12 → `StandardScaler` *(train)* |
| 4b | **Cap + scale** (with gaps) | `zones`, `workstations`, `utility_rooms` | 3 | Missing flag → median impute *(train)* → cap at 99th percentile *(train)*: 5 / 8 / 4.5 → `StandardScaler` *(train)* |
| 4c | **Cap + scale** (placeholders) | `max_term_days` | 1 | Cap at 1,125 → median impute *(train)* → `StandardScaler` *(train)* |
| 5a | **Log + scale** | `min_term_days` | 1 | Median impute *(train)* → cap at 365 → `monthly_min` flag → `log1p` → `StandardScaler` *(train)* |
| 5b | **Log + scale** | `operator_portfolio_size` | 1 | Median impute *(train)* → `log1p` → `StandardScaler` *(train)* |
| 5c | **Log + scale** | `operator_metro_private`, `review_count` | 2 | `log1p` → `StandardScaler` *(train)* |
| 5d | **Log + scale** | `reviews_per_month` | 1 | Missing → 0 (no reviews) → `log1p` → `StandardScaler` *(train)* |
| 6a | **Scale** | `operator_platform_age_years`, `score_overall`, `score_access` | 3 | Median impute *(train)* → `StandardScaler` *(train)* |
| 6b | **Scale** (availability) | `open_slots_a`, `open_slots_d` | 2 | `fully_available` flag (from `open_slots_a`) → divide by 30 / 365 → `StandardScaler` *(train)* |
| 7a | **Scale** (new numeric features) | `dist_from_centre`, `facility_count`, `years_since_first_review`, `days_since_last_review`, `snapshot_month`, `snapshot_length_days` | 6 | Median impute *(train)* → `StandardScaler` *(train)* |
| 7b | **Keep** (new flags) | `operator_missing`, `has_reviews`, `monthly_min`, `fully_available`, `zones_missing`, `workstations_missing`, `utility_rooms_missing`, `operator_certified` | 8 | Pass through unchanged (already 0/1) |
| 7c | **Keep** (target-encoded) | `zone_te` | 1 | Pass through unchanged (already on the 1–4 tier scale) |
| 8 | **Target** | `price_tier` | 1 | Separate from the features → no transform |

**Order rules:**
- **Flags before filling:** missing-value flags are created before imputation, otherwise the gaps can't be identified.
- **Impute → cap → log → scale:** filled values get capped too, and extremes are removed before the scaler learns its mean and standard deviation.
- **Fit on train, transform the rest:** every *(train)* step is fitted once on the training split.

**Result:** 59 input columns (17 text) → **193 numeric columns** with no missing values (Milestone 2, Q9). For tree models, skip the `log1p` and `StandardScaler` steps, which don't change the order of values.

## Original columns

| # | Column | Data type | Group | Definition | Missing % | Distinct | Min | Max | IQR outliers % | Action | Method (scaling / encoding) | Reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `space_id` | int64 | Identifier | Row ID within the file (0 to N−1) | 0.0 | 279,746 | 0 | 279,745 | 0.0 | **Drop** | Keep only for the submission file | No information |
| 2 | `operator_ref` | object | Operator | Operator (host) name | 0.2 | 41,903 | — | — | — | **Drop** | — | Not a unique ID (8,240 names map to several operators); 33.6% of test rows have unseen names |
| 3 | `operator_platform_age_years` | float64 | Operator | Years the operator has been on the platform | 0.2 | 18 | 0 | 17 | 0.0 | **Scale** | Median impute → StandardScaler | Clean and roughly flat; no transform needed |
| 4 | `operator_platform_age_months` | float64 | Operator | Extra months on the platform beyond full years (0–11) | 0.2 | 12 | 0 | 11 | 0.0 | **Drop** | — | Almost no signal (MI 0.002) |
| 5 | `operator_active_years` | float64 | Operator | Years the operator has been active | 0.2 | 16 | 0 | 15 | 0.0 | **Drop** | — | Redundant with platform age (ρ = 0.75) |
| 6 | `operator_active_months` | float64 | Operator | Extra months active beyond full years (0–11) | 0.2 | 12 | 0 | 11 | 0.0 | **Drop** | — | Low signal and redundant |
| 7 | `operator_class` | object | Operator | Operator type: independent, managed or unverified | 0.0 | 3 | — | — | — | **Encode** | One-hot (3 columns) | Few unordered values; managed operators lean towards tier 4 |
| 8 | `operator_certified` | object | Operator | Operator is certified (t/f) | 0.2 | 2 | — | — | — | **Encode** | Map t/f → 1/0, missing → 0, plus operator_missing flag | Already yes/no; the 604 missing operators are 49% tier 4 |
| 9 | `operator_portfolio_size` | float64 | Operator | Total number of the operator's listings | 0.2 | 328 | 0 | 5,978 | 14.3 | **Log + scale** | Median impute → log1p → StandardScaler | Heavy right skew (16.2 → 1.15 after log) |
| 10 | `operator_has_avatar` | object | Operator | Operator has a profile picture (t/f) | 0.2 | 2 | — | — | — | **Drop** | — | 95.8% one value, Cramér's V 0.03 |
| 11 | `operator_id_verified` | object | Operator | Operator's identity is verified (t/f) | 0.2 | 2 | — | — | — | **Drop** | — | 98.6% one value, Cramér's V 0.03 |
| 12 | `zone` | object | Location | Neighbourhood code | 0.0 | 1,380 | — | — | — | **Encode** | Target encoding on metro + zone key (cross-fitted, smoothed) | Strongest feature; too many values for one-hot; 10 codes shared across metros |
| 13 | `borough` | object | Location | Borough code (only in 5 of 16 metros) | 76.7 | 55 | — | — | — | **Drop** | — | 76.7% missing; covered by metro and zone |
| 14 | `geo_lat` | float64 | Location | Latitude, shifted per metro for anonymisation | 0.0 | 632 | -4.82 | 111.77 | 18.3 | **Convert** | Used for dist_from_centre, then dropped | Only encodes the metro (η = 1.0); 60.9% of values are above 90 |
| 15 | `geo_lon` | float64 | Location | Longitude, shifted per metro for anonymisation | 0.0 | 949 | -123.75 | 87.05 | 10.4 | **Convert** | Used for dist_from_centre, then dropped | Same as geo_lat |
| 16 | `space_class` | object | Property | Property type, e.g. "Flex Studio" (131 values) | 0.0 | 131 | — | — | — | **Encode** | Group values < 1% into "infrequent" → one-hot (11 columns) | 10 types cover 92.2% of rows; rare types too thin to learn |
| 17 | `access_type` | object | Property | What the guest gets: whole_unit, private_zone, managed_suite, shared_zone | 0.0 | 4 | — | — | — | **Encode** | One-hot (4 columns) | Strong even in rare values: shared rooms are 84.9% tier 1 |
| 18 | `max_seats` | int64 | Property | Maximum number of guests | 0.0 | 16 | 1 | 16 | 6.5 | **Cap + scale** | Cap at train 99th percentile (12) → StandardScaler | Strongest size signal (ρ = 0.50); cap removes rare extremes |
| 19 | `utility_rooms` | float64 | Property | Likely number of bathrooms (half values allowed) | 10.7 | 43 | 0.50 | 50 | 7.4 | **Cap + scale** | Missing flag + median impute → cap 4.5 → StandardScaler | 10.7% missing and predictive; extremes up to 50 |
| 20 | `zones` | float64 | Property | Likely number of bedrooms | 17.3 | 38 | 0 | 50 | 5.2 | **Cap + scale** | Missing flag + median impute → cap 5 → StandardScaler | 17.3% missing: 41% tier 1 when missing; extremes up to 50 |
| 21 | `workstations` | float64 | Property | Likely number of beds | 6.7 | 44 | 1 | 60 | 2.1 | **Cap + scale** | Missing flag + median impute → cap 8 → StandardScaler | 6.7% missing; extremes up to 60 |
| 22 | `facilities` | object | Amenities | JSON list of amenity codes, e.g. ["FCL-087", …] | 0.0 | 251,649 | — | — | — | **Convert** | Multi-hot of codes in ≥ 1% of listings (125 columns) + facility_count | A list, not a category; single codes shift the tier by up to ~0.9 |
| 23 | `snapshot_start_date` | object | Snapshot | Date the snapshot window started | 0.0 | 383 | — | — | — | **Convert** | snapshot_month, then drop raw | Raw dates are meaningless to a model |
| 24 | `snapshot_end_date` | object | Snapshot | Date the snapshot window ended | 0.0 | 384 | — | — | — | **Convert** | snapshot_length_days (end − start), then drop raw | Keeps any information in the window length |
| 25 | `min_term_days` | float64 | Stay rules | Minimum stay length in days | 0.0 | 128 | 1 | 365 | 19.0 | **Log + scale** | Cap 365 → monthly_min flag (≥ 28) → log1p → StandardScaler | 3rd most important feature; monthly minimums are cheaper in every metro |
| 26 | `max_term_days` | float64 | Stay rules | Maximum stay length in days (1,125 = no limit) | 0.0 | 396 | 1 | 577,341,108 | 0.0 | **Cap + scale** | Cap at 1,125 → StandardScaler (or bin into policy groups → one-hot) | Values above 1,125 are placeholders (up to 577 million) |
| 27 | `min_term_floor` | float64 | Stay rules | Lowest minimum stay over the snapshot | 0.0 | 128 | 1 | 365 | 19.0 | **Drop** | — | Identical to min_term_days (ρ = 1.00) |
| 28 | `min_term_ceiling` | float64 | Stay rules | Highest minimum stay over the snapshot | 0.0 | 171 | 1 | 1,125 | 20.6 | **Drop** | — | Redundant (ρ = 0.76) |
| 29 | `max_term_floor` | float64 | Stay rules | Lowest maximum stay over the snapshot | 0.0 | 383 | 1 | 577,341,108 | 0.0 | **Drop** | — | Redundant (ρ = 0.89) |
| 30 | `max_term_ceiling` | float64 | Stay rules | Highest maximum stay over the snapshot | 0.0 | 396 | 1 | 577,341,108 | 0.0 | **Drop** | — | Identical to max_term_days (ρ = 1.00) |
| 31 | `min_term_avg` | float64 | Stay rules | Average minimum stay over the snapshot | 0.0 | 1,102 | 1 | 940.70 | 20.4 | **Drop** | — | Redundant (ρ = 0.85) |
| 32 | `max_term_avg` | float64 | Stay rules | Average maximum stay over the snapshot | 0.0 | 5,096 | 1 | 2,355,760,148 | 0.0 | **Drop** | — | Redundant (ρ = 0.97) |
| 33 | `bookable` | object | Availability | Listing is open for booking (t/f) | 0.0 | 2 | — | — | — | **Drop** | — | 99.3% one value, Cramér's V 0.02 |
| 34 | `open_slots_a` | int64 | Availability | Days available in the next 30 days | 0.0 | 31 | 0 | 30 | 0.0 | **Scale** | Divide by 30 + fully_available flag → StandardScaler | Bounded, no outliers; share puts windows on one scale |
| 35 | `open_slots_b` | int64 | Availability | Days available in the next 60 days | 0.0 | 61 | 0 | 60 | 0.0 | **Drop** | — | Redundant with open_slots_c (ρ = 0.97), VIF 20.8 |
| 36 | `open_slots_c` | int64 | Availability | Days available in the next 90 days | 0.0 | 91 | 0 | 90 | 0.0 | **Drop** | — | Redundant with open_slots_a/b (ρ ≥ 0.88) |
| 37 | `open_slots_d` | int64 | Availability | Days available in the next 365 days | 0.0 | 366 | 0 | 365 | 0.0 | **Scale** | Divide by 365 → StandardScaler | Least redundant availability column |
| 38 | `review_count` | int64 | Reviews | Total number of reviews | 0.0 | 963 | 0 | 4,222 | 10.2 | **Log + scale** | log1p → StandardScaler | Skew 5.4 → 0.1 after log; 0 = no reviews |
| 39 | `review_count_12m` | int64 | Reviews | Reviews in the last 12 months | 0.0 | 301 | 0 | 1,568 | 7.0 | **Drop** | — | Redundant with review_count (ρ = 0.81), VIF 10 |
| 40 | `review_count_30d` | int64 | Reviews | Reviews in the last 30 days | 0.0 | 60 | 0 | 121 | 13.9 | **Drop** | — | Redundant; 61.5% zeros |
| 41 | `open_slots_e` | int64 | Availability | Another availability measure (meaning unclear) | 0.0 | 202 | 0 | 201 | 0.0 | **Drop** | — | Redundant (ρ ≈ 0.81 with open_slots_c/d) |
| 42 | `review_count_prev_yr` | int64 | Reviews | Reviews in the previous year | 0.0 | 285 | 0 | 1,303 | 9.9 | **Drop** | — | Redundant (ρ = 0.83) |
| 43 | `booked_load` | int64 | Availability | Likely a bookings/occupancy measure (capped at 255) | 0.0 | 139 | 0 | 255 | 0.0 | **Drop** | — | Derived from review counts (0 exactly when review_count_12m = 0) |
| 44 | `first_review_date` | object | Reviews | Date of the first review | 19.4 | 5,342 | — | — | — | **Convert** | years_since_first_review (from 2024-07-31) + has_reviews flag | Measures how established a listing is |
| 45 | `last_review_date` | object | Reviews | Date of the most recent review | 19.4 | 3,287 | — | — | — | **Convert** | days_since_last_review (from 2024-07-31) | Measures recent activity; fixed date because reviews end July 2024 |
| 46 | `score_overall` | float64 | Reviews | Overall rating (0–10) | 19.4 | 204 | 0 | 10 | 6.7 | **Scale** | Median impute (has_reviews flag marks gaps) → StandardScaler | Represents the score group; bounded, so no transform |
| 47 | `score_accuracy` | float64 | Reviews | Rating for description accuracy (0–10) | 19.4 | 194 | 0 | 10 | 6.5 | **Drop** | — | Redundant with score_overall (ρ = 0.81) |
| 48 | `score_condition` | float64 | Reviews | Rating for condition/cleanliness (0–10) | 19.4 | 213 | 0 | 10 | 6.5 | **Drop** | — | Redundant (ρ = 0.73) |
| 49 | `score_onboarding` | float64 | Reviews | Rating for check-in (0–10) | 19.4 | 185 | 0 | 10 | 7.2 | **Drop** | — | No signal (ρ = 0.00) |
| 50 | `score_support` | float64 | Reviews | Rating for communication (0–10) | 19.4 | 193 | 0 | 10 | 8.5 | **Drop** | — | Redundant (ρ = 0.71) |
| 51 | `score_access` | float64 | Reviews | Rating for location/access (0–10) | 19.4 | 186 | 0 | 10 | 5.6 | **Scale** | Median impute → StandardScaler | The one score with some signal (ρ = 0.11) |
| 52 | `score_value` | float64 | Reviews | Rating for value for money (0–10) | 19.4 | 202 | 0 | 10 | 7.3 | **Drop** | — | Redundant (ρ = 0.78) |
| 53 | `compliance_status` | object | Compliance | Licence status: licensed, unlicensed, exempt, in_review | 0.0 | 4 | — | — | — | **Encode** | One-hot (4 columns) | Unordered; licensed listings are pricier (8% vs 35% tier 1) |
| 54 | `operator_metro_units` | int64 | Operator | Operator's total listings in this metro | 0.0 | 188 | 1 | 754 | 14.4 | **Drop** | — | Redundant with operator_portfolio_size (ρ = 0.96) |
| 55 | `operator_metro_whole` | int64 | Operator | Operator's whole-unit listings in this metro | 0.0 | 172 | 0 | 754 | 16.1 | **Drop** | — | Redundant (ρ ≈ 0.72) |
| 56 | `operator_metro_private` | int64 | Operator | Operator's private-room listings in this metro | 0.0 | 84 | 0 | 233 | 17.8 | **Log + scale** | log1p → StandardScaler | Independent negative signal (ρ = −0.31); skew 8.9 |
| 57 | `operator_metro_shared` | int64 | Operator | Operator's shared-room listings in this metro | 0.0 | 28 | 0 | 62 | 1.8 | **Drop** | — | 98.2% zeros |
| 58 | `reviews_per_month` | float64 | Reviews | Average reviews per month | 19.4 | 1,435 | 0.01 | 150.18 | 3.9 | **Log + scale** | Missing → 0 → log1p → StandardScaler | Missing means no reviews; skew 9.9 → 0.6 |
| 59 | `metro` | object | Location | Metro area (city) code | 0.0 | 16 | — | — | — | **Encode** | One-hot (16 columns) | 2nd most important; each metro has its own price level |
| 60 | `price_tier` | int64 | Target | Price tier 1 (cheapest) to 4 (most expensive) | 0.0 | 4 | 1 | 4 | 0.0 | **Target** | No transform | Labels to predict; balanced (largest/smallest 1.34) |

## Engineered features (created during preprocessing)

| # | Column | Data type | Group | Definition | Missing % | Distinct | Min | Max | IQR outliers % | Action | Method (scaling / encoding) | Reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 61 | `dist_from_centre` | float64 | Location (new) | Distance from the metro centre (median position, learned on train) | 0.0 | 7,217 | 0 | 1.05 | 9.4 | **Scale** | StandardScaler | Centrality: mean tier 2.71 (central) → 2.26 (outer); permutation rank 6 |
| 62 | `zone_te` | float64 | Location (new) | Average tier of the listing's metro + zone (target encoded) | 0.0 | ≈1,380 | ≈1 | ≈4 | — | **Keep** | Not scaled (already on the 1–4 tier scale) | Strongest single feature (permutation rank 1) |
| 63 | `facility_count` | int64 | Amenities (new) | Number of amenity codes in facilities | 0.0 | 99 | 0 | 101 | 0.3 | **Scale** | StandardScaler | Median rises from 25 (tier 1) to 36 (tier 4); ρ = 0.28 |
| 64 | `monthly_min` | float64 | Stay rules (new) | 1 if minimum stay is 28+ days | 0.0 | 2 | 0 | 1 | 16.9 | **Keep** | Flag (0/1), not scaled | Monthly-minimum listings are cheaper in all 16 metros |
| 65 | `fully_available` | int32 | Availability (new) | 1 if free on all of the next 30 days | 0.0 | 2 | 0 | 1 | 12.4 | **Keep** | Flag (0/1), not scaled | Separates fully free (possibly inactive) listings |
| 66 | `has_reviews` | int32 | Reviews (new) | 1 if the listing has any review | 0.0 | 2 | 0 | 1 | 19.4 | **Keep** | Flag (0/1), not scaled | Marks the 19% with no reviews (more tier 1) |
| 67 | `years_since_first_review` | float64 | Reviews (new) | Years from first review to 2024-07-31 | 19.4 | 5,342 | 0.02 | 17.12 | 6.3 | **Scale** | Median impute → StandardScaler | How established the listing is |
| 68 | `days_since_last_review` | float64 | Reviews (new) | Days from last review to 2024-07-31 | 19.4 | 3,287 | 2 | 5,535 | 13.6 | **Scale** | Median impute → StandardScaler | How recently the listing was active |
| 69 | `snapshot_month` | int32 | Snapshot (new) | Month the snapshot started | 0.0 | 12 | 1 | 12 | 7.6 | **Scale** | StandardScaler (one-hot or sin/cos for linear models) | Possible seasonality; weak signal (ρ = 0.03) |
| 70 | `snapshot_length_days` | int64 | Snapshot (new) | Length of the snapshot window in days | 0.0 | 156 | 0 | 365 | 19.2 | **Scale** | StandardScaler | Keeps window-length information |
| 71 | `operator_missing` | int32 | Operator (new) | 1 if the operator profile is missing | 0.0 | 2 | 0 | 1 | 0.2 | **Keep** | Flag (0/1), not scaled | 49.3% tier 4 and 0.7% tier 1 when missing |
| 72 | `zones_missing` | int32 | Property (new) | 1 if zones was missing | 0.0 | 2 | 0 | 1 | 17.3 | **Keep** | Flag (0/1), not scaled | 41% tier 1 when missing vs 20% otherwise |
| 73 | `utility_rooms_missing` | int32 | Property (new) | 1 if utility_rooms was missing | 0.0 | 2 | 0 | 1 | 10.7 | **Keep** | Flag (0/1), not scaled | 35% tier 1 when missing vs 23% otherwise |
| 74 | `workstations_missing` | int32 | Property (new) | 1 if workstations was missing | 0.0 | 2 | 0 | 1 | 6.7 | **Keep** | Flag (0/1), not scaled | 43% tier 1 when missing vs 23% otherwise |
