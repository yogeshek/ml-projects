<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

### Ctrl+Shift+V, or Ctrl+K V for preview

# Milestone 1 — Rental Price Tier Prediction

## Column reference

| Column | Data type | Description |
|---|---|---|
| `space_id` | int64 | Row ID within the file (0 to N−1). Not a feature. |
| `operator_ref` | object | Operator (host) name. Not unique, since different operators share names. |
| `operator_platform_age_years` | float64 | Years the operator has been on the platform |
| `operator_platform_age_months` | float64 | Extra months on the platform, beyond the full years (0–11) |
| `operator_active_years` | float64 | Years the operator has been active |
| `operator_active_months` | float64 | Extra months active, beyond the full years (0–11) |
| `operator_class` | object | Operator type: independent, managed or unverified |
| `operator_certified` | object | Whether the operator is certified (`t`/`f`) |
| `operator_portfolio_size` | float64 | Total number of listings the operator has |
| `operator_has_avatar` | object | Whether the operator has a profile picture (`t`/`f`) |
| `operator_id_verified` | object | Whether the operator's identity is verified (`t`/`f`) |
| `zone` | object | Neighbourhood code (about 1,380 values) |
| `borough` | object | Borough code, only recorded in 5 of the 16 metros |
| `geo_lat` | float64 | Latitude, shifted per metro for anonymisation |
| `geo_lon` | float64 | Longitude, shifted per metro for anonymisation |
| `space_class` | object | Property type, such as "Flex Studio" or "Ground Bay" (131 values) |
| `access_type` | object | What the guest gets: whole_unit, private_zone, managed_suite or shared_zone |
| `max_seats` | int64 | Maximum number of guests (1–16) |
| `utility_rooms` | float64 | Likely the number of bathrooms (half values allowed) |
| `zones` | float64 | Likely the number of bedrooms |
| `workstations` | float64 | Likely the number of beds |
| `facilities` | object | JSON list of amenity codes, such as `["FCL-087", "FCL-007"]` |
| `snapshot_start_date` | object | Date the snapshot window started |
| `snapshot_end_date` | object | Date the snapshot window ended |
| `min_term_days` | float64 | Minimum stay length in days |
| `max_term_days` | float64 | Maximum stay length in days (1,125 means no limit) |
| `min_term_floor` | float64 | Lowest minimum stay over the snapshot (same as `min_term_days`) |
| `min_term_ceiling` | float64 | Highest minimum stay over the snapshot |
| `max_term_floor` | float64 | Lowest maximum stay over the snapshot |
| `max_term_ceiling` | float64 | Highest maximum stay over the snapshot (same as `max_term_days`) |
| `min_term_avg` | float64 | Average minimum stay over the snapshot |
| `max_term_avg` | float64 | Average maximum stay over the snapshot |
| `bookable` | object | Whether the listing is open for booking (`t`/`f`). 99.3% are `t`. |
| `open_slots_a` | int64 | Days available in the next 30 days |
| `open_slots_b` | int64 | Days available in the next 60 days |
| `open_slots_c` | int64 | Days available in the next 90 days |
| `open_slots_d` | int64 | Days available in the next 365 days |
| `open_slots_e` | int64 | Another availability measure (0–201). Exact meaning unclear. |
| `review_count` | int64 | Total number of reviews |
| `review_count_12m` | int64 | Reviews in the last 12 months |
| `review_count_30d` | int64 | Reviews in the last 30 days |
| `review_count_prev_yr` | int64 | Reviews in the previous year |
| `booked_load` | int64 | Likely a bookings or occupancy measure (0–255). Exact meaning unclear. |
| `first_review_date` | object | Date of the first review |
| `last_review_date` | object | Date of the most recent review |
| `score_overall` | float64 | Overall rating (0–10) |
| `score_accuracy` | float64 | Rating for how accurate the listing description is (0–10) |
| `score_condition` | float64 | Rating for condition and cleanliness (0–10) |
| `score_onboarding` | float64 | Rating for the check-in experience (0–10) |
| `score_support` | float64 | Rating for communication with the operator (0–10) |
| `score_access` | float64 | Rating for location and access (0–10) |
| `score_value` | float64 | Rating for value for money (0–10) |
| `compliance_status` | object | Licence status: licensed, unlicensed, exempt or in_review |
| `operator_metro_units` | int64 | The operator's total listings in this metro |
| `operator_metro_whole` | int64 | The operator's whole-unit listings in this metro |
| `operator_metro_private` | int64 | The operator's private-room listings in this metro |
| `operator_metro_shared` | int64 | The operator's shared-room listings in this metro |
| `reviews_per_month` | float64 | Average number of reviews per month |
| `metro` | object | Metro area (city) code (16 values) |
| `price_tier` | int64 | **Target**: price tier from 1 (cheapest) to 4 (most expensive). Train only. |

Descriptions marked "likely" are inferred from the values, because the column names were disguised. The structure matches the public Airbnb listings schema.

## 1. Problem statement and ML problem type

**The problem:** the dataset holds about 280,000 rental listings. For each listing it records who operates it, where it is, what kind of space it is, how many seats and amenities it has, its booking terms, availability, and its review history and scores. In the training data, every listing also has a **price tier from 1 to 4**, from cheapest to most expensive. The task is to learn how those features relate to price tier, then **predict the tier for the 114,538 test listings**, where the tier is hidden.

In practical terms: *"Given what a listing looks like, which price band does it belong in?"* A platform could use the answer to suggest prices to new operators, or to flag listings that look overpriced or underpriced compared with similar ones.

**Type of machine learning problem:**
- **Supervised learning.** The training data comes with the correct answer (`price_tier`).
- **Multiclass classification.** The output is one of four categories (1, 2, 3, 4), not a continuous number.
- **Ordinal classes.** The tiers have a natural order, so predicting 3 for a true 4 is a smaller mistake than predicting 1.
- **Balanced classes.** Each tier makes up roughly 21–29% of the data.

**Challenges:** high-cardinality categories (`zone` has about 1,380 values and `space_class` has 131), a list-valued column (`facilities`), dates stored as text, and missing review data for about 19% of listings.

---

## 2. Dataset description

### Files

| File | Rows | Columns | Purpose |
|---|---|---|---|
| `train.csv` | 279,746 | 60 | Training data. It includes the target column `price_tier`. |
| `test.csv` | 114,538 | 59 | The same columns without `price_tier`. Used for the Kaggle submission. |

`space_id` runs from 0 to N−1 separately in each file (0–279,745 in train, 0–114,537 in test). It identifies a row within its own file, so the same ID in train and test does **not** mean the same listing.

### What a single row represents

Each row is **one rental listing as it looked during a snapshot window** (86.7% start in July–September 2024, with a small tail to August 2025; reviews run up to the end of July 2024). It describes the space, its operator (the host), its location, its booking rules, its availability and its review history, plus the listing's **price tier** (1–4) in train.

### Columns by role and data type

| Role | Data type | Columns |
|---|---|---|
| Identifier | int64 | `space_id` |
| Target | int64 | `price_tier` |
| Operator (host) | float64 | `operator_platform_age_years`, `operator_platform_age_months`, `operator_active_years`, `operator_active_months`, `operator_portfolio_size` |
| | int64 | `operator_metro_units`, `operator_metro_whole`, `operator_metro_private`, `operator_metro_shared` |
| | object | `operator_ref`, `operator_class`, `operator_certified`, `operator_has_avatar`, `operator_id_verified` |
| Location | float64 | `geo_lat`, `geo_lon` |
| | object | `metro`, `zone`, `borough` |
| Property and space | int64 | `max_seats` |
| | float64 | `utility_rooms`, `zones`, `workstations` |
| | object | `space_class`, `access_type`, `facilities` |
| Booking terms | float64 | `min_term_days`, `max_term_days`, `min_term_floor`, `min_term_ceiling`, `max_term_floor`, `max_term_ceiling`, `min_term_avg`, `max_term_avg` |
| | object | `bookable` |
| Availability and demand | int64 | `open_slots_a`, `open_slots_b`, `open_slots_c`, `open_slots_d`, `open_slots_e`, `booked_load` |
| Reviews | int64 | `review_count`, `review_count_12m`, `review_count_30d`, `review_count_prev_yr` |
| | float64 | `reviews_per_month`, `score_overall`, `score_accuracy`, `score_condition`, `score_onboarding`, `score_support`, `score_access`, `score_value` |
| | object | `first_review_date`, `last_review_date` |
| Snapshot metadata and compliance | object | `snapshot_start_date`, `snapshot_end_date`, `compliance_status` |

**Totals:** 60 columns, of which 17 are int64, 26 are float64 and 17 are object.

Several object columns are other types stored as text: yes/no flags as `'t'`/`'f'`, dates as text, and `facilities` as a JSON list.

---

## 3. Target variable and evaluation metric

### Target distribution (`price_tier`)

| price_tier | Count | % of rows |
|---|---|---|
| 1 | 66,889 | 23.91% |
| 2 | 81,530 | 29.14% |
| 3 | 60,839 | 21.75% |
| 4 | 70,488 | 25.20% |
| **Total** | **279,746** | **100%** |

- **4 ordered classes** (1 is the cheapest, 4 the most expensive), so this is multiclass classification.
- **Fairly balanced:** the largest class (tier 2, 29.1%) is only 1.34× the smallest (tier 3, 21.8%), so no resampling or class weights are needed.
- **No missing values** in the target.
- **Baseline:** always predicting tier 2 gives about 29% accuracy.

### Evaluation metric: F1 score

For one class, F1 is the **harmonic mean of precision and recall**:

```
Precision = TP / (TP + FP)   → of the rows predicted as this tier, how many really are this tier
Recall    = TP / (TP + FN)   → of the rows that really are this tier, how many were found
F1        = 2 × Precision × Recall / (Precision + Recall)
```

F1 is only high when **both** precision and recall are high. For 4 tiers, F1 is calculated for each tier and then averaged. For multiclass competitions this is usually **macro F1**:

```
Macro F1 = (F1_tier1 + F1_tier2 + F1_tier3 + F1_tier4) / 4
```

| Average | How it combines the four scores | For this dataset |
|---|---|---|
| **Macro** | Equal weight for each tier | The most likely one. Every tier counts the same. |
| **Weighted** | Each tier weighted by its row count | Almost the same as macro, because the tiers are balanced. |
| **Micro** | Pools all predictions together | Equals accuracy for single-label problems. |

**What it captures:**
- **Performance on every tier.** Predicting tier 2 for everything gets 29% accuracy but a macro F1 of only 0.11.
- **A balance of the two error types.** A wrong tier hurts that tier's precision and the true tier's recall.
- **Not the order of the tiers.** Predicting 1 for a true 4 costs the same as predicting 3.

**Baselines to beat:**

| Model | Macro F1 |
|---|---|
| Always predict tier 2 (`most_frequent`) | 0.11 |
| Random guessing in proportion to the tier counts (`stratified`) | 0.25 |

**What it means for modelling:** use a classifier that predicts the tier directly, check F1 for each tier with `classification_report`, and evaluate locally with `f1_score(y_val, y_pred, average='macro')`.

---

## 4. Missing data analysis

### How much data is missing

Overall, **5.12% of cells** in train are empty, and **87.3% of rows** have at least one missing value. Test has almost the same rates.

| Columns | Missing in train | Missing in test |
|---|---|---|
| `borough` | 76.66% (214,451 rows) | 75.12% |
| Review block: `first_review_date`, `last_review_date`, `reviews_per_month`, all 7 `score_*` | 19.39% (≈54,240 rows) | 18.73% |
| `zones` | 17.31% | 18.42% |
| `utility_rooms` | 10.69% | 10.59% |
| `workstations` | 6.71% | 7.04% |
| Operator block: 9 `operator_*` columns | 0.22% (604–606 rows) | 0.19% |
| `bookable` | 0.03% (97 rows) | 0.03% |
| Term block: 6 `min/max_term_*` columns | 0.01% (41 rows) | 0.01% |

The other 30 columns have no missing values.

### How the missing values were identified

1. **Counted nulls** in each column with `isna().sum()`, for train and test.
2. **Checked which columns go missing together**, by testing whether each group is always null on the same rows.
3. **Checked against other columns** with `groupby` (for example, `borough` by `metro`, and `zones` by `access_type`).
4. **Checked against the target** with `pd.crosstab` and a chi-square test.
5. **Looked for missing values in disguise**, such as `'[]'`, 0 and huge placeholder numbers.

**Types of missing data:**
- **MCAR (missing completely at random):** unrelated to anything.
- **MAR (missing at random):** depends on other observed columns.
- **MNAR (missing not at random):** depends on the missing value itself.
- **Structural (not applicable):** the value can't exist for that row.

### Patterns and why the data is missing

| Group | Pattern | Why | Type | Related to the target? |
|---|---|---|---|---|
| **`borough`** | 100% missing in 11 metros, 0% in the other 5 | Only some cities have boroughs | **Structural / MAR**, fully determined by `metro` | Yes (p ≈ 0): more tier 1 (26.7% vs 14.7%), but that's a metro effect |
| **Review block** | All 10 columns null together (99.99%), exactly when `review_count` = 0 | No reviews means no scores or dates | **Structural** | Yes (p ≈ 0): more tier 1 (29.7% vs 22.5%) |
| **`zones`** | 52.3% missing for `private_zone`, 6.4% for `whole_unit` | Not recorded for room-only or certain space types | **MAR** | **Strongly** (p ≈ 0): when missing, 41.0% tier 1 and only 6.8% tier 4, compared with 20.3% and 29.0% when present |
| **`utility_rooms`, `workstations`** | Missing together (correlation 0.57) | Incomplete property details | **MAR** | Yes (p ≈ 0): 35–43% tier 1 when missing, against about 22.5% |
| **Operator block** | All 9 columns missing on the same 604 rows | Operator profile missing, probably removed or hidden | **MNAR-like** | **Very strongly** (p = 1e-74): 49.3% tier 4 and only 0.7% tier 1 |
| **Term block** | All 6 columns missing on the same 41 rows | Booking rules not captured | Likely MCAR | Too few rows to matter |
| **`bookable`** | 97 scattered rows | Random gaps | **MCAR** | **No** (p = 0.059) |

**Hidden missing values:** `facilities = '[]'` (0.1%), `max_term_days` > 10 years (0.02%), and `zones = 0` (0.01%).

**Key finding:** most of the missing data is **structured, not random**, and most patterns are linked to `price_tier`. Missingness itself is a **predictive feature**.

### Handling plan

| Group | Handling | Reason |
|---|---|---|
| `borough` | **Drop it** | Structurally missing in 11 of 16 metros. Covered by `metro` and `zone`. |
| Review block | Add a **`has_reviews` flag**. Set `reviews_per_month` to 0. Convert dates to "days since review", with missing as −1. Fill scores with the median | The null means "no reviews". The flag keeps that signal. |
| `zones`, `utility_rooms`, `workstations` | Add **a missing-indicator flag for each**, then fill with the **median within the same `access_type` and `max_seats`** | Missingness is predictive, and the grouped median gives realistic values. |
| Operator block | Add an **`operator_missing` flag**, set the t/f flags to 0, fill numbers with the median | The flag is a strong tier-4 signal. |
| Term block, `bookable` | Fill with the median or mode. Drop `bookable` anyway | Too few rows to matter, and `bookable` is 99% one value. |
| Hidden missing | Treat `'[]'` as 0 amenities, cap `max_term_*` | Real values in an unusual format. |

**Implementation:** `SimpleImputer(strategy='median', add_indicator=True)` inside the `ColumnTransformer`, fitted on train only. Alternatively, `HistGradientBoostingClassifier` handles NaN natively.

---

## 5. Data integrity: duplicates, invalid and inconsistent values

### Duplicate records

| Check | Result |
|---|---|
| Exact duplicate rows (all columns except `space_id`) | **1,116 extra copies** across 724 groups, involving 1,840 rows (0.7% of train) |
| Group sizes | Mostly pairs (524 groups), but some appear 9–14 times |
| Duplicates on features only (ignoring `price_tier`) | 752 groups, involving 1,912 rows |
| Same features but **different `price_tier`** | **43 groups** (119 rows) |
| Train rows identical to a test row | 0 |
| Near-duplicates (same operator, zone, space class, seats and coordinates) | **46,852 extra rows** across 25,997 groups, involving 72,849 rows (26% of train) |

- **Exact duplicates are errors.** Drop the extra copies **before** the train/validation split.
- **The 43 conflicting groups are label noise.** Keep the most common tier in each group, or drop the group.
- **Near-duplicates are genuine, separate listings** from multi-unit operators (median portfolio of 20 listings, against 4 overall). Within a group, `access_type` matches in 99.8% of groups, but `review_count` matches in only 12.0% and `facilities` in 8.6%, so they aren't copies. The coordinates are coarse (only 12,849 distinct lat/lon pairs), so "same coordinates" means the same small area, not the same building. 68.5% of groups share a single tier.
- **Action for near-duplicates:** keep them, but split CV folds with `GroupKFold` by `operator_ref` + `zone`, so similar units from one operator don't appear on both sides of the split and inflate the validation score.

### Impossible and invalid values

| Issue | Finding | Error or genuine? | Action and reason |
|---|---|---|---|
| **`geo_lat` above 90** | 60.9% of rows; each metro sits in its own narrow band | **Deliberate anonymisation** | **Keep.** Valid relative to each other within a metro. Optionally convert to distance from the metro's centre. |
| **`max_term_days` up to 577 million days** | 62 rows above 1,125 | **Error or placeholder** (1,125 is the "no limit" default) | **Cap at 1,125**, for all `max_term_*`. |
| `reviews_per_month` above 30 | 42 rows, all with high review counts | **Genuine** | **Keep** and log-transform. |
| `utility_rooms` with half values | 19.2% of rows | **Genuine**: half bathrooms | **Keep.** |
| `zones` = 0 | 40 rows | **Genuine**: studios | **Keep.** |
| A score of 0, or below 1 | 1 row and 5 rows | Unusual but possible | **Keep.** |

### Inconsistent values

**Cross-column checks that passed** (0 violations): min stay ≤ max stay; floor ≤ ceiling; 12-month reviews ≤ total reviews, and 30-day ≤ 12-month; first review ≤ last review; no review date after the snapshot; snapshot end ≥ start; availability increases across the 30, 60, 90 and 365-day windows; every listing with reviews has a review date.

| Issue | Finding | Error or genuine? | Action and reason |
|---|---|---|---|
| **`operator_ref` isn't a unique ID** | 6,187 names in more than one metro, 8,240 with different platform ages | **Genuine name collisions** | **Drop it.** It can't identify an operator reliably. |
| `operator_metro_units` ≠ whole + private + shared | 3,428 rows (1.23%) | **Minor error** (timing) | **Keep** the separate counts, or recompute the total. |
| `operator_metro_units` > `operator_portfolio_size` | 1,849 rows (0.66%) | **Minor error** | **Keep.** |
| `workstations` more than twice `max_seats` | 924 rows (0.33%), mostly shared and private zones | **Mostly genuine** (dorm-style rooms) | **Keep**, cap extreme ratios. |
| `operator_active_years` > `operator_platform_age_years` | 3 rows | **Error** | **Keep.** Negligible. |
| `zone` code in more than one metro | 10 zones | Codes reused across metros | **Combine `metro` and `zone`** into one key. |
| Categories only in test | 16 zones and 10 space classes | Genuine new values | Encoders with `handle_unknown`. |
| Spelling or capitalisation variants | None found | n/a | No action. |

### How feature importance was judged

1. **Near-constant columns:** the most common value covers at least 95% of rows.
2. **Redundant columns:** numeric pairs with |correlation| ≥ 0.95.
3. **Mutual information with `price_tier`** on a 60,000-row sample.
4. **Sense check:** mutual information overstates columns with many unique values. `operator_ref` scores highest (0.63) only because its near-unique names let it memorise tiers.

**Most informative:** location (`zone` 0.26, `geo_lon` 0.20, `geo_lat` 0.20, `metro` 0.15), size (`max_seats` 0.15, `zones` 0.13, `workstations` 0.10), and `space_class` (0.10).

### Less important columns

| Column | Reason |
|---|---|
| `bookable` | 99.3% one value; mutual information 0.0006 |
| `operator_id_verified` | 98.4% one value; mutual information 0.0008 |
| `operator_has_avatar` | 95.6% one value; mutual information 0.0009 |
| `operator_metro_shared` | 98.2% one value |
| `min_term_floor` | Identical to `min_term_days` (r = 1.0) |
| `max_term_ceiling` | Identical to `max_term_days` (r = 1.0) |
| `open_slots_b` | Nearly identical to `open_slots_c` (r = 0.96) |
| `operator_platform_age_months`, `operator_active_months` | Mutual information below 0.004 |
| `operator_certified`, `score_support` | Mutual information below 0.004 |
| `operator_ref` | Not a reliable ID; its high score is memorisation |
| `space_id` | Row identifier only |
| `borough` | 76.7% missing; covered by `metro` and `zone` |

### Summary of actions

| Issue | Error or genuine? | Action |
|---|---|---|
| 1,116 exact duplicate rows | Error | Drop before the train/validation split |
| 43 groups with conflicting tiers | Label noise | Keep the most common tier, or drop the group |
| Near-duplicate multi-unit listings | Genuine | Keep; group CV folds by operator or location |
| Latitude above 90 | Deliberate anonymisation | Keep; use positions only within a metro |
| `max_term_*` above 1,125 | Error or placeholder | Cap at 1,125 |
| High `reviews_per_month`, half rooms, studios | Genuine | Keep (log-transform reviews per month) |
| `operator_ref` name collisions | Genuine, but not an ID | Drop the column |
| Operator count mismatches | Minor error | Keep the separate counts |
| Zone codes reused across metros | Genuine | Combine `metro` and `zone` into one key |
| Near-constant and redundant columns | n/a | Drop |

---

## 6. Numerical features: distributions, outliers and scale

### Approach

1. **Summary statistics** for the 41 numeric columns (excluding `space_id` and the target): mean, standard deviation, quartiles, 99th percentile and maximum.
2. **Skewness:** |skew| above 1 means a strongly lopsided distribution.
3. **Share of zeros:** a large spike at 0 often means "none" or "not applicable", which a transform alone won't fix.
4. **IQR outlier rule:** values below Q1 − 1.5×IQR or above Q3 + 1.5×IQR. It flags *candidates* only; each was then judged as an error or a genuine value.
5. **Spearman correlation with `price_tier`:** based on ranks, so skew and outliers don't distort it.
6. **Histograms** of the key columns (Figure 1), a **before/after log1p comparison** (Figure 2), and **averages by price tier** (Figure 3).

Code: [q6_numeric_plots.py](q6_numeric_plots.py) produces the figures.

### Summary statistics of important columns

The table shows 20 of the 41 numeric columns. **All 41 are listed in [Appendix A](#appendix-a-statistics-for-all-41-numeric-columns).** A column was included here if it met at least one of these criteria:

1. **It represents a family of similar columns.** For example, `score_overall` stands for all seven `score_*` columns, which share the same shape.
2. **It's among the strongest signals for the target**, such as the size columns, `operator_metro_private` and `geo_lat`.
3. **It has a problem that needs handling:** an error (`max_term_days`), a spike at zero (`booked_load`, `review_count_30d`), a cap (`booked_load` at 255) or a misleading outlier count (`geo_lat`).
4. **It isn't a duplicate** of another column.

| Excluded | Count | Reason | Represented by |
|---|---|---|---|
| `min_term_floor`, `max_term_ceiling` | 2 | Identical to another column (r = 1.0) | `min_term_days`, `max_term_days` |
| `min_term_ceiling`, `max_term_floor`, `min_term_avg`, `max_term_avg` | 4 | Same family: spiky policy values with the same outliers | `min_term_days`, `max_term_days` |
| `open_slots_b` | 1 | Almost identical to `open_slots_c` (r = 0.96) | `open_slots_c` |
| `review_count_12m`, `review_count_prev_yr` | 2 | Same right-skewed shape as the other review counts | `review_count`, `review_count_30d` |
| `score_accuracy`, `score_condition`, `score_onboarding`, `score_support`, `score_access`, `score_value` | 6 | All bunched near 10 with a long left tail (skew −4 to −6) | `score_overall` |
| `operator_platform_age_years`, `operator_platform_age_months`, `operator_active_years`, `operator_active_months` | 4 | Well-behaved: roughly flat, no outliers, almost no link to the target (Spearman 0.07 or less) | Nothing needed: no transformation required |
| `operator_metro_whole`, `operator_metro_shared` | 2 | Same family as the other operator counts. `shared` is 98% zero | `operator_metro_units`, `operator_metro_private` |

| Column | Median | Middle 50% (Q1–Q3) | 99th pct | Max | Skew | % zeros | % IQR outliers | Spearman with tier |
|---|---|---|---|---|---|---|---|---|
| `max_seats` | 3 | 2–4 | 12 | 16 | 1.96 | 0.0 | 6.5 | **0.50** |
| `zones` (bedrooms) | 1 | 1–2 | 5 | 50 | 6.68 | 0.0 | 5.2 | **0.45** |
| `workstations` (beds) | 2 | 1–3 | 8 | 60 | 5.58 | 0.0 | 2.1 | **0.43** |
| `utility_rooms` (baths) | 1 | 1–1.5 | 4.5 | 50 | 7.38 | 0.0 | 7.4 | **0.31** |
| `min_term_days` | 2 | 1–4 | 100 | 365 | 6.44 | 0.0 | 19.0 | −0.13 |
| `max_term_days` | 365 | 300–1,125 | 1,125 | 577,341,108 | 118.31 | 0.0 | 0.0 | −0.02 |
| `open_slots_a` (next 30 days) | 14 | 5–27 | 30 | 30 | 0.05 | 13.7 | 0.0 | −0.14 |
| `open_slots_c` (next 90 days) | 62 | 35–84 | 90 | 90 | −0.51 | 4.6 | 0.0 | −0.16 |
| `open_slots_d` (next 365 days) | 257 | 138–337 | 365 | 365 | −0.43 | 0.0 | 0.0 | −0.08 |
| `open_slots_e` | 146 | 87–179 | 199 | 201 | −0.70 | 2.1 | 0.0 | −0.09 |
| `booked_load` | 36 | 0–126 | 255 | 255 | 0.97 | 31.1 | 0.0 | 0.04 |
| `review_count` | 11 | 1–48 | 406 | 4,222 | 5.36 | 19.4 | 10.2 | 0.06 |
| `review_count_30d` | 0 | 0–1 | 7 | 121 | 8.60 | 61.5 | 13.9 | 0.09 |
| `reviews_per_month` | 1.00 | 0.34–2.19 | 7.07 | 150.18 | 9.88 | 0.0 | 3.9 | 0.07 |
| `score_overall` | 9.70 | 9.34–9.96 | 10 | 10 | −4.58 | 0.0 | 6.7 | 0.05 |
| `operator_portfolio_size` | 4 | 1–19 | 542 | 5,978 | 16.08 | 0.1 | 14.3 | −0.03 |
| `operator_metro_units` | 3 | 1–15 | 331 | 754 | 5.33 | 0.0 | 14.4 | −0.04 |
| `operator_metro_private` | 0 | 0–1 | 97 | 233 | 8.80 | 67.4 | 17.8 | **−0.31** |
| `geo_lat` | 94.62 | 68.04–100.94 | 111.63 | 111.77 | −1.23 | 0.0 | 18.3 | **0.35** |
| `geo_lon` | −31.13 | −76.56 to −21.27 | 86.97 | 87.05 | 0.56 | 0.0 | 10.4 | −0.01 |

### Distribution of values

![Figure 1](figures/fig1_distributions.png)

![Figure 2](figures/fig2_log_transform.png)

![Figure 3](figures/fig3_size_by_tier.png)

### Findings: shapes

| Group | Columns | Shape | What it means |
|---|---|---|---|
| **Heavy right-skewed counts** | `review_count*`, `reviews_per_month`, `operator_portfolio_size`, `operator_metro_*` | Most values are small, with a very long tail (skew 5–16). For example, the median portfolio is 4 but the maximum is 5,978. | The IQR rule flags 10–18% of these as outliers, but they're the genuine tail (large operators, busy listings), not errors. A log transform brings the skew down to 0.1–1.1 (Figure 2). |
| **Small whole-number size counts** | `max_seats`, `zones`, `workstations`, `utility_rooms` | Discrete, peaking at 1–2, with a short right tail. `max_seats` favours even numbers (2 and 4). A few extreme values (50 bedrooms, 60 beds) | Mostly genuine. The extremes above the 99th percentile are rare and likely errors or very unusual properties. |
| **Bounded availability** | `open_slots_a`–`e` | Bounded by the window length (0–30, 0–90, 0–365) with spikes at both ends. 29,717 rows (10.6%) are free for all of the next 90 days, and 59,398 for at least 87 of them. | Full availability may mean an inactive or new listing. These are bounded, so no outliers are possible. |
| **Zero-inflated and capped** | `booked_load` | 31.1% are exactly 0 and 9.0% sit exactly at the maximum of 255 | The values look capped at 255, so the true value is unknown above it. A spike at 0 means "no bookings". |
| **Ceiling-bounded scores** | `score_*` | Piled up near 10 (median 9.70), with a long left tail (skew −4 to −6) and heaps at round numbers (8.0, 9.0) | Little variation, so weak predictors (Spearman ≈ 0.05). Low scores are rare but genuine. |
| **Policy values (spikes)** | `min_term_days`, `max_term_days` | A few repeated values: `min_term_days` at 1, 2, 3 and 30 (monthly-stay rules). After capping, `max_term_days` is 41.0% at 365 and 29.2% at 1,125 | These behave like categories (rules chosen from a menu) rather than smooth numbers. |
| **Multi-modal coordinates** | `geo_lat`, `geo_lon` | Separate clusters, one per metro, because of the per-metro shift | The 18% IQR "outliers" are whole metros, not bad values. |

### Findings: scale

The columns are on very different scales:
- 0–1 for flags
- 0–10 for scores
- 0–365 for availability
- 0–5,978 for portfolio size
- up to 577 million for the uncapped `max_term_days`

**Tree models** (Random Forest, gradient boosting) split on one column at a time, so they're unaffected by scale. **Distance-based or gradient-trained models** (logistic regression, KNN and neural networks such as an MLP) need the columns on a similar scale. Without it, the large-range columns dominate the learning.

### Findings: relationship with the target

- **Size is the strongest numeric signal.** `max_seats` (Spearman 0.50), `zones` (0.45), `workstations` (0.43) and `utility_rooms` (0.31) all increase with tier. For example, average capacity goes from 2.42 seats in tier 1 to 5.32 in tier 4 (Figure 3).
- **`operator_metro_private` is negative (−0.31):** operators who rent out private rooms tend to be in the cheaper tiers.
- **`geo_lat` (0.35)** mostly reflects which metro a listing is in, because of the per-metro shift.
- **Availability is weakly negative** (−0.14 to −0.16): cheaper listings have more free days.
- **Scores and review counts are close to 0**, so they carry little direct signal.

### Transformations needed

| Columns | Transformation | Reason |
|---|---|---|
| `review_count*`, `reviews_per_month`, `operator_portfolio_size`, `operator_metro_*` | **`log1p`** (log of 1 + x, which handles zeros) | Reduces skew from 5–16 down to 0.1–1.1 and compresses the genuine long tail without deleting it |
| `max_term_*` | **Cap at 1,125**, then treat as categories (≤ 30, ≤ 365, 1,125 = no limit) | Values above 1,125 are placeholders, and the rest are a small menu of policy values |
| `min_term_days`, `min_term_avg` | **Cap at 365**, add a **`monthly_min` flag** (≥ 28 days), then `log1p` | Monthly-stay listings form a separate group, and the log handles the remaining skew |
| `zones`, `workstations`, `utility_rooms`, `max_seats` | **Cap at the 99th percentile** (learned on train) | Removes the rare extremes (50 bedrooms) while keeping the real 1–8 range |
| `booked_load` | **Add flags for 0 and for 255**, keep the raw value | The spikes have their own meaning ("no bookings" and "capped") |
| `open_slots_*` | **No transform.** Optionally convert to a share of the window (`open_slots_c / 90`) and add a fully-available flag | Already bounded; the share puts all windows on a 0–1 scale |
| `score_*` | **No transform**, optionally a `low_score` flag (below 9) | Bounded 0–10. A transform adds little because tree models only use the order of the values |
| `geo_lat`, `geo_lon` | Replace or supplement with **distance from the metro centre** | Raw values encode the metro shift, not location within the city |
| All numeric columns (only for linear models or an MLP) | **`StandardScaler`** after the steps above, or **`RobustScaler`** if outliers remain | Puts every column on a similar scale. Not needed for tree models. |

All caps, centres and scalers are **fitted on the training split only** and then applied to validation and test, the same way as the encoders.

---

## 7. Categorical and other non-numeric features

### Model of choice

**`HistGradientBoostingClassifier`** (scikit-learn), a gradient-boosted tree model:
- It handles 280,000 rows quickly.
- It accepts missing values natively.
- It isn't affected by feature scale.
- It handles both one-hot columns and target-encoded columns well.

The representations below are chosen for it. Where a linear model or neural network would need something different, that's noted.

### Approach

1. **Classified each text column by what it really contains:** a category, a yes/no flag, an identifier, a date or a list.
2. **Frequency distributions:** number of distinct values, share of the most common value, and how many values are rare (under 1% of rows).
3. **Coverage of test:** values that appear in test but never in train, which the model can't learn from.
4. **Association with `price_tier`:** the tier mix for each value, summarised by **Cramér's V**. It runs from 0 (no association) to 1 (the category fully determines the tier) and is the categorical counterpart of correlation. It's inflated for columns with very many values, so it's not reported for identifiers or lists.

### Types of values

| Type | Columns | Count |
|---|---|---|
| Low-cardinality categories (≤ 16 values) | `operator_class`, `access_type`, `compliance_status`, `metro` | 4 |
| High-cardinality categories | `zone` (1,380), `space_class` (131), `borough` (55) | 3 |
| Yes/no flags stored as `'t'`/`'f'` | `operator_certified`, `operator_has_avatar`, `operator_id_verified`, `bookable` | 4 |
| Identifier / free-text name | `operator_ref` | 1 |
| List of codes (JSON text) | `facilities` | 1 |
| Dates stored as text | `snapshot_start_date`, `snapshot_end_date`, `first_review_date`, `last_review_date` | 4 |
| **Total** | | **17** |

These are all 17 `object` columns in the data.

### Frequency distributions and test coverage

| Column | Distinct values | Missing % | Most common value (share) | Rare values (< 1%) | Rows in rare values | Test-only values (test rows affected) | Cramér's V with tier |
|---|---|---|---|---|---|---|---|
| `operator_class` | 3 | 0.0 | unverified_operator (45.6%) | 0 | 0.0% | 0 | 0.091 |
| `access_type` | 4 | 0.0 | whole_unit (75.4%) | 2 | 1.2% | 0 | 0.208 |
| `compliance_status` | 4 | 0.0 | unlicensed (55.3%) | 0 | 0.0% | 0 | 0.184 |
| `metro` | 16 | 0.0 | MTR-09 (12.8%) | 0 | 0.0% | 0 | **0.323** |
| `zone` | 1,380 | 0.0 | 3.9% | 1,372 | 83.3% | 16 (0.03%) | **0.403** |
| `space_class` | 131 | 0.0 | Ground Bay (54.1%) | 121 | 7.8% | 10 (0.01%) | 0.251 |
| `borough` | 55 | 76.7 | 16.3% | 36 | 10.5% | 0 | 0.129 |
| `operator_certified` | 2 | 0.2 | f (64.6%) | 0 | 0.0% | 0 | 0.043 |
| `operator_has_avatar` | 2 | 0.2 | t (95.8%) | 0 | 0.0% | 0 | 0.029 |
| `operator_id_verified` | 2 | 0.2 | t (98.6%) | 0 | 0.0% | 0 | 0.027 |
| `bookable` | 2 | 0.0 | t (99.3%) | 1 | 0.7% | 0 | 0.021 |
| `operator_ref` | 41,903 | 0.2 | 0.5% | all | 100% | 13,452 (**33.6%**) | n/a |
| `facilities` | 251,649 combinations (144 codes) | 0.0 | 0.1% | all | 100% | 1 code | n/a |

**Tier mix for the strongest low-cardinality categories** (% of rows in each tier):

| Value | Share of rows | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---|---|---|---|
| `access_type` = whole_unit | 75.4% | 16.8 | 27.6 | 24.8 | 30.8 |
| `access_type` = private_zone | 23.4% | 45.4 | 34.9 | 12.4 | 7.3 |
| `access_type` = shared_zone | 0.7% | **84.9** | 9.7 | 2.4 | 2.9 |
| `access_type` = managed_suite | 0.5% | 14.3 | 21.2 | 26.7 | **37.8** |
| `compliance_status` = licensed | 34.6% | 8.2 | 27.4 | 30.6 | 33.8 |
| `compliance_status` = unlicensed | 55.3% | 34.5 | 29.0 | 15.9 | 20.7 |
| `operator_class` = managed_operator | 14.4% | 14.8 | 24.7 | 24.0 | 36.5 |
| `metro` = MTR-07 (cheapest) | 6.5% | **75.4** | 16.4 | 4.9 | 3.3 |
| `metro` = MTR-09 (most expensive) | 12.8% | 8.1 | 23.1 | 22.9 | **46.0** |

**Findings:**
- **Location is the strongest categorical signal.** `zone` (V = 0.40) and `metro` (V = 0.32) both matter a lot. The share of tier-1 listings ranges from 3.5% in MTR-02 to 75.4% in MTR-07.
- **The type of access is a strong signal even in its rare values.** Shared zones are 84.9% tier 1, and managed suites are 37.8% tier 4. These values are under 1% of rows but must be kept, not merged.
- **Licensed listings are more expensive** (8.2% tier 1, against 34.5% for unlicensed).
- **The yes/no flags carry almost no signal** (V ≤ 0.043), and three of the four are over 95% one value.
- **`zone` has a long tail:** 1,372 of its 1,380 values are rare, and 627 zones have fewer than 30 rows. That's too few for one-hot encoding.
- **`operator_ref` can't generalise:** 33.6% of test rows have an operator name that never appears in train.

### How each column is represented

| Column | Representation | Reason |
|---|---|---|
| `operator_class`, `access_type`, `compliance_status`, `metro` | **One-hot encoding**, `handle_unknown='ignore'` | Few values with no natural order. One-hot adds only 27 columns and lets the model learn a separate effect for each value, including the rare but strong `shared_zone` and `managed_suite`. |
| `space_class` | **Group rare values (< 1%) into "Other", then one-hot** (`min_frequency=0.01`, `handle_unknown='infrequent_if_exist'`) | The 10 types above 1% cover 92.2% of rows. The 121 rare types (7.8% of rows) are too thin to learn individually. Test-only types also fall into "Other". |
| `zone` | **Target encoding** on a combined `metro_zone` key, with cross-fitting and smoothing (`TargetEncoder`) | One-hot would add 1,380 sparse columns, most with too few rows to learn from. Target encoding replaces each zone with its (smoothed) average tier, and small zones are pulled towards the overall average. Cross-fitting stops a row's own tier leaking into its value. Combining with `metro` separates the 10 codes shared between metros. Test-only zones get the overall average. |
| `operator_certified`, `operator_has_avatar`, `operator_id_verified` | **Map to 1/0**; missing → 0, plus the `operator_missing` flag from section 4 | Already yes/no. One column each, no encoding needed. |
| `bookable` | **Drop** | 99.3% one value and V = 0.021 |
| `borough` | **Drop** | 76.7% missing, and covered by `metro` and `zone` |
| `operator_ref` | **Drop** | Not a unique ID (section 5), and a third of test rows have unseen names, so anything learned from it won't transfer |

For a **linear model or neural network**, the same representations work, followed by scaling (section 6). For HistGradientBoosting, an alternative to one-hot is its **native categorical support** (`categorical_features=...`) on ordinal-encoded columns.

### Special columns

#### `facilities` (list of amenity codes)

Each value is a JSON list such as `["FCL-087", "FCL-007", …]`. The 251,649 distinct strings are really combinations of **144 amenity codes**, so the column must be split into its codes rather than encoded as one category.

| Finding | Value |
|---|---|
| Distinct amenity codes | 144 (1 extra code appears only in test) |
| Amenities per listing | Median 30, middle 50% 20–40, maximum 101 |
| Listings with no amenities (`[]`) | 289 |
| Duplicate codes within a list | None |
| Codes in ≥ 50% / 10–50% / 1–10% / < 1% of listings | 24 / 40 / 61 / 19 |
| Most common codes | FCL-078 (97.8%), FCL-145 (87.0%), FCL-135 (84.1%) |
| `facility_count` vs tier | Spearman **0.28**; median count rises from 24 (tier 1) to 36 (tier 4) |
| Codes linked to higher tiers | FCL-069 (+0.94 average tier with vs without), FCL-060 (+0.86), FCL-082 (+0.78) |
| Codes linked to lower tiers | FCL-053 (−0.89), FCL-024 (−0.52), FCL-044 (−0.49) |

**Representation:**
- **Multi-hot encoding:** one 0/1 column per code, for example with `CountVectorizer(token_pattern=r'FCL-\d+', binary=True)`. The test-only code is ignored automatically.
- **`facility_count`:** the number of amenities, a strong single feature.
- Optionally drop the 19 codes found in under 1% of listings, and codes found in nearly every listing (FCL-078 at 97.8%), because they barely vary.

Individual codes shift the average tier by up to almost a full tier, so the per-code columns add real information beyond the count.

#### Dates

| Column | Range in train | Range in test |
|---|---|---|
| `snapshot_start_date` | 2024-08-07 to 2025-08-29 (86.7% in July–September 2024) | 2024-08-07 to 2025-08-25 |
| `snapshot_end_date` | 2024-08-08 to 2025-08-30 | 2024-08-08 to 2025-08-30 |
| `first_review_date` | 2007-06-19 to 2024-07-24 | 2007-09-03 to 2024-07-24 |
| `last_review_date` | 2009-06-05 to 2024-07-29 | 2010-03-14 to 2024-07-28 |

Train and test cover the same periods, so date-based features will behave the same in both.

**Findings:**
- **Dates as raw text are meaningless to a model,** and as categories they'd have thousands of values. They need converting into numbers.
- **Reviews stop at the end of July 2024,** but some snapshots run to 2025. Measuring review recency from each row's own snapshot date would make the 2025 rows look stale for no real reason. A **fixed reference date (2024-07-31)** is used instead.
- **The snapshot window is usually short** (median 2 days, middle 50% 1–5, maximum 365). Its exact meaning is unclear from the data.
- **Date-derived features have weak direct links to the tier:** years since first review (Spearman 0.015), days since last review (−0.046) and snapshot month (0.027).

**Representation:**

| Derived feature | Calculation | Purpose |
|---|---|---|
| `years_since_first_review` | (2024-07-31 − `first_review_date`) in years | How established the listing is |
| `days_since_last_review` | (2024-07-31 − `last_review_date`) in days | How recently it was active |
| `has_reviews` | 1 if `first_review_date` exists | Separates "no reviews" from old reviews (section 4) |
| `snapshot_length_days` | `snapshot_end_date` − `snapshot_start_date` | Keeps any information in the window length |
| `snapshot_month` | Month of `snapshot_start_date` | Possible seasonality |

The raw date columns are dropped after conversion. Missing review dates (no reviews) are left as NaN for HistGradientBoosting, or filled with −1 for other models, alongside the `has_reviews` flag.

### Summary

| Column | Type | Representation |
|---|---|---|
| `operator_class`, `access_type`, `compliance_status`, `metro` | Low-cardinality category | One-hot |
| `space_class` | High-cardinality category | Rare values grouped, then one-hot |
| `zone` | High-cardinality category | Target encoding on `metro_zone`, cross-fitted |
| `operator_certified`, `operator_has_avatar`, `operator_id_verified` | Yes/no flag | 1/0 |
| `facilities` | List of codes | Multi-hot (144 codes) + `facility_count` |
| Review dates | Date | Years/days before 2024-07-31 + `has_reviews` |
| Snapshot dates | Date | `snapshot_length_days`, `snapshot_month` |
| `bookable`, `borough`, `operator_ref` | n/a | Dropped |

All encoders are **fitted on the training split only** and then applied to validation and test.

---

## 8. Relationships between features and the target

### Expectations before looking

Based on the problem and common sense:
- **Size ↑:** more seats, bedrooms and bathrooms → higher tier.
- **Location:** some metros and neighbourhoods are pricier; central listings cost more.
- **Access type:** whole unit > private room > shared room.
- **Amenities ↑:** more facilities → higher tier.
- **Ratings ↑ (slightly):** better-reviewed listings can charge more.
- **Operator:** licensed and managed operators → higher tier.
- **Stay rules ↓:** long minimum stays (monthly rentals) → cheaper per night.

### Measure used

- **Permutation importance:** the drop in **validation macro F1** (the competition metric) when one feature's values are shuffled. A bigger drop means the model relies on it more.
- Model: `HistGradientBoostingClassifier` on an 80/20 stratified split, after removing exact duplicates. It reaches **macro F1 0.71**, against 0.11–0.25 for the dummy baselines.
- Supporting measures: **mutual information** (any relationship, categorical or numeric) and **Spearman** (monotonic relationship).
- `zone_te` is `zone` target-encoded on the `metro_zone` key (section 7), cross-fitted on the training split only.
- Code: [q8_importance.py](q8_importance.py) (ranking) and [q8_plots.py](q8_plots.py) (figures).

### Ten most informative features

| Rank | Feature | Drop in macro F1 | Mutual information | Spearman | Form of the relationship |
|---|---|---|---|---|---|
| 1 | `zone_te` (neighbourhood) | **0.140** | 0.225 | 0.58 | Increasing: pricier neighbourhoods → higher tier |
| 2 | `metro` | **0.131** | 0.153 | n/a | Categorical: tier-1 share ranges from 3.5% (MTR-02) to 75.4% (MTR-07) |
| 3 | `min_term_days` | **0.101** | 0.035 | −0.12 | **Interaction with metro:** monthly minimums are cheaper within every metro (Figure 6) |
| 4 | `max_seats` | 0.064 | 0.152 | 0.50 | Increasing, flattening from 8 seats (average tier 1.46 → 3.65) |
| 5 | `zones` (bedrooms) | 0.033 | 0.132 | 0.45 | Increasing, plateau from 4 bedrooms (2.22 → 3.66) |
| 6 | `dist_from_centre` | 0.024 | 0.024 | −0.04 | Decreasing **within** a metro: 2.71 (most central fifth) → 2.26 (outermost) |
| 7 | `space_class` | 0.017 | 0.080 | n/a | Categorical (property type) |
| 8 | `utility_rooms` (baths) | 0.015 | 0.067 | 0.31 | Step up from 1.5+ bathrooms |
| 9 | `facility_count` | 0.014 | 0.043 | 0.28 | Steady, roughly linear increase (2.07 → 3.15) |
| 10 | `days_since_last_review` | 0.009 | 0.017 | −0.05 | Weak: recently reviewed listings slightly pricier |

![Figure 4](figures/fig4_importance.png)

### Second measure: mutual information

**What it measures:** how much knowing a feature reduces uncertainty about the tier, in **nats**. It's 0 if the feature tells you nothing, and it captures any kind of relationship, not just straight lines. With 4 nearly balanced tiers, the total uncertainty is about **1.38 nats**, so a score of 0.26 removes about 19% of it.

**How it was computed:**
- `mutual_info_classif` on 35 features: 25 numeric, including `facility_count`, `days_since_last_review` and `dist_from_centre`, and 10 categorical.
- Categories were converted to integer codes and marked with `discrete_features`, so codes are compared only for equality.
- A fixed random sample of 60,000 rows (after removing duplicates), because the numeric estimator is slow on all 280,000.
- No model is involved: each feature is scored **on its own**.
- Code: [q8_mutual_info.py](q8_mutual_info.py).

| Rank | Feature | Type | Distinct values | Mutual information | Permutation rank |
|---|---|---|---|---|---|
| 1 | `zone` | categorical | 1,380 | **0.262** | 1 (as `zone_te`) |
| 2 | `geo_lon` | numeric | 949 | 0.193 | 13 |
| 3 | `geo_lat` | numeric | 632 | 0.187 | 25 |
| 4 | `max_seats` | numeric | 16 | 0.153 | 4 |
| 5 | `metro` | categorical | 16 | 0.153 | 2 |
| 6 | `zones` (bedrooms) | numeric | 39 | 0.136 | 5 |
| 7 | `space_class` | categorical | 131 | 0.099 | 7 |
| 8 | `workstations` (beds) | numeric | 45 | 0.095 | 30 |
| 9 | `operator_metro_whole` | numeric | 172 | 0.071 | 22 |
| 10 | `access_type` | categorical | 4 | 0.068 | 16 |

![Figure 7](figures/fig7_mutual_info.png)

**Comparison with permutation importance:**
- **Both agree on the core:** location (`zone`, `metro`) and size (`max_seats`, `zones`), plus `space_class`.
- **`geo_lat` and `geo_lon` score high here but low in the model.** Each metro sits in its own coordinate band (section 5), so the coordinates mostly repeat `metro`. On its own the information is real, but the model already has it from `metro` and `zone`.
- **`workstations` and `access_type` score well here but low in the model** for the same reason: `max_seats` and `zones` carry overlapping information.
- **`min_term_days` ranks only 16th here (0.045) but 3rd in the model.** Its effect only appears in combination with `metro` (Figure 6), and mutual information scores one feature at a time, so it can't see interactions.
- **`zone` is partly inflated** by its 1,380 values: mutual information favours columns with many distinct values.
- **Bottom of the list:** the yes/no flags (`operator_certified`, `operator_has_avatar`, `operator_id_verified`, `bookable`) score below 0.003, which confirms that they carry almost no information.

### Patterns and relationships

![Figure 5](figures/fig5_relationship_form.png)

![Figure 6](figures/fig6_min_term_by_metro.png)

- **Size is monotonic with diminishing returns.**
  - 1 seat: 64.3% tier 1, 2.3% tier 4.
  - 10+ seats: 3.2% tier 1, 76.8% tier 4.
  - Gains flatten after about 8 seats and 4 bedrooms.
- **Location works at two levels.** `metro` sets the price level, and `zone` refines it within the metro. Together they're the two strongest features.
- **Centrality only shows up within a metro.** The raw distance correlation is −0.04 overall, but comparing listings inside their own metro, the average tier falls steadily from the centre outwards.
- **`min_term_days` is an interaction, not a simple trend.**
  - Monthly-minimum (28+ days) listings are cheaper in **all 16 metros**, by 0.1 to 1.5 tiers.
  - The overall correlation is weak because monthly listings are most common in **expensive** metros (78.4% of MTR-08, 46.4% of MTR-01), which hides the effect. Only a model that combines metro and stay rules picks it up.
- **Access type matters strongly** (average tier: shared 1.24, private 1.82, whole unit 2.70, managed suite 2.85). It ranks low by permutation (0.007) only because seats, bedrooms and space class carry the same information.
- **Amenities rise steadily:** each extra 10 amenities adds about 0.1–0.3 tiers on average, with bigger steps above 30 amenities.
- **Weak or no signal:** review scores, review counts, operator age and the yes/no flags (all |Spearman| < 0.12, drop in F1 < 0.01).

### Answer

- **Most informative:** location (`zone`, `metro`), stay rules (`min_term_days`), and size (`max_seats`, `zones`, `utility_rooms`).
- **Forms:**
  - Size and amenities: **monotonic increasing**, flattening at the top.
  - Distance from centre: **decreasing**, within a metro.
  - Minimum stay: **interaction** with metro.
  - Metro and access type: **categorical** level shifts.
- **Expectations confirmed:** size ↑, location, access type, amenities ↑, centrality, monthly stays ↓.
- **Expectations not confirmed:** ratings and operator traits (licensed, certified, platform age) add almost nothing.
- **Caveat:** correlated features share importance. `workstations` and `access_type` rank low by permutation because `max_seats` and `zones` already carry their information, not because they're unrelated to price.

---

## 9. Relationships among features: correlation, redundancy and interactions

### Approach

| Pair type | Measure | What it shows |
|---|---|---|
| Numeric ↔ numeric | **Spearman correlation** (−1 to 1) | Features that rise and fall together |
| Numeric (multicollinearity) | **VIF** (variance inflation factor) = 1 / (1 − R²), from predicting each feature from the others | Whether a feature is a near-combination of several others. Above 5–10 is a concern for linear models. |
| Categorical ↔ categorical | **Cramér's V** (0 to 1) | Categories that nearly determine each other |
| Categorical → numeric | **Correlation ratio η** (0 to 1) | How much of a numeric column's variation is explained by a category |
| Interactions | Average tier for one feature, **split by another** | Whether one feature's effect depends on another |

Computed on the full training data after removing duplicates. Code for the figure: [q9_plots.py](q9_plots.py).

![Figure 8](figures/fig8_correlation_heatmap.png)

### Redundant groups (numeric)

40 pairs have |ρ| ≥ 0.70, forming **8 groups** (blocks along the diagonal in Figure 8):

| Group | Columns | Strongest link | Keep | Why |
|---|---|---|---|---|
| Minimum stay | `min_term_days`, `min_term_floor`, `min_term_ceiling`, `min_term_avg` | `min_term_days` = `min_term_floor` (ρ = 1.00) | `min_term_days` | Identical or near-identical copies |
| Maximum stay | `max_term_days`, `max_term_floor`, `max_term_ceiling`, `max_term_avg` | `max_term_days` = `max_term_ceiling` (1.00) | `max_term_days` | Same |
| Availability | `open_slots_a`–`e` | `b` ~ `c` (0.97) | `open_slots_a`, `open_slots_d` | Nested windows (30 ⊂ 60 ⊂ 90 days). VIF up to **20.8** for `open_slots_b` |
| Review activity | `review_count`, `_12m`, `_30d`, `_prev_yr`, `reviews_per_month`, `booked_load` | `review_count_12m` ~ `booked_load` (0.95) | `review_count`, `reviews_per_month` | **`booked_load` is derived from reviews:** it's 0 exactly when `review_count_12m` is 0, and typically about 6× its value. VIF 10 for `review_count_12m` |
| Review scores | 5 of the `score_*` columns | `score_overall` ~ `score_accuracy` (0.81) | `score_overall` (+ `score_access`) | Raters score everything similarly. VIF 6.6 for `score_overall` |
| Operator size | `operator_portfolio_size`, `operator_metro_units`, `operator_metro_whole` | portfolio ~ metro units (0.96) | `operator_portfolio_size`, `operator_metro_private` | The metro counts are part of the total portfolio |
| Property size | `max_seats`, `workstations`, `zones` | seats ~ beds (0.82) | All three | Related but **not** duplicates (VIF ≈ 3), and each adds information |
| Operator age | `operator_platform_age_years`, `operator_active_years` | 0.75 | `operator_platform_age_years` | Both measure tenure; neither is predictive |

`utility_rooms`, `facility_count` and `operator_metro_private` aren't strongly tied to any other feature, so each carries independent information (VIF 1.2–1.7).

### Categorical ↔ categorical

| Pair | Cramér's V | Relationship |
|---|---|---|
| `zone` ~ `metro` | **0.999** | **Nested:** 99.3% of zones belong to a single metro |
| `zone` ~ `borough` | 0.998 | Nested (where borough exists) |
| `access_type` ~ `space_class` | **0.888** | **Nested:** 99.5% of rows' space class maps to a single access type |
| `zone` ~ `compliance_status` | 0.657 | Licensing rules are local |
| `metro` ~ `compliance_status` | 0.603 | The licensed share ranges from 0% (MTR-07, 09, 10, 12) to 89% (MTR-02), so licensing is set by city rules |
| `metro` ~ `borough` | 0.577 | Boroughs exist only in 5 metros |
| Yes/no operator flags with each other | 0.71 → **≤ 0.10** | **Not redundant.** The apparent 0.71 came only from the 604 rows where all of them are missing together |

### Categorical → numeric

| Category → numeric | η | Relationship |
|---|---|---|
| `metro` → `geo_lat`, `geo_lon` | **1.000** | The coordinates fully encode the metro (each metro has its own shifted band) |
| `space_class` → `max_seats` | 0.509 | Property type largely sets capacity |
| `space_class` → `zones`, `workstations`, `utility_rooms`, `facility_count` | 0.32–0.40 | The same, for rooms and amenities |
| `metro` → `min_term_days` | 0.407 | Stay rules differ by city |
| `access_type` → `max_seats` | 0.360 | Whole units hold more guests |
| `operator_class` → `operator_metro_whole` | 0.354 | Managed operators run more whole units |
| `compliance_status` → `geo_lon` | 0.432 | An indirect effect of licensing varying by metro |

### Interactions (effect on the tier)

- **Minimum stay × metro:** monthly-minimum listings are cheaper in all 16 metros, but monthly listings are concentrated in expensive metros (Figure 6, section 8).
- **Bedrooms × metro:**
  - In cheap MTR-07, going from 1 to 4 bedrooms raises the average tier from 1.16 to 2.96 (**+1.8**).
  - In expensive MTR-09, it goes from 2.97 to 3.82 (**+0.85**), because listings there are already near tier 4.
  - So **the effect of size depends on the metro.**
- **Seats × access type: mostly additive, not an interaction.** At every seat count, whole units are about 0.3–0.6 tiers above private rooms (for example, 4 seats: 2.76 vs 2.33). The two lines run roughly parallel.

### Impact on the choice of model

- **Tree ensembles** (HistGradientBoosting, Random Forest, LightGBM): the **best fit**.
  - Predictions are robust to correlated features.
  - They learn interactions such as minimum stay × metro and size × metro automatically.
  - Nested categories (`zone` within `metro`) aren't a problem.
  - Downside: correlated features **split their importance** (section 8), so interpret importance by group.
- **Linear / logistic regression:** needs extra work.
  - Multicollinearity (VIF up to 20.8) makes coefficients unstable and hard to interpret, so drop the redundant columns and use L2 regularisation.
  - Interactions must be **added by hand** (for example `min_term × metro` terms).
  - Nested one-hot columns (`space_class` within `access_type`) are collinear.
- **KNN and other distance-based models:** redundant columns **count the same concept several times**. Five availability columns make availability 5× as influential in the distance. Drop the duplicates, or use PCA, and scale.
- **Naive Bayes:** assumes features are independent given the tier. That's clearly violated here (8 correlated groups), so it's a poor choice.
- **Neural networks (MLP):** can learn interactions, but need scaling and benefit from removing duplicates to train faster.
- **Feature reduction:** keeping one representative per group (the "Keep" column above) removes **20 columns**:
  - 6 extra stay columns (`min_term_floor`, `min_term_ceiling`, `min_term_avg`, `max_term_floor`, `max_term_ceiling`, `max_term_avg`)
  - 3 availability columns (`open_slots_b`, `open_slots_c`, `open_slots_e`)
  - 4 review-activity columns (`booked_load`, `review_count_12m`, `review_count_30d`, `review_count_prev_yr`)
  - 4 scores (`score_accuracy`, `score_condition`, `score_support`, `score_value`)
  - 3 operator columns (`operator_metro_units`, `operator_metro_whole`, `operator_active_years`)
  - Also replace `geo_lat`/`geo_lon` with `dist_from_centre`, since `metro` already explains them fully.
  - This matters most for linear and distance-based models. For tree models it's optional: confirm on validation macro F1, because a few of these (for example `open_slots_c`) still added a little in the permutation ranking.

---

## 10. Key insights and preprocessing plan

### Top 3 findings

1. **Location and size drive the price tier.**
   - `zone` and `metro` are the two most important features, followed by size (`max_seats` ρ = 0.50, `zones` 0.45).
   - The average tier rises from 1.46 for 1 seat to 3.65 for 10+ seats, and the tier-1 share ranges from 3.5% to 75.4% across metros.
   - **Next milestones:** target-encode `metro` + `zone`, add `dist_from_centre`, and keep all size features.
2. **The important effects are interactions and missing-value patterns, not simple trends.**
   - `min_term_days` correlates only −0.12 with the tier but ranks 3rd in the model, because monthly-minimum listings are cheaper **within every metro**.
   - Missing values are predictive too: missing `zones` → 41% tier 1, missing operator → 49% tier 4.
   - **Next milestones:** use tree ensembles that learn interactions, add a `monthly_min` flag, and keep a missing-value flag for each structured gap instead of only filling it.
3. **Many columns are duplicates, near-copies or disguised.**
   - 20 numeric columns are redundant (8 groups, ρ up to 1.00), and `booked_load` is derived from review counts.
   - The coordinates only encode the metro (η = 1.00), `operator_ref` isn't a reliable ID, and 1,116 rows are exact duplicates.
   - **Next milestones:** drop the 30 columns listed in [transform.md](transform.md), remove duplicates before any split, and replace raw coordinates and dates with derived features.

### Preprocessing plan by feature group

The full column-by-column plan is in [transform.md](transform.md), implemented in [final_pipeline.py](final_pipeline.py). In summary:

| Feature group | Plan |
|---|---|
| Identifiers, near-constant and redundant columns (30) | Drop (`space_id` kept only for the submission) |
| Location (`metro`, `zone`, coordinates) | One-hot `metro`. Target-encode `metro` + `zone`, cross-fitted. Replace coordinates with `dist_from_centre` |
| Property (`max_seats`, rooms, `space_class`, `access_type`) | Missing flags → grouped median impute → cap at the 99th percentile. One-hot `access_type`, rare-grouped one-hot `space_class` |
| Amenities (`facilities`) | Multi-hot of the amenity codes + `facility_count` |
| Stay rules (`min_term_days`, `max_term_days`) | Cap, `monthly_min` flag, bin `max_term_days` into policy groups |
| Availability (`open_slots_a`, `open_slots_d`) | Share of window free + `fully_available` flag |
| Reviews (counts, scores, dates) | Dates → elapsed time from 2024-07-31 + `has_reviews`. Missing review rate → 0. Median-impute scores |
| Operator (`operator_*`) | `operator_missing` flag, t/f → 1/0, median-impute portfolio size |
| All numeric (linear models or MLP only) | `log1p` for skewed counts, then `StandardScaler` |

Every fitted step is learned on the training split only.

### Feature-engineering ideas from the EDA

| Feature | Comes from | Why |
|---|---|---|
| `dist_from_centre` | Coordinates are shifted per metro (section 5) | Centrality lowers the tier steadily within a metro (2.71 → 2.26) |
| `metro_zone` target encoding | 10 zone codes are shared by two metros (section 5) | Keeps the strongest feature accurate |
| `monthly_min` | `min_term_days` × metro interaction (section 8) | Monthly listings are cheaper in all 16 metros |
| Missing-value flags (`zones_missing`, `operator_missing`, …) | Structured missingness (section 4) | The gaps themselves predict the tier |
| `facility_count` + amenity codes | `facilities` is a list of 144 codes (section 7) | Count ρ = 0.28; single codes shift the tier by up to about 0.9 |
| `has_reviews`, review recency from a fixed date | Review block missing together; reviews end July 2024 (sections 4, 7) | Separates "no reviews" from old reviews |
| **To try next:** seats per bedroom, amenities per seat, metro-level averages (for example the listing's seats relative to its metro's median) | Size × metro interaction (section 9) | Size matters more in cheap metros (+1.8 tiers) than expensive ones (+0.85) |

### Expected model performance

| Model family | Expectation | Why |
|---|---|---|
| **Gradient-boosted trees** (HistGradientBoosting, LightGBM, XGBoost) | **Best** | Learn interactions automatically, handle missing values, robust to correlated and skewed features. Validation macro F1 ≈ 0.71 in section 8 |
| **Random Forest** | Good, but behind boosting | Same strengths, but usually less accurate on large tabular data. Current Kaggle score: 0.676 |
| **Logistic regression** | Moderate | Needs scaling, redundancy removal and hand-made interaction terms. Useful as an interpretable check |
| **KNN** | Poor | Redundant columns count the same concept several times in the distance, and it's slow on 280,000 rows |
| **Naive Bayes** | Poor | Assumes independent features, clearly violated (8 correlated groups) |
| **Neural network (MLP)** | Uncertain | Can learn interactions, but needs careful scaling and tuning, and rarely beats boosting on tabular data |

**First results** ([final_pipeline.py](final_pipeline.py), 80/20 stratified validation, features fitted on the training split only):

| Model | Validation macro F1 | Training time |
|---|---|---|
| Random Forest (200 trees) | 0.715 | 1 min |
| HistGradientBoosting (default: lr 0.1, 300 iterations) | 0.719 | 4 min |
| **HistGradientBoosting (lr 0.05, 63 leaves, early stopping)** | **0.735** | 21 min |

Per-tier F1 for the best model: tier 1 **0.83**, tier 2 0.71, tier 3 **0.59**, tier 4 0.81. Tier 3 is the weakest, as expected for a middle tier, and tier 2 is over-predicted (34.1% of test predictions against 29.1% in train).

**Baselines to start from:**
1. **`DummyClassifier(strategy='most_frequent')`:** macro F1 **0.11**, the floor.
2. **`DummyClassifier(strategy='stratified')`:** macro F1 **0.25**, random guessing.
3. **`HistGradientBoostingClassifier` with default settings** on the transform.md features: the first real model. Every later change must beat its validation macro F1.

### Main risks and how to handle them

| Risk | Where it comes from | How to monitor or resolve it |
|---|---|---|
| **Target leakage** | Target encoding of `zone`, duplicates across splits, accidentally keeping `price_tier` as a feature | Cross-fitted `TargetEncoder` (`fit_transform` on train only), remove duplicates before splitting, check that the target isn't in the feature list |
| **Optimistic validation** | 46,852 near-duplicate listings from multi-unit operators | Compare a random split with `GroupKFold` grouped by operator + zone. A big gap means the random split is too optimistic. |
| **Validation vs leaderboard mismatch** | Different data or metric | Use **macro F1** locally, the competition metric. Track validation and Kaggle scores together for every submission. |
| **Submitting the wrong file** | The identical 0.67556 score before and after the changes | Compare each new `submission.csv` with the previous one before uploading, and check the row count (114,538), the `ID` header and that tiers are 1–4 |
| **Unseen categories in test** | 16 zones, 10 space classes and 33.6% of operator names appear only in test | `handle_unknown` settings, target-encoding fallback to the overall average, `operator_ref` dropped |
| **Label noise** | 43 groups of identical listings with different tiers | Small (119 rows). Keep the most common tier, or drop them, and check whether validation F1 changes |
| **Overfitting** | High-cardinality features, many amenity columns | Early stopping, regularisation (`l2_regularization`, `min_samples_leaf`), and compare training F1 with validation F1 |
| **Middle tiers hard to separate** | Tiers 2 and 3 overlap, while F1 treats all tiers equally | Check per-tier F1 with `classification_report`, and try adjusting class probability thresholds if tiers 2 and 3 lag behind |

---

## Appendix A: Statistics for all 41 numeric columns

Computed on the full training file (279,746 rows), excluding `space_id` and the target `price_tier`. Statistics other than "Missing %" ignore missing values. Columns are in file order.

| Column | Data type | Missing % | Median | Middle 50% (Q1–Q3) | 99th pct | Max | Skew | % zeros | % IQR outliers | Spearman with tier |
|---|---|---|---|---|---|---|---|---|---|---|
| `operator_platform_age_years` | float64 | 0.2 | 7 | 3–10 | 15 | 17 | −0.04 | 5.9 | 0.0 | 0.07 |
| `operator_platform_age_months` | float64 | 0.2 | 5 | 2–9 | 11 | 11 | 0.02 | 8.9 | 0.0 | −0.00 |
| `operator_active_years` | float64 | 0.2 | 4 | 2–8 | 14 | 15 | 0.52 | 11.4 | 0.0 | 0.06 |
| `operator_active_months` | float64 | 0.2 | 5 | 2–8 | 11 | 11 | 0.07 | 9.8 | 0.0 | −0.01 |
| `operator_portfolio_size` | float64 | 0.2 | 4 | 1–19 | 542 | 5,978 | 16.08 | 0.1 | 14.3 | −0.03 |
| `geo_lat` | float64 | 0.0 | 94.62 | 68.04–100.94 | 111.63 | 111.77 | −1.23 | 0.0 | 18.3 | 0.35 |
| `geo_lon` | float64 | 0.0 | −31.13 | −76.56 to −21.27 | 86.97 | 87.05 | 0.56 | 0.0 | 10.4 | −0.01 |
| `max_seats` | int64 | 0.0 | 3 | 2–4 | 12 | 16 | 1.96 | 0.0 | 6.5 | 0.50 |
| `utility_rooms` | float64 | 10.7 | 1 | 1–1.50 | 4.50 | 50 | 7.38 | 0.0 | 7.4 | 0.31 |
| `zones` | float64 | 17.3 | 1 | 1–2 | 5 | 50 | 6.68 | 0.0 | 5.2 | 0.45 |
| `workstations` | float64 | 6.7 | 2 | 1–3 | 8 | 60 | 5.58 | 0.0 | 2.1 | 0.43 |
| `min_term_days` | float64 | 0.0 | 2 | 1–4 | 100 | 365 | 6.44 | 0.0 | 19.0 | −0.13 |
| `max_term_days` | float64 | 0.0 | 365 | 300–1,125 | 1,125 | 577,341,108 | 118.31 | 0.0 | 0.0 | −0.02 |
| `min_term_floor` | float64 | 0.0 | 2 | 1–4 | 100 | 365 | 6.44 | 0.0 | 19.0 | −0.13 |
| `min_term_ceiling` | float64 | 0.0 | 3 | 2–7 | 100 | 1,125 | 12.88 | 0.0 | 20.6 | −0.04 |
| `max_term_floor` | float64 | 0.0 | 365 | 120–1,125 | 1,125 | 577,341,108 | 200.19 | 0.0 | 0.0 | −0.06 |
| `max_term_ceiling` | float64 | 0.0 | 365 | 300–1,125 | 1,125 | 577,341,108 | 118.31 | 0.0 | 0.0 | −0.02 |
| `min_term_avg` | float64 | 0.0 | 2.20 | 1.20–5 | 100 | 940.70 | 8.31 | 0.0 | 20.4 | −0.04 |
| `max_term_avg` | float64 | 0.0 | 365 | 182.60–1,125 | 1,125 | 2,355,760,148 | 166.05 | 0.0 | 0.0 | −0.04 |
| `open_slots_a` | int64 | 0.0 | 14 | 5–27 | 30 | 30 | 0.05 | 13.7 | 0.0 | −0.14 |
| `open_slots_b` | int64 | 0.0 | 37 | 18–55 | 60 | 60 | −0.30 | 7.2 | 0.0 | −0.16 |
| `open_slots_c` | int64 | 0.0 | 62 | 35–84 | 90 | 90 | −0.51 | 4.6 | 0.0 | −0.16 |
| `open_slots_d` | int64 | 0.0 | 257 | 138–337 | 365 | 365 | −0.43 | 0.0 | 0.0 | −0.08 |
| `review_count` | int64 | 0.0 | 11 | 1–48 | 406 | 4,222 | 5.36 | 19.4 | 10.2 | 0.06 |
| `review_count_12m` | int64 | 0.0 | 3 | 0–16 | 74 | 1,568 | 10.38 | 31.1 | 7.0 | 0.06 |
| `review_count_30d` | int64 | 0.0 | 0 | 0–1 | 7 | 121 | 8.60 | 61.5 | 13.9 | 0.09 |
| `open_slots_e` | int64 | 0.0 | 146 | 87–179 | 199 | 201 | −0.70 | 2.1 | 0.0 | −0.09 |
| `review_count_prev_yr` | int64 | 0.0 | 2 | 0–13 | 73 | 1,303 | 8.22 | 41.2 | 9.9 | 0.06 |
| `booked_load` | int64 | 0.0 | 36 | 0–126 | 255 | 255 | 0.97 | 31.1 | 0.0 | 0.04 |
| `score_overall` | float64 | 19.4 | 9.70 | 9.34–9.96 | 10 | 10 | −4.58 | 0.0 | 6.7 | 0.05 |
| `score_accuracy` | float64 | 19.4 | 9.76 | 9.42–10 | 10 | 10 | −4.95 | 0.0 | 6.5 | 0.04 |
| `score_condition` | float64 | 19.4 | 9.66 | 9.28–9.96 | 10 | 10 | −4.28 | 0.0 | 6.5 | 0.06 |
| `score_onboarding` | float64 | 19.4 | 9.84 | 9.60–10 | 10 | 10 | −5.87 | 0.0 | 7.2 | −0.00 |
| `score_support` | float64 | 19.4 | 9.88 | 9.62–10 | 10 | 10 | −5.91 | 0.0 | 8.5 | 0.02 |
| `score_access` | float64 | 19.4 | 9.76 | 9.42–10 | 10 | 10 | −5.03 | 0.0 | 5.6 | 0.11 |
| `score_value` | float64 | 19.4 | 9.52 | 9.12–9.80 | 10 | 10 | −4.04 | 0.0 | 7.3 | −0.03 |
| `operator_metro_units` | int64 | 0.0 | 3 | 1–15 | 331 | 754 | 5.33 | 0.0 | 14.4 | −0.04 |
| `operator_metro_whole` | int64 | 0.0 | 2 | 1–10 | 288 | 754 | 6.02 | 17.1 | 16.1 | 0.17 |
| `operator_metro_private` | int64 | 0.0 | 0 | 0–1 | 97 | 233 | 8.80 | 67.4 | 17.8 | −0.31 |
| `operator_metro_shared` | int64 | 0.0 | 0 | 0–0 | 2 | 62 | 23.25 | 98.2 | 1.8 | −0.12 |
| `reviews_per_month` | float64 | 19.4 | 1 | 0.34–2.19 | 7.07 | 150.18 | 9.88 | 0.0 | 3.9 | 0.07 |
