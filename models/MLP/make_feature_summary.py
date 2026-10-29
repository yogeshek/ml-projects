# Builds feature_summary.md: one table with statistics (from the data) and the preprocessing decision per column.
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False)
REF_DATE = pd.Timestamp('2024-07-31')

# (group, definition, action, method, reason)
META = {
    'space_id': ('Identifier', 'Row ID within the file (0 to N−1)', 'Drop', 'Keep only for the submission file', 'No information'),
    'operator_ref': ('Operator', 'Operator (host) name', 'Drop', '—', 'Not a unique ID (8,240 names map to several operators); 33.6% of test rows have unseen names'),
    'operator_platform_age_years': ('Operator', 'Years the operator has been on the platform', 'Scale', 'Median impute → StandardScaler', 'Clean and roughly flat; no transform needed'),
    'operator_platform_age_months': ('Operator', 'Extra months on the platform beyond full years (0–11)', 'Drop', '—', 'Almost no signal (MI 0.002)'),
    'operator_active_years': ('Operator', 'Years the operator has been active', 'Drop', '—', 'Redundant with platform age (ρ = 0.75)'),
    'operator_active_months': ('Operator', 'Extra months active beyond full years (0–11)', 'Drop', '—', 'Low signal and redundant'),
    'operator_class': ('Operator', 'Operator type: independent, managed or unverified', 'Encode', 'One-hot (3 columns)', 'Few unordered values; managed operators lean towards tier 4'),
    'operator_certified': ('Operator', 'Operator is certified (t/f)', 'Encode', 'Map t/f → 1/0, missing → 0, plus operator_missing flag', 'Already yes/no; the 604 missing operators are 49% tier 4'),
    'operator_portfolio_size': ('Operator', "Total number of the operator's listings", 'Log + scale', 'Median impute → log1p → StandardScaler', 'Heavy right skew (16.2 → 1.15 after log)'),
    'operator_has_avatar': ('Operator', 'Operator has a profile picture (t/f)', 'Drop', '—', '95.8% one value, Cramér\'s V 0.03'),
    'operator_id_verified': ('Operator', "Operator's identity is verified (t/f)", 'Drop', '—', '98.6% one value, Cramér\'s V 0.03'),
    'zone': ('Location', 'Neighbourhood code', 'Encode', 'Target encoding on metro + zone key (cross-fitted, smoothed)', 'Strongest feature; too many values for one-hot; 10 codes shared across metros'),
    'borough': ('Location', 'Borough code (only in 5 of 16 metros)', 'Drop', '—', '76.7% missing; covered by metro and zone'),
    'geo_lat': ('Location', 'Latitude, shifted per metro for anonymisation', 'Convert', 'Used for dist_from_centre, then dropped', 'Only encodes the metro (η = 1.0); 60.9% of values are above 90'),
    'geo_lon': ('Location', 'Longitude, shifted per metro for anonymisation', 'Convert', 'Used for dist_from_centre, then dropped', 'Same as geo_lat'),
    'space_class': ('Property', 'Property type, e.g. "Flex Studio" (131 values)', 'Encode', 'Group values < 1% into "infrequent" → one-hot (11 columns)', '10 types cover 92.2% of rows; rare types too thin to learn'),
    'access_type': ('Property', 'What the guest gets: whole_unit, private_zone, managed_suite, shared_zone', 'Encode', 'One-hot (4 columns)', 'Strong even in rare values: shared rooms are 84.9% tier 1'),
    'max_seats': ('Property', 'Maximum number of guests', 'Cap + scale', 'Cap at train 99th percentile (12) → StandardScaler', 'Strongest size signal (ρ = 0.50); cap removes rare extremes'),
    'utility_rooms': ('Property', 'Likely number of bathrooms (half values allowed)', 'Cap + scale', 'Missing flag + median impute → cap 4.5 → StandardScaler', '10.7% missing and predictive; extremes up to 50'),
    'zones': ('Property', 'Likely number of bedrooms', 'Cap + scale', 'Missing flag + median impute → cap 5 → StandardScaler', '17.3% missing: 41% tier 1 when missing; extremes up to 50'),
    'workstations': ('Property', 'Likely number of beds', 'Cap + scale', 'Missing flag + median impute → cap 8 → StandardScaler', '6.7% missing; extremes up to 60'),
    'facilities': ('Amenities', 'JSON list of amenity codes, e.g. ["FCL-087", …]', 'Convert', 'Multi-hot of codes in ≥ 1% of listings (125 columns) + facility_count', 'A list, not a category; single codes shift the tier by up to ~0.9'),
    'snapshot_start_date': ('Snapshot', 'Date the snapshot window started', 'Convert', 'snapshot_month, then drop raw', 'Raw dates are meaningless to a model'),
    'snapshot_end_date': ('Snapshot', 'Date the snapshot window ended', 'Convert', 'snapshot_length_days (end − start), then drop raw', 'Keeps any information in the window length'),
    'min_term_days': ('Stay rules', 'Minimum stay length in days', 'Log + scale', 'Cap 365 → monthly_min flag (≥ 28) → log1p → StandardScaler', '3rd most important feature; monthly minimums are cheaper in every metro'),
    'max_term_days': ('Stay rules', 'Maximum stay length in days (1,125 = no limit)', 'Cap + scale', 'Cap at 1,125 → StandardScaler (or bin into policy groups → one-hot)', 'Values above 1,125 are placeholders (up to 577 million)'),
    'min_term_floor': ('Stay rules', 'Lowest minimum stay over the snapshot', 'Drop', '—', 'Identical to min_term_days (ρ = 1.00)'),
    'min_term_ceiling': ('Stay rules', 'Highest minimum stay over the snapshot', 'Drop', '—', 'Redundant (ρ = 0.76)'),
    'max_term_floor': ('Stay rules', 'Lowest maximum stay over the snapshot', 'Drop', '—', 'Redundant (ρ = 0.89)'),
    'max_term_ceiling': ('Stay rules', 'Highest maximum stay over the snapshot', 'Drop', '—', 'Identical to max_term_days (ρ = 1.00)'),
    'min_term_avg': ('Stay rules', 'Average minimum stay over the snapshot', 'Drop', '—', 'Redundant (ρ = 0.85)'),
    'max_term_avg': ('Stay rules', 'Average maximum stay over the snapshot', 'Drop', '—', 'Redundant (ρ = 0.97)'),
    'bookable': ('Availability', 'Listing is open for booking (t/f)', 'Drop', '—', '99.3% one value, Cramér\'s V 0.02'),
    'open_slots_a': ('Availability', 'Days available in the next 30 days', 'Scale', 'Divide by 30 + fully_available flag → StandardScaler', 'Bounded, no outliers; share puts windows on one scale'),
    'open_slots_b': ('Availability', 'Days available in the next 60 days', 'Drop', '—', 'Redundant with open_slots_c (ρ = 0.97), VIF 20.8'),
    'open_slots_c': ('Availability', 'Days available in the next 90 days', 'Drop', '—', 'Redundant with open_slots_a/b (ρ ≥ 0.88)'),
    'open_slots_d': ('Availability', 'Days available in the next 365 days', 'Scale', 'Divide by 365 → StandardScaler', 'Least redundant availability column'),
    'review_count': ('Reviews', 'Total number of reviews', 'Log + scale', 'log1p → StandardScaler', 'Skew 5.4 → 0.1 after log; 0 = no reviews'),
    'review_count_12m': ('Reviews', 'Reviews in the last 12 months', 'Drop', '—', 'Redundant with review_count (ρ = 0.81), VIF 10'),
    'review_count_30d': ('Reviews', 'Reviews in the last 30 days', 'Drop', '—', 'Redundant; 61.5% zeros'),
    'open_slots_e': ('Availability', 'Another availability measure (meaning unclear)', 'Drop', '—', 'Redundant (ρ ≈ 0.81 with open_slots_c/d)'),
    'review_count_prev_yr': ('Reviews', 'Reviews in the previous year', 'Drop', '—', 'Redundant (ρ = 0.83)'),
    'booked_load': ('Availability', 'Likely a bookings/occupancy measure (capped at 255)', 'Drop', '—', 'Derived from review counts (0 exactly when review_count_12m = 0)'),
    'first_review_date': ('Reviews', 'Date of the first review', 'Convert', 'years_since_first_review (from 2024-07-31) + has_reviews flag', 'Measures how established a listing is'),
    'last_review_date': ('Reviews', 'Date of the most recent review', 'Convert', 'days_since_last_review (from 2024-07-31)', 'Measures recent activity; fixed date because reviews end July 2024'),
    'score_overall': ('Reviews', 'Overall rating (0–10)', 'Scale', 'Median impute (has_reviews flag marks gaps) → StandardScaler', 'Represents the score group; bounded, so no transform'),
    'score_accuracy': ('Reviews', 'Rating for description accuracy (0–10)', 'Drop', '—', 'Redundant with score_overall (ρ = 0.81)'),
    'score_condition': ('Reviews', 'Rating for condition/cleanliness (0–10)', 'Drop', '—', 'Redundant (ρ = 0.73)'),
    'score_onboarding': ('Reviews', 'Rating for check-in (0–10)', 'Drop', '—', 'No signal (ρ = 0.00)'),
    'score_support': ('Reviews', 'Rating for communication (0–10)', 'Drop', '—', 'Redundant (ρ = 0.71)'),
    'score_access': ('Reviews', 'Rating for location/access (0–10)', 'Scale', 'Median impute → StandardScaler', 'The one score with some signal (ρ = 0.11)'),
    'score_value': ('Reviews', 'Rating for value for money (0–10)', 'Drop', '—', 'Redundant (ρ = 0.78)'),
    'compliance_status': ('Compliance', 'Licence status: licensed, unlicensed, exempt, in_review', 'Encode', 'One-hot (4 columns)', 'Unordered; licensed listings are pricier (8% vs 35% tier 1)'),
    'operator_metro_units': ('Operator', "Operator's total listings in this metro", 'Drop', '—', 'Redundant with operator_portfolio_size (ρ = 0.96)'),
    'operator_metro_whole': ('Operator', "Operator's whole-unit listings in this metro", 'Drop', '—', 'Redundant (ρ ≈ 0.72)'),
    'operator_metro_private': ('Operator', "Operator's private-room listings in this metro", 'Log + scale', 'log1p → StandardScaler', 'Independent negative signal (ρ = −0.31); skew 8.9'),
    'operator_metro_shared': ('Operator', "Operator's shared-room listings in this metro", 'Drop', '—', '98.2% zeros'),
    'reviews_per_month': ('Reviews', 'Average reviews per month', 'Log + scale', 'Missing → 0 → log1p → StandardScaler', 'Missing means no reviews; skew 9.9 → 0.6'),
    'metro': ('Location', 'Metro area (city) code', 'Encode', 'One-hot (16 columns)', '2nd most important; each metro has its own price level'),
    'price_tier': ('Target', 'Price tier 1 (cheapest) to 4 (most expensive)', 'Target', 'No transform', 'Labels to predict; balanced (largest/smallest 1.34)'),
}

# Engineered features (built during preprocessing)
first = pd.to_datetime(train['first_review_date'])
last = pd.to_datetime(train['last_review_date'])
start = pd.to_datetime(train['snapshot_start_date'])
end = pd.to_datetime(train['snapshot_end_date'])
centres = train.groupby('metro')[['geo_lat', 'geo_lon']].transform('median')
derived = pd.DataFrame({
    'dist_from_centre': np.sqrt((train['geo_lat'] - centres['geo_lat']) ** 2 + (train['geo_lon'] - centres['geo_lon']) ** 2),
    'zone_te': np.nan,
    'facility_count': train['facilities'].fillna('[]').str.count(r'FCL-\d+'),
    'monthly_min': (train['min_term_days'] >= 28).astype(float).where(train['min_term_days'].notna()),
    'fully_available': (train['open_slots_a'] == 30).astype(int),
    'has_reviews': first.notna().astype(int),
    'years_since_first_review': (REF_DATE - first).dt.days / 365.25,
    'days_since_last_review': (REF_DATE - last).dt.days,
    'snapshot_month': start.dt.month,
    'snapshot_length_days': (end - start).dt.days,
    'operator_missing': train['operator_certified'].isna().astype(int),
    'zones_missing': train['zones'].isna().astype(int),
    'utility_rooms_missing': train['utility_rooms'].isna().astype(int),
    'workstations_missing': train['workstations'].isna().astype(int),
})
DERIVED_META = {
    'dist_from_centre': ('Location (new)', 'Distance from the metro centre (median position, learned on train)', 'Scale', 'StandardScaler', 'Centrality: mean tier 2.71 (central) → 2.26 (outer); permutation rank 6'),
    'zone_te': ('Location (new)', 'Average tier of the listing\'s metro + zone (target encoded)', 'Keep', 'Not scaled (already on the 1–4 tier scale)', 'Strongest single feature (permutation rank 1)'),
    'facility_count': ('Amenities (new)', 'Number of amenity codes in facilities', 'Scale', 'StandardScaler', 'Median rises from 25 (tier 1) to 36 (tier 4); ρ = 0.28'),
    'monthly_min': ('Stay rules (new)', '1 if minimum stay is 28+ days', 'Keep', 'Flag (0/1), not scaled', 'Monthly-minimum listings are cheaper in all 16 metros'),
    'fully_available': ('Availability (new)', '1 if free on all of the next 30 days', 'Keep', 'Flag (0/1), not scaled', 'Separates fully free (possibly inactive) listings'),
    'has_reviews': ('Reviews (new)', '1 if the listing has any review', 'Keep', 'Flag (0/1), not scaled', 'Marks the 19% with no reviews (more tier 1)'),
    'years_since_first_review': ('Reviews (new)', 'Years from first review to 2024-07-31', 'Scale', 'Median impute → StandardScaler', 'How established the listing is'),
    'days_since_last_review': ('Reviews (new)', 'Days from last review to 2024-07-31', 'Scale', 'Median impute → StandardScaler', 'How recently the listing was active'),
    'snapshot_month': ('Snapshot (new)', 'Month the snapshot started', 'Scale', 'StandardScaler (one-hot or sin/cos for linear models)', 'Possible seasonality; weak signal (ρ = 0.03)'),
    'snapshot_length_days': ('Snapshot (new)', 'Length of the snapshot window in days', 'Scale', 'StandardScaler', 'Keeps window-length information'),
    'operator_missing': ('Operator (new)', '1 if the operator profile is missing', 'Keep', 'Flag (0/1), not scaled', '49.3% tier 4 and 0.7% tier 1 when missing'),
    'zones_missing': ('Property (new)', '1 if zones was missing', 'Keep', 'Flag (0/1), not scaled', '41% tier 1 when missing vs 20% otherwise'),
    'utility_rooms_missing': ('Property (new)', '1 if utility_rooms was missing', 'Keep', 'Flag (0/1), not scaled', '35% tier 1 when missing vs 23% otherwise'),
    'workstations_missing': ('Property (new)', '1 if workstations was missing', 'Keep', 'Flag (0/1), not scaled', '43% tier 1 when missing vs 23% otherwise'),
}


def fmt(v):
    if pd.isna(v):
        return '—'
    if abs(v) >= 1000:
        return f'{v:,.0f}'
    return f'{v:g}' if float(v).is_integer() else f'{v:.2f}'


def stats(s):
    s_num = pd.to_numeric(s, errors='coerce') if s.dtype != object else None
    missing = f'{s.isna().mean() * 100:.1f}'
    distinct = f'{s.nunique():,}'
    if s_num is None or s_num.notna().sum() == 0:
        return missing, distinct, '—', '—', '—'
    x = s_num.dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    out = ((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).mean() * 100
    return missing, distinct, fmt(x.min()), fmt(x.max()), f'{out:.1f}'


header = ('| # | Column | Data type | Group | Definition | Missing % | Distinct | Min | Max | IQR outliers % '
          '| Action | Method (scaling / encoding) | Reason |\n|' + '---|' * 13)
rows = []
for i, col in enumerate(train.columns, 1):
    g, d, a, m, r = META[col]
    miss, dist, mn, mx, out = stats(train[col])
    rows.append(f'| {i} | `{col}` | {train[col].dtype} | {g} | {d} | {miss} | {dist} | {mn} | {mx} | {out} | **{a}** | {m} | {r} |')

new_rows = []
for j, col in enumerate(DERIVED_META, len(train.columns) + 1):
    g, d, a, m, r = DERIVED_META[col]
    if col == 'zone_te':
        miss, dist, mn, mx, out = '0.0', '≈1,380', '≈1', '≈4', '—'
    else:
        miss, dist, mn, mx, out = stats(derived[col])
    new_rows.append(f'| {j} | `{col}` | {derived[col].dtype if col != "zone_te" else "float64"} | {g} | {d} | {miss} | {dist} | {mn} | {mx} | {out} | **{a}** | {m} | {r} |')

action_counts = pd.Series([META[c][2] for c in train.columns]).value_counts()

GROUPED = """## Columns grouped by action, with the preprocessing steps in order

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

"""

md = f"""<style>
table {{ border-collapse: collapse; font-size: 12px; }}
th, td {{ border: 1px solid #888; padding: 3px 6px; vertical-align: top; }}
th {{ background-color: rgba(128, 128, 128, 0.15); }}
</style>

# Feature summary

One row per column: what it is, its statistics, and the preprocessing decision with the reason.

- **Statistics** are computed on `train.csv` ({len(train):,} rows). Min, max and IQR outliers ignore missing values and apply to numeric columns only. IQR outliers = values outside Q1 − 1.5×IQR … Q3 + 1.5×IQR.
- **Actions:** **Drop** = remove · **Scale** = impute if needed, then `StandardScaler` · **Log + scale** = `log1p`, then `StandardScaler` · **Cap + scale** = cap at a limit learned on train, then `StandardScaler` · **Encode** = convert a category to numbers · **Convert** = replace with new features · **Keep** = new 0/1 flag or already-scaled feature · **Target** = the label.
- **Scaling only matters for linear models, KNN and neural networks.** For tree models, skip the scaling and keep the other steps.
- Every learned step (medians, caps, centres, encoders, scalers) is **fitted on the training split only**.
- Details: [transform.md](transform.md) · Analysis: [MileStone1.md](MileStone1.md), [Milestone2.md](Milestone2.md).

## Summary of actions (original columns)

| Action | Columns |
|---|---|
""" + '\n'.join(f'| {a} | {n} |' for a, n in action_counts.items()) + f"""
| **Total** | **{len(train.columns)}** |

""" + GROUPED + f"""## Original columns

{header}
""" + '\n'.join(rows) + f"""

## Engineered features (created during preprocessing)

{header}
""" + '\n'.join(new_rows) + '\n'

out_path = os.path.join(BASE_DIR, 'feature_summary.md')
open(out_path, 'w', encoding='utf-8').write(md)
print('Wrote', out_path, '|', len(rows), 'original +', len(new_rows), 'engineered rows')
print(action_counts.to_dict())
