<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

### Ctrl+Shift+V, or Ctrl+K V for preview

# MLP Project Milestone 2: Data Preprocessing

All numbers come from [milestone2.py](milestone2.py), run on the competition data. Each question's code is the matching `# ===== Qn =====` block of that file. Figures are in [figures/](figures/) and are listed at the end of this document.

**Shared setup** (used by every question):

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)

train_df = pd.read_csv('/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset/train.csv')
test_df = pd.read_csv('/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset/test.csv')
TARGET = 'price_tier'
```

---

## Q1. Understanding data preprocessing

**Your answer**

**Role of preprocessing:** data preprocessing turns raw data into a clean, numeric and consistent table that a model can learn from. This dataset needs it because:
- **Models only accept numbers.** 17 of the 60 columns are text: categories, `'t'`/`'f'` flags, dates and a JSON list of amenities.
- **Values are missing.** 677,828 cells are missing in the training split, and 87.2% of rows have at least one gap.
- **Some values are wrong or misleading:** 1,116 duplicate rows, placeholder stay limits of up to 577 million days, and coordinates shifted per metro.
- **Scales differ hugely,** from 0–10 (scores) to 0–5,978 (portfolio size), which matters for linear, distance-based and neural models.
- **Many columns repeat each other** (8 groups with Spearman ρ up to 1.00, from Milestone 1).

**Preprocessing steps from the EDA, grouped by column:**

| Group | Columns | Preprocessing |
|---|---|---|
| Drop | 30 (ID, unreliable `operator_ref`, near-constant flags, redundant copies, 76.7%-missing `borough`) | Remove |
| Convert to new features | 7 (4 dates, `geo_lat`, `geo_lon`, `facilities`) | Elapsed time, distance from metro centre, amenity flags + count |
| Encode categories | 7 (`metro`, `access_type`, `compliance_status`, `operator_class`, `space_class`, `zone`, `operator_certified`) | One-hot, rare-grouped one-hot, target encoding, t/f → 1/0 |
| Impute + cap + scale | 6 (`max_seats`, `zones`, `workstations`, `utility_rooms`, `min_term_days`, `max_term_days`) | Median + missing flag, cap outliers, StandardScaler |
| Impute + log + scale | 4 skewed counts (`operator_portfolio_size`, `operator_metro_private`, `review_count`, `reviews_per_month`) | Median / 0, `log1p`, StandardScaler |
| Impute + scale | 5 (`operator_platform_age_years`, `score_overall`, `score_access`, `open_slots_a`, `open_slots_d`) | Median, StandardScaler |
| Target | `price_tier` | No change |

**Your code**

```python
column_groups = {
    'Drop (ID / unreliable / near-constant / redundant / mostly missing)': [
        'space_id', 'operator_ref', 'operator_platform_age_months', 'operator_active_months',
        'operator_has_avatar', 'operator_id_verified', 'bookable', 'score_onboarding', 'operator_metro_shared',
        'borough', 'operator_active_years', 'min_term_floor', 'min_term_ceiling', 'min_term_avg',
        'max_term_floor', 'max_term_ceiling', 'max_term_avg', 'open_slots_b', 'open_slots_c', 'open_slots_e',
        'review_count_12m', 'review_count_30d', 'review_count_prev_yr', 'booked_load', 'score_accuracy',
        'score_condition', 'score_support', 'score_value', 'operator_metro_units', 'operator_metro_whole'],
    'Convert to new features (dates, coordinates, list)': [
        'snapshot_start_date', 'snapshot_end_date', 'first_review_date', 'last_review_date',
        'geo_lat', 'geo_lon', 'facilities'],
    'Encode categories': ['metro', 'access_type', 'compliance_status', 'operator_class', 'space_class',
                          'zone', 'operator_certified'],
    'Impute + cap outliers + scale': ['max_seats', 'zones', 'workstations', 'utility_rooms',
                                      'min_term_days', 'max_term_days'],
    'Impute + log + scale (skewed counts)': ['operator_portfolio_size', 'operator_metro_private',
                                            'review_count', 'reviews_per_month'],
    'Impute + scale': ['operator_platform_age_years', 'score_overall', 'score_access',
                       'open_slots_a', 'open_slots_d'],
    'Target': ['price_tier'],
}
for group, cols in column_groups.items():
    print(f'{len(cols):2d}  {group}')
print('Total:', sum(len(c) for c in column_groups.values()), 'of', train_df.shape[1], 'columns')   # 60 of 60
```

---

## Q2. Duplicates, invalid and inconsistent values

**Your answer**

| Issue | Evidence | Action | Reasoning |
|---|---|---|---|
| **Exact duplicate rows** | 1,116 extra copies (279,746 → 278,630 rows) | **Remove from train**, before any split | They add no information, and copies landing in both training and validation would inflate the score |
| **Same features, different tier** | 43 groups (≈119 rows) | **Keep** | There's no way to tell which label is correct, and 0.04% of rows won't change the model |
| **Placeholder stay limits** | 62 rows with `max_term_days` > 1,125, up to 577,341,108 | **Cap at 1,125** | 1,125 is the platform's "no limit" default, so larger values are placeholders, not real limits |
| **Impossible latitudes** | 60.9% of rows have `geo_lat` > 90 | **Keep and convert** to distance from the metro centre (Q7) | Coordinates are shifted per metro for anonymisation, so positions are valid only within a metro |
| **Zone codes reused across metros** | 10 codes appear in two metros | **Combine `metro` + `zone`** into one key before encoding | Stops two different places sharing one encoding |
| **Operator name isn't a unique ID** | 8,240 names map to more than one platform age | **Drop `operator_ref`** | Different operators share a name, so it can't identify an operator |

**Handling the same issues in test data:**
- **Test rows are never removed,** because every test listing needs a prediction.
- The same **cap**, **combined key** and **distance conversion** are applied to test through the pipeline (Q9), using values learned from training data.

**Your code**

```python
features_only = train_df.drop(columns=['space_id', TARGET])
exact_dups = train_df.drop(columns='space_id').duplicated()
print('Exact duplicate rows (extra copies):', exact_dups.sum())                       # 1116

conflict = train_df[features_only.duplicated(keep=False)].groupby(
    list(features_only.columns), dropna=False)[TARGET].nunique()
print('Groups with identical features but different tiers:', (conflict > 1).sum())   # 43

print('max_term_days > 1125:', (train_df['max_term_days'] > 1125).sum(),
      '| max value:', train_df['max_term_days'].max())                               # 62 | 577341108
print('geo_lat outside [-90, 90] %:', (train_df['geo_lat'].abs() > 90).mean() * 100)  # 60.9
print('Zone codes in more than one metro:', (train_df.groupby('zone')['metro'].nunique() > 1).sum())   # 10
print('operator_ref names with more than one platform age:',
      (train_df.groupby('operator_ref')['operator_platform_age_years'].nunique() > 1).sum())       # 8240

# Remove exact duplicates from TRAIN only (never drop test rows)
train_clean = train_df.loc[~exact_dups].reset_index(drop=True)
print(len(train_df), '->', len(train_clean))                                          # 279746 -> 278630
```

The cap, the combined `metro_zone` key and the distance conversion are applied inside the pipeline (Q9).

---

## Q3. Missing values

**Your answer**

**Where data is missing** (after removing duplicates): `borough` 76.7%; the 10 review columns 19.1%, all on the same rows; `zones` 17.3%; `utility_rooms` 10.7%; `workstations` 6.7%; 9 operator columns 0.2%; the stay-limit columns 0.01%. Test has almost the same rates.

**The missingness is predictive, not random:**
- Missing `zones` → 41.0% tier 1, against 20.1% when present.
- Missing operator profile → 49.3% tier 4 and only 0.7% tier 1.

**Methods considered** (tested on `zones`, see Figure Q3.1):

| Method | Mean | Std | 1-bedroom share | Verdict |
|---|---|---|---|---|
| Original (non-missing) | 1.66 | 1.10 | 58.5% | Reference |
| Drop rows | n/a | n/a | n/a | ❌ Would remove 87.2% of rows |
| Mean (1.66) | 1.66 | 1.00 | 48.4% | ❌ Creates a fake 1.66-bedroom value and distorts the shape |
| **Median (1)** | 1.55 | 1.03 | 65.7% | ✅ Keeps a real value and the shape |
| Median by access_type + seats | 1.56 | 1.03 | 64.7% | Almost identical to the plain median, but more complex |

**Chosen method for each group:**

| Columns | Method | Reason |
|---|---|---|
| `zones`, `workstations`, `utility_rooms` | Median **+ missing-indicator column** | Median keeps whole, realistic values. The indicator keeps the strong signal in the missingness. |
| Review scores, operator numbers, stay limits | Median | Missing on a small or well-defined set of rows, which are already marked by flags |
| `reviews_per_month` | **0** | Missing exactly when a listing has no reviews, so 0 is the true value |
| Review dates | Converted to elapsed time (Q7), then median, plus a **`has_reviews` flag** | Separates "no reviews" from "old reviews" |
| `operator_certified` | 0, plus an **`operator_missing` flag** | The flag keeps the tier-4 signal of the 604 missing operators |
| `borough` | Dropped | 76.7% missing, and covered by `metro` and `zone` |

**Effect on the distribution:** median imputation lowers the mean of `zones` slightly (1.66 → 1.55) and raises the 1-bedroom share (58.5% → 65.7%), because all missing rows get 1 bedroom. The overall shape is kept (Figure Q3.1), and the indicator column lets the model tell imputed rows from real 1-bedroom listings.

**Your code**

```python
missing = pd.DataFrame({'train_%': train_clean.isna().mean() * 100, 'test_%': test_df.isna().mean() * 100})
print(missing[missing['train_%'] > 0].sort_values('train_%', ascending=False).round(2))
print('Rows with at least one missing value: %.1f%%' % (train_clean.isna().any(axis=1).mean() * 100))   # 87.2

# Is missingness linked to the target?
for col in ['zones', 'first_review_date', 'operator_certified']:
    tier_mix = pd.crosstab(train_clean[col].isna(), train_clean[TARGET], normalize='index').round(3) * 100
    print(col, 'missing:', tier_mix.loc[True].tolist(), '| present:', tier_mix.loc[False].tolist())

# Compare imputation methods on 'zones'
zones = train_clean['zones']
seats = train_clean['max_seats'].clip(upper=12)
by_group = train_clean.groupby(['access_type', seats])['zones'].transform('median')
methods = {
    'Original (non-missing)': zones.dropna(),
    'Mean': zones.fillna(zones.mean()),
    'Median': zones.fillna(zones.median()),
    'Median by access_type + seats': zones.fillna(by_group).fillna(zones.median()),
}
for name, s in methods.items():
    print(f'{name:32} mean {s.mean():.2f}  std {s.std():.2f}  1-bedroom {(s == 1).mean() * 100:.1f}%')

# In the pipeline (Q9): SimpleImputer(strategy='median', add_indicator=True) for the room columns,
# median for other numbers, 0 for reviews_per_month, and has_reviews / operator_missing flags.
```

---

## Q4. Outliers

**Your answer**

**Approaches considered:**

| Approach | When to use it | Used for |
|---|---|---|
| Remove the rows | Values are clearly errors and rare | Not used: every row has useful information in other columns |
| **Cap (winsorise)** at a limit learned from train | Rare extremes or placeholders | Room counts, seats, stay limits |
| **Log transform** (`log1p`) | A genuine long tail of real values | Skewed counts |
| Keep as they are | Bounded columns or valid values | Scores (0–10), availability (0–30, 0–365) |

The IQR rule flags 2–19% of values in many columns, but most are **genuine** (big operators, busy listings, large houses), so it was used only to find candidates, not to delete data.

**Before-and-after comparison:**

| Column | Cap | Max before → after | Skew before → after | Rows changed |
|---|---|---|---|---|
| `max_seats` | 12 (99th pct) | 16 → 12 | 1.96 → 1.51 | 0.88% |
| `zones` | 5 (99th pct) | 50 → 5 | 6.68 → 1.58 | 0.72% |
| `workstations` | 8 (99th pct) | 60 → 8 | 5.58 → 1.76 | 0.84% |
| `utility_rooms` | 4.5 (99th pct) | 50 → 4.5 | 7.39 → 2.35 | 0.81% |
| `max_term_days` | 1,125 ("no limit") | 577,341,108 → 1,125 | 118.08 → 0.49 | 0.02% |

| Column (log1p, nothing removed) | Skew before → after |
|---|---|
| `operator_portfolio_size` | 16.21 → 1.15 |
| `operator_metro_private` | 8.88 → 2.28 |
| `review_count` | 5.35 → 0.08 |
| `reviews_per_month` | 9.88 → 0.59 |

- Capping changes **under 1% of rows** but removes the extreme tails (Figure Q4.1). The middle 50% of each column is unchanged.
- `min_term_days` already stops at 365, so its cap changes nothing. Its skew is handled by the log transform.
- The 99th-percentile caps are **learned on the training split only** and applied to validation and test.

**Your code**

```python
def iqr_outlier_pct(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return ((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).mean() * 100

cap_cols = ['max_seats', 'zones', 'workstations', 'utility_rooms']
caps = train_clean[cap_cols].quantile(0.99)                     # learned on train only
caps['max_term_days'], caps['min_term_days'] = 1125, 365        # domain caps

for col, cap in caps.items():
    s = train_clean[col].dropna()
    print(f'{col:15} cap {cap:>7}  max {s.max():>12,.0f} -> {s.clip(upper=cap).max():>6,.1f}  '
          f'skew {s.skew():7.2f} -> {s.clip(upper=cap).skew():5.2f}  '
          f'IQR outliers {iqr_outlier_pct(s):.1f}%  rows capped {(s > cap).mean() * 100:.2f}%')

log_cols = ['operator_portfolio_size', 'operator_metro_private', 'review_count', 'reviews_per_month']
for col in log_cols:
    s = train_clean[col].dropna()
    print(f'{col:25} skew {s.skew():6.2f} -> {np.log1p(s).skew():5.2f}')

# Figure Q4.1: box plots before and after capping
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, col in zip(axes, cap_cols):
    s = train_clean[col].dropna()
    ax.boxplot([s, s.clip(upper=caps[col])], labels=['Before', f'After cap ({caps[col]:g})'])
    ax.set_title(col, loc='left')
```

---

## Q5. Scaling of numerical features

**Your answer**

**What scaling is for:** it puts numeric columns on a comparable range. Here the ranges differ hugely: `score_overall` is 0–10, `open_slots_d` 0–365, `operator_portfolio_size` 0–5,978, and raw `max_term_days` reaches 577 million.

**When it's needed and when it isn't:**
- **Needed** for models that use distances or gradient-based optimisation: logistic regression, KNN, SVM and neural networks (MLP). Without scaling, large-range columns dominate the learning, and the optimiser converges slowly or not at all. Q10 shows this: unscaled logistic regression scores only 0.15.
- **Not needed** for tree models (Random Forest, gradient boosting). They split on one column at a time, so only the order of values matters.

**Scaling methods compared** on `operator_portfolio_size` (Figure Q5.1):

| Method | Mean | Std | Min | Max | Comment |
|---|---|---|---|---|---|
| Raw | 48.62 | 330.63 | 0 | 5,978 | Dominated by a few huge operators |
| log1p + **StandardScaler** | 0.00 | 1.00 | −1.41 | 4.45 | ✅ Centred, unit spread, tail compressed |
| log1p + MinMaxScaler | 0.24 | 0.17 | 0.00 | 1.00 | Squeezes most values into a narrow band, sensitive to the single largest value |
| log1p + RobustScaler | 0.21 | 0.64 | −0.70 | 3.08 | Robust to outliers, good when extremes remain |

**Choice: StandardScaler, applied after imputation, capping and `log1p`.** Capping and the log transform have already dealt with the extremes, so StandardScaler gives every column mean 0 and standard deviation 1, which suits logistic regression's regularisation.

| Scaled | Not scaled |
|---|---|
| Size columns (after capping), log-transformed counts, `min_term_days`, scores, operator age, availability shares, `max_term_days`, `facility_count`, `dist_from_centre`, review recency, snapshot month and length | 0/1 flags, one-hot and multi-hot columns (already 0/1), the target-encoded `zone` (already on the tier scale, 1–4), the target |

**Your code**

```python
col = 'operator_portfolio_size'
raw = train_clean[[col]].fillna(train_clean[col].median())
logged = np.log1p(raw)
scaled = {
    'Raw': raw[col],
    'log1p + StandardScaler': pd.Series(StandardScaler().fit_transform(logged).ravel()),
    'log1p + MinMaxScaler': pd.Series(MinMaxScaler().fit_transform(logged).ravel()),
    'log1p + RobustScaler': pd.Series(RobustScaler().fit_transform(logged).ravel()),
}
for name, s in scaled.items():
    print(f'{name:24} mean {s.mean():8.2f}  std {s.std():8.2f}  min {s.min():7.2f}  max {s.max():8.2f}')

print(train_clean[['score_overall', 'open_slots_d', 'operator_portfolio_size', 'max_term_days']]
      .agg(['min', 'max']))

# In the pipeline (Q9): Pipeline([SimpleImputer, (QuantileCapper or log1p), StandardScaler()])
# for each numeric group; flags, one-hot and multi-hot columns are passed through unscaled.
```

---

## Q6. Encoding categorical features

**Your answer**

**What encoding is for:** models need numbers, so text categories must be converted. The encoding also decides **what the model can learn**. For example, numbering metros 1–16 would wrongly suggest MTR-16 is "more" than MTR-01.

**Trade-offs between encodings:**

| Encoding | Pros | Cons | Used for |
|---|---|---|---|
| **One-hot** | No false order, one effect per category | One column per value, too many for high cardinality | `metro` (16), `access_type` (4), `compliance_status` (4), `operator_class` (3) |
| **One-hot with rare grouping** | Keeps the common values, merges the thin ones | Rare values lose their identity | `space_class` (131 values, 10 above 1%) |
| **Target encoding** (cross-fitted, smoothed) | One column, however many values | Risk of leakage unless cross-fitted | `zone` (1,380 values), on the `metro` + `zone` key |
| **Map to 1/0** | Simplest | Only for two-value columns | `operator_certified` |
| **Multi-hot** | Splits a list into one flag per item | Many columns | `facilities` (Q7) |
| Ordinal (1, 2, 3…) | One column | Invents an order | Not used: no category here has a natural order |

**Effect on the number of columns** (Figure Q6.1): the 6 category columns plus `facilities` become **165 columns**: 27 one-hot + 11 rare-grouped + 1 target-encoded + 1 flag + 125 amenity flags. Plain one-hot encoding of the 6 categories alone would create **1,538 columns**, mostly from `zone`.

**Handling rare and unseen categories:**
- `space_class`: values under 1% of training rows are grouped into one "infrequent" column. The 10 types that appear **only in test** (0.01% of test rows) go into the same column (`handle_unknown='infrequent_if_exist'`).
- `zone`: the 16 test-only zones (0.03% of test rows) get the **overall training average** from the target encoder. Smoothing pulls small zones towards that average too.
- One-hot columns: `handle_unknown='ignore'` gives an unseen value all zeros instead of an error. `metro`, `access_type`, `compliance_status` and `operator_class` have no test-only values.

**Your code**

```python
cat_cols = ['metro', 'access_type', 'compliance_status', 'operator_class', 'space_class', 'zone']
for c in cat_cols:
    unseen = set(test_df[c].dropna()) - set(train_clean[c].dropna())
    print(f'{c:18} {train_clean[c].nunique():5d} values | test-only: {len(unseen):3d} '
          f'({test_df[c].isin(unseen).mean() * 100:.2f}% of test rows)')

ohe = OneHotEncoder(handle_unknown='ignore').fit(
    train_clean[['metro', 'access_type', 'compliance_status', 'operator_class']])
space_ohe = OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist').fit(
    train_clean[['space_class']])
fcl_vec = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01).fit(
    train_clean['facilities'].fillna('[]'))

print('One-hot columns:', len(ohe.get_feature_names_out()))              # 27
print('space_class columns:', len(space_ohe.get_feature_names_out()))    # 11
print('Amenity columns:', len(fcl_vec.get_feature_names_out()))          # 125
print('Plain one-hot of all 6 categories:', sum(train_clean[c].nunique() for c in cat_cols))   # 1538

# zone: target encoding on the metro + zone key, inside the pipeline (Q9)
# TargetEncoder(target_type='continuous', random_state=42) on 'metro_zone'
```

---

## Q7. Other non-numeric columns

**Your answer**

| Column(s) | Raw content | Preprocessing | Information lost |
|---|---|---|---|
| `first_review_date`, `last_review_date` | Dates as text (2007-06-19 to 2024-07-29) | **Years since first review** and **days since last review**, measured from a fixed date (2024-07-31), plus a **`has_reviews` flag** | The calendar date itself. A fixed date is used because reviews end in July 2024 while some snapshots run to 2025. |
| `snapshot_start_date`, `snapshot_end_date` | Dates as text (2024-08-07 to 2025-08-29) | **`snapshot_month`** and **`snapshot_length_days`** (median 2 days) | Day and year. 86.7% of snapshots fall in Q3 2024, so little is lost. |
| `facilities` | JSON list of amenity codes, 251,649 distinct lists | **Multi-hot**: one 0/1 column for each of the 125 codes found in ≥ 1% of listings, plus **`facility_count`** | The order of amenities (meaningless) and the **19 rarest codes** (< 1% of listings) |
| `geo_lat`, `geo_lon` | Coordinates shifted per metro | **`dist_from_centre`**: distance from the metro's median position, learned on train | Direction (north/east) and exact position. The metro itself is kept as its own feature. |
| `operator_ref` | Operator name, 41,903 values | **Dropped** | Operator identity. It isn't reliable (names collide), and 33.6% of test rows have unseen names. |
| `zone` | Neighbourhood code | Target-encoded on `metro` + `zone` (Q6) | Individual identity, replaced by the zone's average tier |

**The derived features carry real signal** (Figure Q7.1):
- Median amenity count rises from 25 (tier 1) to 36 (tier 4).
- Mean tier falls from 2.71 for the most central fifth of listings to 2.26 for the outermost fifth within each metro.

**Your code**

```python
REF_DATE = pd.Timestamp('2024-07-31')
first = pd.to_datetime(train_clean['first_review_date'])
last = pd.to_datetime(train_clean['last_review_date'])
start = pd.to_datetime(train_clean['snapshot_start_date'])
end = pd.to_datetime(train_clean['snapshot_end_date'])
print('Review dates:', first.min().date(), 'to', last.max().date(),
      '| snapshot starts:', start.min().date(), 'to', start.max().date())
print('Years since first review (median):', ((REF_DATE - first).dt.days / 365.25).median())    # 2.3
print('Days since last review (median):', (REF_DATE - last).dt.days.median())                  # 47
print('Snapshot length days (median):', (end - start).dt.days.median())                        # 2

facility_count = train_clean['facilities'].fillna('[]').str.count(r'FCL-\d+')
all_codes = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False).fit(train_clean['facilities'].fillna('[]'))
print('Distinct lists:', train_clean['facilities'].nunique(), '| codes:', len(all_codes.get_feature_names_out()),
      '| kept (>=1%):', len(fcl_vec.get_feature_names_out()))                                   # 251649 | 144 | 125
print('Median facility_count by tier:', facility_count.groupby(train_clean[TARGET]).median().to_dict())

centres = train_clean.groupby('metro')[['geo_lat', 'geo_lon']].transform('median')
dist = np.sqrt((train_clean['geo_lat'] - centres['geo_lat']) ** 2 + (train_clean['geo_lon'] - centres['geo_lon']) ** 2)
dist_q = dist.groupby(train_clean['metro']).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
print('Mean tier by distance quintile:', train_clean[TARGET].groupby(dist_q).mean().round(2).to_dict())

print('operator_ref names:', train_clean['operator_ref'].nunique(), '| test rows with unseen names: %.1f%%'
      % ((~test_df['operator_ref'].isin(train_clean['operator_ref'])).mean() * 100))           # 33.6
```

---

## Q8. Target variable and class balance

**Your answer**

**Does the target need preprocessing?** No. `price_tier` is already a clean integer from 1 to 4, with no missing values. scikit-learn classifiers accept these labels directly, so no encoding is needed (some libraries such as XGBoost need 0–3, which is a simple `y - 1`).

**Class balance** (Figure Q8.1):

| Tier | Rows | Share |
|---|---|---|
| 1 | 66,160 | 23.74% |
| 2 | 81,372 | 29.20% |
| 3 | 60,752 | 21.80% |
| 4 | 70,346 | 25.25% |

The largest class is only **1.34×** the smallest, so the classes are **well balanced**.

**Relevance to the metric:** the competition uses **F1**, almost certainly macro-averaged across the 4 tiers. Macro F1 weights every tier equally, so a model must do well on all of them. With this balance, no tier is rare enough to be ignored.

**Techniques considered:**

| Technique | Decision | Reason |
|---|---|---|
| `class_weight='balanced'` | **Tested, not adopted** | Validation macro F1 0.6633 → 0.6656, only +0.002 |
| Oversampling (SMOTE) | Not used | Creates synthetic rows. Not needed with a 1.34× ratio, and it slows training. |
| Undersampling | Not used | Would throw away real data for no gain |
| **No change** | ✅ **Chosen** | Classes are balanced, and the weighting test shows no meaningful benefit |

The **stratified** train/validation split (Q9) keeps the same tier mix in both parts.

**Your code**

```python
counts = train_clean[TARGET].value_counts().sort_index()
print('Tier counts:', counts.to_dict())
print('Tier shares %:', (counts / counts.sum() * 100).round(2).to_dict(),
      '| largest/smallest ratio: %.2f' % (counts.max() / counts.min()))        # 1.34

# class_weight test (run in Q10, on the preprocessed data):
full = LogisticRegression(max_iter=1000).fit(X_tr_pre, y_tr)
full_balanced = LogisticRegression(max_iter=1000, class_weight='balanced').fit(X_tr_pre, y_tr)
print(f1_score(y_val, full.predict(X_val_pre), average='macro'))               # 0.6633
print(f1_score(y_val, full_balanced.predict(X_val_pre), average='macro'))      # 0.6656
```

---

## Q9. Final preprocessing pipeline

**Your answer**

**Before and after** (training split, Figure Q9.1):

| | Before | After |
|---|---|---|
| Columns | 59 (26 float, 16 int, **17 text**) | **193, all numeric** |
| Missing cells | **677,828** | **0** |
| Train / validation / test | 222,904 / 55,726 / 114,538 rows | Same rows, **193 columns in all three** |

**How the pipeline orders the steps:**
1. **`basic_features` (`FunctionTransformer`):** row-by-row conversions that learn nothing. These are dropping columns, t/f → 1/0, flags, dates → elapsed time, the fixed caps (1,125 and 365), availability shares, `facility_count` and the `metro_zone` key.
2. **`MetroDistance`:** learns each metro's centre on train, then replaces the coordinates with distance from it.
3. **`ColumnTransformer`:** every learned step, applied to its own group of columns.
   - Size columns: median + indicator → 99th-percentile cap (`QuantileCapper`) → StandardScaler
   - Skewed counts: median → `log1p` → StandardScaler
   - Other numbers: median → StandardScaler
   - Flags: passed through unchanged
   - Categories: one-hot, rare-grouped one-hot, target encoding
   - `facilities`: multi-hot

Imputation comes before capping and scaling, and capping and the log come before scaling, so extremes don't distort the scaler.

**How leakage is prevented:**
- The data is **split before anything is fitted**.
- `preprocessor.fit_transform(X_tr, y_tr)` learns every value on the **training split only**: medians, caps, centres, encoders, target averages and scalers. Validation and test only call `transform`.
- `TargetEncoder` **cross-fits** inside `fit_transform`, so a row's own tier never enters its own encoded value.
- **The check confirms it:** scaled training columns have mean exactly 0, while validation means come out close to 0 but not exactly (−0.01), as expected when the scaler was fitted elsewhere.
- **Consistency:** train, validation and test all come out with **193 columns in the same order**, because they pass through the same fitted pipeline.

**Your code**

```python
DROP_COLS = column_groups['Drop (ID / unreliable / near-constant / redundant / mostly missing)']
REF_DATE = pd.Timestamp('2024-07-31')


def basic_features(df):
    """Row-by-row steps: nothing is learned from the data, so they are safe on any set."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    df['operator_missing'] = df['operator_certified'].isna().astype(int)
    df['operator_certified'] = df['operator_certified'].map({'t': 1, 'f': 0}).fillna(0)
    first, last = pd.to_datetime(df['first_review_date']), pd.to_datetime(df['last_review_date'])
    start, end = pd.to_datetime(df['snapshot_start_date']), pd.to_datetime(df['snapshot_end_date'])
    df['has_reviews'] = first.notna().astype(int)
    df['years_since_first_review'] = (REF_DATE - first).dt.days / 365.25
    df['days_since_last_review'] = (REF_DATE - last).dt.days
    df['snapshot_month'] = start.dt.month
    df['snapshot_length_days'] = (end - start).dt.days
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)          # missing = no reviews
    df['max_term_days'] = df['max_term_days'].clip(upper=1125)           # placeholders -> "no limit"
    df['min_term_days'] = df['min_term_days'].clip(upper=365)
    df['monthly_min'] = (df['min_term_days'] >= 28).astype(int)
    df['fully_available'] = (df['open_slots_a'] == 30).astype(int)
    df['open_slots_a'] = df['open_slots_a'] / 30
    df['open_slots_d'] = df['open_slots_d'] / 365
    df['facilities'] = df['facilities'].fillna('[]')
    df['facility_count'] = df['facilities'].str.count(r'FCL-\d+')
    df['metro_zone'] = df['metro'] + '_' + df['zone']
    return df.drop(columns=['first_review_date', 'last_review_date', 'snapshot_start_date',
                            'snapshot_end_date', 'zone'])


class MetroDistance(BaseEstimator, TransformerMixin):
    """Learns each metro's centre on train, replaces the coordinates with distance from it."""
    def fit(self, X, y=None):
        self.centres_ = X.groupby('metro')[['geo_lat', 'geo_lon']].median()
        return self

    def transform(self, X):
        X = X.copy()
        c = self.centres_.reindex(X['metro'])
        X['dist_from_centre'] = np.sqrt((X['geo_lat'].values - c['geo_lat'].values) ** 2 +
                                        (X['geo_lon'].values - c['geo_lon'].values) ** 2)
        return X.drop(columns=['geo_lat', 'geo_lon'])


class QuantileCapper(BaseEstimator, TransformerMixin):
    """Learns the 99th percentile of each column on train and caps values above it."""
    def fit(self, X, y=None):
        self.caps_ = np.nanquantile(np.asarray(X, dtype=float), 0.99, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.caps_)


size_cols = ['max_seats', 'zones', 'workstations', 'utility_rooms']
log_cols = ['operator_portfolio_size', 'operator_metro_private', 'review_count', 'reviews_per_month', 'min_term_days']
num_cols = ['operator_platform_age_years', 'score_overall', 'score_access', 'open_slots_a', 'open_slots_d',
            'max_term_days', 'facility_count', 'dist_from_centre', 'years_since_first_review',
            'days_since_last_review', 'snapshot_month', 'snapshot_length_days']
flag_cols = ['operator_certified', 'operator_missing', 'has_reviews', 'monthly_min', 'fully_available']
ohe_cols = ['metro', 'access_type', 'compliance_status', 'operator_class']

column_steps = ColumnTransformer([
    ('size', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                       ('cap', QuantileCapper()), ('scale', StandardScaler())]), size_cols),
    ('log', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('log', FunctionTransformer(np.log1p)), ('scale', StandardScaler())]), log_cols),
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num_cols),
    ('flags', 'passthrough', flag_cols),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ohe_cols),
    ('space', OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist', sparse_output=False),
     ['space_class']),
    ('zone_te', TargetEncoder(target_type='continuous', random_state=42), ['metro_zone']),
    ('facilities', CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01),
     'facilities'),
], sparse_threshold=0)

preprocessor = Pipeline([
    ('basic', FunctionTransformer(basic_features)),   # 1. row-by-row conversions (nothing learned)
    ('distance', MetroDistance()),                     # 2. learned metro centres
    ('columns', column_steps),                         # 3. impute / cap / log / scale / encode (all learned)
])

# Split BEFORE fitting anything, so validation rows never influence what is learned
X = train_clean.drop(columns=[TARGET])
y = train_clean[TARGET]
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_tr_pre = preprocessor.fit_transform(X_tr, y_tr)      # learn on the training split only
X_val_pre = preprocessor.transform(X_val)              # apply what was learned
X_test_pre = preprocessor.transform(test_df)

print('Before:', X_tr.shape, '| missing cells', int(X_tr.isna().sum().sum()))          # (222904, 59) | 677828
print('After :', X_tr_pre.shape, X_val_pre.shape, X_test_pre.shape,
      '| missing cells', int(np.isnan(X_tr_pre).sum()))                                 # 193 columns | 0
print('Same columns in train/val/test:', X_tr_pre.shape[1] == X_val_pre.shape[1] == X_test_pre.shape[1])
print('Scaled means train vs val:', X_tr_pre[:, :4].mean(axis=0).round(2), X_val_pre[:, :4].mean(axis=0).round(2))
```

---

## Q10. Effect of preprocessing on a baseline model

**Your answer**

**Baseline model: logistic regression.** It's simple, fast and interpretable, and, unlike tree models, it's **sensitive to preprocessing**: it needs numeric, scaled, complete inputs and can't handle text. That makes the effect of preprocessing easy to see. A dummy classifier (always the most common tier) gives the floor.

**Validation setup:**
- Duplicates are removed first.
- One **stratified 80/20 split** (`random_state=42`) is used: 222,904 training and 55,726 validation rows.
- Both versions use the **same split and the same model** (`LogisticRegression(max_iter=1000)`).
- All preprocessing is fitted on the training part only.
- The metric is **macro F1**, the competition metric.

**Results** (Figure Q10.1):

| Model | Input | Validation macro F1 |
|---|---|---|
| Dummy (most frequent tier) | n/a | 0.113 |
| Logistic regression | **Minimal**: 41 numeric columns, median-filled, no scaling or encoding | **0.151** |
| Logistic regression | **Full preprocessing** (Q9 pipeline, 193 columns) | **0.663** |
| Logistic regression | Full + `class_weight='balanced'` | 0.666 |

**Interpretation:**
- **Preprocessing improves macro F1 by about 0.51** (0.151 → 0.663), more than four times the minimal score.
- **The minimal version barely beats the dummy.** Unscaled columns (up to 577 million in `max_term_days`) stop the optimiser from converging: scikit-learn warns that it failed to converge. It also can't use the most informative features, `metro`, `zone`, `access_type` and `facilities`, because they're text.
- **The full version uses the strongest signals:** location through `zone` target encoding and `metro` one-hot, amenities through multi-hot, plus scaled and capped numbers.
- **It still reached the iteration limit,** so raising `max_iter` may add a little.
- **For comparison,** a tuned gradient-boosting model on the same features reached 0.735 in Milestone 1, so the remaining gap is mainly the model's limits, such as interactions a linear model can't learn, rather than the preprocessing.

**Your code**

```python
results = {}

dummy = DummyClassifier(strategy='most_frequent').fit(X_tr, y_tr)
results['Dummy (most frequent)'] = f1_score(y_val, dummy.predict(X_val), average='macro')

# Minimal processing: numeric columns only, missing values filled, nothing else
numeric_only = X_tr.select_dtypes('number').columns.drop('space_id')
minimal = Pipeline([('impute', SimpleImputer(strategy='median')),
                    ('model', LogisticRegression(max_iter=1000))])
minimal.fit(X_tr[numeric_only], y_tr)
results['LogReg - minimal processing'] = f1_score(y_val, minimal.predict(X_val[numeric_only]), average='macro')

# Full preprocessing (pipeline fitted on the training split in Q9)
full = LogisticRegression(max_iter=1000).fit(X_tr_pre, y_tr)
results['LogReg - full preprocessing'] = f1_score(y_val, full.predict(X_val_pre), average='macro')

full_balanced = LogisticRegression(max_iter=1000, class_weight='balanced').fit(X_tr_pre, y_tr)
results['LogReg - full + class_weight=balanced'] = f1_score(y_val, full_balanced.predict(X_val_pre), average='macro')

for name, score in results.items():
    print(f'{name:40} {score:.4f}')
# Dummy 0.1130 | minimal 0.1515 | full 0.6633 | full + balanced 0.6656
```

---

# Figures

### Figures for Q1. Understanding data preprocessing
No figure. The column groups are in the Q1 table.

### Figures for Q2. Duplicates, invalid and inconsistent values
No figure. The counts are in the Q2 table.

### Figures for Q3. Missing values
**Figure Q3.1: Distribution of `zones` before and after median, grouped-median and mean imputation**

![Figure Q3.1](figures/m2_q3_1_imputation.png)

### Figures for Q4. Outliers
**Figure Q4.1: Size columns before and after capping at the training 99th percentile**

![Figure Q4.1](figures/m2_q4_1_capping.png)

### Figures for Q5. Scaling of numerical features
**Figure Q5.1: `operator_portfolio_size` raw and after log1p with Standard, MinMax and Robust scaling**

![Figure Q5.1](figures/m2_q5_1_scalers.png)

### Figures for Q6. Encoding categorical features
**Figure Q6.1: Number of columns produced by each encoding**

![Figure Q6.1](figures/m2_q6_1_encoding_columns.png)

### Figures for Q7. Other non-numeric columns
**Figure Q7.1: Derived features: median amenity count by tier, and mean tier by distance from the metro centre**

![Figure Q7.1](figures/m2_q7_1_derived_features.png)

### Figures for Q8. Target variable and class balance
**Figure Q8.1: `price_tier` distribution after removing duplicates**

![Figure Q8.1](figures/m2_q8_1_class_balance.png)

### Figures for Q9. Final preprocessing pipeline
**Figure Q9.1: Columns and missing cells before and after the preprocessing pipeline**

![Figure Q9.1](figures/m2_q9_1_before_after.png)

### Figures for Q10. Effect of preprocessing on a baseline model
**Figure Q10.1: Validation macro F1 of the same baseline with minimal and full preprocessing**

![Figure Q10.1](figures/m2_q10_1_baseline_comparison.png)
