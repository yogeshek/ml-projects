<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

### Ctrl+Shift+V, or Ctrl+K V for preview

# Transformations, column by column (with code)

[transform.md](transform.md) is the **plan**: what to do with each column, and why. This file is the **implementation**: the code that does it, in the order it runs.

**How the code is organised:**
- **Steps 1–3** run once, before anything is learned: drop the ID, remove duplicates, split train and validation.
- **Step 4** drops the columns that won't be used.
- **Step 5** has **one small function per column** (or per pair of related columns). These are row-by-row conversions that learn nothing from the data, so they're safe to apply to any set.
- **Step 6** handles the steps that **learn values from the training data** (medians, caps, centres, encoders, scalers). Columns that share a transformation are grouped with `ColumnTransformer` and `Pipeline`.
- **Step 7** chains everything into **one pipeline**, fitted on training rows only and then applied to validation and test.

Every code block below runs in order, as one script, from top to bottom.

## Step 0. Setup

```python
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

KAGGLE_DIR = '/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset'
DATA_DIR = KAGGLE_DIR if os.path.exists(KAGGLE_DIR) else (
    os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())

train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), low_memory=False)
test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'), low_memory=False)

TARGET = 'price_tier'
REF_DATE = pd.Timestamp('2024-07-31')      # reviews end in late July 2024
```

---

## Step 1. Drop `space_id` (keep the test IDs for the submission)

| Column | Action | Reason |
|---|---|---|
| `space_id` | Drop from the features; save the test IDs first | A row number with no information. Kaggle needs the test IDs in the submission. |

```python
test_ids = test_df['space_id'].copy()                 # needed for submission.csv

train_df = train_df.drop(columns='space_id')
test_df = test_df.drop(columns='space_id')
```

---

## Step 2. Remove duplicate rows (train only)

| Rows | Action | Reason |
|---|---|---|
| 1,116 exact duplicates | Remove from train | Copies would land in both training and validation and inflate the score. **Test rows are never removed**, because each needs a prediction. |

```python
before = len(train_df)
train_df = train_df.drop_duplicates().reset_index(drop=True)
print(f'Removed {before - len(train_df):,} duplicate rows -> {len(train_df):,} rows')
```

---

## Step 3. Split into training and validation

Split **before** fitting anything, so the validation rows never influence what the pipeline learns.

```python
X = train_df.drop(columns=TARGET)
y = train_df[TARGET]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print('Train:', X_train.shape, '| Validation:', X_val.shape)
```

---

## Step 4. Drop the columns that won't be used

| Columns | Reason |
|---|---|
| `operator_ref` | Not a unique ID (names shared by different operators); 33.6% of test rows have unseen names |
| `operator_platform_age_months`, `operator_active_months`, `score_onboarding` | No signal |
| `operator_has_avatar`, `operator_id_verified`, `bookable`, `operator_metro_shared` | Near-constant (≥ 95% one value) |
| `borough` | 76.7% missing; covered by `metro` and `zone` |
| `operator_active_years` | Redundant with `operator_platform_age_years` (ρ = 0.75) |
| `min_term_floor`, `min_term_ceiling`, `min_term_avg` | Redundant with `min_term_days` |
| `max_term_floor`, `max_term_ceiling`, `max_term_avg` | Redundant with `max_term_days` |
| `open_slots_b`, `open_slots_c`, `open_slots_e` | Redundant with `open_slots_a` / `open_slots_d` |
| `review_count_12m`, `review_count_30d`, `review_count_prev_yr`, `booked_load` | Redundant with `review_count` (`booked_load` is derived from it) |
| `score_accuracy`, `score_condition`, `score_support`, `score_value` | Redundant with `score_overall` |
| `operator_metro_units`, `operator_metro_whole` | Redundant with `operator_portfolio_size` |

```python
DROP_COLS = ['operator_ref', 'operator_platform_age_months', 'operator_active_months', 'score_onboarding',
             'operator_has_avatar', 'operator_id_verified', 'bookable', 'operator_metro_shared', 'borough',
             'operator_active_years', 'min_term_floor', 'min_term_ceiling', 'min_term_avg',
             'max_term_floor', 'max_term_ceiling', 'max_term_avg', 'open_slots_b', 'open_slots_c', 'open_slots_e',
             'review_count_12m', 'review_count_30d', 'review_count_prev_yr', 'booked_load',
             'score_accuracy', 'score_condition', 'score_support', 'score_value',
             'operator_metro_units', 'operator_metro_whole']


def drop_unused(df):
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])
```

---

## Step 5. One function per column (row-by-row, nothing learned)

Each function takes a DataFrame and returns it with that column converted. **Nothing is learned from the data**, so each one gives the same result on train, validation and test.

### 5.1 `operator_certified`: map t/f to 1/0, and flag missing operators

| Column | Action | Reason |
|---|---|---|
| `operator_certified` | `operator_missing` flag → `'t'`/`'f'` → 1/0 → missing → 0 | Already yes/no. The 604 rows with no operator profile are 49% tier 4, so the flag keeps that signal. The flag is created **before** filling, or the gaps would be lost. |

```python
def encode_operator_certified(df):
    df = df.copy()
    df['operator_missing'] = df['operator_certified'].isna().astype(int)
    df['operator_certified'] = df['operator_certified'].map({'t': 1, 'f': 0}).fillna(0).astype(int)
    return df
```

### 5.2 `snapshot_start_date`, `snapshot_end_date`: month and window length

| Columns | Action | Reason |
|---|---|---|
| Both snapshot dates | → `snapshot_month`, `snapshot_length_days` → drop raw | Raw dates are meaningless to a model. The month allows for seasonality. |

```python
def snapshot_features(df):
    df = df.copy()
    start = pd.to_datetime(df['snapshot_start_date'])
    end = pd.to_datetime(df['snapshot_end_date'])
    df['snapshot_month'] = start.dt.month
    df['snapshot_length_days'] = (end - start).dt.days
    return df.drop(columns=['snapshot_start_date', 'snapshot_end_date'])
```

### 5.3 `first_review_date`, `last_review_date`: elapsed time and `has_reviews`

| Columns | Action | Reason |
|---|---|---|
| Both review dates | → `has_reviews`, `years_since_first_review`, `days_since_last_review` (from 2024-07-31) → drop raw | How established and how recently active a listing is. A fixed date is used because reviews end in July 2024 while some snapshots run to 2025. Missing dates stay missing and are filled in Step 6. |

```python
def review_date_features(df):
    df = df.copy()
    first = pd.to_datetime(df['first_review_date'])
    last = pd.to_datetime(df['last_review_date'])
    df['has_reviews'] = first.notna().astype(int)
    df['years_since_first_review'] = (REF_DATE - first).dt.days / 365.25
    df['days_since_last_review'] = (REF_DATE - last).dt.days
    return df.drop(columns=['first_review_date', 'last_review_date'])
```

### 5.4 `reviews_per_month`: missing means no reviews

| Column | Action | Reason |
|---|---|---|
| `reviews_per_month` | Missing → 0 | It's missing exactly when a listing has no reviews, so 0 is the true value, not a guess |

```python
def fill_reviews_per_month(df):
    df = df.copy()
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
    return df
```

### 5.5 `max_term_days`: cap the placeholders

| Column | Action | Reason |
|---|---|---|
| `max_term_days` | Cap at 1,125 | 1,125 is the platform's "no limit" default. Larger values (up to 577 million days) are placeholders. |

```python
def cap_max_term(df):
    df = df.copy()
    df['max_term_days'] = df['max_term_days'].clip(upper=1125)
    return df
```

### 5.6 `min_term_days`: cap, and flag monthly minimums

| Column | Action | Reason |
|---|---|---|
| `min_term_days` | Cap at 365 → `monthly_min` flag (≥ 28 days) | Monthly-minimum listings are cheaper in every metro. The flag is created before the log in Step 6, while the value is still in days. |

```python
def min_term_features(df):
    df = df.copy()
    df['min_term_days'] = df['min_term_days'].clip(upper=365)
    df['monthly_min'] = (df['min_term_days'] >= 28).astype(int)
    return df
```

### 5.7 `open_slots_a`, `open_slots_d`: share of the window that is free

| Columns | Action | Reason |
|---|---|---|
| `open_slots_a` (30 days), `open_slots_d` (365 days) | `fully_available` flag → divide by 30 / 365 | Puts both windows on a 0–1 scale. The flag separates listings free on every day of the next month. |

```python
def availability_features(df):
    df = df.copy()
    df['fully_available'] = (df['open_slots_a'] == 30).astype(int)
    df['open_slots_a'] = df['open_slots_a'] / 30
    df['open_slots_d'] = df['open_slots_d'] / 365
    return df
```

### 5.8 `facilities`: amenity count (the amenity flags come in Step 6)

| Column | Action | Reason |
|---|---|---|
| `facilities` | Missing → `'[]'` → `facility_count` | The number of amenities rises with the tier (median 25 → 36). The individual amenity flags need a learned vocabulary, so they're in Step 6. |

```python
def facility_count(df):
    df = df.copy()
    df['facilities'] = df['facilities'].fillna('[]')
    df['facility_count'] = df['facilities'].str.count(r'FCL-\d+')
    return df
```

### 5.9 `metro` + `zone`: combined neighbourhood key

| Columns | Action | Reason |
|---|---|---|
| `metro`, `zone` | → `metro_zone` key → drop `zone` | 10 zone codes appear in two metros. The combined key keeps them separate before target encoding in Step 6. `metro` is kept for one-hot encoding. |

```python
def metro_zone_key(df):
    df = df.copy()
    df['metro_zone'] = df['metro'] + '_' + df['zone']
    return df.drop(columns='zone')
```

### 5.10 All row-by-row functions as one pipeline

`FunctionTransformer` turns each function into a pipeline step, so they run in order and are applied identically to every set.

```python
row_steps = Pipeline([
    ('drop_unused', FunctionTransformer(drop_unused)),
    ('operator_certified', FunctionTransformer(encode_operator_certified)),
    ('snapshot_dates', FunctionTransformer(snapshot_features)),
    ('review_dates', FunctionTransformer(review_date_features)),
    ('reviews_per_month', FunctionTransformer(fill_reviews_per_month)),
    ('max_term', FunctionTransformer(cap_max_term)),
    ('min_term', FunctionTransformer(min_term_features)),
    ('availability', FunctionTransformer(availability_features)),
    ('facility_count', FunctionTransformer(facility_count)),
    ('metro_zone', FunctionTransformer(metro_zone_key)),
])
```

---

## Step 6. Learned steps (fitted on the training rows only)

### 6.1 `geo_lat`, `geo_lon`: distance from the metro centre

| Columns | Action | Reason |
|---|---|---|
| `geo_lat`, `geo_lon` | Learn each metro's median position on train → `dist_from_centre` → drop raw | Coordinates are shifted per metro, so raw values only repeat the metro. Distance within a metro carries the real signal (mean tier 2.71 central → 2.26 outer). |

The centres must be **learned on the training rows**, so this needs a small custom transformer with `fit` (learn) and `transform` (apply):

```python
class MetroDistance(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.centres_ = X.groupby('metro')[['geo_lat', 'geo_lon']].median()      # learned on train
        return self

    def transform(self, X):
        X = X.copy()
        c = self.centres_.reindex(X['metro'])
        X['dist_from_centre'] = np.sqrt((X['geo_lat'].values - c['geo_lat'].values) ** 2 +
                                        (X['geo_lon'].values - c['geo_lon'].values) ** 2)
        return X.drop(columns=['geo_lat', 'geo_lon'])
```

### 6.2 Size columns: missing flag → median → cap at 99th percentile → scale

| Columns | Action | Reason |
|---|---|---|
| `max_seats`, `zones`, `workstations`, `utility_rooms` | Missing flag + median → cap at the training 99th percentile → `StandardScaler` | Room counts are 7–17% missing, and the gaps predict the tier. Extremes (up to 50 bedrooms, 60 beds) are rare. |

The cap is another learned value (the 99th percentile), so it also needs a small transformer:

```python
class QuantileCapper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.caps_ = np.nanquantile(np.asarray(X, dtype=float), 0.99, axis=0)   # learned on train
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.caps_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)      # capping keeps the same columns and names


size_cols = ['max_seats', 'zones', 'workstations', 'utility_rooms']
size_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median', add_indicator=True)),   # adds a 0/1 column per column with gaps
    ('cap', QuantileCapper()),
    ('scale', StandardScaler()),
])
```

### 6.3 Skewed counts: median → `log1p` → scale

| Columns | Action | Reason |
|---|---|---|
| `operator_portfolio_size`, `operator_metro_private`, `review_count`, `reviews_per_month`, `min_term_days` | Median → `log1p` → `StandardScaler` | Long right tails (skew 5–16); the log keeps the genuine large values but compresses them |

```python
log_cols = ['operator_portfolio_size', 'operator_metro_private', 'review_count', 'reviews_per_month', 'min_term_days']
log_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),    # same columns, same names
    ('scale', StandardScaler()),
])
```

### 6.4 Other numeric columns: median → scale

| Columns | Action | Reason |
|---|---|---|
| `operator_platform_age_years`, `score_overall`, `score_access`, `open_slots_a`, `open_slots_d`, `max_term_days`, `facility_count`, `dist_from_centre`, `years_since_first_review`, `days_since_last_review`, `snapshot_month`, `snapshot_length_days` | Median → `StandardScaler` | No heavy skew or outliers left after Step 5. Gaps in the review features are marked by `has_reviews`. |

```python
num_cols = ['operator_platform_age_years', 'score_overall', 'score_access', 'open_slots_a', 'open_slots_d',
            'max_term_days', 'facility_count', 'dist_from_centre', 'years_since_first_review',
            'days_since_last_review', 'snapshot_month', 'snapshot_length_days']
num_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler()),
])
```

### 6.5 Flags: pass through unchanged

| Columns | Action | Reason |
|---|---|---|
| `operator_certified`, `operator_missing`, `has_reviews`, `monthly_min`, `fully_available` | Unchanged | Already 0/1 |

```python
flag_cols = ['operator_certified', 'operator_missing', 'has_reviews', 'monthly_min', 'fully_available']
```

### 6.6 Low-cardinality categories: one-hot

| Columns | Action | Reason |
|---|---|---|
| `metro` (16), `access_type` (4), `compliance_status` (4), `operator_class` (3) | One-hot, unseen values → all zeros | Few unordered values; one effect per value (27 columns) |

```python
ohe_cols = ['metro', 'access_type', 'compliance_status', 'operator_class']
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
```

### 6.7 `space_class`: group rare values, then one-hot

| Column | Action | Reason |
|---|---|---|
| `space_class` (131 values) | Values under 1% → "infrequent" → one-hot (11 columns) | 10 types cover 92.2% of rows; the rare ones are too thin to learn. Test-only types go to "infrequent". |

```python
space_ohe = OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist', sparse_output=False)
```

### 6.8 `metro_zone`: target encoding

| Column | Action | Reason |
|---|---|---|
| `metro_zone` (≈ 1,390 values) | Cross-fitted target encoding | The strongest feature. Too many values for one-hot. Cross-fitting stops a row's own tier leaking into its value; unseen zones get the overall average. |

```python
zone_te = TargetEncoder(target_type='continuous', random_state=42)
```

### 6.9 `facilities`: amenity flags (multi-hot)

| Column | Action | Reason |
|---|---|---|
| `facilities` | One 0/1 column per amenity code found in ≥ 1% of training listings (≈ 125 columns) | Which amenities a listing has; single codes shift the tier by up to about 0.9 |

```python
fcl_vec = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01)
```

### 6.10 All learned steps as one `ColumnTransformer`

Each group of columns goes to its own transformer, and the outputs are joined side by side:

```python
column_steps = ColumnTransformer([
    ('size', size_pipe, size_cols),
    ('log', log_pipe, log_cols),
    ('num', num_pipe, num_cols),
    ('flags', 'passthrough', flag_cols),
    ('onehot', ohe, ohe_cols),
    ('space', space_ohe, ['space_class']),
    ('zone_te', zone_te, ['metro_zone']),
    ('facilities', fcl_vec, 'facilities'),        # a single column name (not a list): CountVectorizer needs 1-D text
], sparse_threshold=0)
```

---

## Step 7. The full pipeline: fit on train, apply to validation and test

```python
preprocessor = Pipeline([
    ('row_steps', row_steps),           # Step 5: row-by-row conversions (nothing learned)
    ('distance', MetroDistance()),      # Step 6.1: learned metro centres
    ('columns', column_steps),          # Step 6.2-6.9: impute / cap / log / scale / encode (all learned)
])

X_train_ready = preprocessor.fit_transform(X_train, y_train)    # learn on the training rows only
X_val_ready = preprocessor.transform(X_val)                       # apply what was learned
X_test_ready = preprocessor.transform(test_df)

feature_names = preprocessor.named_steps['columns'].get_feature_names_out()
print('Train:', X_train_ready.shape, '| Validation:', X_val_ready.shape, '| Test:', X_test_ready.shape)
print('Missing values left:', int(np.isnan(X_train_ready).sum()))
print('Same columns everywhere:', X_train_ready.shape[1] == X_val_ready.shape[1] == X_test_ready.shape[1])
```

**Checks to look for in the output:**
- **No missing values left.**
- **The same number of columns** in train, validation and test.
- **`fit_transform` only on `X_train`.** Validation and test only use `transform`, so nothing is learned from them.

---

## Step 8. Using it with a model

The preprocessor and a model can be joined into **one pipeline**, which keeps fitting and predicting consistent:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# The model pipeline below transforms the data again, so free the Step 7 copies first (they use ~600 MB)
del X_train_ready, X_val_ready, X_test_ready

model = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
print('Validation macro F1:', round(f1_score(y_val, model.predict(X_val), average='macro'), 4))
```

**For the Kaggle submission,** refit on **all** training rows (training + validation), predict the test set, and attach the saved IDs:

```python
model.fit(X, y)
submission = pd.DataFrame({'ID': test_ids, 'price_tier': model.predict(test_df)})
submission.to_csv('submission.csv', index=False)          # on Kaggle: '/kaggle/working/submission.csv'
```

**For tree models** (Random Forest, HistGradientBoosting), the scaling and `log1p` steps aren't needed, because trees only use the order of values. You can keep them, since they don't hurt a tree, or remove the `StandardScaler` and `log` steps from 6.2–6.4.

---

## Summary: which transformation each column gets

| Step | Columns | Transformation |
|---|---|---|
| 1 | `space_id` | Drop (save test IDs) |
| 4 | 29 columns | Drop |
| 5.1 | `operator_certified` | t/f → 1/0, `operator_missing` flag |
| 5.2 | Snapshot dates | Month + window length |
| 5.3 | Review dates | Years / days before 2024-07-31 + `has_reviews` |
| 5.4 | `reviews_per_month` | Missing → 0 |
| 5.5 | `max_term_days` | Cap at 1,125 |
| 5.6 | `min_term_days` | Cap at 365 + `monthly_min` |
| 5.7 | `open_slots_a`, `open_slots_d` | Share of window + `fully_available` |
| 5.8 | `facilities` | `facility_count` |
| 5.9 | `metro`, `zone` | `metro_zone` key |
| 6.1 | `geo_lat`, `geo_lon` | Distance from metro centre |
| 6.2 | Size columns (4) | Missing flags + median → cap → scale |
| 6.3 | Skewed counts (5) | Median → `log1p` → scale |
| 6.4 | Other numeric (12) | Median → scale |
| 6.5 | Flags (5) | Unchanged |
| 6.6 | 4 categories | One-hot |
| 6.7 | `space_class` | Rare grouping + one-hot |
| 6.8 | `metro_zone` | Target encoding |
| 6.9 | `facilities` | Amenity flags |
