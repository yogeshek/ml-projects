<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

### Ctrl+Shift+V, or Ctrl+K V for preview

# MLP Project Milestone 3: Feature Engineering and Feature Selection

All numbers come from [milestone3.py](milestone3.py), run on the competition data. Each question's code is the matching `# ===== Qn =====` block of that file. Figures are in [figures/](figures/) and are listed at the end of this document.

**Evaluation setup** (the same for every comparison, so results are comparable):
- **Data:** exact duplicates removed, then the same stratified 80/20 train/validation split as Milestone 2 (222,904 / 55,726 rows).
- **Model:** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42)` with the 5 categorical columns handled natively.
- **Metric:** validation **macro F1**, the competition metric.
- **Training size:** for speed, every comparison trains on a fixed, stratified **80,000-row sample** of the training split and scores on the full validation set. Q10 repeats the final comparison on the **full** training split.
- **No leakage:** everything learned (category codes, target encodings, group statistics, metro centres, amenity vocabulary, PCA, feature rankings) is fitted on training rows only.
- **Base model:** the Milestone 2 cleaned original columns (capped stay limits, category codes, target-encoded `zone`, 24 features), with no new features. **Base macro F1 = 0.6853** (80k sample) and **0.6954** (full split).

**Shared setup code** (data loading, split, base features and the `evaluate` function):

```python
# MLP Project - Milestone 3: Feature Engineering and Feature Selection
# Each "# ===== Qn =====" block is the code for that question. Run top to bottom (or one block per notebook cell).

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures, SplineTransformer, StandardScaler, TargetEncoder

# ---------- Data location: works on Kaggle and locally ----------
KAGGLE_DIR = '/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset'
if os.path.exists(KAGGLE_DIR):
    DATA_DIR, OUT_DIR = KAGGLE_DIR, '/kaggle/working'
else:
    DATA_DIR = OUT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), low_memory=False)
TARGET = 'price_tier'
REF_DATE = pd.Timestamp('2024-07-31')

BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#52514e'
plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.grid': True,
                     'grid.color': '#e4e3df', 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#e4e3df', 'font.size': 9,
                     'axes.titleweight': 'bold', 'xtick.color': GREY, 'ytick.color': GREY,
                     'axes.labelcolor': GREY})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=110)
    plt.close(fig)


# ---------- Same cleaning and split as Milestone 2 ----------
train_clean = train_df.loc[~train_df.drop(columns='space_id').duplicated()].reset_index(drop=True)
X_full = train_clean.drop(columns=[TARGET])
y_full = train_clean[TARGET]
raw_tr_full, raw_va, y_tr_full, y_va = train_test_split(X_full, y_full, test_size=0.2, random_state=42, stratify=y_full)

# Fixed 80,000-row training sample for the many comparisons (Q10 repeats the final comparison on the full split)
raw_tr, _, y_tr, _ = train_test_split(raw_tr_full, y_tr_full, train_size=80000, random_state=42, stratify=y_tr_full)
print(f'Training sample {len(raw_tr):,} rows | full training split {len(raw_tr_full):,} | validation {len(raw_va):,}')

CAT_COLS = ['metro', 'access_type', 'compliance_status', 'operator_class', 'space_class']
results = {}

# Scores are saved after every fit, so an interrupted run can resume. Delete this file to recompute everything.
RESULTS_FILE = os.path.join(FIG_DIR, 'm3_results.csv')
cached = pd.read_csv(RESULTS_FILE, index_col=0).iloc[:, 0].to_dict() if os.path.exists(RESULTS_FILE) else {}


def evaluate(X_tr, X_va, name, y_train=None, max_iter=200):
    """Same model and settings for every comparison: validation macro F1."""
    if name in cached:
        results[name] = cached[name]
        print(f'  {name:55} features {X_tr.shape[1]:4d}   macro F1 {cached[name]:.4f}   (saved result)')
        return cached[name], None
    y_train = y_tr if y_train is None else y_train
    model = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, random_state=42,
                                           categorical_features=[c in CAT_COLS for c in X_tr.columns])
    t = time.time()
    model.fit(X_tr, y_train)
    score = f1_score(y_va, model.predict(X_va), average='macro')
    results[name] = cached[name] = score
    pd.Series(cached).to_csv(RESULTS_FILE)
    print(f'  {name:55} features {X_tr.shape[1]:4d}   macro F1 {score:.4f}   ({time.time() - t:.0f}s)')
    return score, model


# ---------- Base features: the Milestone 2 cleaned columns (no new features yet) ----------
BASE_NUM = ['operator_platform_age_years', 'operator_portfolio_size', 'operator_metro_private', 'geo_lat', 'geo_lon',
            'max_seats', 'zones', 'workstations', 'utility_rooms', 'min_term_days', 'max_term_days', 'open_slots_a',
            'open_slots_d', 'review_count', 'reviews_per_month', 'score_overall', 'score_access']


def base_features(tr_raw, va_raw, y_train):
    """Cleaned original columns: capped stay limits, t/f flag, category codes, target-encoded zone."""
    out = []
    zone_te = TargetEncoder(target_type='continuous', random_state=42)
    for i, df in enumerate([tr_raw, va_raw]):
        X = df[BASE_NUM].copy()
        X['max_term_days'] = X['max_term_days'].clip(upper=1125)
        X['min_term_days'] = X['min_term_days'].clip(upper=365)
        X['reviews_per_month'] = X['reviews_per_month'].fillna(0)
        X['operator_certified'] = df['operator_certified'].map({'t': 1, 'f': 0})
        for c in CAT_COLS:                                  # category codes learned from the training rows
            cats = tr_raw[c].astype('category').cat.categories
            X[c] = pd.Categorical(df[c], categories=cats).codes.astype(float)
            X.loc[X[c] < 0, c] = np.nan                     # unseen category -> missing
        key = df[['metro']].assign(metro_zone=df['metro'] + '_' + df['zone'])[['metro_zone']]
        X['zone_te'] = (zone_te.fit_transform(key, y_train) if i == 0 else zone_te.transform(key)).ravel()
        out.append(X)
    return out


Xb_tr, Xb_va = base_features(raw_tr, raw_va, y_tr)
print('\nBase model (cleaned original columns):')
evaluate(Xb_tr, Xb_va, 'Base: cleaned original features')
```

---

## Q1. Feature engineering plan

**Your answer**

**The three steps are different:**
- **Preprocessing** makes the data *usable*: it fixes duplicates, missing values and outliers, and encodes and scales columns (Milestone 2). It changes how existing information is stored, without adding any.
- **Feature engineering** *creates new information*: ratios, interactions, extracted date and list features, and group statistics. These expose patterns that are hard for a model to find in the raw columns.
- **Feature selection** *keeps only the useful features*: it removes redundant or uninformative ones, so the model is faster, simpler and less likely to overfit.

**Limitations of the existing features (from the EDA):**

| Limitation | Evidence | Opportunity |
|---|---|---|
| Coordinates are shifted per metro, so raw values mostly encode the metro | 61.0% of `geo_lat` values are above 90 | Distance and offset from the metro centre, local density (Q5) |
| Dates, the amenity list and the `space_class` name can't be used directly | 4 date columns; 251,649 distinct amenity lists made of 144 codes | Elapsed time, review span, amenity flags and counts, words from the name (Q5) |
| Important effects depend on other features | `min_term_days` has Spearman −0.12 overall but is cheaper in every metro; bedrooms add +1.8 tiers in MTR-07 but +0.85 in MTR-09 | Interaction features (Q4) |
| Size is spread across correlated columns | Seats, bedrooms and beds correlate at 0.73–0.82 | Ratios and totals such as seats per bedroom (Q2) |
| Each listing is judged alone, not against its neighbourhood | Neighbourhood (`zone`) is the strongest feature | Neighbourhood statistics: listing count, typical size, "bigger than neighbours" (Q6) |
| Effects aren't straight lines | Size effects flatten at the top; availability drops only at the very top | Non-linear transformations (Q3) |

**Your code**

```python
print('\nQ1 - limitations of the existing features:')
print('  geo_lat outside [-90, 90]: %.1f%% of rows (shifted per metro, so raw values mostly encode the metro)'
      % ((train_clean['geo_lat'].abs() > 90).mean() * 100))
print('  text/list/date columns the model cannot use directly:',
      ['first_review_date', 'last_review_date', 'snapshot_start_date', 'snapshot_end_date', 'facilities', 'space_class (text name)'])
print('  distinct facility lists: %d (made of %d amenity codes)'
      % (train_clean['facilities'].nunique(), len(CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False)
                                                   .fit(train_clean['facilities'].fillna('[]')).vocabulary_)))
print('  Spearman of min_term_days with tier: %.3f (weak overall, strong within metro)'
      % train_clean['min_term_days'].corr(train_clean[TARGET], method='spearman'))
print('  size columns correlated with each other (Spearman):')
print(train_clean[['max_seats', 'zones', 'workstations', 'utility_rooms']].corr(method='spearman').round(2).to_string())
```

---

## Q2. Features from existing columns

**Your answer**

**Features created** (Figure Q2.1):

| Feature | Formula | Reason | Spearman with tier |
|---|---|---|---|
| `total_rooms` | bedrooms + bathrooms | One overall size measure | **0.438** |
| `private_share_of_portfolio` | private-room listings ÷ portfolio size | Operators focused on private rooms run cheaper listings | **−0.323** |
| `baths_per_bedroom` | bathrooms ÷ bedrooms | Comfort level | −0.250 |
| `seats_per_bedroom` | seats ÷ bedrooms | How crowded the space is | 0.099 |
| `short_vs_year_availability` | (free share next 30 days) − (free share next 365 days) | Near-term demand: booked soon but free later | −0.095 |
| `beds_per_seat` | beds ÷ seats | Dorm-style vs spacious | −0.066 |

Divisions by zero bedrooms give missing values, which the model handles.

**Effect on the model:** macro F1 **0.6853 → 0.6858 (+0.0005)**, which is almost no change. Two of the features carry a strong signal on their own (`total_rooms` 0.44, `private_share_of_portfolio` −0.32), but a tree model can already combine the original columns to reach the same information. These features would help a linear model more. Four of the six were kept in the final set (Q10).

**Your code**

```python
def combo_features(df):
    f = pd.DataFrame(index=df.index)
    zones = df['zones'].replace(0, np.nan)
    f['seats_per_bedroom'] = df['max_seats'] / zones                       # how crowded the space is
    f['beds_per_seat'] = df['workstations'] / df['max_seats']              # dorm-style vs spacious
    f['baths_per_bedroom'] = df['utility_rooms'] / zones                   # comfort / luxury level
    f['total_rooms'] = df['zones'].fillna(0) + df['utility_rooms'].fillna(0)
    f['short_vs_year_availability'] = df['open_slots_a'] / 30 - df['open_slots_d'] / 365   # near-term demand
    f['private_share_of_portfolio'] = df['operator_metro_private'] / df['operator_portfolio_size'].replace(0, np.nan)
    return f


q2_tr, q2_va = combo_features(raw_tr), combo_features(raw_va)
print('\nQ2 - Spearman of the new combination features with the tier:')
print(q2_tr.corrwith(y_tr, method='spearman').round(3).to_string())
print('Q2 - model with and without combination features:')
evaluate(pd.concat([Xb_tr, q2_tr], axis=1), pd.concat([Xb_va, q2_va], axis=1), 'Base + Q2 combination features')

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, col in zip(axes, ['seats_per_bedroom', 'beds_per_seat', 'baths_per_bedroom']):
    bins = pd.qcut(q2_tr[col], 8, duplicates='drop')
    m = y_tr.groupby(bins, observed=True).mean()
    ax.plot(range(len(m)), m.values, color=BLUE, marker='o', linewidth=2)
    ax.set_xticks(range(len(m)))
    ax.set_xticklabels([f'{iv.right:.2g}' for iv in m.index], rotation=0)
    ax.set_title(col, loc='left')
    ax.set_xlabel('Upper edge of quantile bin')
axes[0].set_ylabel('Mean price tier')
save(fig, 'm3_q2_1_combination_features.png')
```

---

## Q3. Capturing non-linear relationships

**Your answer**

**Identifying non-linear patterns:**
- **Decile plots** show the shapes (Figure Q3.1):
  - Seats and bedrooms rise steeply at first and then flatten.
  - Review count rises a little and then stays flat.
  - Availability is flat until the top values, where the tier drops: fully free listings are cheaper.
- **Pearson vs Spearman correlation** gives a second check. Pearson measures straight-line relationships, Spearman any steady direction. They differ for `min_term_days` (Pearson −0.223, Spearman −0.124) and `open_slots_d` (−0.062 vs −0.082), so these relationships aren't straight lines.

**Methods compared** (logistic regression on the same 8 numeric columns):

| Representation | Validation macro F1 |
|---|---|
| Raw (linear only) | 0.4081 |
| Binning (10 quantile bins, one-hot) | 0.4219 |
| Splines (6 knots, cubic) | 0.4266 |
| **Polynomial degree 2** | **0.4267** |
| *Tree model (HGB) on the raw columns* | *0.4561* |

**Interpretation:**
- Every non-linear version beats the raw linear model by **0.014–0.019**, which confirms the relationships aren't straight lines.
- Polynomial and spline features perform best for logistic regression.
- The **tree model still scores higher (0.456) with no transformation at all**, because it learns non-linear shapes by itself.
- **Decision:** the final tree model doesn't need these transformations. Polynomial or spline features would be used with a linear model.

**Your code**

```python
NL_COLS = ['max_seats', 'zones', 'workstations', 'utility_rooms', 'review_count', 'score_overall',
           'open_slots_d', 'min_term_days']
nl_tr = raw_tr[NL_COLS].clip(upper=raw_tr[NL_COLS].quantile(0.99), axis=1)
nl_va = raw_va[NL_COLS].clip(upper=raw_tr[NL_COLS].quantile(0.99), axis=1)

print('\nQ3 - linear (Pearson) vs rank (Spearman) correlation with the tier:')
print(pd.DataFrame({'pearson': nl_tr.corrwith(y_tr), 'spearman': nl_tr.corrwith(y_tr, method='spearman')}).round(3).to_string())


def lr_score(transform, name):
    """Logistic regression on the 8 numeric columns, with one way of representing them."""
    model = make_pipeline(SimpleImputer(strategy='median'), *transform, LogisticRegression(max_iter=2000))
    model.fit(nl_tr, y_tr)
    score = f1_score(y_va, model.predict(nl_va), average='macro')
    results[f'Q3 LogReg: {name}'] = score
    print(f'  LogReg {name:40} macro F1 {score:.4f}')


print('Q3 - logistic regression with different representations of the same 8 columns:')
lr_score([StandardScaler()], 'raw (linear)')
lr_score([PolynomialFeatures(degree=2, include_bias=False), StandardScaler()], 'polynomial degree 2')
lr_score([KBinsDiscretizer(n_bins=10, encode='onehot', strategy='quantile', subsample=None)], 'binning (10 quantile bins)')
lr_score([SplineTransformer(n_knots=6, degree=3), StandardScaler()], 'splines (6 knots)')
print('Q3 - tree model on the same 8 raw columns (learns non-linear shapes itself):')
evaluate(nl_tr, nl_va, 'Q3 HGB on the same 8 raw columns')

fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, col in zip(axes, ['max_seats', 'zones', 'review_count', 'open_slots_d']):
    bins = pd.qcut(nl_tr[col].rank(method='first'), 10, labels=False)
    grp = pd.DataFrame({'x': nl_tr[col], 'y': y_tr}).groupby(bins)
    ax.plot(grp['x'].median(), grp['y'].mean(), color=BLUE, marker='o', linewidth=2)
    ax.set_title(col, loc='left')
    ax.set_xlabel('Median value in each decile')
axes[0].set_ylabel('Mean price tier')
save(fig, 'm3_q3_1_nonlinear.png')
```

---

## Q4. Capturing feature interactions

**Your answer**

**Interactions found** (Figure Q4.1):
- **Bedrooms × metro.** Going from 1 to 4 bedrooms raises the mean tier from 1.17 to 2.93 (**+1.76**) in cheap MTR-07, but only from 2.96 to 3.82 (**+0.86**) in expensive MTR-09.
- **Minimum stay × metro.** Monthly-minimum listings are cheaper in every metro, but by different amounts: −0.50 in MTR-03 and −1.58 in MTR-05.
- **Seats × access type.** Whole units are pricier than private rooms at every seat count, with roughly parallel lines. This is mostly an additive effect.

**Features created:** `seats_x_zone_level` and `bedrooms_x_zone_level` (size × the neighbourhood's price level, `zone_te`), `monthly_min_x_zone_level`, `seats_x_whole_unit`, `bedrooms_x_whole_unit`, and `facilities_x_seats`.

**With vs without the interaction features:**

| Model | Without | With | Change |
|---|---|---|---|
| Tree model (HGB, all base features) | 0.6853 | 0.6870 | +0.0017 |
| Logistic regression (size + zone level) | 0.5373 | **0.5754** | **+0.0381** |

**Interpretation:**
- **A linear model gains a lot (+0.038):** it can't learn "the size effect depends on the area" by itself, so the product features give it that ability directly.
- **The tree model gains a little (+0.002):** trees learn interactions by splitting on one feature and then another, but the explicit products still help.
- The size × zone-level interactions ended up **4th and 5th** in the final permutation ranking (Q8), and 5 of the 6 were kept.

**Your code**

```python
print('\nQ4 - effect of bedrooms on the tier depends on the metro (mean tier):')
look = raw_tr.assign(tier=y_tr, zones_c=raw_tr['zones'].clip(upper=4))
print(look[look['metro'].isin(['MTR-07', 'MTR-09'])].groupby(['zones_c', 'metro'])['tier'].mean().unstack().round(2).to_string())
print('Q4 - effect of a monthly minimum stay, by metro (mean tier):')
monthly = raw_tr['min_term_days'] >= 28
print(look.assign(monthly=monthly).groupby(['metro', 'monthly'])['tier'].mean().unstack().round(2).head(6).to_string())


def interaction_features(df, zone_te):
    f = pd.DataFrame(index=df.index)
    whole = (df['access_type'] == 'whole_unit').astype(int)
    monthly = (df['min_term_days'] >= 28).astype(int)
    f['seats_x_whole_unit'] = df['max_seats'] * whole
    f['bedrooms_x_whole_unit'] = df['zones'] * whole
    f['seats_x_zone_level'] = df['max_seats'] * zone_te             # size effect depends on how pricey the area is
    f['bedrooms_x_zone_level'] = df['zones'] * zone_te
    f['monthly_min_x_zone_level'] = monthly * zone_te                # monthly discount depends on the area
    f['facilities_x_seats'] = df['facilities'].fillna('[]').str.count(r'FCL-\d+') * df['max_seats']
    return f


q4_tr = interaction_features(raw_tr, Xb_tr['zone_te'])
q4_va = interaction_features(raw_va, Xb_va['zone_te'])
print('Q4 - tree model with and without interaction features:')
evaluate(pd.concat([Xb_tr, q4_tr], axis=1), pd.concat([Xb_va, q4_va], axis=1), 'Base + Q4 interaction features')

# A linear model cannot learn interactions by itself, so test them there too
lin_cols = ['max_seats', 'zones', 'zone_te']
lin = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000))
for name, a, b in [('without interactions', Xb_tr[lin_cols], Xb_va[lin_cols]),
                   ('with interactions', pd.concat([Xb_tr[lin_cols], q4_tr], axis=1), pd.concat([Xb_va[lin_cols], q4_va], axis=1))]:
    lin.fit(a, y_tr)
    results[f'Q4 LogReg {name}'] = f1_score(y_va, lin.predict(b), average='macro')
    print(f'  LogReg (size + zone level) {name:25} macro F1 {results[f"Q4 LogReg {name}"]:.4f}')

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
t = look[look['metro'].isin(['MTR-07', 'MTR-09'])].groupby(['zones_c', 'metro'])['tier'].mean().unstack()
for metro, color in [('MTR-07', BLUE), ('MTR-09', ORANGE)]:
    axes[0].plot(t.index, t[metro], marker='o', linewidth=2, color=color, label=metro)
axes[0].set_xlabel('Bedrooms (4 = 4 or more)')
axes[0].set_ylabel('Mean price tier')
axes[0].set_title('Bedroom effect differs by metro', loc='left')
axes[0].legend(frameon=False)
s = look[look['access_type'].isin(['whole_unit', 'private_zone'])].assign(seats=lambda d: d['max_seats'].clip(upper=8))
t2 = s.groupby(['seats', 'access_type'])['tier'].mean().unstack()
for col, color in [('whole_unit', BLUE), ('private_zone', ORANGE)]:
    axes[1].plot(t2.index, t2[col], marker='o', linewidth=2, color=color, label=col)
axes[1].set_xlabel('Seats (8 = 8 or more)')
axes[1].set_title('Seats effect by access type', loc='left')
axes[1].legend(frameon=False)
save(fig, 'm3_q4_1_interactions.png')
```

---

## Q5. Feature extraction from other complex data types

**Your answer**

| Data type | Column(s) | Features extracted | How they help |
|---|---|---|---|
| **Dates** | Review and snapshot dates | `years_since_first_review`, `days_since_last_review`, **`review_span_days`** (last − first, median 612 days), `snapshot_month`, `snapshot_length_days`, `has_reviews` | How established and how recently active a listing is |
| **List** | `facilities` | **125 amenity flags** (codes in ≥ 1% of listings), `facility_count`, `rare_facility_count` (amenities found in under 10% of listings) | Which amenities and how many: more amenities means a higher tier |
| **Geography** | `geo_lat`, `geo_lon`, `metro` | `dist_from_centre`, `dlat_from_centre`, `dlon_from_centre` (direction within the city), **`local_density`** (listings in the same ~1 km cell, median 52) | Centrality and how busy the area is; positions comparable across metros |
| **Text** | `space_class` names such as "Premium Unit" | **31 word flags** (`premium`, `prime`, `studio`, `loft`, …) | Shared words across the 131 type names |

**Effect of each type** (added to the base model, Figure Q5.1):

| Added | Features | Validation macro F1 | Change |
|---|---|---|---|
| Base | 24 | 0.6853 | n/a |
| + Dates | 30 | 0.6904 | +0.0051 |
| + Facilities list | 152 | **0.6953** | **+0.0100** |
| + Geography | 28 | 0.6885 | +0.0032 |
| + space_class words | 55 | 0.6843 | −0.0010 |
| **+ All extracted features** | 193 | **0.7079** | **+0.0226** |

**Interpretation:**
- **The amenity list helps most**, because it adds information that wasn't in the model at all.
- **Combined, the four types add +0.023,** more than the sum of the individual gains, because the features complement each other.
- **The `space_class` words don't help.** `space_class` is already a feature, so the words only repeat its information. They were removed in selection (Q8).
- **A surprise:** the "premium-sounding" names (Premium, Prime, Elevated, Boutique) have a *lower* mean tier (1.89 vs 2.66). The names are disguised, so they don't carry their everyday meaning.

**Your code**

```python
def date_features(df):
    first, last = pd.to_datetime(df['first_review_date']), pd.to_datetime(df['last_review_date'])
    start, end = pd.to_datetime(df['snapshot_start_date']), pd.to_datetime(df['snapshot_end_date'])
    f = pd.DataFrame(index=df.index)
    f['has_reviews'] = first.notna().astype(int)
    f['years_since_first_review'] = (REF_DATE - first).dt.days / 365.25
    f['days_since_last_review'] = (REF_DATE - last).dt.days
    f['review_span_days'] = (last - first).dt.days                       # how long the listing has been reviewed
    f['snapshot_month'] = start.dt.month
    f['snapshot_length_days'] = (end - start).dt.days
    return f


fcl_vec = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01).fit(raw_tr['facilities'].fillna('[]'))
code_share = pd.Series(np.asarray(fcl_vec.transform(raw_tr['facilities'].fillna('[]')).mean(axis=0)).ravel(),
                       index=fcl_vec.get_feature_names_out())
rare_codes = code_share[code_share < 0.10].index                       # amenities found in under 10% of listings


def list_features(df):
    lists = df['facilities'].fillna('[]')
    multi = pd.DataFrame(fcl_vec.transform(lists).toarray(), index=df.index,
                         columns=['fcl_' + c for c in fcl_vec.get_feature_names_out()])
    f = pd.DataFrame(index=df.index)
    f['facility_count'] = lists.str.count(r'FCL-\d+')
    f['rare_facility_count'] = multi[['fcl_' + c for c in rare_codes]].sum(axis=1)   # distinctive amenities
    return pd.concat([f, multi], axis=1)


centres = raw_tr.groupby('metro')[['geo_lat', 'geo_lon']].median()          # learned on training rows
cell = lambda df: df['metro'] + '_' + (df['geo_lat'] * 100).round().astype(str) + '_' + (df['geo_lon'] * 100).round().astype(str)
cell_counts = cell(raw_tr).value_counts()                                     # listings per ~1 km cell (train)


def geo_features(df):
    c = centres.reindex(df['metro'])
    f = pd.DataFrame(index=df.index)
    f['dlat_from_centre'] = df['geo_lat'].values - c['geo_lat'].values
    f['dlon_from_centre'] = df['geo_lon'].values - c['geo_lon'].values
    f['dist_from_centre'] = np.sqrt(f['dlat_from_centre'] ** 2 + f['dlon_from_centre'] ** 2)
    f['local_density'] = cell(df).map(cell_counts).fillna(0)                  # how many listings are nearby
    return f


word_vec = CountVectorizer(binary=True, min_df=50).fit(raw_tr['space_class'].fillna(''))


def text_features(df):
    words = pd.DataFrame(word_vec.transform(df['space_class'].fillna('')).toarray(), index=df.index,
                         columns=['word_' + w for w in word_vec.get_feature_names_out()])
    return words


print('\nQ5 - space_class words kept:', list(word_vec.get_feature_names_out()))
print('Q5 - review_span_days median: %.0f | local_density median: %.0f'
      % (date_features(raw_tr)['review_span_days'].median(), geo_features(raw_tr)['local_density'].median()))
print('Q5 - mean tier by premium/luxury words in space_class:',
      y_tr.groupby(raw_tr['space_class'].str.contains('Premium|Prime|Elevated|Boutique', na=False)).mean().round(2).to_dict())

q5 = {'dates': date_features, 'facilities list': list_features, 'geography': geo_features, 'space_class text': text_features}
q5_tr = {k: f(raw_tr) for k, f in q5.items()}
q5_va = {k: f(raw_va) for k, f in q5.items()}
print('Q5 - adding each type of extracted feature to the base:')
q5_scores = {}
for k in q5:
    q5_scores[k] = evaluate(pd.concat([Xb_tr, q5_tr[k]], axis=1), pd.concat([Xb_va, q5_va[k]], axis=1), f'Base + Q5 {k}')[0]
evaluate(pd.concat([Xb_tr] + list(q5_tr.values()), axis=1), pd.concat([Xb_va] + list(q5_va.values()), axis=1), 'Base + Q5 all extracted features')

fig, ax = plt.subplots(figsize=(8, 3.4))
names = list(q5_scores)
ax.bar(['base'] + names, [results['Base: cleaned original features']] + [q5_scores[n] for n in names],
       color=[GREY] + [BLUE] * len(names), width=0.6)
for i, v in enumerate([results['Base: cleaned original features']] + [q5_scores[n] for n in names]):
    ax.text(i, v + 0.001, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
ax.set_ylim(min(q5_scores.values()) - 0.02, max(q5_scores.values()) + 0.01)
ax.set_ylabel('Validation macro F1')
ax.set_title('Base model + each type of extracted feature', loc='left')
save(fig, 'm3_q5_1_extracted_features.png')
```

---

## Q6. Group-based feature engineering

**Your answer**

**Groups used:**
- the **neighbourhood**, a `metro` + `zone` key, which is the strongest location unit
- **metro × access type**, because price levels differ by city and by type of space

**Features created:**

| Feature | Statistic | Spearman with tier |
|---|---|---|
| `metro_access_te` | Mean tier of the metro × access-type group (**out-of-fold**) | **0.624** |
| `seats_vs_zone_median` | Listing's seats − median seats in its zone | **0.371** |
| `zone_median_seats` | Median seats in the zone | 0.226 |
| `zone_mean_reviews` | Mean review count in the zone | 0.173 |
| `zone_listings` | Number of listings in the zone | 0.064 |
| `zone_std_seats` | Spread of seats in the zone | 0.063 |

**Listings bigger than their neighbours are pricier** (Figure Q6.1).

**How leakage is prevented:**
- **Every statistic is computed on the training rows only,** then mapped to validation (and test) by group key. Validation rows never contribute to the statistics they receive.
- **The target-based feature (`metro_access_te`) uses cross-fitting:** `TargetEncoder.fit_transform` splits the training rows into folds and encodes each row using only the *other* folds, so a row's own tier never enters its own value. Validation is encoded with `transform` only.
- **Unseen groups** (zones not in the training rows) get the median of the group statistics, a neutral value.

**Effect:** macro F1 **0.6853 → 0.6858 (+0.0005)**. The features are strongly related to the tier, but they overlap with what the model already has: `metro_access_te` with `metro`, `access_type` and `zone_te`, and `seats_vs_zone_median` with `max_seats`. Even so, `metro_access_te` ranked **2nd** in the final permutation importance (Q8) and was kept, together with `zone_listings` and `zone_median_seats`.

**Your code**

```python
def group_key(df):
    return df['metro'] + '_' + df['zone']


group_stats = raw_tr.assign(key=group_key(raw_tr)).groupby('key').agg(
    zone_listings=('max_seats', 'size'),
    zone_median_seats=('max_seats', 'median'),
    zone_std_seats=('max_seats', 'std'),
    zone_mean_reviews=('review_count', 'mean'))
global_stats = group_stats.median()
metro_access_te = TargetEncoder(target_type='continuous', random_state=42)   # out-of-fold target mean per metro x access type


def group_features(df, is_train):
    f = group_stats.reindex(group_key(df)).set_axis(df.index)
    f = f.fillna(global_stats)                                                  # unseen zones -> typical value
    f['seats_vs_zone_median'] = df['max_seats'] - f['zone_median_seats']        # bigger or smaller than neighbours
    metro_access = (df['metro'] + '_' + df['access_type']).to_frame('metro_access')
    f['metro_access_te'] = (metro_access_te.fit_transform(metro_access, y_tr) if is_train
                            else metro_access_te.transform(metro_access)).ravel()
    return f


q6_tr, q6_va = group_features(raw_tr, True), group_features(raw_va, False)
print('\nQ6 - Spearman of group features with the tier:')
print(q6_tr.corrwith(y_tr, method='spearman').round(3).to_string())
print('Q6 - model with and without group features:')
evaluate(pd.concat([Xb_tr, q6_tr], axis=1), pd.concat([Xb_va, q6_va], axis=1), 'Base + Q6 group features')

fig, ax = plt.subplots(figsize=(7, 3.6))
bins = pd.qcut(q6_tr['seats_vs_zone_median'].clip(-4, 6), 7, duplicates='drop')
m = y_tr.groupby(bins, observed=True).mean()
ax.plot(range(len(m)), m.values, color=BLUE, marker='o', linewidth=2)
ax.set_xticks(range(len(m)))
ax.set_xticklabels([f'{iv.left:.0f} to {iv.right:.0f}' for iv in m.index], fontsize=8)
ax.set_xlabel('Seats minus the median seats in the same zone')
ax.set_ylabel('Mean price tier')
ax.set_title('Listings bigger than their neighbours are pricier', loc='left')
save(fig, 'm3_q6_1_group_feature.png')
```

---

## Q7. Identifying and handling redundant features

**Your answer**

**Method:**
- Compute Spearman correlations between all 49 numeric candidates (the original columns plus every new feature from Q2–Q6, except the amenity flags).
- For every pair with |ρ| ≥ 0.90, **drop the feature with the weaker link to the tier**.

**Redundant pairs found** (Figure Q7.1):

| Pair | \|ρ\| | Kept | Removed |
|---|---|---|---|
| `operator_metro_private` ~ `private_share_of_portfolio` | 0.951 | `private_share_of_portfolio` | `operator_metro_private` |
| `min_term_days` ~ `snapshot_length_days` | 0.910 | `min_term_days` | `snapshot_length_days` |

The 20 redundant original columns were already removed in Milestone 2, so few strong pairs remain.

**Before vs after:**

| Feature set | Features | Validation macro F1 |
|---|---|---|
| All features (no amenity flags) | 54 | 0.6976 |
| After removing redundant ones | 52 | 0.6946 |

Removing the two features cost **0.003**, so they weren't fully redundant for the tree model: even at ρ ≈ 0.9, each still adds some detail. Removing them was kept as the cleaner choice, and the selection step (Q8) then decides the final set by validation performance, not correlation alone.

**How redundancy affects different models:**
- **Tree models:** prediction is barely affected, but importance is *split* between correlated features, so each looks less important than it is.
- **Linear and logistic regression:** correlated features make coefficients unstable and hard to interpret (multicollinearity). Removing them or using L2 regularisation helps.
- **KNN and distance-based models:** duplicated information counts twice in the distance, distorting it.
- **Naive Bayes:** assumes independent features, so redundancy breaks its assumption directly.

**Your code**

```python
all_tr = pd.concat([Xb_tr, q2_tr, q4_tr, q5_tr['dates'], q5_tr['geography'], q6_tr,
                    q5_tr['facilities list'][['facility_count', 'rare_facility_count']]], axis=1)
all_va = pd.concat([Xb_va, q2_va, q4_va, q5_va['dates'], q5_va['geography'], q6_va,
                    q5_va['facilities list'][['facility_count', 'rare_facility_count']]], axis=1)
all_tr = all_tr.loc[:, ~all_tr.columns.duplicated()]
all_va = all_va[all_tr.columns]

num_part = all_tr.drop(columns=CAT_COLS)
corr = num_part.corr(method='spearman').abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(ascending=False)
strong = pairs[pairs >= 0.90]
print('\nQ7 - pairs with |Spearman| >= 0.90:')
print(strong.round(3).to_string())

# For each strong pair, drop the feature with the weaker link to the target
target_corr = num_part.corrwith(y_tr, method='spearman').abs()
to_drop = set()
for a, b in strong.index:
    if a in to_drop or b in to_drop:
        continue
    to_drop.add(a if target_corr[a] < target_corr[b] else b)
print('Q7 - dropped:', sorted(to_drop))
print('Q7 - model before and after removing redundant features:')
evaluate(all_tr, all_va, 'All features (base + Q2 + Q4 + Q5 + Q6, no multi-hot)')
reduced_cols = [c for c in all_tr.columns if c not in to_drop]
evaluate(all_tr[reduced_cols], all_va[reduced_cols], 'All features after removing redundant ones')

fig, ax = plt.subplots(figsize=(9, 4.2))
top = strong.head(12).iloc[::-1]
ax.barh([f'{a}  ~  {b}' for a, b in top.index], top.values, color=BLUE, height=0.6)
ax.set_xlim(0.85, 1.0)
ax.set_xlabel('|Spearman correlation|')
ax.grid(axis='y', visible=False)
ax.set_title('Most strongly related feature pairs', loc='left')
save(fig, 'm3_q7_1_redundant_pairs.png')
```

---

## Q8. Comparison of feature selection methods

**Your answer**

**Candidates:** 209 features: the 52 kept after Q7, plus the 125 amenity flags and 31 `space_class` word flags.

**Methods compared:**
- **Filter: mutual information.** Scores each feature on its own against the tier, without a model. It's fast, but it ignores interactions and overlap between features.
- **Model-based: permutation importance.** Train the model, shuffle one feature at a time, and measure the drop in macro F1. It reflects how the model actually uses each feature, including interactions.

**Results: validation macro F1 for the top-k features** (Figure Q8.1):

| k | Mutual information | Permutation importance |
|---|---|---|
| 10 | 0.6026 | **0.6576** |
| 20 | 0.6263 | **0.6885** |
| 40 | 0.6809 | **0.6945** |
| 60 | 0.6826 | **0.7004** |
| 209 (all) | 0.7021 | 0.7021 |

**Comparison:**
- **Permutation importance is better at every size.** Its top 20 (0.689) beats mutual information's top 60 (0.683).
- **Mutual information favours redundant features.** Its top 10 includes `geo_lat`, `geo_lon`, `zone_te` and several zone statistics, which all describe location.
- **Permutation importance picks complementary features:** `min_term_days`, which mutual information ranks low because its effect only appears together with the metro, then `metro_access_te`, `metro`, the size × zone interactions, `open_slots_a`, `dist_from_centre` and an amenity flag.
- **71 of the 209 features have zero or negative permutation importance,** so they don't help the model.

**Choosing the number of features:**
- **Rule:** keep the **smallest k within 0.002 of the best score**.
- **Result: k = 60** from permutation importance, scoring 0.7004 against 0.7021 for all 209. That's a **71% smaller feature set for −0.0017**, a simpler and faster model with almost no loss.

**Preventing leakage:**
- The rankings are computed **only on the training sample**, using an inner 75/25 split inside it. The ranking model is trained on the inner 75%, and its importance is measured on the inner 25%.
- **The validation set isn't used for ranking.** It's only used to score the top-k sets and choose k. Strictly, choosing k on validation uses it lightly, so cross-validation inside the training data would be the stricter option.

**Your code**

```python
# Full candidate set = de-duplicated features + facility multi-hot + space_class words
cand_tr = pd.concat([all_tr[reduced_cols], q5_tr['facilities list'].drop(columns=['facility_count', 'rare_facility_count']),
                     q5_tr['space_class text']], axis=1)
cand_va = pd.concat([all_va[reduced_cols], q5_va['facilities list'].drop(columns=['facility_count', 'rare_facility_count']),
                     q5_va['space_class text']], axis=1)

# Selection uses ONLY the training sample: an inner split inside it, never the validation set
in_tr, in_va, yin_tr, yin_va = train_test_split(cand_tr, y_tr, test_size=0.25, random_state=0, stratify=y_tr)

# Filter method: mutual information (no model)
mi = pd.Series(mutual_info_classif(in_tr.fillna(-1), yin_tr, discrete_features=[c in CAT_COLS for c in in_tr.columns],
                                   random_state=42), index=in_tr.columns).sort_values(ascending=False)

# Model-based method: permutation importance of a model trained on the inner split
inner_model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=42,
                                             categorical_features=[c in CAT_COLS for c in in_tr.columns]).fit(in_tr, yin_tr)
perm = permutation_importance(inner_model, in_va, yin_va, scoring='f1_macro', n_repeats=2, random_state=42, n_jobs=1)
perm_rank = pd.Series(perm.importances_mean, index=in_tr.columns).sort_values(ascending=False)

print('\nQ8 - top 10 by mutual information:', list(mi.index[:10]))
print('Q8 - top 10 by permutation importance:', list(perm_rank.index[:10]))
print('Q8 - features with permutation importance <= 0:', int((perm_rank <= 0).sum()), 'of', len(perm_rank))

ks = [10, 20, 40, 60, len(cand_tr.columns)]
curve = {'Mutual information': [], 'Permutation importance': []}
print('Q8 - validation macro F1 for the top-k features of each method:')
for k in ks:
    for method, rank in [('Mutual information', mi), ('Permutation importance', perm_rank)]:
        cols = list(rank.index[:k])
        curve[method].append(evaluate(cand_tr[cols], cand_va[cols], f'Q8 {method} top {k}')[0])

fig, ax = plt.subplots(figsize=(8, 3.8))
for (method, scores), color in zip(curve.items(), [ORANGE, BLUE]):
    ax.plot(ks, scores, marker='o', linewidth=2, color=color, label=method)
ax.set_xlabel('Number of features kept')
ax.set_ylabel('Validation macro F1')
ax.set_title('Feature selection: performance vs number of features', loc='left')
ax.legend(frameon=False)
save(fig, 'm3_q8_1_selection_curve.png')

# Keep the SMALLEST k whose score is within 0.002 of the best: nearly the same accuracy, far fewer features
perm_scores = curve['Permutation importance']
best_k = min(k for k, s in zip(ks, perm_scores) if s >= max(perm_scores) - 0.002)
selected = list(perm_rank.index[:best_k])
print('Q8 - chosen: permutation importance top', best_k, '(smallest k within 0.002 of the best score)')
pd.DataFrame({'feature': selected, 'permutation_importance': perm_rank[selected].round(5).values,
              'mutual_info': mi[selected].round(4).values}).to_csv(os.path.join(FIG_DIR, 'm3_selected_features.csv'), index=False)
```

---

## Q9. Dimensionality reduction

**Your answer**

**Feature selection vs dimensionality reduction:**
- **Feature selection** keeps a *subset of the original features*. They keep their meaning and can be interpreted.
- **Dimensionality reduction (PCA)** creates *new features*, the principal components, as weighted combinations of **all** original features. It compresses correlated information into fewer columns, but each component mixes many features, so the meaning is lost.

**PCA setup:**
- Fitted on the **204 numeric candidates**: median-imputed and standardised, because PCA depends on scale.
- Fitted **on training rows only**, then applied to validation.
- The 5 categorical columns were kept as they are, since PCA needs numeric input.

**Choosing the number of components** (Figure Q9.1):
- **132 components** keep 90% of the variance, and **153** keep 95%.
- The variance is spread thinly: it takes 132 components to reach 90%, because most features, especially the amenity flags, are only weakly correlated. **PCA can't compress this data much.**

**Comparison:**

| Representation | Features | Validation macro F1 |
|---|---|---|
| Original candidates | 209 | **0.7021** |
| **Selected** (permutation importance top 60) | **60** | **0.7004** |
| PCA, 90% variance (+ 5 categorical) | 137 | 0.6554 |
| PCA, 95% variance (+ 5 categorical) | 158 | 0.6545 |

**Decision: feature selection is more suitable here.**
- PCA scores **0.047 lower** while still using more than twice as many columns as the selected set.
- PCA maximises *variance*, not relevance to the price tier, so it keeps noise and can blur strong signals such as `min_term_days`.
- Trees split best on meaningful individual features, and rotated components break the thresholds they rely on, such as "monthly minimum ≥ 28 days".
- Selection also keeps the features **interpretable**.

**Your code**

```python
pca_input_cols = [c for c in cand_tr.columns if c not in CAT_COLS]
pca_prep = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit(cand_tr[pca_input_cols])
Z_tr, Z_va = pca_prep.transform(cand_tr[pca_input_cols]), pca_prep.transform(cand_va[pca_input_cols])
pca_full = PCA(random_state=42).fit(Z_tr)                                   # fitted on training rows only
cum = np.cumsum(pca_full.explained_variance_ratio_)
n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
print(f'\nQ9 - {len(pca_input_cols)} numeric features -> components for 90% variance: {n90}, 95%: {n95}')

for n in [n90, n95]:
    pca = PCA(n_components=n, random_state=42).fit(Z_tr)
    P_tr = pd.DataFrame(pca.transform(Z_tr), index=cand_tr.index).add_prefix('pc_')
    P_va = pd.DataFrame(pca.transform(Z_va), index=cand_va.index).add_prefix('pc_')
    evaluate(pd.concat([P_tr, cand_tr[CAT_COLS]], axis=1), pd.concat([P_va, cand_va[CAT_COLS]], axis=1),
             f'Q9 PCA {n} components (+ 5 categorical codes)')
print('Q9 - comparison: original', round(results[f'Q8 Permutation importance top {len(cand_tr.columns)}'], 4),
      '| selected', round(results[f'Q8 Permutation importance top {best_k}'], 4))

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(range(1, len(cum) + 1), cum, color=BLUE, linewidth=2)
for n, lab in [(n90, '90%'), (n95, '95%')]:
    ax.axvline(n, color=GREY, linestyle='--', linewidth=1)
    ax.text(n + 1, 0.5, f'{lab}: {n} components', color=GREY)
ax.set_xlabel('Number of principal components')
ax.set_ylabel('Cumulative explained variance')
ax.set_title('PCA on the scaled numeric features', loc='left')
save(fig, 'm3_q9_1_pca_variance.png')
```

---

## Q10. Final feature set and model performance

**Your answer**

**Final feature set: 60 features**, chosen by permutation importance (Q8):

| Source | Kept | Features |
|---|---|---|
| Original columns (base) | 18 of 24 | `min_term_days`, `metro`, `zone_te`, `open_slots_a`, `open_slots_d`, `space_class`, `utility_rooms`, `score_overall`, `score_access`, `operator_portfolio_size`, `reviews_per_month`, `review_count`, `compliance_status`, `operator_class`, `operator_platform_age_years`, `operator_certified`, `geo_lat`, `geo_lon` |
| Q2 combinations | 4 of 6 | `total_rooms`, `short_vs_year_availability`, `seats_per_bedroom`, `baths_per_bedroom` |
| Q4 interactions | 5 of 6 | `seats_x_zone_level`, `bedrooms_x_zone_level`, `monthly_min_x_zone_level`, `facilities_x_seats`, `bedrooms_x_whole_unit` |
| Q5 dates | 4 of 6 | `days_since_last_review`, `years_since_first_review`, `review_span_days`, `snapshot_month` |
| Q5 geography | 4 of 4 | `dist_from_centre`, `local_density`, `dlat_from_centre`, `dlon_from_centre` |
| Q5 amenities | 22 of 127 | `facility_count` + 21 amenity flags (`fcl_FCL-141`, `-069`, `-112`, `-037`, `-135`, `-029`, `-091`, `-043`, `-089`, `-138`, `-019`, `-030`, `-096`, `-114`, `-104`, `-080`, `-055`, `-042`, `-039`, `-082`, `-062`) |
| Q5 space_class words | 0 of 31 | None, because they repeat `space_class` |
| Q6 group features | 3 of 6 | `metro_access_te`, `zone_listings`, `zone_median_seats` |

**Removed from the base:** `max_seats`, `zones`, `workstations`, `access_type` and `max_term_days`, whose information is carried by the size × zone-level interactions and `metro_access_te`, plus `operator_metro_private`, which was redundant (Q7).

**Before vs after** (same model, same validation set, same metric, **full training split** of 222,904 rows):

| Feature set | Features | Validation macro F1 |
|---|---|---|
| Base (cleaned original columns) | 24 | 0.6954 |
| **Final feature set** | **60** | **0.7110** |
| **Improvement** | | **+0.0156** |

**What contributed most** (gain over the base, 80k sample, Figure Q10.1):
1. **Feature extraction from complex types (Q5): +0.0226 combined**, led by the amenity list (+0.010), then dates (+0.005) and geography (+0.003).
2. **Interaction features (Q4): +0.0017**, and two of them rank among the top 5 features.
3. **Feature selection (Q8):** it cut the features by 71% (209 → 60) for only −0.0017, giving a simpler and faster model.
4. Combinations (Q2) and group features (Q6) added little on their own (+0.0005 each), but their best features (`metro_access_te`, `total_rooms`) survived selection.

**Summary:** the biggest gains came from **turning unusable columns into features** (amenities, dates, location within a city) and from **interactions between size and location**. Most other new features overlapped with information the tree model could already find. For comparison, the tuned gradient-boosting model from Milestone 1 scored 0.735 on validation. These features now give a stronger starting point for tuning the model in the next milestone.

**Your code**

```python
print('\nQ10 - final comparison on the FULL training split (', len(raw_tr_full), 'rows):')
Xb_full, Xb_va_full = base_features(raw_tr_full, raw_va, y_tr_full)


def final_features(tr_raw, va_raw, y_train, Xb_tr_, Xb_va_):
    """Rebuild every engineered feature with statistics learned from this training set."""
    global fcl_vec, rare_codes, centres, cell_counts, word_vec, group_stats, global_stats, y_tr
    y_backup = y_tr
    y_tr = y_train
    fcl_vec = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01).fit(tr_raw['facilities'].fillna('[]'))
    share = pd.Series(np.asarray(fcl_vec.transform(tr_raw['facilities'].fillna('[]')).mean(axis=0)).ravel(),
                      index=fcl_vec.get_feature_names_out())
    rare_codes = share[share < 0.10].index                          # recomputed for this training set
    centres = tr_raw.groupby('metro')[['geo_lat', 'geo_lon']].median()
    cell_counts = cell(tr_raw).value_counts()
    word_vec = CountVectorizer(binary=True, min_df=50).fit(tr_raw['space_class'].fillna(''))
    group_stats = tr_raw.assign(key=group_key(tr_raw)).groupby('key').agg(
        zone_listings=('max_seats', 'size'), zone_median_seats=('max_seats', 'median'),
        zone_std_seats=('max_seats', 'std'), zone_mean_reviews=('review_count', 'mean'))
    global_stats = group_stats.median()
    parts = []
    for df, Xb, is_train in [(tr_raw, Xb_tr_, True), (va_raw, Xb_va_, False)]:
        parts.append(pd.concat([Xb, combo_features(df), interaction_features(df, Xb['zone_te']), date_features(df),
                                list_features(df), geo_features(df), text_features(df), group_features(df, is_train)], axis=1))
    y_tr = y_backup
    tr, va = parts
    tr = tr.loc[:, ~tr.columns.duplicated()]
    keep = [c for c in selected if c in tr.columns]
    return tr[keep], va.loc[:, ~va.columns.duplicated()][keep]


Xf_full, Xf_va_full = final_features(raw_tr_full, raw_va, y_tr_full, Xb_full, Xb_va_full)
base_score = evaluate(Xb_full, Xb_va_full, 'Q10 Base features (full training split)', y_train=y_tr_full)[0]
final_score = evaluate(Xf_full, Xf_va_full, 'Q10 Final feature set (full training split)', y_train=y_tr_full)[0]
print(f'Q10 - improvement: {final_score - base_score:+.4f} macro F1 | features {Xb_full.shape[1]} -> {Xf_full.shape[1]}')

contrib = {k.replace('Base + ', ''): v - results['Base: cleaned original features'] for k, v in results.items()
           if k.startswith('Base + ')}
print('Q10 - gain of each technique over the base (80k sample):')
for k, v in sorted(contrib.items(), key=lambda kv: -kv[1]):
    print(f'  {k:40} {v:+.4f}')

fig, ax = plt.subplots(figsize=(9, 4))
items = sorted(contrib.items(), key=lambda kv: kv[1])
ax.barh([k for k, _ in items], [v for _, v in items], color=[BLUE if v >= 0 else ORANGE for _, v in items], height=0.6)
for i, (_, v) in enumerate(items):
    ax.text(max(v, 0) + 0.0004, i, f'{v:+.4f}', va='center', ha='left', fontsize=8)   # label to the right of the bar or of zero
ax.axvline(0, color=GREY, linewidth=1)
ax.set_xlabel('Change in validation macro F1 vs base (80k training sample)')
ax.grid(axis='y', visible=False)
ax.set_title(f'Contribution of each technique  |  full data: base {base_score:.4f} -> final {final_score:.4f}', loc='left')
save(fig, 'm3_q10_1_contributions.png')

pd.Series(results).round(4).to_csv(os.path.join(FIG_DIR, 'm3_results.csv'))
print('\nFigures saved to', FIG_DIR)
```

---

# Figures

### Figures for Q1. Feature engineering plan
No figure. The limitations are in the Q1 table.

### Figures for Q2. Features from existing columns
**Figure Q2.1: Mean price tier across quantile bins of three combination features**

![Figure Q2.1](figures/m3_q2_1_combination_features.png)

### Figures for Q3. Capturing non-linear relationships
**Figure Q3.1: Mean price tier by decile of four numeric features, showing non-linear shapes**

![Figure Q3.1](figures/m3_q3_1_nonlinear.png)

### Figures for Q4. Capturing feature interactions
**Figure Q4.1: The bedroom effect depends on the metro (left); the seats effect by access type (right)**

![Figure Q4.1](figures/m3_q4_1_interactions.png)

### Figures for Q5. Feature extraction from complex data types
**Figure Q5.1: Validation macro F1 when each type of extracted feature is added to the base**

![Figure Q5.1](figures/m3_q5_1_extracted_features.png)

### Figures for Q6. Group-based feature engineering
**Figure Q6.1: Mean price tier by how much bigger a listing is than its neighbourhood's median**

![Figure Q6.1](figures/m3_q6_1_group_feature.png)

### Figures for Q7. Identifying and handling redundant features
**Figure Q7.1: Most strongly correlated feature pairs (|Spearman|)**

![Figure Q7.1](figures/m3_q7_1_redundant_pairs.png)

### Figures for Q8. Comparison of feature selection methods
**Figure Q8.1: Validation macro F1 vs number of features kept, for mutual information and permutation importance**

![Figure Q8.1](figures/m3_q8_1_selection_curve.png)

### Figures for Q9. Dimensionality reduction
**Figure Q9.1: Cumulative explained variance of PCA on the scaled numeric features**

![Figure Q9.1](figures/m3_q9_1_pca_variance.png)

### Figures for Q10. Final feature set and model performance
**Figure Q10.1: Gain in validation macro F1 from each feature-engineering technique**

![Figure Q10.1](figures/m3_q10_1_contributions.png)
