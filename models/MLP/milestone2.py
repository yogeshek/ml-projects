# MLP Project - Milestone 2: Data Preprocessing
# Each "# ===== Qn =====" block is the code for that question. Run top to bottom (or one block per notebook cell).

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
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

# ---------- Data location: works on Kaggle and locally ----------
KAGGLE_DIR = '/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset'
if os.path.exists(KAGGLE_DIR):
    DATA_DIR, OUT_DIR = KAGGLE_DIR, '/kaggle/working'
else:
    DATA_DIR = OUT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), low_memory=False)
test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'), low_memory=False)
TARGET = 'price_tier'

# ---------- Simple, consistent chart style ----------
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


# ===================================================================
# Q1. Understanding data preprocessing: group the columns by the preprocessing they need
# ===================================================================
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
print('Q1 - columns per preprocessing group:')
for group, cols in column_groups.items():
    print(f'  {len(cols):2d}  {group}')
print('  Total:', sum(len(c) for c in column_groups.values()), 'of', train_df.shape[1], 'columns')


# ===================================================================
# Q2. Duplicates, invalid and inconsistent values
# ===================================================================
features_only = train_df.drop(columns=['space_id', TARGET])
exact_dups = train_df.drop(columns='space_id').duplicated()
print('\nQ2 - exact duplicate rows (extra copies):', exact_dups.sum())

conflict = train_df[features_only.duplicated(keep=False)].groupby(
    list(features_only.columns), dropna=False)[TARGET].nunique()
print('Q2 - groups with identical features but different tiers:', (conflict > 1).sum())

print('Q2 - max_term_days > 1125 (placeholder):', (train_df['max_term_days'] > 1125).sum(),
      '| max value:', train_df['max_term_days'].max())
print('Q2 - min_term_days > 365:', (train_df['min_term_days'] > 365).sum())
print('Q2 - geo_lat outside [-90, 90]:', (train_df['geo_lat'].abs() > 90).mean().round(3) * 100, '% of rows')
print('Q2 - zone codes found in more than one metro:', (train_df.groupby('zone')['metro'].nunique() > 1).sum())
print('Q2 - operator_ref names with more than one platform age:',
      (train_df.groupby('operator_ref')['operator_platform_age_years'].nunique() > 1).sum())

# Action: remove exact duplicates from TRAIN only (never drop test rows)
train_clean = train_df.loc[~exact_dups].reset_index(drop=True)
print('Q2 - training rows before/after removing duplicates:', len(train_df), '->', len(train_clean))


# ===================================================================
# Q3. Missing values
# ===================================================================
missing = pd.DataFrame({'train_%': train_clean.isna().mean() * 100, 'test_%': test_df.isna().mean() * 100})
print('\nQ3 - missing % (columns with any missing):')
print(missing[missing['train_%'] > 0].sort_values('train_%', ascending=False).round(2).to_string())
print('Q3 - rows with at least one missing value: %.1f%%' % (train_clean.isna().any(axis=1).mean() * 100))

# Is missingness linked to the target? (tier mix when missing vs present)
for col in ['zones', 'first_review_date', 'operator_certified']:
    tier_mix = pd.crosstab(train_clean[col].isna(), train_clean[TARGET], normalize='index').round(3) * 100
    print(f'Q3 - tier % when {col} is missing:', tier_mix.loc[True].tolist(), '| present:', tier_mix.loc[False].tolist())

# Compare imputation methods on 'zones' (bedrooms)
zones = train_clean['zones']
seats = train_clean['max_seats'].clip(upper=12)
by_group = train_clean.groupby(['access_type', seats])['zones'].transform('median')
methods = {
    'Original (non-missing)': zones.dropna(),
    'Mean': zones.fillna(zones.mean()),
    'Median': zones.fillna(zones.median()),
    'Median by access_type + seats': zones.fillna(by_group).fillna(zones.median()),
}
print('Q3 - zones after each method (mean / std / share of 1-bedroom):')
for name, s in methods.items():
    print(f'  {name:32} mean {s.mean():.2f}  std {s.std():.2f}  1-bedroom {(s == 1).mean() * 100:.1f}%')

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, name in zip(axes, ['Median', 'Median by access_type + seats', 'Mean']):
    bins = np.arange(-0.5, 7.5, 1)
    ax.hist(methods['Original (non-missing)'].clip(upper=6), bins=bins, density=True, color=BLUE,
            alpha=0.55, label='Before (non-missing only)', edgecolor='#fcfcfb')
    ax.hist(methods[name].clip(upper=6), bins=bins, density=True, histtype='step', color=ORANGE,
            linewidth=2, label='After imputation')
    ax.set_title(f'zones: {name}', loc='left')
    ax.set_xlabel('Bedrooms (6 = 6 or more)')
axes[0].set_ylabel('Share of rows')
axes[0].legend(frameon=False)
save(fig, 'm2_q3_1_imputation.png')


# ===================================================================
# Q4. Outliers
# ===================================================================
def iqr_outlier_pct(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return ((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).mean() * 100

cap_cols = ['max_seats', 'zones', 'workstations', 'utility_rooms']
caps = train_clean[cap_cols].quantile(0.99)          # learned on train only
caps['max_term_days'], caps['min_term_days'] = 1125, 365   # domain caps (placeholders / "no limit")

print('\nQ4 - before vs after capping:')
for col, cap in caps.items():
    s = train_clean[col].dropna()
    print(f'  {col:15} cap {cap:>7}  max {s.max():>12,.0f} -> {s.clip(upper=cap).max():>6,.1f}  '
          f'skew {s.skew():7.2f} -> {s.clip(upper=cap).skew():5.2f}  IQR outliers {iqr_outlier_pct(s):.1f}%  '
          f'rows capped {(s > cap).mean() * 100:.2f}%')

log_cols = ['operator_portfolio_size', 'operator_metro_private', 'review_count', 'reviews_per_month']
print('Q4 - skew before vs after log1p (long tails kept, not removed):')
for col in log_cols:
    s = train_clean[col].dropna()
    print(f'  {col:25} skew {s.skew():6.2f} -> {np.log1p(s).skew():5.2f}  IQR outliers {iqr_outlier_pct(s):.1f}%')

fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, col in zip(axes, cap_cols):
    s = train_clean[col].dropna()
    ax.boxplot([s, s.clip(upper=caps[col])], labels=['Before', f'After cap ({caps[col]:g})'],
               widths=0.5, flierprops={'markersize': 2, 'markeredgecolor': GREY})
    ax.set_title(col, loc='left')
save(fig, 'm2_q4_1_capping.png')


# ===================================================================
# Q5. Scaling of numerical features
# ===================================================================
col = 'operator_portfolio_size'
raw = train_clean[[col]].fillna(train_clean[col].median())
logged = np.log1p(raw)
scaled = {
    'Raw': raw[col],
    'log1p + StandardScaler': pd.Series(StandardScaler().fit_transform(logged).ravel()),
    'log1p + MinMaxScaler': pd.Series(MinMaxScaler().fit_transform(logged).ravel()),
    'log1p + RobustScaler': pd.Series(RobustScaler().fit_transform(logged).ravel()),
}
print('\nQ5 - operator_portfolio_size under each scaler:')
for name, s in scaled.items():
    print(f'  {name:24} mean {s.mean():8.2f}  std {s.std():8.2f}  min {s.min():7.2f}  max {s.max():8.2f}')

print('Q5 - ranges of raw numeric columns (why scaling matters for distance/gradient models):')
print(train_clean[['score_overall', 'open_slots_d', 'operator_portfolio_size', 'max_term_days']]
      .agg(['min', 'max']).round(1).to_string())

fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (name, s) in zip(axes, scaled.items()):
    ax.hist(s, bins=40, color=BLUE, edgecolor='#fcfcfb')
    ax.set_title(name, loc='left')
axes[0].set_ylabel('Rows')
save(fig, 'm2_q5_1_scalers.png')


# ===================================================================
# Q6. Encoding categorical features
# ===================================================================
cat_cols = ['metro', 'access_type', 'compliance_status', 'operator_class', 'space_class', 'zone']
print('\nQ6 - distinct values and test-only values:')
for c in cat_cols:
    unseen = set(test_df[c].dropna()) - set(train_clean[c].dropna())
    print(f'  {c:18} {train_clean[c].nunique():5d} values  | test-only values: {len(unseen):3d} '
          f'({test_df[c].isin(unseen).mean() * 100:.2f}% of test rows)')

ohe = OneHotEncoder(handle_unknown='ignore').fit(train_clean[['metro', 'access_type', 'compliance_status', 'operator_class']])
space_ohe = OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist').fit(train_clean[['space_class']])
fcl_vec = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01).fit(train_clean['facilities'].fillna('[]'))

encoded_cols = {
    'One-hot: metro, access_type,\ncompliance_status, operator_class (4)': len(ohe.get_feature_names_out()),
    'Rare-grouped one-hot:\nspace_class (1)': len(space_ohe.get_feature_names_out()),
    'Target encoding:\nzone (1)': 1,
    'Map t/f to 1/0:\noperator_certified (1)': 1,
    'Multi-hot: facilities (1)': len(fcl_vec.get_feature_names_out()),
}
naive_cols = {'One-hot without grouping, all 6 categories': sum(train_clean[c].nunique() for c in cat_cols)}
print('Q6 - output columns per encoding:', encoded_cols)
print('Q6 - plain one-hot of all 6 categories would create', list(naive_cols.values())[0], 'columns')

fig, ax = plt.subplots(figsize=(9, 3.8))
names = list(encoded_cols)[::-1]
ax.barh(names, [encoded_cols[n] for n in names], color=BLUE, edgecolor='#fcfcfb', height=0.6)
for i, n in enumerate(names):
    ax.text(encoded_cols[n] + 1, i, str(encoded_cols[n]), va='center')
ax.set_xlabel('Columns after encoding (input columns in brackets)')
ax.grid(axis='y', visible=False)
save(fig, 'm2_q6_1_encoding_columns.png')


# ===================================================================
# Q7. Other non-numeric columns (dates, list, locations, identifier)
# ===================================================================
REF_DATE = pd.Timestamp('2024-07-31')                     # reviews end in late July 2024
first = pd.to_datetime(train_clean['first_review_date'])
last = pd.to_datetime(train_clean['last_review_date'])
start = pd.to_datetime(train_clean['snapshot_start_date'])
end = pd.to_datetime(train_clean['snapshot_end_date'])
print('\nQ7 - review dates range:', first.min().date(), 'to', last.max().date(),
      '| snapshot starts:', start.min().date(), 'to', start.max().date())
print('Q7 - years since first review (median): %.1f | days since last review (median): %.0f'
      % (((REF_DATE - first).dt.days / 365.25).median(), (REF_DATE - last).dt.days.median()))
print('Q7 - snapshot length days (median):', (end - start).dt.days.median())

facility_count = train_clean['facilities'].fillna('[]').str.count(r'FCL-\d+')
all_codes = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False).fit(train_clean['facilities'].fillna('[]'))
print('Q7 - facilities: distinct lists', train_clean['facilities'].nunique(), '| distinct codes',
      len(all_codes.get_feature_names_out()), '| kept (>=1% of listings)', len(fcl_vec.get_feature_names_out()))
print('Q7 - median facility_count by tier:', facility_count.groupby(train_clean[TARGET]).median().to_dict())

centres = train_clean.groupby('metro')[['geo_lat', 'geo_lon']].transform('median')
dist = np.sqrt((train_clean['geo_lat'] - centres['geo_lat']) ** 2 + (train_clean['geo_lon'] - centres['geo_lon']) ** 2)
dist_q = dist.groupby(train_clean['metro']).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
print('Q7 - mean tier by distance-from-centre quintile:', train_clean[TARGET].groupby(dist_q).mean().round(2).to_dict())
print('Q7 - operator_ref: distinct names', train_clean['operator_ref'].nunique(),
      '| test rows with unseen names: %.1f%%' % ((~test_df['operator_ref'].isin(train_clean['operator_ref'])).mean() * 100))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
med = facility_count.groupby(train_clean[TARGET]).median()
axes[0].bar([f'Tier {t}' for t in med.index], med.values, color=BLUE, edgecolor='#fcfcfb', width=0.6)
axes[0].set_title('Median facility_count by tier', loc='left')
m = train_clean[TARGET].groupby(dist_q).mean()
axes[1].plot(m.index, m.values, color=BLUE, marker='o', linewidth=2)
axes[1].set_title('Mean tier by distance from metro centre', loc='left')
axes[1].set_xlabel('Distance quintile within metro (1 = most central)')
axes[1].set_xticks([1, 2, 3, 4, 5])
save(fig, 'm2_q7_1_derived_features.png')


# ===================================================================
# Q8. Target variable and class balance
# ===================================================================
counts = train_clean[TARGET].value_counts().sort_index()
print('\nQ8 - tier counts:', counts.to_dict())
print('Q8 - tier shares %:', (counts / counts.sum() * 100).round(2).to_dict(),
      '| largest/smallest ratio: %.2f' % (counts.max() / counts.min()))

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar([f'Tier {t}' for t in counts.index], counts.values, color=BLUE, edgecolor='#fcfcfb', width=0.6)
for i, v in enumerate(counts.values):
    ax.text(i, v, f'{v / counts.sum() * 100:.1f}%', ha='center', va='bottom')
ax.set_ylabel('Training rows')
ax.set_title('price_tier distribution (after removing duplicates)', loc='left')
save(fig, 'm2_q8_1_class_balance.png')
# (Q8's class_weight comparison is run in Q10, using the same pipeline)


# ===================================================================
# Q9. Final preprocessing pipeline
# ===================================================================
DROP_COLS = column_groups['Drop (ID / unreliable / near-constant / redundant / mostly missing)']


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

print('\nQ9 - before: train', X_tr.shape, '| dtypes', X_tr.dtypes.astype(str).value_counts().to_dict(),
      '| missing cells', int(X_tr.isna().sum().sum()))
print('Q9 - after : train', X_tr_pre.shape, '| val', X_val_pre.shape, '| test', X_test_pre.shape,
      '| missing cells', int(np.isnan(X_tr_pre).sum()))
print('Q9 - same number of columns in train/val/test:', X_tr_pre.shape[1] == X_val_pre.shape[1] == X_test_pre.shape[1])
print('Q9 - scaled column means (train ~0, val close to 0):',
      X_tr_pre[:, :4].mean(axis=0).round(2), X_val_pre[:, :4].mean(axis=0).round(2))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
before = X_tr.dtypes.astype(str).replace({'object': 'text (object)', 'float64': 'numeric', 'int64': 'numeric'}).value_counts()
axes[0].bar(before.index, before.values, color=[ORANGE if 'text' in i else BLUE for i in before.index], width=0.5)
axes[0].set_title(f'Before: {X_tr.shape[1]} columns, {int(X_tr.isna().sum().sum()):,} missing cells', loc='left')
axes[1].bar(['numeric'], [X_tr_pre.shape[1]], color=BLUE, width=0.3)
axes[1].set_title(f'After: {X_tr_pre.shape[1]} numeric columns, 0 missing cells', loc='left')
for ax in axes:
    ax.set_ylabel('Columns')
save(fig, 'm2_q9_1_before_after.png')


# ===================================================================
# Q10. Effect of preprocessing on a baseline model (+ Q8 class_weight check)
# ===================================================================
results = {}

dummy = DummyClassifier(strategy='most_frequent').fit(X_tr, y_tr)
results['Dummy (most frequent)'] = f1_score(y_val, dummy.predict(X_val), average='macro')

# Minimal processing: numeric columns only, missing values filled, nothing else
numeric_only = X_tr.select_dtypes('number').columns.drop('space_id')
minimal = Pipeline([('impute', SimpleImputer(strategy='median')),
                    ('model', LogisticRegression(max_iter=1000))])
minimal.fit(X_tr[numeric_only], y_tr)
results['LogReg - minimal processing'] = f1_score(y_val, minimal.predict(X_val[numeric_only]), average='macro')

# Full preprocessing (already fitted on the training split above)
full = LogisticRegression(max_iter=1000).fit(X_tr_pre, y_tr)
results['LogReg - full preprocessing'] = f1_score(y_val, full.predict(X_val_pre), average='macro')

full_balanced = LogisticRegression(max_iter=1000, class_weight='balanced').fit(X_tr_pre, y_tr)
results['LogReg - full + class_weight=balanced'] = f1_score(y_val, full_balanced.predict(X_val_pre), average='macro')

print('\nQ10 - validation macro F1:')
for name, score in results.items():
    print(f'  {name:40} {score:.4f}')

fig, ax = plt.subplots(figsize=(9, 3.6))
names = list(results)[::-1]
colors = [ORANGE if 'class_weight' in n else BLUE for n in names]
ax.barh(names, [results[n] for n in names], color=colors, edgecolor='#fcfcfb', height=0.6)
for i, n in enumerate(names):
    ax.text(results[n] + 0.005, i, f'{results[n]:.3f}', va='center')
ax.set_xlabel('Validation macro F1')
ax.set_xlim(0, 0.85)
ax.grid(axis='y', visible=False)
save(fig, 'm2_q10_1_baseline_comparison.png')

print('\nFigures saved to', FIG_DIR)
