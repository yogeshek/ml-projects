import os
import pandas as pd
from scipy.stats import chi2_contingency

BASE_DRIVE = os.path.dirname(__file__)
train_df = pd.read_csv(os.path.join(BASE_DRIVE, 'train.csv'),low_memory=False)
print(train_df.shape)

test_df = pd.read_csv(os.path.join(BASE_DRIVE, 'test.csv'),low_memory=False)
print(test_df.shape)

train_df_columns = train_df.columns.to_list()
# print(train_df_columns)

# ['space_id', 'operator_ref', 'operator_platform_age_years', 'operator_platform_age_months',
# 'operator_active_years', 'operator_active_months', 'operator_class', 'operator_certified',
# 'operator_portfolio_size', 'operator_has_avatar', 'operator_id_verified', 'zone', 'borough',
# 'geo_lat', 'geo_lon', 'space_class', 'access_type', 'max_seats', 'utility_rooms', 'zones',
# 'workstations', 'facilities', 'snapshot_start_date', 'snapshot_end_date', 'min_term_days',
# 'max_term_days', 'min_term_floor', 'min_term_ceiling', 'max_term_floor', 'max_term_ceiling',
# 'min_term_avg', 'max_term_avg', 'bookable', 'open_slots_a', 'open_slots_b', 'open_slots_c',
# 'open_slots_d', 'review_count', 'review_count_12m', 'review_count_30d', 'open_slots_e',
# 'review_count_prev_yr', 'booked_load', 'first_review_date', 'last_review_date',
# 'score_overall', 'score_accuracy', 'score_condition', 'score_onboarding', 'score_support',
# 'score_access', 'score_value', 'compliance_status', 'operator_metro_units','operator_metro_whole',
# 'operator_metro_private', 'operator_metro_shared','reviews_per_month', 'metro', 'price_tier']

# print(train_df.head(5))

# print(train_df.describe())

# train_df = pd.read_csv('/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset/train.csv')
# test_df = pd.read_csv('/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset/test.csv')
# print(train_df.shape)
# print(test_df.shape)
# print(train_df.info())

# print(train_df['price_tier'].value_counts())
# print(train_df.isna().sum().sum())

# ========== 1. How much data is missing ==========
missing = pd.DataFrame({
    'train_n': train_df.isna().sum(),
    'train_%': (train_df.isna().mean() * 100).round(2),
    'test_%': (test_df.isna().mean() * 100).round(2),
})

missing = missing[missing['train_n'] > 0].sort_values('train_n', ascending=False)
print(missing)

print(f"Total missing cells: {train_df.isna().values.mean() * 100:.2f}%")
print(f"Rows with any null: {train_df.isna().any(axis=1).mean() * 100:.1f}%")


# ========== 2. Do columns go missing together? ==========

def null_together(cols):
    """% fo of rows where the columns are either all null or all present"""
    nulls = train_df[cols].isna()
    return round((nulls.all(axis=1)==nulls.any(axis=1)).mean() * 100, 2)   

review_cols = ['first_review_date', 'last_review_date', 'reviews_per_month',
               'score_overall', 'score_accuracy', 'score_condition', 'score_onboarding',
               'score_support', 'score_access', 'score_value']
operator_cols = ['operator_ref', 'operator_platform_age_years', 'operator_platform_age_months',
                 'operator_portfolio_size', 'operator_certified', 'operator_has_avatar',
                 'operator_id_verified']
term_cols = ['min_term_days', 'max_term_days', 'min_term_floor', 'min_term_ceiling',
             'max_term_floor', 'max_term_ceiling']

room_cols = ['utility_rooms', 'zones', 'workstations']

print("Review block null together %:",null_together(review_cols))
print("operator block null together %:",null_together(operator_cols))
print("term block null together %:",null_together(term_cols))
print("room block null together %:",null_together(room_cols))

# Review nulls happen exactly when there are no reviews
no_review = train_df['first_review_date'].isna()
print("review_count == 0 when review null %:",
      round((train_df.loc[no_review, 'review_count'] == 0).mean() * 100, 2))

# ========== 3. What does missingness depend on? ==========

# print("borough null % by metro:")
# print(train_df.groupby('metro')['borough'].apply(lambda s: round(s.isna().mean() * 100)))

# print("zone null % by access_type:")
# print(train_df.groupby('access_type')['zones'].apply(lambda s: round(s.isna().mean() * 100)))

# # ========== 4. Is missingness related to the target? ==========
# nulls = train_df.isna().sum()
# null_cols = nulls[nulls > 100].index.tolist()

# significant_cols = []

# for col in null_cols:
#     pct = pd.crosstab(train_df[col].isna(), train_df['price_tier'], normalize='index') * 100
#     gap = (pct.loc[True] - pct.loc[False]).abs().max()
#     print(f"{col:30} biggest gap: {gap:.1f} points")

# for col in ['operator_ref', 'zones']:
#     pct = pd.crosstab(train_df[col].isna(), train_df['price_tier'], normalize='index').mul(100).round(1)
#     pct = pct.rename(index={True: 'null', False: 'present'})
#     print(f"{col}  (null rows: {train_df[col].isna().sum()})")
#     print(pct)
#     print()
    
######### 5 .Data integrity: duplicates, invalid and inconsistent values #######

full = train_df.drop(columns = 'space_id')
feat = full.drop(columns = 'price_tier')
# ========== Check 1: exact duplicates (features + target) ==========
extra_copies = full.duplicated().sum()
rows_involved = full.duplicated(keep=False).sum()

groups = (full[full.duplicated(keep=False)]
            .groupby(list(full.columns), dropna=False).size())

print("Extra copies:", extra_copies)                              # 1116
print("Rows involved:", rows_involved)                            # 1840
print("Duplicate groups:", len(groups))                           # 724

print("*****Excluding Target Feature- price_tier**********")
extra_copies = feat.duplicated().sum()
rows_involved = feat.duplicated(keep=False).sum()

groups = (feat[feat.duplicated(keep=False)]
            .groupby(list(feat.columns), dropna=False).size())

print("Extra copies:", extra_copies)                              # 1116
print("Rows involved:", rows_involved)                            # 1840
print("Duplicate groups:", len(groups))                         # 752 

# ========== Check 2: same features, compare the target ==========

# feat_groups = (train_df[feat.duplicated(keep=False)]
#                 .groupby(list(feat.columns), dropna=False)['price_tier']
#                 .agg(['size','nunique']))

# conflicting = feat_groups[feat_groups['nunique']>1]
# print("Groups with conflicting tiers:", len(conflicting))        # 43
# print("Rows in conflicting groups:", conflicting['size'].sum())  # 119

# ========== Impossible and invalid values ==========

def show(label, mask):
    """Print how many rows match a condition, as a count and a % of train."""
    print(f"{label:40} {int(mask.sum()):>8,} rows ({mask.mean() * 100:.2f}%)")


# --- 1. Coordinates: latitude must be within -90..90, longitude within -180..180 ---
show("geo_lat outside [-90, 90]", train_df['geo_lat'].abs() > 90)       # 60.90%
show("geo_lon outside [-180, 180]", train_df['geo_lon'].abs() > 180)    # 0.00%

# Is it random corruption or a deliberate shift? Check the range per metro
print(train_df.groupby('metro')['geo_lat'].agg(['min', 'max']).round(1).T)
# Each metro sits in its own narrow band (e.g. MTR-09: 111.3-111.8), so it's a per-metro shift, not random errors

# How coarse are the coordinates?
print("Distinct lat/lon pairs:", train_df.groupby(['geo_lat', 'geo_lon']).ngroups)   # 12849


# --- 2. Stay length: 1,125 days is the platform's "no limit" default ---
print("Most common max_term_days:", train_df['max_term_days'].value_counts().head(10).to_dict())
# {365: 114776, 1125: 81552, 30: 11061, 90: 9914, 60: 4471}

show("max_term_days > 1125", train_df['max_term_days'] > 1125)        # 62 rows
show("max_term_days > 3650 (10 years)", train_df['max_term_days'] > 3650) #42 rows
print("Largest max_term_days:", train_df['max_term_days'].max())       # 577,341,108 days


# --- 3. Review rate: is a very high rate backed by a high review count? ---
high_rate = train_df['reviews_per_month'] > 30
show("reviews_per_month > 30", high_rate)                              # 42 rows
print(train_df.loc[high_rate, ['review_count', 'reviews_per_month', 'first_review_date']].head())
# High review counts (e.g. 2,740) mean these are genuine busy listings, not errors


# # --- 4. Room counts: half values and zero ---
# show("utility_rooms with a half value", train_df['utility_rooms'] % 1 != 0)   # 19.19% (half bathrooms)
# print("utility_rooms values:", sorted(train_df['utility_rooms'].dropna().unique())[:10])
# show("zones == 0", train_df['zones'] == 0)                                    # 40 rows (studios)


# # --- 5. Scores: valid range is 0-10 ---
# score_cols = [c for c in train_df.columns if c.startswith('score_')]
# show("Any score outside 0-10", ((train_df[score_cols] < 0) | (train_df[score_cols] > 10)).any(axis=1))
# show("score_overall == 0", train_df['score_overall'] == 0)                    # 1 row
# show("Any score below 1", (train_df[score_cols] < 1).any(axis=1))             # 5 rows

# ========== Is operator_ref a unique operator ID? ==========

# op_counts = train_df['operator_ref'].value_counts()
# print(op_counts.head(10))

# # ========== Is operator_ref a unique operator ID? ==========
# ops = (train_df.dropna(subset=['operator_ref'])
#        .groupby('operator_ref')
#        .agg(rows=('space_id', 'size'),
#             metros=('metro', 'nunique'),
#             classes=('operator_class', 'nunique'),
#             ages=('operator_platform_age_years', 'nunique'),
#             portfolios=('operator_portfolio_size', 'nunique')))

# print("Distinct operator names:", len(ops))                                   # 41903
# print("Names with >1 platform age:   ", (ops['ages'] > 1).sum())               # 8240
# print("Names with >1 portfolio size: ", (ops['portfolios'] > 1).sum())         # 6796
# print("Names with >1 operator class: ", (ops['classes'] > 1).sum())            # 6374
# print("Names in >1 metro:            ", (ops['metros'] > 1).sum())

# # ================== shared one code ==================
# print(train_df.groupby('zone')['metro'].nunique().value_counts().sort_index())

# =======Summary statistics of important columns==============

num_cols = train_df.select_dtypes(include='number').columns.drop(['space_id','price_tier'])

rows = []
for col in num_cols:
    s = train_df[col].dropna()
    q1, q3 = s.quantile([0.25,0.75])
    iqr = q3 - q1
    is_outliers = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
    
    rows.append({
        'columns': col,
        'dtype':str(train_df[col].dtype),
        'missing_%':train_df[col].isna().mean() * 100,
        'median': s.median(),
        'q1':q1,
        'q3':q3,
        'p99': s.quantile(0.99),
        'max':s.max(),
        'min':s.min(),
        'skwe':s.skew(),
        'zero_%': (s==0).mean() *100,
        'iqr_outliers_%': is_outliers.mean()*100,
        'spearman_tier': train_df[col].corr(train_df['price_tier'], method='spearman'),
    })
    
summary =pd.DataFrame(rows).set_index('columns').round(2)

important = ['max_seats', 'zones', 'workstations', 'utility_rooms', 'min_term_days', 'max_term_days',
             'open_slots_c', 'open_slots_d', 'booked_load','review_count',  'score_overall','operator_portfolio_size']
print(summary.loc[important])
################################################################################

# import matplotlib.pyplot as plt
# import matplotlib
# SURFACE = '#fcfcfb'
# TEXT_PRIMARY = '#0b0b0b'
# TEXT_SECONDARY = '#52514e'
# GRID = '#e4e3df'
# SERIES = '#2a78d6'
# TIER_RAMP = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']  # ordinal blue, validated light->dark

# def hist(ax, values, title, bins=40, xlabel=None):
#     ax.hist(values.dropna(), bins=bins, color=SERIES, edgecolor=SURFACE, linewidth=0.8)
#     ax.set_ttitle(title, loc='left')
#     ax.set_xlabel(xlabel or '')
#     ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))
    

cat_cols = ['operator_class', 'access_type', 'compliance_status', 'metro','zone',
        'operator_certified', 'operator_has_avatar', 'operator_id_verified', 'bookable',
        'operator_ref','facilities','snapshot_start_date', 'snapshot_end_date',
        'first_review_date', 'last_review_date']
rows = []
for col in cat_cols:
    s = train_df[col].dropna()
    
    vc = s.value_counts(normalize=True)
    rare = vc[vc < 0.01]
    rows.append({
        'columns': col,
        'distinct': s.nunique(),
        'missing_%': round(s.isna().mean() * 100,1),
        'top_value': vc.index[0],
        'top_%': round(vc.iloc[0] *100,1),
        'rare_values': len(rare),
        'rare_rows': int(s.isin(rare.index).sum()),
        'rare_rows_%':round(rare.sum() * 100, 1)
        
    })
    
summary = pd.DataFrame(rows).set_index('columns').round(2)
print(summary)





num_cols = train_df.select_dtypes(include='number').columns.drop(['space_id','price_tier'])
cat_cols = train_df.select_dtypes(include='object').columns.to_list()

# from sklearn.feature_selection import mutual_info_classif
# print("************************************************")
# X = train_df[num_cols].fillna(-1)
# mi = pd.Series(mutual_info_classif(X, train_df['price_tier'], random_state=42), index=num_cols)
# print(mi.sort_values(ascending=False).head(10))

# #Convert each category to an integer code. Missing values get code -1, a category of their own.
# X_cat = train_df[cat_cols].apply(lambda s: s.astype('category').cat.codes)

# mi = pd.Series(
#     mutual_info_classif(X_cat, train_df['price_tier'], discrete_features=True, random_state=42),
#     index=cat_cols,
# )
# print(mi.sort_values(ascending=False).round(4))


# ========== 1. Correlation of each feature with the target ==========
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
target_corr = train_df[num_cols].corrwith(train_df['price_tier'], method='spearman')
print(target_corr)


print(target_corr.sort_values(key=abs, ascending=False).round(3).head(10))

#========== 2. Feature-to-feature correlation matrix ==========
corr = train_df[num_cols].corr(method='spearman')
print(corr.round(2))

# ========== 3. Strongly related pairs (|rho| >= 0.7) ==========
pairs = [
    (a, b, round(corr.loc[a, b], 3))
    for a, b in itertools.combinations(corr.columns, 2)    # every pair once, no self-pairs
    if abs(corr.loc[a, b]) >= 0.7
]
pairs_df = pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'spearman'])
print(pairs_df.sort_values('spearman', key=abs, ascending=False).to_string(index=False))

# plt.figure(figsize=(8,6))
# correaltion_matrix = train_df[num_cols].corr()
# sns.heatmap(correaltion_matrix, annot=False, cmap='coolwarm',fmt='.2f')
# plt.title('Correlation Matrix of Numeric Features', fontsize=16, fontweight='bold')
# plt.tight_layout()
# plt.show()


import numpy as np

# facility_count isn't in the raw data: count the FCL-xxx amenity codes in each listing's list
train_df['facility_count'] = train_df['facilities'].str.count(r'FCL-\d+')

# 1. Order the columns by family, so redundant groups appear as blocks on the diagonal
order = ['max_seats', 'workstations', 'zones', 'utility_rooms', 'facility_count',
         'min_term_days', 'min_term_floor', 'min_term_ceiling', 'min_term_avg',
         'max_term_days', 'max_term_floor', 'max_term_ceiling', 'max_term_avg',
         'open_slots_a', 'open_slots_b', 'open_slots_c', 'open_slots_e', 'open_slots_d',
         'review_count', 'review_count_12m', 'review_count_30d', 'review_count_prev_yr',
         'reviews_per_month', 'booked_load',
         'score_overall', 'score_accuracy', 'score_value', 'score_condition', 'score_support',
         'operator_portfolio_size', 'operator_metro_units', 'operator_metro_whole',
         'operator_metro_private', 'operator_platform_age_years', 'operator_active_years']
corr = train_df[order].corr(method='spearman')

# Diverging colour scale: blue (negative) -> grey (zero) -> red (positive)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list(
    'div', ['#104281', '#2a78d6', '#9ec5f4', '#f0efec', '#f3b4b3', '#e34948', '#a8292a'])

fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)

ax.set_xticks(range(len(order)))
ax.set_yticks(range(len(order)))
ax.set_xticklabels(order, rotation=90, fontsize=8)
ax.set_yticklabels(order, fontsize=8)

# 2. Write the value only in cells where |rho| >= 0.7, so the strong pairs stand out
for i in range(len(order)):
    for j in range(len(order)):
        v = corr.values[i, j]
        if i != j and abs(v) >= 0.7:
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6,
                    color='white' if abs(v) >= 0.85 else 'black')

fig.colorbar(im, ax=ax, fraction=0.035, label='Spearman correlation')
ax.set_title('Spearman correlation between numeric features (values shown where |r| ≥ 0.70)',
             loc='left', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()
