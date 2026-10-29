import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif

BASE_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(BASE_DIR, 'figures')
REF_DATE = pd.Timestamp('2024-07-31')

df = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False)
df = df.drop(columns='space_id').drop_duplicates().reset_index(drop=True)

# ========== Features: numeric (incl. engineered) + categorical ==========
num_cols = ['max_seats', 'zones', 'workstations', 'utility_rooms', 'min_term_days', 'max_term_days',
            'open_slots_a', 'open_slots_c', 'open_slots_d', 'open_slots_e', 'booked_load',
            'review_count', 'review_count_12m', 'reviews_per_month', 'score_overall',
            'operator_portfolio_size', 'operator_metro_units', 'operator_metro_whole',
            'operator_metro_private', 'operator_platform_age_years', 'geo_lat', 'geo_lon']
cat_cols = ['access_type', 'metro', 'zone', 'space_class', 'compliance_status', 'operator_class',
            'operator_certified', 'operator_has_avatar', 'operator_id_verified', 'bookable']

X = df[num_cols].copy()
X['max_term_days'] = X['max_term_days'].clip(upper=1125)
X['facility_count'] = df['facilities'].str.count(r'FCL-\d+')
X['days_since_last_review'] = (REF_DATE - pd.to_datetime(df['last_review_date'])).dt.days
centres = df.groupby('metro')[['geo_lat', 'geo_lon']].transform('median')
X['dist_from_centre'] = np.sqrt((df['geo_lat'] - centres['geo_lat']) ** 2 + (df['geo_lon'] - centres['geo_lon']) ** 2)
X = X.fillna(-1)

for col in cat_cols:
    X[col] = df[col].astype('category').cat.codes      # text -> integer codes, missing -> -1

y = df['price_tier']

# Numeric MI uses a nearest-neighbour estimator, which is slow on 280k rows: use a fixed sample
sample = X.sample(60000, random_state=42)
is_discrete = [col in cat_cols for col in sample.columns]
mi = pd.Series(mutual_info_classif(sample, y.loc[sample.index], discrete_features=is_discrete,
                                   random_state=42), index=sample.columns)
mi = mi.sort_values(ascending=False)

result = pd.DataFrame({'mutual_info': mi.round(4),
                       'type': ['categorical' if c in cat_cols else 'numeric' for c in mi.index],
                       'distinct_values': [X[c].nunique() for c in mi.index]})
print(result.to_string())
result.to_csv(os.path.join(FIG_DIR, 'q8_mutual_info.csv'))

# ========== Figure 7: top 10 by mutual information ==========
SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, GRID, SERIES = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_SECONDARY, 'axes.titlecolor': TEXT_PRIMARY,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9,
})
top = result.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top.index, top['mutual_info'], color=SERIES, edgecolor=SURFACE, linewidth=2, height=0.7)
for i, v in enumerate(top['mutual_info']):
    ax.text(v + 0.003, i, f'{v:.3f}', va='center', color=TEXT_PRIMARY, fontsize=8)
ax.set_xlabel('Mutual information with price_tier (nats)')
ax.grid(axis='y', visible=False)
ax.set_title('Figure 7. Top 10 features by mutual information', loc='left', fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig7_mutual_info.png'), dpi=110)
plt.close(fig)
print('Saved figure 7')
