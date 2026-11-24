# MLP Project - Milestone 5: Model Evaluation and Comparison (local run that produces the figures)
# Rebuilds the final viva notebook (24ds3000035-notebook-2026t3_viva.ipynb): random stratified 80/20 split,
# Steps 7-10 (review gaps -> -1), and the tuned models with the best settings found by its Step 12 search.
# The analysis itself is the code in milestone5_cells.py (the same blocks are run here).
import gc
import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
CACHE = os.path.join(FIG_DIR, 'm5_probas.npz')
XGB_FILE = os.path.join(FIG_DIR, 'm5_xgb_tuned.json')

# =================================================================== the viva notebook pipeline
train_df = pd.read_csv(os.path.join(HERE, 'train.csv'), low_memory=False)
train_df = train_df.drop_duplicates(subset=train_df.columns.difference(['space_id']))                       # Step 3
train_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df['price_tier'], random_state=42)

DROP_COLS = ['operator_ref', 'operator_platform_age_months', 'operator_active_months', 'operator_has_avatar',
             'operator_id_verified', 'bookable', 'score_onboarding', 'operator_metro_shared', 'borough',
             'operator_active_years', 'min_term_floor', 'min_term_ceiling', 'min_term_avg', 'max_term_floor',
             'max_term_ceiling', 'max_term_avg', 'open_slots_b', 'open_slots_c', 'open_slots_e', 'review_count_12m',
             'review_count_30d', 'review_count_prev_yr', 'booked_load', 'score_accuracy', 'score_condition',
             'score_support', 'score_value', 'operator_metro_units', 'operator_metro_whole']


def clean(df):                                                                                               # Step 7
    df = df.drop(columns=DROP_COLS).copy()
    df['max_term_days'] = df['max_term_days'].clip(upper=1125)
    df['operator_certified'] = df['operator_certified'].map({'t': 1, 'f': 0})
    for c in ['first_review_date', 'last_review_date', 'snapshot_start_date', 'snapshot_end_date']:
        df[c] = pd.to_datetime(df[c])
    df['metro_zone'] = df['metro'] + '_' + df['zone']
    return df.drop(columns='zone')


train_clean, val_clean = clean(train_df), clean(val_df)
del train_df, val_df

ROOM_COLS = ['zones', 'workstations', 'utility_rooms']                                                     # Step 8
MEDIAN_COLS = ['score_overall', 'score_access', 'operator_platform_age_years', 'operator_portfolio_size',
               'min_term_days', 'max_term_days']
medians = train_clean[MEDIAN_COLS].median()
rooms_by_type = train_clean.groupby('access_type')[ROOM_COLS].median()
rooms_overall = train_clean[ROOM_COLS].median()
CAP_COLS = ROOM_COLS + ['max_seats']
caps = train_clean[CAP_COLS].quantile(0.99)


def handle_missing_and_outliers(df):
    df = df.copy()
    df['has_reviews'] = df['first_review_date'].notna().astype(int)
    df['operator_missing'] = df['operator_certified'].isna().astype(int)
    for c in ROOM_COLS:
        df[c + '_missing'] = df[c].isna().astype(int)
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
    df['operator_certified'] = df['operator_certified'].fillna(0)
    df[MEDIAN_COLS] = df[MEDIAN_COLS].fillna(medians)
    for c in ROOM_COLS:
        df[c] = df[c].fillna(df['access_type'].map(rooms_by_type[c])).fillna(rooms_overall[c])
    df[CAP_COLS] = df[CAP_COLS].clip(upper=caps, axis=1)
    return df


train_ready, val_ready = handle_missing_and_outliers(train_clean), handle_missing_and_outliers(val_clean)
del train_clean, val_clean

REF_DATE = pd.Timestamp('2024-07-31')                                                                       # Step 9
REVIEW_COLS = ['years_since_first_review', 'days_since_last_review']
centres = train_ready.groupby('metro')[['geo_lat', 'geo_lon']].median()


def engineer(df):
    df = df.copy()
    df['years_since_first_review'] = (REF_DATE - df['first_review_date']).dt.days / 365.25
    df['days_since_last_review'] = (REF_DATE - df['last_review_date']).dt.days
    df['snapshot_month'] = df['snapshot_start_date'].dt.month
    df['snapshot_length_days'] = (df['snapshot_end_date'] - df['snapshot_start_date']).dt.days
    c = centres.reindex(df['metro']).set_index(df.index)
    df['dist_from_centre'] = np.sqrt((df['geo_lat'] - c['geo_lat']) ** 2 + (df['geo_lon'] - c['geo_lon']) ** 2)
    df['monthly_min'] = (df['min_term_days'] >= 28).astype(int)
    df['fully_available'] = (df['open_slots_a'] == 30).astype(int)
    df['open_slots_a'] = df['open_slots_a'] / 30
    df['open_slots_d'] = df['open_slots_d'] / 365
    df['facilities'] = df['facilities'].fillna('[]')
    df['facility_count'] = df['facilities'].str.count(r'FCL-\d+')
    df = df.drop(columns=['first_review_date', 'last_review_date', 'snapshot_start_date', 'snapshot_end_date',
                          'geo_lat', 'geo_lon'])
    df[REVIEW_COLS] = df[REVIEW_COLS].fillna(-1)                       # no reviews -> -1 (as in the viva notebook)
    return df


train_fe, val_fe = engineer(train_ready), engineer(val_ready)
del train_ready, val_ready

X_train, y_train = train_fe.drop(columns=['price_tier', 'space_id']), train_fe['price_tier']               # Step 10
X_val, y_val = val_fe.drop(columns=['price_tier', 'space_id']), val_fe['price_tier']
del train_fe, val_fe

LOG_COLS = ['operator_portfolio_size', 'operator_metro_private', 'review_count', 'reviews_per_month', 'min_term_days']
SCALE_COLS = ['operator_platform_age_years', 'max_seats', 'zones', 'workstations', 'utility_rooms', 'max_term_days',
              'open_slots_a', 'open_slots_d', 'score_overall', 'score_access', 'years_since_first_review',
              'days_since_last_review', 'snapshot_month', 'snapshot_length_days', 'dist_from_centre', 'facility_count']
FLAG_COLS = ['operator_certified', 'has_reviews', 'operator_missing', 'zones_missing', 'workstations_missing',
             'utility_rooms_missing', 'monthly_min', 'fully_available']
ONEHOT_COLS = ['metro', 'access_type', 'compliance_status', 'operator_class']
preprocessor = ColumnTransformer([
    ('log', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one'))]), LOG_COLS),
    ('scale', StandardScaler(), SCALE_COLS),
    ('flags', 'passthrough', FLAG_COLS),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ONEHOT_COLS),
    ('space', OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist', sparse_output=False), ['space_class']),
    ('zone', TargetEncoder(target_type='continuous', random_state=42), ['metro_zone']),
    ('facilities', CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01, max_df=0.95), 'facilities'),
], remainder='drop', sparse_threshold=0, verbose_feature_names_out=False)

names = None
X_train_enc = preprocessor.fit_transform(X_train, y_train).astype(np.float32)
X_val_enc = preprocessor.transform(X_val).astype(np.float32)
names = preprocessor.get_feature_names_out()
X_train_enc = pd.DataFrame(X_train_enc, columns=names, index=X_train.index)
X_val_enc = pd.DataFrame(X_val_enc, columns=names, index=X_val.index)
del X_train
gc.collect()
print('Encoded:', X_train_enc.shape, X_val_enc.shape, flush=True)

# =================================================================== tuned models (best settings from the viva notebook)
TUNED = {
    'Random Forest': lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_features=0.2, max_depth=30,
                                                    class_weight='balanced_subsample', n_jobs=-1, random_state=42),
    'HGBoost': lambda: HistGradientBoostingClassifier(max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=42,
                                                      min_samples_leaf=200, max_leaf_nodes=127, learning_rate=0.05,
                                                      l2_regularization=5.0),
}
XGB_PARAMS = dict(subsample=0.8, reg_lambda=1, n_estimators=600, min_child_weight=1, max_depth=8, learning_rate=0.1,
                  colsample_bytree=0.5, tree_method='hist', n_jobs=-1, random_state=42)

cache = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
for name, make in TUNED.items():                       # one at a time: fit, keep the probabilities, free the memory
    key = name.replace(' ', '_')
    if key not in cache:
        t = time.time()
        m = make().fit(X_train_enc, y_train)
        cache[key] = m.predict_proba(X_val_enc)
        del m
        gc.collect()
        np.savez(CACHE, **cache)
        print(f'{name}: fitted in {time.time() - t:.0f}s', flush=True)
    print(f'{name:15} validation macro F1 = {f1_score(y_val, np.argmax(cache[key], axis=1) + 1, average="macro"):.4f}', flush=True)

xgb = XGBClassifier(**XGB_PARAMS)
if os.path.exists(XGB_FILE):
    xgb.load_model(XGB_FILE)
else:
    t = time.time()
    xgb.fit(X_train_enc, y_train - 1)
    xgb.save_model(XGB_FILE)
    print(f'XGBoost: fitted in {time.time() - t:.0f}s', flush=True)
print(f'{"XGBoost":15} validation macro F1 = {f1_score(y_val, xgb.predict(X_val_enc) + 1, average="macro"):.4f}'
      '   (viva notebook: 0.7371)', flush=True)


class Cached:
    """Stands in for a fitted model whose validation probabilities were saved."""
    def __init__(self, proba):
        self.proba = proba

    def predict_proba(self, X):
        return self.proba


tuned_models = {'XGBoost': xgb, 'HGBoost': Cached(cache['HGBoost']), 'Random Forest': Cached(cache['Random_Forest'])}
best_w = np.array([1.0, 1.0, 1.2, 1.0])                       # Step 14c of the viva notebook

# =================================================================== the Milestone 5 analysis (blocks of milestone5_cells.py)
code = open(os.path.join(HERE, 'milestone5_cells.py'), encoding='utf-8').read()
code = code[code.index('# ===== Setup ====='):]
code = (code.replace("FIG_DIR = '/kaggle/working/figures'", f"FIG_DIR = r'{FIG_DIR}'")
            .replace('from IPython.display import display\n', '')
            .replace('plt.show()', 'plt.close(fig)')
            .replace(", 'CatBoost'", '')                                           # CatBoost is not installed locally
            .replace('pre_tr = clone(preprocessor).fit(X_train, y_train)', 'pre_tr = preprocessor'))
code = re.sub(r'\bdisplay\(', 'show(', code)
pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)


def show(obj):
    print(obj.to_string() if hasattr(obj, 'to_string') else obj, flush=True)


for block in re.split(r'\n(?=# ===== )', code):
    title = block.splitlines()[0]
    print('\n' + title, flush=True)
    t = time.time()
    exec(block, globals())
    print(f'   ({time.time() - t:.0f}s)', flush=True)
print('\nDone. Figures in', FIG_DIR)
