# MLP Project - Milestone 4: Model Building and Hyperparameter Tuning
# Each "# ===== Qn =====" block is the code for that question. Run top to bottom (or one block per notebook cell).
# The data preparation is the same as the Kaggle notebook (24ds3000035-notebook-2026t3.ipynb, Steps 3 and 7-10).

import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.experimental import enable_halving_search_cv  # noqa: F401 (enables HalvingGridSearchCV)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import (GridSearchCV, HalvingGridSearchCV, KFold, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# ---------- Data location: works on Kaggle and locally ----------
KAGGLE_DIR = '/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset'
if os.path.exists(KAGGLE_DIR):
    DATA_DIR, OUT_DIR = KAGGLE_DIR, '/kaggle/working'
else:
    DATA_DIR = OUT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

BLUE, ORANGE, GREY, GREEN = '#2a78d6', '#eb6834', '#52514e', '#3a9a5b'
plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.grid': True,
                     'grid.color': '#e4e3df', 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#e4e3df', 'font.size': 9,
                     'axes.titleweight': 'bold', 'xtick.color': GREY, 'ytick.color': GREY,
                     'axes.labelcolor': GREY})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=110)
    plt.close(fig)


# =================================================================== Shared setup: the notebook pipeline
train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), low_memory=False)

# Step 3: remove exact duplicates, then the stratified 80/20 split
train_df = train_df.drop_duplicates(subset=train_df.columns.difference(['space_id']))
train_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df['price_tier'], random_state=42)

# Step 7: cleaning
DROP_COLS = ['operator_ref', 'operator_platform_age_months', 'operator_active_months', 'operator_has_avatar',
             'operator_id_verified', 'bookable', 'score_onboarding', 'operator_metro_shared', 'borough',
             'operator_active_years', 'min_term_floor', 'min_term_ceiling', 'min_term_avg', 'max_term_floor',
             'max_term_ceiling', 'max_term_avg', 'open_slots_b', 'open_slots_c', 'open_slots_e', 'review_count_12m',
             'review_count_30d', 'review_count_prev_yr', 'booked_load', 'score_accuracy', 'score_condition',
             'score_support', 'score_value', 'operator_metro_units', 'operator_metro_whole']


def clean(df):
    df = df.drop(columns=DROP_COLS).copy()
    df['max_term_days'] = df['max_term_days'].clip(upper=1125)
    df['operator_certified'] = df['operator_certified'].map({'t': 1, 'f': 0})
    for c in ['first_review_date', 'last_review_date', 'snapshot_start_date', 'snapshot_end_date']:
        df[c] = pd.to_datetime(df[c])
    df['metro_zone'] = df['metro'] + '_' + df['zone']
    return df.drop(columns='zone')


train_clean, val_clean = clean(train_df), clean(val_df)
del train_df, val_df

# Step 8: flags first, known fills, learned medians, p99 caps (all learned on the training rows)
ROOM_COLS = ['zones', 'workstations', 'utility_rooms']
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

# Step 9: feature engineering
REF_DATE = pd.Timestamp('2024-07-31')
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
    return df.drop(columns=['first_review_date', 'last_review_date', 'snapshot_start_date', 'snapshot_end_date',
                            'geo_lat', 'geo_lon'])


train_fe, val_fe = engineer(train_ready), engineer(val_ready)
review_medians = train_fe[REVIEW_COLS].median()
for df in (train_fe, val_fe):
    df[REVIEW_COLS] = df[REVIEW_COLS].fillna(review_medians)
del train_ready, val_ready

# Step 10: one ColumnTransformer, fitted on the training rows
X_train, y_train = train_fe.drop(columns=['price_tier', 'space_id']), train_fe['price_tier']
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
    ('space', OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist', sparse_output=False),
     ['space_class']),
    ('zone', TargetEncoder(target_type='continuous', random_state=42), ['metro_zone']),
    ('facilities', CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True, min_df=0.01, max_df=0.95),
     'facilities'),
], remainder='drop', sparse_threshold=0, verbose_feature_names_out=False)

X_train_enc = preprocessor.fit_transform(X_train, y_train).astype(np.float32)
X_val_enc = preprocessor.transform(X_val).astype(np.float32)
FEATURES = list(preprocessor.get_feature_names_out())
print(f'Encoded: train {X_train_enc.shape}, validation {X_val_enc.shape}')

# Fixed, stratified 60,000-row training sample for the many experiments (scored on the FULL validation set)
N_SAMPLE = 60000
idx = train_test_split(np.arange(len(y_train)), train_size=N_SAMPLE, stratify=y_train, random_state=42)[0]
Xs, ys = X_train_enc[idx], y_train.values[idx]
Xv, yv = X_val_enc, y_val.values

# The same rows WITHOUT log / scaling (to measure the effect of preprocessing): put the raw numbers back
NUM_COLS = LOG_COLS + SCALE_COLS
num_pos = [FEATURES.index(c) for c in NUM_COLS]
Xs_raw, Xv_raw = Xs.copy(), Xv.copy()
Xs_raw[:, num_pos] = X_train[NUM_COLS].values[idx]
Xv_raw[:, num_pos] = X_val[NUM_COLS].values
del X_train_enc, X_train, X_val
print(f'Sample {Xs.shape} | validation {Xv.shape} | tier shares in sample', pd.Series(ys).value_counts(normalize=True).sort_index().round(3).to_dict())

# ---------- Cache: every result is saved after each fit, so an interrupted run resumes ----------
RESULTS_FILE = os.path.join(FIG_DIR, 'm4_results.json')
R = json.load(open(RESULTS_FILE)) if os.path.exists(RESULTS_FILE) else {}


def keep(name, record):
    R[name] = record
    json.dump(R, open(RESULTS_FILE, 'w'), indent=1)


def fit_score(name, make_model, X=None, y=None, X_va=None, train_score=False, shift=0, extra=None):
    """Fit on the training sample, score macro F1 on the full validation set (cached)."""
    if name in R:
        print(f'  {name:50} val F1 {R[name]["val_f1"]:.4f}   (saved)')
        return R[name]
    X, y, X_va = (Xs if X is None else X), (ys if y is None else y), (Xv if X_va is None else X_va)
    model, t = make_model(), time.time()
    model.fit(X, y - shift)
    rec = {'val_f1': f1_score(yv, np.ravel(model.predict(X_va)) + shift, average='macro'), 'secs': time.time() - t}
    if train_score:
        rec['train_f1'] = f1_score(y, np.ravel(model.predict(X)) + shift, average='macro')
    if extra is not None:
        rec.update(extra(model))
    keep(name, rec)
    print(f'  {name:50} val F1 {rec["val_f1"]:.4f}' + (f'  train F1 {rec["train_f1"]:.4f}' if train_score else '')
          + f'   ({rec["secs"]:.0f}s)')
    return rec


def run_search(name, make_search, X=None, y=None):
    """Run a CV search on the training sample; keep best params, CV scores and the validation F1 of the best model."""
    if name in R:
        print(f'  {name:50} best CV {R[name]["best_cv"]:.4f}  val F1 {R[name]["val_f1"]:.4f}   (saved)')
        return R[name]
    X, y = (Xs if X is None else X), (ys if y is None else y)
    search, t = make_search(), time.time()
    search.fit(X, y)
    secs = time.time() - t
    cv = pd.DataFrame(search.cv_results_)
    rec = {'best_params': {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                           for k, v in search.best_params_.items()},
           'best_cv': float(search.best_score_), 'secs': secs, 'n_fits': int(len(cv) * search.n_splits_),
           'candidates': [{'params': {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                                      for k, v in p.items()},
                           'mean': float(m), 'std': float(s)}
                          for p, m, s in zip(cv['params'], cv['mean_test_score'], cv['std_test_score'])],
           'val_f1': f1_score(yv, np.ravel(search.best_estimator_.predict(Xv)), average='macro')}
    keep(name, rec)
    print(f'  {name:50} best CV {rec["best_cv"]:.4f}  val F1 {rec["val_f1"]:.4f}   ({secs:.0f}s, {rec["n_fits"]} fits)')
    print('    best params:', rec['best_params'])
    return rec


SKF3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# ===================================================================
# ===== Q1 =====  Model building plan: one default model per family
# ===================================================================
print('\nQ1 - one default model per family')
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
q1 = {
    'Dummy (most frequent)': (lambda: DummyClassifier(strategy='most_frequent'), 'baseline'),
    'Gaussian Naive Bayes': (lambda: GaussianNB(), 'probabilistic'),
    'Logistic Regression': (lambda: LogisticRegression(max_iter=1000, random_state=42), 'linear'),
    'KNN (k=5)': (lambda: KNeighborsClassifier(n_jobs=-1), 'instance-based'),
    'MLP (128, 64)': (lambda: MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, random_state=42),
                      'neural network'),
    'Decision Tree': (lambda: DecisionTreeClassifier(random_state=42), 'single tree'),
    'Random Forest': (lambda: RandomForestClassifier(n_jobs=-1, random_state=42), 'bagging'),
    'HistGradientBoosting': (lambda: HistGradientBoostingClassifier(random_state=42), 'boosting'),
}
for name, (make, family) in q1.items():
    fit_score(f'Q1 {name}', make, train_score=True)

fig, ax = plt.subplots(figsize=(8, 3.8))
s = pd.Series({n: R[f'Q1 {n}']['val_f1'] for n in q1}).sort_values()
ax.barh([f'{n}  ({q1[n][1]})' for n in s.index], s.values, color=[ORANGE if 'Dummy' in n else BLUE for n in s.index])
for i, v in enumerate(s.values):
    ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8)
ax.set_xlabel('validation macro F1')
ax.set_title('Figure Q1.1: default model per family (60k training sample)', loc='left')
save(fig, 'm4_q1_1_families.png')

# ===================================================================
# ===== Q2 =====  Linear model: Logistic Regression
# ===================================================================
print('\nQ2 - Logistic Regression')
for C in [0.001, 0.01, 0.1, 1, 10]:
    fit_score(f'Q2 LR C={C}', lambda C=C: LogisticRegression(C=C, max_iter=2000, random_state=42), train_score=True)
fit_score('Q2 LR C=1 balanced', lambda: LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42))
fit_score('Q2 LR C=1 no log/scaling', lambda: LogisticRegression(max_iter=2000, random_state=42),
          X=Xs_raw, X_va=Xv_raw, extra=lambda m: {'n_iter': int(m.n_iter_.max())})

fig, ax = plt.subplots(figsize=(6.5, 3.5))
Cs = [0.001, 0.01, 0.1, 1, 10]
ax.plot(Cs, [R[f'Q2 LR C={c}']['train_f1'] for c in Cs], marker='o', color=GREY, label='training sample')
ax.plot(Cs, [R[f'Q2 LR C={c}']['val_f1'] for c in Cs], marker='o', color=BLUE, label='validation')
ax.set_xscale('log')
ax.set_xlabel('C (inverse regularisation strength; larger = weaker penalty)')
ax.set_ylabel('macro F1')
ax.legend()
ax.set_title('Figure Q2.1: Logistic Regression - effect of C', loc='left')
save(fig, 'm4_q2_1_lr_C.png')

lr = LogisticRegression(max_iter=2000, random_state=42).fit(Xs, ys)
coef = pd.Series(lr.coef_[list(lr.classes_).index(4)], index=FEATURES).sort_values()
show = pd.concat([coef.head(8), coef.tail(8)])
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(show.index, show.values, color=[ORANGE if v < 0 else BLUE for v in show.values])
ax.set_xlabel('coefficient for tier 4 (log-odds per unit of the scaled feature)')
ax.set_title('Figure Q2.2: Logistic Regression - strongest coefficients for tier 4', loc='left')
save(fig, 'm4_q2_2_lr_coef.png')
keep('Q2 coef tier4', {'top_pos': coef.tail(5).round(3).to_dict(), 'top_neg': coef.head(5).round(3).to_dict()})

# ===================================================================
# ===== Q3 =====  Non-tree, non-linear models: KNN (main) and MLP
# ===================================================================
print('\nQ3 - KNN and MLP')
for k in [1, 5, 15, 31, 61]:
    fit_score(f'Q3 KNN k={k}', lambda k=k: KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
fit_score('Q3 KNN k=31 distance', lambda: KNeighborsClassifier(n_neighbors=31, weights='distance', n_jobs=-1))
fit_score('Q3 KNN k=31 no log/scaling', lambda: KNeighborsClassifier(n_neighbors=31, n_jobs=-1), X=Xs_raw, X_va=Xv_raw)
for alpha in [0.0001, 0.01]:
    fit_score(f'Q3 MLP alpha={alpha}', lambda a=alpha: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=a,
                                                                      early_stopping=True, random_state=42),
              train_score=True, extra=lambda m: {'n_iter': int(m.n_iter_)})
fit_score('Q3 MLP no log/scaling', lambda: MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                                         random_state=42), X=Xs_raw, X_va=Xv_raw)

fig, ax = plt.subplots(figsize=(6.5, 3.5))
ks = [1, 5, 15, 31, 61]
ax.plot(ks, [R[f'Q3 KNN k={k}']['val_f1'] for k in ks], marker='o', color=BLUE, label="weights='uniform'")
ax.scatter([31], [R['Q3 KNN k=31 distance']['val_f1']], color=ORANGE, zorder=3, label="k=31, weights='distance'")
ax.set_xlabel('n_neighbors (k)')
ax.set_ylabel('validation macro F1')
ax.legend()
ax.set_title('Figure Q3.1: KNN - effect of the number of neighbours', loc='left')
save(fig, 'm4_q3_1_knn_k.png')

# ===================================================================
# ===== Q4 =====  Decision tree
# ===================================================================
print('\nQ4 - Decision Tree')
DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, 30, None]
for d in DEPTHS:
    fit_score(f'Q4 DT depth={d}', lambda d=d: DecisionTreeClassifier(max_depth=d, random_state=42), train_score=True,
              extra=lambda m: {'leaves': int(m.get_n_leaves()), 'depth': int(m.get_depth())})
LEAVES = [1, 5, 20, 50, 100, 200]
for leaf in LEAVES:
    fit_score(f'Q4 DT min_samples_leaf={leaf}', lambda l=leaf: DecisionTreeClassifier(min_samples_leaf=l, random_state=42),
              train_score=True, extra=lambda m: {'leaves': int(m.get_n_leaves()), 'depth': int(m.get_depth())})
fit_score('Q4 DT depth=10 no log/scaling', lambda: DecisionTreeClassifier(max_depth=10, random_state=42),
          X=Xs_raw, X_va=Xv_raw)
fit_score('Q4 DT depth=10 entropy', lambda: DecisionTreeClassifier(max_depth=10, criterion='entropy', random_state=42))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
lab = [str(d) for d in DEPTHS]
axes[0].plot(lab, [R[f'Q4 DT depth={d}']['train_f1'] for d in DEPTHS], marker='o', color=GREY, label='training sample')
axes[0].plot(lab, [R[f'Q4 DT depth={d}']['val_f1'] for d in DEPTHS], marker='o', color=BLUE, label='validation')
axes[0].set_xlabel('max_depth (None = grow until the leaves are pure)')
axes[0].set_ylabel('macro F1')
axes[0].legend()
axes[0].set_title('max_depth: underfitting -> best -> overfitting', loc='left')
lab = [str(v) for v in LEAVES]
axes[1].plot(lab, [R[f'Q4 DT min_samples_leaf={v}']['train_f1'] for v in LEAVES], marker='o', color=GREY, label='training sample')
axes[1].plot(lab, [R[f'Q4 DT min_samples_leaf={v}']['val_f1'] for v in LEAVES], marker='o', color=BLUE, label='validation')
axes[1].set_xlabel('min_samples_leaf (max_depth=None)')
axes[1].legend()
axes[1].set_title('min_samples_leaf: larger leaves = simpler tree', loc='left')
fig.suptitle('Figure Q4.1: Decision Tree - training vs validation macro F1', x=0.01, ha='left', fontweight='bold')
save(fig, 'm4_q4_1_dt_curves.png')

small_tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(Xs, ys)
fig, ax = plt.subplots(figsize=(15, 6))
plot_tree(small_tree, feature_names=FEATURES, class_names=['1', '2', '3', '4'], filled=True, impurity=False,
          proportion=True, rounded=True, fontsize=7, ax=ax)
ax.set_title('Figure Q4.2: first three levels of a decision tree (values = tier shares in each node)', loc='left')
save(fig, 'm4_q4_2_dt_top.png')
dt_imp = pd.Series(DecisionTreeClassifier(max_depth=10, random_state=42).fit(Xs, ys).feature_importances_,
                   index=FEATURES).sort_values(ascending=False)
keep('Q4 DT importance top', {'top': dt_imp.head(8).round(3).to_dict(),
                              'root': FEATURES[small_tree.tree_.feature[0]]})

# ===================================================================
# ===== Q5 =====  Bagging ensembles: Random Forest, plain Bagging, Extra Trees
# ===================================================================
print('\nQ5 - Bagging')
for n in [10, 25, 50, 100, 200]:
    fit_score(f'Q5 RF n_estimators={n}', lambda n=n: RandomForestClassifier(n_estimators=n, oob_score=True,
                                                                             n_jobs=-1, random_state=42),
              train_score=True, extra=lambda m: {'oob': float(m.oob_score_)})
for mf in ['sqrt', 0.2, 0.3, 0.5]:
    fit_score(f'Q5 RF max_features={mf}', lambda mf=mf: RandomForestClassifier(n_estimators=100, max_features=mf,
                                                                                n_jobs=-1, random_state=42))
for leaf in [1, 2, 5]:
    fit_score(f'Q5 RF min_samples_leaf={leaf}', lambda l=leaf: RandomForestClassifier(n_estimators=100, min_samples_leaf=l,
                                                                                       n_jobs=-1, random_state=42))
fit_score('Q5 Bagging (100 full trees)', lambda: BaggingClassifier(DecisionTreeClassifier(random_state=42), n_estimators=100,
                                                                   n_jobs=-1, random_state=42))
fit_score('Q5 Extra Trees (100)', lambda: ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=42))
fit_score('Q5 RF balanced_subsample', lambda: RandomForestClassifier(n_estimators=100, class_weight='balanced_subsample',
                                                                     n_jobs=-1, random_state=42))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
ns = [10, 25, 50, 100, 200]
axes[0].plot(ns, [R[f'Q5 RF n_estimators={n}']['val_f1'] for n in ns], marker='o', color=BLUE, label='validation macro F1')
axes[0].plot(ns, [R[f'Q5 RF n_estimators={n}']['oob'] for n in ns], marker='o', color=GREEN, label='out-of-bag accuracy')
axes[0].axhline(R['Q4 DT depth=None']['val_f1'], color=ORANGE, linestyle='--', label='one full decision tree')
axes[0].set_xlabel('n_estimators (number of trees)')
axes[0].legend()
axes[0].set_title('More trees: the vote stabilises, then flattens', loc='left')
comp = pd.Series({
    'single tree (full)': R['Q4 DT depth=None']['val_f1'],
    'Bagging (all features)': R['Q5 Bagging (100 full trees)']['val_f1'],
    'RF max_features=sqrt': R['Q5 RF max_features=sqrt']['val_f1'],
    'RF max_features=0.2': R['Q5 RF max_features=0.2']['val_f1'],
    'RF max_features=0.3': R['Q5 RF max_features=0.3']['val_f1'],
    'RF max_features=0.5': R['Q5 RF max_features=0.5']['val_f1'],
    'Extra Trees': R['Q5 Extra Trees (100)']['val_f1'],
})
axes[1].barh(comp.index[::-1], comp.values[::-1], color=BLUE)
axes[1].set_xlim(comp.min() - 0.03, comp.max() + 0.01)
for i, v in enumerate(comp.values[::-1]):
    axes[1].text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=8)
axes[1].set_xlabel('validation macro F1 (100 trees)')
axes[1].set_title('Bagging variants', loc='left')
fig.suptitle('Figure Q5.1: Bagging ensembles', x=0.01, ha='left', fontweight='bold')
save(fig, 'm4_q5_1_bagging.png')

# ===================================================================
# ===== Q6 =====  Boosting ensembles: HistGradientBoosting (main), LightGBM, XGBoost, AdaBoost
# ===================================================================
print('\nQ6 - Boosting')
for lr_ in [0.03, 0.05, 0.1, 0.3]:
    fit_score(f'Q6 HGB lr={lr_}', lambda l=lr_: HistGradientBoostingClassifier(learning_rate=l, max_iter=1500,
                                                                              early_stopping=True, n_iter_no_change=30,
                                                                              random_state=42),
              train_score=True, extra=lambda m: {'n_iter': int(m.n_iter_),
                                                 'val_loss_curve': [abs(float(v)) for v in m.validation_score_]})
for leaves in [15, 31, 63, 127]:
    fit_score(f'Q6 HGB leaves={leaves}', lambda l=leaves: HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=l,
                                                                                        max_iter=1500, early_stopping=True,
                                                                                        n_iter_no_change=30,
                                                                                        random_state=42),
              train_score=True, extra=lambda m: {'n_iter': int(m.n_iter_)})
fit_score('Q6 HGB no log/scaling', lambda: HistGradientBoostingClassifier(random_state=42), X=Xs_raw, X_va=Xv_raw)
fit_score('Q6 LightGBM default', lambda: LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1))
fit_score('Q6 XGBoost default', lambda: XGBClassifier(random_state=42, n_jobs=-1, tree_method='hist'), shift=1)
fit_score('Q6 AdaBoost (200 stumps-depth3)', lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=3),
                                                                        n_estimators=200, learning_rate=0.5,
                                                                        algorithm='SAMME', random_state=42))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for lr_, col in zip([0.03, 0.05, 0.1, 0.3], ['#9ec5f0', '#5a9be3', BLUE, ORANGE]):
    curve = R[f'Q6 HGB lr={lr_}']['val_loss_curve']
    axes[0].plot(range(len(curve)), curve, color=col, label=f'lr={lr_} ({R[f"Q6 HGB lr={lr_}"]["n_iter"]} trees)')
axes[0].set_xlabel('number of trees (boosting iterations)')
axes[0].set_ylabel('log-loss on the inner 10% validation')
axes[0].set_ylim(top=1.0)
axes[0].legend()
axes[0].set_title('Smaller learning rate: slower, more trees, lower loss', loc='left')
lv = [15, 31, 63, 127]
axes[1].plot([str(v) for v in lv], [R[f'Q6 HGB leaves={v}']['train_f1'] for v in lv], marker='o', color=GREY, label='training sample')
axes[1].plot([str(v) for v in lv], [R[f'Q6 HGB leaves={v}']['val_f1'] for v in lv], marker='o', color=BLUE, label='validation')
axes[1].set_xlabel('max_leaf_nodes (lr=0.1, early stopping)')
axes[1].set_ylabel('macro F1')
axes[1].legend()
axes[1].set_title('Tree size per boosting step', loc='left')
fig.suptitle('Figure Q6.1: HistGradientBoosting - learning rate and tree size', x=0.01, ha='left', fontweight='bold')
save(fig, 'm4_q6_1_boosting.png')

# ===================================================================
# ===== Q7 =====  Voting and stacking (base models: Logistic Regression, Random Forest, HistGradientBoosting)
# ===================================================================
print('\nQ7 - Voting and Stacking')


def base_models():
    return [('lr', LogisticRegression(max_iter=2000, random_state=42)),
            ('rf', RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)),
            ('hgb', HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=31, max_iter=300,
                                                   random_state=42))]


for name, model in base_models():
    fit_score(f'Q7 base {name}', lambda m=model: m)
fit_score('Q7 Voting hard', lambda: VotingClassifier(base_models(), voting='hard'))
fit_score('Q7 Voting soft', lambda: VotingClassifier(base_models(), voting='soft'))
fit_score('Q7 Voting soft weights 1-1-2', lambda: VotingClassifier(base_models(), voting='soft', weights=[1, 1, 2]))
fit_score('Q7 Stacking (LR meta, cv=3)', lambda: StackingClassifier(base_models(), final_estimator=LogisticRegression(max_iter=2000),
                                                                    cv=SKF3, stack_method='predict_proba'))
fit_score('Q7 Stacking passthrough', lambda: StackingClassifier(base_models(), final_estimator=LogisticRegression(max_iter=2000),
                                                                cv=SKF3, stack_method='predict_proba', passthrough=True))

fig, ax = plt.subplots(figsize=(8, 3.8))
order = ['Q7 base lr', 'Q7 base rf', 'Q7 base hgb', 'Q7 Voting hard', 'Q7 Voting soft', 'Q7 Voting soft weights 1-1-2',
         'Q7 Stacking (LR meta, cv=3)', 'Q7 Stacking passthrough']
labels = ['Logistic Regression', 'Random Forest', 'HistGradientBoosting', 'Voting (hard)', 'Voting (soft)',
          'Voting (soft, weights 1-1-2)', 'Stacking (LR meta-model)', 'Stacking + passthrough']
vals = [R[k]['val_f1'] for k in order]
ax.barh(labels[::-1], vals[::-1], color=[GREEN if 'Stack' in l or 'Vot' in l else BLUE for l in labels[::-1]])
ax.set_xlim(min(vals) - 0.03, max(vals) + 0.01)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=8)
ax.set_xlabel('validation macro F1')
ax.set_title('Figure Q7.1: base models (blue) vs voting and stacking (green)', loc='left')
save(fig, 'm4_q7_1_voting_stacking.png')

# ===================================================================
# ===== Q8 =====  HPT strategy: cross-validation strategies and search strategies
# ===================================================================
print('\nQ8 - CV strategies and search strategies')
CV_MODEL = lambda: HistGradientBoostingClassifier(max_iter=100, random_state=42)
if 'Q8 cv strategies' not in R:
    t = time.time()
    holdout = []
    for seed in range(5):   # 5 different single 80/20 hold-out splits
        a, b, ya, yb = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=seed)
        holdout.append(f1_score(yb, CV_MODEL().fit(a, ya).predict(b), average='macro'))
    kf = cross_val_score(CV_MODEL(), Xs, ys, cv=KFold(5, shuffle=True, random_state=42), scoring='f1_macro')
    skf = cross_val_score(CV_MODEL(), Xs, ys, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='f1_macro')
    # tier shares per fold: KFold vs StratifiedKFold (unshuffled KFold on rows sorted by tier = worst case)
    order_idx = np.argsort(ys, kind='stable')
    share = {}
    for nm, cvs, yy in [('KFold (rows sorted by tier, no shuffle)', KFold(5), ys[order_idx]),
                        ('KFold (shuffled)', KFold(5, shuffle=True, random_state=42), ys),
                        ('StratifiedKFold', StratifiedKFold(5, shuffle=True, random_state=42), ys)]:
        share[nm] = [float((yy[te] == 4).mean()) for _, te in cvs.split(np.zeros(len(yy)), yy)]
    keep('Q8 cv strategies', {'holdout': holdout, 'kfold': kf.tolist(), 'skfold': skf.tolist(),
                              'tier4_share': share, 'secs': time.time() - t})
cvr = R['Q8 cv strategies']
print('  hold-out', np.round(cvr['holdout'], 4), '| KFold', np.round(cvr['kfold'], 4), '| StratifiedKFold', np.round(cvr['skfold'], 4))

DT_SPACE = {'max_depth': [6, 8, 10, 12, 15, 20], 'min_samples_leaf': [1, 10, 50, 100], 'criterion': ['gini', 'entropy']}
run_search('Q8 Grid search (DT, 48 combos)', lambda: GridSearchCV(DecisionTreeClassifier(random_state=42), DT_SPACE,
                                                                   scoring='f1_macro', cv=SKF3, n_jobs=-1))
run_search('Q8 Random search (DT, 12 combos)', lambda: RandomizedSearchCV(DecisionTreeClassifier(random_state=42), DT_SPACE,
                                                                           n_iter=12, scoring='f1_macro', cv=SKF3,
                                                                           n_jobs=-1, random_state=42))
run_search('Q8 Successive halving (DT, 48 combos)', lambda: HalvingGridSearchCV(DecisionTreeClassifier(random_state=42),
                                                                                 DT_SPACE, scoring='f1_macro', cv=SKF3,
                                                                                 factor=3, n_jobs=-1, random_state=42))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
pos = {'5 hold-out splits': cvr['holdout'], 'KFold (5)': cvr['kfold'], 'StratifiedKFold (5)': cvr['skfold']}
for i, (nm, vals) in enumerate(pos.items()):
    axes[0].scatter([i] * len(vals), vals, color=BLUE, alpha=0.7)
    axes[0].errorbar(i + 0.15, np.mean(vals), yerr=np.std(vals), fmt='o', color=ORANGE, capsize=4)
axes[0].set_xticks(range(3), list(pos))
axes[0].set_ylabel('macro F1 per split / fold')
axes[0].set_title('Score per split (dots) and mean +- std (orange)', loc='left')
srch = ['Q8 Grid search (DT, 48 combos)', 'Q8 Random search (DT, 12 combos)', 'Q8 Successive halving (DT, 48 combos)']
names = ['Grid', 'Random (12 of 48)', 'Successive halving']
x = np.arange(3)
axes[1].bar(x - 0.2, [R[s]['secs'] for s in srch], width=0.4, color=GREY, label='time (s)')
ax2 = axes[1].twinx()
ax2.bar(x + 0.2, [R[s]['best_cv'] for s in srch], width=0.4, color=BLUE, label='best CV macro F1')
ax2.set_ylim(min(R[s]['best_cv'] for s in srch) - 0.02, max(R[s]['best_cv'] for s in srch) + 0.01)
ax2.grid(False)
axes[1].set_xticks(x, names)
axes[1].set_ylabel('search time (s)')
ax2.set_ylabel('best CV macro F1')
axes[1].set_title('Search strategies on the same decision-tree space', loc='left')
h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8)
fig.suptitle('Figure Q8.1: cross-validation strategies and search strategies', x=0.01, ha='left', fontweight='bold')
save(fig, 'm4_q8_1_cv_search.png')

# ===================================================================
# ===== Q9 =====  Hyperparameter tuning of four models (3-fold stratified CV on the 60k sample)
# ===================================================================
print('\nQ9 - tuning')
run_search('Q9 LR grid', lambda: GridSearchCV(LogisticRegression(max_iter=2000, random_state=42),
                                              {'C': [0.01, 0.1, 1, 10], 'class_weight': [None, 'balanced']},
                                              scoring='f1_macro', cv=SKF3, n_jobs=-1))
run_search('Q9 KNN grid', lambda: GridSearchCV(KNeighborsClassifier(),
                                               {'n_neighbors': [5, 15, 31, 61], 'weights': ['uniform', 'distance']},
                                               scoring='f1_macro', cv=SKF3, n_jobs=4))
# Decision tree: the grid search from Q8 (48 combinations) is the tuning result
run_search('Q9 RF random', lambda: RandomizedSearchCV(
    RandomForestClassifier(n_jobs=-1, random_state=42),
    {'n_estimators': [100, 200], 'max_features': ['sqrt', 0.2, 0.3], 'min_samples_leaf': [1, 2, 4],
     'max_depth': [None, 30], 'class_weight': [None, 'balanced_subsample']},
    n_iter=10, scoring='f1_macro', cv=SKF3, n_jobs=1, random_state=42))
run_search('Q9 HGB random', lambda: RandomizedSearchCV(
    HistGradientBoostingClassifier(max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=42),
    {'learning_rate': [0.05, 0.1], 'max_leaf_nodes': [31, 63, 127], 'min_samples_leaf': [20, 50, 100],
     'l2_regularization': [0.0, 1.0, 3.0]},
    n_iter=8, scoring='f1_macro', cv=SKF3, n_jobs=1, random_state=42))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, key, title in [(axes[0], 'Q9 RF random', 'Random Forest (10 random combinations)'),
                       (axes[1], 'Q9 HGB random', 'HistGradientBoosting (8 random combinations)')]:
    cand = sorted(R[key]['candidates'], key=lambda c: c['mean'])
    ax.errorbar(range(len(cand)), [c['mean'] for c in cand], yerr=[c['std'] for c in cand], fmt='o', color=BLUE, capsize=3)
    ax.scatter([len(cand) - 1], [cand[-1]['mean']], color=ORANGE, zorder=3, s=60, label='best')
    ax.set_xlabel('candidate (sorted by CV score)')
    ax.set_ylabel('3-fold CV macro F1 (mean +- std)')
    ax.legend()
    ax.set_title(title, loc='left')
fig.suptitle('Figure Q9.1: CV score of every candidate configuration', x=0.01, ha='left', fontweight='bold')
save(fig, 'm4_q9_1_search_candidates.png')

# ===================================================================
# ===== Q10 =====  Scores before and after tuning (same 60k sample, same validation rows)
# ===================================================================
print('\nQ10 - before vs after tuning')
before_after = pd.DataFrame({
    'before (default)': {'Logistic Regression': R['Q1 Logistic Regression']['val_f1'],
                         'KNN': R['Q1 KNN (k=5)']['val_f1'],
                         'Decision Tree': R['Q1 Decision Tree']['val_f1'],
                         'Random Forest': R['Q1 Random Forest']['val_f1'],
                         'HistGradientBoosting': R['Q1 HistGradientBoosting']['val_f1']},
    'after (tuned)': {'Logistic Regression': R['Q9 LR grid']['val_f1'],
                      'KNN': R['Q9 KNN grid']['val_f1'],
                      'Decision Tree': R['Q8 Grid search (DT, 48 combos)']['val_f1'],
                      'Random Forest': R['Q9 RF random']['val_f1'],
                      'HistGradientBoosting': R['Q9 HGB random']['val_f1']},
})
before_after['change'] = before_after['after (tuned)'] - before_after['before (default)']
print(before_after.round(4))
before_after.round(4).to_csv(os.path.join(FIG_DIR, 'm4_before_after.csv'))

fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(before_after))
ax.bar(x - 0.2, before_after['before (default)'], width=0.4, color=GREY, label='default')
ax.bar(x + 0.2, before_after['after (tuned)'], width=0.4, color=BLUE, label='tuned')
for i, (b, a) in enumerate(zip(before_after['before (default)'], before_after['after (tuned)'])):
    ax.text(i + 0.2, a + 0.004, f'{a - b:+.3f}', ha='center', fontsize=8)
ax.set_xticks(x, before_after.index)
ax.set_ylim(0.4, before_after.values[:, :2].max() + 0.04)
ax.set_ylabel('validation macro F1')
ax.legend()
ax.set_title('Figure Q10.1: validation macro F1 before and after tuning (60k sample)', loc='left')
save(fig, 'm4_q10_1_before_after.png')
print('\nDone. Results in', RESULTS_FILE)


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

Cs=[0.01, 0.1, 1, 10]
train_f1, val_f1 = [], []

for c in Cs:
    model = LogisticRegression(C=c, max_iter=2000, random_state=42)
    model.fit(X_train_enc, y_train)
    predict = model.predict(X_val_enc)
    
    train_f1.append(f1_score(y_train, model.predict(X_train_enc), average='macro'))
    val_f1.append(f1_score(y_val, model.predict(X_val_enc), average='macro'))
    print(f"C={c}: Train F1={train_f1[-1]:.4f}, val F1={val_f1[-1]:.4f}")
    
from sklearn.neighbors import KneighboursClassifier
from sklearn.metrics import f1_score

knn_sample = X_train_enc.sample(n=50000, random_state=42)
y_sample = y_train.loc[knn_sample.index]

for k in [1, 5, 15, 31, 61]:
    knn_model = KneighboursClassifier(n_neighbors=k, n_jobs=1)
    knn_model.fit(knn_sample, y_sample)
    knn_val_f1 = f1_score(y_val, knn_model.predict(X_val_enc), average='macro')
    print(f'k = {k}, validation f1: {knn_val_f1:.4f}')
    

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

dt_sample = X_train_enc.sample(n=50000, random_state=42)
y_sample = y_train.loc[dt_sample.index]

depth_train, depth_val = [], []

for depth in [2, 4, 6, 8, 10, 12, 15, 20, 30, None]:
    dt_model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt_model.fit(dt_sample, y_sample)    
    depth_train.append(f1_score(y_sample, dt_model.predict(dt_sample), average='macro'))
    depth_val.append(f1_score(y_val, dt_model.predict(X_val_enc), average='macro'))
    print(f"Depth={depth}: Train F1={depth_train[-1]:.4f}, val F1={depth_val[-1]:.4f}")
    
leaf_sizes = [1, 5, 20, 50, 100, 200]
leaf_train, leaf_val = [],[]

for leaf in leaf_sizes:
    dt_model = DecisionTreeClassifier(min_samples_leaf=leaf, random_state=42)
    dt_model.fit(dt_sample, y_sample)
    leaf_train.append(f1_score(y_sample, dt_model.predict(dt_sample), average='macro'))
    leaf_val.append(f1_score(y_val, dt_model.predict(X_val_enc), average='macro'))
    print(f"Min samples leaf={leaf}: Train F1={leaf_train[-1]:.4f}, val F1={leaf_val[-1]:.4f}")
        
for criterion in ['gini', 'entropy']:
    tree = DecisionTreeClassifier(criterion=criterion, max_depth=10, random_state=42)
    tree.fit(dt_sample, y_sample)
    print(f"criterion={criterion}: Train F1={f1_score(y_sample, tree.predict(dt_sample), average='macro'):.4f}, val F1={f1_score(y_val, tree.predict(X_val_enc),average='macro'):.4f}")



from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

rf_sample = X_train_enc.sample(n=50000, random_state=42)
y_sample= y_train.iloc[rf_sample.index]

n_trees = [10, 25, 50, 100, 200]
trees_val, trees_oob = [], []
for n in n_trees:
    rf_model = RandomForestClassifier(n_estimators=n, oob_score=True, n_jobs=-1, random_state=42)
    rf_model.fit(rf_sample, y_sample)
    trees_val.append(f1_score(y_val, rf_model.predict(X_val_enc), average='macro'))
    trees_oob.append(rf_model.oob_score_)
    print(f'n_estimators = {n:3}  val F1 = {trees_val[-1]:.4f}  OOB accuracy = {trees_oob[-1]:.4f}')
    
    
from sklearn.ensemble import HisGradientBoostingClassifier
from sklearn.metrics import f1_score

    