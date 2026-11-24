<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

### Ctrl+Shift+V, or Ctrl+K V for preview

# MLP Project Milestone 4: Model Building and Hyperparameter Tuning

**Roll number:** 24DS3000035

All numbers come from [milestone4.py](milestone4.py), run on the competition data; each question's code is the matching `# ===== Qn =====` block of that file (pasted under each answer). Figures are in [figures/](figures/) and are listed at the end of this document. Full-data scores from the Kaggle notebook [24ds3000035-notebook-2026t3.ipynb](24ds3000035-notebook-2026t3.ipynb) are quoted where they exist.

**Evaluation setup** (the same for every model, so results are comparable):
- **Data preparation:** exactly the Kaggle notebook pipeline - exact duplicates removed, stratified 80/20 split (222,904 training / 55,726 validation rows, `random_state=42`), Step 7 cleaning (29 columns dropped, `max_term_days` capped at 1,125), Step 8 missing flags + learned medians + p99 caps, Step 9 engineered features, and the Step 10 `ColumnTransformer` (log1p, StandardScaler, flags, one-hot, rare-grouped one-hot, TargetEncoder on `metro_zone`, multi-hot `facilities`). Result: **192 features**, no missing values. Everything is fitted on the training rows only.
- **Metric:** **macro F1** on the full validation set (55,726 rows) - the competition metric.
- **Training size:** to compare many models and settings in reasonable time, every model is trained on the same fixed, stratified **60,000-row sample** of the training split (tier shares 23.7 / 29.2 / 21.8 / 25.2%, the same as the full data). Cross-validation in Q8-Q9 is run inside this sample. Full-data (222,904-row) scores from the Kaggle notebook are given in Q10.
- **Preprocessing check:** to measure the effect of log / scaling, the same rows are also built with the **raw** numeric values (all other columns identical) - labelled "no log/scaling".

**Shared setup code** (data preparation identical to the notebook, the training sample and the scoring helpers):

```python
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
```

---

## Q1. Model Building Plan

**Your answer**

**The problem.** `price_tier` is a **4-class target** (1 cheapest - 4 most expensive), roughly balanced (21.8-29.2% per tier) and scored with **macro F1**, so every tier counts equally. The tiers are ordered, but they are predicted as classes. The data is large (222,904 rows), **mixed-type** (size counts, rates, dates, coordinates, low- and high-cardinality categories, an amenity list) and, from Milestones 1-3, has **strong non-linear effects and interactions** (e.g. `min_term_days` has the opposite effect in different metros; size drives price but with a cap).

**Candidate models, one per family, and why** (default settings on the 60k sample, see Figure Q1.1):

| Family | Model | Why it suits / what it tests | Default val macro F1 |
|---|---|---|---|
| Baseline | Dummy (most frequent) | the floor any model must beat | 0.113 |
| Probabilistic | Gaussian Naive Bayes | fastest; assumes independent, normal features - a test of how far a strong assumption gets | 0.475 |
| **Linear** | **Logistic Regression** (multinomial) | interpretable reference; native multiclass probabilities; needs scaling + one-hot (done in Step 10) | 0.660 |
| **Non-tree, non-linear** | **KNN**, **MLP neural network** | KNN: "similar listings, similar price" (distance-based); MLP: learns non-linear combinations of scaled inputs | 0.607 / 0.686 |
| **Tree** | **Decision Tree** | handles mixed scales and interactions without scaling; shows over-fitting clearly | 0.579 |
| **Bagging ensemble** | **Random Forest** (+ Bagging, Extra Trees) | averages many deep trees -> lower variance than one tree | 0.684 |
| **Boosting ensemble** | **HistGradientBoosting** (+ LightGBM, XGBoost, AdaBoost) | trees built in sequence, each fixing the last one's errors; fast on large data | 0.692 |
| Meta-ensembles | Voting and Stacking of LR + RF + HGB | combine different families | 0.703 / **0.713** (Q7) |

**Plan.**
1. Fit one default model per family with the same features and the same validation rows (Figure Q1.1).
2. For each family, study how it learns, the effect of preprocessing and its key hyperparameters (Q2-Q7).
3. Tune at least three models with stratified cross-validation and a suitable search (Q8-Q9).
4. Compare default vs tuned scores (Q10) and use the best model for the Kaggle submission.

**Expectation from the data:** the default ranking already shows the pattern - models that learn **non-linear effects and interactions** (MLP, RF, boosting: 0.68-0.69) beat the linear model (0.66), which beats the distance- and independence-based ones (KNN 0.61, Naive Bayes 0.47). Boosting is the strongest family, so it gets the most tuning effort.

**Your code**

```python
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
```

---

## Q2. Linear Models

**Your answer**

**Model: multinomial Logistic Regression.**

**Assumptions and representation.** For each tier `k`, the model computes a **weighted sum** of the features, `z_k = b_k + w_k . x`, and turns the four sums into probabilities with **softmax**; the tier with the highest probability wins. So it assumes the **log-odds of each tier are a straight-line (additive) function of the features**, that the effect of a feature is the same everywhere (no interactions unless they are built in), and that the rows are independent. Each weight is readable (Figure Q2.2): for tier 4 the largest positive weights are location (metro MTR-08 +3.0, the target-encoded `metro_zone` +2.2) and size (`max_seats` +0.9); the most negative are metro MTR-07 (-1.4), `access_type = shared_zone` (-1.3) and `monthly_min` (-1.3) - the same drivers found in the Milestone 1 bivariate analysis.

**Impact of preprocessing** (same rows, same settings):

| Input | Val macro F1 |
|---|---|
| Step 10 pipeline (log1p + StandardScaler + encodings) | **0.660** |
| Same, but numeric columns raw (no log / scaling) | 0.610 (-0.050) |

Without scaling, columns with big ranges (`max_term_days` up to 1,125, `days_since_last_review` in thousands) dominate the penalty and the solver struggles to converge - so **scaling is required** for this model. One-hot encoding is also required: a linear model cannot use text categories, and it would read category codes as an order. Log1p helps by turning very long tails (`operator_portfolio_size` up to 5,978) into near-linear inputs.

**Strengths and limitations on this data.**
- Strengths: fast, stable (training and validation F1 within 0.006 - no over-fitting), interpretable weights, good probabilities.
- Limitations: it cannot represent interactions or thresholds - e.g. the opposite `min_term_days` effect in different metros (Milestone 3, Simpson's paradox) - so it plateaus at **0.66**, about 0.03-0.04 below the tree ensembles and the MLP.

**Hyperparameters** (Figure Q2.1):
- **`C`** = inverse of the L2 regularisation strength. Small C = strong penalty = weights pushed to 0 = simpler model. C = 0.001 underfits (val 0.623); the score rises to 0.658 at C = 0.1 and **flattens** (0.660 at C = 1 and 10). Training and validation stay close at every C, so the limit is the linear form, not over-fitting.
- **`class_weight='balanced'`**: weights rare tiers more - a small gain for macro F1 (0.660 -> 0.662).
- **`penalty`** (L2 used; L1 would set weak weights exactly to 0 = feature selection) and **`max_iter`** (enough iterations for the solver to converge - 2,000 used).

**Your code**

```python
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
```

---

## Q3. Other Non-Tree Models

**Your answer**

**Main model: K-Nearest Neighbours (KNN); second model: MLP neural network.**

**KNN - assumption and mechanism.** KNN builds no formula. It stores the training rows; for a new listing it finds the **k most similar** rows (Euclidean distance over the 192 features) and takes a **majority vote** of their tiers. Its assumption is that **listings close in feature space have the same tier**, and that distance is meaningful - every feature contributes to the distance according to its scale.

**MLP - mechanism.** A neural network with two hidden layers (128 and 64 units, ReLU). Each layer computes weighted sums followed by a non-linear activation, so it can learn **curves and interactions**; the softmax output gives tier probabilities. Trained with Adam and early stopping.

**Impact of preprocessing** (same rows):

| Model | With log + scaling | Raw numeric values | Change |
|---|---|---|---|
| KNN (k = 31) | **0.620** | 0.394 | **-0.226** |
| MLP (128, 64) | **0.686** | 0.658 | -0.028 |

KNN collapses without scaling: columns in thousands (`days_since_last_review`, `max_term_days`) swamp the 0/1 flags and one-hot columns, so "nearest" means "closest review date". This is the strongest evidence in the project that **scaling is needed for distance-based models**. The MLP also needs scaled inputs for stable gradient training.

**Strengths and limitations on this data.**
- KNN: simple idea, no training step, local patterns. But **slow to predict** (each validation row is compared with all 60,000 training rows: ~50 s), and weak with **192 mostly binary columns** (distances become similar in high dimensions), so it reaches only **0.627** at best.
- MLP: the best non-tree model (**0.686**, close to Random Forest) because it learns interactions; but less interpretable, sensitive to scaling and to the random start, and it over-fits mildly (train 0.755 vs val 0.686).

**Hyperparameters.**
- **KNN `n_neighbors` (k)** (Figure Q3.1): k = 1 copies one neighbour (val 0.589, noisy = high variance); larger k averages more neighbours (0.620 at k = 31); too large blurs local differences (0.615 at k = 61) - the bias/variance trade-off.
- **KNN `weights`**: `'distance'` lets closer neighbours count more: 0.620 -> **0.627** at k = 31.
- **KNN `metric`** (Euclidean used) and `p`: define what "similar" means.
- **MLP `hidden_layer_sizes`** (capacity), **`alpha`** (L2 penalty: 0.0001 -> 0.686, 0.01 -> 0.685; little effect because early stopping already limits over-fitting), **`learning_rate_init`**, **`early_stopping`** (stops when the inner validation score stops improving).

**Your code**

```python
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
```

---

## Q4. Decision Trees

**Your answer**

**How a decision tree learns.** It splits the data with yes/no questions on one feature at a time (e.g. "`max_seats` <= 3.5?"). At each node it tries every feature and threshold and picks the split that makes the child nodes **purest** in tier (largest drop in Gini impurity or entropy). It repeats on each child until a stopping rule (depth, leaf size) is met; each leaf predicts the majority tier of its rows. The result is a set of **if-then rules**: it represents the feature -> tier relationship as **piecewise-constant regions**, so it captures thresholds and interactions naturally (a split on `metro` followed by a split on `min_term_days` is an interaction). Figure Q4.2 shows the first three levels: the root split is on **`metro_zone` (the target-encoded neighbourhood)**.

**Impact of preprocessing.**
- **Scaling does not matter:** splits depend only on the **order** of values, so the tree with raw numeric values scores the same (depth 10: 0.6229 raw vs 0.6228 scaled).
- Outlier caps, missing-value fills and the missing **flags** still matter (a tree cannot split on NaN in scikit-learn, and the flags carry signal - Milestone 2).
- One-hot encoding works but is inefficient for a single tree (one split can only isolate one category); target-encoded `metro_zone` gives it a strong ordered column to split on.

**Strengths and limitations on this data.**
- Strengths: no scaling needed, readable rules, captures interactions, fast (4-12 s).
- Limitations: **high variance / over-fitting** - grown fully, it memorises the training sample (train F1 **1.000**, val **0.579**). Even at its best depth it reaches only **0.624**, below the linear model, because one tree's boundaries are coarse and unstable. This motivates the ensembles in Q5-Q6.

**Hyperparameters** (Figure Q4.1):
- **`max_depth`**: depth 2-6 underfits (val 0.43-0.58, train = val); the best is **depth 10-12 (val 0.623-0.624)**; deeper trees over-fit (depth 20: train 0.949, val 0.591).
- **`min_samples_leaf`**: the smallest group a leaf may hold. 1 -> 0.579 (memorising), **50 -> 0.622**, 200 -> 0.610 (too coarse). It controls complexity like depth, but more smoothly.
- **`criterion`**: Gini vs entropy - almost identical (0.623 vs 0.625 at depth 10).
- Also `min_samples_split`, `max_features` (random features per split) and `ccp_alpha` (cost-complexity pruning).

**Your code**

```python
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
```

---

## Q5. Bagging Ensembles

**Your answer**

**Mechanism.** Bagging (bootstrap aggregating) trains many models on **bootstrap samples** (rows drawn with replacement) and **averages their votes**. Each deep tree over-fits in its own way; averaging cancels much of that variance while keeping the low bias. **Random Forest** adds a second source of randomness: at every split only a random subset of features (`max_features`) is considered, so the trees are less alike and their average is better. **Extra Trees** also picks split thresholds at random. The rows left out of each bootstrap ("out-of-bag", OOB) give a free validation estimate.

**Results on the 60k sample** (Figure Q5.1):

| Model | Val macro F1 |
|---|---|
| One fully grown decision tree | 0.579 |
| Bagging, 100 full trees (all features at every split) | 0.684 |
| Random Forest, 100 trees, `max_features='sqrt'` (default) | 0.684 |
| **Random Forest, 100 trees, `max_features=0.2-0.3`** | **0.693** |
| Extra Trees, 100 trees | 0.673 |

Averaging 100 trees lifts the single tree from 0.579 to 0.684 (+0.105) - the clearest evidence of variance reduction. On the full training split (Kaggle notebook) the default Random Forest reaches **0.7148** and the tuned one **0.7250**.

**Impact of preprocessing.** Like a single tree, a forest is **insensitive to scaling and log transforms** (splits use the order of values). It still needs numeric inputs: one-hot / target encoding, filled values and flags. Long-tail caps matter little to trees.

**Strengths and limitations on this data.**
- Strengths: big gain over one tree, robust to outliers and noisy features, little tuning needed, parallel (all CPU cores), OOB estimate for free.
- Limitations: full-depth trees use a lot of **memory** and are slower to predict; each tree is still grown independently, so the forest does not correct systematic errors - it plateaus below tuned boosting.

**Hyperparameters.**
- **`n_estimators`**: 10 trees -> 0.633, 50 -> 0.676, 100 -> 0.684, 200 -> 0.687 - the vote stabilises and then **flattens** (more trees never over-fit, they only cost time).
- **`max_features`** (most important here): `'sqrt'` (about 14 of 192 columns) -> 0.684; **0.2-0.3 -> 0.693**; 0.5 -> 0.691. With many sparse one-hot columns, `sqrt` often leaves out the strong columns; 0.2-0.3 balances strength and diversity.
- **`min_samples_leaf`**: 1 -> 0.684, 2 -> 0.679, 5 -> 0.670 - deep trees are best inside a forest because averaging removes their variance.
- **`max_depth`**, **`class_weight`** (`'balanced_subsample'` 0.683 - no gain, the tiers are nearly balanced), `bootstrap`, `max_samples`.

**Your code**

```python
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
```

---

## Q6. Boosting Ensembles

**Your answer**

**Mechanism (gradient boosting).** Boosting builds trees **one after another**. It starts from a simple prediction (the tier shares), measures how wrong it is with a loss function (multiclass log-loss), and fits the next small tree to the **gradient of that loss** - the direction that reduces the current errors most. Each new tree's output is shrunk by the **learning rate** and added to the running total; for 4 classes, one tree per class is added at every iteration, and softmax turns the totals into tier probabilities. Unlike bagging (independent trees, averaged), every boosting tree **corrects the trees before it**, so boosting reduces **bias** as well as variance. **HistGradientBoosting** first bins every feature into at most 255 bins, which makes each split search very fast on 222k rows; LightGBM and XGBoost work the same way with different tree-growing rules; **AdaBoost** instead re-weights the misclassified rows.

**Results on the 60k sample:**

| Model | Val macro F1 | Time |
|---|---|---|
| AdaBoost (200 trees of depth 3, SAMME) | 0.646 | 227 s |
| LightGBM (default) | 0.690 | 9 s |
| HistGradientBoosting (default, about 100 trees) | 0.692 | 51 s |
| XGBoost (default) | 0.697 | 12 s |
| **HGB, lr 0.03-0.05, up to 1,500 trees, early stopping** | **0.703** | 276-540 s |

On the full training split (Kaggle notebook) the default HGB scores **0.7018** on validation and **0.7039** on Kaggle - boosting is the strongest single family.

**Impact of preprocessing.** Like all tree models, boosting is **unaffected by scaling and log transforms**: with raw numeric values the default HGB scores exactly the same (**0.6917** vs 0.6917). What matters is the information in the features - encoded categories, target-encoded `metro_zone`, missing flags and the engineered features. HGB can also handle missing values natively.

**Strengths and limitations on this data.**
- Strengths: the best accuracy of any single model; learns thresholds and interactions; fast on large data (binning, multi-threaded); early stopping chooses the number of trees automatically.
- Limitations: many interacting hyperparameters; trees are built sequentially (slower to train at low learning rates - 540 s at lr 0.03); it can **over-fit** - training F1 0.88-0.96 vs validation 0.70; and less interpretable than a single tree or a linear model.

**Hyperparameters** (Figure Q6.1):
- **`learning_rate`**: the shrinkage of each tree. lr 0.3 learns fast but its validation loss **turns up after about 40 trees** (over-fitting; stopped at 112 trees, val 0.689); lr 0.1 -> 320 trees, 0.700; lr 0.05 -> 610 trees, 0.703; lr 0.03 -> 1,145 trees, 0.703. Smaller steps need more trees but reach a lower loss.
- **`max_iter`** (number of trees) together with **`early_stopping`**, `validation_fraction` and `n_iter_no_change`: training stops when the inner validation loss has not improved for 30 iterations, so `max_iter` is only an upper limit.
- **`max_leaf_nodes`** (tree size per step): 15 -> 0.700, 31 -> 0.700, 63 -> 0.701, 127 -> 0.703, but training F1 rises from 0.875 to 0.959 - bigger trees fit more detail and need regularisation.
- **`min_samples_leaf`** and **`l2_regularization`**: limit how small a leaf may be and penalise large leaf values (both chosen high by the search in Q9).
- **`max_features`**, `max_bins`: column sampling per split and the number of bins.

**Your code**

```python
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
```

---

## Q7. Voting and Stacking

**Your answer**

**Mechanisms.** Both combine models from **different families**, so that their different mistakes cancel out.
- **Voting:** every base model predicts, then the votes are combined. **Hard voting** takes the majority class; **soft voting** averages the predicted **probabilities** and takes the highest; **weights** let stronger models count more. Nothing new is learned.
- **Stacking:** a **meta-model** learns how to combine the base models. The base models' probabilities are produced with **cross-validation** (out-of-fold predictions, `cv=3`), so the meta-model never sees predictions made on rows the base model was trained on; a Logistic Regression then learns the best weighting of the 3 x 4 = 12 probability columns. With **`passthrough=True`** the meta-model also receives the original 192 features.

**Base models:** Logistic Regression (linear), Random Forest (200 trees, bagging), HistGradientBoosting (300 iterations, boosting) - three different families. Results (Figure Q7.1):

| Model | Val macro F1 |
|---|---|
| Logistic Regression | 0.660 |
| Random Forest | 0.687 |
| HistGradientBoosting | 0.700 |
| Voting (hard) | 0.697 |
| Voting (soft) | 0.702 |
| Voting (soft, weights 1-1-2) | 0.703 |
| Stacking (LR meta-model) | 0.712 |
| **Stacking + passthrough** | **0.713** |

- **Hard voting (0.697) is below the best base model:** with three voters, the two weaker ones can out-vote HGB. Soft voting is better because confident predictions count more, and giving HGB double weight helps a little more.
- **Stacking is the best model of the whole milestone (+0.013 over HGB alone):** the meta-model learns *when* to trust each base model (e.g. RF and HGB disagree mostly on neighbouring tiers), which a fixed vote cannot do.

**Impact of preprocessing.** The ensembles inherit the needs of their members: Logistic Regression needs the scaled and one-hot inputs, the trees do not care. Using the same Step 10 output for all three keeps one pipeline. The meta-model works on probabilities (already 0-1), so it needs no extra scaling; with passthrough it also uses the scaled features.

**Strengths and limitations on this data.**
- Strengths: the highest score; robust - errors of one family are corrected by another; no single model must be perfect.
- Limitations: **cost** - stacking trains every base model 3 + 1 times (about 16-18 minutes here, vs about 2.5 minutes for HGB alone); harder to explain; the gain over a well-tuned boosting model is small (about 0.01), and weak or very similar base models add little.

**Hyperparameters.**
- Voting: **`voting`** (`'hard'` / `'soft'`), **`weights`** (relative importance of each model), and the choice of **`estimators`** (diverse families work best).
- Stacking: **`final_estimator`** (the meta-model and its own settings, e.g. `C`), **`cv`** (folds used to create the out-of-fold predictions - more folds = more reliable but slower), **`stack_method`** (`'predict_proba'` gives the meta-model more information than labels), **`passthrough`** (+0.002 here).
- Plus every base model's own hyperparameters.

**Your code**

```python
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
```

---

## Q8. Hyperparameter Tuning (HPT) Strategy

**Your answer**

**1. Choosing hyperparameters and their ranges.**
- **Start from what controls complexity:** depth / leaves / leaf size for trees, `C` for linear models, `k` for KNN, learning rate and number of trees for boosting. These decide where the model sits between **underfitting** (too simple: training and validation both low) and **over-fitting** (too complex: training high, validation low) - see the decision-tree depth curve in Figure Q4.1 (depth 2: 0.43 / 0.43; depth 10: 0.67 / 0.62; full depth: 1.00 / 0.58).
- **Centre the range on the default and on what the curves show,** then extend in both directions; use a **log scale** for parameters that act multiplicatively (`C` 0.001-10, learning rate 0.03-0.3) and a linear or doubling scale for counts (`max_leaf_nodes` 15-127, `n_estimators` 10-200).
- **Use the data size:** with 222k rows, small leaf sizes are safe; regularisation (`min_samples_leaf`, `l2_regularization`) matters most for high-capacity models.
- **Use the compute budget:** fix parameters that only cost time (more trees never hurt a forest; early stopping picks the number of boosting trees) and search the ones that change the bias/variance balance.

**2. Cross-validation strategies.** A single hold-out split gives one number that depends on which rows landed in it. **K-fold CV** splits the data into k folds, trains on k-1 and scores on the remaining one, k times, and averages - a more reliable estimate with a spread. Steps: (1) choose k (3-5 here, for time); (2) shuffle; (3) for each fold fit on the other folds and score; (4) report the mean +- std and pick the configuration with the best mean.

Evidence (HGB, 100 iterations, 60k sample; Figure Q8.1, left):

| Strategy | Mean macro F1 | Std | Range |
|---|---|---|---|
| 5 random hold-out splits (80/20) | 0.6904 | 0.0014 | 0.688-0.692 |
| KFold (5, shuffled) | 0.6892 | 0.0042 | 0.684-0.695 |
| StratifiedKFold (5) | 0.6876 | 0.0052 | 0.681-0.696 |

- Scores move by up to **0.015 between folds** - so differences between configurations smaller than about 0.005 are not meaningful.
- **Stratified K-fold** keeps the tier mix the same in every fold: tier 4 is **25.2-25.3%** in each StratifiedKFold fold vs 24.8-25.6% with shuffled KFold, and an **unshuffled KFold on rows sorted by tier is a disaster** (tier 4 = 0%, 0%, 0%, 26%, 100% of the folds). For a classification metric like macro F1, stratification is the safe default.
- **Group K-fold** (`StratifiedGroupKFold`): the same listing appears in several snapshots. With random splits, **14.8% of validation rows were listings already in the training split**, but only **1.7% of test rows** are - so random CV is optimistic, and most for models that memorise. Grouping by listing keeps all copies of a listing in one fold; in the Kaggle notebook this changed the tuned HGB's Kaggle score from **0.6987 to 0.7019**.
- Other strategies: repeated K-fold (lower variance, more cost), time-series split (only for time-ordered predictions), leave-one-out (too expensive here).

**3. Search strategies** (same decision-tree space of 48 combinations, 3-fold stratified CV; Figure Q8.1, right):

| Strategy | How it explores | Fits | Time | Best CV F1 | Best settings |
|---|---|---|---|---|---|
| Grid search | every combination | 144 | 146 s | 0.6204 | depth 10, leaf 1, gini |
| Random search (12 of 48) | random combinations from the space | 36 | 27 s | 0.6204 | **same as grid** |
| Successive halving | all 48 on a small sample, keep the best third, repeat with 3x more rows | 216 (mostly small) | 13 s | 0.6150 | depth 8, leaf 10 |

- **Grid search** is exhaustive and simple, but its cost multiplies with every new parameter.
- **Random search** found the **same optimum in 1/5 of the time**: usually only a few parameters matter, and random sampling covers each one's range well.
- **Successive halving** is the fastest, but it judges candidates on **small data first**, where simpler trees look better - here it picked a shallower tree that scored 0.607 on validation (vs 0.623).
- **Bayesian optimisation** (e.g. Optuna) uses past results to choose the next configuration - efficient for expensive models, at the cost of extra machinery.

**Your code**

```python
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
```

---

## Q9. Hyperparameter Tuning Effects

**Your answer**

Five models were tuned on the 60k training sample with **3-fold stratified cross-validation** (`StratifiedKFold(3, shuffle=True)`, scoring `f1_macro`); the best configuration was then refitted on the whole sample and scored on the validation set.

| Model | Strategy (why) | Search space | Fits | Best configuration | Best CV F1 | Val F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | **Grid** - only 8 combinations, fast model | `C` [0.01, 0.1, 1, 10] x `class_weight` [None, balanced] | 24 | C = 1, balanced | 0.6606 | 0.6619 |
| KNN | **Grid** - 8 combinations | `n_neighbors` [5, 15, 31, 61] x `weights` [uniform, distance] | 24 | k = 31, distance | 0.6186 | 0.6268 |
| Decision Tree | **Grid** (Q8) - cheap fits | `max_depth` [6-20] x `min_samples_leaf` [1-100] x `criterion` | 144 | depth 10, leaf 1, gini | 0.6204 | 0.6228 |
| Random Forest | **Random, 10 of 144** - each fit is slow | `n_estimators` [100, 200], `max_features` [sqrt, 0.2, 0.3], `min_samples_leaf` [1, 2, 4], `max_depth` [None, 30], `class_weight` [None, balanced_subsample] | 30 | 100 trees, max_features 0.3, leaf 2, no depth limit, balanced_subsample | 0.6840 | 0.6914 |
| HistGradientBoosting | **Random, 8 of 54** - slowest model (up to 500 trees per fit) | `learning_rate` [0.05, 0.1], `max_leaf_nodes` [31, 63, 127], `min_samples_leaf` [20, 50, 100], `l2_regularization` [0, 1, 3]; early stopping | 24 | lr 0.05, 127 leaves, min_samples_leaf 100, l2 3.0 | **0.6972** | **0.7070** |

**Why these search spaces.** Each space brackets the default and the best values seen in the single-parameter curves of Q2-Q6: `C` on a log scale around 1 (the curve was flat above 0.1); `k` between the noisy (k = 1) and the blurred (k = 61) ends; tree depth around the 10-12 optimum; `max_features` around the 0.2-0.3 that beat `sqrt` in Q5; for boosting, the learning rates that did not over-fit and the leaf / regularisation values that control the over-fitting seen in Q6.

**Observations.**
- **Random Forest:** the most important parameter is **`max_features`** - all three `sqrt` candidates are at the bottom (0.666-0.674) and all `0.2`/`0.3` candidates at the top (0.680-0.684) (Figure Q9.1, left). `n_estimators` 100 was enough; `max_depth` 30 vs None made little difference.
- **HistGradientBoosting:** the top three candidates all have **`min_samples_leaf = 100`** - large leaves are the main defence against over-fitting; the winner combines **big trees (127 leaves) with strong regularisation (leaf 100, l2 = 3)** and a small learning rate. All 8 candidates are within 0.003 (0.694-0.697), i.e. close to the fold-to-fold noise (std about 0.004) - boosting is fairly robust once early stopping is used (Figure Q9.1, right).
- **Logistic Regression and KNN:** small, stable gains - `class_weight='balanced'` and distance weighting.
- The CV scores are slightly **below** the validation scores because each CV model is trained on only 40k rows (two folds) instead of 60k.

**Your code**

```python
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
```

---

## Q10. Model Score Analysis

**Your answer**

**Before vs after tuning** (same 60k training sample, same 55,726 validation rows; Figure Q10.1):

| Model | Default | Tuned | Change |
|---|---|---|---|
| Decision Tree | 0.5789 | 0.6228 | **+0.044** |
| KNN | 0.6065 | 0.6268 | +0.020 |
| HistGradientBoosting | 0.6917 | **0.7070** | +0.015 |
| Random Forest | 0.6841 | 0.6914 | +0.007 |
| Logistic Regression | 0.6597 | 0.6619 | +0.002 |
| Stacking (LR + RF + HGB, Q7, untuned base models) | - | **0.7133** | best overall |

**Which models improved, and why.**
- **Decision Tree (+0.044):** the default grows until the leaves are pure (depth 39, 12,632 leaves, training F1 1.00) and over-fits; limiting the depth to 10 (737 leaves) removes most of that variance. The biggest gain, because the default is the furthest from a sensible complexity.
- **KNN (+0.020):** k = 5 is too noisy; 31 neighbours with distance weighting average over more similar listings.
- **HistGradientBoosting (+0.015):** the default stops after about 100 trees; the tuned model uses a smaller learning rate, larger trees and strong leaf regularisation - the most valuable gain because it is on the strongest model.
- **Random Forest (+0.007):** the default is already good; the gain comes almost entirely from `max_features` 0.3 instead of `sqrt`.
- **Logistic Regression (+0.002):** almost no change - the regularisation curve was already flat at C = 1; its limit is the linear form, not the settings.

**Full training split (Kaggle notebook, 222,904 rows):** default HGB **0.7018**, default Random Forest **0.7148**, tuned Random Forest **0.7250**, hand-tuned HGB (lr 0.05, 63 leaves, l2 1.0) **0.7352** on the random validation split. On Kaggle, however, the tuned HGB scored **0.6987** and the default HGB **0.7039**. The reason (Q8): with random splits, **14.8% of validation rows are repeated listings** that the model has already seen, so validation over-rewarded the models that memorise. After switching the notebook to a **group split by listing**, the Kaggle score of the tuned HGB rose to **0.7019**, and tuning is now judged on an honest validation set. The next steps are tuning with group folds, refitting the best model on all training rows, and stacking.

**Your code**

```python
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
```

---

## Figures

### Figures for Q1. Model Building Plan
**Figure Q1.1: Validation macro F1 of one default model per family (60k training sample)**

![Figure Q1.1](figures/m4_q1_1_families.png)

### Figures for Q2. Linear Models
**Figure Q2.1: Logistic Regression - training and validation macro F1 for different values of C**

![Figure Q2.1](figures/m4_q2_1_lr_C.png)

**Figure Q2.2: Logistic Regression - strongest coefficients for tier 4**

![Figure Q2.2](figures/m4_q2_2_lr_coef.png)

### Figures for Q3. Other Non-Tree Models
**Figure Q3.1: KNN - validation macro F1 for different numbers of neighbours**

![Figure Q3.1](figures/m4_q3_1_knn_k.png)

### Figures for Q4. Decision Trees
**Figure Q4.1: Decision Tree - training vs validation macro F1 for max_depth and min_samples_leaf**

![Figure Q4.1](figures/m4_q4_1_dt_curves.png)

**Figure Q4.2: First three levels of a decision tree**

![Figure Q4.2](figures/m4_q4_2_dt_top.png)

### Figures for Q5. Bagging Ensembles
**Figure Q5.1: Random Forest - number of trees (with out-of-bag accuracy) and bagging variants**

![Figure Q5.1](figures/m4_q5_1_bagging.png)

### Figures for Q6. Boosting Ensembles
**Figure Q6.1: HistGradientBoosting - inner validation loss per tree for four learning rates, and the effect of tree size**

![Figure Q6.1](figures/m4_q6_1_boosting.png)

### Figures for Q7. Voting and Stacking
**Figure Q7.1: Base models vs voting and stacking ensembles**

![Figure Q7.1](figures/m4_q7_1_voting_stacking.png)

### Figures for Q8. Hyperparameter Tuning Strategy
**Figure Q8.1: Score spread of hold-out, KFold and StratifiedKFold; time and best score of grid, random and successive-halving search**

![Figure Q8.1](figures/m4_q8_1_cv_search.png)

### Figures for Q9. Hyperparameter Effects and Configuration Rationale
**Figure Q9.1: Cross-validation score of every candidate configuration (Random Forest and HistGradientBoosting)**

![Figure Q9.1](figures/m4_q9_1_search_candidates.png)

### Figures for Q10. Model Score Analysis
**Figure Q10.1: Validation macro F1 before and after tuning**

![Figure Q10.1](figures/m4_q10_1_before_after.png)
