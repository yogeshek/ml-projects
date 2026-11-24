import os
import pandas as pd

# Works on Kaggle and locally, from any folder: local files are read from this script's own folder
KAGGLE_DIR = '/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset'
if os.path.exists(KAGGLE_DIR):
    DATA_DIR = KAGGLE_DIR
else:
    DATA_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), low_memory=False)
test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'), low_memory=False)

# print(train_df.head())

columns = train_df.columns.tolist()
print(columns)

columns = ['space_id', 'operator_ref', 'operator_platform_age_years', 'operator_platform_age_months',
           'operator_active_years', 'operator_active_months', 'operator_class', 'operator_certified',
           'operator_portfolio_size', 'operator_has_avatar', 'operator_id_verified', 'zone', 'borough',
           'geo_lat', 'geo_lon', 'space_class', 'access_type', 'max_seats', 'utility_rooms', 'zones',
           'workstations', 'facilities', 'snapshot_start_date', 'snapshot_end_date', 'min_term_days',
           'max_term_days', 'min_term_floor', 'min_term_ceiling', 'max_term_floor', 'max_term_ceiling',
           'min_term_avg', 'max_term_avg', 'bookable', 'open_slots_a', 'open_slots_b', 'open_slots_c',
           'open_slots_d', 'review_count', 'review_count_12m', 'review_count_30d', 'open_slots_e',
           'review_count_prev_yr', 'booked_load', 'first_review_date', 'last_review_date', 'score_overall',
           'score_accuracy', 'score_condition', 'score_onboarding', 'score_support', 'score_access',
           'score_value', 'compliance_status', 'operator_metro_units', 'operator_metro_whole', 'operator_metro_private',
           'operator_metro_shared', 'reviews_per_month', 'metro', 'price_tier']

train_data = train_df[columns]


# =====================================================================
# STEP 1. Overview of the whole dataset
# =====================================================================
# Goal : know what you are working with before looking at any single column.
# Do   : shape of train and test; data types (how many numeric vs text);
#        missing % per column (top 15); exact duplicate rows (ignore space_id);
#        do train and test have the same columns (test has no price_tier)?
# Hints: .shape, .dtypes.value_counts(), .isna().mean(), .drop(columns='space_id').duplicated().sum()
# Note : rows/columns, types, worst missing columns, number of duplicates.

# --- 1a. Size of train and test
train_shape = train_df.shape
test_shape = test_df.shape
print(f"Train shape: {train_shape}, Test shape: {test_shape}")

# --- 1b. Columns in train but not in test (should only be the target)
only_in_train = set(train_df.columns) - set(test_df.columns)
only_in_test = set(test_df.columns) - set(train_df.columns)
print("\nColumns only in train:", only_in_train)
print("Columns only in test :", only_in_test)

# --- 1c. Data types: how many numeric vs text columns
print("\nColumns per data type:")
print(train_df.dtypes.value_counts())

text_cols = train_df.select_dtypes(include='object').columns.tolist()
print("\nText (object) columns:", text_cols)

# --- 1d. Missing values: % per column, worst 15
missing_pct = (train_df.isna().mean() * 100).round(2)
missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
print(f"\nColumns with missing values: {len(missing_pct)} of {train_df.shape[1]}")
print(missing_pct.head(15))

print(f"Total missing cells: {train_df.isna().values.mean() * 100:.2f}%")
print(f"Rows with at least one missing value: {train_df.isna().any(axis=1).mean() * 100:.1f}%")

# --- 1e. Exact duplicate rows (ignoring space_id, which is unique per row)
duplicates = train_df.drop(columns='space_id').duplicated().sum()
print(f"\nExact duplicate rows (extra copies): {duplicates} ({duplicates / len(train_df) * 100:.2f}% of train)")

# --- 1f. Columns with only one value, or almost only one value (>= 95% of rows)
top_share = train_df.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
near_constant = top_share[top_share >= 0.95].round(3).sort_values(ascending=False)
print("\nNear-constant columns (most common value share):")
print(near_constant)

# Notes for Step 1 (fill in after running):
# - Train 279,746 x 60, test 114,538 x 59; only difference is price_tier
# - 17 int / 26 float / 17 text columns
# - ...

# =====================================================================
# STEP 2. The target (price_tier)
# =====================================================================
# Goal : understand what you predict and how it is scored.
# Do   : count and % of each tier; ratio of largest to smallest class; any missing?
# Hints: .value_counts(normalize=True).sort_index(), a bar chart
# Note : balanced or not? which metric (macro F1) and what a "predict tier 2 always" baseline scores.

#2a. count and % of each tier
tier_counts = train_df['price_tier'].value_counts().sort_index()
tier_pct = (tier_counts / len(train_df) * 100).round(2)
print("\nPrice tier counts:")
print(pd.DataFrame({'count': tier_counts, 'percent': tier_pct}))

#2b. ratio of largest to smallest class
ratio = tier_counts.max() / tier_counts.min()
print(f"\nRatio of Largest to smallest class: {ratio:.2f}")

#2c. any missing?
missing_tiers = train_df['price_tier'].isna().sum()
print(f"\nMissing price_tier values: {missing_tiers} ({missing_tiers / len(train_df) * 100:.2f}% of train)")

#2d. bar chart of price_tier distribution
import matplotlib.pyplot as plt
tier_counts.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title('Price Tier Distribution')
plt.xlabel('Price Tier')
plt.ylabel('Count')
plt.show()


# =====================================================================
# STEP 3. Make a validation split NOW (before you learn anything from the data)
# =====================================================================
# Goal : keep part of train untouched to score models fairly later.
# Do   : remove exact duplicates first, then train_test_split(test_size=0.2, stratify=y, random_state=42).
#        Do the EDA below on the training part only.
# Note : rows in train / validation; tier mix is the same in both (stratify).

train_df = train_df.drop_duplicates(subset=train_df.columns.difference(['space_id']))

from sklearn.model_selection import train_test_split
train_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df['price_tier'], random_state=42)

# =====================================================================
# STEP 4. Univariate EDA - one feature group at a time
# =====================================================================
# Goal : learn what each group of columns looks like.
# Groups: Operator, Location, Property, Amenities, Snapshot, Stay rules, Availability, Reviews, Compliance
# Do   : for each column in the group -> profile(train_df, col, test_df)   (from column_eda.py)
#        numeric: range, skew, zeros, outliers | text: top values, rare values, test-only values
# Note : 2-4 bullets PER GROUP + surprises (near-constant, impossible values, lists/dates stored as text).

rows = []
for c in train_df.columns:
    s = train_df[c]
    row = {'column': c, 'dtype': str(s.dtype), 'missing_%': round(s.isna().mean() * 100, 1),
           'distinct': s.nunique()}
    if pd.api.types.is_numeric_dtype(s):
        q1, q3 = s.quantile([0.25, 0.75])
        row.update({'min': s.min(), 'median': s.median(), 'max': s.max(), 'skew': round(s.skew(), 2),
                    'outlier_%': round(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).mean() * 100, 1)})
    else:
        row['top_value'] = s.value_counts().index[0]
        row['top_%'] = round(s.value_counts(normalize=True).iloc[0] * 100, 1)
    rows.append(row)

summary = pd.DataFrame(rows).set_index('column')
print(summary.to_string())
# num_summary = summary.select_dtypes(include=['number']).sort_values(by='missing_%', ascending=False)
# text_summary = summary.select_dtypes(include=['object']).sort_values(by='missing_%', ascending=False)
# from IPython.display import display
# display(num_summary.style.background_gradient(cmap='Blues', subset=['missing_%', 'outlier_%']))
# display(text_summary.style.background_gradient(cmap='Blues', subset=['missing_%', 'top_%']))  

import matplotlib.pyplot as plt

# Data for EDA: the TRAINING part only. After Step 3 is written, change this to:
#   eda_df = X_train.assign(price_tier=y_train)
eda_df = train_df

# ---------- Example: one feature, 'zones' (Property group, likely the number of bedrooms) ----------
col = 'zones'

# --- 4a. Basic info: type, missing values, number of different values
print(f"\n===== {col} =====")
print("Data type        :", eda_df[col].dtype)
print(f"Missing          : {eda_df[col].isna().sum():,} rows ({eda_df[col].isna().mean() * 100:.2f}%)")
print("Distinct values  :", eda_df[col].nunique())

# --- 4b. Summary statistics (missing values are ignored)
print("\nSummary statistics:")
print(eda_df[col].describe().round(2))

# --- 4c. Most common values (useful because zones is a small whole-number count)
print("\nMost common values (% of non-missing rows):")
print((eda_df[col].value_counts(normalize=True).head(8) * 100).round(2))

# --- 4d. Shape of the distribution
print(f"\nSkew: {eda_df[col].skew():.2f}   (0 = symmetric, above 1 = long right tail)")
print(f"Zeros: {(eda_df[col] == 0).mean() * 100:.2f}% of rows")

# --- 4e. Outliers: IQR rule, and how extreme the top values are
q1, q3 = eda_df[col].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outliers = eda_df[col][(eda_df[col] < lower) | (eda_df[col] > upper)]
print(f"\nIQR rule: values outside {lower:g} to {upper:g} -> {len(outliers):,} rows ({len(outliers) / eda_df[col].notna().sum() * 100:.2f}%)")
print(f"99th percentile: {eda_df[col].quantile(0.99):g}   |   max: {eda_df[col].max():g}")
print("Largest values:", sorted(eda_df[col].dropna().unique())[-8:])

# --- 4f. Does the test set look the same?
print(f"\nTest missing: {test_df[col].isna().mean() * 100:.2f}%   |   test median: {test_df[col].median():g}   |   test max: {test_df[col].max():g}")

# --- 4g. Plots: histogram (shape) and box plot (outliers)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(eda_df[col].dropna().clip(upper=10), bins=range(0, 12), color='#2a78d6', edgecolor='white')
axes[0].set_title(f'{col} distribution (10 = 10 or more)')
axes[0].set_xlabel(col)
axes[0].set_ylabel('Rows')
axes[1].boxplot(eda_df[col].dropna(), vert=False)
axes[1].set_title(f'{col} box plot (dots = IQR outliers)')
plt.tight_layout()
plt.show()

# Notes for 'zones' (written after running):
# - Numeric (float), whole-number room count: 36 distinct values, median 1, middle 50% between 1 and 2.
# - 17.3% missing in train, 18.4% in test -> needs imputing; check in Step 5 whether missingness predicts the tier.
# - Strong right skew (6.83): 58% have 1, 26% have 2, 10% have 3; only ~1% have 5 or more.
# - Extremes: 99th percentile 5 but max 50 (values 31-50 exist) -> cap at the 99th percentile.
# - IQR flags 5.2% (anything >= 4), but 4-5 bedrooms are genuine -> use the IQR only to find candidates.
# - Test looks the same (median 1, max 50), so the same treatment works for both.



# =====================================================================
# STEP 5. Bivariate EDA - each feature vs the target
# =====================================================================
# Goal : find which columns matter, and in what shape.
# Do   : (a) rank ALL numeric columns by Spearman with price_tier; categorical ones by cramers_v
#        (b) look closely only at the top 8-10 with vs_target(train_df, col): decile table / tier mix
#        (c) for columns with missing values: tier mix when missing vs present
# Note : top features + direction + shape (straight / flattening / jump); missingness that predicts the tier.



# =====================================================================
# STEP 6. Multivariate EDA - features vs each other
# =====================================================================
# Goal : find redundant columns and effects that depend on another column.
# Do   : (a) Spearman correlation inside each group; pairs with |rho| >= 0.9 = redundant
#        (b) heatmap of all numeric columns
#        (c) interactions: within_group(train_df, col, 'metro') for your 3-4 strongest features
# Note : redundant groups (keep one each) and interactions to engineer later.



# =====================================================================
# STEP 7. Data cleaning decisions
# =====================================================================
# Goal : fix data problems found in steps 1-6.
# Do   : (duplicates were already removed in Step 3, before the split - only report it here)
#        fix impossible/placeholder values (e.g. cap max_term_days);
#        decide which columns to drop (IDs, near-constant, redundant, mostly missing).
# Note : one line per issue: problem -> error or genuine -> action -> reason.



# =====================================================================
# STEP 8. Missing values and outliers
# =====================================================================
# Goal : fill gaps and tame extremes without losing information.
# Do   : per group choose: median / 0 / flag + median / drop; cap at the 99th percentile; log1p long tails.
#        Learn every value (medians, caps) on the TRAINING part only.
# Note : method per column group + before/after (mean, skew, % of rows changed).



# =====================================================================
# STEP 9. Feature engineering
# =====================================================================
# Goal : turn unusable columns into numbers and add useful combinations.
# Do   : dates -> elapsed days; facilities -> count + amenity flags; coordinates -> distance from metro centre;
#        ratios / interactions from step 6. Check each new feature with Spearman vs the target.
# Note : each new feature + why + its link to the tier.



# =====================================================================
# STEP 10. Encoding and scaling (put it all in one Pipeline / ColumnTransformer)
# =====================================================================
# Goal : one fitted object that turns raw rows into model-ready numbers, the same way for train/val/test.
# Do   : one-hot (few values), rare-grouped one-hot, target encoding (many values), 1/0 flags,
#        StandardScaler (only needed for linear models / KNN / MLP).
#        fit on the training part, transform validation and test.
# Note : number of columns before/after; same columns in train, validation and test.



# =====================================================================
# STEP 11. Baseline models
# =====================================================================
# Goal : know the floor every real model must beat.
# Do   : DummyClassifier(most_frequent), then one simple real model (LogisticRegression or default HistGradientBoosting).
#        Score with f1_score(y_val, pred, average='macro').
# Note : baseline scores.
# Needs: X_train_enc, y_train, X_val_enc, y_val from Step 10.

import time
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

results = {}   # model name -> validation macro F1 (filled by score())

# --- 11a. Helper: fit on train, predict validation, print and save the macro F1
def score(name, model):
    start = time.time()
    model.fit(X_train_enc, y_train)
    pred = model.predict(X_val_enc)
    f1 = f1_score(y_val, pred, average='macro')
    results[name] = round(f1, 4)
    print(f"{name:35} macro F1 = {f1:.4f}   ({time.time() - start:.0f}s)")
    return model

# --- 11b. Dummy models: the floor (no learning at all)
score('Dummy (most frequent)', DummyClassifier(strategy='most_frequent'))
score('Dummy (stratified)', DummyClassifier(strategy='stratified', random_state=42))

# --- 11c. One simple linear model and one default tree model
score('LogisticRegression', LogisticRegression(max_iter=1000))
hgb = score('HGB (default)', HistGradientBoostingClassifier(random_state=42))

# Notes for Step 11 (fill in after running):
# - Dummy most frequent = ..., stratified = ... -> the floor
# - LogisticRegression = ... (straight-line model, misses curves and interactions)
# - HGB default = 0.7018 on validation, 0.7039 on Kaggle -> validation can be trusted



# =====================================================================
# STEP 12. Compare models, then tune the best one
# =====================================================================
# Goal : pick the model family and settings that score best on validation.
# Do   : try a few (LogisticRegression, RandomForest, HistGradientBoosting...); same features, same validation.
#        Tune the best (learning_rate, max_leaf_nodes, max_iter...). Check classification_report per tier.
# Note : table of model -> validation macro F1; weakest tier.
# Tip  : run one model per cell - each can take a few minutes on Kaggle CPU.

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# --- 12a. Random Forest: many deep trees, each on a random sample; votes are averaged
rf = score('RandomForest', RandomForestClassifier(
    n_estimators=200, min_samples_leaf=2, max_features='sqrt', n_jobs=-1, random_state=42))

# --- 12b. HGB tuned: smaller steps, more and bigger trees, stops when validation stops improving
hgb_tuned = score('HGB (tuned)', HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=1500, max_leaf_nodes=63, l2_regularization=1.0,
    early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=42))

# --- 12c. HGB with RandomizedSearchCV: try random combinations of settings, keep the best
#          Each combination is scored with 3-fold cross-validation (macro F1) on a 60,000-row sample
#          of train, to keep it fast; the best settings are then refit on all train rows and scored on validation.
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

param_options = {
    'learning_rate': [0.03, 0.05, 0.08, 0.1],
    'max_leaf_nodes': [31, 63, 127],
    'min_samples_leaf': [20, 50, 100],
    'l2_regularization': [0.0, 0.5, 1.0, 3.0],
    'max_features': [0.5, 0.8, 1.0],          # share of columns each split may look at
}

search = RandomizedSearchCV(
    HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, validation_fraction=0.1,
                                   n_iter_no_change=30, random_state=42),
    param_distributions=param_options,
    n_iter=15,                                 # 15 random combinations (out of 432)
    scoring='f1_macro',
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    n_jobs=-1, random_state=42, verbose=1)

sample = X_train_enc.sample(60000, random_state=42)
start = time.time()
search.fit(sample, y_train.loc[sample.index])
print(f"Search done in {time.time() - start:.0f}s")
print("Best settings :", search.best_params_)
print(f"Best CV macro F1 (sample): {search.best_score_:.4f}")

# Top 5 combinations, to see which settings matter
cv_table = pd.DataFrame(search.cv_results_).sort_values('rank_test_score')
print(cv_table[['params', 'mean_test_score', 'std_test_score']].head(5).to_string())

# Refit the best settings on ALL train rows and score on validation (same as every other model)
hgb_search = score('HGB (RandomizedSearchCV)', HistGradientBoostingClassifier(
    max_iter=1500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
    random_state=42, **search.best_params_))

# --- 12d. LightGBM: boosting like HGB, plus each tree sees 80% of rows and 80% of columns
lgbm = score('LightGBM', LGBMClassifier(
    n_estimators=1500, learning_rate=0.05, num_leaves=63,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=42, n_jobs=-1, verbose=-1))

# --- 12e. XGBoost: needs tiers 0-3, so subtract 1 to train and add 1 back after predicting
start = time.time()
xgb = XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=8,
                    subsample=0.8, colsample_bytree=0.8,
                    tree_method='hist', random_state=42, n_jobs=-1)
xgb.fit(X_train_enc, y_train - 1)
xgb_pred = xgb.predict(X_val_enc) + 1
results['XGBoost'] = round(f1_score(y_val, xgb_pred, average='macro'), 4)
print(f"{'XGBoost':35} macro F1 = {results['XGBoost']:.4f}   ({time.time() - start:.0f}s)")

# --- 12f. CatBoost: boosting with symmetric trees (same split on every level), robust with default settings
#          predict() returns a column (n rows x 1), so .ravel() flattens it to a plain list of tiers
start = time.time()
cat = CatBoostClassifier(iterations=1000, learning_rate=0.08, depth=8,
                         random_seed=42, thread_count=-1, verbose=0)
cat.fit(X_train_enc, y_train)
cat_pred = cat.predict(X_val_enc).ravel()
results['CatBoost'] = round(f1_score(y_val, cat_pred, average='macro'), 4)
print(f"{'CatBoost':35} macro F1 = {results['CatBoost']:.4f}   ({time.time() - start:.0f}s)")

# --- 12g. Balanced class weights: macro F1 counts all 4 tiers equally, so help the weaker ones
lgbm_bal = score('LightGBM (balanced)', LGBMClassifier(
    n_estimators=1500, learning_rate=0.05, num_leaves=63,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight='balanced',
    random_state=42, n_jobs=-1, verbose=-1))

# --- 12h. Comparison table: every model from Step 11 and Step 12, best first
comparison = pd.DataFrame({'macro_F1': results}).sort_values('macro_F1', ascending=False)
print(comparison)

comparison['macro_F1'].sort_values().plot(kind='barh', color='#2a78d6', figsize=(8, 4))
plt.title('Validation macro F1 by model')
plt.xlabel('macro F1')
plt.tight_layout()
plt.show()

# --- 12i. Per-tier report for the best model: which tier is weakest?
best_model = lgbm   # change to the model with the highest score in the table above
                    # (for XGBoost add + 1 to predict; for CatBoost add .ravel())
print(classification_report(y_val, best_model.predict(X_val_enc)))

# Notes for Step 12 (fill in after running):
# - Best model: ... with macro F1 ... (vs HGB default 0.7018)
# - Boosting (HGB / LightGBM / XGBoost / CatBoost) beats RandomForest / LogisticRegression because ...
# - Balanced weights: helped / did not help macro F1
# - Weakest tier: ... (usually a middle tier, confused with its neighbours)


# =====================================================================
# STEP 13. Final model and Kaggle submission
# =====================================================================
# Goal : the best model trained on ALL training rows, predictions for test.
# Do   : refit pipeline + model on all (de-duplicated) train rows; predict test_df.
#        submission = pd.DataFrame({'ID': test_df['space_id'], 'price_tier': predictions})
#        submission.to_csv('/kaggle/working/submission.csv', index=False)
# Check: 114,538 rows, header 'ID,price_tier', tiers 1-4, no missing; compare with your previous submission.




