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

print("\nPrice tier distribution:")
print((train_df['price_tier'].value_counts(normalize=True).sort_index() * 100).round(2))



# =====================================================================
# STEP 3. Make a validation split NOW (before you learn anything from the data)
# =====================================================================
# Goal : keep part of train untouched to score models fairly later.
# Do   : remove exact duplicates first, then train_test_split(test_size=0.2, stratify=y, random_state=42).
#        Do the EDA below on the training part only.
# Note : rows in train / validation; tier mix is the same in both (stratify).



# =====================================================================
# STEP 4. Univariate EDA - one feature group at a time
# =====================================================================
# Goal : learn what each group of columns looks like.
# Groups: Operator, Location, Property, Amenities, Snapshot, Stay rules, Availability, Reviews, Compliance
# Do   : for each column in the group -> profile(train_df, col, test_df)   (from column_eda.py)
#        numeric: range, skew, zeros, outliers | text: top values, rare values, test-only values
# Note : 2-4 bullets PER GROUP + surprises (near-constant, impossible values, lists/dates stored as text).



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
# Do   : drop duplicates (train only); fix impossible/placeholder values (e.g. cap max_term_days);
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



# =====================================================================
# STEP 12. Compare models, then tune the best one
# =====================================================================
# Goal : pick the model family and settings that score best on validation.
# Do   : try a few (LogisticRegression, RandomForest, HistGradientBoosting...); same features, same validation.
#        Tune the best (learning_rate, max_leaf_nodes, max_iter...). Check classification_report per tier.
# Note : table of model -> validation macro F1; weakest tier.



# =====================================================================
# STEP 13. Final model and Kaggle submission
# =====================================================================
# Goal : the best model trained on ALL training rows, predictions for test.
# Do   : refit pipeline + model on all (de-duplicated) train rows; predict test_df.
#        submission = pd.DataFrame({'ID': test_df['space_id'], 'price_tier': predictions})
#        submission.to_csv('/kaggle/working/submission.csv', index=False)
# Check: 114,538 rows, header 'ID,price_tier', tiers 1-4, no missing; compare with your previous submission.




