import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

BASE_DIR = os.path.dirname(__file__)
TARGET = 'price_tier'

# ========== Load a 50% random sample of train (file is too large to load whole) ==========
rng = np.random.default_rng(42)
train_df = pd.read_csv(
    os.path.join(BASE_DIR, 'train.csv'),
    skiprows=lambda i: i > 0 and rng.random() > 0.50,
    low_memory=False,
)
test_df = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'), low_memory=False)


# ========== Feature engineering (row-wise only, so it is safe to apply to train and test) ==========
BOOL_COLS = ['operator_certified', 'operator_has_avatar', 'operator_id_verified']
DROP_COLS = ['space_id', 'operator_ref', 'borough', 'bookable',
             'snapshot_start_date', 'snapshot_end_date', 'first_review_date', 'last_review_date']


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in BOOL_COLS:
        df[col] = df[col].map({'t': 1, 'f': 0}).fillna(0).astype(int)

    df['has_borough'] = df['borough'].notna().astype(int)

    snap_start = pd.to_datetime(df['snapshot_start_date'])
    snap_end = pd.to_datetime(df['snapshot_end_date'])
    df['snapshot_month'] = snap_start.dt.month
    df['snapshot_length_days'] = (snap_end - snap_start).dt.days

    df['has_reviews'] = df['first_review_date'].notna().astype(int)
    df['days_since_first_review'] = (snap_start - pd.to_datetime(df['first_review_date'])).dt.days
    df['days_since_last_review'] = (snap_start - pd.to_datetime(df['last_review_date'])).dt.days

    df['facilities'] = df['facilities'].fillna('[]')
    df['facility_count'] = df['facilities'].str.count(r'FCL-\d+')

    return df.drop(columns=DROP_COLS)


train_fe = engineer(train_df)
test_fe = engineer(test_df)

X_train = train_fe.drop(columns=TARGET)
y_train = train_fe[TARGET]
X_test = test_fe

# ========== Column groups ==========
onehot_cols = ['operator_class', 'access_type', 'compliance_status', 'metro']
rare_onehot_cols = ['space_class']
target_cols = ['zone']
text_list_col = 'facilities'
num_cols = [c for c in X_train.columns
            if c not in onehot_cols + rare_onehot_cols + target_cols + [text_list_col]]

# ========== Preprocessor ==========
preprocessor = ColumnTransformer([
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), onehot_cols),
    ('rare_onehot', OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist',
                                  sparse_output=False), rare_onehot_cols),
    # price_tier is ordered 1-4, so it can be encoded as a continuous target (sklearn 1.3 has no multiclass mode)
    ('target', TargetEncoder(target_type='continuous', random_state=42), target_cols),
    # Multi-hot: one 0/1 column per FCL-xxx code found in the JSON list
    ('facilities', CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True), text_list_col),
    ('num', SimpleImputer(strategy='median'), num_cols),
], sparse_threshold=0, verbose_feature_names_out=False)

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Split BEFORE fitting the preprocessor so the validation rows never influence the encoders
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

# ========== Baseline: Dummy regressor ==========
for strategy in ['mean', 'median']:
    dummy = DummyRegressor(strategy=strategy)
    dummy.fit(X_tr, y_tr)
    pred = dummy.predict(X_val)
    tier_pred = np.clip(np.round(pred), 1, 4)
    print(f"\nDummyRegressor ({strategy}) -> predicts {pred[0]:.3f} for every row")
    print(f"  MAE:  {mean_absolute_error(y_val, pred):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_val, pred)):.4f}")
    print(f"  R2:   {r2_score(y_val, pred):.4f}")
    print(f"  Accuracy after rounding to a tier: {accuracy_score(y_val, tier_pred):.4f}")

# ========== Baseline: Dummy classifier ==========
for strategy in ['most_frequent', 'stratified', 'uniform']:
    dummy_clf = DummyClassifier(strategy=strategy, random_state=42)
    dummy_clf.fit(X_tr, y_tr)
    pred = dummy_clf.predict(X_val)
    print(f"\nDummyClassifier ({strategy})")
    print(f"  Accuracy: {accuracy_score(y_val, pred):.4f}")
    print(f"  Macro F1: {f1_score(y_val, pred, average='macro'):.4f}")
    print(f"  MAE (tiers off): {mean_absolute_error(y_val, pred):.4f}")

# ========== Random Forest classifier ==========
model = Pipeline([
    ('prep', preprocessor),
    ('rf', RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)),
])

model.fit(X_tr, y_tr)
pred = model.predict(X_val)
print("\nRandomForestClassifier (validation)")
print(f"  Accuracy: {accuracy_score(y_val, pred):.4f}")
print(f"  Macro F1: {f1_score(y_val, pred, average='macro'):.4f}")
print(f"  MAE (tiers off): {mean_absolute_error(y_val, pred):.4f}")

# ========== Kaggle submission: refit on all sampled train rows, predict test ==========
model.fit(X_train, y_train)
submission = pd.DataFrame({
    'space_id': test_df['space_id'],
    'price_tier': model.predict(X_test).astype(int),
})
submission_path = os.path.join(BASE_DIR, 'submission.csv')
submission.to_csv(submission_path, index=False)
print(f"\nSaved {len(submission)} rows to {submission_path}")
print(submission['price_tier'].value_counts(normalize=True).sort_index().round(3).to_string())
