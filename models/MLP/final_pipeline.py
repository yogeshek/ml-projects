"""
End-to-end pipeline following transform.md:
  1. Remove duplicates
  2. Learn every fitted step on the training split only (FeatureBuilder)
  3. Compare Random Forest vs HistGradientBoosting on validation macro F1
  4. Refit the best model on all training data and write submission.csv
"""
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

# Works both on Kaggle and locally: Kaggle reads from /kaggle/input and must save to /kaggle/working
KAGGLE_DIR = '/kaggle/input/competitions/workstation-rental-price-tier-prediction/kaggle_ready_dataset'
if os.path.exists(KAGGLE_DIR):
    DATA_DIR, OUT_DIR = KAGGLE_DIR, '/kaggle/working'
else:
    DATA_DIR = OUT_DIR = (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
REF_DATE = pd.Timestamp('2024-07-31')
TARGET = 'price_tier'

DROP_COLS = ['operator_ref', 'operator_platform_age_months', 'operator_active_months',
             'operator_has_avatar', 'operator_id_verified', 'bookable', 'score_onboarding',
             'operator_metro_shared', 'borough', 'operator_active_years', 'min_term_floor',
             'min_term_ceiling', 'min_term_avg', 'max_term_floor', 'max_term_ceiling', 'max_term_avg',
             'open_slots_b', 'open_slots_c', 'open_slots_e', 'review_count_12m', 'review_count_30d',
             'review_count_prev_yr', 'booked_load', 'score_accuracy', 'score_condition',
             'score_support', 'score_value', 'operator_metro_units', 'operator_metro_whole']
OHE_COLS = ['metro', 'access_type', 'compliance_status', 'operator_class', 'max_term_group']
ROOM_COLS = ['zones', 'workstations', 'utility_rooms']
SIZE_COLS = ['max_seats'] + ROOM_COLS


class FeatureBuilder:
    """Learns everything from the data passed to fit_transform, then applies it with transform."""

    def _row_wise(self, df):
        """Steps that need nothing learned from data (safe to apply to any set)."""
        df = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

        # Yes/no flag + operator_missing (all operator columns are missing together)
        df['operator_missing'] = df['operator_certified'].isna().astype(int)
        df['operator_certified'] = df['operator_certified'].map({'t': 1, 'f': 0}).fillna(0).astype(int)

        # Snapshot dates -> month and window length
        start = pd.to_datetime(df['snapshot_start_date'])
        end = pd.to_datetime(df['snapshot_end_date'])
        df['snapshot_month'] = start.dt.month
        df['snapshot_length_days'] = (end - start).dt.days

        # Review dates -> elapsed time from a fixed date (reviews end July 2024)
        first = pd.to_datetime(df['first_review_date'])
        last = pd.to_datetime(df['last_review_date'])
        df['has_reviews'] = first.notna().astype(int)
        df['years_since_first_review'] = ((REF_DATE - first).dt.days / 365.25).fillna(-1)
        df['days_since_last_review'] = (REF_DATE - last).dt.days.fillna(-1)
        df['reviews_per_month'] = df['reviews_per_month'].fillna(0)

        # Stay limits: cap the "no limit" placeholders and bin into policy groups
        capped = df['max_term_days'].clip(upper=1125)
        df['max_term_group'] = pd.cut(capped, bins=[0, 30, 365, 1124, 1125],
                                      labels=['up_to_30', '31_to_365', '366_to_1124', 'no_limit']
                                      ).astype(str).replace('nan', 'unknown')

        # Availability -> share of the window that is free
        df['fully_available'] = (df['open_slots_a'] == 30).astype(int)
        df['avail_share_30d'] = df['open_slots_a'] / 30
        df['avail_share_365d'] = df['open_slots_d'] / 365

        # Amenities
        df['facilities'] = df['facilities'].fillna('[]')
        df['facility_count'] = df['facilities'].str.count(r'FCL-\d+')

        df['metro_zone'] = df['metro'] + '_' + df['zone']
        return df.drop(columns=['snapshot_start_date', 'snapshot_end_date', 'first_review_date',
                                'last_review_date', 'max_term_days', 'open_slots_a', 'open_slots_d'])

    def _apply_learned(self, df, zone_te_values=None):
        """Steps that use values learned in fit_transform."""
        # Distance from the metro centre (centres learned from training rows)
        df = df.join(self.centres, on='metro')
        df['dist_from_centre'] = np.sqrt((df['geo_lat'] - df['centre_lat']) ** 2 +
                                         (df['geo_lon'] - df['centre_lon']) ** 2)
        df = df.drop(columns=['geo_lat', 'geo_lon', 'centre_lat', 'centre_lon'])

        # Target-encoded neighbourhood (cross-fitted values for training rows, learned averages otherwise)
        df['zone_te'] = (zone_te_values if zone_te_values is not None
                         else self.zone_te.transform(df[['metro_zone']]).ravel())
        df = df.drop(columns=['zone', 'metro_zone'])

        # Room counts: missing flag -> grouped median -> cap
        seats = df['max_seats'].clip(upper=self.caps['max_seats'])
        key = pd.DataFrame({'access_type': df['access_type'], 'seats': seats}, index=df.index)
        group_fill = key.join(self.group_median, on=['access_type', 'seats'])
        for col in ROOM_COLS:
            df[col + '_missing'] = df[col].isna().astype(int)
            fill = group_fill[col].fillna(seats.map(self.seats_median[col])).fillna(self.overall_median[col])
            df[col] = df[col].fillna(fill)
        df[SIZE_COLS] = df[SIZE_COLS].clip(upper=self.caps, axis=1)

        # Medians for the remaining numeric gaps, then the monthly-stay flag
        for col, value in self.medians.items():
            df[col] = df[col].fillna(value)
        df['min_term_days'] = df['min_term_days'].clip(upper=365)
        df['monthly_min'] = (df['min_term_days'] >= 28).astype(int)

        # One-hot (low cardinality), rare-grouped one-hot (space_class), multi-hot (facilities)
        ohe = pd.DataFrame(self.ohe.transform(df[OHE_COLS]), index=df.index,
                           columns=self.ohe.get_feature_names_out(OHE_COLS))
        space = pd.DataFrame(self.space_ohe.transform(df[['space_class']]), index=df.index,
                             columns=self.space_ohe.get_feature_names_out(['space_class']))
        fcl = pd.DataFrame(self.fcl_vec.transform(df['facilities']).toarray().astype('uint8'), index=df.index,
                           columns=['fcl_' + c for c in self.fcl_vec.get_feature_names_out()])
        df = df.drop(columns=OHE_COLS + ['space_class', 'facilities'])
        return pd.concat([df, ohe, space, fcl], axis=1)

    def fit_transform(self, raw, y):
        df = self._row_wise(raw)

        self.centres = (df.groupby('metro')[['geo_lat', 'geo_lon']].median()
                        .rename(columns={'geo_lat': 'centre_lat', 'geo_lon': 'centre_lon'}))
        self.zone_te = TargetEncoder(target_type='continuous', smooth='auto', cv=5, random_state=42)
        zone_te_values = self.zone_te.fit_transform(df[['metro_zone']], y).ravel()   # cross-fitted

        self.caps = df[SIZE_COLS].quantile(0.99)
        seats = df['max_seats'].clip(upper=self.caps['max_seats'])
        self.group_median = df.groupby([df['access_type'].rename('access_type'), seats.rename('seats')])[ROOM_COLS].median()
        self.seats_median = df.groupby(seats)[ROOM_COLS].median()
        self.overall_median = df[ROOM_COLS].median()
        self.medians = df[['min_term_days', 'operator_portfolio_size', 'operator_platform_age_years',
                           'score_overall', 'score_access']].median().to_dict()

        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(df[OHE_COLS])
        self.space_ohe = OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist',
                                       sparse_output=False).fit(df[['space_class']])
        self.fcl_vec = CountVectorizer(token_pattern=r'FCL-\d+', lowercase=False, binary=True,
                                       min_df=0.01).fit(df['facilities'])

        out = self._apply_learned(df, zone_te_values)
        self.columns_ = out.columns
        return out

    def transform(self, raw):
        out = self._apply_learned(self._row_wise(raw))
        return out.reindex(columns=self.columns_, fill_value=0)


def make_models():
    return {
        'RandomForest': RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features='sqrt',
                                               n_jobs=-1, random_state=42),
        'HGB (lr 0.1, 300 iter)': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                                 random_state=42),
        'HGB (lr 0.05, 63 leaves, early stop)': HistGradientBoostingClassifier(
            max_iter=1500, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=42),
    }


if __name__ == '__main__':
    train_raw = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), low_memory=False)
    test_raw = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'), low_memory=False)

    # ========== 1. Remove exact duplicates (ignoring the row ID) ==========
    before = len(train_raw)
    train_raw = train_raw.loc[~train_raw.drop(columns='space_id').duplicated()].reset_index(drop=True)
    print(f'Removed {before - len(train_raw):,} duplicate rows -> {len(train_raw):,} training rows')

    X_all = train_raw.drop(columns=['space_id', TARGET])
    y_all = train_raw[TARGET]

    # ========== 2. Validation: fit features on the training split only ==========
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(X_all, y_all, test_size=0.2,
                                                        random_state=42, stratify=y_all)
    fb = FeatureBuilder()
    X_tr = fb.fit_transform(X_tr_raw, y_tr)
    X_val = fb.transform(X_val_raw)
    print(f'Features: {X_tr.shape[1]}  |  nulls train {X_tr.isna().sum().sum()}, val {X_val.isna().sum().sum()}')

    # ========== 3. Compare models on validation macro F1 ==========
    scores = {}
    for name, model in make_models().items():
        t = time.time()
        model.fit(X_tr, y_tr)
        scores[name] = f1_score(y_val, model.predict(X_val), average='macro')
        print(f'{name:40} macro F1 = {scores[name]:.4f}   ({time.time() - t:.0f}s)')

    best_name = max(scores, key=scores.get)
    print(f'\nBest model: {best_name} ({scores[best_name]:.4f})')
    best_val_model = make_models()[best_name].fit(X_tr, y_tr)
    print(classification_report(y_val, best_val_model.predict(X_val), digits=3))

    # ========== 4. Refit on ALL training rows, predict test, write the submission ==========
    fb_full = FeatureBuilder()
    X_full = fb_full.fit_transform(X_all, y_all)
    X_test = fb_full.transform(test_raw.drop(columns='space_id'))
    final_model = make_models()[best_name].fit(X_full, y_all)

    submission = pd.DataFrame({'ID': test_raw['space_id'],
                               'price_tier': final_model.predict(X_test).astype(int)})
    path = os.path.join(OUT_DIR, 'submission.csv')
    submission.to_csv(path, index=False)
    print(f'\nSaved {len(submission):,} predictions to {path}')
    print('Predicted tier shares:', submission['price_tier'].value_counts(normalize=True).sort_index().round(3).to_dict())
