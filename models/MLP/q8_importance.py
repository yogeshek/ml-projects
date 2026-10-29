import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import TargetEncoder
from sklearn.feature_selection import mutual_info_classif

BASE_DIR = os.path.dirname(__file__)
REF_DATE = pd.Timestamp('2024-07-31')

df = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False)
df = df.drop(columns='space_id').drop_duplicates().reset_index(drop=True)


def engineer(d):
    out = pd.DataFrame(index=d.index)
    num = ['max_seats', 'zones', 'workstations', 'utility_rooms', 'min_term_days', 'open_slots_a',
           'open_slots_c', 'open_slots_d', 'open_slots_e', 'booked_load', 'review_count',
           'review_count_12m', 'reviews_per_month', 'score_overall', 'score_condition', 'score_access',
           'score_value', 'operator_portfolio_size', 'operator_metro_units', 'operator_metro_whole',
           'operator_metro_private', 'operator_platform_age_years', 'geo_lat', 'geo_lon']
    for c in num:
        out[c] = d[c]
    out['max_term_days'] = d['max_term_days'].clip(upper=1125)
    out['facility_count'] = d['facilities'].str.count(r'FCL-\d+')
    out['has_reviews'] = d['first_review_date'].notna().astype(int)
    out['days_since_last_review'] = (REF_DATE - pd.to_datetime(d['last_review_date'])).dt.days
    out['years_since_first_review'] = (REF_DATE - pd.to_datetime(d['first_review_date'])).dt.days / 365.25
    out['operator_certified'] = d['operator_certified'].map({'t': 1, 'f': 0})
    centres = d.groupby('metro')[['geo_lat', 'geo_lon']].transform('median')
    out['dist_from_centre'] = np.sqrt((d['geo_lat'] - centres['geo_lat']) ** 2 + (d['geo_lon'] - centres['geo_lon']) ** 2)
    top_space = d['space_class'].value_counts(normalize=True)
    top_space = top_space[top_space >= 0.01].index
    for c, s in [('access_type', d['access_type']), ('metro', d['metro']),
                 ('compliance_status', d['compliance_status']), ('operator_class', d['operator_class']),
                 ('space_class', d['space_class'].where(d['space_class'].isin(top_space), 'Other'))]:
        out[c] = s.astype('category').cat.codes
    out['metro_zone'] = d['metro'] + '_' + d['zone']
    return out


X = engineer(df)
y = df['price_tier']
cat_features = ['access_type', 'metro', 'compliance_status', 'operator_class', 'space_class']

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

te = TargetEncoder(target_type='continuous', random_state=42)
X_tr = X_tr.copy()
X_val = X_val.copy()
X_tr['zone_te'] = te.fit_transform(X_tr[['metro_zone']], y_tr).ravel()
X_val['zone_te'] = te.transform(X_val[['metro_zone']]).ravel()
X_tr = X_tr.drop(columns='metro_zone')
X_val = X_val.drop(columns='metro_zone')

model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42,
                                       categorical_features=[X_tr.columns.get_loc(c) for c in cat_features])
model.fit(X_tr, y_tr)
base = f1_score(y_val, model.predict(X_val), average='macro')
print(f'Validation macro F1 (all features): {base:.4f}')

perm = permutation_importance(model, X_val, y_val, scoring='f1_macro', n_repeats=3, random_state=42, n_jobs=1)
imp = pd.DataFrame({'drop_in_macro_f1': perm.importances_mean, 'std': perm.importances_std},
                   index=X_val.columns).sort_values('drop_in_macro_f1', ascending=False)

sample = X_tr.sample(60000, random_state=42)
mi = mutual_info_classif(sample.fillna(-1), y_tr.loc[sample.index],
                         discrete_features=[sample.columns.get_loc(c) for c in cat_features], random_state=42)
imp['mutual_info'] = pd.Series(mi, index=sample.columns)
imp['spearman'] = [X_tr[c].corr(y_tr, method='spearman') for c in imp.index]

pd.set_option('display.width', 200)
print(imp.round(4).to_string())
imp.to_csv(os.path.join(BASE_DIR, 'figures', 'q8_importance.csv'))
