"""
Run this ONCE to train the model, save it, and free memory.
"""
import joblib
import os
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from category_encoders import BinaryEncoder
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# os.environ['OLLAMA_MODELS'] = r'D:\\ollama-modles'

# ========== Step 1: Load data ==========
print("Loading data...")
data = pd.read_csv('Q1-JAN-2025.csv', low_memory=False)
data = data[data['CLAIM_ID'] != 'unbilled']

data_rf = data[['BILLING_SOURCE', 'PATIENT_AGE', 'PATIENT_GENDER',
                'DOS_MONTH', 'DOS_YEAR', 'CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2',
                'UNITS', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER',
                'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP',
                'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4', 'CHARGES', 'PLACE_OF_SERVICE', 'FACILITY_NAME',
                'FACILITY_TYPE', 'SNF_Y_N', 'FACILITY_COUNTY', 'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME',
                'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING',
                'FIRST_DENIAL_MESSAGE']].copy()

del data  # free memory

# ========== Step 2: Fill missing values ==========
print("Preprocessing...")
data_rf['FIRST_DENIAL_MESSAGE'] = data_rf['FIRST_DENIAL_MESSAGE'].fillna('Paid')
data_rf['MODIFIER_1'] = data_rf['MODIFIER_1'].fillna('No_Modifier')
data_rf['MODIFIER_2'] = data_rf['MODIFIER_2'].fillna('No_Modifier')
data_rf['DX1'] = data_rf['DX1'].fillna('NO_PRIMARY_DX')
data_rf['DX2'] = data_rf['DX2'].fillna('NO_SECONDARY_DX')
data_rf['DX3'] = data_rf['DX3'].fillna('NO_SECONDARY_DX')
data_rf['DX4'] = data_rf['DX4'].fillna('NO_SECONDARY_DX')

matched_rows = data_rf.loc[data_rf['SPECIALTY'].notna(), ['RENDERING_PROVIDER', 'SPECIALTY', 'SPECIALTY_GROUP']].drop_duplicates(subset='RENDERING_PROVIDER')
specialty_lookup = matched_rows.set_index('RENDERING_PROVIDER')

data_rf['SPECIALTY'] = data_rf['SPECIALTY'].fillna(data_rf['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY']))
data_rf['SPECIALTY_GROUP'] = data_rf['SPECIALTY_GROUP'].fillna(data_rf['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY_GROUP']))

data_rf.loc[(data_rf['SPECIALTY'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG-ECM'), 'SPECIALTY'] = 'ECM'
data_rf.loc[(data_rf['SPECIALTY_GROUP'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG-ECM'), 'SPECIALTY_GROUP'] = 'ECM'
data_rf.loc[(data_rf['PROVIDER_SUBGROUP'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG-ECM'), 'PROVIDER_SUBGROUP'] = 'ECM'
data_rf.loc[(data_rf['PROVIDER_SUBGROUP'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG'), 'PROVIDER_SUBGROUP'] = 'CMG'

matched_rows = data_rf.loc[data_rf['FACILITY_TYPE'].notna(), ['FACILITY_NAME', 'FACILITY_TYPE']].drop_duplicates(subset='FACILITY_NAME')
facility_lookup = matched_rows.set_index('FACILITY_NAME')['FACILITY_TYPE']
data_rf['FACILITY_TYPE'] = data_rf['FACILITY_TYPE'].fillna(data_rf['FACILITY_NAME'].map(facility_lookup))

matched_rows = data_rf.loc[data_rf['PRIMARY_INSURANCE_NAME'].notna(), ['PRIMARY_INSURANCE_NAME', 'PRIMARY_INSURANCE_IPA']].drop_duplicates(subset='PRIMARY_INSURANCE_NAME')
insurance_lookup = matched_rows.set_index('PRIMARY_INSURANCE_NAME')['PRIMARY_INSURANCE_IPA']
data_rf['PRIMARY_INSURANCE_IPA'] = data_rf['PRIMARY_INSURANCE_IPA'].fillna(data_rf['PRIMARY_INSURANCE_NAME'].map(insurance_lookup))



# ========== Step 2b: Create targets for both stages ==========

# Stage 1: Paid (0) vs Denied (1)
data_rf['is_denied'] = (data_rf['FIRST_DENIAL_MESSAGE'] != 'Paid').astype(int)

# Stage 2: denial reason (only matters for denied claims)
denied_mask = data_rf['FIRST_DENIAL_MESSAGE'] != 'Paid'
class_count = data_rf.loc[denied_mask, 'FIRST_DENIAL_MESSAGE'].value_counts()
rare_codes = class_count[class_count < 25].index
data_rf['denial_reason'] = data_rf['FIRST_DENIAL_MESSAGE'].replace(rare_codes, 'Other')

data_rf = data_rf.drop('FIRST_DENIAL_MESSAGE', axis=1)

X = data_rf.drop(['is_denied', 'denial_reason'], axis=1)
y_binary = data_rf['is_denied']
y_reason = data_rf['denial_reason']
del data_rf

si_const = SimpleImputer(strategy='constant', fill_value='NA')
for col in ['REFERRING_PROVIDER_NAME', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER',
            'PROVIDER_SUBGROUP', 'SPECIALTY', 'SPECIALTY_GROUP', 'PRIMARY_INSURANCE_IPA']:
    X[col] = si_const.fit_transform(X[[col]]).ravel()

self_pay = X.loc[X['PRIMARY_INSURANCE_NAME'] == 'Self Pay'].index
X.loc[self_pay, 'PRIMARY_INSURANCE_IPA'] = 'Self Pay'

month_map = {'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6,
             'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12}
if X['DOS_MONTH'].dtype == 'object':
    X['DOS_MONTH'] = X['DOS_MONTH'].str.upper().map(month_map)
    
    
 

# ========== Step 3: Split and transform ==========
print("Splitting and encoding...")
X_train, X_test, y_bin_train, y_bin_test, y_reason_train, y_reason_test = train_test_split(
    X, y_binary, y_reason, test_size=0.20, random_state=42
)
del X, y_binary, y_reason

imputer = ColumnTransformer([
    ('si_mf', SimpleImputer(strategy='most_frequent'), ['SNF_Y_N', 'FACILITY_TYPE', 'PATIENT_GENDER', 'FACILITY_COUNTY']),
    ('si_mean', SimpleImputer(strategy='mean'), ['PATIENT_AGE'])
], remainder='passthrough', verbose_feature_names_out=False)

X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=imputer.get_feature_names_out(), index=X_train.index)
X_test = pd.DataFrame(imputer.transform(X_test), columns=imputer.get_feature_names_out(), index=X_test.index)
imp_features = imputer.get_feature_names_out()

high_card = ['CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER',
             'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP', 'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4',
             'FACILITY_NAME', 'FACILITY_TYPE', 'FACILITY_COUNTY', 'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME',
             'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING']
low_card = ['BILLING_SOURCE', 'PATIENT_GENDER', 'SNF_Y_N']

bi = BinaryEncoder()
ohe = OneHotEncoder(handle_unknown='ignore')
encoder = ColumnTransformer([('bi', bi, high_card), ('ohe', ohe, low_card)])

X_train = pd.DataFrame(encoder.fit_transform(X_train), columns=encoder.get_feature_names_out(), index=X_train.index)
X_test = pd.DataFrame(encoder.transform(X_test), columns=encoder.get_feature_names_out(), index=X_test.index)
enc_features = encoder.get_feature_names_out()

# ========== Step 4: Stage 1 — Paid vs Denied ==========
print("\n===== Stage 1: Paid vs Denied =====")
rf_binary = RandomForestClassifier(n_estimators=1000, random_state=42, n_jobs=-1, class_weight='balanced')
rf_binary.fit(X_train, y_bin_train)

y_bin_pred = rf_binary.predict(X_test)
print(f"Binary Accuracy: {accuracy_score(y_bin_test, y_bin_pred):.4f}")
print(classification_report(y_bin_test, y_bin_pred, target_names=['Paid', 'Denied']))

# ========== Step 5: Stage 2 — Denial Reason (only denied claims) ==========
print("\n===== Stage 2: Denial Reason =====")
denied_train = y_bin_train == 1
denied_test = y_bin_test == 1

X_train_denied = X_train[denied_train]
X_test_denied = X_test[denied_test]
y_reason_train_denied = y_reason_train[denied_train]
y_reason_test_denied = y_reason_test[denied_test]

le_reason = LabelEncoder()
y_reason_train_enc = le_reason.fit_transform(y_reason_train_denied)
y_reason_test_enc = le_reason.transform(y_reason_test_denied)

rf_reason = RandomForestClassifier(n_estimators=1000, random_state=42, n_jobs=-1, class_weight='balanced')
rf_reason.fit(X_train_denied, y_reason_train_enc)

y_reason_pred = rf_reason.predict(X_test_denied)
print(f"Denial Reason Accuracy: {accuracy_score(y_reason_test_enc, y_reason_pred):.4f}")
print(classification_report(y_reason_test_enc, y_reason_pred, labels=range(len(le_reason.classes_)), target_names=le_reason.classes_, zero_division=0))

# ========== Step 6: Save everything ==========
print("\nSaving models and preprocessors...")
save_dir = 'saved_model'
os.makedirs(save_dir, exist_ok=True)

joblib.dump(rf_binary, os.path.join(save_dir, 'rf_binary.joblib'))
joblib.dump(rf_reason, os.path.join(save_dir, 'rf_reason.joblib'))
joblib.dump(imputer, os.path.join(save_dir, 'imputer.joblib'))
joblib.dump(encoder, os.path.join(save_dir, 'encoder.joblib'))
joblib.dump(le_reason, os.path.join(save_dir, 'label_encoder_reason.joblib'))
joblib.dump(specialty_lookup, os.path.join(save_dir, 'specialty_lookup.joblib'))
joblib.dump(facility_lookup, os.path.join(save_dir, 'facility_lookup.joblib'))
joblib.dump(insurance_lookup, os.path.join(save_dir, 'insurance_lookup.joblib'))
joblib.dump(month_map, os.path.join(save_dir, 'month_map.joblib'))
joblib.dump(imp_features, os.path.join(save_dir, 'imp_features.joblib'))
joblib.dump(enc_features, os.path.join(save_dir, 'enc_features.joblib'))
joblib.dump(rare_codes, os.path.join(save_dir, 'rare_codes.joblib'))

print("All objects saved to saved_model/")
