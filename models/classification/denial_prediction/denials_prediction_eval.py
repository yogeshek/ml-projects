import pandas as pd
import numpy as np

data = pd.read_csv('Q1-JAN-2025.csv', low_memory=False)
# print(data.head(5))
features = data.columns.to_list()
# print(features)
data = data[data['CLAIM_ID'] != 'unbilled']

data_rf = data[['BILLING_SOURCE', 'PATIENT_AGE', 'PATIENT_GENDER',
                'DOS_MONTH', 'DOS_YEAR', 'CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2',
                'UNITS', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER',
                'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP',
                'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4', 'CHARGES', 'PLACE_OF_SERVICE', 'FACILITY_NAME',
                'FACILITY_TYPE', 'SNF_Y_N', 'FACILITY_COUNTY',  'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME',
                'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING'
                #  ,'CAP_FFS'
                 , 'FIRST_DENIAL_MESSAGE']].copy()

# where the first denial message is empty , update as paid

# print(len(data_rf))
data_rf['FIRST_DENIAL_MESSAGE'] = data_rf['FIRST_DENIAL_MESSAGE'].fillna('Paid')
data_rf['MODIFIER_1']=data_rf['MODIFIER_1'].fillna('No_Modifier')
data_rf['MODIFIER_2']=data_rf['MODIFIER_2'].fillna('No_Modifier')
data_rf['DX1'] = data_rf['DX1'].fillna('NO_PRIMARY_DX')
data_rf['DX2'] = data_rf['DX2'].fillna('NO_SECONDARY_DX')
data_rf['DX3'] = data_rf['DX3'].fillna('NO_SECONDARY_DX')
data_rf['DX4'] = data_rf['DX4'].fillna('NO_SECONDARY_DX')



# Based on the physician fill the missing speciality

matched_rows = data_rf.loc[data_rf['SPECIALTY'].notna(),['RENDERING_PROVIDER','SPECIALTY','SPECIALTY_GROUP']].drop_duplicates(subset='RENDERING_PROVIDER')
specialty_lookup = matched_rows.set_index('RENDERING_PROVIDER')

data_rf['SPECIALTY']=data_rf['SPECIALTY'].fillna(data_rf['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY']))
data_rf['SPECIALTY_GROUP']=data_rf['SPECIALTY_GROUP'].fillna(data_rf['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY_GROUP']))

# for ECM patient fill the specialty and specialty group

data_rf.loc[(data_rf['SPECIALTY'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG-ECM'), 'SPECIALTY'] = 'ECM'
data_rf.loc[(data_rf['SPECIALTY_GROUP'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG-ECM'), 'SPECIALTY_GROUP'] = 'ECM'
data_rf.loc[(data_rf['PROVIDER_SUBGROUP'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG-ECM'), 'PROVIDER_SUBGROUP'] = 'ECM'
data_rf.loc[(data_rf['PROVIDER_SUBGROUP'].isna()) & (data_rf['PROVIDER_GROUP'] == 'CMG'), 'PROVIDER_SUBGROUP'] = 'CMG'

# for CMG Where rendering provider id is CMG filling 

#Based on the facilty fill the missing facility_type

matched_rows = data_rf.loc[data_rf['FACILITY_TYPE'].notna(),['FACILITY_NAME','FACILITY_TYPE']].drop_duplicates(subset='FACILITY_NAME')
facility_lookup = matched_rows.set_index('FACILITY_NAME')['FACILITY_TYPE']
data_rf['FACILITY_TYPE']= data_rf['FACILITY_TYPE'].fillna(data_rf['FACILITY_NAME'].map(facility_lookup))

#Based on PRIMARY INSURNACE name update missiong PRIMARY_INSURANCE_IPA

matched_rows = data_rf.loc[data_rf['PRIMARY_INSURANCE_NAME'].notna(), ['PRIMARY_INSURANCE_NAME', 'PRIMARY_INSURANCE_IPA']].drop_duplicates(subset='PRIMARY_INSURANCE_NAME')
insurance_lookup = matched_rows.set_index('PRIMARY_INSURANCE_NAME')['PRIMARY_INSURANCE_IPA']
data_rf['PRIMARY_INSURANCE_IPA'] = data_rf['PRIMARY_INSURANCE_IPA'].fillna(data_rf['PRIMARY_INSURANCE_NAME'].map(insurance_lookup))


# reduce the class count
class_count = data_rf['FIRST_DENIAL_MESSAGE'].value_counts()
# print(class_count)
rare_codes = class_count[class_count<100].index
# print(len(rare_codes))
data_rf['target_reason']=data_rf['FIRST_DENIAL_MESSAGE'].replace(rare_codes,'Other')
data_rf = data_rf.drop('FIRST_DENIAL_MESSAGE', axis=1)
# print(data_rf.isna().sum())


# remove all the denial message related features to avoid the data leakage from the feature matrix
# remove all the secondary insurance name features as majority is null
# remove payment related features has no prediction value

X = data_rf.drop('target_reason',axis=1)
y = data_rf['target_reason']


from sklearn.impute import SimpleImputer
si_const = SimpleImputer(strategy='constant', fill_value='NA')

X['REFERRING_PROVIDER_NAME']=si_const.fit_transform(X[['REFERRING_PROVIDER_NAME']]).ravel()
X['SUPERVISING_PROVIDER']=si_const.fit_transform(X[['SUPERVISING_PROVIDER']]).ravel()
X['RENDERING_PROVIDER']=si_const.fit_transform(X[['RENDERING_PROVIDER']]).ravel()
X['PROVIDER_SUBGROUP']=si_const.fit_transform(X[['PROVIDER_SUBGROUP']]).ravel()
X['SPECIALTY']=si_const.fit_transform(X[['SPECIALTY']]).ravel()
X['SPECIALTY_GROUP']=si_const.fit_transform(X[['SPECIALTY_GROUP']]).ravel()
X['PRIMARY_INSURANCE_IPA']=si_const.fit_transform(X[['PRIMARY_INSURANCE_IPA']]).ravel()
# X['CAP_FFS']=si_const.fit_transform(X[['CAP_FFS']]).ravel()


self_pay = X.loc[X['PRIMARY_INSURANCE_NAME']=='Self Pay'].index
# print(self_pay)
X.loc[self_pay,'PRIMARY_INSURANCE_IPA']='Self Pay'
# X = X[X['DX1'] !=0]
# X = X[X['CPT'] !='COPY']


if X['DOS_MONTH'].dtype =='object':
    month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
              'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
    X['DOS_MONTH']=X['DOS_MONTH'].str.upper().map(month_map)
    
# print(X.isna().sum())
# print(X.info())


num_cols = X.select_dtypes(include = ['float64','int64']).columns.tolist()
cat_cols = X.select_dtypes(include ='object').columns.tolist()

import seaborn as sns
import matplotlib.pyplot as plt

# corr = sns.heatmap(X[num_cols].corr(), annot=True)
# plt.show()


# print(cat_cols)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

from sklearn.compose import ColumnTransformer

imputer = ColumnTransformer([
    ('si_mf',SimpleImputer(strategy='most_frequent'),['SNF_Y_N','FACILITY_TYPE','PATIENT_GENDER','FACILITY_COUNTY']),
    ('si_mean' , SimpleImputer(strategy='mean'),['PATIENT_AGE'])
], remainder='passthrough',verbose_feature_names_out=False)

X_train_trans = imputer.fit_transform(X_train)
X_test_trans = imputer.transform(X_test)

imp_features = imputer.get_feature_names_out()

X_train = pd.DataFrame(X_train_trans, columns=imp_features, index=X_train.index)
X_test = pd.DataFrame(X_test_trans, columns=imp_features, index=X_test.index)

from category_encoders import BinaryEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# print(cat_cols)

bi = BinaryEncoder()
ohe = OneHotEncoder(handle_unknown='ignore')

high_card = ['CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER', 'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP', 'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4', 'FACILITY_NAME', 'FACILITY_TYPE', 'FACILITY_COUNTY', 'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME', 'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING']
low_card = ['BILLING_SOURCE', 'PATIENT_GENDER', 'SNF_Y_N'
            # ,'CAP_FFS'
            ]

encoder = ColumnTransformer([
    ('bi',bi,high_card),
    ('ohe',ohe,low_card)
])

X_train_trans = encoder.fit_transform(X_train)
X_test_trans = encoder.transform(X_test)

enc_features = encoder.get_feature_names_out()

X_train = pd.DataFrame(X_train_trans, columns=enc_features, index=X_train.index)
X_test = pd.DataFrame(X_test_trans, columns=enc_features, index=X_test.index)

# print(X_train.head())

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)


from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=1000,
                            random_state=42,                            
                            n_jobs=-1,
                            class_weight='balanced',)
rf.fit(X_train, y_train)
print(f"Random Forest Accuracy: {accuracy_score(y_test, rf.predict(X_test)):.4f}")

# from sklearn.model_selection import GridSearchCV

# estimator = RandomForestClassifier(random_state=42)

# # param_grid = {
# #     'n_estimators':[500, 1000],
# #     'max_depth': [20, 30, None],
# #     'min_samples_split': [2, 5],
# #     'max_features': ['sqrt', 'log2'],
# #     'class_weight': ['balanced']
# # }
# # gridsearch = GridSearchCV(estimator=estimator, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)

# # gridsearch.fit(X_train, y_train)
# # print(f"gridsearch: {accuracy_score(y_test, gridsearch.predict(X_test)):.4f}")
# # print(gridsearch.best_estimator_)


# y_pred = xgb.predict(X_test)
# print(f"XGBoost Accuracy pred: {accuracy_score(y_test, y_pred):.4f}")

# y_proba = xgb.predict_proba(X_test)
# max_proba = y_proba.max(axis=1)
# threshold = 0.5

# y_final = np.where(max_proba >= threshold, le.inverse_transform(y_pred), 'Paid Claim')
# y_test_labels = le.inverse_transform(y_test)
# print(f"XGBoost Accuracy prob: {accuracy_score(y_test_labels, y_final):.4f}")

# results = pd.DataFrame({
#     'Actual': le.inverse_transform(y_test_labels),
#     'Predicted': le.inverse_transform(y_final)
# })
# mismatched = results[results['Actual'] != results['Predicted']]
# print(f"Total mismatched: {len(mismatched)} out of {len(results)}")
# print(mismatched.head(20))
# print(results.head(20))

# ========== Predict on new test file ==========
# new_data = pd.read_csv('Q2-APR-2025.csv', low_memory=False)
new_data = pd.read_csv('Q2-APR-2025.csv', low_memory=False)
new_data = new_data[new_data['CLAIM_ID'] != 'unbilled']

X_new = new_data[['BILLING_SOURCE', 'PATIENT_AGE', 'PATIENT_GENDER',
                'DOS_MONTH', 'DOS_YEAR', 'CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2',
                'UNITS', 'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER',
                'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP',
                'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4', 'CHARGES', 'PLACE_OF_SERVICE', 'FACILITY_NAME',
                'FACILITY_TYPE', 'SNF_Y_N', 'FACILITY_COUNTY', 'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME',
                'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING'
                # ,'CAP_FFS'
                ]].copy()

X_new['MODIFIER_1'] = X_new['MODIFIER_1'].fillna('No_Modifier')
X_new['MODIFIER_2'] = X_new['MODIFIER_2'].fillna('No_Modifier')
X_new['DX1'] = X_new['DX1'].fillna('NO_PRIMARY_DX')
X_new['DX2'] = X_new['DX2'].fillna('NO_SECONDARY_DX')
X_new['DX3'] = X_new['DX3'].fillna('NO_SECONDARY_DX')
X_new['DX4'] = X_new['DX4'].fillna('NO_SECONDARY_DX')

X_new['SPECIALTY'] = X_new['SPECIALTY'].fillna(X_new['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY']))
X_new['SPECIALTY_GROUP'] = X_new['SPECIALTY_GROUP'].fillna(X_new['RENDERING_PROVIDER'].map(specialty_lookup['SPECIALTY_GROUP']))
X_new.loc[(X_new['SPECIALTY'].isna()) & (X_new['PROVIDER_GROUP'] == 'CMG-ECM'), 'SPECIALTY'] = 'ECM'
X_new.loc[(X_new['SPECIALTY_GROUP'].isna()) & (X_new['PROVIDER_GROUP'] == 'CMG-ECM'), 'SPECIALTY_GROUP'] = 'ECM'
X_new.loc[(X_new['PROVIDER_SUBGROUP'].isna()) & (X_new['PROVIDER_GROUP'] == 'CMG-ECM'), 'PROVIDER_SUBGROUP'] = 'ECM'
X_new.loc[(X_new['PROVIDER_SUBGROUP'].isna()) & (X_new['PROVIDER_GROUP'] == 'CMG'), 'PROVIDER_SUBGROUP'] = 'CMG'

X_new['FACILITY_TYPE'] = X_new['FACILITY_TYPE'].fillna(X_new['FACILITY_NAME'].map(facility_lookup))
X_new['PRIMARY_INSURANCE_IPA'] = X_new['PRIMARY_INSURANCE_IPA'].fillna(X_new['PRIMARY_INSURANCE_NAME'].map(insurance_lookup))

X_new['REFERRING_PROVIDER_NAME'] = X_new['REFERRING_PROVIDER_NAME'].fillna('NA')
X_new['SUPERVISING_PROVIDER'] = X_new['SUPERVISING_PROVIDER'].fillna('NA')
X_new['RENDERING_PROVIDER'] = X_new['RENDERING_PROVIDER'].fillna('NA')
X_new['PROVIDER_SUBGROUP'] = X_new['PROVIDER_SUBGROUP'].fillna('NA')
X_new['SPECIALTY'] = X_new['SPECIALTY'].fillna('NA')
X_new['SPECIALTY_GROUP'] = X_new['SPECIALTY_GROUP'].fillna('NA')
X_new['PRIMARY_INSURANCE_IPA'] = X_new['PRIMARY_INSURANCE_IPA'].fillna('NA')
# X_new['CAP_FFS'] = X_new['CAP_FFS'].fillna('NA')

self_pay_new = X_new.loc[X_new['PRIMARY_INSURANCE_NAME'] == 'Self Pay'].index
X_new.loc[self_pay_new, 'PRIMARY_INSURANCE_IPA'] = 'Self Pay'

if X_new['DOS_MONTH'].dtype == 'object':
    X_new['DOS_MONTH'] = X_new['DOS_MONTH'].str.upper().map(month_map)

# Apply same transformers (transform only, not fit)
X_new = pd.DataFrame(imputer.transform(X_new), columns=imp_features, index=X_new.index)
X_new = pd.DataFrame(encoder.transform(X_new), columns=enc_features, index=X_new.index)

# Create actual target from new file
new_data['FIRST_DENIAL_MESSAGE'] = new_data['FIRST_DENIAL_MESSAGE'].fillna('Paid')
new_data['target_reason'] = new_data['FIRST_DENIAL_MESSAGE'].replace(rare_codes, 'Other')
known_labels = set(le.classes_)
new_data['target_reason'] = new_data['target_reason'].apply(lambda x: x if x in known_labels else 'Other')
y_new_actual = le.transform(new_data['target_reason'])

print(X_new.isna().sum())

# from xgboost import XGBClassifier
# xgb = XGBClassifier(n_estimators=500, num_class=len(le.classes_), learning_rate=0.05, max_depth=8, random_state=42, verbosity=0)
# xgb.fit(X_train, y_train)
# Predict
y_new_pred = rf.predict(X_new)

from sklearn.metrics import accuracy_score
print(f"New Data Accuracy: {accuracy_score(y_new_actual, y_new_pred):.4f}")

results_new = pd.DataFrame({
    'Actual': le.inverse_transform(y_new_actual),
    'Predicted': le.inverse_transform(y_new_pred)
})
mismatched = results_new[results_new['Actual'] != results_new['Predicted']]
print(f"Total mismatched: {len(mismatched)} out of {len(results_new)}")
print(results_new.head(30))

