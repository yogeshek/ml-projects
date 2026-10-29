import pandas as pd
import numpy as np

data = pd.read_csv('Denials_2025_Q2.csv')

# To reduce the class , grouping the denial messages which occured less than 10 times into single class as 'Other'
code_counts = data['FIRST_DENIAL_MESSAGE'].value_counts()
rare_codes = code_counts[code_counts<10].index

# ceate the target with the prediction class
data['target_reason']=data['FIRST_DENIAL_MESSAGE'].replace(rare_codes, 'Other')

# remove all the denial message related features to avoid the data leakage from the feature matrix
X = data[['DOS_MONTH','DOS_YEAR','CHARGE_MONTH','CHARGE_YEAR','CPT','MODIFIER_1','MODIFIER_2','UNITS','SUPERVISING_PROVIDER',
             'RENDERING_PROVIDER','SPECIALTY_GROUP','PROVIDER_GROUP','DX1','DX2','DX3','DX4','CHARGES','PAYMENT','ADJUSTMENT',
             'BALANCE','PAYER_NAME','CARRIER_NAME','PLACE_OF_SERVICE','DATE_OF_BIRTH','FACILITY_NAME','HOSP_OR_CLINIC','STATUS','CPT_CODE_BASE']]
# X.isna().sum()

X['MODIFIER_1']=X['MODIFIER_1'].fillna('No_Modifier')
X['MODIFIER_2']=X['MODIFIER_2'].fillna('No_Modifier')
X['DX1'] = X['DX1'].fillna('NO_PRIMARY_DX')
X['DX2'] = X['DX2'].fillna('NO_SECONDARY_DX')
X['DX3'] = X['DX3'].fillna('NO_SECONDARY_DX')
X['DX4'] = X['DX4'].fillna('NO_SECONDARY_DX')
X['CARRIER_NAME'] = X['CARRIER_NAME'].fillna(X['PAYER_NAME'])

month_map = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,
             'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
X['DOS_MONTH'] = X['DOS_MONTH'].str.upper().map(month_map)
X['CHARGE_MONTH']=X['CHARGE_MONTH'].str.upper().map(month_map)

X['DATE_OF_BIRTH']=pd.to_datetime(X['DATE_OF_BIRTH'])
X['PATIENT_AGE'] = X['DOS_YEAR']-X['DATE_OF_BIRTH'].dt.year
X = X.drop(columns=['DATE_OF_BIRTH'])

from sklearn.impute import SimpleImputer
si = SimpleImputer(strategy='mean')
X['PATIENT_AGE'] = si.fit_transform(X[['PATIENT_AGE']])

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_multi = le.fit_transform(data['target_reason'])
print(f"Number of classes: {len(le.classes_)}")

num_cols = X.select_dtypes(include = ['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include ='object').columns.tolist()
print(num_cols)
print(cat_cols)

from category_encoders import BinaryEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
be = BinaryEncoder()
sc = StandardScaler()

cat_cols = X.select_dtypes(include='object').columns.tolist()

transformer = ColumnTransformer([
    ('binary',be,cat_cols),
    ('scaler',sc,num_cols)    
], remainder='passthrough')

X_trans = transformer.fit_transform(X)
X_trans = pd.DataFrame(X_trans, columns=transformer.get_feature_names_out())
print(X_trans.columns.tolist())

print(X_trans.head())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_trans, y_multi, test_size=0.20, random_state=42
)

from sklearn.metrics import accuracy_score, classification_report

# from sklearn.ensemble import RandomForestClassifier

# rf = RandomForestClassifier(n_estimators=1000,
#                             random_state=42,                            
#                             n_jobs=-1,
#                             class_weight='balanced',)
# rf.fit(X_train, y_train)
# print(f"Random Forest Accuracy: {accuracy_score(y_test, rf.predict(X_test)):.4f}")

# from sklearn.model_selection import GridSearchCV

# estimator = RandomForestClassifier(random_state=42)

# param_grid = {
#     'n_estimators':[500, 1000],
#     'max_depth': [20, 30, None],
#     'min_samples_split': [2, 5],
#     'max_features': ['sqrt', 'log2'],
#     'class_weight': ['balanced']
# }
# gridsearch = GridSearchCV(estimator=estimator, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)

# gridsearch.fit(X_train, y_train)
# print(f"gridsearch: {accuracy_score(y_test, gridsearch.predict(X_test)):.4f}")
# print(gridsearch.best_estimator_)

from xgboost import XGBClassifier
xgb = XGBClassifier(n_estimators=500, num_class=len(le.classes_), learning_rate=0.05, max_depth=8, random_state=42, verbosity=0)
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_test)
print(f"XGBoost Accuracy pred: {accuracy_score(y_test, y_pred):.4f}")

y_proba = xgb.predict_proba(X_test)
max_proba = y_proba.max(axis=1)
threshold = 0.5

y_final = np.where(max_proba >= threshold, le.inverse_transform(y_pred), 'Paid Claim')
y_test_labels = le.inverse_transform(y_test)
print(f"XGBoost Accuracy prob: {accuracy_score(y_test_labels, y_final):.4f}")

results = pd.DataFrame({
    'Actual': le.inverse_transform(y_test_labels),
    'Predicted': le.inverse_transform(y_final)
})
mismatched = results[results['Actual'] != results['Predicted']]
print(f"Total mismatched: {len(mismatched)} out of {len(results)}")
print(mismatched.head(20))
print(results.head(20))

