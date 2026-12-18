"""
Predict whether a charge line item will be DENIED (actionable denial) or not.

Target
  denied = 1 if FIRST_DENIAL_MESSAGE contains at least one reason code other than
           CO24 (capitation), CO45 (contractual), OA23 (prior payer) or PR1-3 (patient cost share),
           or if the message has no parseable reason code at all.
  Lines whose message only carries those "expected adjustment" codes count as not denied.

Rows
  Billed (CLAIM_ID present and not 'unbilled'), non-void charge lines.

Features
  Only information available when the claim is submitted. Post-adjudication columns
  (PAYMENTS, ADJUSTMENT, BALANCE, STATUS, BALANCE_TYPE, FIRST_DENIAL_MESSAGE) are excluded.

Validation (by date of service, no shuffling)
  train = Jan-Apr, valid = May (early stopping + threshold), test = Jun (reported once).
  Finally the model is refit on all months with the chosen number of trees and saved.

Run from this folder:  python train_denial_binary.py
"""
import json
import os
import re

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILES = ['Q1-JAN-2025.csv', 'Q2-APR-2025.csv']
SAVE_DIR = os.path.join(HERE, 'saved_model')

EXPECTED_ADJ_CODES = {'CO24', 'CO45', 'OA23', 'PR1', 'PR2', 'PR3'}
CODE_RE = re.compile(r'\b((?:CO|OA|PR|PI|CR)\d+)\b')

CAT_COLS = ['BILLING_SOURCE', 'TAX_ID', 'PATIENT_GENDER', 'CPT', 'CPT_BASE_CODE_ONLY', 'MODIFIER_1', 'MODIFIER_2',
            'SUPERVISING_PROVIDER', 'RENDERING_PROVIDER', 'SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP',
            'PROVIDER_SUBGROUP', 'DX1', 'DX2', 'DX3', 'DX4', 'PLACE_OF_SERVICE', 'FACILITY_NAME', 'FACILITY_TYPE',
            'SNF_Y_N', 'FACILITY_COUNTY', 'REFERRING_PROVIDER_NAME', 'PRIMARY_INSURANCE_NAME',
            'PRIMARY_INSURANCE_IPA', 'PRI_PAYER_SUBGROUPING', 'SECONDARY_INSURANCE_NAME',
            'SEC_PAYER_SUBGROUPING', 'CAP_FFS']
NUM_COLS = ['PATIENT_AGE', 'UNITS', 'CHARGES', 'RVU_RATE', 'RVU_RATE_BILLING',
            'dos_month', 'dos_weekday', 'days_dos_to_charge', 'n_dx', 'n_modifiers', 'has_referring',
            'has_secondary', 'charge_per_unit', 'charge_per_rvu',
            'claim_lines', 'claim_total_charges', 'claim_distinct_cpt', 'claim_same_cpt_lines',
            'same_patient_dos_cpt_lines', 'patient_dos_claims']


# ----------------------------------------------------------------------------- data
def load_lines():
    df = pd.concat([pd.read_csv(os.path.join(HERE, f), low_memory=False) for f in DATA_FILES], ignore_index=True)
    n0 = len(df)
    df = df[df['CLAIM_ID'].notna() & (df['CLAIM_ID'] != 'unbilled') & (df['STATUS'] != 'Void Claims')]
    print(f"Lines: {n0:,} loaded -> {len(df):,} billed, non-void")
    return df.reset_index(drop=True)


def make_target(msg):
    def label(s):
        if pd.isna(s):
            return 0
        codes = set(CODE_RE.findall(str(s).replace(' ', '')))
        if not codes:
            return 1                                   # message without a parseable code: treat as denied
        return int(not codes <= EXPECTED_ADJ_CODES)    # any code beyond the expected adjustments
    return msg.map(label).astype(int)


def make_features(df):
    X = pd.DataFrame(index=df.index)
    for c in CAT_COLS:
        X[c] = df[c].astype(str).where(df[c].notna(), None)

    dos = pd.to_datetime(df['DATE_OF_SERVICE'], errors='coerce')
    processed = pd.to_datetime(df['CHARGE_PROCESS_DATE'], errors='coerce')
    X['PATIENT_AGE'] = df['PATIENT_AGE']
    X['UNITS'] = df['UNITS']
    X['CHARGES'] = df['CHARGES']
    X['RVU_RATE'] = df['RVU_RATE']
    X['RVU_RATE_BILLING'] = df['RVU_RATE_BILLING']
    X['dos_month'] = dos.dt.month
    X['dos_weekday'] = dos.dt.dayofweek
    X['days_dos_to_charge'] = (processed - dos).dt.days                      # late entry -> timely-filing risk
    X['n_dx'] = df[[f'DX{i}' for i in range(1, 13)]].notna().sum(axis=1)
    X['n_modifiers'] = df[['MODIFIER_1', 'MODIFIER_2', 'MODIFIER_3', 'MODIFIER_4']].notna().sum(axis=1)
    X['has_referring'] = df['REFERRING_PROVIDER_NAME'].notna().astype(int)
    X['has_secondary'] = df['SECONDARY_INSURANCE_NAME'].notna().astype(int)
    X['charge_per_unit'] = df['CHARGES'] / df['UNITS'].replace(0, np.nan)
    X['charge_per_rvu'] = df['CHARGES'] / df['RVU_RATE'].replace(0, np.nan)

    # claim context: other lines on the same claim (known at submission)
    claim = df.groupby('CLAIM_ID')
    X['claim_lines'] = claim['CHARGE_ID'].transform('size')
    X['claim_total_charges'] = claim['CHARGES'].transform('sum')
    X['claim_distinct_cpt'] = claim['CPT_BASE_CODE_ONLY'].transform('nunique')
    X['claim_same_cpt_lines'] = df.groupby(['CLAIM_ID', 'CPT_BASE_CODE_ONLY'])['CHARGE_ID'].transform('size')

    # possible duplicates / bundling: same patient, same day, same service on any claim.
    # Count only copies processed ON OR BEFORE this line, so later resubmissions (which usually
    # happen *because* this line was denied) cannot leak into the feature.
    key = [df['PERSON_NUMBER'], df['DATE_OF_SERVICE'], df['CPT_BASE_CODE_ONLY']]
    X['same_patient_dos_cpt_lines'] = processed.groupby(key).rank(method='max')
    visit = ['PERSON_NUMBER', 'DATE_OF_SERVICE']
    claims = (df.assign(_p=processed).groupby(visit + ['CLAIM_ID'], dropna=False)['_p'].min()
                .rename('_first').reset_index())
    claims['patient_dos_claims'] = claims.groupby(visit, dropna=False)['_first'].rank(method='max')
    X['patient_dos_claims'] = (df[visit + ['CLAIM_ID']]
                               .merge(claims[visit + ['CLAIM_ID', 'patient_dos_claims']], on=visit + ['CLAIM_ID'], how='left')
                               ['patient_dos_claims'].to_numpy())
    return X[CAT_COLS + NUM_COLS], dos


def to_category(X, categories=None):
    """Fixed category lists (learned on the training months) so unseen codes become missing."""
    X = X.copy()
    if categories is None:
        categories = {c: sorted(X[c].dropna().unique()) for c in CAT_COLS}
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X, categories


# ----------------------------------------------------------------------------- model
PARAMS = dict(objective='binary', metric='average_precision', n_estimators=4000, learning_rate=0.05, num_leaves=63, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
              cat_smooth=20, min_data_per_group=50, max_cat_threshold=64, n_jobs=-1, random_state=42, verbose=-1)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def report(name, y, p, threshold):
    pred = (p >= threshold).astype(int)
    top10 = p >= np.quantile(p, 0.90)
    out = {'rows': int(len(y)), 'denial_rate': float(y.mean()),
           'roc_auc': float(roc_auc_score(y, p)), 'pr_auc': float(average_precision_score(y, p)),
           'threshold': threshold,
           'recall_top10pct': float(y[top10].sum() / max(y.sum(), 1)),
           'precision_top10pct': float(y[top10].mean())}
    print(f"\n===== {name}: {out['rows']:,} lines, denial rate {out['denial_rate']:.2%} =====")
    print(f"ROC-AUC {out['roc_auc']:.4f} | PR-AUC {out['pr_auc']:.4f} (random = {out['denial_rate']:.4f})")
    print(f"Review the top 10% riskiest lines -> catches {out['recall_top10pct']:.1%} of denials, "
          f"{out['precision_top10pct']:.1%} of those lines are denied")
    print(f"At threshold {threshold:.3f}:")
    print(classification_report(y, pred, target_names=['Not denied', 'Denied'], digits=3))
    print("Confusion matrix [[TN FP] [FN TP]]:", confusion_matrix(y, pred).tolist())
    return out


def main():
    df = load_lines()
    y = make_target(df['FIRST_DENIAL_MESSAGE'])
    X_all, dos = make_features(df)
    print(f"Actionable denial rate: {y.mean():.2%} | features: {X_all.shape[1]}")

    month = dos.dt.month
    tr, va, te = month.between(1, 4).to_numpy(), (month == 5).to_numpy(), (month == 6).to_numpy()
    print(f"Split by date of service: train Jan-Apr {tr.sum():,} | valid May {va.sum():,} | test Jun {te.sum():,}")

    X_tr, cats = to_category(X_all[tr])
    X_va, _ = to_category(X_all[va], cats)
    X_te, _ = to_category(X_all[te], cats)
    y_tr, y_va, y_te = y[tr].to_numpy(), y[va].to_numpy(), y[te].to_numpy()

    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(250)])
    n_trees = model.best_iteration_
    print(f"Best number of trees: {n_trees}")

    p_va = model.predict_proba(X_va)[:, 1]
    threshold, f1_va = best_f1_threshold(y_va, p_va)
    print(f"Threshold chosen on May (max F1 = {f1_va:.3f}): {threshold:.3f}")
    metrics = {'valid_may': report('Validation (May)', y_va, p_va, threshold),
               'test_june': report('Test (June, untouched)', y_te, model.predict_proba(X_te)[:, 1], threshold)}

    imp = pd.Series(model.booster_.feature_importance('gain'), index=X_tr.columns)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    print("\nTop 20 features (share of total gain):")
    print(imp.head(20).round(4).to_string())

    # what kinds of denials does it catch on the test month?
    test_msg = df.loc[te, 'FIRST_DENIAL_MESSAGE']
    caught = (model.predict_proba(X_te)[:, 1] >= threshold)
    codes = test_msg.map(lambda s: sorted(set(CODE_RE.findall(str(s).replace(' ', ''))) - EXPECTED_ADJ_CODES)
                         if pd.notna(s) else [])
    rows = [(c, bool(k)) for cs, k, t in zip(codes, caught, y_te) if t == 1 for c in (cs or ['(no code)'])]
    by_code = pd.DataFrame(rows, columns=['code', 'caught']).groupby('code')['caught'].agg(['size', 'mean'])
    print("\nTest recall by denial reason code (top 15 by volume):")
    print(by_code.sort_values('size', ascending=False).head(15).rename(columns={'size': 'denied_lines', 'mean': 'recall'}).round(3).to_string())

    # refit on all six months with the chosen number of trees, then save
    print(f"\nRefitting on all {len(X_all):,} lines with {n_trees} trees...")
    X_full, cats_full = to_category(X_all)
    final = lgb.LGBMClassifier(**{**PARAMS, 'n_estimators': n_trees})
    final.fit(X_full, y.to_numpy())

    os.makedirs(SAVE_DIR, exist_ok=True)
    final.booster_.save_model(os.path.join(SAVE_DIR, 'denial_binary_lgbm.txt'))
    joblib.dump({'categories': cats_full, 'cat_cols': CAT_COLS, 'num_cols': NUM_COLS, 'threshold': threshold,
                 'expected_adjustment_codes': sorted(EXPECTED_ADJ_CODES), 'n_trees': n_trees},
                os.path.join(SAVE_DIR, 'denial_binary_meta.joblib'))
    with open(os.path.join(SAVE_DIR, 'denial_binary_metrics.json'), 'w') as f:
        json.dump({**metrics, 'top_features': imp.head(20).round(4).to_dict()}, f, indent=2)
    print(f"Saved model, metadata and metrics to {SAVE_DIR}")


if __name__ == '__main__':
    main()
