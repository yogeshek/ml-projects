"""Financial impact of the denial model: every number for presentation/financial_impact.pptx, from local data.
Aggregates only. Run: python presentation/financial/financial_figures.py  -> financial_figures.json (+ printout)

Definitions (exact):
  charge            CHARGES on the line (billed charge amount)
  paid so far       LBL_TOTAL_PAID: sum of PAYMENTS on CLAIMS__PAYMENTS rows with TRANSACTION_TYPE PAYMENT or ADJUSTMENT,
                    INSURANCE_NAME not empty, not 'ZVoid Charge'; as of the training extract (data file dated 10 Dec 2026).
                    Can include patient amounts recorded under the insurance (e.g. co-pays).
  paid by insurance LBL_FIRST_PAID_DATE present: at least one payment > $0 whose STATUS is not PATIENT.
  denied            is_denied from the pipeline (a denial recorded, not 'expected only', not after a payment)
  flagged           risk p >= 0.60 (v4_ncci)
  expected payment  for a line: charge x payment rate of NOT-denied lines PAID BY INSURANCE in the same months with the
                    same procedure code AND payer (>= 20 lines), else same code (>= 20), else all such lines.
"""
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MIN_N = 20

d = pd.read_pickle(os.path.join(ROOT, 'artifacts', 'v4_ncci', 'results_table.pkl'))
c = pd.read_csv(os.path.join(ROOT, 'data', 'charges_2025jan_2026Nov.csv'), low_memory=False,
                usecols=lambda x: x.upper() in ('CHARGE_ID', 'LBL_TOTAL_PAID', 'LBL_FIRST_PAID_DATE'))
c.columns = [x.upper() for x in c.columns]
t = d[d['split'] == 'test'].merge(c, on='CHARGE_ID', how='left')
t['paid'] = t['LBL_TOTAL_PAID'].fillna(0.0)
t['ins_paid'] = t['LBL_FIRST_PAID_DATE'].notna()
t['den'] = t['is_denied'] == 1
t['flag'] = t['p'] >= 0.60
code, payer = t['CPT_BASE_CODE_ONLY'].astype(str), t['PRI_PAYER_SUBGROUPING'].astype(str)

R = {}
R['months'] = 'Sep-Nov 2026 (test months, not used to train or tune the model)'
R['lines'] = len(t)
R['matched_to_payments_file'] = int(t['LBL_TOTAL_PAID'].notna().sum() + t['LBL_TOTAL_PAID'].isna().sum() * 0)
R['charges_all'] = t['CHARGES'].sum()
R['denied_lines'] = int(t['den'].sum())
R['denied_charges'] = t.loc[t['den'], 'CHARGES'].sum()
R['flagged_lines'] = int(t['flag'].sum())
R['flagged_charges'] = t.loc[t['flag'], 'CHARGES'].sum()
fd = t['flag'] & t['den']
R['flagged_denied_lines'] = int(fd.sum())
R['flagged_denied_charges'] = t.loc[fd, 'CHARGES'].sum()
R['flagged_not_denied_lines'] = int((t['flag'] & ~t['den']).sum())
R['share_denied_charges_flagged'] = R['flagged_denied_charges'] / R['denied_charges']

# payment rates of lines that were NOT denied
nd = t[~t['den']]
R['nd_lines'] = len(nd)
R['nd_rate_all'] = nd['paid'].sum() / nd['CHARGES'].sum()                         # incl. lines not paid yet ($0)
R['nd_share_ins_paid'] = nd['ins_paid'].mean()
ndp = nd[nd['ins_paid']]
R['nd_paid_lines'] = len(ndp)
R['nd_rate_ins_paid'] = ndp['paid'].sum() / ndp['CHARGES'].sum()                  # lines paid by insurance only
for m in ('2026-09', '2026-10', '2026-11'):
    x = ndp[ndp['month'] == m]
    R[f'nd_rate_ins_paid_{m}'] = x['paid'].sum() / x['CHARGES'].sum()
    R[f'nd_share_ins_paid_{m}'] = nd.loc[nd['month'] == m, 'ins_paid'].mean()

# expected payment per line: code + payer rate, else code, else overall (from NOT-denied lines paid by insurance)
ref = ndp.assign(code=code[ndp.index], payer=payer[ndp.index])
cp = ref.groupby(['code', 'payer']).agg(n=('paid', 'size'), paid=('paid', 'sum'), ch=('CHARGES', 'sum'))
cp = cp[cp['n'] >= MIN_N]
cc = ref.groupby('code').agg(n=('paid', 'size'), paid=('paid', 'sum'), ch=('CHARGES', 'sum'))
cc = cc[cc['n'] >= MIN_N]
key_cp = pd.MultiIndex.from_arrays([code, payer])
rate_cp = pd.Series((cp['paid'] / cp['ch']).reindex(key_cp).to_numpy(), index=t.index)
rate_c = code.map(cc['paid'] / cc['ch'])
t['rate'] = rate_cp.fillna(rate_c).fillna(R['nd_rate_ins_paid'])
t['rate_src'] = np.where(rate_cp.notna(), 'code+payer', np.where(rate_c.notna(), 'code', 'overall'))
t['expected'] = t['CHARGES'] * t['rate']

f = t[fd]
R['fd_expected_payment'] = f['expected'].sum()
R['fd_expected_rate'] = R['fd_expected_payment'] / R['flagged_denied_charges']
R['fd_rate_source_share'] = f['rate_src'].value_counts(normalize=True).round(3).to_dict()
R['fd_paid_so_far'] = f['paid'].sum()
R['fd_at_stake_quarter'] = R['fd_expected_payment'] - R['fd_paid_so_far']
R['fd_at_stake_year'] = R['fd_at_stake_quarter'] * 4
R['fd_lines_expected_zero'] = int((f['expected'] < 0.5).sum())
R['fd_top_codes'] = (f.groupby(code[f.index]).agg(lines=('expected', 'size'), charges=('CHARGES', 'sum'),
                                                 expected=('expected', 'sum'))
                     .sort_values('expected', ascending=False).head(6).round(0).reset_index()
                     .rename(columns={'CPT_BASE_CODE_ONLY': 'code'}).to_dict('records'))
for share in (0.25, 0.5, 0.75):
    R[f'fd_at_stake_year_fix{int(share * 100)}'] = R['fd_at_stake_year'] * share

# more reviewers (lower thresholds, same method)
for thr in (0.49, 0.42):
    g = t[(t['p'] >= thr) & t['den']]
    R[f'thr{thr}_flagged'] = int((t['p'] >= thr).sum())
    R[f'thr{thr}_denied_lines'] = len(g)
    R[f'thr{thr}_denied_charges'] = g['CHARGES'].sum()
    R[f'thr{thr}_at_stake_quarter'] = g['expected'].sum() - g['paid'].sum()

# today's unbilled queue: expected payment of the flagged lines (same rates)
q = pd.read_csv(os.path.join(ROOT, 'artifacts', 'v4_ncci', 'scored_charges_unbilled.csv'), low_memory=False)
qf = q[q['flag'] == 1]
qcode, qpayer = qf['CPT_BASE_CODE_ONLY'].astype(str), qf['PRI_PAYER_SUBGROUPING'].astype(str)
qr = pd.Series((cp['paid'] / cp['ch']).reindex(pd.MultiIndex.from_arrays([qcode, qpayer])).to_numpy(), index=qf.index)
qr = qr.fillna(qcode.map(cc['paid'] / cc['ch'])).fillna(R['nd_rate_ins_paid'])
R['queue_scored_on'] = str(pd.Timestamp(os.path.getmtime(os.path.join(ROOT, 'artifacts', 'v4_ncci',
                                                                    'scored_charges_unbilled.csv')), unit='s').date())
R['queue_lines'] = len(q)
R['queue_flagged'] = len(qf)
R['queue_flagged_charges'] = qf['CHARGES'].sum()
R['queue_expected_payment'] = (qf['CHARGES'] * qr).sum()
R['queue_precision_test'] = R['flagged_denied_lines'] / R['flagged_lines']
R['queue_expected_payment_x_precision'] = R['queue_expected_payment'] * R['queue_precision_test']

out = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in R.items()}
with open(os.path.join(HERE, 'financial_figures.json'), 'w') as fh:
    json.dump(out, fh, indent=1, default=str)
for k, v in out.items():
    print(f'{k:38s} {v:,.3f}' if isinstance(v, float) else f'{k:38s} {v}')

# ---- by the REAL denial reason (flagged + denied test lines): how much is fixable before billing
s2 = pd.read_csv(os.path.join(ROOT, 'artifacts', 'v4_ncci', 'test_flagged_stage2.csv'), usecols=['CHARGE_ID', 'actual_reason'])
f2 = t[fd].merge(s2, on='CHARGE_ID', how='left')
f2['at_stake'] = f2['expected'] - f2['paid']
by = (f2.groupby(f2['actual_reason'].fillna('not recorded')).agg(lines=('at_stake', 'size'), charges=('CHARGES', 'sum'),
                                                                 at_stake=('at_stake', 'sum'))
      .sort_values('at_stake', ascending=False))
by['share'] = by['at_stake'] / by['at_stake'].sum()
print(by.round(3).to_string())
g = f2[f2['CPT_BASE_CODE_ONLY'].astype(str) == 'G9012']
print('G9012 payers:', g['PRI_PAYER_SUBGROUPING'].value_counts().head(3).to_dict(), '| facilities:', g['FACILITY_NAME'].value_counts().head(3).to_dict())
print('G9012 reasons:', g['actual_reason'].value_counts().head(5).to_dict(), '| at stake', round(g['at_stake'].sum()))
with open(os.path.join(HERE, 'financial_figures.json')) as fh:
    out = json.load(fh)
out['fd_by_actual_reason'] = by.round(3).reset_index().rename(columns={'actual_reason': 'reason'}).to_dict('records')
out['g9012'] = {'lines': len(g), 'at_stake': float(g['at_stake'].sum()),
                'top_payer': g['PRI_PAYER_SUBGROUPING'].value_counts().head(3).to_dict(),
                'top_facility': g['FACILITY_NAME'].value_counts().head(3).to_dict(),
                'reasons': g['actual_reason'].value_counts().head(5).to_dict()}
with open(os.path.join(HERE, 'financial_figures.json'), 'w') as fh:
    json.dump(out, fh, indent=1, default=str)
