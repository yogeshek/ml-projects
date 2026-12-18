"""
Shareable HTML copy of the dashboard (same 3 tabs and sidebar controls), ONE self-contained file, works offline.

PRIVACY: grouped totals only (line counts and dollar sums by line of business, facility, payer, rendering provider and
one grouping at a time). No charge / claim / encounter IDs, no single lines, no patient fields, no model drivers.
Rendering provider names (staff) are included at the user's request (2026-12-17). Not in the HTML: the line-by-line
review queue and the question box (both stay on the internal dashboard).

Run (from models/claims_denials):  python presentation/manager_dashboard/build_html.py
 -> presentation/manager_dashboard/claims_denial_dashboard.html
"""
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ART = os.path.join(ROOT, 'artifacts', 'v4_ncci')
OUT = os.path.join(HERE, 'claims_denial_dashboard.html')
THR, HIGH = 0.60, 0.80
ECM_RE = re.compile(r'\bECM\b|\bSTREET\s+MEDICINE\b', re.I)          # same rule as the dashboard
FILTER_DIMS = ['lob', 'FACILITY_NAME', 'PRI_PAYER_SUBGROUPING', 'RENDERING_PROVIDER']
GROUPINGS = {'Facility': 'FACILITY_NAME', 'Rendering provider': 'RENDERING_PROVIDER',
             'Payer (subgrouping)': 'PRI_PAYER_SUBGROUPING', 'Place of service': 'PLACE_OF_SERVICE',
             'Specialty group': 'SPECIALTY_GROUP', 'Provider group': 'PROVIDER_GROUP',
             'Procedure code type': 'code_type', 'Procedure code': 'CPT_BASE_CODE_ONLY', 'Posting month': 'month'}
WHO_FIXES = {'COB / wrong payer': 'Billing / COB', 'Eligibility / coverage': 'Front desk / registration',
             'Authorization / referral': 'Prior-auth team', 'Bundling / inclusive': 'Coders', 'Coding': 'Coders',
             'Missing information': 'Billing / clinic', 'Duplicate': 'Billing', 'Timely filing': 'Billing',
             'Non-covered / benefit limit': 'Patient / financial counselling', 'Provider / credentialing': 'Credentialing',
             'Other': 'Billing'}


def lob(fac):
    return np.where(fac.astype(str).str.contains(ECM_RE), 'ECM', 'Non-ECM')


def cube(df, dims, measures):
    """Grouped totals as compact columns: dims dictionary-encoded, measures rounded (6 decimals: exact sums)."""
    g = df.groupby(dims, dropna=False).agg(**measures).reset_index()
    out = {'dims': {}, 'm': {}, 'n': len(g)}
    for d in dims:
        vals = g[d].fillna('(blank)').astype(str)
        cats = sorted(vals.unique())
        out['dims'][d] = {'v': cats, 'i': pd.Categorical(vals, categories=cats).codes.tolist()}
    for k in measures:
        v = np.round(g[k].astype(float), 6)
        out['m'][k] = v.astype(int).tolist() if (v == v.round()).all() else [int(x) if x == int(x) else x for x in v.tolist()]
    return out


def cubes_by_group(df, extra_dims, measures):
    return {lab: cube(df, extra_dims + FILTER_DIMS + ([col] if col not in FILTER_DIMS else []), measures)
            for lab, col in GROUPINGS.items() if col in df.columns}


# ---------------------------------------------------------------- tab 1: work queue (unbilled)
q = pd.read_csv(os.path.join(ART, 'scored_charges_unbilled.csv'), low_memory=False)
if 'billed' in q:
    q = q[q['billed'] != 1]
q['lob'] = lob(q['FACILITY_NAME'])
q['flagged'] = q['flag'].astype(int)
q['high'] = (q['p'] >= HIGH).astype(int)
q['at_risk'] = q['CHARGES'].where(q['flagged'] == 1, 0.0)
QM = dict(lines=('p', 'size'), flagged=('flagged', 'sum'), high=('high', 'sum'), at_risk=('at_risk', 'sum'), sum_p=('p', 'sum'))
Q = cubes_by_group(q, [], QM)
qf = q[q['flagged'] == 1]
Q_REASON = cube(qf.assign(reason_1=qf['reason_1'].fillna('(not scored)')), FILTER_DIMS + ['reason_1'],
                dict(flagged=('p', 'size'), at_risk=('CHARGES', 'sum')))
queue_scored = pd.Timestamp(os.path.getmtime(os.path.join(ART, 'scored_charges_unbilled.csv')), unit='s').strftime('%d %b %Y')

# ---------------------------------------------------------------- history (validation + test) and tab 2 replay (test)
h = pd.read_pickle(os.path.join(ART, 'results_table.pkl'))
h['lob'] = lob(h['FACILITY_NAME'])
h['flagged'] = h['flag'].astype(int)
h['high'] = (h['p'] >= HIGH).astype(int)
h['fd'] = ((h['flagged'] == 1) & (h['is_denied'] == 1)).astype(int)
h['den_ch'] = h['CHARGES'].where(h['is_denied'] == 1, 0.0)
h['at_risk'] = h['CHARGES'].where(h['flagged'] == 1, 0.0)
h['missed'] = ((h['flagged'] == 0) & (h['is_denied'] == 1)).astype(int)
h['missed_ch'] = h['CHARGES'].where(h['missed'] == 1, 0.0)
HM = dict(lines=('p', 'size'), denied=('is_denied', 'sum'), flagged=('flagged', 'sum'), fd=('fd', 'sum'),
          den_ch=('den_ch', 'sum'))
H = cubes_by_group(h, ['split'], HM)

t = h[h['split'] == 'test'].copy()
RM = dict(lines=('p', 'size'), flagged=('flagged', 'sum'), high=('high', 'sum'), at_risk=('at_risk', 'sum'),
          fd=('fd', 'sum'), denied=('is_denied', 'sum'), missed=('missed', 'sum'), missed_ch=('missed_ch', 'sum'))
R = cubes_by_group(t, [], RM)
s2 = pd.read_csv(os.path.join(ART, 'test_flagged_stage2.csv'))
tf = t[t['flagged'] == 1].merge(s2, on='CHARGE_ID', how='left')
tf['reason_1'] = tf['reason_1'].fillna('(not scored)')
tf['r1_right'] = ((tf['fd'] == 1) & (tf['actual_reason'] == tf['reason_1'])).astype(int)
tf['top3_right'] = ((tf['fd'] == 1) & ((tf['actual_reason'] == tf['reason_1']) | (tf['actual_reason'] == tf['reason_2'])
                                        | (tf['actual_reason'] == tf['reason_3']))).astype(int)
R_REASON = cube(tf, FILTER_DIMS + ['reason_1'], dict(flagged=('p', 'size'), at_risk=('CHARGES', 'sum'), fd=('fd', 'sum'),
                                                    r1_right=('r1_right', 'sum'), top3_right=('top3_right', 'sum')))

META = {'queue_scored': queue_scored, 'extract': '10 Dec 2026', 'model': 'v4_ncci', 'thr': THR, 'high': HIGH,
        'train': 'Jan 2025 - Jun 2026', 'valid': 'Jul 2026 - Aug 2026', 'test': 'Sep 2026 - Nov 2026',
        'test_start': '1 September 2026', 'built': pd.Timestamp.now().strftime('%d %b %Y'),
        'who_fixes': WHO_FIXES, 'queue_groupings': list(Q), 'groupings': list(H)}
DATA = {'Q': Q, 'QR': Q_REASON, 'R': R, 'RR': R_REASON, 'H': H, 'meta': META}

html = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
html = html.replace('/*__DATA__*/null', json.dumps(DATA, separators=(',', ':')))
with open(OUT, 'w', encoding='utf-8') as fh:
    fh.write(html)
print(f'written {OUT}  ({os.path.getsize(OUT) / 1e6:.2f} MB)')
# self-check: what the page must show with every filter on All
print('check tab1', len(q), int(q['flagged'].sum()), int(q['high'].sum()), round(q['at_risk'].sum()))
print('check tab2', len(t), int(t['flagged'].sum()), round(t['at_risk'].sum()), int(t['fd'].sum()),
      'r1', int(tf['r1_right'].sum()), 'top3', int(tf['top3_right'].sum()))
print('check tab3', len(h), int(h['is_denied'].sum()), int(h['flagged'].sum()), int(h['fd'].sum()))
