"""
Made-up data for the dashboard user-guide screenshots. NO real charges, patients, providers or facilities.

Writes artifacts/demo/ with the same files and columns the dashboard reads from a model folder:
    results_table.pkl, test_flagged_drivers.csv, test_flagged_stage2.csv, scoring_config.json,
    scored_charges_unbilled.csv
Run from models/claims_denials/:   python presentation/user_guide/make_demo_data.py
Then:  DASHBOARD_DATA_DIR=artifacts/demo streamlit run app.py --server.port 8502
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', '..', 'artifacts', 'demo'))
rng = np.random.default_rng(7)

FACILITIES = {'North Valley Clinic': 1.6, 'Eastside Medical Group': 1.3, 'Downtown Health Center': 1.0,
              'Harbor Family Practice': 0.9, 'Lakeside Specialty Care': 0.7, 'Mountain View Care Center': 0.6,
              'Riverside ECM': 0.5, 'Westgate Pediatrics': 0.4, 'Sunrise ECM': 0.25,
              'Oak Park Cardiology': 0.3}
FAC_RISK = {'Mountain View Care Center': 0.9, 'Sunrise Street Medicine': 0.8, 'North Valley Clinic': 0.25}
PROVIDERS = ['Dr. Alex Rivera', 'Dr. Priya Shah', 'Dr. Sam Okafor', 'Dr. Mei Lin', 'Dr. Jordan Blake', 'Dr. Ana Torres',
             'Dr. Chris Novak', 'Dr. Leila Haddad', 'Dr. Tom Becker', 'Dr. Grace Kim', 'Dr. Omar Aziz', 'Dr. Ruth Adams',
             'Dr. Ivan Petrov', 'Dr. Nia Brooks', 'Dr. Ken Sato', 'Dr. Lucia Mendez']
PAYERS = {'MEDICARE': (1.4, 0.2), 'MEDI-CAL PLAN A': (1.6, 0.7), 'MEDI-CAL PLAN B': (0.9, 0.4),
          'COMMERCIAL PLAN A': (0.8, -0.2), 'COMMERCIAL PLAN B': (0.6, 0.1), 'MEDICARE ADVANTAGE A': (0.7, 0.3),
          'IPA GROUP A': (0.6, -0.1), 'IPA GROUP B': (0.4, 0.5)}
CODES = {'99213': ('CPT', 95, 2.0, 0.0), '99214': ('CPT', 140, 1.6, 0.1), '99204': ('CPT', 210, 0.5, 0.2),
         '96372': ('CPT', 35, 0.6, 0.7), '93000': ('CPT', 45, 0.4, 0.2), '36415': ('CPT', 12, 1.0, 0.3),
         '81002': ('CPT', 10, 0.5, 0.4), '90471': ('CPT', 28, 0.4, 0.1), 'G0439': ('HCPCS_G', 170, 0.3, 0.6),
         'J1885': ('HCPCS_J', 18, 0.3, 0.8), 'A4550': ('HCPCS_A', 40, 0.25, 1.6), '99406': ('CPT', 30, 0.3, 0.5)}
POS = {'11': 3.0, '22': 0.6, '02': 0.5, '21': 0.3, '31': 0.2}
SPECIALTY = ['Primary Care', 'Cardiology', 'Pediatrics', 'Internal Medicine', 'Behavioral Health']
PGROUP = ['Group A', 'Group B', 'Group C']
REASONS = ['Non-covered / benefit limit', 'Authorization / referral', 'Duplicate', 'Missing information',
           'COB / wrong payer', 'Bundling / inclusive', 'Provider / credentialing', 'Coding', 'Eligibility / coverage',
           'Timely filing', 'Other']
REASON_W = np.array([39, 19, 9, 7.5, 7, 7, 3.5, 3, 2.5, 1, 1.5])
FRIENDLY_DRIVERS = ['PRI_PAYER_SUBGROUPING', 'CPT_BASE_CODE_ONLY', 'FACILITY_NAME', 'RENDERING_PROVIDER', 'days_to_submit',
                    'SEC_PAYER_SUBGROUPING', 'MODIFIER_1', 'DX1_cat', 'CHARGES']


def pick(d, n):
    k = list(d); w = np.array([d[x] if not isinstance(d[x], tuple) else d[x][0] for x in k], float)
    return rng.choice(k, n, p=w / w.sum())


def lines(n, start, end, prefix):
    days = pd.date_range(start, end, freq='D')
    d = pd.DataFrame({
        'CHARGE_ID': [f'{prefix}-{i:06d}' for i in range(n)],
        'SUBMIT_DATE': rng.choice(days, n),
        'FACILITY_NAME': pick(FACILITIES, n), 'RENDERING_PROVIDER': rng.choice(PROVIDERS, n),
        'PRI_PAYER_SUBGROUPING': pick(PAYERS, n), 'PLACE_OF_SERVICE': pick(POS, n),
        'SPECIALTY_GROUP': rng.choice(SPECIALTY, n, p=[.45, .15, .15, .15, .10]),
        'PROVIDER_GROUP': rng.choice(PGROUP, n), 'CPT_BASE_CODE_ONLY': rng.choice(
            list(CODES), n, p=np.array([c[2] for c in CODES.values()]) / sum(c[2] for c in CODES.values()))})
    d['code_type'] = d['CPT_BASE_CODE_ONLY'].map(lambda c: CODES[c][0])
    d['CHARGES'] = (d['CPT_BASE_CODE_ONLY'].map(lambda c: CODES[c][1]) * rng.uniform(0.8, 1.4, n)).round(2)
    # risk: a made-up score with payer, code and facility effects, so the charts show patterns
    z = (-2.55 + d['PRI_PAYER_SUBGROUPING'].map(lambda p: PAYERS[p][1]) + d['CPT_BASE_CODE_ONLY'].map(lambda c: CODES[c][3])
         + d['FACILITY_NAME'].map(FAC_RISK).fillna(0) + rng.normal(0, 1.15, n))
    d['p'] = (1 / (1 + np.exp(-z))).round(4)
    d['flag'] = (d['p'] >= 0.60).astype(int)
    d['month'] = d['SUBMIT_DATE'].dt.to_period('M').astype(str)
    return d


def reasons_for(d):
    out = []
    for c, p in zip(d['CPT_BASE_CODE_ONLY'], d['PRI_PAYER_SUBGROUPING']):
        w = REASON_W.copy()
        if c in ('96372', 'A4550', 'G0439'):
            w[5] *= 9                                            # bundling
        if c == 'J1885':
            w[0] *= 2
        if p.startswith('MEDI-CAL'):
            w[1] *= 1.6; w[4] *= 1.5
        pr = rng.dirichlet(w / w.sum() * 12)
        top = np.argsort(-pr)[:3]
        out.append([(REASONS[j], round(float(pr[j]), 3)) for j in top])
    return out


def drivers_for(d):
    out = []
    for _, r in d.iterrows():
        cand = {'PRI_PAYER_SUBGROUPING': r['PRI_PAYER_SUBGROUPING'], 'CPT_BASE_CODE_ONLY': r['CPT_BASE_CODE_ONLY'],
                'FACILITY_NAME': r['FACILITY_NAME'], 'RENDERING_PROVIDER': r['RENDERING_PROVIDER'],
                'days_to_submit': str(int(rng.integers(3, 60))), 'SEC_PAYER_SUBGROUPING': 'MEDI-CAL PLAN B',
                'MODIFIER_1': rng.choice(['NONE', '25', '59']), 'DX1_cat': rng.choice(['Z00', 'I10', 'E11', 'M54']),
                'CHARGES': f"{r['CHARGES']:.2f}"}
        if r['CPT_BASE_CODE_ONLY'] in ('96372', 'G0439'):
            cand['ncci_ptp'] = '2'
        if r['CPT_BASE_CODE_ONLY'] in ('J1885', 'A4550'):
            cand['units_over_mue'] = '1'
        keys = list(cand)
        first = [k for k in ('ncci_ptp', 'units_over_mue') if k in cand]
        rest = [k for k in rng.permutation(keys) if k not in first]
        chosen = (first + rest)[:3]
        w = sorted(rng.uniform(0.15, 0.95, 3), reverse=True)
        out.append('; '.join(f'{k} = {cand[k]} (+{x:.2f})' for k, x in zip(chosen, w)))
    return out


def ncci_note(code):
    # same wording as dp.ncci_note (2026-12-15)
    return {'99214': 'Bundling (NCCI): billed with 96372 on the same visit; modifier 25 is already on this line, so it can '
                     'be paid separately. Check the notes show a significant, separate visit beyond the 96372.',
            '96372': 'Bundling (NCCI): 99214 on the same visit is bundled into this code. This line is normally paid; '
                     'the risk is on the 99214 line.',
            'G0439': 'Bundling (NCCI): 99214 on the same visit already covers this code, and no modifier can unbundle it. '
                     'Usually remove this line.',
            'J1885': 'Unit limit (MUE): 3 units of this code that day, over the Medicare limit of 2 per day. '
                     'This limit is absolute: reduce the units.',
            'A4550': 'Unit limit (MUE): Medicare allows 0 units of this code for practitioners (it is not paid '
                     'separately). Check whether it should be billed.'}.get(code, '')


def main():
    os.makedirs(OUT, exist_ok=True)
    # ---- history: validation Jul-Aug 2026, test Sep-Nov 2026, outcomes known
    hist = lines(32000, '2026-07-01', '2026-11-30', 'DEMO-H')
    hist['split'] = np.where(hist['SUBMIT_DATE'] < '2026-09-01', 'valid', 'test')
    lift = np.where(hist['month'].isin(['2026-10', '2026-11']), 0.85, 1.0)          # recent months: labels incomplete
    hist['is_denied'] = (rng.uniform(size=len(hist)) < np.clip(hist['p'] * 0.9 * lift + 0.05, 0, 0.97)).astype('int32')
    hist['flag'] = hist['flag'].astype('int32')
    hist.to_pickle(os.path.join(OUT, 'results_table.pkl'))
    flagged = hist[(hist['split'] == 'test') & (hist['flag'] == 1)].copy()
    pd.DataFrame({'CHARGE_ID': flagged['CHARGE_ID'], 'p': flagged['p'], 'is_denied': flagged['is_denied'],
                  'top_3_drivers': drivers_for(flagged)}).to_csv(os.path.join(OUT, 'test_flagged_drivers.csv'), index=False)
    rs = reasons_for(flagged)
    s2 = pd.DataFrame({'CHARGE_ID': flagged['CHARGE_ID'].values})
    for k in range(3):
        s2[f'reason_{k + 1}'] = [r[k][0] for r in rs]
        s2[f'reason_{k + 1}_p'] = [r[k][1] for r in rs]
    hit = rng.uniform(size=len(s2))
    s2['actual_reason'] = np.where(flagged['is_denied'].values == 1,
                                   np.where(hit < 0.62, s2['reason_1'], np.where(hit < 0.86, s2['reason_2'],
                                            rng.choice(REASONS, len(s2)))), np.nan)
    s2.to_csv(os.path.join(OUT, 'test_flagged_stage2.csv'), index=False)
    json.dump({'run_tag': 'demo', 'train_end': '2026-06', 'valid_end': '2026-08'},
              open(os.path.join(OUT, 'scoring_config.json'), 'w'), indent=1)

    # ---- work queue: unbilled lines posted Dec 2026, no outcome yet
    q = lines(6500, '2026-12-01', '2026-12-12', 'DEMO-Q')
    q['risk_band'] = np.select([q['p'] >= 0.80, q['p'] >= 0.60], ['High', 'Medium'], 'Low')
    rs = reasons_for(q)
    for k in range(3):
        q[f'reason_{k + 1}'] = [r[k][0] for r in rs]
        q[f'reason_{k + 1}_p'] = [r[k][1] for r in rs]
    q['top_3_drivers'] = ''
    q.loc[q['flag'] == 1, 'top_3_drivers'] = drivers_for(q[q['flag'] == 1])
    q['ncci_note'] = q['CPT_BASE_CODE_ONLY'].map(ncci_note)
    q['outcome_known'] = (rng.uniform(size=len(q)) < 0.02).astype(int)
    q['is_denied'] = 0
    q['actual_reason'] = np.nan
    q['billed'] = 0
    q['CLAIM_ID'] = ''
    q['ENCOUNTER_NUMBER'] = ''
    q['model_version'] = 'v4_ncci-train-only'
    q['scored_at'] = '2026-12-13 07:30'
    cols = ['CHARGE_ID', 'CLAIM_ID', 'ENCOUNTER_NUMBER', 'SUBMIT_DATE', 'FACILITY_NAME', 'RENDERING_PROVIDER',
            'PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE', 'SPECIALTY_GROUP', 'CPT_BASE_CODE_ONLY', 'CHARGES',
            'p', 'risk_band', 'flag', 'reason_1', 'reason_1_p', 'reason_2', 'reason_2_p', 'reason_3', 'reason_3_p',
            'top_3_drivers', 'ncci_note', 'outcome_known', 'is_denied', 'actual_reason', 'billed', 'model_version', 'scored_at']
    q[cols].to_csv(os.path.join(OUT, 'scored_charges_unbilled.csv'), index=False)
    t = hist[hist['split'] == 'test']
    print(f"demo data -> {OUT}\n  history {len(hist):,} lines, denied {hist['is_denied'].mean():.1%}, test flagged "
          f"{t['flag'].mean():.1%}, precision {t.loc[t['flag'] == 1, 'is_denied'].mean():.1%}\n"
          f"  queue {len(q):,} lines, flagged {q['flag'].sum():,} ({q['flag'].mean():.1%}), high {(q['p'] >= .8).sum():,}")


if __name__ == '__main__':
    main()
