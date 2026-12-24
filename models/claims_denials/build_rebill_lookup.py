"""'What worked before' lookup for the dashboard (2026-12-18, team demo: show the fix that got denied lines paid).

Input : data/rebill_history.csv (python extract_data.py rebill: one row per claim version of a denied line, from
        RAW.NEXTGEN) + the training extract (root cause, payer group, base code of each denied line).
Rebill: a version the payer answered without payment, followed by a new version of the same line. The fixes = what
        differs between the two versions; paid = the new version got a payer payment (payments are negative amounts).
Fixes are EXACT (2026-12-18, user): 'Add modifier 25', 'Add DX Z23' / 'Remove DX Z59.00' (the line's own DX via its
        pointers), 'Bill <payer> instead of <payer>', 'Change place of service 11 -> 02', 'Change units 3 -> 1',
        'Add / correct / remove the authorization number' (hashed in the extract), referral, referring / rendering provider.
        Ranked by the Wilson 95% lower bound of the paid rate; top 3 per group + 'resent unchanged' for contrast.
Output: artifacts/<tag>/rebill_what_worked.csv - grouped totals only, no line IDs. One row per group:
          level        'reason + payer + code' / 'reason + code' / 'reason + payer' / 'reason'
          reason, payer, code, n_rebills, paid_rate, what_worked (text for the dashboard)
The dashboard uses the most specific level with enough rebills (MIN_N).

    python build_rebill_lookup.py            (after: python extract_data.py rebill)
"""
import json
import os

import numpy as np
import pandas as pd

import denial_pipeline as dp

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = 'v4_ncci'
MIN_N = {'reason + payer + code': 10, 'reason + code': 20, 'reason + payer': 30, 'reason': 30}
MIN_ACTION = 5           # an exact fix must have been made at least this often in the group to be shown
TOP_K = 3                # exact fixes shown per group
LOW_PAID = 0.05          # group paid rate below this: "rebills almost never paid"


def norm(s):
    return s.fillna('').astype(str).str.strip().str.upper()


def line_dx(df):
    """Diagnosis codes of THIS line: the claim's DX at the positions the line points to (pointer 1-12).
    No pointers -> the claim's first DX."""
    dx = np.column_stack([norm(df[f'DIAGNOSIS_CODE_ID_{i}']).values for i in range(1, 13)])
    ptr = np.column_stack([norm(df[f'DIAG_CODE_POINTER_{i}']).values for i in range(1, 5)])
    out = []
    for row_dx, row_p in zip(dx, ptr):
        pos = [int(p) - 1 for p in row_p if p.isdigit() and 1 <= int(p) <= 12]
        codes = [row_dx[k] for k in pos if row_dx[k]] or ([row_dx[0]] if row_dx[0] else [])
        out.append(set(codes))
    return out


def fixes(a, b):
    """EXACT changes per rebill (version a -> version b of the same line), in words, e.g. 'Add modifier 25',
    'Add DX Z23', 'Bill MEDI-CAL instead of BLUE SHIELD', 'Change POS 11 -> 02', 'Add the authorization number'."""
    S = lambda df, c: norm(df[c]).values
    ma = [set(x for x in r if x) for r in zip(*[S(a, f'HCPCS_MODIFIER_{i}') for i in range(1, 5)])]
    mb = [set(x for x in r if x) for r in zip(*[S(b, f'HCPCS_MODIFIER_{i}') for i in range(1, 5)])]
    da, db = line_dx(a), line_dx(b)
    code_a, code_b = S(a, 'HCPCS_PROCEDURE_CODE'), S(b, 'HCPCS_PROCEDURE_CODE')
    pos_a, pos_b = S(a, 'PLACE_OF_SERVICE'), S(b, 'PLACE_OF_SERVICE')
    pay_a, pay_b = S(a, 'CLAIM_PAYER_NAME'), S(b, 'CLAIM_PAYER_NAME')
    pid_a, pid_b = S(a, 'CLAIM_PAYER_ID'), S(b, 'CLAIM_PAYER_ID')
    un_a, un_b = a['UNITS_OF_SERVICE'].values, b['UNITS_OF_SERVICE'].values
    au_a = [x or y for x, y in zip(S(a, 'AUTH_CLAIM_HASH'), S(a, 'AUTH_LINE_HASH'))]
    au_b = [x or y for x, y in zip(S(b, 'AUTH_CLAIM_HASH'), S(b, 'AUTH_LINE_HASH'))]
    rf_a, rf_b = S(a, 'REFERRAL_HASH'), S(b, 'REFERRAL_HASH')
    re_a, re_b = S(a, 'RENDERING_PROVIDER_ID'), S(b, 'RENDERING_PROVIDER_ID')
    ro_a, ro_b = S(a, 'REFERRING_PROVIDER_ID'), S(b, 'REFERRING_PROVIDER_ID')
    num = lambda x: f'{x:g}' if pd.notna(x) else '?'
    out = []
    for i in range(len(a)):
        f = [f'Add modifier {m}' for m in sorted(mb[i] - ma[i])]
        f += [f'Remove modifier {m}' for m in sorted(ma[i] - mb[i])]
        f += [f'Add DX {d}' for d in sorted(db[i] - da[i])]
        f += [f'Remove DX {d}' for d in sorted(da[i] - db[i])]
        if code_a[i] != code_b[i]:
            f.append(f'Change code {code_a[i] or "?"} -> {code_b[i] or "?"}')
        if pid_a[i] != pid_b[i]:
            f.append(f'Bill {pay_b[i] or "another payer"} instead of {pay_a[i] or "?"}')
        if pd.notna(un_a[i]) and pd.notna(un_b[i]) and un_a[i] != un_b[i]:
            f.append(f'Change units {num(un_a[i])} -> {num(un_b[i])}')
        if pos_a[i] != pos_b[i]:
            f.append(f'Change place of service {pos_a[i] or "?"} -> {pos_b[i] or "?"}')
        if au_a[i] != au_b[i]:
            f.append('Add the authorization number' if not au_a[i] else
                     'Remove the authorization number' if not au_b[i] else 'Correct the authorization number')
        if rf_a[i] != rf_b[i]:
            f.append('Add the referral number' if not rf_a[i] else 'Correct the referral number')
        if ro_a[i] != ro_b[i]:
            f.append('Add the referring provider' if not ro_a[i] else 'Change the referring provider')
        if re_a[i] != re_b[i]:
            f.append('Bill under a different rendering provider')
        out.append(f or ['Resend unchanged'])
    return out


def main():
    os.chdir(HERE)
    v = pd.read_csv('data/rebill_history.csv', low_memory=False, dtype=str)
    for c in ['VERSION_NBR', 'N_ANSWERS', 'PAYER_PAID_AMT', 'UNITS_OF_SERVICE']:
        v[c] = pd.to_numeric(v[c], errors='coerce')
    v = v.sort_values(['CHARGE_ID', 'VERSION_NBR']).reset_index(drop=True)
    v['paid'] = v['PAYER_PAID_AMT'].fillna(0) < 0                # payments are stored as negative (credits)
    nxt = v.groupby('CHARGE_ID').shift(-1)
    pair = (v['N_ANSWERS'].fillna(0) > 0) & ~v['paid'] & nxt['VERSION_NBR'].notna()
    a, b = v[pair].reset_index(drop=True), nxt[pair].reset_index(drop=True)
    r = pd.DataFrame({'CHARGE_ID': a['CHARGE_ID'], 'paid': b['paid'].astype(bool).values, 'fixes': fixes(a, b)})

    cfg = json.load(open(os.path.join('artifacts', TAG, 'scoring_config.json')))
    t = pd.read_csv('data/' + cfg['data'], low_memory=False,
                    usecols=['CHARGE_ID', 'PRI_PAYER_SUBGROUPING', 'CPT_BASE_CODE_ONLY', 'LBL_FIRST_DENIAL_MESSAGE',
                             'LBL_DENIAL_REASON', 'LBL_DENIAL_CATEGORY', 'LBL_HAS_DENIAL'])
    t = t[t['LBL_HAS_DENIAL'] == 1].drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')
    t['reason'] = [dp.root_cause(m, rs, c) for m, rs, c in
                   zip(t['LBL_FIRST_DENIAL_MESSAGE'], t['LBL_DENIAL_REASON'], t['LBL_DENIAL_CATEGORY'])]
    r = r.join(t[['reason', 'PRI_PAYER_SUBGROUPING', 'CPT_BASE_CODE_ONLY']], on='CHARGE_ID').dropna(subset=['reason'])
    r = r.rename(columns={'PRI_PAYER_SUBGROUPING': 'payer', 'CPT_BASE_CODE_ONLY': 'code'})
    r['payer'], r['code'] = r['payer'].fillna('-').astype(str), r['code'].fillna('-').astype(str)
    long = r[['reason', 'payer', 'code', 'paid', 'fixes']].explode('fixes')

    rows = []
    levels = {'reason + payer + code': ['reason', 'payer', 'code'], 'reason + code': ['reason', 'code'],
              'reason + payer': ['reason', 'payer'], 'reason': ['reason']}
    for level, keys in levels.items():
        g = r.groupby(keys).agg(n_rebills=('paid', 'size'), paid_rate=('paid', 'mean')).reset_index()
        g = g[g['n_rebills'] >= MIN_N[level]]
        f = long.groupby(keys + ['fixes']).agg(n=('paid', 'size'), paid=('paid', 'sum')).reset_index()
        f = f[f['n'] >= MIN_ACTION]
        f['rate'] = f['paid'] / f['n']
        # rank by the Wilson 95% lower bound of the paid rate: a high rate counts, a fix seen 3 times does not top the list
        z = 1.96
        f['score'] = ((f['rate'] + z * z / (2 * f['n']) - z * np.sqrt(f['rate'] * (1 - f['rate']) / f['n'] + z * z / (4 * f['n'] ** 2)))
                      / (1 + z * z / f['n']))
        f = f.sort_values(keys + ['score'], ascending=[True] * len(keys) + [False])
        txt = {}
        for k, grp in f.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            top = [x for _, x in grp.iterrows() if x['fixes'] != 'Resend unchanged'][:TOP_K]
            parts = [f"{x['fixes']}: {x['rate']:.0%} paid (n={x['n']:,})" for x in top]
            resend = grp[grp['fixes'] == 'Resend unchanged']
            if len(resend):
                parts.append(f"resent unchanged: {resend['rate'].iloc[0]:.0%} paid (n={resend['n'].iloc[0]:,})")
            txt[k] = ' · '.join(parts)
        g['what_worked'] = [txt.get(tuple(x), '') for x in g[keys].itertuples(index=False)]
        low = (g['paid_rate'] < LOW_PAID) & (g['what_worked'] != '')     # nothing worked: say so, list what was tried
        g.loc[low, 'what_worked'] = ('Rebills almost never paid: consider appeal or write-off instead. Tried: '
                                     + g.loc[low, 'what_worked'])
        g['level'] = level
        rows.append(g[g['what_worked'] != ''])
    out = pd.concat(rows, ignore_index=True)
    for c in ('payer', 'code'):
        if c not in out:
            out[c] = np.nan
    out = out[['level', 'reason', 'payer', 'code', 'n_rebills', 'paid_rate', 'what_worked']]
    path = os.path.join('artifacts', TAG, 'rebill_what_worked.csv')
    out.to_csv(path, index=False)
    print(f"rebills {len(r):,} (paid {r['paid'].mean():.0%}) -> {path}: "
          + ', '.join(f"{lv} {int((out['level'] == lv).sum()):,}" for lv in levels))


if __name__ == '__main__':
    main()
