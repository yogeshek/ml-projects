"""
Data preparation and features for scoring new charge lines (Step 17, 2026-12-10).

Same rules as claims_denials.py (Steps 1-2 label rules, Step 7 cleaning, Step 8 fills / caps, Step 9 features,
Step 16c root-cause mapping). score_new_charges.py uses this module; claims_denials.py still has its own copy of these
functions (the training record). KEEP THE TWO IN SYNC: score_new_charges.py --check compares its output with the
Step 18 scored file, line by line.

Learned values (Step 8: age median, filing-limit modes, caps) are passed in as a dict (fill_values.joblib), never
relearned on new lines.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
# =====================================================================================================================
# denial_pipeline.py: the DATA PREPARATION used to score new charge lines (read this box first)
# =====================================================================================================================
# The same rules as claims_denials.py, packed as functions so score_new_charges.py can prepare a fresh extract the
# same way the training data was prepared. Nothing here trains a model or learns anything from the new lines.
#   1. constants                     code lists, columns to drop, root-cause mapping
#   2. submit_date()                 the moment of scoring: billing (v1/v2) or posting (v3)
#   3. prepare()                     Steps 1-2: scope filters + the outcome so far (only for checking later)
#   4. clean()                       Step 7: Self Pay out, codes made consistent, types, redundant columns dropped
#   5. handle_missing_and_outliers() Step 8: fills and caps with the values learned on TRAIN (fill_values.joblib)
#   6. claim_context(), engineer()   Step 9: the model inputs (timing, counts, codes, claim / visit, repeat service)
#      ncci_features()               Step 9, v4 only: CMS NCCI bundling + unit-limit inputs (files in data/reference)
#   7. cb_frame()                    the table CatBoost reads
#   8. root_cause()                  Step 16c: the actual reason class of a line that is already denied
# Order of use: prepare -> clean -> handle_missing_and_outliers -> engineer -> (models in score_new_charges.py)
# IMPORTANT: if a rule changes in claims_denials.py, change it here too; score_new_charges.py --check compares.
# =====================================================================================================================

# ---------------------------------------------------------------- Step 2: label rules (only to report outcomes so far)
# Reason codes in a denial message, and the 'expected adjustment' codes that do NOT count as a denial (Step 2b).
CARC_RE = re.compile(r'\b(CO|OA|PR|PI|CR)\s?([A-Z]?\d{1,3})\b')
EXPECTED = {'CO24', 'CO45', 'OA23', 'CO23', 'PR1', 'PR2', 'PR3', 'CO246', 'OA246', 'PI246', 'PR246'}

# ---------------------------------------------------------------- Step 7
# Columns dropped by the cleaning (redundant / near-constant) and the helper columns dropped after the features.
DX_COLS = [f'DX{i}' for i in range(1, 13)]
MOD_COLS = ['MODIFIER_1', 'MODIFIER_2', 'MODIFIER_3', 'MODIFIER_4']
DROP_NOW = ['CPT', 'BILLING_SOURCE', 'MODIFIER_GROUP',
            'RVU_RATE_BILLING', 'TOTAL_WRVU', 'FACILITY_TYPE', 'CREATED_DATE',
            'RP_SPECIALTY', 'REFERRING_PROVIDER_NAME', 'SP_SPECIALTY', 'PHYSICIAN_TAX_ID',
            'SECONDARY_INSURANCE_IPA',
            'RVU_RATE', 'MEV_VALUE', 'MCAL_PROF_COMP', 'PRIMARY_INSURANCE_IPA', 'PROVIDER_SUBGROUP',
            'SPECIALTY', 'SNF_Y_N', 'LOCATION_TAX_ID', 'FEE_SCHEDULE_CLASSIFICATION']
DROP_AFTER_FEATURES = ['DX5', 'DX6', 'DX7', 'DX8', 'DX9', 'DX10', 'DX11', 'DX12', 'MODIFIER_3', 'MODIFIER_4',
                       'SUPERVISING_PROVIDER', 'SECONDARY_INSURANCE_NAME',
                       'DATE_OF_SERVICE', 'CHARGE_PROCESS_DATE', 'FIRST_BILLED_DATE']
# ---------------------------------------------------------------- Step 8
# Columns where empty means 'not applicable' ('NONE'), and the money / unit columns that are capped.
NOT_APPLICABLE = MOD_COLS + [f'DX{i}' for i in range(2, 13)] + ['SECONDARY_INSURANCE_NAME', 'SEC_PAYER_SUBGROUPING',
                                                                  'ENCOUNTER_REFERRING_PROVIDER']
CAP_COLS = ['UNITS', 'CHARGES', 'MCARE_FEE', 'MCAL_FEE']

# ---------------------------------------------------------------- Step 16c: root-cause classes (Stage 2 labels)
# Reason code (CARC number) -> class, and the denial-category text -> class (used when no reason code maps).
CLASS_BY_CARC = {
    'COB / wrong payer':            ['22', 'B11', '109'],
    'Eligibility / coverage':       ['27', '31', '26', '177', '200', '32', '33', '24'],
    'Authorization / referral':     ['197', '198', '15', '243', '288', '62'],
    'Bundling / inclusive':         ['97', 'P14', '234', 'B15'],
    'Coding':                       ['4', '11', '236', '5', '6', '7', '9', '146', '167', '50', '182', '181'],
    'Missing information':          ['16', '226', '252', 'A1', '129', '125', '17'],
    'Duplicate':                    ['18', 'B13'],
    'Timely filing':                ['29'],
    'Non-covered / benefit limit':  ['96', '204', '49', '119', '35', '256', '222'],
    'Provider / credentialing':     ['B20', '208', 'B7', '170', '185', 'P16', 'B9'],
}
CARC_TO_CLASS = {num: cls for cls, nums in CLASS_BY_CARC.items() for num in nums}
CLASS_BY_CATEGORY = {
    'Eligibility related issue': 'Eligibility / coverage', 'Inclusive': 'Bundling / inclusive',
    'Authorization': 'Authorization / referral', 'Additional Information Required': 'Missing information',
    'Medical Records Required': 'Missing information', 'Missing/Invalid Information': 'Missing information',
    'Duplicate': 'Duplicate', 'Timely Filing': 'Timely filing', 'Maximum Benefit Reached': 'Non-covered / benefit limit',
    'Non Covered': 'Non-covered / benefit limit', 'Primary Paid Maximum': 'COB / wrong payer',
    'Appeal Decision Upheld': 'COB / wrong payer', 'Provider Related issue': 'Provider / credentialing',
    'Modifier Related Issue': 'Coding', 'CPT Denial': 'Coding', 'Diagnosis': 'Coding', 'POS Denial': 'Coding',
    'Medical Necessity': 'Coding'}


# ================================================================ the moment of scoring (anchor)
# 'billing' (v1, v2): SUBMIT_DATE = the later of first billed date and posting date; claim context by CLAIM_ID.
# 'posting' (v3, decision 2026-12-10): the charge is scored when it is POSTED, before billing, so nothing created at
#   billing is used: SUBMIT_DATE = posting date (CHARGE_PROCESS_DATE); claim context by ENCOUNTER_NUMBER, counting only
#   lines posted on or before this one. The billed date is kept only to check outcomes later.
def submit_date(d, anchor='billing'):
    processed = pd.to_datetime(d['CHARGE_PROCESS_DATE'], errors='coerce')
    if anchor == 'posting':
        return processed
    billed = pd.to_datetime(d['FIRST_BILLED_DATE'], errors='coerce')
    return billed.where(billed >= processed, processed)              # not billed yet: the processing date


# ================================================================ Steps 1-2 on an extract
# Keep in-scope lines (real procedure code, DX1, > $0, not billed before the service), add SUBMIT_DATE, and record the
# outcome so far (is_denied, outcome_known) so predictions can be checked later. The outcome is NEVER a model input.
def prepare(raw, anchor='billing'):
    """Step 1 scope rules + SUBMIT_DATE, and the Step 2 label rules for the outcome so far.
    Returns (lines kept, counts of lines removed per rule)."""
    d = raw.copy()
    base = d['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
    keep = base.str.match(r'^(\d{5}|\d{4}[A-Z]|[A-Z]\d{4})$') & d['DX1'].notna() & (d['CHARGES'] > 0)
    removed = {'non-procedure / no DX1 / $0': int((~keep).sum())}
    d = d[keep].copy()
    billed = pd.to_datetime(d['FIRST_BILLED_DATE'], errors='coerce')
    d['SUBMIT_DATE'] = submit_date(d, anchor)
    bad = billed < pd.to_datetime(d['DATE_OF_SERVICE'], errors='coerce')   # data error (only known once billed)
    removed['billed before service'] = int(bad.sum())
    d = d[~bad].copy()
    # outcome so far (never a feature)
    msg = d['LBL_FIRST_DENIAL_MESSAGE'].fillna(d['LBL_DENIAL_REASON']).fillna('').str.upper()
    expected_only = msg.map(lambda s: {g + n for g, n in CARC_RE.findall(s)}).map(lambda s: bool(s) and s <= EXPECTED)
    d['is_denied'] = ((d['LBL_HAS_DENIAL'] == 1) & ~expected_only).astype(int)
    paid = pd.to_datetime(d['LBL_FIRST_PAID_DATE'], errors='coerce')
    d.loc[(d['is_denied'] == 1) & paid.notna() & (paid < pd.to_datetime(d['LBL_FIRST_DENIAL_DATE'], errors='coerce')),
          'is_denied'] = 0
    d['outcome_known'] = ((d['LBL_HAS_DENIAL'] == 1) | d['LBL_N_TRANSACTIONS'].notna()).astype(int)
    d['LBL_PAID_THEN_DENIED'] = 0
    return d, removed


# ================================================================ Step 7
# Same cleaning as training: Self Pay out, E11.65 = E1165, upper-case codes, place of service as text, dates as dates.
def exclude_scope(d):
    return d[d['PRI_PAYER_SUBGROUPING'] != 'Self Pay']


def fix_values(d):
    d = d.copy()
    for c in DX_COLS:
        d[c] = d[c].astype(str).str.replace('.', '', regex=False).str.strip().str.upper().where(d[c].notna())
    for c in MOD_COLS:
        d[c] = d[c].astype(str).str.strip().str.upper().where(d[c].notna())
    d['CPT_BASE_CODE_ONLY'] = d['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
    d['PATIENT_GENDER'] = d['PATIENT_GENDER'].fillna('U')
    return d


def fix_types(d):
    d = d.copy()
    d['PLACE_OF_SERVICE'] = d['PLACE_OF_SERVICE'].astype('Int64').astype(str)
    for c in ['DATE_OF_SERVICE', 'CHARGE_PROCESS_DATE', 'FIRST_BILLED_DATE']:
        d[c] = pd.to_datetime(d[c], errors='coerce')
    return d


def clean(d):
    d = fix_types(fix_values(exclude_scope(d)))
    return d.drop(columns=[c for c in DROP_NOW if c in d.columns])


# ================================================================ Step 8 (values learned on train, passed in)
# Fill and cap with the TRAIN values (fv = fill_values.joblib). New lines never change these values.
def handle_missing_and_outliers(d, fv):
    d = d.copy()
    d['has_secondary'] = d['SEC_PAYER_SUBGROUPING'].notna().astype(int)
    d[NOT_APPLICABLE] = d[NOT_APPLICABLE].fillna('NONE')
    d['PATIENT_AGE'] = d['PATIENT_AGE'].fillna(fv['age_median'])
    d['TFL_DAYS'] = (d['TFL_DAYS'].fillna(d['PRIMARY_INSURANCE_NAME'].map(fv['tfl_by_plan']))
                                  .fillna(d['PRI_PAYER_SUBGROUPING'].map(fv['tfl_by_group']))
                                  .fillna(fv['tfl_overall']))
    for c in CAP_COLS:
        d[c] = d[c].clip(upper=fv['caps'][c])
    return d


# ================================================================ Step 9
# claim_context(): lines / charges / codes on the same claim (v1/v2) or visit posted so far (v3).
# engineer(): every Step 9 input (timing, counts, flags, code groups, claim context, repeat service).
def claim_context(d, anchor='billing'):
    """Other lines of the same claim / visit: lines, total charges, distinct codes, lines with the same code."""
    d = d.copy()
    if anchor != 'posting':                       # v1 / v2: the whole claim (CLAIM_ID, else the encounter)
        claim_key = d['CLAIM_ID'].astype(str).where(d['CLAIM_ID'].notna(), 'ENC_' + d['ENCOUNTER_NUMBER'].astype(str))
        g = d.groupby(claim_key)
        d['claim_lines'] = g['CHARGE_ID'].transform('size')
        d['claim_total_charges'] = g['CHARGES'].transform('sum')
        d['claim_distinct_cpt'] = g['CPT_BASE_CODE_ONLY'].transform('nunique')
        d['claim_same_cpt_lines'] = d.groupby([claim_key, d['CPT_BASE_CODE_ONLY']])['CHARGE_ID'].transform('size')
        return d
    # v3: the encounter, counting only lines POSTED ON OR BEFORE this line (what is known when it is scored)
    t = pd.DataFrame({'enc': d['ENCOUNTER_NUMBER'].astype(str).to_numpy(),
                      'date': pd.to_datetime(d['CHARGE_PROCESS_DATE'], errors='coerce').to_numpy(),
                      'cpt': d['CPT_BASE_CODE_ONLY'].astype(str).to_numpy(),
                      'charges': d['CHARGES'].to_numpy()})
    t['date'] = t['date'].fillna(pd.Timestamp.max.normalize())          # no posting date: count after everything
    d['claim_lines'] = t.groupby('enc')['date'].rank(method='max').to_numpy()
    day_sum = t.groupby(['enc', 'date'])['charges'].sum().groupby(level=0).cumsum()
    d['claim_total_charges'] = day_sum.reindex(pd.MultiIndex.from_frame(t[['enc', 'date']])).to_numpy()
    d['claim_same_cpt_lines'] = t.groupby(['enc', 'cpt'])['date'].rank(method='max').to_numpy()
    # distinct codes posted on or before: each (encounter, code) counts from its first posting date
    firsts = t.groupby(['enc', 'cpt'])['date'].min().reset_index()
    ev = pd.DataFrame({'enc': firsts['enc'], 'date': firsts['date'], 'kind': 0, 'inc': 1, 'row': -1})
    q = pd.DataFrame({'enc': t['enc'], 'date': t['date'], 'kind': 1, 'inc': 0, 'row': np.arange(len(t))})
    allx = pd.concat([ev, q], ignore_index=True).sort_values(['enc', 'date', 'kind'], kind='mergesort')
    allx['cum'] = allx.groupby('enc')['inc'].cumsum()
    d['claim_distinct_cpt'] = allx[allx['kind'] == 1].sort_values('row')['cum'].to_numpy()
    return d


# ================================================================ Step 9 (v4): CMS NCCI bundling (PTP) + unit limits (MUE)
# Decision 2026-12-11 (Step 19, A/B in scratch/ab_ncci.py: Stage 2 macro F1 +0.005 valid / +0.012 test over 4 seeds).
# The CMS files are LOOKUP TABLES: they add 6 columns to each line; the model learns from outcomes how much they matter.
# Only lines posted ON OR BEFORE this line are used (what is known when it is scored), same patient + service date.
#   ncci_ptp            0 no edit | 1 edit, bypass modifier present | 2 edit, modifier allowed but missing |
#                       3 edit, no modifier allowed. Edit = this code is Column 2 of an active Medicare practitioner PTP
#                       pair whose Column 1 code is on another line (same patient, date, rendering provider)
#   ncci_is_col1        this line is the Column 1 (main) code of such a pair
#   mue / mue_mai       the code's daily unit limit (-1 = none) and how it is applied (1 line, 2-3 date of service)
#   units_over_mue      units on this line > limit
#   day_units_over_mue  units for the patient + date + code so far (all providers) > limit
# Files (user downloads each quarter): data/reference/Medicare_NCCI_PTP_edits/*/*.txt (4 files),
#                                      data/reference/practitionerservices*/*.csv (MUE)
REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'reference')
NCCI_COLS = ['ncci_ptp', 'ncci_is_col1', 'mue', 'mue_mai', 'units_over_mue', 'day_units_over_mue']
NCCI_SCALE = ['ncci_ptp', 'mue', 'mue_mai']                    # numeric inputs
NCCI_FLAGS = ['ncci_is_col1', 'units_over_mue', 'day_units_over_mue']
# modifiers that can bypass a PTP edit when the edit allows a modifier (NCCI policy manual)
BYPASS = ({'59', 'XE', 'XP', 'XS', 'XU', '24', '25', '57', '58', '78', '79', '27', '91', 'LT', 'RT', 'LC', 'LD', 'RC',
           'LM', 'RI', 'E1', 'E2', 'E3', 'E4', 'FA', 'TA'} | {f'F{i}' for i in range(1, 10)} | {f'T{i}' for i in range(1, 10)})


def ncci_files(ref_dir=REF_DIR):
    ptp = sorted(glob.glob(os.path.join(ref_dir, 'Medicare_NCCI_PTP_edits', '*', '*.[Tt][Xx][Tt]')))
    mue = sorted(glob.glob(os.path.join(ref_dir, 'practitionerservices*', '*.csv')))
    if len(ptp) != 4 or len(mue) != 1:
        raise SystemExit(f'NCCI reference files not found in {ref_dir}: {len(ptp)} PTP files (need 4), '
                         f'{len(mue)} MUE csv (need 1)')
    return ptp, mue[0]


def load_ptp(codes, ref_dir=REF_DIR):
    """Medicare practitioner PTP edits between codes we use: col1, col2, effective / deletion date, modifier 0/1/9."""
    parts = []
    for f in ncci_files(ref_dir)[0]:
        p = pd.read_csv(f, sep='\t', skiprows=6, header=None, dtype=str, usecols=range(6),
                        names=['col1', 'col2', 'prior', 'eff', 'dele', 'mod'], encoding='latin-1')
        parts.append(p[p['col1'].isin(codes) & p['col2'].isin(codes)])
    p = pd.concat(parts, ignore_index=True)
    p['eff'] = pd.to_datetime(p['eff'], format='%Y%m%d', errors='coerce')
    p['dele'] = pd.to_datetime(p['dele'].where(p['dele'].str.strip() != '*'), format='%Y%m%d', errors='coerce')
    p['mod'] = pd.to_numeric(p['mod'], errors='coerce')
    return p.drop(columns='prior').drop_duplicates()


def load_mue(ref_dir=REF_DIR):
    """Medicare practitioner MUE: code -> max units per day (mue) and adjudication indicator (mai 1/2/3)."""
    m = pd.read_csv(ncci_files(ref_dir)[1], header=None, usecols=[0, 1, 2], names=['cpt', 'mue', 'mai'], dtype=str,
                    encoding='latin-1')
    m = m[m['cpt'].astype(str).str.match(r'^[0-9A-Z]{5}$')]           # skip the licence / header rows
    m['mue'] = pd.to_numeric(m['mue'], errors='coerce')
    m['mai'] = pd.to_numeric(m['mai'].str[:1], errors='coerce')
    return m.dropna(subset=['mue']).drop_duplicates('cpt').set_index('cpt')


def ncci_features(d, ref_dir=REF_DIR, detail=False):
    """Adds NCCI_COLS. d needs DATE_OF_SERVICE, CHARGE_PROCESS_DATE, PERSON_NUMBER / ENCOUNTER_NUMBER,
    RENDERING_PROVIDER, CPT_BASE_CODE_ONLY, UNITS and MODIFIER_1-4 (Step 9, before the helper columns are dropped).
    detail=True (scoring only, for the reviewer note; not model inputs) also adds:
      ncci_pair_codes  the other code(s) of the worst PTP edit on this line (this line = Column 2)
      ncci_col2_codes  codes bundled into this line (this line = Column 1)
      ncci_day_units   units for the patient + date + code posted so far"""
    if not d.index.is_unique:
        raise ValueError('ncci_features needs a unique index')
    d = d.copy()
    person = d['PERSON_NUMBER'].astype(str).where(d['PERSON_NUMBER'].notna(), 'ENC_' + d['ENCOUNTER_NUMBER'].astype(str))
    t = pd.DataFrame({'person': person, 'dos': d['DATE_OF_SERVICE'], 'prov': d['RENDERING_PROVIDER'].astype(str),
                      'post': d['CHARGE_PROCESS_DATE'].fillna(pd.Timestamp.max.normalize()),
                      'cpt': d['CPT_BASE_CODE_ONLY'].astype(str), 'units': d['UNITS'], 'idx': d.index})
    has_bypass = d[MOD_COLS].astype(str).isin(BYPASS).any(axis=1)
    # PTP: pairs of lines with the same patient + service date + rendering provider, other line posted on or before
    ptp = load_ptp(set(t['cpt']), ref_dir)
    t['g'] = pd.factorize(t[['person', 'dos', 'prov']].astype(str).agg('|'.join, axis=1))[0]
    multi = t[t.groupby('g')['idx'].transform('size') > 1]
    pairs = multi.merge(multi[['g', 'idx', 'cpt', 'post']], on='g', suffixes=('', '_o'))
    pairs = pairs[(pairs['idx'] != pairs['idx_o']) & (pairs['post_o'] <= pairs['post'])]

    def active(x):                                                   # edit in force on the service date
        return x[(x['eff'] <= x['dos']) & (x['dele'].isna() | (x['dele'] >= x['dos']))]

    a = active(pairs.merge(ptp, left_on=['cpt_o', 'cpt'], right_on=['col1', 'col2']))      # this line = Column 2
    a = a.assign(bypass=a['idx'].map(has_bypass).to_numpy())
    a['status'] = np.select([a['mod'] == 0, (a['mod'] == 1) & ~a['bypass'], a['mod'] == 1], [3, 2, 1], 0)
    d['ncci_ptp'] = a.groupby('idx')['status'].max().reindex(d.index).fillna(0).astype(int)
    b = active(pairs.merge(ptp, left_on=['cpt', 'cpt_o'], right_on=['col1', 'col2']))      # this line = Column 1
    d['ncci_is_col1'] = d.index.isin(b['idx']).astype(int)
    if detail:
        worst = a[a['status'] == a.groupby('idx')['status'].transform('max')]
        d['ncci_pair_codes'] = worst.groupby('idx')['cpt_o'].agg(lambda x: ', '.join(sorted(set(x)))).reindex(d.index)
        d['ncci_col2_codes'] = b.groupby('idx')['cpt_o'].agg(lambda x: ', '.join(sorted(set(x)))).reindex(d.index)
        mods = d[MOD_COLS].astype(str)                               # the bypass modifier(s) on the line, e.g. '25'
        d['ncci_bypass_mods'] = mods.where(mods.isin(BYPASS)).apply(
            lambda r: ', '.join(dict.fromkeys(r.dropna())), axis=1)
    # MUE: units on the line, and units for the patient + date + code posted so far (all providers)
    mue = load_mue(ref_dir)
    d['mue'] = t['cpt'].map(mue['mue']).fillna(-1)
    d['mue_mai'] = t['cpt'].map(mue['mai']).fillna(0).astype(int)
    d['units_over_mue'] = ((d['mue'] >= 0) & (t['units'] > d['mue'])).astype(int)
    day = t.groupby(['person', 'dos', 'cpt', 'post'])['units'].sum().groupby(level=[0, 1, 2]).cumsum()
    day_units = day.reindex(pd.MultiIndex.from_frame(t[['person', 'dos', 'cpt', 'post']])).to_numpy()
    d['day_units_over_mue'] = ((d['mue'] >= 0) & (day_units > d['mue'])).astype(int)
    if detail:
        d['ncci_day_units'] = day_units
    return d


E_M = {f'99{n}' for n in range(201, 500)}                          # office / hospital visit codes (E/M)


def _u(n):
    return f"{n:g} unit{'s' if n != 1 else ''}"


def ncci_note(r):
    """CMS NCCI lookup result in plain words for one scored line (needs ncci_features(detail=True)): what the
    Medicare rule says about THIS line as billed, and what to check. The facts come from the CMS tables
    (code pairs, modifier indicator, unit limits); the wording is ours (2026-12-15, user: say it as billed).
    Reviewer information only: the model already uses these inputs, with payer-specific weights."""
    notes, pair, code = [], r.get('ncci_pair_codes'), str(r.get('CPT_BASE_CODE_ONLY', ''))
    mods = r.get('ncci_bypass_mods') if isinstance(r.get('ncci_bypass_mods'), str) else ''
    if r['ncci_ptp'] == 3:
        notes.append(f'Bundling (NCCI): {pair} on the same visit already covers this code, and no modifier can '
                     f'unbundle it. Expect no separate payment; keep it if it documents the service, but do not rework a denial.')
    elif r['ncci_ptp'] == 2:
        hint = 'modifier 25 (separate visit)' if code in E_M else 'a modifier such as 59 / XU (separate procedure)'
        notes.append(f'Bundling (NCCI): billed with {pair} on the same visit and no modifier on this line, so it will '
                     f'be treated as part of {pair}. Add {hint} only if the notes support it; otherwise expect no separate payment.')
    elif r['ncci_ptp'] == 1:
        m = (f"modifiers {mods} are" if ',' in mods else f'modifier {mods} is') if mods else 'a modifier is'
        if '25' in mods.split(', ') and code in E_M:
            check = f'the notes show a significant, separate visit beyond the {pair}'
        else:
            check = 'the notes support it as a separate service'
        notes.append(f'Bundling (NCCI): billed with {pair} on the same visit; {m} already on this line, so it '
                     f'can be paid separately. Check {check}.')
    if r['ncci_is_col1'] == 1 and isinstance(r.get('ncci_col2_codes'), str):
        notes.append(f"Bundling (NCCI): {r['ncci_col2_codes']} on the same visit is bundled into this code. "
                     f'This line is normally paid; the risk is on the {r["ncci_col2_codes"]} line.')
    if r['mue'] >= 0:
        mai, lim = int(r['mue_mai']), r['mue']
        if lim == 0 and (r['units_over_mue'] == 1 or r['day_units_over_mue'] == 1):
            notes.append('Unit limit (MUE): Medicare allows 0 units of this code for practitioners (it is not paid '
                         'separately). Expect $0 unless the payer contract pays it; keep it if it documents the service.')
        elif mai == 1 and r['units_over_mue'] == 1:                 # per-line limit: the line's own units
            notes.append(f"Unit limit (MUE): {_u(r['UNITS'])} on this line, over the Medicare limit of {lim:g} per "
                         f'line. Check the units.')
        elif mai in (2, 3) and r['day_units_over_mue'] == 1:        # per-day limit: all lines that day
            tail = ('This limit is absolute: reduce the units.' if mai == 2 else
                    'Check the units; if they are right, it can be paid on appeal with records.')
            notes.append(f"Unit limit (MUE): {_u(r['ncci_day_units'])} of this code that day, over the Medicare "
                         f'limit of {lim:g} per day. {tail}')
    return ' | '.join(notes)


def engineer(d, anchor='billing', ncci=False, ncci_detail=False):
    d = d.copy()
    # timing
    d['days_to_submit'] = (d['SUBMIT_DATE'] - d['DATE_OF_SERVICE']).dt.days
    d['days_left'] = d['TFL_DAYS'] - d['days_to_submit']
    d['past_filing_limit'] = (d['days_left'] < 0).astype(int)
    d['old_service'] = (d['DATE_OF_SERVICE'].dt.year < 2025).astype(int)
    d['service_weekday'] = d['DATE_OF_SERVICE'].dt.dayofweek
    d['service_month'] = d['DATE_OF_SERVICE'].dt.month
    d['weekend_service'] = (d['service_weekday'] >= 5).astype(int)
    # counts and flags
    d['n_dx'] = (d[DX_COLS] != 'NONE').sum(axis=1)
    d['n_modifiers'] = (d[MOD_COLS] != 'NONE').sum(axis=1)
    d['has_modifier'] = (d['n_modifiers'] > 0).astype(int)
    d['units_gt_1'] = (d['UNITS'] > 1).astype(int)
    d['no_mcare_fee'] = (d['MCARE_FEE'] == 0).astype(int)
    d['no_mcal_fee'] = (d['MCAL_FEE'] == 0).astype(int)
    d['self_referred'] = (d['ENCOUNTER_REFERRING_PROVIDER'] == d['RENDERING_PROVIDER']).astype(int)
    d['supervisor_differs'] = (d['SUPERVISING_PROVIDER'] != d['RENDERING_PROVIDER']).astype(int)
    # code level
    cb = d['CPT_BASE_CODE_ONLY']
    d['code_type'] = np.select([cb.str.match(r'^\d{5}$'), cb.str.match(r'^G\d{4}$'), cb.str.match(r'^J\d{4}$'),
                                cb.str.match(r'^A\d{4}$')], ['CPT', 'HCPCS_G', 'HCPCS_J', 'HCPCS_A'], 'OTHER')
    d['DX1_cat'] = d['DX1'].str[:3]
    d['DX1_chapter'] = d['DX1'].str[0]
    for c in ['DX2', 'DX3', 'DX4']:
        d[f'{c}_cat'] = d[c].where(d[c] == 'NONE', d[c].str[:3])
    d = claim_context(d, anchor)
    # repeat service: same patient, same date of service, same code, processed on or before this line
    person = d['PERSON_NUMBER'].astype(str).where(d['PERSON_NUMBER'].notna(), 'ENC_' + d['ENCOUNTER_NUMBER'].astype(str))
    d['prior_same_service_lines'] = d['CHARGE_PROCESS_DATE'].groupby([person, d['DATE_OF_SERVICE'],
                                                                      d['CPT_BASE_CODE_ONLY']]).rank(method='max')
    if ncci:                                                 # v4: CMS NCCI bundling + unit limits
        d = ncci_features(d, detail=ncci_detail)
    d = d.drop(columns=[c for c in DROP_AFTER_FEATURES if c in d.columns])
    return d.drop(columns=['service_month'])                 # Step 10 decision


def cb_frame(d, cb_cat, cb_num):
    x = d[cb_cat + cb_num].copy()
    x[cb_cat] = x[cb_cat].fillna('NONE').astype(str)
    return x


# ================================================================ Step 16c: actual reason of a denied line
# For lines that are already denied: which of the 11 classes the real denial belongs to (for checking Stage 2).
def root_cause(message, reason, category):
    msg = (message if isinstance(message, str) else reason if isinstance(reason, str) else '').upper()
    for code in sorted({g + n for g, n in CARC_RE.findall(msg)} - EXPECTED):
        cls = CARC_TO_CLASS.get(re.sub(r'^(CO|OA|PI|PR|CR)', '', code))
        if cls:
            return cls
    first = category.split(',')[0].strip() if isinstance(category, str) else None
    return CLASS_BY_CATEGORY.get(first, 'Other')
