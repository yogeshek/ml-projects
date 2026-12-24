"""
Claims denial model: demo dashboard (local only).

Run from models/claims_denials/:   streamlit run app.py      (settings in .streamlit/config.toml: localhost only)
Data: artifacts/results_table.pkl (built by build_results_table.py) and artifacts/test_flagged_drivers.csv
(Step 15b SHAP drivers). Both are line-level and git-ignored.

Version 4: two tabs.
  - Work queue (prediction): "pretend today is 1 Nov 2025". Test lines (Nov 2025-Jan 2026) with outcomes hidden;
    the lines the model flags (>= 0.60) are sorted by risk with the top-3 reasons. A switch reveals what happened.
  - Model performance (history): version 3 content (denials vs flags by grouping and by month).
The question box and the sidebar filters drive both tabs.
Version 5: the queue also shows the Stage 2 likely denial reason (top 3, artifacts/test_flagged_stage2.csv from
Step 17a) and who usually fixes it; the reveal switch adds the actual reason.
Version 7 (2026-12-10): first tab "Dec 2026 work queue": charges posted Dec 2026 scored by the v2 model
(artifacts/v2_2026nov/scored_charges_2026Dec.csv from Step 18). Sidebar filters and the question box apply to it too.
Version 8 (2026-12-11): ONE model for everything (user decision): the newest trained run (v4_ncci, else v3_posting).
  - Work queue: unbilled charges posted Dec 2026 onwards (artifacts/<tag>/scored_charges_unbilled.csv from
    extract_data.py unbilled + score_new_charges.py). Billed lines leave the queue.
  - Replay + history tabs: the SAME model's validation / test months (artifacts/<tag>/results_table.pkl, written by
    claims_denials.py). Until that run has been trained, they fall back to the first run's files (artifacts/).
"""
import getpass
import json
import os
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from query_assistant import interpret

HERE = os.path.dirname(os.path.abspath(__file__))
# ONE model (decision 2026-12-11): the newest trained run. Its folder holds the history table, the test drivers and
# reasons, and the scored work queue.
MODEL_TAGS = ('v4_ncci', 'v3_posting')
TODAY = pd.Timestamp.today().normalize()   # contract timely filing: days left = file-by date - today
SOON_DAYS = 14                             # "due soon" window for the contract file-first list
MODEL_TAG = next((t for t in MODEL_TAGS if os.path.exists(os.path.join(HERE, 'artifacts', t, 'stage2_catboost.cbm'))),
                 MODEL_TAGS[-1])
ART = os.path.join(HERE, 'artifacts', MODEL_TAG)
# user-guide screenshots: DASHBOARD_DATA_DIR = a folder of MADE-UP data with the same files (presentation/user_guide/)
DEMO_DIR = os.environ.get('DASHBOARD_DATA_DIR')
if DEMO_DIR:
    ART = DEMO_DIR
HIST_DIR = ART if os.path.exists(os.path.join(ART, 'results_table.pkl')) else os.path.join(HERE, 'artifacts')
LEGACY_HISTORY = HIST_DIR != ART                     # history from the first run (2025) until this run is retrained
DATA = os.path.join(HIST_DIR, 'results_table.pkl')
DRIVERS = os.path.join(HIST_DIR, 'test_flagged_drivers.csv')
STAGE2 = os.path.join(HIST_DIR, 'test_flagged_stage2.csv')     # Step 17a: Stage 2 top-3 likely reasons
HIST_CFG = os.path.join(HIST_DIR, 'scoring_config.json')
HIST_SPLIT = (json.load(open(HIST_CFG)) if os.path.exists(HIST_CFG) else {})
HIST_SPLIT.setdefault('train_end', '2025-08')
HIST_SPLIT.setdefault('valid_end', '2025-10')
# the work queue: unbilled charges scored by score_new_charges.py (older Dec file as a fallback)
DEC = next((p for p in [os.path.join(ART, 'scored_charges_unbilled.csv'), os.path.join(ART, 'scored_charges_2026Dec.csv')]
            if os.path.exists(p)), os.path.join(ART, 'scored_charges_unbilled.csv'))
# DEMO VIEW (2026-12-24): all charges posted since Dec 2026, billed or not. On only while this file exists (this PC only,
# never sent to Snowflake). To go live: delete or rename scored_charges_demo.csv; the page then shows the unbilled queue.
DEMO_FILE = os.path.join(ART, 'scored_charges_demo.csv')
DEMO_VIEW = os.path.exists(DEMO_FILE)
if DEMO_VIEW:
    DEC = DEMO_FILE
# 'Mark as worked' clicks: a local SQLite file, separate for the demo so demo clicks never mix with real work.
# Switched off in the Snowflake build (its files are temporary, clicks would be lost) until a table is set up.
WORKED_ON = True
WORKED_DB = os.path.join(ART, 'worked_status_demo.db' if DEMO_VIEW else 'worked_status.db')
if WORKED_ON:
    import worked_store
THRESHOLD, HIGH = float(HIST_SPLIT.get('threshold', 0.60)), 0.80   # from scoring_config.json, the same value the scorer uses
OUTPUT_LABELS = {'both': 'Chart + table', 'chart': 'Chart', 'table': 'Table'}   # matches query_assistant.OUTPUTS
BLUE, ORANGE, GREY, RED = '#2a78d6', '#eb6834', '#6b7280', '#c0392b'

# grouping columns the user can choose (shown only if present in the results table)
GROUPINGS = {
    'Facility': 'FACILITY_NAME',
    'Rendering provider': 'RENDERING_PROVIDER',
    'Payer (subgrouping)': 'PRI_PAYER_SUBGROUPING',
    'Place of service': 'PLACE_OF_SERVICE',
    'Specialty group': 'SPECIALTY_GROUP',
    'Provider group': 'PROVIDER_GROUP',
    'Procedure code type': 'code_type',
    'Procedure code': 'CPT_BASE_CODE_ONLY',
    'Posting month': 'month',              # v3 / v4 score at posting: SUBMIT_DATE = posting date
}

# Stage 2 root-cause class -> team that usually fixes it (docs/project_steps.md, Step 16c)
WHO_FIXES = {
    'COB / wrong payer': 'Billing / COB', 'Eligibility / coverage': 'Front desk / registration',
    'Authorization / referral': 'Prior-auth team', 'Bundling / inclusive': 'Coders', 'Coding': 'Coders',
    'Missing information': 'Billing / clinic', 'Duplicate': 'Billing', 'Timely filing': 'Billing',
    'Non-covered / benefit limit': 'Patient / financial counselling', 'Provider / credentialing': 'Credentialing',
    'Other': 'Billing',
}

# model feature names -> words for the drivers column
FRIENDLY = {
    'PRI_PAYER_SUBGROUPING': 'Payer', 'PRIMARY_INSURANCE_NAME': 'Insurance plan',
    'SEC_PAYER_SUBGROUPING': 'Secondary payer', 'CPT_BASE_CODE_ONLY': 'Procedure code',
    'MODIFIER_1': 'Modifier 1', 'MODIFIER_2': 'Modifier 2', 'days_to_submit': 'Days from service to billing',
    'days_to_post': 'Days from service to posting',
    'prior_same_service_lines': 'Earlier lines for the same service', 'RENDERING_PROVIDER': 'Rendering provider',
    'code_type': 'Code type', 'ENCOUNTER_REFERRING_PROVIDER': 'Referring provider', 'DX1': 'Primary diagnosis',
    'days_left': 'Days left to file', 'CHARGES': 'Charge amount', 'PLACE_OF_SERVICE': 'Place of service',
    'MCARE_FEE': 'Medicare fee', 'MCAL_FEE': 'Medi-Cal fee', 'PATIENT_AGE': 'Patient age',
    'FACILITY_NAME': 'Facility', 'DX1_cat': 'Diagnosis 1 group', 'DX2_cat': 'Diagnosis 2 group',
    'DX3_cat': 'Diagnosis 3 group', 'DX4_cat': 'Diagnosis 4 group', 'claim_total_charges': 'Claim total charges',
    'claim_lines': 'Lines on the claim', 'claim_distinct_cpt': 'Distinct codes on the claim',
    'SPECIALTY_GROUP': 'Specialty', 'n_modifiers': 'Number of modifiers',
    # v4: CMS NCCI inputs
    'ncci_ptp': 'NCCI bundling edit', 'ncci_is_col1': 'Main code of an NCCI pair', 'mue': 'Daily unit limit (MUE)',
    'mue_mai': 'MUE type', 'units_over_mue': 'Units over the daily limit',
    'day_units_over_mue': 'Day total units over the daily limit',
}
NCCI_PTP_TEXT = {'0': 'none', '1': 'bundled pair, modifier already on the line', '2': 'bundled pair, modifier missing',
                 '3': 'bundled, no modifier allowed'}
DRIVER_RE = re.compile(r'([A-Za-z0-9_]+) = (.*?) \(([+-][\d.]+)\)')

st.set_page_config(page_title='Claims denial model', layout='wide')
# =====================================================================================================================
# How this file is organised
#   constants (above)  file paths, threshold, grouping columns, who-fixes-it table, friendly names for model inputs
#   load() / load_scored()   read the result files (cached; they reload when a file changes)
#   question box       the typed question -> query_assistant.interpret() -> fills the sidebar controls
#   sidebar            1. filters (all tabs)   2. grouping, number of groups, sort, Show (chart / table)
#   TAB 0  Work queue (unbilled charges)  scored by score_new_charges.py (real forecast, no outcome yet)
#   TAB 1  Work queue (replay of the test months)  "pretend it is <first test day>": outcomes hidden (reveal switch)
#   TAB 2  Model performance (history)  denied vs flagged lines by grouping and by month
# Run: streamlit run app.py (localhost only). Claude (Bedrock) sees only the question, never data rows.
# =====================================================================================================================


NUMERIC = {'days_to_submit', 'days_to_post', 'prior_same_service_lines', 'days_left', 'CHARGES', 'MCARE_FEE', 'MCAL_FEE', 'PATIENT_AGE',
           'claim_total_charges', 'claim_lines', 'claim_distinct_cpt', 'n_modifiers', 'mue'}


def friendly_value(col, v):
    if v == 'NONE':
        return 'none'
    if col == 'ncci_ptp':
        return NCCI_PTP_TEXT.get(str(v).split('.')[0], v)
    if col in ('ncci_is_col1', 'units_over_mue', 'day_units_over_mue'):
        return 'yes' if str(v).split('.')[0] == '1' else 'no'
    if col not in NUMERIC:                 # codes such as 99306 stay as written
        return v
    try:
        x = float(v)
        return f'{x:,.0f}' if abs(x) >= 10 or x == int(x) else f'{x:.2f}'
    except ValueError:
        return v


def friendly_reasons(text):
    if not isinstance(text, str):
        return ''
    return '; '.join(f'{FRIENDLY.get(col, col)}: {friendly_value(col, val)}'
                     for col, val, w in DRIVER_RE.findall(text) if float(w) > 0)


@st.cache_data
def load(path, modified, drivers_path, drivers_modified, stage2_path, stage2_modified, threshold):   # mtimes refresh the cache
    d = pd.read_pickle(path)
    d['CHARGE_ID'] = d['CHARGE_ID'].astype(str)
    d['flag'] = (d['p'] >= threshold).astype(int)        # the file has the flags of the training run (0.60)
    if drivers_path and os.path.exists(drivers_path):
        dr = pd.read_csv(drivers_path, usecols=['CHARGE_ID', 'top_3_drivers'], dtype={'CHARGE_ID': str})
        dr['reasons'] = dr['top_3_drivers'].map(friendly_reasons)
        d = d.merge(dr[['CHARGE_ID', 'reasons']], on='CHARGE_ID', how='left')
    if 'reasons' not in d:
        d['reasons'] = ''
    d['reasons'] = d['reasons'].fillna('')
    if stage2_path and os.path.exists(stage2_path):
        s2 = pd.read_csv(stage2_path, dtype={'CHARGE_ID': str})
        s2['likely_reason'] = s2.apply(lambda r: ' · '.join(f"{r[f'reason_{k}']} {r[f'reason_{k}_p']:.0%}" for k in (1, 2, 3)),
                                       axis=1)
        s2['in_top3'] = [a in (r1, r2, r3) for a, r1, r2, r3 in
                         zip(s2['actual_reason'], s2['reason_1'], s2['reason_2'], s2['reason_3'])]
        d = d.merge(s2[['CHARGE_ID', 'reason_1', 'likely_reason', 'actual_reason', 'in_top3']], on='CHARGE_ID', how='left')
        d['who_fixes'] = d['reason_1'].map(WHO_FIXES)
    return d


def bundling_action(reason, note):
    """What to do on a line whose likely reason is Bundling, from the CMS NCCI note (user, 2026-12-23): a modifier cannot
    fix 'never payable' lines (NCCI indicator 0, or a Medicare unit limit of 0 such as A4550). The line may still be
    needed to document the service (encounter data), so the advice is 'expect $0, do not rework', not 'remove'.
    The label and the model are unchanged; this is reviewer guidance only."""
    if reason != 'Bundling / inclusive':
        return ''
    n = note if isinstance(note, str) else ''
    if 'no modifier can unbundle' in n or 'allows 0 units' in n:
        return ('Not paid separately (Medicare): no modifier will fix it. Keep it if it documents the service; '
                'expect $0 unless the payer contract pays it, and do not rework the denial')
    if 'only if the notes support it' in n:
        return 'Fixable: add the modifier if the notes support a separate service'
    if 'already on this line' in n:
        return 'Modifier already on: check the notes support a separate service'
    if 'Unit limit' in n:
        return 'Check the units against the Medicare limit'
    return 'Payer bundling (no Medicare NCCI rule): check the payer policy'


@st.cache_data
def load_scored(path, modified, keep_billed=False):
    """New charge lines scored by score_new_charges.py (outcome not known yet); billed lines are dropped unless keep_billed (demo view)."""
    d = pd.read_csv(path, dtype={'CHARGE_ID': str, 'PLACE_OF_SERVICE': str, 'PERSON_NUMBER': str, 'ENCOUNTER_NUMBER': str})
    if str(d['model_version'].iloc[0]).startswith(('v3', 'v4')):   # v3 / v4: the gap is service -> posting (scored before billing)
        d['top_3_drivers'] = d['top_3_drivers'].fillna('').str.replace('days_to_submit =', 'days_to_post =', regex=False)
    d['reasons'] = d['top_3_drivers'].map(friendly_reasons)
    d['likely_reason'] = [' · '.join(f'{r} {p:.0%}' for r, p in zip(rs, ps)) for rs, ps in
                          zip(d[['reason_1', 'reason_2', 'reason_3']].values, d[['reason_1_p', 'reason_2_p', 'reason_3_p']].values)]
    d['who_fixes'] = d['reason_1'].map(WHO_FIXES)
    d['outcome'] = 'No answer yet'
    d.loc[d['outcome_known'] == 1, 'outcome'] = 'Answered, not denied'
    d.loc[d['is_denied'] == 1, 'outcome'] = 'Denied'
    if 'ncci_note' in d:                               # bundling split by the CMS NCCI situation (2026-12-23)
        d['bundling_action'] = [bundling_action(r, n) for r, n in zip(d['reason_1'], d['ncci_note'])]
    if 'CAP_FFS' in d:                                 # capitated or fee-for-service (2026-12-23)
        d['capitated'] = d['CAP_FFS'].map({'cap': 'Capitated', 'ffs': 'Fee-for-service'}).fillna('Unknown')
    for c in ('PERSON_NUMBER', 'ENCOUNTER_NUMBER'):     # whole numbers, shown without '.0' (2026-12-23)
        if c in d:
            d[c] = d[c].str.replace(r'\.0$', '', regex=True)
    if 'SPECIALTY' in d:                               # charge-line specialty (CLAIMS__CHARGES), filter + column (2026-12-23)
        d['specialty'] = d['SPECIALTY'].fillna('(not set)')
    if 'contract_name' in d:                           # contract of payer + our group, primary care only (2026-12-24)
        d['contract'] = d['contract_name'].fillna('')
    if 'billed' in d:                                  # the work queue is for lines not billed yet
        d['billing_status'] = d['billed'].map({0: 'Not billed', 1: 'Billed'})
        if not keep_billed:
            d = d[d['billed'] == 0]
    return d


if not os.path.exists(DATA):
    st.error(f'Results table not found ({DATA}). It is written by the training run: '
             f'`DENIAL_TAG={MODEL_TAG} python claims_denials.py`.')
    st.stop()
mtime = lambda f: os.path.getmtime(f) if os.path.exists(f) else 0
df = load(DATA, mtime(DATA), DRIVERS, mtime(DRIVERS), STAGE2, mtime(STAGE2), THRESHOLD)
dec = load_scored(DEC, mtime(DEC), DEMO_VIEW) if os.path.exists(DEC) else None
if WORKED_ON and dec is not None:
    worked_log = worked_store.read(WORKED_DB)
    _last = worked_log.drop_duplicates('charge_id', keep='last').set_index('charge_id')['status']
    dec = dec.assign(worked=dec['CHARGE_ID'].map(_last).fillna(worked_store.NOT_WORKED))


def line_of_business(d):
    """ECM = a facility with ECM or Street Medicine in its name (KERN ECM, La ECM, KERN STREET MEDICINE, La Street Medicine);
    every other facility = Non-ECM (user, 2026-12-17)."""
    if d is None or 'FACILITY_NAME' not in d:
        return d
    is_ecm = d['FACILITY_NAME'].astype(str).str.contains(r'\bECM\b|\bSTREET\s+MEDICINE\b', case=False, regex=True)
    return d.assign(line_of_business=np.where(is_ecm, 'ECM', 'Non-ECM'))


df, dec = line_of_business(df), line_of_business(dec)

# "What worked before" (2026-12-18): fixes made on rebills of past denials and how often they got paid, by likely
# reason x payer x code (build_rebill_lookup.py, from the RAW.NEXTGEN claim history). Grouped totals only.
REBILL = os.path.join(ART, 'rebill_what_worked.csv')
LEVEL_WORDS = {'reason + payer + code': 'same reason, payer and code', 'reason + code': 'same reason and code',
               'reason + payer': 'same reason and payer', 'reason': 'same reason, all payers'}


@st.cache_data
def load_rebill(path, modified):
    return pd.read_csv(path, dtype={'code': str}) if os.path.exists(path) else None


def what_worked(d, reason_col='reason_1'):
    """Fixes from past rebills of the same likely reason + payer + code (at least 10 rebills); no fallback."""
    lk = load_rebill(REBILL, mtime(REBILL))
    if lk is None or d.empty or reason_col not in d:
        return pd.Series('', index=d.index)
    # only the exact group (user, 2026-12-19): fixes from other codes / payers can mislead (e.g. a 99407 DX fix
    # shown on a 99214 line), so no fallback to reason + code / reason + payer / reason
    keys = {'reason + payer + code': ['reason', 'payer', 'code']}
    x = pd.DataFrame({'reason': d[reason_col].astype(str), 'payer': d['PRI_PAYER_SUBGROUPING'].astype(str),
                      'code': d['CPT_BASE_CODE_ONLY'].astype(str)}, index=d.index)
    out = pd.Series('', index=d.index)
    for level, k in keys.items():
        t = lk[lk['level'] == level].copy()
        t['txt'] = (t['what_worked'] + ' [' + LEVEL_WORDS[level] + ': ' + t['n_rebills'].map('{:,}'.format)
                    + ' rebills, ' + t['paid_rate'].map('{:.0%}'.format) + ' paid]')
        m = x[k].merge(t[k + ['txt']], on=k, how='left')['txt'].values
        fill = (out == '') & pd.notna(m)
        out[fill] = m[fill]
    out[out == ''] = 'No past rebills of this reason, payer and code (fewer than 10)'
    return out
HAS_STAGE2 = 'reason_1' in df.columns


# first thing to check for each likely reason, shown on the claim story card (general guidance, RCM to confirm; 2026-12-24)
NEXT_STEP = {
    'COB / wrong payer': 'Confirm which insurance is primary and bill that one first.',
    'Eligibility / coverage': 'Check that the coverage was active on the date of service.',
    'Authorization / referral': 'Check that an authorization or referral is on file and its number is on the claim.',
    'Coding': 'Check the code, the modifiers and the diagnosis against the visit note.',
    'Missing information': 'Complete the missing claim details or attach the document the payer asks for.',
    'Duplicate': 'Check whether the same service was already billed.',
    'Timely filing': 'Bill this line first and check the payer filing limit.',
    'Non-covered / benefit limit': 'Check whether the plan covers this service and whether a limit was reached.',
    'Provider / credentialing': 'Check that the rendering provider is credentialed with this payer.',
    'Other': 'Review the line before billing.',
}


def md(text):
    """Plain text for st.markdown: '$' would start a formula, '*', '_' and '[' formatting."""
    return re.sub(r'([\\$*_\[\]~`])', r'\\\1', str(text))


def claim_story(r):
    """One flagged line as a readable card: why -> likely reason -> what to do -> rules. No person or encounter number."""
    has = lambda c: c in r.index and isinstance(r[c], str) and r[c].strip() != ''
    with st.container(border=True):
        st.markdown(f"#### Claim story: code {md(r['CPT_BASE_CODE_ONLY'])} billed to {md(r['PRI_PAYER_SUBGROUPING'])}")
        st.caption(' · '.join(md(x) for x in [str(r['FACILITY_NAME']), str(r['RENDERING_PROVIDER']),
                                              'posted ' + pd.Timestamp(r['SUBMIT_DATE']).strftime('%d %b %Y')]))
        k = st.columns(4)
        k[0].metric('Denial risk', f"{r['p']:.0%}", help='The chance that this line is denied, as estimated by the model')
        k[1].metric('Charge', f"${r['CHARGES']:,.2f}")
        k[2].metric('Billing status', r['billing_status'] if has('billing_status') else 'Not billed')
        file_by = pd.to_datetime(r['contract_file_by'], errors='coerce') if 'contract_file_by' in r.index else pd.NaT
        if pd.notna(file_by) and r.get('billed', 0) == 0:
            k[3].metric('Days left to file', f'{(file_by - TODAY).days:,}', help=f'Contract filing limit: {file_by:%d %b %Y}')
        else:
            k[3].metric('Risk band', r['risk_band'])
        c1, c2, c3 = st.columns([1, 1, 1.4])
        with c1:
            st.markdown('**1. Why it was flagged**')
            why = [w for w in str(r['reasons']).split('; ') if w.strip()]
            st.markdown('\n'.join(f'- {md(w)}' for w in why) if why else 'No single input stands out.')
            st.caption('The inputs that raised the risk most, strongest first.')
        with c2:
            st.markdown('**2. Likely denial reason**')
            for i in (1, 2, 3):
                if has(f'reason_{i}') and pd.notna(r[f'reason_{i}_p']):
                    st.progress(float(min(1, max(0, r[f'reason_{i}_p']))), text=f"{md(r[f'reason_{i}'])} {r[f'reason_{i}_p']:.0%}")
            st.caption('If the line is denied, how likely each reason is.')
        with c3:
            st.markdown('**3. What to do**')
            st.markdown(f"**Who:** {md(WHO_FIXES.get(r['reason_1'], 'Billing'))}")
            step = r['bundling_action'] if has('bundling_action') else NEXT_STEP.get(r['reason_1'], NEXT_STEP['Other'])
            st.markdown(f'**First check:** {md(step)}')
            if has('what_worked'):
                st.markdown(f"**What worked before:** {md(r['what_worked'])}")
        rules = [(lab, r[c]) for lab, c in [('Medicare rule (NCCI)', 'ncci_note'), ('Contract rule', 'contract_note')] if has(c)]
        if rules:
            st.markdown('**4. Rules that apply**')
            for lab, txt in rules:
                st.markdown(f'- **{lab}:** {md(txt)}')
        if WORKED_ON:
            st.divider()
            worked_form(r)


def current_user():
    """Who is using the page: the Windows login on this PC. In Snowflake this becomes the Snowflake login (st.user)."""
    return getpass.getuser()


def worked_form(r):
    """'Mark as worked' on the claim story card: each click adds a row to WORKED_DB."""
    cid = r['CHARGE_ID']
    st.markdown('**Mark this line**')
    with st.form(f'worked_{cid}', border=False):
        c = st.columns([1.2, 2, 3])
        status = c[0].selectbox('Status', worked_store.STATUSES)
        action = c[1].selectbox('What was done', worked_store.ACTIONS, index=None, placeholder='Pick one')
        note = c[2].text_input('Note (optional)', max_chars=200, placeholder='No patient details')
        who = current_user()
        if st.form_submit_button('Save', type='primary'):
            if status == 'Worked' and not action:
                st.error('Pick what was done.')
            else:
                worked_store.save(WORKED_DB, {
                    'charge_id': cid, 'status': status, 'action_taken': action, 'note': note.strip() or None,
                    'worked_by': who, 'denial_risk': round(float(r['p']), 4), 'likely_reason': r['reason_1'],
                    'model_version': r.get('model_version')})
                st.session_state['story_charge'] = cid          # stay on this line after the page reloads
                st.session_state['worked_msg'] = f'Saved: {status}.'
                st.rerun()
    st.caption(f'Saved under your login: {md(who)}')
    past = worked_log[worked_log['charge_id'] == cid].iloc[::-1].head(5)
    for _, h in past.iterrows():
        st.caption(md(' · '.join(str(x) for x in [h['worked_at'][:16], h['worked_by'], h['status'], h['action_taken'], h['note']]
                                 if pd.notna(x) and x)))


def month_range(part_):
    m = pd.PeriodIndex(df.loc[df['split'] == part_, 'month'].unique(), freq='M').sort_values()
    return f"{m[0].strftime('%b %Y')} - {m[-1].strftime('%b %Y')}" if len(m) else ''


if LEGACY_HISTORY:   # first run: split by service month, so the submit months overlap; keep its own labels
    PERIOD_LABELS = {'valid': 'Validation (Sep-Oct 2025)', 'test': 'Test (Nov 2025-Jan 2026)'}
    VALID_LABEL, TEST_LABEL = 'Sep-Oct 2025', 'Nov 2025 - Jan 2026'
else:
    # the split is by posting month (scoring_config), not by the submit month shown in the table
    _p = lambda per: per.strftime('%b %Y')
    _v0, _v1 = pd.Period(HIST_SPLIT['train_end'], 'M') + 1, pd.Period(HIST_SPLIT['valid_end'], 'M')
    _t1 = max(pd.Period(m, 'M') for m in df.loc[df['split'] == 'test', 'month'].unique())
    VALID_LABEL, TEST_LABEL = f'{_p(_v0)} - {_p(_v1)}', f'{_p(_v1 + 1)} - {_p(_t1)}'
    PERIOD_LABELS = {'valid': f'Validation ({VALID_LABEL})', 'test': f'Test ({TEST_LABEL})'}
TRAIN_LABEL = f"Jan 2025 - {pd.Period(HIST_SPLIT['train_end'], 'M').strftime('%b %Y')}"
TEST_START = (pd.Period(HIST_SPLIT['valid_end'], 'M') + 1).start_time.strftime('%d %B %Y').lstrip('0')
_mcfg = os.path.join(ART, 'scoring_config.json')
_mend = json.load(open(_mcfg)).get('train_end', '2026-06') if os.path.exists(_mcfg) else '2026-06'
TRAIN_LABEL_MODEL = f"Jan 2025 - {pd.Period(_mend, 'M').strftime('%b %Y')}"
groupings = {label: col for label, col in GROUPINGS.items() if col in df.columns}


def options(d, col):
    return sorted(d[col].dropna().astype(str).unique())


# ---------------------------------------------------------------- question box (fills the controls below)
FILTERS = [('Line of business', 'line_of_business'), ('Facility', 'FACILITY_NAME'), ('Payer (subgrouping)', 'PRI_PAYER_SUBGROUPING'),
           ('Rendering provider', 'RENDERING_PROVIDER')]
FILTERS = [(lab, col) for lab, col in FILTERS if col in df.columns]
if dec is not None and 'specialty' in dec:          # work queue only: the history table has SPECIALTY_GROUP, not SPECIALTY
    FILTERS.append(('Specialty (work queue)', 'specialty'))
# 'Capitated or FFS' filter removed 2026-12-23: 0 capitated lines flagged and GOLD CAP_FFS is not reliable yet; the Capitated column stays
if DEMO_VIEW:
    FILTERS.append(('Billing status (demo)', 'billing_status'))
values_by_filter = {lab: sorted((set(options(df, col)) if col in df else set()) | (set(options(dec, col)) if dec is not None and col in dec else set()))
                    for lab, col in FILTERS}                     # names from both the history and the work-queue lines
if WORKED_ON and dec is not None:
    FILTERS.append(('Worked status', 'worked'))
    values_by_filter['Worked status'] = worked_store.STATUSES     # all of them, so a picked status stays valid after a save

st.title('Claims denial model')
if DEMO_DIR:
    st.caption(':orange[**Demo data:** made-up lines for the user guide, not real charges.]')
if DEMO_VIEW:
    st.warning('**Demo data:** the first tab shows all charges posted since 1 December 2026, billed or not. '
               'It is not the live work queue. Billed lines show what the model would have flagged before billing.')
with st.form('ask', clear_on_submit=False):
    q_col, b_col, c_col = st.columns([6, 1, 1.4])
    question = q_col.text_input('Ask a question', placeholder='e.g. risky lines by rendering provider for Pomona',
                                label_visibility='collapsed')
    use_claude = c_col.toggle('Use Claude', value=True, help='Off = simple keyword parser (works offline)')
    asked = b_col.form_submit_button('Ask', use_container_width=True)
if asked and question.strip():
    spec, source, note = interpret(question, list(groupings),
                                   {k_: v_ for k_, v_ in values_by_filter.items()      # sidebar only: 'worked' / 'billed' are
                                    if k_ not in ('Worked status', 'Billing status (demo)')},   # common words in a question
                                   use_claude=use_claude)
    st.session_state['period'] = spec['period'] or ['valid', 'test']
    for lab, _ in FILTERS:
        st.session_state[f'flt_{lab}'] = spec['resolved_filters'].get(lab, [])
    st.session_state['group'] = spec['group_by']
    if spec.get('sort_by') in ('Denied lines', 'Denial rate'):
        st.session_state['sort'] = spec['sort_by']
    if spec.get('top_n'):
        st.session_state['top_n'] = int(min(40, max(5, spec['top_n'])))
    st.session_state['output'] = spec.get('output', 'both')
    st.session_state['last_answer'] = (question, spec, source, note)
    st.rerun()
if 'last_answer' in st.session_state:
    q_, spec_, source_, note_ = st.session_state['last_answer']
    unmatched = [f"{lab}: {', '.join(names)}" for lab, names in spec_.get('filters', {}).items()
                 if lab != 'Period' and names and not spec_['resolved_filters'].get(lab)]
    NL = '  \n'                                       # Markdown line break
    st.info(f"**Understood as:** {spec_.get('explanation', '')}" + NL
            + f"Group by **{spec_['group_by']}**"
            + ''.join(f" · {lab} = {', '.join(v[:3])}{' …' if len(v) > 3 else ''}" for lab, v in spec_['resolved_filters'].items())
            + (f" · Period = {', '.join(spec_['period'])}" if spec_['period'] else '')
            + f" · Show **{OUTPUT_LABELS[spec_.get('output', 'both')].lower()}**"
            + NL + f"*Source: {source_}{' · ' + note_ if note_ else ''}. You can change any control in the sidebar.*")
    if unmatched:
        st.warning('No matching name found for ' + '; '.join(unmatched) + '. Check the spelling or pick from the sidebar.')
    if spec_.get('unsupported'):
        st.warning(f"**Not shown (this page can't do it yet):** {spec_['unsupported']}")

# ---------------------------------------------------------------- sidebar: filters (both tabs) + breakdown
st.sidebar.header('1. Filter the lines')
entity = df
dec_entity = dec
active = []
for label, col in FILTERS:
    picked = st.sidebar.multiselect(f'{label} (empty = all)', values_by_filter[label], key=f'flt_{label}')
    if picked:
        if col in entity:
            entity = entity[entity[col].astype(str).isin(picked)]
        if dec_entity is not None and col in dec_entity:
            dec_entity = dec_entity[dec_entity[col].astype(str).isin(picked)]
        active.append(f"{label}: {', '.join(picked[:3])}{' …' if len(picked) > 3 else ''}")
st.session_state.setdefault('period', ['valid', 'test'])     # default set here, not in the widget (avoids a warning)
part = st.sidebar.multiselect('Period (history tab only)', ['valid', 'test'], key='period',
                              format_func=PERIOD_LABELS.get)

st.sidebar.header('2. Break down by')
group_label = st.sidebar.selectbox('Group the results by', list(groupings), index=0, key='group')
group_col = groupings[group_label]
top_n = st.sidebar.slider('Groups to show in the chart', 5, 40, 15, key='top_n')
sort_by = st.sidebar.radio('Order the history chart by', ['Denied lines', 'Denial rate'], horizontal=True, key='sort')
min_lines = st.sidebar.number_input('Hide groups with fewer lines than', min_value=0, value=20, step=10, key='min_lines')
output = st.sidebar.radio('Show', list(OUTPUT_LABELS), format_func=OUTPUT_LABELS.get, horizontal=True, key='output')
show_chart, show_table = output in ('both', 'chart'), output in ('both', 'table')
if st.sidebar.button('Reset all'):
    for key_ in list(st.session_state):
        del st.session_state[key_]
    st.rerun()

filters_note = f"  **Filters:** {' · '.join(active)}" if active else ''


def summarise(d):
    tp = int(((d['flag'] == 1) & (d['is_denied'] == 1)).sum())
    flagged, denied = int(d['flag'].sum()), int(d['is_denied'].sum())
    return pd.Series({'lines': len(d), 'denied': denied, 'denial_rate': denied / len(d),
                      'flagged': flagged, 'precision': tp / flagged if flagged else float('nan'),
                      'recall': tp / denied if denied else float('nan'),
                      'denied_charges': d.loc[d['is_denied'] == 1, 'CHARGES'].sum()})


FMT = {'lines': '{:,.0f}', 'denied': '{:,.0f}', 'flagged': '{:,.0f}', 'denial_rate': '{:.1%}',
       'precision': '{:.1%}', 'recall': '{:.1%}', 'denied_charges': '${:,.0f}'}
NICE = {'lines': 'Lines', 'denied': 'Denied', 'denial_rate': 'Denial rate', 'flagged': 'Flagged',
        'precision': 'Precision', 'recall': 'Recall', 'denied_charges': 'Denied charges'}
NICE_FMT = {NICE[k]: v for k, v in FMT.items()}

tab_d, tab_q, tab_h = st.tabs(['Demo: all December charges' if DEMO_VIEW else 'Work queue (unbilled charges)', 'Work queue (replay of the test months)',
                               'Model performance (history)'])

# ================================================================ TAB 0: work queue (unbilled charges, Dec 2026 onwards)
with tab_d:
    if dec is None:
        st.warning('No scored file yet. Run `python extract_data.py unbilled`, then '
                   '`python score_new_charges.py --input data/charges_unbilled.csv`.')
    else:
        version = dec['model_version'].iloc[0] if 'model_version' in dec else MODEL_TAG
        scored_on = pd.Timestamp(mtime(DEC), unit='s').strftime('%d %b %Y')
        st.caption(('**Charge lines posted from December 2026, billed or not (demo)**' if DEMO_VIEW else
                    '**Charge lines posted from December 2026 that are not billed yet**') + f', scored on {scored_on} by model '
                   f'{version} (learned from charges posted {TRAIN_LABEL_MODEL}). '
                   + ('Most lines have no payer answer yet, so this tab does not show accuracy (see the replay tab). '
                      if DEMO_VIEW else 'This is a real forecast: no payer answer yet. Once a line is billed it leaves the queue. ') +
                   f'Lines with a denial risk of {THRESHOLD:.0%} or more are flagged for review.' + filters_note)
        if not DEMO_VIEW and os.path.basename(DEC) != 'scored_charges_unbilled.csv':
            st.info('Showing the earlier December extract (lines not billed at the time of that extract). For the daily queue run '
                    '`python extract_data.py unbilled` and `python score_new_charges.py --input data/charges_unbilled.csv`.')
        d_in = dec_entity
        if d_in.empty:
            st.warning('No December lines match the filters.')
        else:
            d_q = d_in[d_in['p'] >= THRESHOLD].copy()
            # no "payer answer" tile / outcome column here (2026-12-15): unbilled lines have no payer answer; the few
            # transactions on them are co-pays / adjustments posted before billing, not a payer decision
            k = st.columns(4)
            k[0].metric('Lines scored', f'{len(d_in):,}')
            k[1].metric('Flagged for review', f'{len(d_q):,}')
            k[2].metric('High risk (>= 0.80)', f"{int((d_q['p'] >= HIGH).sum()):,}")
            k[3].metric('Charges at risk (flagged lines)', f"${d_q['CHARGES'].sum():,.0f}")

            if DEMO_VIEW and 'billing_status' in d_in:
                bs = pd.crosstab(d_in['billing_status'], d_in['p'] >= THRESHOLD)
                st.caption('**Billing status:** ' + ' · '.join(
                    f"{s} {int(r.sum()):,} lines ({int(r.get(True, 0)):,} flagged)" for s, r in bs.iterrows()))

            # -------- where the risk is
            d_group_label, d_group_col = group_label, group_col
            if d_group_col not in d_in.columns:
                d_group_label, d_group_col = 'Facility', 'FACILITY_NAME'
                st.caption(f'"{group_label}" is not available for the December lines; grouped by facility instead.')
            st.subheader(f'Where the risk is: flagged lines by {d_group_label.lower()}')
            gd = (d_in.assign(grp=d_in[d_group_col].astype(str), at_risk=d_in['CHARGES'].where(d_in['flag'] == 1, 0),
                              high=(d_in['p'] >= HIGH).astype(int))
                  .groupby('grp').agg(lines=('flag', 'size'), flagged=('flag', 'sum'), high=('high', 'sum'),
                                      at_risk=('at_risk', 'sum'), mean_risk=('p', 'mean'))
                  .reset_index())
            gd = gd[(gd['lines'] >= min_lines) & (gd['flagged'] > 0)]
            if gd.empty:
                st.info('No group has flagged lines with these settings (try a lower "Hide groups with fewer lines than").')
            else:
                gd['share_flagged'] = gd['flagged'] / gd['lines']
                topd = gd.sort_values('flagged', ascending=False).head(top_n)
                bars = (alt.Chart(topd).mark_bar(color=ORANGE, cornerRadiusEnd=4)
                        .encode(y=alt.Y('grp:N', sort='-x', title=None), x=alt.X('flagged:Q', title='Flagged lines'),
                                tooltip=[alt.Tooltip('grp:N', title=d_group_label),
                                         alt.Tooltip('lines:Q', format=',', title='Lines scored'),
                                         alt.Tooltip('flagged:Q', format=',', title='Flagged'),
                                         alt.Tooltip('share_flagged:Q', format='.1%', title='Share flagged'),
                                         alt.Tooltip('at_risk:Q', format='$,.0f', title='Charges at risk')])
                        .properties(height=max(250, 22 * len(topd))))
                labels = bars.mark_text(align='left', dx=4, color=GREY).encode(text=alt.Text('at_risk:Q', format='$,.0f'))
                if show_chart:
                    st.altair_chart((bars + labels).properties(padding={'left': 5, 'top': 5, 'bottom': 5, 'right': 70}).configure_axis(grid=False, labelLimit=320, labelOverlap=False), use_container_width=True)
                    st.caption(f'Bars: flagged lines. Label: charges at risk. Showing {len(topd)} of {len(gd)} groups.')
                if show_table:
                    td = gd.sort_values('flagged', ascending=False)
                    td = pd.DataFrame({d_group_label: td['grp'], 'Lines scored': td['lines'], 'Flagged': td['flagged'],
                                       'High risk (>= 0.80)': td['high'], 'Share flagged': td['share_flagged'],
                                       'Average risk': td['mean_risk'], 'Charges at risk': td['at_risk']})
                    st.dataframe(td.style.format({'Lines scored': '{:,.0f}', 'Flagged': '{:,.0f}',
                                                  'High risk (>= 0.80)': '{:,.0f}', 'Share flagged': '{:.1%}',
                                                  'Average risk': '{:.2f}', 'Charges at risk': '${:,.0f}'}),
                                 use_container_width=True, hide_index=True)
                    st.download_button('Download this table (CSV)', td.to_csv(index=False).encode(),
                                       file_name=f'dec2026_flagged_by_{d_group_col}.csv', key='dl_dec_group')

            # -------- likely denial reasons
            if len(d_q):
                st.subheader('Likely denial reasons in the queue (predicted by the reason model)')
                rd = (d_q.groupby('reason_1').agg(flagged=('p', 'size'), at_risk=('CHARGES', 'sum')).reset_index()
                      .rename(columns={'reason_1': 'reason'}))
                rd['who_fixes'] = rd['reason'].map(WHO_FIXES).fillna('')
                bars2 = (alt.Chart(rd).mark_bar(color=BLUE, cornerRadiusEnd=4)
                         .encode(y=alt.Y('reason:N', sort='-x', title=None), x=alt.X('flagged:Q', title='Flagged lines'),
                                 tooltip=[alt.Tooltip('reason:N', title='Likely reason'),
                                          alt.Tooltip('who_fixes:N', title='Who fixes it'),
                                          alt.Tooltip('flagged:Q', format=',', title='Flagged lines'),
                                          alt.Tooltip('at_risk:Q', format='$,.0f', title='Charges at risk')])
                         .properties(height=max(200, 26 * len(rd))))
                labels2 = bars2.mark_text(align='left', dx=4, color=GREY).encode(text=alt.Text('at_risk:Q', format='$,.0f'))
                if show_chart:
                    st.altair_chart((bars2 + labels2).properties(padding={'left': 5, 'top': 5, 'bottom': 5, 'right': 70}).configure_axis(grid=False, labelLimit=320, labelOverlap=False), use_container_width=True)
                if show_table:
                    rt = rd.sort_values('flagged', ascending=False)
                    rt = pd.DataFrame({'Likely reason': rt['reason'], 'Who fixes it': rt['who_fixes'],
                                       'Flagged lines': rt['flagged'], 'Share of queue': rt['flagged'] / rt['flagged'].sum(),
                                       'Charges at risk': rt['at_risk']})
                    st.dataframe(rt.style.format({'Flagged lines': '{:,.0f}', 'Share of queue': '{:.1%}',
                                                  'Charges at risk': '${:,.0f}'}),
                                 use_container_width=True, hide_index=True)
                    st.download_button('Download this table (CSV)', rt.to_csv(index=False).encode(),
                                       file_name='dec2026_flagged_by_likely_reason.csv', key='dl_dec_reasons')

            # -------- the queue
            st.subheader('Review queue: highest risk first')
            if 'capitated' in d_in:
                n_cap = int((d_in['capitated'] == 'Capitated').sum())
                n_cap_f = int(((d_in['capitated'] == 'Capitated') & (d_in['p'] >= THRESHOLD)).sum())
                st.caption(f'**Capitated lines:** {n_cap:,} of the {len(d_in):,} scored lines are capitated (CAP_FFS = cap), '
                           f'{n_cap_f:,} of them flagged. Capitated lines usually score low: a capitation write-off (CO24) '
                           'is not a denial. The GOLD cap/FFS split is not fully reliable (some cap lines still get paid), so treat the column as a hint.')
            if 'bundling_action' in d_in:
                ba = d_in.loc[d_in['p'] >= THRESHOLD, 'bundling_action']
                ba = ba[ba != ''].str.split(':').str[0].value_counts()
                if len(ba):
                    st.caption('**Flagged bundling lines:** ' + ' · '.join(f'{k} {v:,}' for k, v in ba.items())
                               + '. "Not paid separately" lines cannot be fixed with a modifier. Keep them if they document the '
                               'service, expect no separate payment (unless the contract pays it: '
                               'see the Contract rule column) and do not rework the denial.')
            if d_q.empty:
                st.info('No lines are flagged with these filters.')
            else:
                d_q = d_q.sort_values('p', ascending=False)
                d_q['what_worked'] = what_worked(d_q)
                cols = {'CHARGE_ID': 'Charge ID', 'PERSON_NUMBER': 'Person number', 'ENCOUNTER_NUMBER': 'Encounter number',
                        **({'billing_status': 'Billing status'} if DEMO_VIEW else {}),
                        **({'worked': 'Worked status'} if WORKED_ON else {}),
                        'SUBMIT_DATE': 'Posted', 'p': 'Denial risk', 'risk_band': 'Risk band',
                        'CHARGES': 'Charge $', 'FACILITY_NAME': 'Facility', 'RENDERING_PROVIDER': 'Rendering provider',
                        'PRI_PAYER_SUBGROUPING': 'Payer', 'capitated': 'Capitated',
                        'specialty': 'Specialty', 'CPT_BASE_CODE_ONLY': 'Code',
                        'likely_reason': 'Likely denial reason (top 3)', 'who_fixes': 'Who fixes it',
                        'bundling_action': 'Bundling: what to do',
                        'what_worked': 'What worked before (past rebills)',
                        'reasons': 'Why it looks risky (model drivers)', 'ncci_note': 'CMS NCCI lookup',
                        'contract': 'Contract', 'contract_note': 'Contract rule', 'contract_file_by': 'Contract file-by'}
                show = d_q[[c for c in cols if c in d_q.columns]].rename(columns=cols)
                show['Posted'] = pd.to_datetime(show['Posted']).dt.date
                if 'Contract rule' in show:
                    show['Contract rule'] = show['Contract rule'].fillna('')
                    fb = pd.to_datetime(show['Contract file-by'], errors='coerce')
                    show['Contract file-by'] = fb.dt.date
                    show['Days left to file'] = (fb - TODAY).dt.days.astype('Int64')
                    st.caption(f"**Contract rule:** {int((show['Contract rule'] != '').sum()):,} of these lines have a "
                               'contract on file. Contracts are matched by payer, our group (CMG / OFMG) and primary care; '
                               'specialist lines are blank because we only have primary-care contracts. The rule is a '
                               'lookup for the reviewer, not a model input. **Days left to file** = contract timely filing '
                               'limit (counted from the date of service: 90 or 120 days, set by the contract) minus today.')
                if 'CMS NCCI lookup' in show:
                    show['CMS NCCI lookup'] = show['CMS NCCI lookup'].fillna('')
                    n_ncci = int((show['CMS NCCI lookup'] != '').sum())
                    st.caption(f'**CMS NCCI lookup:** {n_ncci:,} of these lines hit a Medicare bundling (PTP) or unit '
                               '(MUE) edit. It is shown for the reviewer; the risk score already uses it, weighted by '
                               'how strictly each payer applied these edits in the training data.')
                st.caption('**What worked before:** for past denials with the same likely reason, payer and code '
                           '(at least 10 rebills), the fixes billers made when they rebilled, and how '
                           'often the rebill was paid. From the NextGen claim history, 2025-2026 (35k rebills).')
                n_open = int((d_q['billed'] == 0).sum()) if 'billed' in d_q else len(d_q)
                st.caption(f"{len(d_q):,} flagged lines, {n_open:,} of them not billed yet: fix those before billing." if DEMO_VIEW
                           else f"{len(d_q):,} flagged lines, not billed yet: fix them before billing.")
                if WORKED_ON:
                    n_w = d_q['worked'].value_counts()
                    st.caption('**Worked status of the flagged lines:** ' + ' · '.join(f'{s} {int(n_w.get(s, 0)):,}' for s in worked_store.STATUSES))
                st.markdown(':orange[**Tick the box at the left of a row to see its claim story below the table.**]')
                # the key changes with the lines shown, so a tick never points at another line after a filter change
                picked_row = st.dataframe(show, use_container_width=True, hide_index=True, on_select='rerun', selection_mode='single-row',
                             key=f"queue_{pd.util.hash_pandas_object(d_q['CHARGE_ID'], index=False).sum()}",
                             column_config={'Denial risk': st.column_config.ProgressColumn(
                                                'Denial risk', format='%.2f', min_value=0.0, max_value=1.0),
                                            'Charge $': st.column_config.NumberColumn(format='$%.2f'),
                                            'Likely denial reason (top 3)': st.column_config.TextColumn(width='large'),
                                            'What worked before (past rebills)': st.column_config.TextColumn(width='large'),
                                            'Why it looks risky (model drivers)': st.column_config.TextColumn(width='large'),
                                            'CMS NCCI lookup': st.column_config.TextColumn(width='large'),
                                            'Contract rule': st.column_config.TextColumn(width='large')})
                rows_ = picked_row.selection.rows
                pos = 0
                kept = np.flatnonzero(d_q['CHARGE_ID'] == st.session_state.get('story_charge'))   # the line just saved
                if rows_ and rows_[0] < len(d_q):
                    pos = rows_[0]
                    if st.session_state.get('story_charge') != d_q['CHARGE_ID'].iloc[pos]:
                        st.session_state.pop('story_charge', None)
                elif len(kept):
                    pos = int(kept[0])
                    st.caption('Showing the line you just saved. Tick another row to go on.')
                else:
                    st.caption('No row ticked: showing the line with the highest risk.')
                if 'worked_msg' in st.session_state:
                    st.success(st.session_state.pop('worked_msg'))
                claim_story(d_q.iloc[pos])
                st.download_button('Download the review queue (CSV)', show.to_csv(index=False).encode(),
                                   file_name='dec2026_review_queue.csv', key='dl_dec_queue')
                if WORKED_ON and len(worked_log):
                    st.download_button('Download the worked log (CSV)', worked_log.to_csv(index=False).encode(),
                                       file_name='worked_log.csv', key='dl_worked_log')

            # -------- contract checks: every unbilled line of a payer with a contract on file, flagged or not
            if 'contract_file_by' in d_in.columns and d_in['contract_file_by'].notna().any():
                st.subheader('Contract checks: timely filing and contract rules (' + ('all selected lines' if DEMO_VIEW else 'all unbilled lines')
                             + ', flagged or not)')
                cq = d_in[d_in['contract_file_by'].notna()].copy()
                cq_all = cq                                    # contract count + rule table: every selected line
                if 'billed' in cq:                             # deadlines: billed lines no longer have a filing date to meet (demo view)
                    cq = cq[cq['billed'] == 0].copy()
                if DEMO_VIEW:
                    st.caption(f'The contract count and the rule table follow the sidebar filters ({len(cq_all):,} lines). The filing deadline '
                               f'figures count only the {len(cq):,} of them that are not billed yet: a billed line has no deadline left to meet.')
                cq['file_by'] = pd.to_datetime(cq['contract_file_by'], errors='coerce')
                cq['days_left'] = (cq['file_by'] - TODAY).dt.days
                late, soon = cq[cq['days_left'] < 0], cq[(cq['days_left'] >= 0) & (cq['days_left'] <= SOON_DAYS)]
                k2 = st.columns(4)
                k2[0].metric('Lines with a contract on file', f'{len(cq_all):,}')
                k2[1].metric('Past the filing limit', f'{len(late):,}', help='The contract filing limit (90 or 120 days, set by the contract) has passed: '
                             'the IPA will deny for timely filing unless an exception applies (e.g. a primary payer EOB).')
                k2[2].metric(f'Due within {SOON_DAYS} days', f'{len(soon):,}')
                k2[3].metric('Charges past or due soon', f"${pd.concat([late, soon])['CHARGES'].sum():,.0f}")
                bands = pd.cut(cq['days_left'], [-10**6, -1, SOON_DAYS, 30, 60, 10**6],
                               labels=['Past the limit', f'0-{SOON_DAYS} days', f'{SOON_DAYS + 1}-30 days', '31-60 days',
                                       'More than 60 days'])
                bt = (cq.assign(band=bands).groupby('band', observed=False)
                      .agg(lines=('CHARGES', 'size'), charges=('CHARGES', 'sum')).reset_index())
                rt2 = (cq_all.assign(rule=cq_all['contract_note'].fillna('').str.split(' · ').str[0]
                                 .str.extract(r'\(([A-Z]+-\w+)\)$')[0].fillna('-'),   # rule ID at the end of the note
                                 text=cq_all['contract_note'].fillna('').str.split(' · ').str[0],
                                 contract=cq_all['contract'] if 'contract' in cq_all else '')
                       .groupby(['contract', 'rule', 'text']).agg(lines=('CHARGES', 'size'), flagged=('flag', 'sum'),
                                                      charges=('CHARGES', 'sum'))
                       .reset_index().sort_values('lines', ascending=False))
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.caption('**Days left to file** (contract limit minus today' + (', not billed lines only)' if DEMO_VIEW else ')'))
                    st.dataframe(bt.rename(columns={'band': 'Days left', 'lines': 'Lines', 'charges': 'Charges'})
                                 .style.format({'Lines': '{:,.0f}', 'Charges': '${:,.0f}'}),
                                 use_container_width=True, hide_index=True)
                with c2:
                    st.caption('**Main contract rule per line** (first rule shown; a line can have up to 3)')
                    st.dataframe(rt2.rename(columns={'contract': 'Contract', 'rule': 'Rule', 'text': 'Contract rule', 'lines': 'Lines',
                                                     'flagged': 'Flagged', 'charges': 'Charges'})
                                 .style.format({'Lines': '{:,.0f}', 'Flagged': '{:,.0f}', 'Charges': '${:,.0f}'}),
                                 use_container_width=True, hide_index=True,
                                 column_config={'Contract rule': st.column_config.TextColumn(width='large')})
                st.caption('**File first:** lines past the limit or due soon, oldest date of service first.')
                urgent = pd.concat([late, soon]).sort_values('days_left')
                if urgent.empty:
                    st.info(f'No line is past the filing limit or due within {SOON_DAYS} days.')
                else:
                    ucols = {'CHARGE_ID': 'Charge ID', 'PERSON_NUMBER': 'Person number', 'ENCOUNTER_NUMBER': 'Encounter number',
                             'DATE_OF_SERVICE': 'Date of service', 'file_by': 'Contract file-by',
                             'days_left': 'Days left to file', 'CHARGES': 'Charge $', 'FACILITY_NAME': 'Facility',
                             'PRI_PAYER_SUBGROUPING': 'Payer', 'contract_lob': 'Line of business',
                             'capitated': 'Capitated', 'specialty': 'Specialty', 'CPT_BASE_CODE_ONLY': 'Code', 'p': 'Denial risk',
                             'contract': 'Contract', 'contract_note': 'Contract rule'}
                    ushow = urgent[[c for c in ucols if c in urgent.columns]].rename(columns=ucols)
                    for c in ('Date of service', 'Contract file-by'):
                        ushow[c] = pd.to_datetime(ushow[c]).dt.date
                    st.dataframe(ushow, use_container_width=True, hide_index=True,
                                 column_config={'Denial risk': st.column_config.ProgressColumn(
                                                    'Denial risk', format='%.2f', min_value=0.0, max_value=1.0),
                                                'Charge $': st.column_config.NumberColumn(format='$%.2f'),
                                                'Contract rule': st.column_config.TextColumn(width='large')})
                    st.download_button('Download the file-first list (CSV)', ushow.to_csv(index=False).encode(),
                                       file_name='contract_file_first.csv', key='dl_contract_urgent')

# ================================================================ TAB 1: work queue (prediction)
with tab_q:
    incoming = entity[entity['split'] == 'test']
    st.caption(f"**Pretend today is {TEST_START}.** The model learned from {TRAIN_LABEL} (tuned on "
               f"{VALID_LABEL}) and has never seen these lines. Below are the charge lines of "
               f"{TEST_LABEL}, scored before their outcome was known. "
               f'Lines with a denial risk of {THRESHOLD:.0%} or more are flagged for review.' + filters_note)
    if LEGACY_HISTORY:
        st.info(f'History from the first run (2025 charges). It switches to model {MODEL_TAGS[0]} after its retrain '
                f'(`DENIAL_TAG={MODEL_TAGS[0]} python claims_denials.py`), so both tabs then measure the model in the work queue.')
    if incoming.empty:
        st.warning('No incoming lines match the filters.')
    else:
        reveal = st.toggle('Reveal what actually happened', value=False,
                           help=f'Show the real outcome of each line (known now, not on {TEST_START})')
        queue = incoming[incoming['p'] >= THRESHOLD].copy()
        k = st.columns(5 if reveal else 4)
        k[0].metric('Incoming lines', f'{len(incoming):,}')
        k[1].metric('Flagged for review', f'{len(queue):,}')
        k[2].metric('Share flagged', f'{len(queue) / len(incoming):.1%}')
        k[3].metric('Charges at risk (flagged lines)', f"${queue['CHARGES'].sum():,.0f}")
        if reveal:
            prec = queue['is_denied'].mean() if len(queue) else float('nan')
            k[4].metric('Flags that were really denied', f'{prec:.1%}')

        # -------- where the risk is
        st.subheader(f'Where the risk is: flagged lines by {group_label.lower()}')
        g = (incoming.assign(grp=incoming[group_col].astype(str), at_risk=incoming['CHARGES'].where(incoming['flag'] == 1, 0),
                             flag_denied=incoming['flag'] * incoming['is_denied'],
                             high=(incoming['p'] >= HIGH).astype(int))
             .groupby('grp').agg(lines=('flag', 'size'), flagged=('flag', 'sum'), high=('high', 'sum'),
                                 at_risk=('at_risk', 'sum'), denied=('is_denied', 'sum'), flag_denied=('flag_denied', 'sum'))
             .reset_index())
        g = g[(g['lines'] >= min_lines) & (g['flagged'] > 0)]
        if g.empty:
            st.info('No group has flagged lines with these settings.')
        else:
            g['share_flagged'] = g['flagged'] / g['lines']
            top = g.sort_values('flagged', ascending=False).head(top_n)
            tips = [alt.Tooltip('grp:N', title=group_label), alt.Tooltip('lines:Q', format=',', title='Incoming lines'),
                    alt.Tooltip('flagged:Q', format=',', title='Flagged'),
                    alt.Tooltip('share_flagged:Q', format='.1%', title='Share flagged'),
                    alt.Tooltip('at_risk:Q', format='$,.0f', title='Charges at risk')]
            if reveal:
                tips.append(alt.Tooltip('denied:Q', format=',', title='Actually denied (all lines)'))
            bars = (alt.Chart(top).mark_bar(color=ORANGE, cornerRadiusEnd=4)
                    .encode(y=alt.Y('grp:N', sort='-x', title=None), x=alt.X('flagged:Q', title='Flagged lines'),
                            tooltip=tips)
                    .properties(height=max(250, 22 * len(top))))
            labels = bars.mark_text(align='left', dx=4, color=GREY).encode(text=alt.Text('at_risk:Q', format='$,.0f'))
            if show_chart:
                st.altair_chart((bars + labels).properties(padding={'left': 5, 'top': 5, 'bottom': 5, 'right': 70}).configure_axis(grid=False, labelLimit=320, labelOverlap=False), use_container_width=True)
                st.caption(f'Bars: flagged lines. Label: charges at risk. Hover for details. Showing {len(top)} of '
                           f'{len(g)} groups' + ('; the table below has all of them.' if show_table else '.'))
            tbl = g.sort_values('flagged', ascending=False)
            tbl = pd.DataFrame({group_label: tbl['grp'], 'Incoming lines': tbl['lines'], 'Flagged': tbl['flagged'],
                                'High risk (>= 0.80)': tbl['high'], 'Share flagged': tbl['share_flagged'],
                                'Charges at risk': tbl['at_risk']})
            tfmt = {'Incoming lines': '{:,.0f}', 'Flagged': '{:,.0f}', 'High risk (>= 0.80)': '{:,.0f}',
                    'Share flagged': '{:.1%}', 'Charges at risk': '${:,.0f}'}
            if reveal:
                src = g.sort_values('flagged', ascending=False)
                tbl['Flagged & denied'] = src['flag_denied'].values
                tbl['Precision'] = (src['flag_denied'] / src['flagged']).values
                tbl['Denied, not flagged'] = (src['denied'] - src['flag_denied']).values
                tfmt.update({'Flagged & denied': '{:,.0f}', 'Precision': '{:.1%}', 'Denied, not flagged': '{:,.0f}'})
            if show_table:
                st.dataframe(tbl.style.format(tfmt), use_container_width=True, hide_index=True)
                st.download_button('Download this table (CSV)', tbl.to_csv(index=False).encode(),
                                   file_name=f'flagged_by_{group_col}.csv', key='dl_flagged_group')

        # -------- what they are likely to be denied for (Stage 2)
        if HAS_STAGE2 and len(queue):
            st.subheader('Likely denial reasons in the queue (predicted by the reason model)')
            rq = (queue.assign(reason=queue['reason_1'].fillna('(not scored)'))
                  .groupby('reason').agg(flagged=('p', 'size'), at_risk=('CHARGES', 'sum')).reset_index())
            rq['who_fixes'] = rq['reason'].map(WHO_FIXES).fillna('')
            tips2 = [alt.Tooltip('reason:N', title='Likely reason'), alt.Tooltip('who_fixes:N', title='Who fixes it'),
                     alt.Tooltip('flagged:Q', format=',', title='Flagged lines'),
                     alt.Tooltip('at_risk:Q', format='$,.0f', title='Charges at risk')]
            if reveal:
                den_q = queue[queue['is_denied'] == 1]
                hit = (den_q.assign(reason=den_q['reason_1'])
                       .groupby('reason').apply(lambda x: (x['reason_1'] == x['actual_reason']).mean())
                       .rename('right_first').reset_index())
                rq = rq.merge(hit, on='reason', how='left')
                tips2.append(alt.Tooltip('right_first:Q', format='.0%', title='Right (denied lines, 1st guess)'))
            bars2 = (alt.Chart(rq).mark_bar(color=BLUE, cornerRadiusEnd=4)
                     .encode(y=alt.Y('reason:N', sort='-x', title=None), x=alt.X('flagged:Q', title='Flagged lines'),
                             tooltip=tips2)
                     .properties(height=max(200, 26 * len(rq))))
            labels2 = bars2.mark_text(align='left', dx=4, color=GREY).encode(text=alt.Text('at_risk:Q', format='$,.0f'))
            if show_chart:
                st.altair_chart((bars2 + labels2).properties(padding={'left': 5, 'top': 5, 'bottom': 5, 'right': 70}).configure_axis(grid=False, labelLimit=320, labelOverlap=False), use_container_width=True)
                st.caption('Bars: flagged lines by their most likely denial reason. Label: charges at risk. '
                           'Hover for the team that usually fixes it.')
            if show_table:
                rt = rq.sort_values('flagged', ascending=False)
                rt = pd.DataFrame({'Likely reason': rt['reason'], 'Who fixes it': rt['who_fixes'],
                                   'Flagged lines': rt['flagged'], 'Share of queue': rt['flagged'] / rt['flagged'].sum(),
                                   'Charges at risk': rt['at_risk'],
                                   **({'Right (denied lines, 1st guess)': rt['right_first']} if reveal else {})})
                st.dataframe(rt.style.format({'Flagged lines': '{:,.0f}', 'Share of queue': '{:.1%}',
                                              'Charges at risk': '${:,.0f}', 'Right (denied lines, 1st guess)': '{:.0%}'},
                                             na_rep='-'),
                             use_container_width=True, hide_index=True)
                st.download_button('Download this table (CSV)', rt.to_csv(index=False).encode(),
                                   file_name='flagged_by_likely_reason.csv', key='dl_reasons')
            if reveal:
                den_q = queue[(queue['is_denied'] == 1) & queue['reason_1'].notna()]   # reasons exist for lines >= 0.60
                if len(den_q):
                    first = (den_q['reason_1'] == den_q['actual_reason']).mean()
                    st.caption(f"Reality check (the {len(den_q):,} flagged lines that were denied and have a predicted reason): the first likely reason "
                               f"was right for {first:.0%}; the real reason was in the top 3 for {den_q['in_top3'].mean():.0%}.")

        # -------- the queue itself
        st.subheader('Review queue: highest risk first')
        if queue.empty:
            st.info('No lines are flagged with these filters.')
        else:
            queue = queue.sort_values('p', ascending=False)
            queue['Risk band'] = (queue['p'] >= HIGH).map({True: 'High', False: 'Medium'})
            queue['what_worked'] = what_worked(queue)
            cols = {'CHARGE_ID': 'Charge ID', 'SUBMIT_DATE': 'Posted', 'p': 'Denial risk', 'Risk band': 'Risk band',
                    'CHARGES': 'Charge $', 'FACILITY_NAME': 'Facility', 'RENDERING_PROVIDER': 'Rendering provider',
                    'PRI_PAYER_SUBGROUPING': 'Payer', 'CPT_BASE_CODE_ONLY': 'Code', 'likely_reason': 'Likely denial reason (top 3)',
                    'who_fixes': 'Who fixes it', 'what_worked': 'What worked before (past rebills)',
                    'reasons': 'Why it looks risky (model drivers)'}
            show = queue[[c for c in cols if c in queue.columns]].rename(columns=cols)
            show['Posted'] = pd.to_datetime(show['Posted']).dt.date
            if reveal:
                show['Actually denied?'] = queue['is_denied'].map({1: 'Yes', 0: 'No'}).values
                if HAS_STAGE2:
                    show['Actual reason'] = queue['actual_reason'].fillna('-').values
            n_high = int((queue['p'] >= HIGH).sum())
            n_blank = int(queue['reason_1'].isna().sum()) if HAS_STAGE2 else 0
            if n_blank:
                st.caption(f'{n_blank:,} of these lines have no likely reason or drivers yet: they were only calculated for lines at 60% or more.')
            st.caption(f"{len(queue):,} flagged lines: {n_high:,} high risk (≥ {HIGH:.0%}), "
                       f"{len(queue) - n_high:,} medium ({THRESHOLD:.0%}-{HIGH:.0%}). Showing the top 500; download for all. "
                       "**Likely denial reason**: predicted by the reason model (11 root causes, learned from past denials), top 3 with "
                       "probabilities. **Why it looks risky**: the line details that raised the risk score most (SHAP). "
                       "**What worked before**: fixes made on past rebills of the same likely reason, payer and code "
                       "(at least 10 rebills) and how often they got paid (NextGen claim history; includes these test months).")
            st.dataframe(show.head(500), use_container_width=True, hide_index=True,
                         column_config={'Denial risk': st.column_config.ProgressColumn(
                                            'Denial risk', format='%.2f', min_value=0.0, max_value=1.0),
                                        'Charge $': st.column_config.NumberColumn(format='$%.2f'),
                                        'Likely denial reason (top 3)': st.column_config.TextColumn(width='large'),
                                        'What worked before (past rebills)': st.column_config.TextColumn(width='large'),
                                        'Why it looks risky (model drivers)': st.column_config.TextColumn(width='large')})
            st.download_button('Download the review queue (CSV)', show.to_csv(index=False).encode(),
                               file_name='review_queue.csv')
            if reveal:
                missed = incoming[(incoming['flag'] == 0) & (incoming['is_denied'] == 1)]
                st.caption(f"Reality check: of the {len(queue):,} flagged lines, {int(queue['is_denied'].sum()):,} were denied. "
                           f"{len(missed):,} other lines were denied without being flagged "
                           f"(${missed['CHARGES'].sum():,.0f}); the {THRESHOLD:.2f} threshold trades some missed denials for fewer false flags.")

# ================================================================ TAB 2: model performance (history)
with tab_h:
    # plain words for leaders: always the test months, whatever the period filter says (2026-12-24)
    tw = entity[entity['split'] == 'test']
    hit = tw[(tw['flag'] == 1) & (tw['is_denied'] == 1)]
    if len(hit):
        n_f, n_d = int(tw['flag'].sum()), int(tw['is_denied'].sum())
        st.info(f'**In plain words** ({TEST_LABEL}, months the model had not seen)  \n'
                f'The model would have flagged **{n_f:,} charge lines** before billing. **{len(hit) / n_f:.0%} of them were really denied**: '
                f'**\\${hit["CHARGES"].sum():,.0f}** in denied charges that we could have worked on earlier.  \n'
                f'That is {len(hit) / n_d:.0%} of all denied lines. The model flags only the riskiest lines, so the team is not flooded.')
    view = entity[entity['split'].isin(part)]
    st.caption(f'How good the risk model is: lines from months it was not trained on ({PERIOD_LABELS["valid"]}, '
               f'{PERIOD_LABELS["test"]}), with their real outcomes. Flag threshold {THRESHOLD:.2f}.' + filters_note)
    if view.empty:
        st.warning('No lines match the filters.')
    else:
        k = summarise(view)
        c = st.columns(6)
        c[0].metric('Lines', f"{int(k['lines']):,}")
        c[1].metric('Denied', f"{int(k['denied']):,}")
        c[2].metric('Denial rate', f"{k['denial_rate']:.1%}")
        c[3].metric('Flagged by the model', f"{int(k['flagged']):,}")
        c[4].metric('Precision', f"{k['precision']:.1%}", help='Of the flagged lines, the share that was really denied')
        c[5].metric('Recall', f"{k['recall']:.1%}", help='Of the denied lines, the share the model flagged')

        # -------- breakdown by the chosen grouping
        st.subheader(f'Denials by {group_label.lower()}')
        by = view.groupby(view[group_col].astype(str)).apply(summarise).reset_index().rename(columns={group_col: 'group'})
        by = by[by['lines'] >= min_lines]
        if by.empty:
            st.info(f'No {group_label.lower()} has at least {min_lines} lines. Lower the minimum in the sidebar.')
        else:
            order_col = 'denied' if sort_by == 'Denied lines' else 'denial_rate'
            by = by.sort_values(order_col, ascending=False)
            top = by.head(top_n)
            x_field, x_title = ('denied:Q', 'Denied lines') if order_col == 'denied' else ('denial_rate:Q', 'Denial rate')
            bars = (alt.Chart(top)
                    .mark_bar(color=BLUE, cornerRadiusEnd=4)
                    .encode(y=alt.Y('group:N', sort='-x', title=None),
                            x=alt.X(x_field, title=x_title,
                                    axis=alt.Axis(format='.0%') if order_col == 'denial_rate' else alt.Axis()),
                            tooltip=[alt.Tooltip('group:N', title=group_label), alt.Tooltip('lines:Q', format=','),
                                     alt.Tooltip('denied:Q', format=','),
                                     alt.Tooltip('denial_rate:Q', format='.1%', title='Denial rate'),
                                     alt.Tooltip('flagged:Q', format=','), alt.Tooltip('precision:Q', format='.1%'),
                                     alt.Tooltip('recall:Q', format='.1%'),
                                     alt.Tooltip('denied_charges:Q', format='$,.0f')])
                    .properties(height=max(250, 22 * len(top))))
            label_field = 'denial_rate:Q' if order_col == 'denied' else 'denied:Q'
            label_fmt = '.0%' if order_col == 'denied' else ','
            labels = bars.mark_text(align='left', dx=4, color=GREY).encode(text=alt.Text(label_field, format=label_fmt))
            if show_chart:
                st.altair_chart((bars + labels).properties(padding={'left': 5, 'top': 5, 'bottom': 5, 'right': 70}).configure_axis(grid=False, labelLimit=320, labelOverlap=False), use_container_width=True)
                st.caption(f"Bars: {x_title.lower()}. Label: {'denial rate' if order_col == 'denied' else 'denied lines'}. "
                           f"Hover a bar for flags, precision, recall and denied charges. "
                           f"Showing {len(top)} of {len(by)} groups.")
            if show_table:
                st.dataframe(by.rename(columns={'group': group_label, **NICE}).style.format(NICE_FMT),
                             use_container_width=True, hide_index=True)
                st.download_button('Download this table (CSV)', by.rename(columns={'group': group_label, **NICE}).to_csv(index=False).encode(),
                                   file_name=f'denials_by_{group_col}.csv', key='dl_history_group')

        # -------- denials by month
        st.subheader('Denials by month: actual vs flagged')
        by_month = view.groupby('month').apply(summarise).reset_index()
        long = by_month.melt(id_vars='month', value_vars=['denied', 'flagged'], var_name='series', value_name='lines_count')
        long['series'] = long['series'].map({'denied': 'Actually denied', 'flagged': 'Flagged by the model'})
        lines = (alt.Chart(long)
                 .mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2)
                 .encode(x=alt.X('month:N', title='Posting month'),
                         y=alt.Y('lines_count:Q', title='Lines'),
                         color=alt.Color('series:N', title=None,
                                         scale=alt.Scale(domain=['Actually denied', 'Flagged by the model'],
                                                         range=[BLUE, ORANGE]),
                                         legend=alt.Legend(orient='top')),
                         tooltip=[alt.Tooltip('month:N'), alt.Tooltip('series:N', title=' '),
                                  alt.Tooltip('lines_count:Q', format=',', title='Lines')])
                 .properties(height=320))
        if show_chart:
            st.altair_chart(lines.configure_axis(gridColor='#eeeeee'), use_container_width=True)
        if show_table:
            st.dataframe(by_month.rename(columns={'month': 'Posting month', **NICE}).style.format(NICE_FMT),
                         use_container_width=True, hide_index=True)
