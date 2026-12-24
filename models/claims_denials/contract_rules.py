"""Payer / IPA contract rules as an exact lookup (2026-12-18, user: show the contract rules in the dashboard).

The rules live in contracts/*_rules.csv (one row per rule; the `note` column is the text shown in the dashboard).
For each charge line this module finds the contract of its payer + our group (CMG / OFMG) + primary care (2026-12-24;
before, the payer alone, which put the CMG primary-care contracts on OFMG and specialist lines), the line of business (from the insurance plan
name), and the rules for its code in effect on the date of service, then returns:
  contract_name     which contract applies, e.g. UMG_CMG_PCP (empty = no contract on file for this group / specialty)
  contract_lob      line of business used for the lookup (Commercial / Senior / Medi-Cal)
  contract_note     the contract rules for this line, in plain words (empty = no contract or no rule)
  contract_file_by  last day the IPA must receive the claim (date of service + timely filing days)
No LLM, no data leaves the laptop. Add a contract by adding its CSV (same columns) and a CONTRACTS entry."""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULE_FILES = sorted(glob.glob(os.path.join(HERE, 'contracts', '*_rules.csv')))
# (payer PRI_PAYER_SUBGROUPING, our group PROVIDER_GROUP) -> contract = the `ipa` value in its rules CSV. All are
# PRIMARY CARE contracts, so they apply only to primary-care providers (is_pcp). Anything else has no contract on file.
CONTRACTS = {('POMONA VALLEY MEDICAL GROUP', 'CMG'): 'PVMG', ('UPLAND MEDICAL GROUP', 'CMG'): 'UMG',
             ('UPLAND MEDICAL GROUP', 'OFMG'): 'OFMG_UMG', ('CAREMORE', 'OFMG'): 'OFMG_CAREMORE',
             ('IEHP', 'OFMG'): 'OFMG_IEHP',
             ('IEHP', 'CMG'): 'CMG_IEHP'}     # CMG_IEHP: copy on file ended 2021-04-30; IEHP payments in 2025-26 still follow its terms
CONTRACT_NAME = {'PVMG': 'PVMG_CMG_PCP', 'UMG': 'UMG_CMG_PCP', 'OFMG_UMG': 'UMG_OFMG_PCP',
                 'OFMG_CAREMORE': 'CAREMORE_OFMG_PCP', 'CMG_IEHP': 'IEHP_CMG_PCP',
                 'OFMG_IEHP': 'IEHP_OFMG_PCP'}   # shown in the dashboard
SENIOR_ONLY = {'OFMG_CAREMORE'}     # Medicare Advantage only, although NextGen plan names say 'Comm' (Caremore Bluecross Comm)
CONTRACT_PAYERS = sorted({p for p, _ in CONTRACTS})
PCP_RE = r'^\s*(?:FAMILY PRACTICE|INTERNAL MEDICINE|GENERAL PRACTICE|PEDIATRIC)'   # start of PROVIDER_SUBGROUP
# each IPA uses only its own rules file (2026-12-23: UMG now has contracts/upland_cmg_pcp_rules.csv from its own
# PDF; before, UMG borrowed the PVMG code rules, which wrongly paid the UMG tray / EKG)
# note when no code rule matches: (rule id, text) by IPA and line of business
FALLBACK = {('PVMG', 'Commercial'): ('R-010', 'Capitated (not on Exhibit B): encounter only, no separate payment expected'),
            ('PVMG', 'Senior'): ('R-010', 'Capitated (not on Exhibit B): encounter only, no separate payment expected'),
            ('PVMG', 'Medi-Cal'): ('R-005', 'Medi-Cal: fee-for-service at 100% of the Medi-Cal schedule'),
            ('UMG', 'Commercial'): ('U-010', 'Capitated (not on the UMG Exhibit B): encounter only, no separate payment expected'),
            ('UMG', 'Senior'): ('U-010', 'Capitated (not on the UMG Exhibit B): encounter only, no separate payment expected'),
            ('OFMG_UMG', 'Commercial'): ('OU-010', 'Capitated (not on the OFMG-UMG fee-for-service list): encounter only, no separate payment expected'),
            ('OFMG_UMG', 'Senior'): ('OU-010', 'Capitated (not on the OFMG-UMG fee-for-service list): encounter only, no separate payment expected'),
            ('OFMG_UMG', 'Medi-Cal'): ('OU-030', 'Medi-Cal: fee-for-service at 120% of the Medi-Cal schedule (professional services)')}
FALLBACK[('OFMG_CAREMORE', 'Senior')] = ('CM-010', 'Capitated primary care (not on the CareMore fee-for-service list): encounter only, no separate payment expected')
for _lob in ('Medi-Cal', 'Senior'):
    FALLBACK[('CMG_IEHP', _lob)] = ('IE-010', 'Primary care services are capitated: no separate payment expected. A service outside the IEHP primary care list '
                                    'needs prior authorization. Contract copy ended 4/2021: confirm')
    FALLBACK[('OFMG_IEHP', _lob)] = ('IO-010', 'Primary care visits and listed services are capitated: no separate payment expected. A service not on the '
                                     'IEHP capitated list is paid separately (check authorization)')
FALLBACK[('OFMG_IEHP', 'Commercial')] = ('IO-030', 'Covered California: paid fee-for-service, not capitated. Contract rate is 80% of Medicare; IEHP has been paying about 95%')
NO_MEDI_CAL = {'UMG': 'U-004'}      # IPA with no Medi-Cal members: rule shown first on a Medi-Cal line
TRAY_BLOCKERS = {'20526', '20550', '20551', '20552', '20553'}
TRAY_RULES = {'R-026': '54160 ($130)', 'R-027': '54160 ($130)', 'OU-032': '54150 / 54160'}   # tray rule -> code that already includes the tray
PRIORITY = {'code_condition': 0, 'authorization': 1, 'eligibility': 2, 'capitation_exclusion': 3,
            'capitation_inclusion': 4, 'fee_rate': 5, 'claim_submission': 6, 'vaccine_rate': 7}
CODE_RE = re.compile(r'^[A-Z]?\d{4,5}[A-Z]?$')
RANGE_RE = re.compile(r'^([A-Z]?)(\d{4,5})\s*-\s*([A-Z]?)(\d{4,5})$')


def contract_key(d):
    """Contract of each line, or NaN: payer + our group, primary-care providers only. PROVIDER_GROUP is the NextGen
    location subgrouping; PROVIDER_SUBGROUP is the rendering provider's subgrouping, e.g. 'FAMILY PRACTICE - OFMG'."""
    pcp = d['PROVIDER_SUBGROUP'].astype(str).str.upper().str.contains(PCP_RE, regex=True)
    key = [CONTRACTS.get(k) for k in zip(d['PRI_PAYER_SUBGROUPING'], d['PROVIDER_GROUP'].astype(str).str.strip())]
    return pd.Series(key, index=d.index, dtype=object).where(pcp)


def lob_of(plan, fee_class):
    """Line of business from the insurance plan name (e.g. 'PVMG Scan Health Sr', 'PVMG Lacare Mcal')."""
    p = str(plan).upper()
    if str(fee_class).upper() == 'MCAL' or re.search(r'\bMCAL\b|MEDI-?CAL', p):
        return 'Medi-Cal'
    if re.search(r'\bSR\b|SENIOR|MEDICARE', p):
        return 'Senior'
    return 'Commercial'


def _lob_match(rule_lob, lob):
    s = str(rule_lob)
    return ('All' in s or (lob == 'Senior' and ('Senior' in s or 'Medicare' in s))
            or (lob == 'Commercial' and ('Commercial' in s or 'POS' in s)) or (lob == 'Medi-Cal' and 'Medi-Cal' in s))


def _parse_codes(text, vaccines):
    """'11600-11646, 20550' -> codes; 'J-codes' / '70000 series' -> prefixes; '... vaccine codes ...' -> vaccine codes."""
    codes, prefixes = set(), set()
    for t in re.split(r'[,;]', str(text) if isinstance(text, str) else ''):
        t = t.strip()
        if 'vaccine codes' in t:
            codes |= vaccines
        elif t.upper().startswith('J-CODE') or t.upper() == 'J CODES':
            prefixes.add('J')
        elif re.match(r'^70000 series', t, re.I):
            prefixes.add('7')
        elif RANGE_RE.match(t):
            a, lo, b, hi = RANGE_RE.match(t).groups()
            if a == b and len(lo) == len(hi):
                codes |= {f'{a}{i:0{len(lo)}d}' for i in range(int(lo), int(hi) + 1)}
        elif CODE_RE.match(t):
            codes.add(t)
    return codes, prefixes


def load_rules(files=RULE_FILES):
    if not files:
        return pd.DataFrame()
    r = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    r = r[r['status'].isin(['current', 'check'])].copy()
    r['effective_from'] = pd.to_datetime(r['effective_from'], errors='coerce')
    vaccines = set(r.loc[r['category'] == 'vaccine_rate', 'codes'].dropna())
    parsed = [_parse_codes(c, vaccines) for c in r['codes']]
    r['code_set'] = [p[0] for p in parsed]
    r['prefixes'] = [p[1] for p in parsed]
    r['priority'] = r['category'].map(PRIORITY).fillna(9)
    return r


def _tf_days(rules, ipa):
    tf = rules[(rules['category'] == 'timely_filing') & (rules['status'] == 'current')
               & rules['ipa'].str.contains(rf'\b{ipa}\b', regex=True)]
    m = tf['rate'].str.extract(r'(\d+)\s*days')[0].dropna()
    return int(m.iloc[0]) if len(m) else None


def contract_columns(d, rules=None, max_notes=3):
    """d: charge lines with PRI_PAYER_SUBGROUPING, PROVIDER_GROUP, PROVIDER_SUBGROUP, PRIMARY_INSURANCE_NAME, FEE_SCHEDULE_CLASSIFICATION,
    CPT_BASE_CODE_ONLY, DATE_OF_SERVICE and PERSON_NUMBER / ENCOUNTER_NUMBER (other lines of the same person and
    day are used for the tray rule, so pass the context lines too). Returns a frame on d's index."""
    rules = load_rules() if rules is None else rules
    out = pd.DataFrame({'contract_name': '', 'contract_lob': '', 'contract_note': '', 'contract_file_by': pd.NaT}, index=d.index)
    ipa = contract_key(d)
    has = ipa.notna()
    if rules.empty or not has.any():
        return out
    sub = d[has]
    dos = pd.to_datetime(sub['DATE_OF_SERVICE'], errors='coerce')
    lob = pd.Series([lob_of(p, f) for p, f in zip(sub['PRIMARY_INSURANCE_NAME'], sub.get('FEE_SCHEDULE_CLASSIFICATION',
                                                                                      pd.Series('', index=sub.index)))],
                    index=sub.index)
    lob[ipa[has].isin(SENIOR_ONLY)] = 'Senior'
    # IEHP: the dual plan 'IEHP Medi Medi-Cal Mediconnect' is paid as Medicare; Covered California is
    # Commercial here (fee-for-service for OFMG, no rate in the CMG contract)
    iehp, plan = ipa[has].isin(['CMG_IEHP', 'OFMG_IEHP']), sub['PRIMARY_INSURANCE_NAME'].astype(str).str.upper()
    lob[iehp & plan.str.contains('MEDICONNECT|MEDICARE|DUAL', regex=True)] = 'Senior'
    lob[iehp & plan.str.contains('COVERED CALIFORNIA', regex=False)] = 'Commercial'
    out.loc[sub.index, 'contract_lob'] = lob
    out.loc[sub.index, 'contract_name'] = ipa[has].map(CONTRACT_NAME)
    # codes billed for the same person on the same day (all of d, so context lines count)
    person = d['PERSON_NUMBER'].astype(str).where(d['PERSON_NUMBER'].notna(), 'ENC_' + d['ENCOUNTER_NUMBER'].astype(str))
    key = person + '|' + pd.to_datetime(d['DATE_OF_SERVICE'], errors='coerce').dt.strftime('%Y-%m-%d')
    day_codes = d['CPT_BASE_CODE_ONLY'].astype(str).groupby(key).agg(set)

    for i, ip in ipa[has].items():
        code, ln, day = str(d.at[i, 'CPT_BASE_CODE_ONLY']), lob[i], dos[i]
        days = _tf_days(rules, ip)
        if days and pd.notna(day):
            out.at[i, 'contract_file_by'] = day + pd.Timedelta(days=days)
        others = day_codes.get(key[i], set()) - {code}
        cand = rules[rules['ipa'].str.contains(rf'\b{ip}\b', regex=True) & rules['note'].notna()]
        cand = cand[np.array([_lob_match(x, ln) for x in cand['lob']], dtype=bool)]
        cand = cand[np.array([code in cs or any(code.startswith(p) for p in px)
                              for cs, px in zip(cand['code_set'], cand['prefixes'])], dtype=bool)]
        if pd.notna(day):
            cand = cand[cand['effective_from'].isna() | (cand['effective_from'] <= day)]
        notes = []
        no_mcal = NO_MEDI_CAL.get(ip)
        if no_mcal and ln == 'Medi-Cal':
            r0 = rules[rules['rule_id'] == no_mcal]
            if len(r0):
                notes.append((0, f"{r0['note'].iloc[0]} ({no_mcal})"))
        for _, r in cand[cand['rule_id'] != no_mcal].sort_values('priority').iterrows():
            text = r['note']
            if r['rule_id'] in TRAY_RULES:          # surgical tray: look at the other codes of that day
                block = sorted(others & TRAY_BLOCKERS)
                if block:
                    text = (f"Tray not payable: billed with {', '.join(block)} the same day. Expect $0 for the tray; keep it if it "
                            "documents the service, but do not rework the denial")
                elif '54160' in others or ('54150' in others and r['rule_id'] == 'OU-032'):
                    text = f"Tray is included in {TRAY_RULES[r['rule_id']]} billed the same day. Expect $0 for the tray; do not rework the denial"
            notes.append((r['priority'], f"{text} ({r['rule_id']})"))
        if not notes and (ip, ln) in FALLBACK:
            rid, txt = FALLBACK[(ip, ln)]
            notes.append((4, f'{txt} ({rid})'))
        seen, keep = set(), []
        for _, t in sorted(notes, key=lambda x: x[0]):
            if t not in seen:
                seen.add(t)
                keep.append(t)
        out.at[i, 'contract_note'] = ' · '.join(keep[:max_notes])
    return out
