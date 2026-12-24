"""Payer / IPA contract rules as an exact lookup (2026-12-18, user: show the contract rules in the dashboard).

The rules live in contracts/*_rules.csv (one row per rule; the `note` column is the text shown in the dashboard).
For each charge line this module finds the contract of its payer, the line of business (from the insurance plan
name), and the rules for its code in effect on the date of service, then returns:
  contract_lob      line of business used for the lookup (Commercial / Senior / Medi-Cal)
  contract_note     the contract rules for this line, in plain words (empty = no contract or no rule)
  contract_file_by  last day the IPA must receive the claim (date of service + timely filing days)
No LLM, no data leaves the laptop. Add another payer by adding its CSV (same columns) and a PAYER_TO_IPA entry."""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULE_FILES = sorted(glob.glob(os.path.join(HERE, 'contracts', '*_rules.csv')))
PAYER_TO_IPA = {'POMONA VALLEY MEDICAL GROUP': 'PVMG', 'UPLAND MEDICAL GROUP': 'UMG'}
CONTRACT_NAME = {'PVMG': 'PVMG_CMG_PCP', 'UMG': 'UMG_CMG_PCP'}   # shown in the dashboard: which contract a note is from
# each IPA uses only its own rules file (2026-12-23: UMG now has contracts/upland_cmg_pcp_rules.csv from its own
# PDF; before, UMG borrowed the PVMG code rules, which wrongly paid the UMG tray / EKG)
# note when no code rule matches: (rule id, text) by IPA and line of business
FALLBACK = {('PVMG', 'Commercial'): ('R-010', 'Capitated (not on Exhibit B): encounter only, no separate payment expected'),
            ('PVMG', 'Senior'): ('R-010', 'Capitated (not on Exhibit B): encounter only, no separate payment expected'),
            ('PVMG', 'Medi-Cal'): ('R-005', 'Medi-Cal: fee-for-service at 100% of the Medi-Cal schedule'),
            ('UMG', 'Commercial'): ('U-010', 'Capitated (not on the UMG Exhibit B): encounter only, no separate payment expected'),
            ('UMG', 'Senior'): ('U-010', 'Capitated (not on the UMG Exhibit B): encounter only, no separate payment expected')}
NO_MEDI_CAL = {'UMG': 'U-004'}      # IPA with no Medi-Cal members: rule shown first on a Medi-Cal line
TRAY_BLOCKERS = {'20526', '20550', '20551', '20552', '20553'}
PRIORITY = {'code_condition': 0, 'authorization': 1, 'eligibility': 2, 'capitation_exclusion': 3,
            'capitation_inclusion': 4, 'fee_rate': 5, 'claim_submission': 6, 'vaccine_rate': 7}
CODE_RE = re.compile(r'^[A-Z]?\d{4,5}[A-Z]?$')
RANGE_RE = re.compile(r'^([A-Z]?)(\d{4,5})\s*-\s*([A-Z]?)(\d{4,5})$')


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
    """d: charge lines with PRI_PAYER_SUBGROUPING, PRIMARY_INSURANCE_NAME, FEE_SCHEDULE_CLASSIFICATION,
    CPT_BASE_CODE_ONLY, DATE_OF_SERVICE and PERSON_NUMBER / ENCOUNTER_NUMBER (other lines of the same person and
    day are used for the tray rule, so pass the context lines too). Returns a frame on d's index."""
    rules = load_rules() if rules is None else rules
    out = pd.DataFrame({'contract_lob': '', 'contract_note': '', 'contract_file_by': pd.NaT}, index=d.index)
    ipa = d['PRI_PAYER_SUBGROUPING'].map(PAYER_TO_IPA)
    has = ipa.notna()
    if rules.empty or not has.any():
        return out
    sub = d[has]
    dos = pd.to_datetime(sub['DATE_OF_SERVICE'], errors='coerce')
    lob = pd.Series([lob_of(p, f) for p, f in zip(sub['PRIMARY_INSURANCE_NAME'], sub.get('FEE_SCHEDULE_CLASSIFICATION',
                                                                                      pd.Series('', index=sub.index)))],
                    index=sub.index)
    out.loc[sub.index, 'contract_lob'] = lob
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
        cand = cand[[_lob_match(x, ln) for x in cand['lob']]]
        cand = cand[[code in cs or any(code.startswith(p) for p in px) for cs, px in zip(cand['code_set'], cand['prefixes'])]]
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
            if r['rule_id'] in ('R-026', 'R-027'):          # surgical tray: look at the other codes of that day
                block = sorted(others & TRAY_BLOCKERS)
                if block:
                    text = (f"Tray not payable: billed with {', '.join(block)} the same day. Expect $0 for the tray; keep it if it "
                            "documents the service, but do not rework the denial")
                elif '54160' in others:
                    text = 'Tray is included in 54160 ($130) billed the same day. Expect $0 for the tray; do not rework the denial'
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
