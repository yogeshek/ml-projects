# =====================================================================================================================
# claims_denials.py: the TRAINING SCRIPT for the charge-line denial model (read this box first)
# =====================================================================================================================
# One long script, run top to bottom. Every STEP below starts with a box: What it does / Why / Out (what it produces).
#
#   Part 1  data       STEP 1   scope filters: which charge lines are in
#                      STEP 2   the target is_denied: what counts as a denial
#                      STEP 3   time split: train / validation / test
#   Part 2  look       STEP 4-6 explore the data (charts in figures/<tag>/), training part only. CHANGES NOTHING
#   Part 3  features   STEP 7   cleaning    STEP 8  missing values / caps    STEP 9  new features    STEP 10  encoding
#   Part 4  Stage 1    STEP 11-12 baselines and tuning (switched off: saved results are reused)
#           "denied?"  STEP 13  THE MODEL: CatBoost + random forest average
#                      STEP 14  threshold and errors (validation)   STEP 15  one-time test check   15b  SHAP drivers
#   Part 5  Stage 2    STEP 16  root-cause classes + the reason model    STEP 17a  top-3 reasons for flagged lines
#           "why?"
#   Part 6  scoring    STEP 18  optional: score a new extract. For DAILY scoring use score_new_charges.py instead
#
# WHICH RUN (environment variable, set before running). Each run writes to its own artifacts/<tag>/, figures/<tag>/:
#   CLEANUP 2026-12-12: v1 and v2 models, figures and data/charges_2025.csv were deleted (v4_ncci replaces them; v3_posting
#   kept as a fallback). Their RUNS entries stay as a record; re-running v1 needs a new extract (input_data_train.sql with
#   CHARGE_YEAR = '2025' only; input_data.sql was deleted 2026-12-12).
#   (no tag)               v1  2025 data, scored at billing                 data/charges_2025.csv
#   DENIAL_TAG=v2_2026nov  v2  posted Jan 2025 - Nov 2026, scored at billing data/charges_2025jan_2026Nov.csv
#   DENIAL_TAG=v3_posting  v3  same data, scored at POSTING (no billed date, no claim ID)   <- the current plan
# OTHER SWITCHES:
#   DENIAL_SCORE=charges_2026Dec.csv   also score that file at the end (STEP 18)
#   DENIAL_REFIT=1                     STEP 18 refits on all labelled months first (slow)
#   RUN_STAGE2=0                       stop after Stage 1
#
# SAVES: models and line-level predictions in artifacts/<tag>/ (git-ignored: patient data); charts and summary tables
#        in figures/<tag>/. Saved models are LOADED on the next run instead of retrained (Steps 13 and 16).
# TIME:  v2 / v3 about 3-4 hours when nothing is saved yet (Stage 1 ~2 h, Stage 2 ~1 h, the rest ~45 min).
# RELATED FILES: denial_pipeline.py (same data prep, used for scoring) . score_new_charges.py (daily scoring, ~2 min)
#   . extract_data.py + input_data_*.sql (Snowflake extracts) . app.py (dashboard) . docs/project_steps.md (every decision)
# RULE: columns starting LBL_ are outcomes (denial, payment). They build the target and the checks, NEVER model inputs.
# =====================================================================================================================
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Which run (decision 2026-12-10, Step 18): the original 2025 model, or v2 trained on charges posted Jan 2025 - Nov 2026.
#   DENIAL_TAG=v2_2026nov DENIAL_SCORE=charges_2026Dec.csv python claims_denials.py
#   v3_posting: scored at posting (2026-12-10). v4_ncci: v3 + CMS NCCI inputs (2026-12-11):
#   DENIAL_TAG=v4_ncci MPLBACKEND=Agg python claims_denials.py   (~2.5 h; needs the NCCI files in data/reference/)
# Each tag writes to its own artifacts/<tag>/ and figures/<tag>/ folders, so runs never overwrite each other.
RUN_TAG = os.environ.get('DENIAL_TAG', '')
RUNS = {
    '':           {'data': 'charges_2025.csv', 'window': ('2025-01-01', '2026-02-01'),
                   'train_end': '2025-08', 'valid_end': '2025-10'},   # train Jan-Aug 2025 | valid Sep-Oct | test Nov-Jan
    'v2_2026nov': {'data': 'charges_2025jan_2026Nov.csv', 'window': ('2025-01-01', '2027-01-01'),
                   'train_end': '2026-06', 'valid_end': '2026-08'},   # train Jan 2025-Jun 2026 | valid Jul-Aug | test Sep-
    # v3 (decision 2026-12-10): scored at POSTING, before billing. Nothing created at billing is used: SUBMIT_DATE =
    # posting date (timing features and the split by posting month), claim context by encounter (lines posted on or
    # before). The billed date is only used to check outcomes. See denial_pipeline.submit_date / claim_context.
    'v3_posting': {'data': 'charges_2025jan_2026Nov.csv', 'window': ('2025-01-01', '2027-01-01'),
                   'train_end': '2026-06', 'valid_end': '2026-08', 'anchor': 'posting'},
    # v4 (decision 2026-12-11, Step 19): v3 + CMS NCCI bundling (PTP) and unit-limit (MUE) inputs, built from the
    # Medicare files in data/reference/ (denial_pipeline.ncci_features). Same data, split and settings as v3.
    'v4_ncci':    {'data': 'charges_2025jan_2026Nov.csv', 'window': ('2025-01-01', '2027-01-01'),
                   'train_end': '2026-06', 'valid_end': '2026-08', 'anchor': 'posting', 'ncci': True},
}
RUN = RUNS[RUN_TAG]
ANCHOR = RUN.get('anchor', 'billing')
NCCI = RUN.get('ncci', False)                         # v4: add the CMS NCCI inputs in Step 9
import denial_pipeline as dp                          # shared with score_new_charges.py (v3 claim context, dates)
if NCCI:
    dp.ncci_files()                                   # stop now (not after Step 8) if the reference files are missing
SCORE_FILE = os.environ.get('DENIAL_SCORE', '')       # new charges to score in Step 18 (empty = skip Step 18)
print(f"run '{RUN_TAG or 'original'}': data/{RUN['data']}" + (f" | score data/{SCORE_FILE}" if SCORE_FILE else ''))
df = pd.read_csv(os.path.join(HERE, 'data', RUN['data']), low_memory=False)
# ---------------------------------------------------------------------------------------------------------------------
# STEP 0-1 EXPLORATION (kept for the record)
#   The early checks behind the Step 1 decisions: grouping by visit (encounter), blank billed dates, missing DX1,
#   non-procedure codes, $0 lines. Most lines are commented-out prints. Only one line changes the data here: it drops
#   non-procedure codes and lines with no DX1 (STEP 1 below applies the same rule again, so the result is the same).
# ---------------------------------------------------------------------------------------------------------------------

pd.set_option('display.max_columns', None)
print(df.shape)

train_df = df.copy()

COLUMNS = train_df.columns.tolist()
# print(COLUMNS)


train_df['month'] = pd.to_datetime(train_df['FIRST_BILLED_DATE'],  errors='coerce').dt.to_period('M')

#one row per claim, so we need to aggregate the data by claim_id and month

claims = (train_df.groupby(['ENCOUNTER_NUMBER']).agg(month=('month', 'min'),any_denied=('LBL_HAS_DENIAL','max')).reset_index())
# --- done: grouping checks (decision log, Step 1: group = ENCOUNTER_NUMBER)
# print(claims.shape)
# print(df['ENCOUNTER_NUMBER'].isna().sum())
# print(train_df['month'].isna().sum())
# print((train_df.groupby('ENCOUNTER_NUMBER')['month'].nunique() > 1).sum())
# print(claims['any_denied'].mean())

bad = pd.to_datetime(df['FIRST_BILLED_DATE'], errors='coerce').isna()
# print(df.loc[bad, 'FIRST_BILLED_DATE'].value_counts().head(10))

# --- done: 31 blank FIRST_BILLED_DATE values
# print(df['FIRST_BILLED_DATE'].isna().sum())                              # should be 31
# print(df.loc[df['FIRST_BILLED_DATE'].isna(), 'FIRST_BILLED_DATE'].value_counts(dropna=False))

# print(train_df.isna().sum().sort_values(ascending=False).head(50))

num_cols = train_df.select_dtypes(include=['number']).columns.tolist()
cat_cols = train_df.select_dtypes(include=['object']).columns.tolist()
##### 1 MISSING DATA
# missing = train_df.isna().sum().sort_values(ascending=False)
# print(missing[missing > 0].head(50))

# --- done: missing DX1 (decision log, Step 1: exclude lines with no DX1)
# print(f"missing data:", df['DX1'].isna().sum())
# print(df.groupby(df['DX1'].isna())['LBL_HAS_DENIAL'].mean())

## CLAIMS WIth missing DX1
no_dx = df['DX1'].isna()
# print("DX1 missing:", no_dx.sum(), f"({no_dx.mean():.1%})")
# print("of those, CHARGES == 0:", (df.loc[no_dx, 'CHARGES'] == 0).mean().round(3))
# print(df.loc[no_dx, 'CAP_FFS'].value_counts().to_string())
# print(df.loc[no_dx, 'CPT'].value_counts().head(10).to_string())

## non standard CPT codes
# --- done: non-procedure codes (decision log, Step 1: exclude them)
cpt = df['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
valid = cpt.str.match(r'^(\d{5}|\d{4}[A-Z]|[A-Z]\d{4})$')
# print("Non-standard CPT lines:", (~valid).sum(), f"({(~valid).mean():.1%})")
# print(df.loc[~valid, 'CPT'].value_counts().head(20).to_string())
# print("Denial rate  non-standard:", df.loc[~valid, 'LBL_HAS_DENIAL'].mean().round(4),
#       "| standard:", df.loc[valid, 'LBL_HAS_DENIAL'].mean().round(4))

######## remove non-standard CPT codes and rows with missing DX1
base = df['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
valid_cpt = base.str.match(r'^(\d{5}|\d{4}[A-Z]|[A-Z]\d{4})$')
has_dx1 = df['DX1'].notna()

# print("Excluded, non-standard code:", (~valid_cpt).sum())
# print("Excluded, no DX1 (valid code):", (valid_cpt & ~has_dx1).sum())
df = df[valid_cpt & has_dx1].copy()
# print("Rows kept:", len(df))

####
# --- done: $0 lines (decision log, Step 1: exclude all $0 lines)
zero = df['CHARGES'] == 0
# print("CHARGES == 0:", zero.sum(), f"({zero.mean():.1%})")
# print("Denial rate  $0:", df.loc[zero, 'LBL_HAS_DENIAL'].mean().round(3),
#       "| > $0:", df.loc[~zero, 'LBL_HAS_DENIAL'].mean().round(3))
# print(df.loc[zero, 'CPT_BASE_CODE_ONLY'].value_counts().head(20).to_string())
# print(df.loc[zero, 'CAP_FFS'].value_counts().to_string())

#####
zero = df['CHARGES'] == 0
base = df['CPT_BASE_CODE_ONLY'].astype(str).str.upper()
quality = base.str.match(r'^\d{4}F$') | base.str.match(r'^[GM]\d{4}$')
# print("$0 lines:", zero.sum())
# print("  of which quality-type codes (xxxxF / Gxxxx / Mxxxx):", (zero & quality).sum())
# print("  other $0 lines:", (zero & ~quality).sum())
# print("Denial rate: $0 quality", df.loc[zero & quality, 'LBL_HAS_DENIAL'].mean().round(3),
#       "| $0 other", df.loc[zero & ~quality, 'LBL_HAS_DENIAL'].mean().round(3),
#       "| > $0", df.loc[~zero, 'LBL_HAS_DENIAL'].mean().round(3))
# print(df.loc[zero & quality & (df['LBL_HAS_DENIAL'] == 1), 'LBL_DENIAL_REASON']
#         .str[:40].value_counts().head(8).to_string())     # are their "denials" N620 / informational?
# print(df.loc[zero & ~quality, 'CPT_BASE_CODE_ONLY'].value_counts().head(15).to_string())

# ===================== STEP 1: exclusions =====================
#   What:  keep only lines in scope: a real procedure code (5 digits, or a letter + 4 digits), a primary diagnosis
#          (DX1), a charge > $0 (also filtered in the SQL now). Drop lines billed before their service date (errors).
#          Build SUBMIT_DATE = the moment the line is scored: v1/v2 = the later of billed and posted date;
#          v3 = the posting date (denial_pipeline.submit_date). Keep lines with SUBMIT_DATE inside the run's window.
#   Why:   these lines have no meaningful payer decision, or impossible dates.
#   Out:   df: one row per in-scope charge line, with SUBMIT_DATE.
base = df['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
valid_cpt = base.str.match(r'^(\d{5}|\d{4}[A-Z]|[A-Z]\d{4})$')
has_dx1   = df['DX1'].notna()
has_money = df['CHARGES'] > 0

print("Start:", len(df))
print("  non-procedure code:", (~valid_cpt).sum())
print("  no DX1:", (valid_cpt & ~has_dx1).sum())
print("  $0 charge:", (valid_cpt & has_dx1 & ~has_money).sum())
df = df[valid_cpt & has_dx1 & has_money].copy()
print("Kept:", len(df), "| denial rate:", df['LBL_HAS_DENIAL'].mean().round(3))


# 1d. near-constant columns (one value > 95% of rows)
top_share = df.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0] * 100)
print(top_share[top_share > 95].round(2).sort_values(ascending=False).to_string())

# 1f. lines and denial rate per first-billed month
# --- done: replaced by SUBMIT_DATE (later of FIRST_BILLED_DATE and CHARGE_PROCESS_DATE), next
billed_month = pd.to_datetime(df['FIRST_BILLED_DATE'], errors='coerce').dt.to_period('M')
# print(df.groupby(billed_month)['LBL_HAS_DENIAL'].agg(['size', 'mean']).round(3).to_string())


billed    = pd.to_datetime(df['FIRST_BILLED_DATE'], errors='coerce')
processed = pd.to_datetime(df['CHARGE_PROCESS_DATE'], errors='coerce')
dos       = pd.to_datetime(df['DATE_OF_SERVICE'], errors='coerce')

df['SUBMIT_DATE'] = dp.submit_date(df, ANCHOR)     # v1/v2: the later of billed and processed | v3: the posting date
bad = billed < dos                                                  # impossible: billed before the service
print("Dropped, billed before date of service:", bad.sum())
df = df[~bad].copy()
print(df['SUBMIT_DATE'].dt.to_period('M').value_counts().sort_index().to_string())


# keep lines submitted inside the run's window (original: Jan 2025 - Jan 2026)
in_range = (df['SUBMIT_DATE'] >= RUN['window'][0]) & (df['SUBMIT_DATE'] < RUN['window'][1])
print(f"Dropped, submitted outside {RUN['window'][0]} - {RUN['window'][1]} (exclusive):", (~in_range).sum())
df = df[in_range].copy()
print("FINAL Step 1 rows:", len(df), "| denial rate:", df['LBL_HAS_DENIAL'].mean().round(3))

# ===================== STEP 2: the target =====================
#   What:  build is_denied (1 = denied on the first payer answer), then remove two kinds of noise:
#          2a-2b  a denial whose only reason codes are expected adjustments (contractual CO45, capitation CO24, patient
#                 share PR1-3, prior payer CO23 / OA23, reporting-only 246) is NOT a denial.
#          2c-2e  checks only (denial rate by month; denials dated after a payment).
#          2f     a first denial dated AFTER a real insurance payment (> $0) is NOT a denial (a duplicate copy, or the
#                 secondary payer after the primary paid). Same-day payment and denial stays denied.
#   Why:   the model should learn real, fixable problems, not routine adjustments or noise.
#   Out:   df['is_denied'] (the target); df['LBL_PAID_THEN_DENIED'] (an analysis flag, never a model input).
import re

# 2a. reason codes in each denial message
CARC_RE = re.compile(r'\b(CO|OA|PR|PI|CR)\s?([A-Z]?\d{1,3})\b')    # adjustment reason codes, e.g. CO97, COB11, COP14
RARC_RE = re.compile(r'\b(N\d{1,3}|MA\d{1,3}|M\d{1,3})\b')         # remark codes, e.g. N418, MA130
EXPECTED = {'CO24', 'CO45', 'OA23', 'CO23', 'PR1', 'PR2', 'PR3',  # capitation, contractual, prior payer, patient share
            'CO246', 'OA246', 'PI246', 'PR246'}                     # + reporting-only code (Stage 2 16b decision, 2026-12-08)

msg = df['LBL_FIRST_DENIAL_MESSAGE'].fillna(df['LBL_DENIAL_REASON']).fillna('').str.upper()
carc = msg.map(lambda s: {g + n for g, n in CARC_RE.findall(s)})

# 2b. the target: denied unless the only reason codes are expected adjustments
#     (remark-only and no-code messages on lines > $0 count as denied: decisions 2 and 3)
expected_only = carc.map(lambda s: bool(s) and s <= EXPECTED)
df['is_denied'] = ((df['LBL_HAS_DENIAL'] == 1) & ~expected_only).astype(int)

print("\nSTEP 2: is_denied")
print("  denied in the extract (LBL_HAS_DENIAL):", int(df['LBL_HAS_DENIAL'].sum()))
print("  relabelled to 0 (expected adjustments only):", int(((df['LBL_HAS_DENIAL'] == 1) & expected_only).sum()))
print("  is_denied = 1:", int(df['is_denied'].sum()), f"({df['is_denied'].mean():.1%})")

# 2c. denial rate by submission month
month = df['SUBMIT_DATE'].dt.to_period('M')
print(df.groupby(month)['is_denied'].agg(['size', 'mean']).round(3).to_string())

# 2d. denials dated after a first payment: how long after, and which categories?
den = df[df['is_denied'] == 1]
gap = (pd.to_datetime(den['LBL_FIRST_DENIAL_DATE'], errors='coerce')
       - pd.to_datetime(den['LBL_FIRST_RESPONSE_DATE'], errors='coerce')).dt.days
after_pay = (gap > 0) & (den['LBL_TOTAL_PAID'] > 0)
print(f"\n  denied lines dated after a first payment: {after_pay.sum():,} ({after_pay.mean():.1%})")
print("  days between first response and denial:",
      gap[after_pay].describe(percentiles=[.25, .5, .75, .9]).round(0).to_dict())
print("  top categories (after payment):",
      den.loc[after_pay, 'LBL_DENIAL_CATEGORY'].fillna('(missing)').value_counts().head(8).to_dict())
print("  top categories (not after payment):",
      den.loc[~after_pay, 'LBL_DENIAL_CATEGORY'].fillna('(missing)').value_counts().head(8).to_dict())

# 2e. analysis flag only (never a feature): denied AFTER the line was first paid
gap_all = (pd.to_datetime(df['LBL_FIRST_DENIAL_DATE'], errors='coerce')
           - pd.to_datetime(df['LBL_FIRST_RESPONSE_DATE'], errors='coerce')).dt.days
df['LBL_PAID_THEN_DENIED'] = ((df['is_denied'] == 1) & (gap_all > 0) & (df['LBL_TOTAL_PAID'] > 0)).astype(int)
print("  LBL_PAID_THEN_DENIED (approx., first response of any kind):", int(df['LBL_PAID_THEN_DENIED'].sum()))

# 2f. decision 2026-12-09 (Step 17c): a first denial AFTER a real payment (> $0) is not a denial.
#     These are mostly a second copy rejected after the line was paid (Duplicate) or the secondary payer answering
#     after the primary paid (COB): noise for a model that scores a charge before its first submission.
#     Needs LBL_FIRST_PAID_DATE (first payment > $0) from the extract SQL; same-day payment + denial stays denied.
if 'LBL_FIRST_PAID_DATE' not in df.columns:
    raise SystemExit("data/charges_2025.csv has no LBL_FIRST_PAID_DATE: re-run the extract (python extract_data.py train)")
first_paid = pd.to_datetime(df['LBL_FIRST_PAID_DATE'], errors='coerce')
first_denial = pd.to_datetime(df['LBL_FIRST_DENIAL_DATE'], errors='coerce')
paid_first = (df['is_denied'] == 1) & first_paid.notna() & (first_paid < first_denial)
same_day = (df['is_denied'] == 1) & first_paid.notna() & (first_paid == first_denial)
df['LBL_PAID_THEN_DENIED'] = paid_first.astype(int)             # analysis flag, never a feature
df.loc[paid_first, 'is_denied'] = 0
print(f"\n  2f. relabelled to 0 (first denial after a payment > $0): {int(paid_first.sum()):,} | "
      f"same-day payment and denial (kept as denied): {int(same_day.sum()):,}")
print("      top categories relabelled:",
      df.loc[paid_first, 'LBL_DENIAL_CATEGORY'].fillna('(missing)').value_counts().head(8).to_dict())
print("  is_denied = 1 after 2f:", int(df['is_denied'].sum()), f"({df['is_denied'].mean():.1%})")


# ===================== STEP 3: validation split (by time, whole encounters) =====================
#   What:  split by time. Each visit (ENCOUNTER_NUMBER) goes to ONE part, by its earliest SUBMIT_DATE month:
#            v1     train Jan-Aug 2025        | validation Sep-Oct 2025 | test Nov 2025 - Jan 2026
#            v2/v3  train Jan 2025 - Jun 2026 | validation Jul-Aug 2026 | test Sep 2026 onwards (v3: by posting month)
#          3b: a ~100k-line sample of whole visits from train, used for the charts in Steps 4-6.
#   Why:   test on months the model never saw (payer rules change over time); never split a visit, so lines of the
#          same visit cannot leak between parts.
#   Out:   df['split'] = 'train' / 'valid' / 'test'; sample_df; picked (the sampled visits).
# each encounter goes to the period of its EARLIEST submission month, so a visit is never split
enc_month = df.groupby('ENCOUNTER_NUMBER')['SUBMIT_DATE'].transform('min').dt.to_period('M')

TRAIN_END = pd.Period(RUN['train_end'], 'M')     # original: train Jan - Aug 2025
VALID_END = pd.Period(RUN['valid_end'], 'M')     # original: validation Sep - Oct 2025, test Nov 2025 - Jan 2026

df['split'] = 'test'
df.loc[enc_month <= VALID_END, 'split'] = 'valid'
df.loc[enc_month <= TRAIN_END, 'split'] = 'train'

print("\nSTEP 3: split")
split_summary = df.groupby('split').agg(lines=('is_denied', 'size'),
                                        encounters=('ENCOUNTER_NUMBER', 'nunique'),
                                        denial_rate=('is_denied', 'mean'),
                                        first_month=('SUBMIT_DATE', 'min'),
                                        last_month=('SUBMIT_DATE', 'max')).reindex(['train', 'valid', 'test'])
split_summary['share_%'] = (split_summary['lines'] / len(df) * 100).round(1)
print(split_summary.round(3).to_string())

# checks: no encounter on two sides, and lines whose own month differs from their encounter's month
print("  encounters in more than one part:", int((df.groupby('ENCOUNTER_NUMBER')['split'].nunique() > 1).sum()))
print("  lines placed by their encounter's month (own month differs):",
      int((df['SUBMIT_DATE'].dt.to_period('M') != enc_month).sum()))

# 3b. ~100k-line sample of WHOLE encounters from the training part, for EDA (Steps 4-6) and tuning
train_df = df[df['split'] == 'train'].copy()
train_df['enc_month'] = enc_month[train_df.index]

encounters = (train_df.groupby('ENCOUNTER_NUMBER')
                      .agg(month=('enc_month', 'first'), any_denied=('is_denied', 'max'))
                      .reset_index())
frac = 100_000 / len(train_df)
picked = (encounters.groupby(['month', 'any_denied'], group_keys=False)
                    .sample(frac=frac, random_state=42)['ENCOUNTER_NUMBER'])
sample_df = train_df[train_df['ENCOUNTER_NUMBER'].isin(picked)].copy()

print("\nSTEP 3b: training sample")
print(f"  lines {len(sample_df):,} | encounters {sample_df['ENCOUNTER_NUMBER'].nunique():,} | "
      f"denial rate {sample_df['is_denied'].mean():.3f} (train {train_df['is_denied'].mean():.3f})")
check = pd.DataFrame({'train_%': train_df['enc_month'].value_counts(normalize=True) * 100,
                      'sample_%': sample_df['enc_month'].value_counts(normalize=True) * 100}).sort_index().round(1)
print(check.to_string())


# ===================== STEP 4: univariate EDA (on sample_df, training part only) =====================
#   What:  one feature group at a time (money, service codes, diagnosis, payer, providers, facility / patient / dates):
#          missing values, distinct values, outliers, denial rate by value. Charts: figures/<tag>/step4b_*.png.
#   Why:   understand the columns before deciding how to clean them (decisions in docs/project_steps.md, Step 4).
#   Out:   charts and printed summaries only. NOTHING here changes df.
# 4a. summary of every candidate feature column
NOT_FEATURES = ['CHARGE_ID', 'CLAIM_ID', 'ENCOUNTER_NUMBER', 'PERSON_NUMBER',
                'is_denied', 'split', 'enc_month', 'SUBMIT_DATE']
feat_cols = [c for c in sample_df.columns
             if c not in NOT_FEATURES and not c.startswith(('LBL_', 'FLT_'))]
s = sample_df[feat_cols]

num = s.select_dtypes('number')
txt = s.select_dtypes(exclude='number')

num_summary = pd.DataFrame({
    'missing_%': (num.isna().mean() * 100).round(1),
    'distinct': num.nunique(),
    'min': num.min(),
    'median': num.median(),
    'max': num.max(),
    'skew': num.skew().round(2),
})
q1, q3 = num.quantile(0.25), num.quantile(0.75)
iqr = q3 - q1
num_summary['outlier_%'] = (((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).mean() * 100).round(1)

txt_summary = pd.DataFrame({
    'missing_%': (txt.isna().mean() * 100).round(1),
    'distinct': txt.nunique(),
    'top_%': txt.apply(lambda c: c.value_counts(normalize=True).iloc[0] * 100 if c.notna().any() else 0).round(1),
})

pd.set_option('display.width', 200)
print(f"\nSTEP 4a: {len(feat_cols)} candidate feature columns ({num.shape[1]} numeric, {txt.shape[1]} text)")
print("\nNumeric columns:")
print(num_summary.sort_values('missing_%', ascending=False).to_string())
print("\nText columns:")
print(txt_summary.sort_values('distinct', ascending=False).to_string())


# 4b. group: money / value
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_FIG_DIR = os.path.join(HERE, 'figures')            # Step 11-12 results (tuned settings) are read from here
FIG_DIR = os.path.join(BASE_FIG_DIR, RUN_TAG) if RUN_TAG else BASE_FIG_DIR
os.makedirs(FIG_DIR, exist_ok=True)

money_cols = ['CHARGES', 'UNITS', 'RVU_RATE', 'RVU_RATE_BILLING', 'TOTAL_WRVU', 'MEV_VALUE', 'MCARE_FEE', 'MCAL_FEE']
m = sample_df[money_cols]

print("\nSTEP 4b: money / value group")
pct = m.quantile([0.01, 0.25, 0.5, 0.75, 0.95, 0.99]).T
pct['max'] = m.max()
pct['zero_%'] = ((m == 0).mean() * 100).round(1)
pct['skew_raw'] = m.skew().round(1)
pct['skew_log1p'] = np.log1p(m.clip(lower=0)).skew().round(1)
print(pct.round(2).to_string())

# are the three RVU columns the same thing?
rvu = sample_df[['RVU_RATE', 'RVU_RATE_BILLING', 'TOTAL_WRVU']]
print("\n  RVU_RATE == RVU_RATE_BILLING on", f"{(rvu['RVU_RATE'] == rvu['RVU_RATE_BILLING']).mean():.1%}", "of lines")
print("  RVU_RATE == TOTAL_WRVU on      ", f"{(rvu['RVU_RATE'] == rvu['TOTAL_WRVU']).mean():.1%}", "of lines")
print("  Spearman correlation:"); print(rvu.corr(method='spearman').round(3).to_string())

# UNITS and CHARGES: which services have the extreme values?
print("\n  UNITS > 10:", int((sample_df['UNITS'] > 10).sum()), "lines; top CPTs:",
      sample_df.loc[sample_df['UNITS'] > 10, 'CPT_BASE_CODE_ONLY'].value_counts().head(8).to_dict())
big = sample_df['CHARGES'] > sample_df['CHARGES'].quantile(0.99)
print("  CHARGES above the 99th percentile:", int(big.sum()), "lines; top CPTs:",
      sample_df.loc[big, 'CPT_BASE_CODE_ONLY'].value_counts().head(8).to_dict())

# what is MCAL_PROF_COMP?
print("\n  MCAL_PROF_COMP values (with denial rate):")
print(sample_df.groupby(sample_df['MCAL_PROF_COMP'].fillna(-1))['is_denied']
      .agg(['size', 'mean']).rename(index={-1: 'missing'}).round(3).to_string())
print("  MCAL_PROF_COMP missing by PRI_PAYER_SUBGROUPING (top 6 groups):")
print(sample_df.groupby('PRI_PAYER_SUBGROUPING')['MCAL_PROF_COMP'].apply(lambda x: x.isna().mean())
      .reindex(sample_df['PRI_PAYER_SUBGROUPING'].value_counts().head(6).index).round(2).to_string())

# histograms: raw (clipped at the 99th percentile) and log1p
fig, axes = plt.subplots(2, 5, figsize=(20, 7))
for ax, col in zip(axes[0], ['CHARGES', 'UNITS', 'RVU_RATE', 'MEV_VALUE', 'MCARE_FEE']):
    v = sample_df[col].dropna()
    ax.hist(v.clip(upper=v.quantile(0.99)), bins=50, color='#2a78d6')
    ax.set_title(f'{col} (clipped at p99)', fontsize=10)
for ax, col in zip(axes[1], ['CHARGES', 'UNITS', 'RVU_RATE', 'MEV_VALUE', 'MCARE_FEE']):
    ax.hist(np.log1p(sample_df[col].dropna().clip(lower=0)), bins=50, color='#eb6834')
    ax.set_title(f'log1p({col})', fontsize=10)
fig.suptitle('Step 4b: money / value columns (training sample)', x=0.01, ha='left', fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'step4b_money.png'), dpi=110)
plt.close(fig)
print("\n  saved figures/step4b_money.png")


# 4b. group: service (procedure code, modifiers, place of service)
print("\nSTEP 4b: service group")
cpt_b = sample_df['CPT_BASE_CODE_ONLY'].astype(str).str.upper()
vc = cpt_b.value_counts()
print(f"  CPT_BASE_CODE_ONLY: {vc.size} codes | top 10 cover {vc.head(10).sum() / len(cpt_b):.1%} | "
      f"top 50 cover {vc.head(50).sum() / len(cpt_b):.1%} | codes with < 20 lines: {(vc < 20).sum()} "
      f"({vc[vc < 20].sum() / len(cpt_b):.1%} of lines)")
print("  top 15 codes:", vc.head(15).to_dict())
code_type = np.select([cpt_b.str.match(r'^\d{5}$'), cpt_b.str.match(r'^\d{4}[FTU]$'), cpt_b.str.match(r'^[A-Z]\d{4}$')],
                      ['CPT Cat I (5 digits)', 'CPT Cat II / III', 'HCPCS letter code'], 'other')
print("  code types:", pd.Series(code_type).value_counts().to_dict())
print("  HCPCS letter codes by first letter:",
      cpt_b[pd.Series(code_type, index=cpt_b.index) == 'HCPCS letter code'].str[0].value_counts().to_dict())

# modifiers
for c in ['MODIFIER_1', 'MODIFIER_2']:
    print(f"  {c}: {sample_df[c].isna().mean():.1%} none | top:",
          sample_df[c].value_counts().head(10).to_dict())
n_mod = sample_df[['MODIFIER_1', 'MODIFIER_2', 'MODIFIER_3', 'MODIFIER_4']].notna().sum(axis=1)
print("  modifiers per line:", n_mod.value_counts().sort_index().to_dict())

# is MODIFIER_GROUP just the modifiers combined?
mg = sample_df['MODIFIER_GROUP']
combo = sample_df[['MODIFIER_1', 'MODIFIER_2', 'MODIFIER_3', 'MODIFIER_4']].apply(
    lambda r: ','.join(str(x) for x in r if pd.notna(x)), axis=1).replace('', np.nan)
print(f"  MODIFIER_GROUP missing exactly when MODIFIER_1 is missing: "
      f"{(mg.isna() == sample_df['MODIFIER_1'].isna()).mean():.1%}")
print("  example MODIFIER_GROUP values vs modifiers combined:")
ex = pd.DataFrame({'MODIFIER_GROUP': mg, 'modifiers': combo}).dropna().drop_duplicates().head(8)
print(ex.to_string(index=False))
same = (mg.astype(str).str.replace(' ', '') == combo.astype(str)) | (mg.isna() & combo.isna())
print(f"  MODIFIER_GROUP equals the combined modifiers on {same.mean():.1%} of lines")

# place of service
pos = sample_df['PLACE_OF_SERVICE']
print("  PLACE_OF_SERVICE:", (pos.value_counts(normalize=True).head(10) * 100).round(1).to_dict())

# figure: top codes and places of service
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
vc.head(20)[::-1].plot.barh(ax=axes[0], color='#2a78d6')
axes[0].set_title('Top 20 procedure codes (lines)', fontsize=10)
sample_df['MODIFIER_1'].fillna('(none)').value_counts().head(15)[::-1].plot.barh(ax=axes[1], color='#2a78d6')
axes[1].set_title('MODIFIER_1 (top 15)', fontsize=10)
pos.astype(str).value_counts().head(12)[::-1].plot.barh(ax=axes[2], color='#2a78d6')
axes[2].set_title('PLACE_OF_SERVICE (top 12)', fontsize=10)
fig.suptitle('Step 4b: service columns (training sample)', x=0.01, ha='left', fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'step4b_service.png'), dpi=110)
plt.close(fig)
print("  saved figures/step4b_service.png")


# 4b. group: diagnosis (ICD-10 codes)
print("\nSTEP 4b: diagnosis group")
dx = sample_df['DX1'].astype(str).str.strip().str.upper()
has_dot = dx.str.contains('.', regex=False).mean()
valid_icd = dx.str.replace('.', '', regex=False).str.match(r'^[A-Z]\d[0-9A-Z]{1,5}$').mean()
print(f"  DX1 format: has a dot {has_dot:.1%} | valid ICD-10 pattern {valid_icd:.1%}")
dx_clean = dx.str.replace('.', '', regex=False)

vc = dx_clean.value_counts()
cat3 = dx_clean.str[:3]                      # ICD-10 category, e.g. I10, E11, Z00
chapter = dx_clean.str[0]                    # first letter ~ chapter, e.g. I = circulatory, E = endocrine
print(f"  DX1 full codes: {vc.size} | top 20 cover {vc.head(20).sum() / len(dx):.1%} | "
      f"codes with < 20 lines: {(vc < 20).sum()} ({vc[vc < 20].sum() / len(dx):.1%} of lines)")
vc3 = cat3.value_counts()
print(f"  DX1 3-character categories: {vc3.size} | top 20 cover {vc3.head(20).sum() / len(dx):.1%} | "
      f"categories with < 20 lines: {(vc3 < 20).sum()} ({vc3[vc3 < 20].sum() / len(dx):.1%} of lines)")
print("  top 15 DX1 codes:", vc.head(15).to_dict())
print("  top 15 DX1 categories:", vc3.head(15).to_dict())
print("  DX1 by first letter (chapter):", (chapter.value_counts(normalize=True) * 100).round(1).head(15).to_dict())

# number of diagnoses per line, and repeated codes
dx_cols = [f'DX{i}' for i in range(1, 13)]
n_dx = sample_df[dx_cols].notna().sum(axis=1)
print("  diagnoses per line:", n_dx.value_counts().sort_index().to_dict())
dup = sample_df[dx_cols].apply(lambda r: r.dropna().duplicated().any(), axis=1)
print(f"  lines with the same diagnosis listed twice: {dup.sum():,}")
for c in ['DX2', 'DX3', 'DX4']:
    v = sample_df[c].dropna().astype(str).str.replace('.', '', regex=False).str.upper()
    print(f"  {c}: {sample_df[c].notna().mean():.1%} present | {v.nunique()} codes | "
          f"{v.str[:3].nunique()} categories | top: {v.value_counts().head(5).to_dict()}")

# figure: chapters and diagnoses per line
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
vc3.head(20)[::-1].plot.barh(ax=axes[0], color='#2a78d6')
axes[0].set_title('Top 20 DX1 categories (first 3 characters)', fontsize=10)
chapter.value_counts().head(20)[::-1].plot.barh(ax=axes[1], color='#2a78d6')
axes[1].set_title('DX1 by first letter (ICD-10 chapter)', fontsize=10)
n_dx.value_counts().sort_index().plot.bar(ax=axes[2], color='#2a78d6')
axes[2].set_title('Number of diagnoses per line', fontsize=10)
fig.suptitle('Step 4b: diagnosis columns (training sample)', x=0.01, ha='left', fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'step4b_diagnosis.png'), dpi=110)
plt.close(fig)
print("  saved figures/step4b_diagnosis.png")


# 4b. group: payer
print("\nSTEP 4b: payer group")
n = len(sample_df)
for c in ['PRIMARY_INSURANCE_NAME', 'PRI_PAYER_SUBGROUPING', 'PRIMARY_INSURANCE_IPA']:
    v = sample_df[c].value_counts()
    print(f"  {c}: {v.size} values | top 10 cover {v.head(10).sum() / n:.1%} | "
          f"values with < 20 lines: {(v < 20).sum()} ({v[v < 20].sum() / n:.1%} of lines)")
print("  top 12 PRI_PAYER_SUBGROUPING:", (sample_df['PRI_PAYER_SUBGROUPING'].value_counts(normalize=True)
                                         .head(12) * 100).round(1).to_dict())
print("  top 10 PRIMARY_INSURANCE_IPA:", (sample_df['PRIMARY_INSURANCE_IPA'].value_counts(normalize=True)
                                        .head(10) * 100).round(1).to_dict())

# how do the three payer columns nest? (does each insurance name map to ONE subgrouping / IPA?)
def nesting(child, parent):
    k = sample_df.dropna(subset=[child, parent]).groupby(child)[parent].nunique()
    return f"{(k == 1).mean():.1%} of {child} values map to a single {parent}"
print("  ", nesting('PRIMARY_INSURANCE_NAME', 'PRI_PAYER_SUBGROUPING'))
print("  ", nesting('PRIMARY_INSURANCE_NAME', 'PRIMARY_INSURANCE_IPA'))
print("  ", nesting('PRI_PAYER_SUBGROUPING', 'PRIMARY_INSURANCE_IPA'))

# secondary insurance
has_sec = sample_df['SECONDARY_INSURANCE_NAME'].notna()
print(f"  secondary insurance present: {has_sec.mean():.1%} | top SEC_PAYER_SUBGROUPING:",
      (sample_df.loc[has_sec, 'SEC_PAYER_SUBGROUPING'].value_counts(normalize=True).head(8) * 100).round(1).to_dict())
print("  secondary name / IPA / subgrouping missing together:",
      f"{(sample_df[['SECONDARY_INSURANCE_NAME', 'SECONDARY_INSURANCE_IPA', 'SEC_PAYER_SUBGROUPING']].isna().nunique(axis=1) == 1).mean():.1%}")

# capitation and filing limit
print("  CAP_FFS:", (sample_df['CAP_FFS'].value_counts(normalize=True) * 100).round(1).to_dict())
print("  TFL_DAYS:", sample_df['TFL_DAYS'].value_counts(dropna=False).to_dict())
print("  TFL_DAYS by top subgroupings:")
top_sub = sample_df['PRI_PAYER_SUBGROUPING'].value_counts().head(8).index
print(sample_df[sample_df['PRI_PAYER_SUBGROUPING'].isin(top_sub)]
      .groupby('PRI_PAYER_SUBGROUPING')['TFL_DAYS'].agg(lambda x: x.value_counts().to_dict()).to_string())

# figure
fig, axes = plt.subplots(1, 3, figsize=(21, 6))
sample_df['PRI_PAYER_SUBGROUPING'].value_counts().head(20)[::-1].plot.barh(ax=axes[0], color='#2a78d6')
axes[0].set_title('Top 20 payer subgroupings (lines)', fontsize=10)
sample_df['PRIMARY_INSURANCE_IPA'].value_counts().head(20)[::-1].plot.barh(ax=axes[1], color='#2a78d6')
axes[1].set_title('Top 20 IPAs (lines)', fontsize=10)
v = sample_df['PRIMARY_INSURANCE_NAME'].value_counts()
axes[2].plot(range(1, len(v) + 1), v.cumsum() / n * 100, color='#2a78d6')
axes[2].set_xscale('log'); axes[2].set_xlabel('number of insurance names (log)'); axes[2].set_ylabel('% of lines covered')
axes[2].set_title('PRIMARY_INSURANCE_NAME: cumulative coverage', fontsize=10)
fig.suptitle('Step 4b: payer columns (training sample)', x=0.01, ha='left', fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'step4b_payer.png'), dpi=110)
plt.close(fig)
print("  saved figures/step4b_payer.png")


# 4b. group: providers (counts and shares only, no names printed)
print("\nSTEP 4b: providers group")
n = len(sample_df)
prov_cols = ['RENDERING_PROVIDER', 'SUPERVISING_PROVIDER', 'ENCOUNTER_REFERRING_PROVIDER', 'REFERRING_PROVIDER_NAME',
             'SPECIALTY', 'RP_SPECIALTY', 'SP_SPECIALTY', 'SPECIALTY_GROUP', 'PROVIDER_GROUP', 'PROVIDER_SUBGROUP',
             'LOCATION_TAX_ID', 'PHYSICIAN_TAX_ID']
for c in prov_cols:
    v = sample_df[c].value_counts()
    print(f"  {c:29} {v.size:5} values | missing {sample_df[c].isna().mean():6.1%} | top 1 {v.iloc[0] / n:6.1%} | "
          f"top 10 {v.head(10).sum() / n:6.1%} | values < 20 lines: {(v < 20).sum()}")

# duplicates and overlaps
same = lambda a, b: ((sample_df[a] == sample_df[b]) | (sample_df[a].isna() & sample_df[b].isna())).mean()
print(f"\n  SPECIALTY == RP_SPECIALTY: {same('SPECIALTY', 'RP_SPECIALTY'):.1%}")
print(f"  SUPERVISING_PROVIDER == RENDERING_PROVIDER: {same('SUPERVISING_PROVIDER', 'RENDERING_PROVIDER'):.1%}")
print(f"  SP_SPECIALTY == SPECIALTY: {same('SP_SPECIALTY', 'SPECIALTY'):.1%}")
print(f"  LOCATION_TAX_ID == PHYSICIAN_TAX_ID: {same('LOCATION_TAX_ID', 'PHYSICIAN_TAX_ID'):.1%}")
both_ref = sample_df['REFERRING_PROVIDER_NAME'].notna()
print(f"  REFERRING_PROVIDER_NAME == ENCOUNTER_REFERRING_PROVIDER where both present: "
      f"{(sample_df.loc[both_ref, 'REFERRING_PROVIDER_NAME'] == sample_df.loc[both_ref, 'ENCOUNTER_REFERRING_PROVIDER']).mean():.1%}")
print(f"  ENCOUNTER_REFERRING_PROVIDER == RENDERING_PROVIDER: {same('ENCOUNTER_REFERRING_PROVIDER', 'RENDERING_PROVIDER'):.1%}")

# nesting
def nesting(child, parent):
    k = sample_df.dropna(subset=[child, parent]).groupby(child)[parent].nunique()
    return f"{(k == 1).mean():.1%} of {child} values map to a single {parent}"
for child, parent in [('RENDERING_PROVIDER', 'SPECIALTY'), ('SPECIALTY', 'SPECIALTY_GROUP'),
                      ('PROVIDER_SUBGROUP', 'PROVIDER_GROUP'), ('RENDERING_PROVIDER', 'PROVIDER_SUBGROUP'),
                      ('RENDERING_PROVIDER', 'PHYSICIAN_TAX_ID')]:
    print("  ", nesting(child, parent))

# where is the specialty missing?
miss = sample_df['SPECIALTY'].isna()
print(f"\n  SPECIALTY missing on {miss.sum():,} lines | their PROVIDER_GROUP:",
      (sample_df.loc[miss, 'PROVIDER_GROUP'].value_counts(normalize=True).head(5) * 100).round(1).to_dict())
print(f"  ... and how many distinct rendering providers: {sample_df.loc[miss, 'RENDERING_PROVIDER'].nunique()}")

print("\n  SPECIALTY_GROUP (share %):", (sample_df['SPECIALTY_GROUP'].value_counts(normalize=True).head(12) * 100).round(1).to_dict())
print("  PROVIDER_GROUP (share %):", (sample_df['PROVIDER_GROUP'].value_counts(normalize=True) * 100).round(1).to_dict())


# 4b. groups: facility, patient, dates
n = len(sample_df)
print("\nSTEP 4b: facility group")
v = sample_df['FACILITY_NAME'].value_counts()
print(f"  FACILITY_NAME: {v.size} values | top 1 {v.iloc[0] / n:.1%} | top 10 {v.head(10).sum() / n:.1%} | "
      f"values < 20 lines: {(v < 20).sum()} ({v[v < 20].sum() / n:.1%} of lines)")
for c in ['FACILITY_TYPE', 'FACILITY_COUNTY', 'SNF_Y_N']:
    print(f"  {c}:", (sample_df[c].value_counts(normalize=True, dropna=False) * 100).round(1).to_dict())
print("  FACILITY_TYPE x PLACE_OF_SERVICE (top places, % of lines):")
print((pd.crosstab(sample_df['PLACE_OF_SERVICE'], sample_df['FACILITY_TYPE'], normalize='all') * 100)
      .round(1).loc[[11, 21, 27, 22, 10, 31]].to_string())

print("\nSTEP 4b: patient group")
age = sample_df['PATIENT_AGE']
print("  PATIENT_AGE:", age.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(1).to_dict())
print("  age bands (%):", (pd.cut(age, [-1, 17, 34, 49, 64, 74, 84, 120],
                                  labels=['0-17', '18-34', '35-49', '50-64', '65-74', '75-84', '85+'])
                           .value_counts(normalize=True, sort=False) * 100).round(1).to_dict())
print("  PATIENT_GENDER:", sample_df['PATIENT_GENDER'].value_counts(dropna=False).to_dict())

print("\nSTEP 4b: dates group")
created = pd.to_datetime(sample_df['CREATED_DATE'], errors='coerce')
processed = pd.to_datetime(sample_df['CHARGE_PROCESS_DATE'], errors='coerce')
dos = pd.to_datetime(sample_df['DATE_OF_SERVICE'], errors='coerce')
print(f"  CREATED_DATE == CHARGE_PROCESS_DATE: {(created == processed).mean():.1%}")
lag_entry = (processed - dos).dt.days
lag_submit = (sample_df['SUBMIT_DATE'] - dos).dt.days
pc = [.05, .25, .5, .75, .9, .95, .99]
print("  days from service to charge entry:", lag_entry.describe(percentiles=pc).round(0).to_dict())
print("  days from service to submission:  ", lag_submit.describe(percentiles=pc).round(0).to_dict())
over = lag_submit > sample_df['TFL_DAYS']
print(f"  submitted AFTER the payer's filing limit (days > TFL_DAYS): {over.sum():,} ({over.mean():.1%})")
print("  service weekday (%):", (dos.dt.day_name().value_counts(normalize=True) * 100).round(1).to_dict())
print("  service year:", dos.dt.year.value_counts().sort_index().to_dict())

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
axes[0].hist(age.dropna(), bins=50, color='#2a78d6'); axes[0].set_title('PATIENT_AGE', fontsize=10)
axes[1].hist(lag_submit.clip(upper=lag_submit.quantile(0.99)), bins=60, color='#2a78d6')
axes[1].set_title('Days from service to submission (clipped at p99)', fontsize=10)
v.head(15)[::-1].reset_index(drop=True).plot.barh(ax=axes[2], color='#2a78d6')
axes[2].set_title('Top 15 facilities (lines; names hidden)', fontsize=10)
fig.suptitle('Step 4b: patient, dates, facility (training sample)', x=0.01, ha='left', fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'step4b_patient_dates_facility.png'), dpi=110)
plt.close(fig)
print("  saved figures/step4b_patient_dates_facility.png")


# ===================== STEP 5: bivariate EDA (each feature vs is_denied, on sample_df) =====================
#   What:  each feature vs is_denied: denial rate per value, Cramer's V for text columns, rates for flags / numbers.
#   Why:   find which columns carry signal and which are noise (docs/project_steps.md, Step 5).
#   Out:   printed tables only, on a copy with temporary columns. NOTHING here changes df.
from scipy.stats import chi2_contingency

eda = sample_df.copy()                                  # temporary columns for EDA only (built properly in Step 9)
for c in ['DX1', 'DX2']:
    eda[c] = eda[c].astype(str).str.replace('.', '', regex=False).str.upper().where(eda[c].notna())
eda['DX1_cat'] = eda['DX1'].str[:3]
eda['DX1_chapter'] = eda['DX1'].str[0]
eda['DX2_cat'] = eda['DX2'].str[:3]
cb = eda['CPT_BASE_CODE_ONLY'].astype(str).str.upper()
eda['code_type'] = np.select([cb.str.match(r'^\d{5}$'), cb.str.match(r'^G\d{4}$'), cb.str.match(r'^J\d{4}$'),
                              cb.str.match(r'^A\d{4}$')], ['CPT', 'HCPCS_G', 'HCPCS_J', 'HCPCS_A'], 'other')
eda['SPECIALTY'] = eda['SPECIALTY'].fillna('ECM')


def cramers_v(x, y, min_count=30):
    """Bias-corrected Cramer's V; values with fewer than min_count lines are grouped as RARE."""
    x = x.fillna('NONE').astype(str)
    counts = x.value_counts()
    x = x.where(x.map(counts) >= min_count, 'RARE')
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n_obs = table.values.sum()
    r, k = table.shape
    phi2 = max(0, chi2 / n_obs - (k - 1) * (r - 1) / (n_obs - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n_obs - 1), k - (k - 1) ** 2 / (n_obs - 1)
    return np.sqrt(phi2 / max(1e-12, min(r_c - 1, k_c - 1))), r


cat_feats = ['PRIMARY_INSURANCE_NAME', 'PRI_PAYER_SUBGROUPING', 'PRIMARY_INSURANCE_IPA', 'SEC_PAYER_SUBGROUPING', 'CAP_FFS',
             'CPT_BASE_CODE_ONLY', 'code_type', 'MODIFIER_1', 'MODIFIER_2', 'PLACE_OF_SERVICE',
             'DX1', 'DX1_cat', 'DX1_chapter', 'DX2_cat',
             'RENDERING_PROVIDER', 'ENCOUNTER_REFERRING_PROVIDER', 'SPECIALTY', 'SPECIALTY_GROUP',
             'PROVIDER_GROUP', 'PROVIDER_SUBGROUP', 'LOCATION_TAX_ID',
             'FACILITY_NAME', 'FACILITY_COUNTY', 'SNF_Y_N', 'FEE_SCHEDULE_CLASSIFICATION', 'PATIENT_GENDER']
rows = []
for c in cat_feats:
    v, groups = cramers_v(eda[c], eda['is_denied'])
    rows.append({'feature': c, 'cramers_v': round(v, 3), 'groups_used': groups})
cv = pd.DataFrame(rows).sort_values('cramers_v', ascending=False)
print(f"\nSTEP 5a: categorical features vs is_denied (sample: {len(eda):,} lines, denial rate {eda['is_denied'].mean():.3f})")
print(cv.to_string(index=False))


def rate_table(col, min_lines=200, top=12):
    g = eda.groupby(eda[col].fillna('NONE').astype(str))['is_denied'].agg(['size', 'mean'])
    g = g[g['size'] >= min_lines].sort_values('mean', ascending=False)
    g['lift'] = (g['mean'] / eda['is_denied'].mean()).round(2)
    return g.rename(columns={'size': 'lines', 'mean': 'denial_rate'}).round(3)


for col in ['PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE', 'MODIFIER_1', 'SPECIALTY_GROUP', 'code_type', 'CAP_FFS']:
    t = rate_table(col)
    print(f"\n  denial rate by {col} (values with >= 200 lines; highest and lowest):")
    print(pd.concat([t.head(6), t.tail(4)]).drop_duplicates().to_string())


# 5b. numeric features and flags vs is_denied (temporary versions; built properly in Step 9)
dos_e = pd.to_datetime(eda['DATE_OF_SERVICE'], errors='coerce')
proc_e = pd.to_datetime(eda['CHARGE_PROCESS_DATE'], errors='coerce')
eda['days_to_entry'] = (proc_e - dos_e).dt.days
eda['days_to_submit'] = (eda['SUBMIT_DATE'] - dos_e).dt.days
eda['days_left'] = eda['TFL_DAYS'] - eda['days_to_submit']
eda['n_dx'] = eda[[f'DX{i}' for i in range(1, 13)]].notna().sum(axis=1)
eda['n_modifiers'] = eda[['MODIFIER_1', 'MODIFIER_2', 'MODIFIER_3', 'MODIFIER_4']].notna().sum(axis=1)

flags = {
    'past_filing_limit':      eda['days_left'] < 0,
    'has_secondary':          eda['SECONDARY_INSURANCE_NAME'].notna(),
    'self_referred':          eda['ENCOUNTER_REFERRING_PROVIDER'] == eda['RENDERING_PROVIDER'],
    'supervisor_differs':     eda['SUPERVISING_PROVIDER'] != eda['RENDERING_PROVIDER'],
    'tax_id_differs':         eda['LOCATION_TAX_ID'] != eda['PHYSICIAN_TAX_ID'],
    'units_gt_1':             eda['UNITS'] > 1,
    'mcal_prof_comp_missing': eda['MCAL_PROF_COMP'].isna(),
    'no_mcare_fee':           eda['MCARE_FEE'] == 0,
    'no_mcal_fee':            eda['MCAL_FEE'] == 0,
    'rvu_zero':               eda['RVU_RATE'] == 0,
    'dx_over_4':              eda['n_dx'] > 4,
    'has_modifier':           eda['n_modifiers'] > 0,
    'weekend_service':        dos_e.dt.dayofweek >= 5,
    'old_service_2023_2024':  dos_e.dt.year < 2025,
    'dx1_Z59_homeless':       eda['DX1_cat'] == 'Z59',
}
base_rate = eda['is_denied'].mean()
frows = []
for name, f in flags.items():
    f = f.fillna(False).astype(bool)
    r1, r0 = eda.loc[f, 'is_denied'].mean(), eda.loc[~f, 'is_denied'].mean()
    frows.append({'flag': name, 'share_%': round(f.mean() * 100, 1), 'rate_if_1': round(r1, 3),
                  'rate_if_0': round(r0, 3), 'lift_if_1': round(r1 / base_rate, 2)})
print(f"\nSTEP 5b: flags vs is_denied (base rate {base_rate:.3f})")
print(pd.DataFrame(frows).sort_values('lift_if_1', ascending=False).to_string(index=False))

num_feats = ['CHARGES', 'UNITS', 'RVU_RATE', 'MEV_VALUE', 'MCARE_FEE', 'MCAL_FEE', 'PATIENT_AGE', 'TFL_DAYS',
             'days_to_entry', 'days_to_submit', 'days_left', 'n_dx', 'n_modifiers']
sp = eda[num_feats].corrwith(eda['is_denied'], method='spearman').round(3).sort_values(key=abs, ascending=False)
print("\n  Spearman correlation with is_denied:"); print(sp.to_string())

for col, bins in [('days_to_submit', [-1, 7, 14, 30, 60, 90, 180, 365, 10_000]),
                  ('days_left', [-10_000, -1, 0, 15, 30, 60, 90, 180, 400]),
                  ('CHARGES', [0, 100, 200, 300, 500, 1_000, 5_000, 1e9]),
                  ('PATIENT_AGE', [0, 17, 34, 49, 64, 74, 84, 120]),
                  ('n_dx', [0, 1, 2, 3, 4, 12])]:
    g = eda.groupby(pd.cut(eda[col], bins))['is_denied'].agg(['size', 'mean']).round(3)
    print(f"\n  denial rate by {col}:"); print(g.rename(columns={'size': 'lines', 'mean': 'denial_rate'}).to_string())


# ===================== STEP 6: multivariate EDA (features vs each other, on eda / sample_df) =====================
#   What:  features vs each other: correlation of numbers, overlap of flags, Cramer's V between text columns.
#   Why:   find redundant columns (two columns saying the same thing) to drop in Step 7.
#   Out:   printed tables + figures/<tag>/step6a_numeric_corr.png. NOTHING here changes df.
# 6a. numeric features: Spearman correlation and strongly related pairs
num6 = ['CHARGES', 'UNITS', 'RVU_RATE', 'MEV_VALUE', 'MCARE_FEE', 'MCAL_FEE', 'PATIENT_AGE', 'TFL_DAYS',
        'days_to_entry', 'days_to_submit', 'days_left', 'n_dx', 'n_modifiers']
corr6 = eda[num6].corr(method='spearman')
pairs6 = corr6.where(np.triu(np.ones(corr6.shape, dtype=bool), k=1)).stack()
print("\nSTEP 6a: numeric pairs with |rho| >= 0.5")
print(pairs6[pairs6.abs() >= 0.5].sort_values(key=abs, ascending=False).round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr6.values, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(num6))); ax.set_xticklabels(num6, rotation=60, ha='right', fontsize=8)
ax.set_yticks(range(len(num6))); ax.set_yticklabels(num6, fontsize=8)
for i in range(len(num6)):
    for j in range(len(num6)):
        ax.text(j, i, f'{corr6.values[i, j]:.2f}', ha='center', va='center', fontsize=6)
fig.colorbar(im, ax=ax, shrink=0.7, label='Spearman')
ax.set_title('Step 6a: Spearman correlation between numeric features', loc='left', fontweight='bold')
plt.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'step6a_numeric_corr.png'), dpi=110); plt.close(fig)

# 6b. flags: how much do they overlap?
flag_df = pd.DataFrame({k: v.fillna(False).astype(bool) for k, v in flags.items()})
flag_df = flag_df.drop(columns=['tax_id_differs', 'dx_over_4'])          # dropped in Step 5
print("\nSTEP 6b: flag pairs that agree on >= 90% of lines, or with phi >= 0.5")
fr = []
cols = list(flag_df.columns)
for i, a in enumerate(cols):
    for b in cols[i + 1:]:
        agree = (flag_df[a] == flag_df[b]).mean()
        phi = flag_df[a].astype(int).corr(flag_df[b].astype(int))
        if agree >= 0.9 and phi >= 0.3 or phi >= 0.5:
            both = (flag_df[a] & flag_df[b]).sum()
            fr.append({'flag_a': a, 'flag_b': b, 'agree_%': round(agree * 100, 1), 'phi': round(phi, 3),
                       'a_and_b': int(both), 'a': int(flag_df[a].sum()), 'b': int(flag_df[b].sum())})
print(pd.DataFrame(fr).sort_values('phi', ascending=False).to_string(index=False) if fr else "  none")


# 6c. categorical pairs: Cramer's V (rare values grouped on both sides) and specific overlaps
def cramers_v2(a, b, min_count=30):
    a = a.fillna('NONE').astype(str); b = b.fillna('NONE').astype(str)
    a = a.where(a.map(a.value_counts()) >= min_count, 'RARE')
    b = b.where(b.map(b.value_counts()) >= min_count, 'RARE')
    t = pd.crosstab(a, b)
    chi2 = chi2_contingency(t, correction=False)[0]
    n_o = t.values.sum(); r, k = t.shape
    phi2 = max(0, chi2 / n_o - (k - 1) * (r - 1) / (n_o - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n_o - 1), k - (k - 1) ** 2 / (n_o - 1)
    return np.sqrt(phi2 / max(1e-12, min(r_c - 1, k_c - 1)))


cat_pairs = [('SNF_Y_N', 'PLACE_OF_SERVICE'), ('SPECIALTY', 'SPECIALTY_GROUP'), ('SPECIALTY_GROUP', 'PROVIDER_SUBGROUP'),
             ('PRI_PAYER_SUBGROUPING', 'PRIMARY_INSURANCE_IPA'), ('PRIMARY_INSURANCE_NAME', 'PRI_PAYER_SUBGROUPING'),
             ('FACILITY_NAME', 'PLACE_OF_SERVICE'), ('PROVIDER_GROUP', 'PROVIDER_SUBGROUP'),
             ('RENDERING_PROVIDER', 'SPECIALTY'), ('CPT_BASE_CODE_ONLY', 'SPECIALTY_GROUP'), ('code_type', 'PLACE_OF_SERVICE'),
             ('CAP_FFS', 'PRI_PAYER_SUBGROUPING'), ('FEE_SCHEDULE_CLASSIFICATION', 'PRI_PAYER_SUBGROUPING'),
             ('LOCATION_TAX_ID', 'PROVIDER_GROUP'), ('DX1_cat', 'SPECIALTY_GROUP'), ('MODIFIER_1', 'CPT_BASE_CODE_ONLY')]
print("\nSTEP 6c: categorical pairs (Cramer's V)")
print(pd.DataFrame([{'pair': f'{a} ~ {b}', 'cramers_v': round(cramers_v2(eda[a], eda[b]), 3)} for a, b in cat_pairs])
      .sort_values('cramers_v', ascending=False).to_string(index=False))

print("\n  SNF_Y_N vs PLACE_OF_SERVICE (lines):")
print(pd.crosstab(eda['PLACE_OF_SERVICE'], eda['SNF_Y_N']).loc[lambda t: t['Y'] > 0].to_string())
print(f"  MCAL_PROF_COMP missing vs MCAL_FEE == 0: agree on "
      f"{(eda['MCAL_PROF_COMP'].isna() == (eda['MCAL_FEE'] == 0)).mean():.1%}")
print(f"  no_mcare_fee vs rvu_zero: agree on {(flag_df['no_mcare_fee'] == flag_df['rvu_zero']).mean():.1%}")


# ===================== STEP 7: data cleaning (applied the same way to train / valid / test) =====================
#   What:  clean(): remove Self Pay lines (no insurer to deny); make codes consistent (E11.65 = E1165, upper case);
#          fix types (place of service is a code, dates are dates); drop redundant / near-constant columns (DROP_NOW).
#   Why:   the same rules for every part AND for new lines (denial_pipeline.py has the same functions for scoring).
#   Out:   df_clean.
DX_COLS = [f'DX{i}' for i in range(1, 13)]
MOD_COLS = ['MODIFIER_1', 'MODIFIER_2', 'MODIFIER_3', 'MODIFIER_4']

# columns dropped in Steps 1, 4, 5, 6 (duplicates, near-constant, redundant)
DROP_NOW = ['CPT', 'BILLING_SOURCE', 'MODIFIER_GROUP',                                   # Steps 1 / 4
            'RVU_RATE_BILLING', 'TOTAL_WRVU', 'FACILITY_TYPE', 'CREATED_DATE',
            'RP_SPECIALTY', 'REFERRING_PROVIDER_NAME', 'SP_SPECIALTY', 'PHYSICIAN_TAX_ID',
            'SECONDARY_INSURANCE_IPA',
            'RVU_RATE', 'MEV_VALUE', 'MCAL_PROF_COMP', 'PRIMARY_INSURANCE_IPA', 'PROVIDER_SUBGROUP',  # Step 6
            'SPECIALTY', 'SNF_Y_N', 'LOCATION_TAX_ID', 'FEE_SCHEDULE_CLASSIFICATION']
# still needed to BUILD features in Step 9; dropped after Step 9
DROP_AFTER_FEATURES = ['DX5', 'DX6', 'DX7', 'DX8', 'DX9', 'DX10', 'DX11', 'DX12', 'MODIFIER_3', 'MODIFIER_4',
                       'SUPERVISING_PROVIDER', 'SECONDARY_INSURANCE_NAME',
                       'DATE_OF_SERVICE', 'CHARGE_PROCESS_DATE', 'FIRST_BILLED_DATE']


def exclude_scope(d):
    """Step 5 decision: Self Pay lines have no insurer, so no payer denial."""
    return d[d['PRI_PAYER_SUBGROUPING'] != 'Self Pay']


def fix_values(d):
    d = d.copy()
    for c in DX_COLS:                                    # E11.65 and E1165 must be the same code
        d[c] = d[c].astype(str).str.replace('.', '', regex=False).str.strip().str.upper().where(d[c].notna())
    for c in MOD_COLS:
        d[c] = d[c].astype(str).str.strip().str.upper().where(d[c].notna())
    d['CPT_BASE_CODE_ONLY'] = d['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
    d['PATIENT_GENDER'] = d['PATIENT_GENDER'].fillna('U')
    return d


def fix_types(d):
    d = d.copy()
    d['PLACE_OF_SERVICE'] = d['PLACE_OF_SERVICE'].astype('Int64').astype(str)   # a code, not a number
    for c in ['DATE_OF_SERVICE', 'CHARGE_PROCESS_DATE', 'FIRST_BILLED_DATE']:
        d[c] = pd.to_datetime(d[c], errors='coerce')
    return d


def drop_columns(d):
    return d.drop(columns=[c for c in DROP_NOW if c in d.columns])


def clean(d):
    return drop_columns(fix_types(fix_values(exclude_scope(d))))


before = df[['split', 'is_denied']].copy()
df_clean = clean(df)
print("\nSTEP 7: cleaning")
print(f"  rows: {len(df):,} -> {len(df_clean):,} (Self Pay removed: {len(df) - len(df_clean):,})")
print(f"  columns: {df.shape[1]} -> {df_clean.shape[1]} (dropped now: {len([c for c in DROP_NOW if c in df.columns])})")
print(f"  DX1 with a dot left: {df_clean['DX1'].str.contains('.', regex=False).sum()} | "
      f"DX1 distinct before {df['DX1'].nunique():,} -> after {df_clean['DX1'].nunique():,}")
print("  split after cleaning:")
print(df_clean.groupby('split')['is_denied'].agg(lines='size', denial_rate='mean')
      .reindex(['train', 'valid', 'test']).round(3).to_string())

# refresh the EDA / tuning sample: same encounters as before, now cleaned
sample_df = df_clean[(df_clean['split'] == 'train') & df_clean['ENCOUNTER_NUMBER'].isin(picked)].copy()
print(f"  sample_df (cleaned): {len(sample_df):,} lines, denial rate {sample_df['is_denied'].mean():.3f}")
print("  columns kept:", [c for c in df_clean.columns if not c.startswith(('LBL_', 'FLT_'))])


# ===================== STEP 8: missing values and outliers (learn on TRAIN, apply to all) =====================
#   What:  fill missing values and cap extreme numbers, with values LEARNED ON TRAIN ONLY and applied everywhere:
#          age median; filing-limit days (by plan, then payer group, then overall); caps at the 99.9th percentile.
#          Empty modifier / extra diagnosis / secondary payer = 'NONE' (not applicable, not missing).
#          The has_secondary flag is made first, because filling would hide it.
#   Why:   learning fill values on validation / test would leak information from the future.
#   Out:   df_ready. (These values are saved as fill_values.joblib in Step 16, for scoring new lines.)
NOT_APPLICABLE = MOD_COLS + [f'DX{i}' for i in range(2, 13)] + ['SECONDARY_INSURANCE_NAME', 'SEC_PAYER_SUBGROUPING',
                                                                  'ENCOUNTER_REFERRING_PROVIDER']
CAP_COLS = ['UNITS', 'CHARGES', 'MCARE_FEE', 'MCAL_FEE']

train_part = df_clean[df_clean['split'] == 'train']
age_median = train_part['PATIENT_AGE'].median()                                          # learned on train
tfl_by_plan = train_part.groupby('PRIMARY_INSURANCE_NAME')['TFL_DAYS'].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
tfl_by_group = train_part.groupby('PRI_PAYER_SUBGROUPING')['TFL_DAYS'].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
tfl_overall = train_part['TFL_DAYS'].mode().iloc[0]
caps = train_part[CAP_COLS].quantile(0.999)                                              # cap only the extreme 0.1%


def add_missing_flags(d):
    """Flags FIRST: filling would hide which lines had a secondary insurance."""
    d = d.copy()
    d['has_secondary'] = d['SEC_PAYER_SUBGROUPING'].notna().astype(int)
    return d


def fill_not_applicable(d):
    """Empty = 'not applicable' (no modifier, no extra diagnosis, no secondary, no referring provider)."""
    d = d.copy()
    d[NOT_APPLICABLE] = d[NOT_APPLICABLE].fillna('NONE')
    return d


def fill_learned(d):
    d = d.copy()
    d['PATIENT_AGE'] = d['PATIENT_AGE'].fillna(age_median)
    d['TFL_DAYS'] = (d['TFL_DAYS'].fillna(d['PRIMARY_INSURANCE_NAME'].map(tfl_by_plan))
                                  .fillna(d['PRI_PAYER_SUBGROUPING'].map(tfl_by_group))
                                  .fillna(tfl_overall))
    return d


def cap_outliers(d):
    d = d.copy()
    for c in CAP_COLS:
        d[c] = d[c].clip(upper=caps[c])
    return d


def handle_missing_and_outliers(d):
    return cap_outliers(fill_learned(fill_not_applicable(add_missing_flags(d))))


df_ready = handle_missing_and_outliers(df_clean)
print("\nSTEP 8: missing values and outliers")
print(f"  learned on train: PATIENT_AGE median {age_median:.0f} | TFL_DAYS overall mode {tfl_overall:.0f} | "
      f"plans with a TFL value {tfl_by_plan.notna().sum()}")
print("  caps (train 99.9th percentile):", caps.round(2).to_dict())
print("  lines capped per part (%):")
print(pd.DataFrame({c: (df_clean[c] > caps[c]).groupby(df_clean['split']).mean() * 100 for c in CAP_COLS})
      .reindex(['train', 'valid', 'test']).round(2).to_string())
print("  max before -> after:", {c: f"{df_clean[c].max():,.0f} -> {df_ready[c].max():,.0f}" for c in CAP_COLS})
feat_cols8 = [c for c in df_ready.columns if not c.startswith(('LBL_', 'FLT_')) and c not in ('CLAIM_ID', 'PERSON_NUMBER')]
left = df_ready[feat_cols8].isna().sum()
print("  missing left in feature / helper columns:", left[left > 0].to_dict() or 'none')
print(f"  has_secondary: {df_ready['has_secondary'].mean():.1%} | rows {len(df_ready):,}")

sample_df = df_ready[(df_ready['split'] == 'train') & df_ready['ENCOUNTER_NUMBER'].isin(picked)].copy()


# ===================== STEP 9: feature engineering (same functions for every part) =====================
#   What:  new model inputs built from the raw columns (engineer()):
#          timing       days_to_submit (service -> SUBMIT_DATE; v3: service -> posting), days_left to the filing limit,
#                       past_filing_limit, weekday, weekend, old_service
#          counts/flags number of diagnoses / modifiers, units > 1, no fee schedule, self-referred, supervisor differs
#          codes        code type (CPT / HCPCS), diagnosis group (first 3 characters) and chapter
#          claim        lines / total charges / distinct codes / same-code lines on the claim
#                       (v1/v2: whole claim by CLAIM_ID; v3: the visit, only lines posted on or before -> denial_pipeline)
#          repeat       earlier lines for the same patient, service date and code (duplicates)
#   Why:   these capture known denial causes (late filing, bundling, duplicates, coding) in a form a model can use.
#   Out:   df_fe. Helper columns (dates, DX5-12, ...) are dropped at the end.
def timing_features(d):
    d = d.copy()
    d['days_to_submit'] = (d['SUBMIT_DATE'] - d['DATE_OF_SERVICE']).dt.days
    d['days_left'] = d['TFL_DAYS'] - d['days_to_submit']                       # days left before the filing limit
    d['past_filing_limit'] = (d['days_left'] < 0).astype(int)
    d['old_service'] = (d['DATE_OF_SERVICE'].dt.year < 2025).astype(int)
    d['service_weekday'] = d['DATE_OF_SERVICE'].dt.dayofweek
    d['service_month'] = d['DATE_OF_SERVICE'].dt.month
    d['weekend_service'] = (d['service_weekday'] >= 5).astype(int)
    return d


def count_and_flag_features(d):
    d = d.copy()
    d['n_dx'] = (d[DX_COLS] != 'NONE').sum(axis=1)
    d['n_modifiers'] = (d[MOD_COLS] != 'NONE').sum(axis=1)
    d['has_modifier'] = (d['n_modifiers'] > 0).astype(int)
    d['units_gt_1'] = (d['UNITS'] > 1).astype(int)
    d['no_mcare_fee'] = (d['MCARE_FEE'] == 0).astype(int)
    d['no_mcal_fee'] = (d['MCAL_FEE'] == 0).astype(int)
    d['self_referred'] = (d['ENCOUNTER_REFERRING_PROVIDER'] == d['RENDERING_PROVIDER']).astype(int)
    d['supervisor_differs'] = (d['SUPERVISING_PROVIDER'] != d['RENDERING_PROVIDER']).astype(int)
    return d


def code_level_features(d):
    d = d.copy()
    cb = d['CPT_BASE_CODE_ONLY']
    d['code_type'] = np.select([cb.str.match(r'^\d{5}$'), cb.str.match(r'^G\d{4}$'), cb.str.match(r'^J\d{4}$'),
                                cb.str.match(r'^A\d{4}$')], ['CPT', 'HCPCS_G', 'HCPCS_J', 'HCPCS_A'], 'OTHER')
    d['DX1_cat'] = d['DX1'].str[:3]
    d['DX1_chapter'] = d['DX1'].str[0]
    for c in ['DX2', 'DX3', 'DX4']:
        d[f'{c}_cat'] = d[c].where(d[c] == 'NONE', d[c].str[:3])          # keep 'NONE' as it is
    return d


def claim_context_features(d):
    """Other lines on the same claim (known at submission). Claim = CLAIM_ID, else the encounter.
    v3 (posting): the encounter, lines posted on or before this one (denial_pipeline.claim_context)."""
    if ANCHOR == 'posting':
        return dp.claim_context(d, 'posting')
    d = d.copy()
    claim_key = d['CLAIM_ID'].astype(str).where(d['CLAIM_ID'].notna(), 'ENC_' + d['ENCOUNTER_NUMBER'].astype(str))
    g = d.groupby(claim_key)
    d['claim_lines'] = g['CHARGE_ID'].transform('size')
    d['claim_total_charges'] = g['CHARGES'].transform('sum')
    d['claim_distinct_cpt'] = g['CPT_BASE_CODE_ONLY'].transform('nunique')
    d['claim_same_cpt_lines'] = d.groupby([claim_key, d['CPT_BASE_CODE_ONLY']])['CHARGE_ID'].transform('size')
    return d


def duplicate_features(d):
    """Same patient, same service date, same code: count only copies processed ON OR BEFORE this line."""
    d = d.copy()
    person = d['PERSON_NUMBER'].astype(str).where(d['PERSON_NUMBER'].notna(), 'ENC_' + d['ENCOUNTER_NUMBER'].astype(str))
    key = [person, d['DATE_OF_SERVICE'], d['CPT_BASE_CODE_ONLY']]
    d['prior_same_service_lines'] = d['CHARGE_PROCESS_DATE'].groupby(key).rank(method='max')
    return d


def engineer(d):
    d = duplicate_features(claim_context_features(code_level_features(count_and_flag_features(timing_features(d)))))
    if NCCI:                                          # v4: CMS NCCI bundling + unit limits (denial_pipeline.py)
        d = dp.ncci_features(d)
    return d.drop(columns=[c for c in DROP_AFTER_FEATURES if c in d.columns])


df_fe = engineer(df_ready)
new_feats = ['days_to_submit', 'days_left', 'past_filing_limit', 'old_service', 'service_weekday', 'service_month',
             'weekend_service', 'n_dx', 'n_modifiers', 'has_modifier', 'units_gt_1', 'no_mcare_fee', 'no_mcal_fee',
             'self_referred', 'supervisor_differs', 'code_type', 'DX1_cat', 'DX1_chapter', 'DX2_cat', 'DX3_cat',
             'DX4_cat', 'claim_lines', 'claim_total_charges', 'claim_distinct_cpt', 'claim_same_cpt_lines',
             'prior_same_service_lines'] + (dp.NCCI_COLS if NCCI else [])
print("\nSTEP 9: feature engineering")
print(f"  rows {len(df_fe):,} | columns {df_ready.shape[1]} -> {df_fe.shape[1]} | new features {len(new_feats)} | "
      f"helper columns dropped {len([c for c in DROP_AFTER_FEATURES if c in df_ready.columns])}")
print("  missing in new features:", {k: int(v) for k, v in df_fe[new_feats].isna().sum().items() if v} or 'none')
tr = df_fe[df_fe['split'] == 'train']
summary9 = pd.DataFrame({'mean_or_share': tr[new_feats].select_dtypes('number').mean().round(3),
                         'max': tr[new_feats].select_dtypes('number').max()})
print("  numeric new features on train (mean / max):"); print(summary9.to_string())
print("  denial rate on train by prior_same_service_lines:",
      tr.groupby(tr['prior_same_service_lines'].clip(upper=3))['is_denied'].agg(['size', 'mean']).round(3).to_dict('index'))
print("  denial rate on train by claim_same_cpt_lines > 1:",
      tr.groupby(tr['claim_same_cpt_lines'] > 1)['is_denied'].agg(['size', 'mean']).round(3).to_dict('index'))
print("  code_type on train:", tr['code_type'].value_counts().to_dict())

sample_df = df_fe[(df_fe['split'] == 'train') & df_fe['ENCOUNTER_NUMBER'].isin(picked)].copy()
print(f"  sample_df rebuilt: {len(sample_df):,} lines")


# ===================== STEP 10: encoding and scaling (fit on TRAIN only) =====================
#   What:  turn columns into numbers for the random forest (preprocessor, FIT ON TRAIN ONLY):
#          target encoding for columns with many values (plan, payer, procedure code, diagnosis, provider, facility),
#          one-hot for short lists, log + scaling for money, scaling for counts, flags as they are.
#          CatBoost (Step 13) does not use this: it reads the text columns directly (cb_frame).
#   Out:   X_train / X_valid / X_test (encoded), y_train / y_valid / y_test (targets), preprocessor.
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

df_fe = df_fe.drop(columns=['service_month'])                       # Step 9 decision: test months unseen in train

TARGET_ENC = ['CPT_BASE_CODE_ONLY', 'DX1', 'DX1_cat', 'DX2_cat', 'DX3_cat', 'DX4_cat',
              'PRIMARY_INSURANCE_NAME', 'PRI_PAYER_SUBGROUPING', 'SEC_PAYER_SUBGROUPING',
              'RENDERING_PROVIDER', 'ENCOUNTER_REFERRING_PROVIDER', 'FACILITY_NAME']
ONE_HOT = ['PLACE_OF_SERVICE', 'code_type', 'DX1_chapter', 'SPECIALTY_GROUP', 'PROVIDER_GROUP',
           'FACILITY_COUNTY', 'CAP_FFS', 'PATIENT_GENDER', 'MODIFIER_1', 'MODIFIER_2']
LOG_SCALE = ['CHARGES', 'UNITS', 'MCARE_FEE', 'MCAL_FEE', 'claim_total_charges']
SCALE = ['PATIENT_AGE', 'TFL_DAYS', 'days_to_submit', 'days_left', 'n_dx', 'n_modifiers', 'claim_lines',
         'claim_distinct_cpt', 'claim_same_cpt_lines', 'prior_same_service_lines', 'service_weekday']
FLAGS = ['past_filing_limit', 'old_service', 'weekend_service', 'has_modifier', 'units_gt_1', 'no_mcare_fee',
         'no_mcal_fee', 'self_referred', 'supervisor_differs', 'has_secondary']
if NCCI:                                                              # v4: NCCI inputs (Step 9)
    SCALE = SCALE + dp.NCCI_SCALE
    FLAGS = FLAGS + dp.NCCI_FLAGS
NOT_INPUTS = ['CHARGE_ID', 'CLAIM_ID', 'ENCOUNTER_NUMBER', 'PERSON_NUMBER', 'SUBMIT_DATE', 'is_denied', 'split',
              'DX2', 'DX3', 'DX4']                                    # keys, target, raw DX2-4 (replaced by categories)

used = set(TARGET_ENC + ONE_HOT + LOG_SCALE + SCALE + FLAGS + NOT_INPUTS)
leftover = [c for c in df_fe.columns if c not in used and not c.startswith(('LBL_', 'FLT_'))]
print("\nSTEP 10: encoding and scaling")
print("  columns not assigned to any group (should be empty):", leftover)

preprocessor = ColumnTransformer([
    ('target', TargetEncoder(target_type='binary', smooth='auto', cv=5, shuffle=True, random_state=42), TARGET_ENC),
    ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.005, sparse_output=False), ONE_HOT),
    ('log', Pipeline([('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                      ('scale', StandardScaler())]), LOG_SCALE),
    ('scale', StandardScaler(), SCALE),
    ('flags', 'passthrough', FLAGS),
], remainder='drop', verbose_feature_names_out=False)

parts = {p: df_fe[df_fe['split'] == p] for p in ['train', 'valid', 'test']}
X_cols = TARGET_ENC + ONE_HOT + LOG_SCALE + SCALE + FLAGS
X_train = preprocessor.fit_transform(parts['train'][X_cols], parts['train']['is_denied'])   # cross-fitted target encoding
X_valid = preprocessor.transform(parts['valid'][X_cols])
X_test = preprocessor.transform(parts['test'][X_cols])
feature_names = preprocessor.get_feature_names_out()
y_train, y_valid, y_test = (parts[p]['is_denied'].to_numpy() for p in ['train', 'valid', 'test'])

print(f"  input columns {len(X_cols)} -> encoded features {len(feature_names)}")
print(f"  X_train {X_train.shape} | X_valid {X_valid.shape} | X_test {X_test.shape}")
print(f"  NaN left: train {np.isnan(X_train).sum()} | valid {np.isnan(X_valid).sum()} | test {np.isnan(X_test).sum()}")
onehot_names = [f for f in feature_names if any(f.startswith(c + '_') for c in ONE_HOT)]
print(f"  one-hot columns: {len(onehot_names)} (incl. 'infrequent' groups: {sum('infrequent' in f for f in onehot_names)})")
te = pd.DataFrame(X_train[:, :len(TARGET_ENC)], columns=TARGET_ENC)
print("  target-encoded values on train (min / mean / max):")
print(te.agg(['min', 'mean', 'max']).T.round(3).to_string())


# ===================== STEP 11: baseline models (train on X_train, score on X_valid) =====================
#   What:  first models (dummy, logistic regression, random forest, LightGBM, XGBoost), train -> validation.
#   Note:  RUN_BASELINES = False: only the saved v1 table (figures/step11_baselines.csv) is printed, nothing is trained.
import time
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


def scores(y, p):
    top = p >= np.quantile(p, 0.90)                                  # the riskiest 10% of lines
    prec, rec, _ = precision_recall_curve(y, p)
    f1 = (2 * prec * rec / np.clip(prec + rec, 1e-12, None)).max()
    return {'pr_auc': average_precision_score(y, p), 'roc_auc': roc_auc_score(y, p),
            'recall_top10': y[top].sum() / y.sum(), 'precision_top10': y[top].mean(), 'best_f1': f1}


baselines = {
    'Dummy (stratified)': DummyClassifier(strategy='stratified', random_state=42),
    'Logistic regression': LogisticRegression(max_iter=2000, C=1.0),
    'Random forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
    'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
    'XGBoost': XGBClassifier(tree_method='hist', random_state=42, n_jobs=-1, eval_metric='logloss'),
}
RUN_BASELINES = False          # Step 11 results are saved in figures/step11_baselines.csv; set True to re-run
if RUN_BASELINES:
    results11, fitted = [], {}
    print(f"\nSTEP 11: baselines | valid denial rate {y_valid.mean():.3f} (= PR-AUC of a random model)")
    for name, model in baselines.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        p_tr, p_va = model.predict_proba(X_train)[:, 1], model.predict_proba(X_valid)[:, 1]
        sv = scores(y_valid, p_va)
        results11.append({'model': name, 'train_pr_auc': average_precision_score(y_train, p_tr), **{f'valid_{k}': v for k, v in sv.items()},
                          'seconds': time.time() - t0})
        fitted[name] = model
        print(f"  {name:20} valid PR-AUC {sv['pr_auc']:.3f} | ROC-AUC {sv['roc_auc']:.3f} | "
              f"top-10% recall {sv['recall_top10']:.1%} | train PR-AUC {results11[-1]['train_pr_auc']:.3f} | {time.time() - t0:.0f}s")

    table11 = pd.DataFrame(results11).set_index('model').round(3)
    table11['train_valid_gap'] = (table11['train_pr_auc'] - table11['valid_pr_auc']).round(3)
    print(); print(table11.to_string())
    table11.to_csv(os.path.join(FIG_DIR, 'step11_baselines.csv'))

    # which features does the default LightGBM rely on most? (share of total gain)
    imp = pd.Series(fitted['LightGBM'].booster_.feature_importance('gain'), index=feature_names)
    print("\n  LightGBM top 15 features (share of gain):")
    print((imp / imp.sum()).sort_values(ascending=False).head(15).round(3).to_string())
else:
    table11 = pd.read_csv(os.path.join(BASE_FIG_DIR, 'step11_baselines.csv'), index_col='model')
    best11 = table11['valid_pr_auc'].max()
    print(f"\nSTEP 11: baselines loaded from figures/step11_baselines.csv (best valid PR-AUC {best11:.3f})")


# ===================== STEP 12: hyperparameter tuning =====================
#   What:  tuning (random search, time-ordered folds) and experiments: 12b early stopping, payer x CPT encoding,
#          neural network, ensembles; 12c CatBoost with native categories.
#   Note:  RUN_EXPERIMENTS = False: all skipped. Their outcome (best settings, figures/step12_best_params.json) is
#          reused by Step 13 in every run. 12b found payer x CPT target encoding added nothing.
import json
from sklearn.model_selection import RandomizedSearchCV

# the training sample (same encounters as sample_df), in encoded form
train_rows = parts['train']
in_sample = train_rows['ENCOUNTER_NUMBER'].isin(picked).to_numpy()
X_s, y_s = X_train[in_sample], y_train[in_sample]
month_s = (train_rows.groupby('ENCOUNTER_NUMBER')['SUBMIT_DATE'].transform('min')
                     .dt.to_period('M').to_numpy())[in_sample]

# time-ordered folds: train on earlier months, check on the next month (expanding window)
months_sorted = sorted(pd.unique(month_s))
time_folds = [(np.where(np.isin(month_s, months_sorted[:i]))[0], np.where(month_s == months_sorted[i])[0])
              for i in range(4, len(months_sorted))]                       # check on May, Jun, Jul, Aug
print(f"\nSTEP 12: tuning on the training sample: {X_s.shape[0]:,} lines | {len(time_folds)} time-ordered folds "
      f"(check months: {[str(months_sorted[i]) for i in range(4, len(months_sorted))]})")

search_spaces = {
    'LightGBM': (LGBMClassifier(subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1), {
        'n_estimators': [300, 600, 1000], 'learning_rate': [0.03, 0.05, 0.1],
        'num_leaves': [31, 63, 127, 255], 'min_child_samples': [20, 50, 100, 200],
        'subsample': [0.7, 0.9, 1.0], 'colsample_bytree': [0.5, 0.7, 0.9], 'reg_lambda': [0, 1, 5, 10]}, 12),
    'XGBoost': (XGBClassifier(tree_method='hist', random_state=42, n_jobs=-1, eval_metric='logloss'), {
        'n_estimators': [300, 600, 1000], 'learning_rate': [0.03, 0.05, 0.1],
        'max_depth': [4, 6, 8, 10], 'min_child_weight': [1, 5, 10, 20],
        'subsample': [0.7, 0.9, 1.0], 'colsample_bytree': [0.5, 0.7, 0.9], 'reg_lambda': [1, 5, 10]}, 12),
    'Random forest': (RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42), {
        'max_depth': [12, 16, 20, None], 'min_samples_leaf': [5, 10, 20, 50],
        'max_features': ['sqrt', 0.2, 0.3]}, 6),
}

RUN_EXPERIMENTS = False        # Steps 12 / 12b / 12c (refits, MLP, CatBoost tests): results saved in figures/step12*.csv
if RUN_EXPERIMENTS:
    RUN_TUNING = False             # search results saved in figures/step12_*.{csv,json}; set True to search again
    if RUN_TUNING:
        best_params, results12, tuned = {}, [], {}
        for name, (model, space, n_iter) in search_spaces.items():
            t0 = time.time()
            search = RandomizedSearchCV(model, space, n_iter=n_iter, scoring='average_precision', cv=time_folds,
                                        random_state=42, n_jobs=1, refit=False)
            search.fit(X_s, y_s)
            best_params[name] = search.best_params_
            cv_best = search.best_score_
            # refit the best setting on the FULL training part, score on validation
            final = clone_model = type(model)(**{**model.get_params(), **search.best_params_})
            final.fit(X_train, y_train)
            p_tr, p_va = final.predict_proba(X_train)[:, 1], final.predict_proba(X_valid)[:, 1]
            sv = scores(y_valid, p_va)
            tuned[name] = final
            results12.append({'model': name, 'cv_pr_auc': cv_best, 'train_pr_auc': average_precision_score(y_train, p_tr),
                              **{f'valid_{k}': v for k, v in sv.items()}, 'minutes': (time.time() - t0) / 60})
            print(f"  {name:14} CV PR-AUC {cv_best:.3f} | valid PR-AUC {sv['pr_auc']:.3f} | top-10% recall {sv['recall_top10']:.1%} | "
                  f"train {results12[-1]['train_pr_auc']:.3f} | {(time.time() - t0) / 60:.1f} min")
            print(f"    best settings: {search.best_params_}")

        table12 = pd.DataFrame(results12).set_index('model').round(3)
        table12['train_valid_gap'] = (table12['train_pr_auc'] - table12['valid_pr_auc']).round(3)
        table12['baseline_valid_pr_auc'] = table11['valid_pr_auc'].reindex(table12.index)
        table12['change'] = (table12['valid_pr_auc'] - table12['baseline_valid_pr_auc']).round(3)
        print(); print(table12.to_string())
        table12.to_csv(os.path.join(FIG_DIR, 'step12_tuned.csv'))
        with open(os.path.join(FIG_DIR, 'step12_best_params.json'), 'w') as f:
            json.dump({k: {kk: (vv if not isinstance(vv, np.generic) else vv.item()) for kk, vv in v.items()}
                       for k, v in best_params.items()}, f, indent=2)
        print("  saved figures/step12_tuned.csv and figures/step12_best_params.json")

    else:
        # reuse the saved best settings: refit each tuned model on the full training part (minutes, not ~40 min)
        with open(os.path.join(FIG_DIR, 'step12_best_params.json')) as f:
            best_params = json.load(f)
        table12 = pd.read_csv(os.path.join(FIG_DIR, 'step12_tuned.csv'), index_col='model')
        tuned = {}
        for name, (model, _, _) in search_spaces.items():
            t0 = time.time()
            tuned[name] = type(model)(**{**model.get_params(), **best_params[name]}).fit(X_train, y_train)
            print(f"  refitted tuned {name} from saved settings ({(time.time() - t0) / 60:.1f} min)")
        print("STEP 12: tuned models rebuilt; saved valid PR-AUC:", table12['valid_pr_auc'].to_dict())


    # ===================== STEP 12b: improvement experiments (scored on validation) =====================
    import lightgbm as lgb
    from sklearn.neural_network import MLPClassifier

    cands = {}                                                     # name -> validation probabilities
    for name, m in tuned.items():
        cands[f'{name} (tuned)'] = m.predict_proba(X_valid)[:, 1]

    # 1. LightGBM with early stopping (many trees, stop when validation PR-AUC stops improving)
    t0 = time.time()
    lgb_params = {**best_params['LightGBM'], 'n_estimators': 3000}
    lgb_es = LGBMClassifier(subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1, **lgb_params)
    lgb_es.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric='average_precision',
               callbacks=[lgb.early_stopping(150, verbose=False)])
    cands['LightGBM early stopping'] = lgb_es.predict_proba(X_valid)[:, 1]
    print(f"\nSTEP 12b-1: LightGBM early stopping: best trees {lgb_es.best_iteration_} | "
          f"valid PR-AUC {average_precision_score(y_valid, cands['LightGBM early stopping']):.3f} | {(time.time() - t0) / 60:.1f} min")

    # 2. payer x procedure code combinations, target-encoded (fit on train, cross-fitted) and appended
    def payer_cpt(d):
        return pd.DataFrame({'SUBGROUP_x_CPT': d['PRI_PAYER_SUBGROUPING'] + '|' + d['CPT_BASE_CODE_ONLY'],
                             'PLAN_x_CPT': d['PRIMARY_INSURANCE_NAME'] + '|' + d['CPT_BASE_CODE_ONLY']})

    combo_enc = TargetEncoder(target_type='binary', smooth='auto', cv=5, shuffle=True, random_state=42)
    C_train = combo_enc.fit_transform(payer_cpt(parts['train']), y_train)
    X_train2 = np.hstack([X_train, C_train])
    X_valid2 = np.hstack([X_valid, combo_enc.transform(payer_cpt(parts['valid']))])
    X_test2 = np.hstack([X_test, combo_enc.transform(payer_cpt(parts['test']))])
    feature_names2 = list(feature_names) + ['SUBGROUP_x_CPT', 'PLAN_x_CPT']
    t0 = time.time()
    lgb_es2 = LGBMClassifier(subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1, **lgb_params)
    lgb_es2.fit(X_train2, y_train, eval_set=[(X_valid2, y_valid)], eval_metric='average_precision',
                callbacks=[lgb.early_stopping(150, verbose=False)])
    cands['LightGBM ES + payer x CPT'] = lgb_es2.predict_proba(X_valid2)[:, 1]
    print(f"STEP 12b-2: + payer x CPT: {payer_cpt(parts['train']).nunique().to_dict()} combinations | best trees "
          f"{lgb_es2.best_iteration_} | valid PR-AUC {average_precision_score(y_valid, cands['LightGBM ES + payer x CPT']):.3f} | "
          f"{(time.time() - t0) / 60:.1f} min")

    # 3. MLP (neural network) on the same encoded features (already scaled)
    t0 = time.time()
    use_combo = average_precision_score(y_valid, cands['LightGBM ES + payer x CPT']) > \
                average_precision_score(y_valid, cands['LightGBM early stopping'])
    Xm_train, Xm_valid = (X_train2, X_valid2) if use_combo else (X_train, X_valid)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=512, learning_rate_init=1e-3,
                        max_iter=60, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=42)
    mlp.fit(Xm_train, y_train)
    cands['MLP (128, 64)'] = mlp.predict_proba(Xm_valid)[:, 1]
    print(f"STEP 12b-3: MLP: {mlp.n_iter_} epochs | features {'with' if use_combo else 'without'} payer x CPT | "
          f"valid PR-AUC {average_precision_score(y_valid, cands['MLP (128, 64)']):.3f} | train PR-AUC "
          f"{average_precision_score(y_train, mlp.predict_proba(Xm_train)[:, 1]):.3f} | {(time.time() - t0) / 60:.1f} min")

    # 4. simple ensembles: average of probabilities
    best_lgb = 'LightGBM ES + payer x CPT' if use_combo else 'LightGBM early stopping'
    ens = {
        'Ensemble: best LightGBM + RF': [best_lgb, 'Random forest (tuned)'],
        'Ensemble: best LightGBM + RF + XGB': [best_lgb, 'Random forest (tuned)', 'XGBoost (tuned)'],
        'Ensemble: best LightGBM + RF + MLP': [best_lgb, 'Random forest (tuned)', 'MLP (128, 64)'],
        'Ensemble: all': [best_lgb, 'Random forest (tuned)', 'XGBoost (tuned)', 'MLP (128, 64)'],
    }
    for name, members in ens.items():
        cands[name] = np.mean([cands[m] for m in members], axis=0)

    table12b = pd.DataFrame({name: scores(y_valid, p) for name, p in cands.items()}).T.round(3)
    table12b = table12b.sort_values('pr_auc', ascending=False)
    print("\nSTEP 12b: all candidates on validation (sorted by PR-AUC)")
    print(table12b.to_string())
    table12b.to_csv(os.path.join(FIG_DIR, 'step12b_candidates.csv'))
    print("  saved figures/step12b_candidates.csv")


    # ===================== STEP 12c: CatBoost with native categorical features =====================
    from catboost import CatBoostClassifier, Pool

    CB_CAT = TARGET_ENC + ONE_HOT                                 # raw codes as text; CatBoost encodes them itself
    CB_NUM = LOG_SCALE + SCALE + FLAGS                             # raw numbers (trees need no scaling)


    def cb_frame(d):
        x = d[CB_CAT + CB_NUM].copy()
        x[CB_CAT] = x[CB_CAT].fillna('NONE').astype(str)
        return x


    pool_train = Pool(cb_frame(parts['train']), y_train, cat_features=CB_CAT)
    pool_valid = Pool(cb_frame(parts['valid']), y_valid, cat_features=CB_CAT)

    t0 = time.time()
    cat_model = CatBoostClassifier(iterations=3000, learning_rate=0.08, depth=8, loss_function='Logloss',
                                   eval_metric='PRAUC', od_type='Iter', od_wait=150, max_ctr_complexity=2,
                                   random_seed=42, thread_count=-1, verbose=500)
    cat_model.fit(pool_train, eval_set=pool_valid, use_best_model=True)
    cands['CatBoost (native categoricals)'] = cat_model.predict_proba(pool_valid)[:, 1]
    p_tr_cat = cat_model.predict_proba(pool_train)[:, 1]
    print(f"\nSTEP 12c: CatBoost: best iteration {cat_model.get_best_iteration()} | valid PR-AUC "
          f"{average_precision_score(y_valid, cands['CatBoost (native categoricals)']):.3f} | train PR-AUC "
          f"{average_precision_score(y_train, p_tr_cat):.3f} | {(time.time() - t0) / 60:.1f} min")

    for name, members in {'Ensemble: CatBoost + RF': ['CatBoost (native categoricals)', 'Random forest (tuned)'],
                          'Ensemble: CatBoost + RF + LightGBM ES': ['CatBoost (native categoricals)', 'Random forest (tuned)',
                                                                    'LightGBM early stopping'],
                          'Ensemble: CatBoost + RF + XGB + LightGBM ES': ['CatBoost (native categoricals)', 'Random forest (tuned)',
                                                                          'XGBoost (tuned)', 'LightGBM early stopping']}.items():
        cands[name] = np.mean([cands[m] for m in members], axis=0)

    table12c = pd.DataFrame({name: scores(y_valid, p) for name, p in cands.items()}).T.round(3).sort_values('pr_auc', ascending=False)
    print("\nSTEP 12c: all candidates on validation (sorted by PR-AUC)")
    print(table12c.to_string())
    table12c.to_csv(os.path.join(FIG_DIR, 'step12c_candidates.csv'))

    cat_imp = pd.Series(cat_model.get_feature_importance(pool_train), index=CB_CAT + CB_NUM)
    print("\n  CatBoost top 15 features (importance %):")
    print(cat_imp.sort_values(ascending=False).head(15).round(1).to_string())


# ===================== STEP 13: FINAL MODEL = average of CatBoost + tuned random forest =====================
#   What:  THE STAGE 1 MODEL = average of CatBoost (native categories, 1,324 trees) and the tuned random forest,
#          trained on the TRAIN part. Validation and test predictions are saved (final_predictions.npz).
#   Saved: final_catboost.cbm, final_random_forest.joblib, preprocessor.joblib in artifacts/<tag>/.
#   Note:  if these files exist and the labels did not change, they are LOADED, not retrained (saves ~2 hours).
#          RETRAIN_FINAL = True forces a retrain.
import joblib
from catboost import CatBoostClassifier, Pool

ART_DIR = os.path.join(HERE, 'artifacts', RUN_TAG)             # git-ignored: models and line-level predictions
os.makedirs(ART_DIR, exist_ok=True)
RETRAIN_FINAL = False                                          # True = train again even if saved files exist
CB_CAT = TARGET_ENC + ONE_HOT
CB_NUM = LOG_SCALE + SCALE + FLAGS
CAT_ITERATIONS = 1324                                          # best iteration found in Step 12c


def cb_frame(d):
    x = d[CB_CAT + CB_NUM].copy()
    x[CB_CAT] = x[CB_CAT].fillna('NONE').astype(str)
    return x


pred_file = os.path.join(ART_DIR, 'final_predictions.npz')
labels_changed = False
if os.path.exists(pred_file):
    _saved = np.load(pred_file)
    labels_changed = ('n_denied_valid' not in _saved.files or int(_saved['n_denied_valid']) != int(y_valid.sum())
                      or int(_saved['n_denied_test']) != int(y_test.sum()))
    if labels_changed:
        print("STEP 13: the target has changed since the models were saved -> retraining")
if RETRAIN_FINAL or labels_changed or not os.path.exists(pred_file):
    t0 = time.time()
    with open(os.path.join(BASE_FIG_DIR, 'step12_best_params.json')) as f:   # tuned once (Step 12), reused by v2
        rf_params = json.load(f)['Random forest']
    rf_final = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42, **rf_params).fit(X_train, y_train)
    cat_final = CatBoostClassifier(iterations=CAT_ITERATIONS, learning_rate=0.08, depth=8, loss_function='Logloss',
                                   max_ctr_complexity=2, random_seed=42, thread_count=-1, verbose=0)
    cat_final.fit(Pool(cb_frame(parts['train']), y_train, cat_features=CB_CAT))
    preds = {}
    for part, X in [('valid', X_valid), ('test', X_test)]:
        p_rf = rf_final.predict_proba(X)[:, 1]
        p_cat = cat_final.predict_proba(Pool(cb_frame(parts[part]), cat_features=CB_CAT))[:, 1]
        preds[f'{part}_rf'], preds[f'{part}_cat'] = p_rf, p_cat
    np.savez(pred_file, **preds, valid_index=parts['valid'].index.to_numpy(), test_index=parts['test'].index.to_numpy(),
             n_denied_valid=int(y_valid.sum()), n_denied_test=int(y_test.sum()))
    joblib.dump(rf_final, os.path.join(ART_DIR, 'final_random_forest.joblib'), compress=3)
    cat_final.save_model(os.path.join(ART_DIR, 'final_catboost.cbm'))
    joblib.dump(preprocessor, os.path.join(ART_DIR, 'preprocessor.joblib'))
    print(f"\nSTEP 13: final models trained and saved to artifacts/ ({(time.time() - t0) / 60:.1f} min)")
else:
    print("\nSTEP 13: final predictions loaded from artifacts/final_predictions.npz")
saved = np.load(pred_file)
p_valid = (saved['valid_rf'] + saved['valid_cat']) / 2            # the final model: simple average
p_test = (saved['test_rf'] + saved['test_cat']) / 2
print(f"  final model on validation: PR-AUC {average_precision_score(y_valid, p_valid):.3f} | "
      f"ROC-AUC {roc_auc_score(y_valid, p_valid):.3f}   (test kept closed until Step 15)")


# ===================== STEP 14: error analysis and threshold (VALIDATION only) =====================
#   What:  VALIDATION only: precision / recall by threshold and by review capacity, the best-F1 threshold, where the
#          model is strong / weak (payer, place of service, code type, specialty), recall by denial category.
#   Why:   choose the threshold and understand the errors without touching the test months.
#   Out:   printed tables + figures/<tag>/step14_operating_points.csv.
from sklearn.metrics import confusion_matrix

v = parts['valid'].copy()
v['p'] = p_valid
n_v, n_den, base_v = len(v), int(v['is_denied'].sum()), v['is_denied'].mean()
den_dollars = v.loc[v['is_denied'] == 1, 'CHARGES'].sum()
print(f"\nSTEP 14: validation {n_v:,} lines, {n_den:,} denied ({base_v:.1%}), denied charges ${den_dollars:,.0f}")

# 14a. operating points: review capacity (top x% of lines) and probability thresholds
rows = []
for kind, values in [('review top %', [5, 10, 15, 20, 30]), ('probability >=', [0.3, 0.4, 0.5, 0.6, 0.7])]:
    for val in values:
        thr = np.quantile(v['p'], 1 - val / 100) if kind == 'review top %' else val
        flag = v['p'] >= thr
        tp = int((flag & (v['is_denied'] == 1)).sum())
        rows.append({'rule': f'{kind} {val}', 'threshold': round(float(thr), 3), 'lines_flagged': int(flag.sum()),
                     'share_flagged_%': round(flag.mean() * 100, 1), 'precision': round(tp / max(flag.sum(), 1), 3),
                     'recall': round(tp / n_den, 3), 'denied_$_caught_%': round(
                         v.loc[flag & (v['is_denied'] == 1), 'CHARGES'].sum() / den_dollars * 100, 1)})
ops = pd.DataFrame(rows)
print("\n14a. operating points (validation):"); print(ops.to_string(index=False))
ops.to_csv(os.path.join(FIG_DIR, 'step14_operating_points.csv'), index=False)

prec, rec, thr_pr = precision_recall_curve(v['is_denied'], v['p'])
f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
best_thr = float(thr_pr[np.nanargmax(f1[:-1])])
v['flag'] = (v['p'] >= best_thr).astype(int)
tn, fp, fn, tp = confusion_matrix(v['is_denied'], v['flag']).ravel()
print(f"\n14b. best-F1 threshold {best_thr:.3f}: flags {v['flag'].mean():.1%} of lines | precision {tp / (tp + fp):.3f} | "
      f"recall {tp / (tp + fn):.3f} | F1 {f1.max():.3f}")
print(f"     confusion matrix: TN {tn:,} | FP {fp:,} | FN {fn:,} | TP {tp:,}")


# 14c. where the model is strong / weak (at the best-F1 threshold), groups with >= 300 lines
def by_group(col, top=10, min_lines=300):
    g = v.groupby(col).apply(lambda x: pd.Series({
        'lines': len(x), 'denial_rate': x['is_denied'].mean(),
        'recall': x.loc[x['is_denied'] == 1, 'flag'].mean() if x['is_denied'].sum() else np.nan,
        'precision': x.loc[x['flag'] == 1, 'is_denied'].mean() if x['flag'].sum() else np.nan,
        'pr_auc': average_precision_score(x['is_denied'], x['p']) if 0 < x['is_denied'].sum() < len(x) else np.nan}))
    return g[g['lines'] >= min_lines].sort_values('lines', ascending=False).head(top).round(3)


for col in ['PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE', 'code_type', 'SPECIALTY_GROUP']:
    print(f"\n14c. by {col} (largest groups):"); print(by_group(col).to_string())

# 14d. which denial types are caught? (denied lines only)
d_only = v[v['is_denied'] == 1].copy()
d_only['category'] = d_only['LBL_DENIAL_CATEGORY'].fillna('(missing)').str.split(',').str[0].str.strip()
cat_tab = d_only.groupby('category')['flag'].agg(['size', 'mean']).rename(columns={'size': 'denied_lines', 'mean': 'recall'})
print("\n14d. recall by denial category (first listed category; top 12 by volume):")
print(cat_tab.sort_values('denied_lines', ascending=False).head(12).round(3).to_string())
ptd = d_only.groupby('LBL_PAID_THEN_DENIED')['flag'].agg(['size', 'mean']).rename(index={0: 'denied first', 1: 'paid, then denied'})
print("\n14e. paid-then-denied vs denied first (recall):"); print(ptd.rename(columns={'size': 'lines', 'mean': 'recall'}).round(3).to_string())


# ===================== STEP 15: the ONE-TIME test check (Nov 2025 - Jan 2026, never used before) =====================
#   What:  the one-time test check at THRESHOLD = 0.60 (chosen in Step 14): PR-AUC, precision, recall, by month.
#   Why:   an honest score on months never used for any decision.
#   Out:   printed results + figures/<tag>/step15_test_thresholds.csv.
THRESHOLD = 0.60                                               # chosen in Step 14 (2026-12-08): precision first

t = parts['test'].copy()
t['p'] = p_test
t['flag'] = (t['p'] >= THRESHOLD).astype(int)
n_t, n_den_t = len(t), int(t['is_denied'].sum())
den_dollars_t = t.loc[t['is_denied'] == 1, 'CHARGES'].sum()
tn, fp, fn, tp = confusion_matrix(t['is_denied'], t['flag']).ravel()
print(f"\nSTEP 15: TEST {n_t:,} lines, {n_den_t:,} denied ({t['is_denied'].mean():.1%}), denied charges ${den_dollars_t:,.0f}")
print(f"  PR-AUC {average_precision_score(t['is_denied'], t['p']):.3f} (valid {average_precision_score(y_valid, p_valid):.3f}) | "
      f"ROC-AUC {roc_auc_score(t['is_denied'], t['p']):.3f} (valid {roc_auc_score(y_valid, p_valid):.3f})")
print(f"  at threshold {THRESHOLD}: flags {t['flag'].mean():.1%} of lines | precision {tp / (tp + fp):.3f} | "
      f"recall {tp / (tp + fn):.3f} | denied $ caught {t.loc[(t['flag'] == 1) & (t['is_denied'] == 1), 'CHARGES'].sum() / den_dollars_t:.1%}")
print(f"  confusion matrix: TN {tn:,} | FP {fp:,} | FN {fn:,} | TP {tp:,}")
rows15 = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    f_ = t['p'] >= thr
    tp_ = int((f_ & (t['is_denied'] == 1)).sum())
    rows15.append({'threshold': thr, 'share_flagged_%': round(f_.mean() * 100, 1), 'precision': round(tp_ / max(f_.sum(), 1), 3),
                   'recall': round(tp_ / n_den_t, 3),
                   'denied_$_caught_%': round(t.loc[f_ & (t['is_denied'] == 1), 'CHARGES'].sum() / den_dollars_t * 100, 1)})
print("  all thresholds on test:"); print(pd.DataFrame(rows15).to_string(index=False))
by_month = t.groupby(t['SUBMIT_DATE'].dt.to_period('M')).apply(lambda x: pd.Series({
    'lines': len(x), 'denial_rate': x['is_denied'].mean(), 'pr_auc': average_precision_score(x['is_denied'], x['p']),
    'precision': x.loc[x['flag'] == 1, 'is_denied'].mean(), 'recall': x.loc[x['is_denied'] == 1, 'flag'].mean()}))
print("  by submission month:"); print(by_month.round(3).to_string())
pd.DataFrame(rows15).to_csv(os.path.join(FIG_DIR, 'step15_test_thresholds.csv'), index=False)


# ===================== STEP 15b: SHAP drivers (why a line is flagged), from the CatBoost half of the model =====================
#   What:  for each flagged test line, the 3 inputs that raised its risk most (SHAP, from the CatBoost half), and the
#          overall importance on a 20,000-line sample.
#   Out:   artifacts/<tag>/test_flagged_drivers.csv (dashboard "Why it looks risky"); figures/<tag>/step15_shap_global.*
cat_final = CatBoostClassifier()
cat_final.load_model(os.path.join(ART_DIR, 'final_catboost.cbm'))
feat_cb = CB_CAT + CB_NUM

flagged = t[t['flag'] == 1]
t0 = time.time()
shap_vals = cat_final.get_feature_importance(Pool(cb_frame(flagged), cat_features=CB_CAT), type='ShapValues')
contrib = pd.DataFrame(shap_vals[:, :-1], columns=feat_cb, index=flagged.index)      # last column = base value
print(f"\nSTEP 15b: SHAP for {len(flagged):,} flagged test lines ({(time.time() - t0) / 60:.1f} min)")


def top_drivers(i, k=3):
    row = contrib.loc[i]
    top = row[row > 0].sort_values(ascending=False).head(k)
    return '; '.join(f"{c} = {flagged.at[i, c]} (+{v:.2f})" for c, v in top.items())


drivers = pd.Series({i: top_drivers(i) for i in flagged.index}, name='top_3_drivers')
pd.DataFrame({'CHARGE_ID': flagged['CHARGE_ID'], 'p': flagged['p'].round(3), 'is_denied': flagged['is_denied'],
              'top_3_drivers': drivers}).to_csv(os.path.join(ART_DIR, 'test_flagged_drivers.csv'), index=False)
print("  saved artifacts/test_flagged_drivers.csv (line level, git-ignored)")

# history table for the dashboard (decision 2026-12-11: ONE model for history + work queue): every validation and test
# line of THIS run with its outcome, risk and flag -> artifacts/<tag>/results_table.pkl (was build_results_table.py)
_cols = ['CHARGE_ID', 'SUBMIT_DATE', 'FACILITY_NAME', 'RENDERING_PROVIDER', 'PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE',
         'SPECIALTY_GROUP', 'PROVIDER_GROUP', 'CPT_BASE_CODE_ONLY', 'code_type', 'CHARGES', 'is_denied']
_hist = pd.concat([parts[_p][_cols].assign(split=_p, p=_pp) for _p, _pp in [('valid', p_valid), ('test', p_test)]])
_hist['flag'] = (_hist['p'] >= THRESHOLD).astype(int)
_hist['month'] = _hist['SUBMIT_DATE'].dt.to_period('M').astype(str)
_hist.to_pickle(os.path.join(ART_DIR, 'results_table.pkl'))
print(f"  saved results_table.pkl for the dashboard history: {len(_hist):,} validation + test lines")
del _hist

# which features drive flags most often, and overall (mean |SHAP|) on a sample of all test lines
first_driver = contrib.idxmax(axis=1).value_counts(normalize=True).head(12) * 100
print("  most common FIRST driver of a flag (% of flagged lines):"); print(first_driver.round(1).to_string())
smp = t.sample(n=min(20000, len(t)), random_state=42)
sv_all = cat_final.get_feature_importance(Pool(cb_frame(smp), cat_features=CB_CAT), type='ShapValues')[:, :-1]
glob = pd.Series(np.abs(sv_all).mean(axis=0), index=feat_cb).sort_values(ascending=False)
print("  global importance, mean |SHAP| (20,000 test lines), top 15:"); print(glob.head(15).round(3).to_string())
glob.to_csv(os.path.join(FIG_DIR, 'step15_shap_global.csv'))
fig, ax = plt.subplots(figsize=(8, 6))
glob.head(20)[::-1].plot.barh(ax=ax, color='#2a78d6')
ax.set_title('Step 15b: global importance (mean |SHAP|, CatBoost, test sample)', loc='left', fontweight='bold', fontsize=10)
ax.set_xlabel('mean |SHAP| (log-odds)'); plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'step15_shap_global.png'), dpi=110); plt.close(fig)
print("  three example explanations (no IDs):")
for i in flagged.sort_values('p', ascending=False).index[[0, len(flagged) // 2, -1]]:
    print(f"    p={flagged.at[i, 'p']:.2f}, denied={flagged.at[i, 'is_denied']}: {drivers[i]}")


# free memory before Stage 2: the v2 run (866k lines) reached 9.4 GB on a 16 GB laptop and was paged to disk,
# which made Stage 2 CatBoost ~4x slower (2026-12-10). None of these are used after Stage 1.
import gc
train_ids = df['CHARGE_ID']                                 # Step 18: never score a line the model was trained on
for _name in ['X_train', 'X_valid', 'X_test', 'X_s', 'y_s', 'train_df', 'sample_df', 'df_ready', 'df', 'tr',
              'train_rows', 'parts', 'smp', 'sv_all', 'shap_vals', 'contrib', 'train_part', 'eda', 'num', 'txt', 's',
              'before', 'te', 'claims']:
    globals().pop(_name, None)
gc.collect()

RUN_STAGE2 = os.environ.get('RUN_STAGE2', '1') == '1'   # set RUN_STAGE2=0 to stop after Stage 1 (e.g. for the app data)
if RUN_STAGE2:
    # ===================== STAGE 2 / STEP 16a-b: denied lines and their categories =====================
    #   STAGE 2 = "if this line is denied, WHY?" (11 root-cause classes). Runs when RUN_STAGE2 = 1 (the default).
    #   What:  16a-b: the denied lines and their raw denial categories / reason codes (checks and counts only).
    den2 = df_fe[df_fe['is_denied'] == 1].copy()
    print(f"\nSTEP 16a: denied lines {len(den2):,} | by split: {den2['split'].value_counts().reindex(['train', 'valid', 'test']).to_dict()}")

    cat_raw = den2['LBL_DENIAL_CATEGORY']
    multi = cat_raw.fillna('').str.contains(',')
    den2['cat_first'] = cat_raw.str.split(',').str[0].str.strip()
    den2['n_categories'] = cat_raw.fillna('').str.split(',').map(lambda x: len([c for c in x if c.strip()]))
    print(f"STEP 16b: LBL_DENIAL_CATEGORY missing {cat_raw.isna().mean():.1%} | distinct raw values {cat_raw.nunique()} | "
          f"lines listing several categories {multi.mean():.1%} | distinct first categories {den2['cat_first'].nunique()}")
    print("  number of categories listed per line:", den2['n_categories'].value_counts().sort_index().to_dict())

    fc = den2['cat_first'].fillna('(missing)').value_counts()
    print("\n  first category: lines and share (top 25):")
    print(pd.DataFrame({'lines': fc, 'share_%': (fc / len(den2) * 100).round(1)}).head(25).to_string())
    print(f"  first categories with < 100 lines: {(fc < 100).sum()} ({fc[fc < 100].sum() / len(den2):.1%} of denied lines)")

    # all categories mentioned on multi-category lines: which pairs occur?
    pairs = cat_raw[multi].str.split(',').map(lambda x: ' + '.join(sorted({c.strip() for c in x if c.strip()})))
    print("\n  most common category combinations (multi-category lines):"); print(pairs.value_counts().head(8).to_string())

    # reason codes (CARC adjustment codes, excluding the expected adjustments)
    msg2 = den2['LBL_FIRST_DENIAL_MESSAGE'].fillna(den2['LBL_DENIAL_REASON']).fillna('').str.upper()
    den2['carc'] = msg2.map(lambda s: sorted({g + n for g, n in CARC_RE.findall(s)} - EXPECTED))
    den2['carc_main'] = den2['carc'].map(lambda x: x[0] if x else '(none)')
    print(f"\n  lines with at least one actionable CARC: {(den2['carc'].str.len() > 0).mean():.1%} | "
          f"lines with several: {(den2['carc'].str.len() > 1).mean():.1%}")
    miss = den2['cat_first'].isna()
    print("  top CARC codes where the category is MISSING:")
    print(pd.Series([c for cs in den2.loc[miss, 'carc'] for c in cs] or ['(none)']).value_counts().head(15).to_string())

    # for each top category, its most common CARC codes (to build the mapping)
    print("\n  top 3 CARC codes for each of the 15 largest first categories:")
    for c in fc.drop('(missing)', errors='ignore').head(15).index:
        codes = pd.Series([x for cs in den2.loc[den2['cat_first'] == c, 'carc'] for x in cs] or ['(none)']).value_counts()
        share = (codes.head(3) / (den2['cat_first'] == c).sum() * 100).round(0).astype(int)
        print(f"    {c:35} {dict(zip(share.index, (str(v) + '%' for v in share.values)))}")


    # ===================== STEP 16c-d: root-cause classes from the main reason code (CARC) =====================
    #   What:  give each denied line ONE root-cause class: by its main reason code (CARC, e.g. CO97 -> Bundling), else by
    #          its denial category text, else 'Other'. Classes: COB, Eligibility, Authorization, Bundling, Coding, Missing
    #          information, Duplicate, Timely filing, Non-covered, Provider / credentialing, Other.
    #   Out:   den2 (the denied lines) with den2['root_cause'] = the Stage 2 target.
    CLASS_BY_CARC = {                                    # CARC number (group prefix CO / OA / PI / PR removed)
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
    CLASS_BY_CATEGORY = {                                # fallback when no reason code maps
        'Eligibility related issue': 'Eligibility / coverage', 'Inclusive': 'Bundling / inclusive',
        'Authorization': 'Authorization / referral', 'Additional Information Required': 'Missing information',
        'Medical Records Required': 'Missing information', 'Missing/Invalid Information': 'Missing information',
        'Duplicate': 'Duplicate', 'Timely Filing': 'Timely filing', 'Maximum Benefit Reached': 'Non-covered / benefit limit',
        'Non Covered': 'Non-covered / benefit limit', 'Primary Paid Maximum': 'COB / wrong payer',
        'Appeal Decision Upheld': 'COB / wrong payer', 'Provider Related issue': 'Provider / credentialing',
        'Modifier Related Issue': 'Coding', 'CPT Denial': 'Coding', 'Diagnosis': 'Coding', 'POS Denial': 'Coding',
        'Medical Necessity': 'Coding'}


    def carc_number(code):
        return re.sub(r'^(CO|OA|PI|PR|CR)', '', code)


    def root_cause(row):
        for code in row['carc']:                         # actionable codes (expected adjustments already removed)
            cls = CARC_TO_CLASS.get(carc_number(code))
            if cls:
                return cls, 'carc'
        cls = CLASS_BY_CATEGORY.get(row['cat_first'])
        return (cls, 'category') if cls else ('Other', 'none')


    den2 = df_fe[df_fe['is_denied'] == 1].copy()          # re-select: CO246 lines are no longer denied
    den2['cat_first'] = den2['LBL_DENIAL_CATEGORY'].str.split(',').str[0].str.strip()
    msg2 = den2['LBL_FIRST_DENIAL_MESSAGE'].fillna(den2['LBL_DENIAL_REASON']).fillna('').str.upper()
    den2['carc'] = msg2.map(lambda s: sorted({g + n for g, n in CARC_RE.findall(s)} - EXPECTED))
    mapped = den2.apply(root_cause, axis=1, result_type='expand')
    den2['root_cause'], den2['mapped_by'] = mapped[0], mapped[1]

    print(f"\nSTEP 16c-d: {len(den2):,} denied lines (after CO246 -> expected) | mapped by: "
          f"{(den2['mapped_by'].value_counts(normalize=True) * 100).round(1).to_dict()}")
    rc = pd.crosstab(den2['root_cause'], den2['split']).reindex(columns=['train', 'valid', 'test'])
    rc['total'] = rc.sum(axis=1)
    rc['share_%'] = (rc['total'] / len(den2) * 100).round(1)
    print(rc.sort_values('total', ascending=False).to_string())
    other = den2[den2['root_cause'] == 'Other']
    print("  'Other': most common reason codes:",
          pd.Series([carc_number(c) for cs in other['carc'] for c in cs] or ['(none)']).value_counts().head(12).to_dict())
    print("  check, class vs original first category (top 2 categories per class, % of the class):")
    for cls in rc.sort_values('total', ascending=False).index:
        top = den2.loc[den2['root_cause'] == cls, 'cat_first'].fillna('(missing)').value_counts(normalize=True).head(2) * 100
        print(f"    {cls:28} {top.round(0).astype(int).astype(str).add('%').to_dict()}")


    # ===================== STEP 16f-g: Stage 2 models (root cause of a denied line; train -> valid) =====================
    #   What:  train on denied TRAIN lines, compare on denied VALIDATION lines: dummy, logistic regression, random forest,
    #          CatBoost (early stopping; v2/v3: at most 600 trees and no category pairs, for speed), and the
    #          CatBoost + random forest average = THE STAGE 2 MODEL.
    #   Saved: stage2_catboost.cbm (+ stage2_meta.json), and for score_new_charges.py: stage2_encoder.joblib,
    #          stage2_random_forest.joblib, fill_values.joblib, scoring_config.json.
    #   Note:  the saved CatBoost is LOADED if the class counts did not change; the random forest is retrained (~5 min).
    from sklearn.metrics import f1_score, accuracy_score, classification_report, top_k_accuracy_score

    CLASSES = sorted(den2['root_cause'].unique())
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    p2 = {s_: den2[den2['split'] == s_] for s_ in ['train', 'valid', 'test']}
    y2 = {s_: p2[s_]['root_cause'].map(cls_to_id).to_numpy() for s_ in p2}
    print(f"\nSTEP 16f: Stage 2 data | train {len(p2['train']):,} | valid {len(p2['valid']):,} | test {len(p2['test']):,} | "
          f"{len(CLASSES)} classes")

    # 16f. features: same raw columns as Stage 1. For logistic regression / random forest: one-hot with rare values
    #      (< 50 train lines) grouped (sklearn 1.3 target encoding is binary only); CatBoost uses the raw codes natively
    enc2 = ColumnTransformer([
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50), CB_CAT),
        ('log', Pipeline([('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                          ('scale', StandardScaler())]), LOG_SCALE),
        ('scale', StandardScaler(), SCALE),
        ('flags', 'passthrough', FLAGS)], remainder='drop')
    X2_train = enc2.fit_transform(p2['train'][CB_CAT + CB_NUM])
    X2_valid = enc2.transform(p2['valid'][CB_CAT + CB_NUM])
    print(f"  one-hot feature matrix: {X2_train.shape[1]} columns (sparse)")


    def scores2(y, proba):
        pred = proba.argmax(axis=1)
        return {'accuracy': accuracy_score(y, pred), 'macro_f1': f1_score(y, pred, average='macro'),
                'weighted_f1': f1_score(y, pred, average='weighted'),
                'top3_accuracy': top_k_accuracy_score(y, proba, k=3, labels=range(len(CLASSES)))}


    cands2, rows2 = {}, []
    models2 = {
        'Dummy (most frequent)': DummyClassifier(strategy='most_frequent'),
        'Logistic regression': LogisticRegression(max_iter=3000, C=1.0),
        'Random forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features='sqrt',
                                                class_weight='balanced_subsample', n_jobs=-1, random_state=42),
    }
    for name, m in models2.items():
        t0 = time.time()
        m.fit(X2_train, y2['train'])
        cands2[name] = m.predict_proba(X2_valid)
        rows2.append({'model': name, **scores2(y2['valid'], cands2[name]), 'minutes': (time.time() - t0) / 60})
        print(f"  {name:22} valid macro F1 {rows2[-1]['macro_f1']:.3f} | accuracy {rows2[-1]['accuracy']:.3f} | "
              f"top-3 {rows2[-1]['top3_accuracy']:.3f} | {rows2[-1]['minutes']:.1f} min")

    # Step 17 (2026-12-10): save everything score_new_charges.py needs to score new lines without this script
    joblib.dump(enc2, os.path.join(ART_DIR, 'stage2_encoder.joblib'))
    joblib.dump(models2['Random forest'], os.path.join(ART_DIR, 'stage2_random_forest.joblib'), compress=3)
    joblib.dump({'age_median': age_median, 'tfl_by_plan': tfl_by_plan, 'tfl_by_group': tfl_by_group,
                 'tfl_overall': tfl_overall, 'caps': caps}, os.path.join(ART_DIR, 'fill_values.joblib'))
    json.dump({'run_tag': RUN_TAG, 'anchor': ANCHOR, 'ncci': NCCI, 'threshold': THRESHOLD, 'high': 0.80, 'classes': CLASSES, 'x_cols': X_cols,
               'cb_cat': CB_CAT, 'cb_num': CB_NUM, 'train_end': RUN['train_end'], 'valid_end': RUN['valid_end'],
               'data': RUN['data']}, open(os.path.join(ART_DIR, 'scoring_config.json'), 'w'), indent=1)
    print(f"  saved for scoring: stage2_encoder / stage2_random_forest / fill_values / scoring_config in {ART_DIR}")

    # CatBoost multi-class with native categoricals, early stopping on validation
    t0 = time.time()
    cat2 = CatBoostClassifier(loss_function='MultiClass', eval_metric='TotalF1:average=Macro',
                              iterations=600 if RUN_TAG else 2000,   # v2: valid F1 0.536 at 600, 0.540 at 1000 (2026-12-10)
                              learning_rate=0.08, depth=8, auto_class_weights='SqrtBalanced',
                              max_ctr_complexity=1 if RUN_TAG else 2,   # v2: no category pairs, for speed (2026-12-10)
                              od_type='Iter', od_wait=150, metric_period=50, random_seed=42, thread_count=-1, verbose=200)
    STAGE2_PATH = os.path.join(ART_DIR, 'stage2_catboost.cbm')
    RETRAIN_STAGE2 = False                               # True = train again (~95 min) even if the saved model exists
    import json
    META2_PATH = os.path.join(ART_DIR, 'stage2_meta.json')   # class counts the saved model was trained on
    meta2_now = {s_: {c: int(n) for c, n in p2[s_]['root_cause'].value_counts().sort_index().items()} for s_ in ['train', 'valid']}
    meta2_old = json.load(open(META2_PATH)) if os.path.exists(META2_PATH) else None
    labels_changed = meta2_old != meta2_now              # no meta file yet = unknown labels = retrain to be safe
    if labels_changed and os.path.exists(STAGE2_PATH):
        print("  Stage 2 labels changed (or unknown) since the saved model: retraining (~95 min)")
    if RETRAIN_STAGE2 or labels_changed or not os.path.exists(STAGE2_PATH):
        cat2.fit(Pool(cb_frame(p2['train']), y2['train'], cat_features=CB_CAT),
                 eval_set=Pool(cb_frame(p2['valid']), y2['valid'], cat_features=CB_CAT), use_best_model=True)
        cat2.save_model(STAGE2_PATH)
        print("  saved artifacts/stage2_catboost.cbm")
        json.dump(meta2_now, open(META2_PATH, 'w'), indent=1)
    else:
        cat2.load_model(STAGE2_PATH)                     # trained 2026-12-09, best iteration 580
        print("  Stage 2 CatBoost loaded from artifacts/stage2_catboost.cbm")
    cands2['CatBoost (native categoricals)'] = cat2.predict_proba(Pool(cb_frame(p2['valid']), cat_features=CB_CAT))
    rows2.append({'model': 'CatBoost (native categoricals)', **scores2(y2['valid'], cands2['CatBoost (native categoricals)']),
                  'minutes': (time.time() - t0) / 60})
    print(f"  CatBoost               trees {cat2.tree_count_} | valid macro F1 {rows2[-1]['macro_f1']:.3f} | "
          f"accuracy {rows2[-1]['accuracy']:.3f} | top-3 {rows2[-1]['top3_accuracy']:.3f} | {rows2[-1]['minutes']:.1f} min")

    cands2['Ensemble: CatBoost + RF'] = (cands2['CatBoost (native categoricals)'] + cands2['Random forest']) / 2
    rows2.append({'model': 'Ensemble: CatBoost + RF', **scores2(y2['valid'], cands2['Ensemble: CatBoost + RF']), 'minutes': 0})
    table16 = pd.DataFrame(rows2).set_index('model').round(3).sort_values('macro_f1', ascending=False)
    print("\nSTEP 16g: Stage 2 candidates on validation"); print(table16.to_string())
    table16.to_csv(os.path.join(FIG_DIR, 'step16_stage2_candidates.csv'))

    best2 = table16.index[0]
    pred_best = cands2[best2].argmax(axis=1)
    print(f"\n  per-class results for the best ({best2}):")
    print(pd.DataFrame(classification_report(y2['valid'], pred_best, labels=range(len(CLASSES)), target_names=CLASSES,
                                             output_dict=True, zero_division=0)).T.round(3).head(len(CLASSES)).to_string())
    cm2 = pd.crosstab(pd.Series(y2['valid']).map(dict(enumerate(CLASSES))).rename('true'),
                      pd.Series(pred_best).map(dict(enumerate(CLASSES))).rename('predicted'), normalize='index') * 100
    print("\n  confusion (% of each true class; rows = true):"); print(cm2.round(0).astype(int).to_string())

    # ===================== STEP 16h: one-time test check of the chosen Stage 2 model (CatBoost + RF average) =====================
    #   What:  the one-time Stage 2 test check: macro F1, top-3 accuracy, per class, by month.
    #   Out:   figures/<tag>/step16h_stage2_test.csv, step16h_stage2_test_per_class.csv.
    # Models trained on train only, chosen on validation; test (Nov 2025 - Jan 2026 denied lines) used once here.
    X2_test = enc2.transform(p2['test'][CB_CAT + CB_NUM])
    proba_test2 = (cat2.predict_proba(Pool(cb_frame(p2['test']), cat_features=CB_CAT))
                   + models2['Random forest'].predict_proba(X2_test)) / 2
    proba_valid2 = cands2['Ensemble: CatBoost + RF']
    s_valid, s_test = scores2(y2['valid'], proba_valid2), scores2(y2['test'], proba_test2)
    t16h = pd.DataFrame({'valid': s_valid, 'test': s_test}).round(3)
    t16h['change'] = (t16h['test'] - t16h['valid']).round(3)
    print(f"\nSTEP 16h: Stage 2 test check (CatBoost + RF average) | test denied lines {len(p2['test']):,}")
    print(t16h.to_string())
    pred_test2 = proba_test2.argmax(axis=1)
    rep_v = pd.DataFrame(classification_report(y2['valid'], proba_valid2.argmax(axis=1), labels=range(len(CLASSES)),
                                               target_names=CLASSES, output_dict=True, zero_division=0)).T.head(len(CLASSES))
    rep_t = pd.DataFrame(classification_report(y2['test'], pred_test2, labels=range(len(CLASSES)), target_names=CLASSES,
                                               output_dict=True, zero_division=0)).T.head(len(CLASSES))
    top3_t = np.argsort(-proba_test2, axis=1)[:, :3]
    in_top3 = (top3_t == y2['test'][:, None]).any(axis=1)
    per_class16h = pd.DataFrame({
        'test_lines': rep_t['support'].astype(int), 'test_share_%': (rep_t['support'] / len(y2['test']) * 100).round(1),
        'valid_f1': rep_v['f1-score'].round(3), 'test_f1': rep_t['f1-score'].round(3),
        'test_precision': rep_t['precision'].round(3), 'test_recall': rep_t['recall'].round(3),
        'test_top3_recall': pd.Series(in_top3).groupby(pd.Series(y2['test']).map(dict(enumerate(CLASSES)))).mean().round(3)})
    print("\n  per class, validation vs test:"); print(per_class16h.sort_values('test_lines', ascending=False).to_string())
    cm_t = pd.crosstab(pd.Series(y2['test']).map(dict(enumerate(CLASSES))).rename('true'),
                       pd.Series(pred_test2).map(dict(enumerate(CLASSES))).rename('predicted'), normalize='index') * 100
    print("\n  test confusion (% of each true class; rows = true):"); print(cm_t.round(0).astype(int).to_string())
    by_month2 = (pd.DataFrame({'month': p2['test']['SUBMIT_DATE'].dt.to_period('M').astype(str).to_numpy(),
                               'right': pred_test2 == y2['test'], 'top3': in_top3})
                 .groupby('month').agg(lines=('right', 'size'), accuracy=('right', 'mean'), top3_accuracy=('top3', 'mean')))
    print("\n  test by submission month:"); print(by_month2.round(3).to_string())
    t16h.to_csv(os.path.join(FIG_DIR, 'step16h_stage2_test.csv'))
    per_class16h.to_csv(os.path.join(FIG_DIR, 'step16h_stage2_test_per_class.csv'))
    print("  saved figures/step16h_stage2_test.csv, step16h_stage2_test_per_class.csv")

    # ===================== STEP 17a: likely denial reason (Stage 2 top-3) for the lines Stage 1 flags =====================
    #   What:  top-3 likely reasons (with probabilities) for every line Stage 1 flagged in the test months.
    #   Out:   artifacts/<tag>/test_flagged_stage2.csv (dashboard "Likely denial reason").
    # Display use for the demo work queue (not the 16h test evaluation): CatBoost + RF average, top-3 classes per line.
    # Stage 2 learned from denied lines only, so for a flagged line that is later paid this is the most likely problem.
    rf2 = models2['Random forest']
    proba_f = (cat2.predict_proba(Pool(cb_frame(flagged), cat_features=CB_CAT))
               + rf2.predict_proba(enc2.transform(flagged[CB_CAT + CB_NUM]))) / 2
    order = np.argsort(-proba_f, axis=1)[:, :3]
    out17 = pd.DataFrame({'CHARGE_ID': flagged['CHARGE_ID'].to_numpy()})
    for k in range(3):
        out17[f'reason_{k + 1}'] = [CLASSES[j] for j in order[:, k]]
        out17[f'reason_{k + 1}_p'] = proba_f[np.arange(len(order)), order[:, k]].round(3)
    actual = den2.drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')['root_cause']   # for the app's "reveal" switch
    out17['actual_reason'] = out17['CHARGE_ID'].map(actual)                      # empty = not denied
    out17.to_csv(os.path.join(ART_DIR, 'test_flagged_stage2.csv'), index=False)
    print()
    print(f"STEP 17a: Stage 2 top-3 reasons for {len(out17):,} flagged test lines -> artifacts/test_flagged_stage2.csv")
    print("  most likely reason (% of flagged lines):")
    print((out17['reason_1'].value_counts(normalize=True) * 100).round(1).to_string())


# ===================== STEP 18: production refit on ALL labelled months + score new charges (decision 2026-12-10) =====================
#   What:  only when DENIAL_SCORE is set: score a new extract (e.g. Dec 2026) with this run's models. Default: the
#          train-only models (same result as score_new_charges.py). DENIAL_REFIT=1: refit on all labelled months first.
#   Out:   artifacts/<tag>/scored_<file>.csv (dashboard "Dec 2026 work queue").
#   Note:  for daily scoring use score_new_charges.py instead (~2 min, no training).
# Steps 13-17 trained on the train part only and measured on valid / test. For real use, the same settings are refitted
# on every labelled line (train + valid + test), and that refit scores the new charges (e.g. posted Dec 2026).
# The new lines go through the same rules as Steps 1-2 (no date window, no "outcome known" filter) and the same
# Step 7-9 functions. Step 8 fill values / caps are relearned on all labelled lines.
if SCORE_FILE and RUN_STAGE2:
    from sklearn.base import clone
    t18 = time.time()
    new = pd.read_csv(os.path.join(HERE, 'data', SCORE_FILE), low_memory=False)
    n_raw = len(new)
    overlap = new['CHARGE_ID'].isin(train_ids)
    new = new[~overlap].copy()                                     # never score a line the model was trained on

    # Steps 1-2, same rules
    base_n = new['CPT_BASE_CODE_ONLY'].astype(str).str.strip().str.upper()
    keep = base_n.str.match(r'^(\d{5}|\d{4}[A-Z]|[A-Z]\d{4})$') & new['DX1'].notna() & (new['CHARGES'] > 0)
    n_step1 = int((~keep).sum())
    new = new[keep].copy()
    billed_n = pd.to_datetime(new['FIRST_BILLED_DATE'], errors='coerce')
    proc_n = pd.to_datetime(new['CHARGE_PROCESS_DATE'], errors='coerce')
    new['SUBMIT_DATE'] = dp.submit_date(new, ANCHOR)                      # same rule as Step 1
    bad_n = billed_n < pd.to_datetime(new['DATE_OF_SERVICE'], errors='coerce')
    new = new[~bad_n].copy()
    msg_n = new['LBL_FIRST_DENIAL_MESSAGE'].fillna(new['LBL_DENIAL_REASON']).fillna('').str.upper()
    exp_only_n = msg_n.map(lambda s: {g + n for g, n in CARC_RE.findall(s)}).map(lambda s: bool(s) and s <= EXPECTED)
    new['is_denied'] = ((new['LBL_HAS_DENIAL'] == 1) & ~exp_only_n).astype(int)        # outcome so far (for later checks)
    paid_n = pd.to_datetime(new['LBL_FIRST_PAID_DATE'], errors='coerce')
    new.loc[(new['is_denied'] == 1) & paid_n.notna() & (paid_n < pd.to_datetime(new['LBL_FIRST_DENIAL_DATE'], errors='coerce')),
            'is_denied'] = 0
    new['outcome_known'] = ((new['LBL_HAS_DENIAL'] == 1) | new['LBL_N_TRANSACTIONS'].notna()).astype(int)
    new['LBL_PAID_THEN_DENIED'] = 0
    new['split'] = 'score'
    new_clean = clean(new)
    print(f"\nSTEP 18: scoring data/{SCORE_FILE}: {n_raw:,} lines | already in training data {int(overlap.sum()):,} | "
          f"non-procedure / no DX1 / $0 {n_step1:,} | billed before service {int(bad_n.sum()):,} | "
          f"Self Pay {len(new) - len(new_clean):,} | scored {len(new_clean):,}")
    print(f"  outcome already known for {new_clean['outcome_known'].mean():.1%} of them "
          f"(denied so far {int(new_clean['is_denied'].sum()):,})")

    REFIT = os.environ.get('DENIAL_REFIT', '0') == '1'    # 1 = refit on all labelled lines first (slow: hours)
    MODEL_VERSION = f"{RUN_TAG or 'original'}-{'refit-all' if REFIT else 'train-only'}"
    if REFIT:
        # Step 8 values relearned on ALL labelled lines (the module-level names used by fill_learned / cap_outliers)
        age_median = df_clean['PATIENT_AGE'].median()
        tfl_by_plan = df_clean.groupby('PRIMARY_INSURANCE_NAME')['TFL_DAYS'].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
        tfl_by_group = df_clean.groupby('PRI_PAYER_SUBGROUPING')['TFL_DAYS'].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
        tfl_overall = df_clean['TFL_DAYS'].mode().iloc[0]
        caps = df_clean[CAP_COLS].quantile(0.999)
        context = df_clean
    else:
        # train-only models (Steps 13 / 16, train part only) and their Step 8 values; earlier lines only give
        # claim / repeat-service context, so the last 120 days are enough
        context = df_clean[df_clean['SUBMIT_DATE'] >= df_clean['SUBMIT_DATE'].max() - pd.Timedelta(days=120)]
    # features built on earlier + new lines together, so claim / repeat-service counts see earlier lines too
    both = engineer(handle_missing_and_outliers(pd.concat([context, new_clean], ignore_index=True)))
    both = both.drop(columns=['service_month'])
    sc = both[both['split'] == 'score'].copy()

    if REFIT:
        lab = both[both['split'] != 'score']
        y_lab = lab['is_denied'].to_numpy()
        # Stage 1 refit: same preprocessing, random forest settings and CatBoost iterations as Step 13
        prep_p = clone(preprocessor)
        X_lab = prep_p.fit_transform(lab[X_cols], y_lab)
        with open(os.path.join(BASE_FIG_DIR, 'step12_best_params.json')) as f:
            rf_params18 = json.load(f)['Random forest']
        rf_p = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42, **rf_params18).fit(X_lab, y_lab)
        cat_p = CatBoostClassifier(iterations=CAT_ITERATIONS, learning_rate=0.08, depth=8, loss_function='Logloss',
                                   max_ctr_complexity=2, random_seed=42, thread_count=-1, verbose=0)
        cat_p.fit(Pool(cb_frame(lab), y_lab, cat_features=CB_CAT))
        del X_lab
        print(f"  Stage 1 refit on {len(lab):,} labelled lines ({(time.time() - t18) / 60:.1f} min so far)")
        # Stage 2 refit: denied labelled lines, root cause from Step 16c-d, CatBoost with the tree count early stopping chose
        rc_map = den2.drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')['root_cause']
        den_lab = lab[lab['is_denied'] == 1]
        y2_lab = den_lab['CHARGE_ID'].map(rc_map).map(cls_to_id).to_numpy()
        enc2_p = clone(enc2)
        rf2_p = clone(models2['Random forest']).fit(enc2_p.fit_transform(den_lab[CB_CAT + CB_NUM]), y2_lab)
        cat2_p = CatBoostClassifier(loss_function='MultiClass', iterations=cat2.tree_count_, learning_rate=0.08, depth=8,
                                    auto_class_weights='SqrtBalanced', max_ctr_complexity=cat2.get_params()['max_ctr_complexity'],
                                    random_seed=42, thread_count=-1, verbose=0)
        cat2_p.fit(Pool(cb_frame(den_lab), y2_lab, cat_features=CB_CAT))
        print(f"  Stage 2 refit on {len(den_lab):,} denied lines, {cat2.tree_count_} trees "
              f"({(time.time() - t18) / 60:.1f} min so far)")
    else:
        prep_p = preprocessor                                   # fitted on the train part in Step 10
        rf_p = joblib.load(os.path.join(ART_DIR, 'final_random_forest.joblib'))
        cat_p = cat_final                                       # loaded in Step 15b
        enc2_p, rf2_p, cat2_p = enc2, models2['Random forest'], cat2
    print(f"  model version: {MODEL_VERSION}")

    sc['p'] = (rf_p.predict_proba(prep_p.transform(sc[X_cols]))[:, 1]
               + cat_p.predict_proba(Pool(cb_frame(sc), cat_features=CB_CAT))[:, 1]) / 2
    sc['flag'] = (sc['p'] >= THRESHOLD).astype(int)
    sc['risk_band'] = np.select([sc['p'] >= 0.80, sc['p'] >= THRESHOLD], ['High', 'Medium'], 'Low')
    sc['model_version'] = MODEL_VERSION
    proba_sc = (cat2_p.predict_proba(Pool(cb_frame(sc), cat_features=CB_CAT))
                + rf2_p.predict_proba(enc2_p.transform(sc[CB_CAT + CB_NUM]))) / 2
    order_sc = np.argsort(-proba_sc, axis=1)[:, :3]
    for k in range(3):
        sc[f'reason_{k + 1}'] = [CLASSES[j] for j in order_sc[:, k]]
        sc[f'reason_{k + 1}_p'] = proba_sc[np.arange(len(sc)), order_sc[:, k]].round(3)

    # actual reason for new lines already denied (to check later; empty = not denied so far)
    den_sc = sc[sc['is_denied'] == 1].copy()
    if len(den_sc):
        den_sc['cat_first'] = den_sc['LBL_DENIAL_CATEGORY'].str.split(',').str[0].str.strip()
        den_sc['carc'] = (den_sc['LBL_FIRST_DENIAL_MESSAGE'].fillna(den_sc['LBL_DENIAL_REASON']).fillna('').str.upper()
                          .map(lambda s: sorted({g + n for g, n in CARC_RE.findall(s)} - EXPECTED)))
        sc['actual_reason'] = den_sc.apply(lambda r: root_cause(r)[0], axis=1).reindex(sc.index)
    else:
        sc['actual_reason'] = np.nan

    # SHAP drivers (CatBoost half) for flagged lines, same format as Step 15b
    fl = sc[sc['flag'] == 1]
    sc['top_3_drivers'] = ''
    if len(fl):
        sv = cat_p.get_feature_importance(Pool(cb_frame(fl), cat_features=CB_CAT), type='ShapValues')[:, :-1]
        con = pd.DataFrame(sv, columns=CB_CAT + CB_NUM, index=fl.index)
        sc.loc[fl.index, 'top_3_drivers'] = [
            '; '.join(f"{c} = {fl.at[i, c]} (+{v:.2f})" for c, v in con.loc[i][con.loc[i] > 0].nlargest(3).items())
            for i in fl.index]

    # save the production models and the scored lines (line level: git-ignored artifacts folder)
    stem = os.path.splitext(SCORE_FILE)[0]
    if REFIT:
        joblib.dump(prep_p, os.path.join(ART_DIR, 'prod_preprocessor.joblib'))
        joblib.dump(rf_p, os.path.join(ART_DIR, 'prod_random_forest.joblib'), compress=3)
        cat_p.save_model(os.path.join(ART_DIR, 'prod_catboost.cbm'))
        joblib.dump(enc2_p, os.path.join(ART_DIR, 'prod_stage2_encoder.joblib'))
        joblib.dump(rf2_p, os.path.join(ART_DIR, 'prod_stage2_random_forest.joblib'), compress=3)
        cat2_p.save_model(os.path.join(ART_DIR, 'prod_stage2_catboost.cbm'))
        joblib.dump({'age_median': age_median, 'tfl_by_plan': tfl_by_plan, 'tfl_by_group': tfl_by_group,
                     'tfl_overall': tfl_overall, 'caps': caps, 'classes': CLASSES, 'threshold': THRESHOLD},
                    os.path.join(ART_DIR, 'prod_settings.joblib'))
    out_cols = ['CHARGE_ID', 'CLAIM_ID', 'ENCOUNTER_NUMBER', 'SUBMIT_DATE', 'FACILITY_NAME', 'RENDERING_PROVIDER',
                'PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE', 'SPECIALTY_GROUP', 'CPT_BASE_CODE_ONLY', 'CHARGES',
                'p', 'risk_band', 'flag', 'reason_1', 'reason_1_p', 'reason_2', 'reason_2_p', 'reason_3', 'reason_3_p',
                'top_3_drivers', 'outcome_known', 'is_denied', 'actual_reason', 'model_version']
    sc[out_cols].to_csv(os.path.join(ART_DIR, f'scored_{stem}.csv'), index=False)

    # summary (aggregates only)
    print(f"\nSTEP 18: {len(sc):,} new lines scored ({(time.time() - t18) / 60:.1f} min) -> "
          f"artifacts/{RUN_TAG + '/' if RUN_TAG else ''}scored_{stem}.csv")
    print(f"  flagged at {THRESHOLD}: {int(sc['flag'].sum()):,} ({sc['flag'].mean():.1%}) | high (>= 0.80): "
          f"{int((sc['risk_band'] == 'High').sum()):,} | charges on flagged lines ${sc.loc[sc['flag'] == 1, 'CHARGES'].sum():,.0f}")
    print("  risk bands:", sc['risk_band'].value_counts().to_dict())
    print("  most likely reason on flagged lines (%):",
          (sc.loc[sc['flag'] == 1, 'reason_1'].value_counts(normalize=True) * 100).round(1).to_dict())
    print("  flagged lines by facility (top 10):")
    print(sc.groupby('FACILITY_NAME').agg(lines=('flag', 'size'), flagged=('flag', 'sum'), mean_risk=('p', 'mean'))
          .sort_values('flagged', ascending=False).head(10).round(3).to_string())
    known = sc[sc['outcome_known'] == 1]
    if len(known) and known['is_denied'].sum():
        tp18 = int(((known['flag'] == 1) & (known['is_denied'] == 1)).sum())
        print(f"  early check, {len(known):,} lines with an outcome already ({known['is_denied'].mean():.1%} denied): "
              f"PR-AUC {average_precision_score(known['is_denied'], known['p']):.3f} | precision "
              f"{tp18 / max(int(known['flag'].sum()), 1):.3f} | recall {tp18 / int(known['is_denied'].sum()):.3f} "
              "(early answers only: not a fair test yet)")
