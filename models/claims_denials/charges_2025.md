# Input data: `charges_2025.csv`

> **2026-12-12:** the file itself was deleted in the cleanup (v1 retired). This page stays as the record of the first extract; the 2025 months are also in `data/charges_2025jan_2026Nov.csv`.

The dataset for the charge-line denial model: what it contains, how it was built, and what was deliberately left out.

| | |
|---|---|
| **File** | `data/charges_2025.csv` (git-ignored: claim data stays local) |
| **Query** | `input_data.sql` (deleted 2026-12-12; same as [`input_data_train.sql`](input_data_train.sql) with `CHARGE_YEAR = '2025'` only) |
| **Extracted** | 2026-12-03 |
| **Grain** | **One row per charge line** (`CHARGE_ID` is unique) |
| **Size (extract)** | **1,055,400 rows × 75 columns**, about 570 MB |
| **Labels (extract)** | **243,064 denied** (23.0%) · **812,336 paid** (77.0%) |
| **In scope for the model** (after the Step 1 filters and Self Pay, section 7) | **444,259 lines** · target `is_denied` ≈ 15.6% (Step 2) |

**v2 files (Step 18, extracted 2026-12-10 with `extract_data.py`)**, same columns and rules as the first query (including the $0 filter); only the date filter changes:

| File | Query | Posted (`CHARGE_YEAR` / `CHARGE_MONTH`) | Outcome filter | Use |
|---|---|---|---|---|
| `data/charges_2025jan_2026Nov.csv` | [`input_data_train.sql`](input_data_train.sql) | Jan 2025 - Nov 2026 | outcome known (denied or insurance responded) | training v2 |
| `data/charges_2026Dec.csv` | `input_data_dec2026.sql` (deleted 2026-12-12; replaced by [`input_data_unbilled.sql`](input_data_unbilled.sql) -> `data/charges_unbilled.csv`: posted Dec 2026 onwards, not billed yet) | Dec 2026 (to the extract date) | **none**: new lines are scored before a payer answers; labels kept for later checks | scoring |

---

## 1. Sources

| Table | Role | Grain |
|---|---|---|
| `GOLD.CLAIMS.CLAIMS__charges` | The rows and the features: every charge line | 1,315,280 charges for 2025 (442 repeated rows) |
| `GOLD.CLAIMS.CLAIMS__denials` | The label: was the charge denied, and why | 296,811 denial events on 243,064 charges (a charge can be denied more than once) |
| `GOLD.CLAIMS.CLAIMS__payments` | Proof that the payer responded; finding void charges | 10.9 M transactions on 1.13 M charges (types: `PAYMENT`, `ADJUSTMENT`, `REFUND`) |

All three tables are linked on **`CHARGE_ID`**.

---

## 2. Which charges are included

Starting point: all charges with **`CHARGE_YEAR = '2025'`** in `CLAIMS__charges` (1,315,280).

| Step | Rule | Charges | Kept? |
|---|---|---|---|
| Duplicates | If a `CHARGE_ID` appears more than once, keep its earliest row (by `CHARGE_PROCESS_DATE`) | 442 extra rows | Removed |
| **Void charges** | Has a `ZVoid Charge` adjustment in payments. Voided in the system, never adjudicated | 71,167 | **Excluded** |
| **Outcome unknown** | No denial **and** no insurance payment or adjustment | 188,712 | **Excluded** (see below) |
| Placeholder charge | The single `CHARGE_ID` holding about 3.7 M unapplied transactions with no insurance name | 1 | **Excluded** |
| **Denied** | Has a row in `CLAIMS__denials` | **243,064** | ✅ label 1 |
| **Paid** | No denial, and at least one insurance `PAYMENT` / `ADJUSTMENT` (not a void adjustment) | **812,336** | ✅ label 0 |
| **$0 charges** (added 2026-12-10) | `CHARGES = 0`: moved from the Step 1 Python filter into the SQL (applied after duplicate removal, so the result is identical) | 606,743 | **Excluded**. Extract is now ~448,655 lines instead of 1,055,398 |

### Why the "outcome unknown" charges were excluded
| Group | Charges | Explanation |
|---|---|---|
| $0 charges, Zero Balance | 185,542 (98.3%) | No-charge / informational lines (e.g. quality codes, post-op visits in a global fee, capitated tracking lines). Nothing to pay, so the payer never responded |
| Charges > $0 still open (Primary / Patient / Secondary) | 3,164 (1.7%) | Billed but never answered: pending or stuck, so the true outcome is unknown |
| Never billed | 7 | Never submitted |

Excluding these means **"paid" really means the payer processed the charge without denying it**, rather than "not denied yet". This addresses the concern that a line counted as paid might be denied later. 2025 charges have also had about a year to be processed (data extracted December 2026).

---

## 3. How the labels were built

| Column | Definition |
|---|---|
| `LBL_HAS_DENIAL` | 1 if the charge has any row in `CLAIMS__denials`, else 0 |
| `LBL_DENIAL_CATEGORY`, `LBL_DENIAL_REASON`, `LBL_FIRST_DENIAL_MESSAGE`, `LBL_FIRST_DENIAL_DATE` | From the charge's **initial denial**: the `Fresh_Denial` row, or else the earliest denial. Repeat denials are not used |
| `LBL_N_TRANSACTIONS`, `LBL_TOTAL_PAID`, `LBL_FIRST_RESPONSE_DATE` | From insurance `PAYMENT` / `ADJUSTMENT` transactions (void adjustments excluded) |
| `LBL_FIRST_PAID_DATE` (added 2026-12-09) | First `PAYMENT_PROCESS_DATE` with `PAYMENTS > 0` **from an insurance** (`CLAIMS__PAYMENTS.STATUS` not 'Patient': primary, secondary, …; a blank status is not counted). A patient copay never counts as "paid first". Used in Step 2f: a first denial dated **after** this is not a denial |

**Not final yet:** `LBL_HAS_DENIAL = 1` includes denials whose reason codes are **only expected adjustments**: capitation (CO24), contractual (CO45), prior payer (OA23), patient cost share (PR1-3). In Step 2 these become **0**, so the **actionable denial rate will be well below 23%**.

**Also relabelled to 0 (decision 2026-12-09, Step 17c):** lines whose first denial came **after a real payment** (`LBL_FIRST_PAID_DATE` < `LBL_FIRST_DENIAL_DATE`). These are mostly a second copy rejected after the line was paid (Duplicate) or the secondary payer answering after the primary paid (COB). Same-day payment and denial stays denied.

---

## 4. Columns

### Kept: 75 columns, in four groups

| Group | Columns | Use |
|---|---|---|
| **Keys** (4) | `CHARGE_ID`, `CLAIM_ID`, `ENCOUNTER_NUMBER`, `PERSON_NUMBER` | Grouping (split by claim / patient), duplicate checks. **Not features** |
| **Dates** (4) | `DATE_OF_SERVICE`, `CHARGE_PROCESS_DATE`, `CREATED_DATE`, `FIRST_BILLED_DATE` | Time-based split and timing features. `FIRST_BILLED_DATE` = the moment of prediction (first submission) |
| **Features** (56) | Billing: `BILLING_SOURCE`, `LOCATION_TAX_ID`, `PHYSICIAN_TAX_ID`<br>Patient: `PATIENT_AGE`, `PATIENT_GENDER`<br>Service: `CPT`, `CPT_BASE_CODE_ONLY`, `MODIFIER_1-4`, `MODIFIER_GROUP`, `UNITS`, `PLACE_OF_SERVICE`<br>Diagnosis: `DX1-DX12`<br>Providers: `SUPERVISING_PROVIDER`, `SP_SPECIALTY`, `RENDERING_PROVIDER`, `SPECIALTY`, `RP_SPECIALTY`, `SPECIALTY_GROUP`, `PROVIDER_GROUP`, `PROVIDER_SUBGROUP`, `REFERRING_PROVIDER_NAME`, `ENCOUNTER_REFERRING_PROVIDER`<br>Facility: `FACILITY_NAME`, `FACILITY_TYPE`, `SNF_Y_N`, `FACILITY_COUNTY`<br>Money / value: `CHARGES`, `RVU_RATE`, `RVU_RATE_BILLING`, `TOTAL_WRVU`, `MEV_VALUE`, `MCARE_FEE`, `MCAL_FEE`, `FEE_SCHEDULE_CLASSIFICATION`, `MCAL_PROF_COMP`<br>Payer: `PRIMARY_INSURANCE_NAME`, `PRIMARY_INSURANCE_IPA`, `PRI_PAYER_SUBGROUPING`, `SECONDARY_INSURANCE_NAME`, `SECONDARY_INSURANCE_IPA`, `SEC_PAYER_SUBGROUPING`, `CAP_FFS`, `TFL_DAYS` | Candidate model inputs: all known **before submission** |
| **Filter only** (2) `FLT_` | `FLT_STATUS`, `FLT_CHARGE_STATUS` | For filtering rows only. **Never features** (current status is known only after adjudication) |
| **Labels** (9) `LBL_` | see section 3 | Building the target only. **Drop all of them before modelling** |

### Left out of the extract, and why

| Columns | Reason |
|---|---|
| `PAYMENTS`, `ADJUSTMENT`, `BALANCE`, `BALANCE_TYPE`, `ACTUAL_CLOSING_DATE` | **Leakage**: only known after the payer responds |
| `LAST_BILLED_DATE` | **Leakage**: rebilling usually happens *because* of a denial |
| `PATIENT` (name), `PATIENT_DOB` | **Privacy** (minimum necessary): not needed, since `PATIENT_AGE` is kept |
| `PRIMARY_INSURANCE_ID`, `SECONDARY_INSURANCE_ID`, `EXTERNAL_ID` | **Privacy**: member / external identifiers, no predictive value |
| `SUPERVISING_PROVIDER_ID`, `RENDERING_ID`, `REFERRING_PROVIDER_ID` | Duplicates of the provider name columns |
| `MODIFIER_IMPACT`, `MEV_MOD_IMPACT`, `CLAIM_FILING_DAYS` | **Meaning unclear**: could be calculated after payment. Left out until confirmed |
| `DOS_MONTH`, `DOS_YEAR`, `CHARGE_MONTH`, `CHARGE_YEAR` | Derivable from the date columns |
| Denials table: `DENIAL_COUNT`, `DENIAL_TYPE`, `DENIED_DATE`, `EOB_CLAIM_NUMBER`, `PAYMENT`, `STATUS`, … | Only the initial denial's category, reason, message and date are used as labels |
| Payments table: individual transactions, `ADJUSTMENT_REASON`, refunds | Only used to decide "the payer responded" and to find void charges |

---

## 5. Known issues to handle in the next steps

| Issue | Detail | When |
|---|---|---|
| ~~57% of rows have `CHARGES = 0`~~ | **Resolved in Step 1**: almost all are quality-reporting codes; all $0 lines excluded (section 7) | Step 1 ✅ |
| ~~Dates of service span 2019-11 to 2026-01~~ | **Resolved in Step 1**: `CHARGE_YEAR` is the charge creation / processing year. Scope is set by the submission date instead (section 7) | Step 1 ✅ |
| **Expected-adjustment denials still labelled 1** | CO24 / CO45 / OA23 / PR1-3-only denials → relabel to 0 | Step 2 |
| **Remark-only denial messages** | Messages with only N- / M- remark codes (e.g. N620, M51, N56) and no CO / OA / PR / PI code may be informational. Decide whether they count as denials | Step 2 |
| **`LBL_DENIAL_CATEGORY` partly missing** | About 39% missing in the denials table; may be recoverable from the reason codes | Step 2 |
| **Near-constant columns** | See section 7 | Step 6 / 7 |
| **Unclear columns** | `MODIFIER_IMPACT`, `MEV_MOD_IMPACT`, `CLAIM_FILING_DAYS` not extracted until their meaning is confirmed | Later |

---

## 6. Rules for using this file

- **Never use `LBL_` or `FLT_` columns as features.**
- **Never use the key columns as features** (use them only to group or to compute claim / patient context).
- **Patient-level data: keep the file local** (`data/` is git-ignored). Share only aggregates (counts, percentages), never rows.

---

## 7. Step 1 scope filters (applied in Python, not in the SQL)

The extract keeps every adjudicated 2025 charge. Step 1 then narrowed it to the lines the model should score: real procedures, with money at stake, submitted in the 2025 window.

| # | Filter | Lines removed | Lines left | Why |
|---|---|---|---|---|
| | Extract (`charges_2025.csv`) | | **1,055,400** | |
| 1 | **Non-procedure codes**: `CPT_BASE_CODE_ONLY` is not a valid CPT / HCPCS format (CAP, PROP56, INTEREST, COPAY, P4PCAP, BONUS, GRANT, MIPS, ECMFFS, settlement, penalty, …) | 5,274 | 1,050,126 | Internal payment / accounting entries, not services on a claim (denial rate 1.1% vs 23.1%) |
| 2 | **No primary diagnosis** (`DX1` empty) | 320 | 1,049,806 | Not representative of claims scored before submission (denial rate 0.02%) |
| 3 | **$0 charges** (in the SQL since 2026-12-10; this Python filter now removes 0) | 602,098 | 447,708 | 599,789 are quality-reporting codes (xxxxF / Gxxxx / Mxxxx, e.g. G8427, G9903, 3074F-3080F) reported for MIPS and never paid; their "denials" are remark-only (N620, M51, N56, N220): informational. The other 2,309 are non-revenue (99072, $0 J-codes, 99024) |
| 4 | **Billed before the date of service** | 1,538 | 446,170 | Impossible dates: data error |
| 5 | **Submitted outside 2025-01 to 2026-01** (`SUBMIT_DATE`) | 219 | 445,951 | Feb-Mar 2026: too few lines |
| 6 | **Self Pay** (`PRI_PAYER_SUBGROUPING = 'Self Pay'`; applied in Step 7) | 1,692 | **444,259** | No insurer, so no payer denial (denial rate 0.7%) |

**In scope: 444,259 lines** after the Self Pay filter (445,951 before it). With the Step 2 target, `is_denied` ≈ 15.6%; see `project_steps.md` for the split.

### Derived column
- **`SUBMIT_DATE`** = the later of `FIRST_BILLED_DATE` and `CHARGE_PROCESS_DATE`. `FIRST_BILLED_DATE` behaves like a claim-level date (21,061 lines are dated before their own charge was processed, and recreated charges keep an old billing date), and a line cannot be submitted before it exists. Used for the time-based split.

### Column notes from Step 1
| Column(s) | Finding | Plan |
|---|---|---|
| `CPT` | Sometimes has the modifier appended (26 / TC / 80 on 17,206 lines, matching `MODIFIER_1`) | Use `CPT_BASE_CODE_ONLY` + modifiers; drop `CPT` as a feature |
| `MODIFIER_1-4`, `DX2-DX12` | Empty = "not applicable", not missing data | Fill `'NONE'` (Step 8); add `n_modifiers` / `n_dx` (Step 9) |
| `BILLING_SOURCE` (100% one value), `MODIFIER_3-4` (≈100% empty), `DX5-DX12` (97-100% empty) | Near-constant | Drop as columns; the counts keep the information |
| `SNF_Y_N` (98.4%), `UNITS` (96.8% one value), `MODIFIER_2` (96.4% empty) | Near-constant but may carry signal in the rare values | Decide in Step 5 / 6 (denial rate of the rare values) |
| `CHARGE_YEAR` | The year the charge row was created / processed (all in-scope lines are 2025), not the service year | Scope set by `SUBMIT_DATE` instead |
