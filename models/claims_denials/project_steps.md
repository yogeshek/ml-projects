# Claims denial model: step-by-step plan

Same structure as the viva notebook. Work through one step at a time in `claims_denials.py` / the notebook, look at the outputs, record the decision, then move on.

**Goal:** before a charge line is submitted, predict
1. **Stage 1:** will it be denied? (binary: denied 1 / paid 0)
2. **Stage 2:** if denied, which root-cause category? (multi-class)

Reference documents: [charges_2025.md](charges_2025.md) (the input data) · [denial_prediction_best_practices.md](denial_prediction_best_practices.md) (the approach).

**Rule for every step:** share only counts, percentages and plots, never patient rows.

| Status | Meaning |
|---|---|
| ✅ | Done |
| ▶️ | Next |
| ⬜ | To do |

---

## ▶️ Resume here

*Last updated: 2026-12-09 (relabel 17c done: first denial after a payment = not denied; both stages retrained; threshold decision pending)*

| | |
|---|---|
| **Done** | Step 0 (extract) · Step 1 (overview and scope filters) · Step 2 (target `is_denied`) · Step 3 (split + training sample) · Step 4 (univariate EDA: decisions for every feature group) · Step 5 (each feature vs the target) · Step 6 (redundancy: 12 columns / flags dropped) · Step 7 (cleaning: `df_clean`) · Step 8 (missing values / caps: `df_ready`) · Step 9 (features: `df_fe`) · Step 10 (encoding: `X_train` / `X_valid` / `X_test`) · Step 11 (baselines: best valid PR-AUC 0.676, random forest) · Step 12 (tuning: best valid PR-AUC 0.681, random forest) · Step 12b (experiments: plateau ≈ 0.68) · Step 12c (CatBoost: 0.697 alone, 0.709 with RF) · Step 13 (final model: CatBoost + random forest average) · Step 14 (threshold 0.60) · **Step 15 (test: PR-AUC 0.699, precision 81.1%, recall 35.9%) = Stage 1 complete** · Stage 2 16a-16e (11 root-cause classes from CARC codes; Stage 1 retrained after CO246 → not denied: test PR-AUC 0.699, precision 79.0%) · **Stage 2 16f-16g (validation: CatBoost + RF macro F1 0.572, accuracy 0.661, top-3 0.859)** · **16h test: macro F1 0.519, accuracy 0.615, top-3 0.852 = Stage 2 complete** · Step 17a (top-3 reasons in the app) |
| **Now** | **v4_ncci in use for all 3 dashboard tabs; daily queue running** (2026-12-12). Daily: `python extract_data.py unbilled` + `python score_new_charges.py --input data/charges_unbilled.csv` (first run 2026-12-12: 8,321 unbilled lines, 247 flagged, 82 high, $52,280; 51 are A4550). Threshold 0.60. Next: Medicaid NCCI for Medi-Cal plans (payer list needed), mid-2026 drift check, outcomes of the flagged lines ~60 days after billing, Option A or B. `data/charges_2026Dec.csv` can be deleted once the user agrees (superseded by the unbilled extract) |
| **Next** | **Threshold decision after the relabel (17c):** keep 0.60 (valid precision 86%, recall 37%, 5.5% flagged) or 0.50 (80% / 42% / 6.9%). Then the scoring script for new charges, refit on train + validation, retraining / monitoring plan |
| **Code** | [`claims_denials.py`](claims_denials.py): Steps 1-16g in one script. With the switches off (`RUN_BASELINES`, `RUN_EXPERIMENTS`, `RETRAIN_FINAL` = False) Stage 1 takes ~5 min (models loaded from `artifacts/`); Stage 2 (16f-16h, 17a) adds ~5 min with the saved CatBoost (`RETRAIN_STAGE2 = False`; retraining takes ~95 min). Stage 1 retrains automatically if the target changes. Finished checks are commented out with `# --- done:` notes |
| **Data in scope** | **444,259 lines** after Step 7 (`df_clean`; 445,951 before removing Self Pay) · `SUBMIT_DATE` Jan 2025 – Jan 2026 |
| **Target** | **Stage 1 `is_denied` = 54,204 (12.2%)** (since 2026-12-09; was 68,152): any denial except expected adjustments (CO24, CO45, OA23, CO23, PR1-3, **CO246**) and **except a first denial after an insurance payment (2f)**. **Stage 2 `root_cause`**: 11 classes on the 68,139 in-scope denied lines |
| **Split** | **train** Jan-Aug 2025: 278,909 lines, 14.6% denied · **valid** Sep-Oct 2025: 75,371, 17.0% · **test** Nov 2025-Jan 2026: 89,979, 17.5% (after Step 7) |
| **EDA sample** | `sample_df`: 100,151 lines (cleaned) from the same 57,672 train encounters, denial rate 14.5% |
| **Open items** | Step 17 rest · **$0 filter moved into `input_data.sql` (2026-12-10; extract ≈ 448,655 lines, results unchanged)**; (later) move the other Step 1 scope filters (no DX1, Self Pay, non-procedure codes, dates) too, keeping the Python checks as a safety net; use the same filters in the daily scoring extract · before deployment: refit on train + validation, optional calibration · `MODIFIER_IMPACT`, `MEV_MOD_IMPACT`, `CLAIM_FILING_DAYS` meaning (not extracted) |
| **Docs** | Data and filters: [charges_2025.md](charges_2025.md) · Decisions: the log at the bottom of this file · Approach: [denial_prediction_best_practices.md](denial_prediction_best_practices.md) |

**How to resume (Stage 2, 16f-16g)**

1. CatBoost is done (Step 12c): results in `figures/step12c_candidates.csv` and the Step 12 section below.
2. Final model chosen (Step 13): **CatBoost + random forest average**.
3. **Switches in `claims_denials.py`:** `RUN_BASELINES = False` (Step 11 from CSV), `RUN_EXPERIMENTS = False` (Steps 12 / 12b / 12c skipped; results in `figures/step12*.csv`), `RETRAIN_FINAL = False` (final models / predictions loaded from `artifacts/`). The **first** run with the final-model block trains CatBoost + random forest (~30 min) and saves `artifacts/final_catboost.cbm`, `final_random_forest.joblib`, `preprocessor.joblib`, `final_predictions.npz`; later runs take a few minutes. CatBoost **1.2.10** is installed in the project venv. Keep the computer awake during long runs.
4. **Step 14 done 2026-12-08**: final models saved in `artifacts/` (CatBoost 67 MB, random forest 111 MB, preprocessor, predictions); the script now runs in a few minutes.
5. **Stage 1 complete (2026-12-08), retrained after the CO246 relabel:** threshold 0.60; test PR-AUC 0.699, precision 79.0%, recall 37.0%; SHAP drivers in `artifacts/test_flagged_drivers.csv`. The final-model block retrains automatically if the target changes.
6. **Stage 2:** 16a-16e done (classes in `den2['root_cause']`, mapping `CLASS_BY_CARC` in the code). 16f-16g code is written (end of `claims_denials.py`): one-hot features `enc2` (rare < 50 lines grouped) for dummy / logistic regression / random forest (balanced class weights), **CatBoost multi-class** on raw codes (`auto_class_weights='SqrtBalanced'`, early stopping on macro F1), and a CatBoost + RF average; prints per-class results and a class confusion table; saves `figures/step16_stage2_candidates.csv` and `artifacts/stage2_catboost.cbm`.
7. **To resume Stage 2:**
   - If both files above exist, the run finished: read the table (`figures/step16_stage2_candidates.csv`) and continue with 16h (test check).
   - If not, run it again **with live output**: from `models/claims_denials/`, `python -u claims_denials.py > stage2_run.log` (Stage 1 loads its saved models, so the time is all Stage 2). Note: with early stopping on, CatBoost ignores `metric_period` and scores macro F1 every iteration, so the Stage 2 CatBoost takes ~95 min (run finished 2026-12-09).
   - Expect the Stage 2 part to take ~20-60 min (CatBoost with 11 classes is much slower than Stage 1). If too slow: depth 6 and learning rate 0.15 in `cat2 = CatBoostClassifier(...)`.
   - Keep the computer awake during the run.
8. **Demo app (started 2026-12-09, version 1):** a local Streamlit page for the team demo.
   - `build_results_table.py` runs `claims_denials.py` with `RUN_STAGE2=0` (Stage 1 only, models loaded) and saves `artifacts/results_table.pkl` (165,350 validation + test lines: facility, payer, POS, specialty, code, charges, actual denial, probability, 0.60 flag; git-ignored). Re-run it after Stage 1 changes.
   - `app.py` **version 2 (2026-12-09)**: sidebar **1. Filter the lines** (period, facility, payer, rendering provider; each narrows the lines) and **2. Break down by** (facility, rendering provider, payer, place of service, specialty group, provider group, code type, procedure code, month; top-N, order by denied lines or denial rate, minimum lines per group). Shows headline numbers, a bar chart + sortable table + CSV download for the chosen grouping, and denials by month (actual vs flagged). Data cache refreshes when the results table is rebuilt. Tested: largest facility → by rendering provider (32 providers), no errors.
   - Results table now also has `RENDERING_PROVIDER` and `PROVIDER_GROUP` (rebuilt 2026-12-09). Run: `..\..env\Scripts\streamlit run app.py` from `models/claims_denials/` → `http://localhost:8501`.
   - Streamlit 1.40.1 installed in the venv. Smoke-tested 2026-12-09 (no errors; all lines: precision 79.8%, recall 38.4%).
   - `.streamlit/config.toml` (in this folder): **localhost only** (other machines cannot open the page), no first-run email prompt, no usage stats. The page works only while the `streamlit run` command is running; stop it with Ctrl+C.
   - **Version 3 (2026-12-09): question box.** Type a question at the top (e.g. *"denials by rendering provider for Pomona in the test months, worst rate first"*) → **Claude on Bedrock** fills a fixed template (group by, filters, period, sort, top N) via tool use; the app **matches names locally** (exact → contains → closest spelling), **sets the sidebar controls**, and shows "Understood as …" with the source and token count. Claude never sees data rows and never writes code; all numbers come from pandas on local data. **Keyword parser fallback** (toggle "Use Claude" off, or automatic if Bedrock fails). Code: `query_assistant.py`.
     - Bedrock connection: the same as Claude Code: AWS profile `bedrock` (SSO), region `us-west-2`, model `us.anthropic.claude-opus-5-5` (override with env vars `DEMO_BEDROCK_PROFILE` / `DEMO_BEDROCK_REGION` / `DEMO_BEDROCK_MODEL`). If the SSO session expires: `aws sso login --profile bedrock`. `boto3` 1.37.38 installed.
     - This model does not support a forced `tool_choice`, so `auto` is used (with a JSON-in-text fallback). About 1,100 tokens per question.
     - Tested: "…for Pvhmc in the test months, worst rate first" → 3 PVHMC facilities, by rendering provider, test, by denial rate (27,801 lines, 19.6% denied), with Claude and with keywords. Note: some names are both a facility and a payer (e.g. PVHMC); the keyword parser prefers the name after "for …" and tries facility first.
     - 2026-12-09 fixes: name matching tolerates typos inside a word ("pomana" → "Pomona"); the keyword parser also reads names after "in the … office / facility / clinic" and ignores "in the test months". Tested "denials by provider in the pomana office" → 3 Pomona facilities (Claude and keywords). Note: PVHMC facility names do not contain "Pomona"; type PVHMC for those.
     - **After changing `query_assistant.py` or `app.py`, restart the app** (Ctrl+C, then `streamlit run app.py` again): a running Streamlit server can keep using the old helper module (this caused a Bedrock ValidationException on 2026-12-09).
   - **Version 4 (2026-12-09): prediction view.** Feedback: v3 felt like historical analysis, not prediction. The page now has two tabs (v3 kept as `archive/app_v3.py`):
     - **Work queue (prediction)**: "pretend today is 1 Nov 2025". It shows test lines (Nov 2025 – Jan 2026) with outcomes hidden. KPIs: 89,979 incoming lines, 7,276 flagged (8.1%), $2.63M of charges at risk. A bar chart shows flagged lines by the chosen grouping, labelled with $ at risk. The review queue is sorted by risk (High ≥ 0.80: 3,458 lines; Medium 0.60–0.80: 3,818), with facility, provider, payer, code and **top-3 reasons**. The reasons are SHAP drivers from `artifacts/test_flagged_drivers.csv` reworded in plain language (e.g. "Procedure code: 99306; Modifier 1: AF; Payer: …"). There is a CSV export.
     - A **"Reveal what actually happened"** switch adds an "Actually denied?" column, precision (79.0%) and a reality check: 9,786 denied lines were not flagged ($5.30M), which is the cost of a high-precision threshold.
     - **Model performance (history)**: the v3 content. The period filter applies only to this tab; the facility, payer and provider filters and the grouping apply to both tabs.
   - **Version 5 (2026-12-09): likely denial reason.** Feedback: the SHAP column ("Procedure code: 99306; Modifier 1: AF; Payer: …") is not a denial reason. It is now named "Why it looks risky (model drivers)". New **Step 17a** in `claims_denials.py` scores the 7,276 flagged test lines with the Stage 2 CatBoost + RF average and saves `artifacts/test_flagged_stage2.csv`: top-3 reasons with probabilities, plus the actual reason for the reveal switch. The queue shows **"Likely denial reason (top 3)"** (e.g. "Bundling / inclusive 96% · Missing information 1% · Coding 1%") and **"Who fixes it"**. There is a chart of flagged lines and $ at risk by likely reason. The reveal switch adds "Actual reason" and a check: on the 5,751 flagged lines that were denied, the **first reason was right for 80% and the real reason was in the top 3 for 92%**. This is display use, not the formal 16h test check, and it is higher than validation because flagged lines are the clearer cases. Most likely reason among flagged lines: COB 33.5% · Bundling 23.6% · Missing info 18.7% · Timely filing 10.2% · others < 5%.
   - Stage 2 CatBoost is now loaded from `artifacts/stage2_catboost.cbm` (`RETRAIN_STAGE2 = False`); a full script run takes ~10 min.
   - **Denial risk is well calibrated on test:** 0.95-1.00 → 99.7% denied (800 lines), 0.80-0.90 → 87%, 0.70-0.80 → 78%, 0.60-0.70 → 57% (slightly over-confident). Most lines ≥ 0.95 are standing payer rules: 99233 / A4550 / 99306 with Pomona Valley Medical Group (99.6-100% denied). For the demo: fix these once at the source instead of line by line.
   - **Version 6 (2026-12-09): the question box can ask for a table.** Feedback: "print the summary table flagged lines by facility" showed only a chart. Cause: Claude only fills a fixed form (group by, filters, period, sort, top N); the form had no field for chart vs table, so that part was dropped silently, and the work-queue tab had no table. Fixes:
     - **A.** Every chart now has a table (with CSV download) under it: flagged lines by grouping (incoming, flagged, high risk, share flagged, $ at risk; with reveal: flagged & denied, precision, denied not flagged), and likely reasons (who fixes it, share of queue, $ at risk; with reveal: share right on the 1st guess).
     - **B.** The form in `query_assistant.py` has two new fields. `output` (both / chart / table) sets a new sidebar control "Show". `unsupported` holds any part of the question the page can't do, shown as a yellow "Not shown" warning instead of being ignored. The keyword parser also reads "table / list" and "chart / graph". Claude's instructions now describe both tabs.
     - Tested: "print the summary table flagged lines by facility" → Show = table, no charts (Claude and keywords); "compare … as a pie chart" → warning explaining it can't. Also fixed a Streamlit warning when a question set the period.
   - **Version 7 (2026-12-10): new first tab "Dec 2026 work queue (new charges)"**, read from `artifacts/v2_2026nov/scored_charges_2026Dec.csv` (Step 18, v2 model).
     - **Shows:** KPIs (lines scored, flagged, high risk, $ at risk, share already answered by the payer); flagged lines by grouping (chart + table); likely reasons (chart + table); the review queue with an **Outcome so far** column (No answer yet / Answered, not denied / Denied).
     - Sidebar filters and the question box apply to this tab too; filter names now come from both data sets.
     - Groupings that the scored file doesn't have (provider group, code type, month) fall back to facility.
     - The old tab is renamed "Work queue (2025 replay)".
     - Tested headless (Streamlit AppTest): 10,763 lines, 280 flagged, $58,324; filtered to KERN ECM: 2,300 lines, 111 flagged.
   - **Team presentation (2026-12-09):** `presentation/claims_denials_data_prep.pptx` (13 slides, speaker notes): sources, the line funnel (1,315,280 → 1,055,398 → 444,257), SQL and Python exclusions with reasons, the target (123,072 → 54,192), denial-after-payment rule, leakage / privacy, time split, columns (76 → 48), missing values / caps. Aggregates only. Rebuild: `presentation/build_deck.js` (needs node + pptxgenjs; set NODE_PATH to its node_modules).
   - Next for the app (Step 2 of the prediction view): score genuinely new charges with a daily extract query and a scoring script that writes the same table. 
   - Later: more summaries (payer, POS, Stage 2 classes) and more question types (e.g. compare two facilities, trends).

**Key columns created so far**

| Column | Meaning | Use |
|---|---|---|
| `SUBMIT_DATE` | Later of `FIRST_BILLED_DATE` and `CHARGE_PROCESS_DATE` | Time split |
| `is_denied` | The target (1 / 0) | Target |
| `LBL_PAID_THEN_DENIED` | Paid first, denied later (24,154 lines) | Error analysis only, never a feature |
| `split` | `train` / `valid` / `test`, by the encounter's earliest `SUBMIT_DATE` month | Which part each line belongs to |

---

## Part 1: Problem and data

### ✅ Step 0. Build the dataset
- Extracted with [`input_data.sql`](input_data.sql) from the charges, denials and payments tables.
- Result: `data/charges_2025.csv`, **1,055,400 charges** (from 1,315,280): 243,064 denied, 812,336 paid. Void, outcome-unknown and placeholder charges removed. Details in [charges_2025.md](charges_2025.md).

### ✅ Step 1. Overview of the whole dataset
**Do**
- Load the file; shape; numeric vs text columns.
- Missing % per column (sorted; bar chart for columns above 1%).
- Duplicates: fully duplicated rows; check `CHARGE_ID` is unique.
- Near-constant columns (one value > 95% of rows).
- **`CHARGES = 0`**: how many, and their `LBL_HAS_DENIAL` rate vs charges > 0; top CPTs among $0 lines.
- **Date of service range** by month: how many rows fall outside 2025?

**Decide**
- Keep or drop the $0 lines (606,743 rows, 57%).
- Keep only 2025 dates of service, or all of `CHARGE_YEAR = 2025`.

**Result**
- 1,055,400 → **445,951 lines**: removed non-procedure codes (5,274), no `DX1` (320), **$0 lines (602,098, almost all quality-reporting codes)**, billed before the service date (1,538), submitted after Jan 2026 (219). Full table: [charges_2025.md](charges_2025.md), section 7.
- Group = `ENCOUNTER_NUMBER`; prediction date = `SUBMIT_DATE`; use `CPT_BASE_CODE_ONLY` (not `CPT`).
- Empty modifiers / DX2-12 = "not applicable" (fill `'NONE'` in Step 8).

### ✅ Step 2. The target
**Do**
- Parse the reason codes in `LBL_FIRST_DENIAL_MESSAGE` / `LBL_DENIAL_REASON`.
- **Relabel to 0** the denials whose codes are only expected adjustments: CO24 (capitation), CO45 (contractual), OA23 (prior payer), PR1-3 (patient cost share).
- Check denials that came **after** a payment (`LBL_FIRST_DENIAL_DATE` > `LBL_FIRST_RESPONSE_DATE`): secondary-payer or post-payment denials?
- Final **actionable denial rate** (stage 1 target); rate by month.
- For stage 2: `LBL_DENIAL_CATEGORY` counts, the missing share, and whether missing categories can be filled from the reason codes.

**Decide**
- Final definition of `is_denied` (1 / 0).
- The 8-10 root-cause classes for stage 2 (see the best-practices doc, section 2). *Deferred: decide before Step 16.*

**Result**
- **`is_denied` = 69,149 / 445,951 (15.5%)**. 53,916 extract denials relabelled to 0 (only CO24 / CO45 / OA23 / CO23 / PR1-3).
- Remark-only (1,683) and no-code (14) messages on lines > $0 count as denied.
- Any denial counts, whether the line was paid before or after it. 24,154 were paid first, then denied (flag `LBL_PAID_THEN_DENIED`, for Step 14). **Superseded 2026-12-09 (Step 17c / 2f): a first denial after a real payment (> $0) is now not a denial.**
- Monthly rate stable at 13-19%, slightly higher from Sep 2025; no drop in the latest months.

### ✅ Step 3. Validation split (before learning anything from the data)
**Do**
- Split **by time** on the **`SUBMIT_DATE` month**: proposed train Jan-Aug 2025 (≈ 279k), validation Sep-Oct 2025 (≈ 76k), test Nov 2025 - Jan 2026 (≈ 91k).
- Keep every line of an **encounter** on the same side (group by `ENCOUNTER_NUMBER`; each encounter takes its earliest `SUBMIT_DATE` month).
- Check the size and denial rate of each part.
- Then take the **~100k-line sample of whole encounters from the training part** (stratified by month × denied) for EDA and tuning.

**Decide**
- The exact months for each part.

**Result**

| Part | Months (encounter's earliest) | Lines | Encounters | Denial rate | Share |
|---|---|---|---|---|---|
| **Train** | Jan - Aug 2025 | 279,875 | 161,409 | 14.5% | 62.8% |
| **Validation** | Sep - Oct 2025 | 75,672 | 43,342 | 16.9% | 17.0% |
| **Test** | Nov 2025 - Jan 2026 | 90,404 | 55,066 | 17.4% | 20.3% |

- No encounter is in more than one part. 4,269 lines (1%) were added to a visit later and follow their encounter into the earlier part.
- The denial rate rises over time (14.5% → 17.4%): choose the decision threshold on validation, not train (Step 14).
- **Training sample `sample_df`**: 100,455 lines / 57,672 whole encounters, stratified by encounter month × any denied; denial rate 14.5% (= train); monthly mix within 0.2 points of train.

---

## Part 2: Exploratory data analysis (on the training part only)

### ✅ Step 4. Univariate EDA: one feature group at a time
- Groups: patient, service (CPT, modifiers, units, POS), diagnosis, providers, facility, payer, money / RVU, dates.
- For each: missing %, distinct values, top values, distribution (numeric), skew and outliers.
- Write findings → decisions (keep / drop / transform), as in the viva notebook's group notes.

**4a. Column summary: done** (61 candidate columns on `sample_df`: 14 numeric, 47 text). Proposed decisions, to confirm group by group:

| Finding | Columns | Proposal |
|---|---|---|
| Numbers that are really categories | `PLACE_OF_SERVICE` (18 codes), `LOCATION_TAX_ID`, `PHYSICIAN_TAX_ID` (8-9 IDs) | Treat as categories |
| Payer filing limit | `TFL_DAYS` (4 values, 90-365) | Keep as a number; compare with days to submit |
| Heavily skewed money / value | `CHARGES` (median $282, max $223,080), `UNITS` (max 1,000), `MEV_VALUE`, `MCARE_FEE`, `MCAL_FEE` | log1p and / or cap |
| Near-identical RVU columns | `RVU_RATE`, `RVU_RATE_BILLING`, `TOTAL_WRVU` | Probably keep one (confirm in Step 6) |
| Unclear meaning | `MCAL_PROF_COMP` (49.9% missing, 4 values) | Ask the team / check vs denial rate |
| Dates stored as text | `DATE_OF_SERVICE`, `FIRST_BILLED_DATE`, `CHARGE_PROCESS_DATE`, `CREATED_DATE` | Derive timing features, drop the raw dates. Check whether `CREATED_DATE` = `CHARGE_PROCESS_DATE` |
| High-cardinality codes | `DX1` (3,333), `DX2-4`, `CPT_BASE_CODE_ONLY` (826), `PRIMARY_INSURANCE_NAME` (803) | Target encoding; for DX also the ICD-10 3-character category |
| Two referring-provider columns | `ENCOUNTER_REFERRING_PROVIDER` (0.1% missing) vs `REFERRING_PROVIDER_NAME` (42.7% missing) | Keep the encounter-level one |
| "Not applicable" gaps | Secondary insurance columns (76.2% empty), `MODIFIER_1` (70.1%), `MODIFIER_GROUP` (same 70.1%: derived from modifiers?) | `'NONE'` + `has_secondary`; check `MODIFIER_GROUP` for redundancy |
| Probable duplicate | `SPECIALTY` = `RP_SPECIALTY`? (identical stats) | Keep one. `SP_SPECIALTY` (supervising provider) is different |
| No information | `BILLING_SOURCE` (1 value), `MODIFIER_3-4`, `DX5-DX12`, `CPT` | Drop (counts keep the DX / modifier information) |
| Low cardinality | `PROVIDER_GROUP` (11), `PATIENT_GENDER` (3), `CAP_FFS`, `FACILITY_TYPE`, `FACILITY_COUNTY`, `FEE_SCHEDULE_CLASSIFICATION`, `SNF_Y_N` | Keep as categories |

**4b. Group by group**

*Money / value: done, **confirmed 2026-12-07***. Figure: `figures/step4b_money.png`.

| Column | Finding | Proposal |
|---|---|---|
| `CHARGES` | Fee-schedule spikes; median $282, p99 $1,198, max $223,080. Top 1% are genuine expensive procedures (93229, 36478 / 36465 / 36475, 92941, 33361, 27447). Skew 250 → −1.6 after log1p | Keep all; log1p |
| `UNITS` | 98%+ = 1; the 511 lines with > 10 units are drugs per dose unit (J3301, J1010, J7345, J2003, J2795) and allergy testing (95044) | Keep; log1p + `units_gt_1` flag (unit-limit / MUE denials) |
| `RVU_RATE`, `RVU_RATE_BILLING`, `TOTAL_WRVU` | Identical on 100% / 99.8% of lines (ρ 0.999-1.0) | Keep `RVU_RATE`, drop the other two |
| `MEV_VALUE` | Max 124,218 vs p99 542 | log1p; check the extremes in Step 8 |
| `MCARE_FEE` / `MCAL_FEE` | 10.8% / 50% zero (no fee on file) | log1p + "no fee" flags |
| `MCAL_PROF_COMP` | Two states: missing (50%, denial 17.8%) or 0 (50%, denial 11.1%); 139 lines at 0.64-0.8; not tied to one payer | Flag `mcal_prof_comp_missing`; meaning to confirm with the team; check overlap with `MCAL_FEE = 0` in Step 6 |

*Service: done, **confirmed 2026-12-07***. Figure: `figures/step4b_service.png`.

| Column | Finding | Proposal |
|---|---|---|
| `CPT_BASE_CODE_ONLY` | 826 codes; top 10 = 63% of lines, top 50 = 84.6%; 601 codes have < 20 lines (2.5% of lines). Mostly E/M visits (99214, 99233, 99291, 99204, 99223, 99213, 99215, 99239), cardiology (93306, 93010, 93000, 93297), billable HCPCS (G9012, G9008, J-drugs, A-supplies). CPT Cat I 90.5%, HCPCS 10% | Target encoding with smoothing; add `code_type` (CPT / HCPCS G / J / A …); maybe a code family in Step 9 |
| `MODIFIER_1`, `MODIFIER_2` | 0 modifiers on 70% of lines, 1 on 26.5%, 2 on 3.4%. Top: 25, 26, U2, AI, AF, 95, 59, U1, RT, LT; `MODIFIER_2`: GQ, L6, AF, SE, 59, 76 | Categories with `'NONE'`; keep `n_modifiers`. 25 / 59 (bundling) and 95 / GQ (telehealth) are likely strong signals |
| `MODIFIER_GROUP` | The modifiers concatenated (AI + AF = AIAF); missing exactly when `MODIFIER_1` is (100%) | Drop (redundant) |
| `PLACE_OF_SERVICE` | 11 office 52.9%, 21 inpatient 31.7%, 27 outreach 6.2%, 22 outpatient hospital 4.0%, 10 telehealth home 2.4%, 31 SNF 1.8%, others < 1% | Category; group places < 0.5% into "other" |

*Diagnosis: done, **confirmed 2026-12-07***. Figure: `figures/step4b_diagnosis.png`.

| Column(s) | Finding | Proposal |
|---|---|---|
| All DX | 100% valid ICD-10, but 96.7% written with a dot (`E11.65`) and 3.3% without (`E1165`) | Remove dots, uppercase (Step 7), or one diagnosis becomes two codes |
| `DX1` | 3,333 codes (top 20 = 38.4%; codes < 20 lines = 10.3% of lines); 883 three-character categories (rare = 3.1% of lines). Chapters: I circulatory 24.0%, J respiratory 11.3% (J96 respiratory failure is the top category), Z 11.0% (Z59 housing / social: Z5900 homelessness is the top code), R 9.1%, E 8.3% | Features at three levels: full code (target-encoded), 3-character category (target-encoded), chapter letter (category) |
| `DX2-DX4` | 64% / 55% / 48% present; background conditions (I10, E785, E669, A419) | 3-character category, target-encoded, `'NONE'` when empty |
| `n_dx` | 1: 36.0%, 2: 8.9%, 3: 7.2%, **4: 45.4%**, 5-12: 2.9%. The spike at 4 = the claim-form limit of 4 diagnosis pointers per line; 5-12 are probably claim-level. No line repeats a diagnosis | Keep `n_dx`; optional `dx_over_4` flag. DX5-12 columns dropped (agreed) |
| Idea for Step 9 | Medical-necessity denials depend on the procedure × diagnosis pairing | CPT × DX1-category, target-encoded |
| Note for Step 5 | Z59 (homelessness) likely tied to outreach (POS 27) / ECM claims | Check its denial rate |

*Payer: done, **confirmed 2026-12-07***. Figure: `figures/step4b_payer.png`.

| Column(s) | Finding | Proposal |
|---|---|---|
| `PRIMARY_INSURANCE_NAME` → `PRI_PAYER_SUBGROUPING` → `PRIMARY_INSURANCE_IPA` | A clean hierarchy: 100% of names map to one subgrouping and one IPA. 803 / 209 / 97 values; rare (< 20 lines) = 2.8% / 0.6% / 0.2% of lines. Top: Pomona Valley Medical Group 23.1% (IPA PROMED), Medicare 17.1%, Upland 6.1%, IEHP 6.1%, Health Care LA IPA 4.7% | Use all three levels, target-encoded (detail for plan rules, coarse levels for rare plans) |
| Secondary insurance (name, IPA, subgrouping) | Present on 23.8% of lines; the three are missing together 99.9% = no secondary | `has_secondary` flag + `SEC_PAYER_SUBGROUPING` as a category (`'NONE'`); drop secondary name and IPA |
| `CAP_FFS` | ffs 92.2%, cap 7.8% | Category |
| `TFL_DAYS` | 90 (68%), 180, 365, 120; 313 missing. Fixed for most payers (Medicare 90, IEHP 180, Blue Shield 365) but varies within some (Pomona 90 / 120 / 365): plan-level | Keep as a number; fill missing with the plan's most common value (learned on train); Step 9: "close to the filing limit" from days to submit vs `TFL_DAYS` (timely-filing denials, CO29) |

*Providers: done, **confirmed 2026-12-07***. (No figure: counts only, no provider names printed.)

| Column(s) | Finding | Proposal |
|---|---|---|
| `SPECIALTY` vs `RP_SPECIALTY` | Identical on 100% of lines | Drop `RP_SPECIALTY` |
| `REFERRING_PROVIDER_NAME` vs `ENCOUNTER_REFERRING_PROVIDER` | Same on 99.3% where both exist; the name column is 42.7% empty | Drop `REFERRING_PROVIDER_NAME` |
| `SUPERVISING_PROVIDER`, `SP_SPECIALTY` | Supervisor = rendering provider on 91.5%; `SP_SPECIALTY` = `SPECIALTY` on 97.9% | Drop both; add `supervisor_differs` flag (8.5%) |
| `LOCATION_TAX_ID` vs `PHYSICIAN_TAX_ID` | Same on 97.4% | Keep `LOCATION_TAX_ID` (category) + `tax_id_differs` flag |
| Referring vs rendering | Same provider on 35.9% | `self_referred` flag |
| `SPECIALTY` missing (5.3%) | All 5,360 lines are provider group `CMG-ECM` (2 providers: ECM program staff) | Fill `'ECM'` (not a real gap) |
| Structure | Rendering → specialty 100% nested; specialty → specialty group 77%; provider subgroup → provider group only 39% (two separate groupings) | Keep both groupings |
| `RENDERING_PROVIDER` (160), `ENCOUNTER_REFERRING_PROVIDER` (1,075; 740 with < 20 lines) | Medium / high cardinality | Target encoding (smoothed) |
| `SPECIALTY` (22), `SPECIALTY_GROUP` (24: Cardiology 19.8%, Hospitalist 14.2%, Pulmonary 12.1%, Dermatology 7.8%, …) | | Categories |
| `PROVIDER_GROUP` (11: CMG 69.1%, HCOIE 14.2%, CMG-ECM 6.8%, Lab&Anc 4.5%, …), `PROVIDER_SUBGROUP` (33) | | Categories; rare values → "other" |

*Facility, patient, dates: done, **confirmed 2026-12-07***. Figure: `figures/step4b_patient_dates_facility.png`.

| Column(s) | Finding | Proposal |
|---|---|---|
| `FACILITY_NAME` | 130 facilities; top 1 18.2%, top 10 65.8%; rare = 0.3% of lines | Category / target encoding, rare → "other" |
| `FACILITY_TYPE` | C 61.5% / H 38.5%, fully determined by place of service (C = 11, 27, 10; H = 21, 22, 31) | Drop (POS is more detailed) |
| `FACILITY_COUNTY` | LA 77.9%, SB 22.1% | Category |
| `SNF_Y_N` | Y = 1.6%, looks like POS 31 (1.8%) | Probably redundant: confirm in Step 6, then drop |
| `PATIENT_AGE` | Median 67; 65+ = 55.6%, < 18 = 1.6%; 1-106; 0.1% missing | Number; fill with the train median |
| `PATIENT_GENDER` | F 53.0%, M 47.3%, 100 missing, 1 'U' | Category; missing → 'U' |
| `CREATED_DATE` | = `CHARGE_PROCESS_DATE` on 99.9% | Drop |
| Days service → charge entry | Median 10; p95 77; p99 > 300 | Feature `days_to_entry` |
| Days service → submission | Median 17; p95 85; p99 > 307 | Feature `days_to_submit` |
| Past the filing limit | 3,835 lines (3.8%) submitted after `TFL_DAYS` | `past_filing_limit` flag + `days_left` (likely CO29 timely-filing driver: check in Step 5) |
| Service weekday / year | Weekend 9.7%; 7.3% of services from 2023-2024 | `service_weekday`, `service_month`; raw dates dropped after deriving features |

**Step 4 complete (2026-12-07).** Next: **Step 5, each feature vs the target**.

### ✅ Step 5. Bivariate EDA: each feature vs the target

**5a. Categorical features: done** (bias-corrected Cramér's V; values < 30 lines grouped as RARE; sample denial rate 14.5%).

| Strength | Features (Cramér's V) |
|---|---|
| Strongest (≈ 0.2-0.3) | `SEC_PAYER_SUBGROUPING` 0.29, `CPT_BASE_CODE_ONLY` 0.29, `PRIMARY_INSURANCE_NAME` 0.22, `MODIFIER_1` 0.21, `RENDERING_PROVIDER` 0.21, `FACILITY_NAME` 0.20, `ENCOUNTER_REFERRING_PROVIDER` 0.20, `PRI_PAYER_SUBGROUPING` 0.19, `DX1` 0.19, `PRIMARY_INSURANCE_IPA` 0.18 |
| Medium (≈ 0.12-0.17) | DX1 category 0.17, `PROVIDER_SUBGROUP` 0.17, `MODIFIER_2` 0.16, `code_type` 0.15, `PLACE_OF_SERVICE` 0.14, `SPECIALTY_GROUP` / `SPECIALTY` 0.13, DX2 category 0.13, DX1 chapter 0.12, `PROVIDER_GROUP` 0.12 |
| Weak (< 0.08) | `LOCATION_TAX_ID` 0.07, `CAP_FFS` 0.06, `SNF_Y_N` 0.05, `FEE_SCHEDULE_CLASSIFICATION` 0.05, `PATIENT_GENDER` 0.02, `FACILITY_COUNTY` 0.01 |

Where denials concentrate:
- **Payer subgrouping:** Emanate Health 48.5%, Citrus Valley Physicians 35.9%, Molina 31.1%, Kern Family 23.9%, HealthNet 22.5%; lowest AltaMed 2.6%, Regal 1.8%, **Self Pay 0.7%**, PVHMC 0.4%.
- **Place of service:** 65 (dialysis) 48.8%, 31 (SNF) 26.3%, 27 (outreach) 21.1%, 21 (inpatient) 17.8%; office 11.2%.
- **Modifier 1:** SE 52.9%, AF 45.3%, **93 (audio-only telehealth) 41.4%**, JZ 32.6%, **59 29.7%**, AI 25.7%; lowest TC 9.9%, LT 8.4%, **95 (video telehealth) 7.9%**, 50 6.6%.
- **Code type:** **A-codes (supplies) 56.4%**, J-codes (drugs) 23.3%, G-codes 19.3%, CPT 13.3%.
- **Specialty group:** Pediatrics 27.6%, Nephrology 23.7% (matches POS 65), Internal Medicine 21.8%, Hospitalist 19.4%; lowest Ophthalmology 4.7%, Neurosurgery 4.4%.
- **CAP_FFS:** ffs 15.1%, cap 7.6%.

Decision from 5a: **exclude Self Pay lines** in Step 7 (no insurer, so no payer denial; **confirmed 2026-12-07**).

**5b. Numeric features and flags: done, confirmed 2026-12-07.** Base denial rate 14.5%.

| Flag | Share | Denied if 1 | if 0 | Lift |
|---|---|---|---|---|
| `past_filing_limit` | 3.8% | **37.5%** | 13.6% | **2.6×** |
| `old_service_2023_2024` | 7.3% | 25.1% | 13.6% | 1.7× |
| `no_mcare_fee` | 10.8% | 24.9% | 13.2% | 1.7× |
| `has_secondary` | 23.8% | 23.6% | 11.6% | 1.6× |
| `rvu_zero` | 12.0% | 23.5% | 13.2% | 1.6× |
| `units_gt_1` · `dx1_Z59_homeless` · `has_modifier` | 2.0% · 5.2% · 29.9% | 18.7% · 18.7% · 18.3% | | 1.3× |
| `no_mcal_fee` · `mcal_prof_comp_missing` · `self_referred` · `weekend_service` | 50% · 49.9% · 35.9% · 9.6% | 17.9% · 17.8% · 17.4% · 16.7% | | 1.2× |
| `supervisor_differs` · `dx_over_4` | 8.5% · 2.9% | 15.6% · 15.5% | | 1.1× (weak) |
| `tax_id_differs` | 2.6% | 13.3% | 14.5% | 0.9× (none) |

- **Timing is the clearest pattern:** denial rate by days from service to submission: ≤ 7: 11.4% · 8-14: 12.1% · 15-30: 13.5% · 31-60: 16.7% · 61-90: 17.1% · 91-180: **27.6%** · 181-365: **36.9%** · > 365: **57.6%**. `days_left` < 0: 37.5%; 0-15 days left: 21%.
- Spearman correlations are small (max ±0.11: `MCAL_FEE` −0.11, `days_left` −0.11, `days_to_submit` +0.09, `days_to_entry` +0.09), as expected with a binary target; shapes are non-linear (e.g. `CHARGES`: $100-200 19.2%, $200-300 11.8%, $500-1,000 18.8%), which tree models capture.
- Age: 0-17 23% (pediatrics), others 13-16%. `n_dx` flat (14-16%).

Proposals: keep timing features and flags with lift ≥ 1.2×; **drop `tax_id_differs`** (no signal) and **`dx_over_4`** (weak, covered by `n_dx`); keep `supervisor_differs` (weak but cheap); keep the weak numeric columns until Step 6 / feature importance.

**Step 5 complete (2026-12-07).** Next: **Step 6, features vs each other** (redundancy).
- Numeric: denial rate by bins; Spearman correlation with the target.
- Categorical: denial rate by value; Cramér's V. Main suspects: **payer, CPT, payer × CPT, modifiers, place of service, provider, CAP_FFS**.
- Does missingness predict denial (e.g. no referring provider, no secondary insurance)?

### ✅ Step 6. Multivariate EDA: features vs each other
- Spearman correlation between numeric columns; pairs with |ρ| ≥ 0.7.
- Cramér's V between categorical columns (e.g. specialty vs specialty group, CPT vs CPT base).
- Decide which redundant columns to drop.

**Result: done, confirmed 2026-12-07.** Figure: `figures/step6a_numeric_corr.png`.

| Check | Pair | Value | Proposal |
|---|---|---|---|
| Numeric | `days_to_entry` ~ `days_to_submit` | ρ 0.93 | Drop `days_to_entry` |
| Numeric | `RVU_RATE` ~ `MCARE_FEE` | ρ 0.80 | Drop `RVU_RATE` (keep `MCARE_FEE`: stronger link with denial) |
| Numeric | `TFL_DAYS` ~ `days_left` | ρ 0.77 | Keep both (payer limit vs timing signal) |
| Numeric | `CHARGES` ~ `MEV_VALUE` (and `MEV_VALUE` ~ `MCARE_FEE` 0.69) | ρ 0.74 | Drop `MEV_VALUE` |
| Flags | `mcal_prof_comp_missing` = `no_mcal_fee` | agree 99.9% | Drop `mcal_prof_comp_missing`: **`MCAL_PROF_COMP` is only filled when a Medi-Cal fee exists** (closes the open item) |
| Flags | `no_mcare_fee` ~ `rvu_zero` | agree 96.5% | Drop `rvu_zero` |
| Flags | `no_mcare_fee` ~ `dx1_Z59_homeless` | agree 94.2% | Drop the Z59 flag (DX1 category covers it) |
| Flags | `past_filing_limit` ~ `old_service_2023_2024` | φ 0.44 | Keep both |
| Categorical | `PRI_PAYER_SUBGROUPING` ~ `PRIMARY_INSURANCE_IPA` | V 0.99 | Drop the IPA (revises "all three payer levels": keep plan + subgrouping) |
| Categorical | `SPECIALTY_GROUP` ~ `PROVIDER_SUBGROUP` | V 0.98 | Drop `PROVIDER_SUBGROUP` |
| Categorical | `SPECIALTY` ~ `SPECIALTY_GROUP` | V 0.97 | Drop `SPECIALTY` |
| Categorical | `SNF_Y_N` ~ `PLACE_OF_SERVICE` | V 0.94 (Y = POS 31: 1,589; POS 32: 6; POS 21: 4) | Drop `SNF_Y_N` (closes the Step 4 item) |
| Categorical | `LOCATION_TAX_ID` ~ `PROVIDER_GROUP` | V 0.93 | Drop the tax ID |
| Categorical | `FEE_SCHEDULE_CLASSIFICATION` ~ payer subgrouping | V 0.91 | Drop it (also weak vs target, V 0.05) |
| Categorical | provider group ~ subgroup 0.83, plan ~ subgrouping 0.82, facility ~ POS 0.75; others < 0.7 | | Keep |

Net: drop 12 redundant columns / flags.

---

## Part 3: Preprocessing and features

### ✅ Step 7. Data cleaning decisions
- Apply the Step 1 decisions ($0 lines, date range).
- Drop keys, `FLT_` and `LBL_` columns from the features; drop redundant / near-constant columns, each with a reason.
- Fix types (dates, numbers stored as text such as `UNITS`, `RVU_RATE`).

**Result (2026-12-07).** In `claims_denials.py` as functions `exclude_scope` → `fix_values` → `fix_types` → `drop_columns` (= `clean(df)`), giving **`df_clean`**.

| | Before | After |
|---|---|---|
| Rows | 445,951 | **444,259** (Self Pay removed: 1,692) |
| Columns | 79 | **58** (21 dropped: `DROP_NOW`) |
| DX codes with a dot | 96.7% | 0 (DX1 distinct 6,115 → 6,104) |

- `fix_values`: DX1-12 without dots, uppercase; modifiers and `CPT_BASE_CODE_ONLY` trimmed / uppercase; `PATIENT_GENDER` missing → 'U'.
- `fix_types`: `PLACE_OF_SERVICE` as a text code; `DATE_OF_SERVICE`, `CHARGE_PROCESS_DATE`, `FIRST_BILLED_DATE` as dates.
- `SPECIALTY_GROUP` has no gaps, so no ECM fill was needed (`SPECIALTY` itself was dropped in Step 6).
- **Kept only to build Step 9 features, then dropped** (`DROP_AFTER_FEATURES`): `DX5-DX12`, `MODIFIER_3-4`, `SUPERVISING_PROVIDER`, `SECONDARY_INSURANCE_NAME`, the three raw dates.
- Split after cleaning: train 278,909 (14.6%) · valid 75,371 (17.0%) · test 89,979 (17.5%). `sample_df` rebuilt from `df_clean` with the same encounters: 100,151 lines, 14.5%.

### ✅ Step 8. Missing values and outliers
- Flags first (e.g. `has_referring`, `has_secondary`, `has_dx2`), then fills.
- Fill where the true value is known (e.g. no modifier → "none"); learn medians on train only.
- Caps for implausible values (units, charges), learned on train.

**Result (2026-12-07).** Functions `add_missing_flags` → `fill_not_applicable` → `fill_learned` → `cap_outliers` (= `handle_missing_and_outliers`), giving **`df_ready`** (444,259 rows); `sample_df` rebuilt from it. **No gaps left** in feature / helper columns (keys `CLAIM_ID` 0.27% and `PERSON_NUMBER` 0.12% are handled in Step 9).

| What | Learned on train | Applied |
|---|---|---|
| `has_secondary` flag (before filling) | | 23.9% of lines |
| "Not applicable" → `'NONE'` | | `MODIFIER_1-4`, `DX2-DX12`, `SECONDARY_INSURANCE_NAME`, `SEC_PAYER_SUBGROUPING`, `ENCOUNTER_REFERRING_PROVIDER` (0.25%) |
| `PATIENT_AGE` | median 67 | 0.12% filled |
| `TFL_DAYS` | most common value per plan (1,001 plans) → per subgrouping → overall (90) | 0.01% filled (most earlier gaps were Self Pay) |
| Caps at the train 99.9th percentile | `UNITS` 90, `CHARGES` $3,195, `MCARE_FEE` $1,660, `MCAL_FEE` $299 | ≈ 0.1% of lines in each part (train / valid / test 0.06-0.12%) |

Caps mainly help the linear baseline; tree models are unaffected.

### ✅ Step 9. Feature engineering
- **Timing:** days from service to first billing; compared with `TFL_DAYS` (filing limit).
- **Claim context:** lines on the claim, total claim charges, distinct CPTs, same CPT repeated.
- **Duplicates:** same patient + date + CPT billed earlier (count only earlier copies: no leakage).
- **Counts:** number of diagnoses, number of modifiers.
- **History (time-safe):** past denial rate by payer, CPT, payer × CPT, provider, computed only from earlier months. *Decided: handled by target encoding in Step 10 instead (cross-fitted on train).*
- Later: CMS NCCI bundling pairs and MUE unit limits.

**Result (2026-12-07).** Functions `timing_features` → `count_and_flag_features` → `code_level_features` → `claim_context_features` → `duplicate_features`, then the 15 helper columns dropped (= `engineer`), giving **`df_fe`** (444,259 rows, 70 columns); `sample_df` rebuilt from it. No gaps in the new features.

| Group | Features | On train |
|---|---|---|
| Timing | `days_to_submit`, `days_left`, `past_filing_limit`, `old_service`, `service_weekday`, `service_month`, `weekend_service` | mean 31 days to submit; 3.9% past the filing limit; 7.6% old services |
| Counts | `n_dx`, `n_modifiers`, `has_modifier` | 2.8 diagnoses on average; 29.9% with a modifier |
| Flags | `units_gt_1`, `no_mcare_fee`, `no_mcal_fee`, `self_referred`, `supervisor_differs` | 2.0% / 10.6% / 49.9% / 35.6% / 8.6% |
| Code levels | `code_type`, `DX1_cat`, `DX1_chapter`, `DX2_cat`-`DX4_cat` | CPT 251,687 · G 18,549 · J 4,676 · A 3,877 · other 120 |
| Claim context (`CLAIM_ID`, else encounter) | `claim_lines`, `claim_total_charges`, `claim_distinct_cpt`, `claim_same_cpt_lines` | 2.6 lines per claim (max 45); same code repeated: 17.8% denied vs 13.8% |
| Duplicates | `prior_same_service_lines` (copies processed on or before this line) | 1 copy 14.3% denied · 2: 18.3% · 3+: 24.6% |

Decision: **`service_month` dropped** (confirmed 2026-12-07): the split is by time (train Jan-Aug, test Nov-Jan), so test months are rare / unseen in training.

### ✅ Step 10. Encoding and scaling
- One `ColumnTransformer`: one-hot for low-cardinality, rare grouping for medium, target encoding (or native categorical) for CPT / DX / payer / provider, scaling for numeric (for the linear models).

**Result (2026-12-07).** `preprocessor` fitted on **train only**; **48 input columns → 121 features**. `X_train` 278,909 × 121 · `X_valid` 75,371 × 121 · `X_test` 89,979 × 121; **no NaN** in any part. Targets `y_train`, `y_valid`, `y_test`.

| Group (list in code) | Encoding | Columns |
|---|---|---|
| `TARGET_ENC`: `CPT_BASE_CODE_ONLY`, `DX1`, `DX1_cat`, `DX2_cat`-`DX4_cat`, `PRIMARY_INSURANCE_NAME`, `PRI_PAYER_SUBGROUPING`, `SEC_PAYER_SUBGROUPING`, `RENDERING_PROVIDER`, `ENCOUNTER_REFERRING_PROVIDER`, `FACILITY_NAME` | `TargetEncoder` (binary, smooth='auto', 5-fold cross-fitting on train) | 12 |
| `ONE_HOT`: `PLACE_OF_SERVICE`, `code_type`, `DX1_chapter`, `SPECIALTY_GROUP`, `PROVIDER_GROUP`, `FACILITY_COUNTY`, `CAP_FFS`, `PATIENT_GENDER`, `MODIFIER_1`, `MODIFIER_2` | One-hot; values < 0.5% → "infrequent" (also used for unseen values) | 83 (8 infrequent groups) |
| `LOG_SCALE`: `CHARGES`, `UNITS`, `MCARE_FEE`, `MCAL_FEE`, `claim_total_charges` | log1p + StandardScaler | 5 |
| `SCALE`: age, `TFL_DAYS`, `days_to_submit`, `days_left`, `n_dx`, `n_modifiers`, claim context, `prior_same_service_lines`, `service_weekday` | StandardScaler | 11 |
| `FLAGS`: `past_filing_limit`, `old_service`, `weekend_service`, `has_modifier`, `units_gt_1`, `no_mcare_fee`, `no_mcal_fee`, `self_referred`, `supervisor_differs`, `has_secondary` | Passthrough (0 / 1) | 10 |

- Target-encoded values average 0.145 on train (= the train denial rate), as expected.
- **Known limitation:** the encoder's internal folds split lines, not encounters, so the *training* score may look slightly optimistic. Validation / test are unaffected. If Step 11 shows a large train-valid gap, switch to an encounter-grouped encoder.

---

## Part 4: Models (stage 1: denied yes / no)

### ✅ Step 11. Baseline models
- Dummy (most frequent, stratified), logistic regression, random forest, LightGBM / XGBoost / CatBoost with default settings.
- Metrics: **PR-AUC**, ROC-AUC, recall at the top 10% riskiest lines, F1 at the best threshold.

**Result (2026-12-07).** Trained on `X_train`, scored on `X_valid` (valid denial rate 17.0% = PR-AUC of a random model). Table saved: `figures/step11_baselines.csv`. CatBoost not installed, so not run.

| Model | Valid PR-AUC | ROC-AUC | Recall top 10% | Precision top 10% | Best F1 | Train PR-AUC | Gap | Time |
|---|---|---|---|---|---|---|---|---|
| Dummy (stratified) | 0.169 | 0.50 | 14.3% | 16.8% | 0.29 | 0.146 | | 0 s |
| Logistic regression | 0.471 | 0.82 | 36.5% | 61.9% | 0.55 | 0.557 | 0.09 | 45 s |
| **Random forest** (200 trees, min leaf 5) | **0.676** | **0.88** | **43.8%** | **74.4%** | **0.62** | 0.923 | **0.25** | 93 s |
| LightGBM (defaults) | 0.614 | 0.86 | 41.2% | 69.9% | 0.60 | 0.715 | 0.10 | 4 s |
| XGBoost (defaults) | 0.640 | 0.86 | 42.0% | 71.2% | 0.60 | 0.780 | 0.14 | 5 s |

- All models beat the floor 3-4×. Random forest is best on validation but over-fits (train 0.92). Boosting is close with a smaller gap and default settings (LightGBM only 100 trees), so tuning should lift it.
- Logistic regression is clearly weaker: denials depend on combinations (payer × code × modifier).
- Top-10% recall ceiling = 10% / 17% = 58.8%; random forest reaches 43.8%.
- Boosting gaps are moderate, so the Step 10 target-encoding limitation looks manageable.
- **LightGBM top features (share of gain):** `SEC_PAYER_SUBGROUPING` 19.7%, `CPT_BASE_CODE_ONLY` 19.1%, `PRIMARY_INSURANCE_NAME` 11.1%, `PRI_PAYER_SUBGROUPING` 6.1%, `RENDERING_PROVIDER` 5.8%, `days_to_submit` 3.0%, modifiers (2 infrequent, 1 NONE, 1 AF, 2 L6), `days_left`, `claim_total_charges`, `DX1`, `CHARGES`, `ENCOUNTER_REFERRING_PROVIDER`.

### ✅ Step 12. Hyperparameter tuning
- RandomizedSearchCV on a sample, time-aware folds; early stopping on the validation months.

**Result (2026-12-07).** `RandomizedSearchCV` (scoring = average precision) on the training sample (100,151 lines), with 4 **time-ordered folds** (expanding window, checked on May / Jun / Jul / Aug 2025). Best setting refitted on the full training part, scored on validation. Saved: `figures/step12_tuned.csv`, `figures/step12_best_params.json`. Step 11 is no longer re-run (`RUN_BASELINES = False`; results loaded from the CSV).

| Model (settings tried) | CV PR-AUC | Valid PR-AUC | Baseline → tuned | Recall top 10% | Precision top 10% | Best F1 | Train PR-AUC | Gap | Time |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM (12) | 0.655 | 0.658 | 0.614 → 0.658 (+0.044) | 42.6% | 72.2% | 0.62 | 0.793 | **0.14** | 9 min |
| XGBoost (12) | 0.650 | 0.669 | 0.640 → 0.669 (+0.029) | 43.8% | 74.3% | 0.62 | 0.951 | 0.28 | 10 min |
| **Random forest** (6) | 0.660 | **0.681** | 0.676 → 0.681 (+0.005) | **44.2%** | **74.9%** | 0.62 | 0.951 | 0.27 | 22 min |

Best settings:
- **LightGBM:** num_leaves 127, min_child_samples 100, learning_rate 0.03, n_estimators 300, subsample 0.9, colsample_bytree 0.9, reg_lambda 1.
- **XGBoost:** max_depth 10, min_child_weight 1, learning_rate 0.03, n_estimators 1,000, subsample 0.7, colsample_bytree 0.7, reg_lambda 1.
- **Random forest:** max_depth None, min_samples_leaf 5, max_features 0.2 (300 trees).

Findings:
- CV and validation agree (0.65-0.68), so the time-ordered CV is a reliable guide.
- All three are close; random forest slightly ahead. LightGBM over-fits the least.
- LightGBM chose only 300 trees at a low learning rate: likely under-trained, so early stopping with more trees is the obvious next try.
- Plateau ≈ 0.68: further gains more likely from representation (LightGBM native categoricals, payer × CPT target encoding), an MLP comparison and an ensemble.

**12b. Improvement experiments (2026-12-07).** Saved: `figures/step12b_candidates.csv`. Step 12 search now skipped (`RUN_TUNING = False`): the three tuned models are refitted from `figures/step12_best_params.json` (~12 min, mostly the random forest).

| Candidate | Valid PR-AUC | ROC-AUC | Recall top 10% | Precision top 10% | Best F1 |
|---|---|---|---|---|---|
| Ensemble: LightGBM + RF + XGB | **0.683** | 0.880 | 44.2% | 75.0% | 0.626 |
| Ensemble: LightGBM + RF | 0.682 | 0.881 | 43.9% | 74.5% | 0.628 |
| **Random forest (tuned)** | **0.681** | 0.880 | 44.2% | 74.9% | 0.622 |
| Ensemble: all four (incl. MLP) | 0.678 | 0.878 | 44.3% | 75.2% | 0.624 |
| Ensemble: LightGBM + RF + MLP | 0.674 | 0.877 | 44.3% | 75.2% | 0.620 |
| XGBoost (tuned) | 0.669 | 0.869 | 43.8% | 74.3% | 0.622 |
| LightGBM, early stopping (632 trees) | 0.668 | 0.872 | 43.6% | 73.9% | 0.620 |
| LightGBM ES + payer × CPT | 0.667 | 0.872 | 43.1% | 73.1% | 0.622 |
| LightGBM (tuned, 300 trees) | 0.658 | 0.871 | 42.6% | 72.2% | 0.620 |
| MLP (128, 64) | 0.601 | 0.832 | 42.0% | 71.3% | 0.575 |

- **Early stopping** lifted LightGBM 0.658 → 0.668 (slightly optimistic: stopping chosen on validation).
- **Payer × CPT** (8,924 subgrouping × CPT, 22,920 plan × CPT combinations) added nothing: too sparse; the trees already combine payer and code. Not used.
- **MLP** clearly below the trees (0.601; train 0.759), and it lowers ensembles.
- **Ensembles** add at most +0.002 over the random forest.
- **Plateau ≈ 0.68 across all approaches**: the limit is the information in the features, not the model. Next gains need new information: more months of data, CMS NCCI / MUE edit tables, authorization / eligibility data, payer policy changes.

**12c. CatBoost with native categorical features (done 2026-12-08).** CatBoost 1.2.10 on the 22 categorical columns as raw text (`CB_CAT` = `TARGET_ENC` + `ONE_HOT`) plus raw numbers / flags (`CB_NUM`), with its own ordered target statistics and category combinations (`max_ctr_complexity=2`); 3,000 iterations max, learning rate 0.08, depth 8, early stopping on validation PR-AUC (150 rounds). Also tests ensembles: CatBoost + RF, CatBoost + RF + LightGBM ES, CatBoost + RF + XGB + LightGBM ES. Output: `figures/step12c_candidates.csv` + top features in the console.

**Result (2026-12-08; the 2026-12-07 run was interrupted during Step 10 and re-run):**

| Candidate | Valid PR-AUC | ROC-AUC | Recall top 10% | Precision top 10% | Best F1 |
|---|---|---|---|---|---|
| **Ensemble: CatBoost + RF** | **0.709** | **0.890** | **45.8%** | **77.7%** | **0.649** |
| Ensemble: CatBoost + RF + LightGBM ES | 0.702 | 0.888 | 45.6% | 77.5% | 0.643 |
| Ensemble: CatBoost + RF + XGB + LightGBM ES | 0.698 | 0.886 | 45.3% | 76.9% | 0.639 |
| **CatBoost alone** (best iteration 1,323; 21 min) | **0.697** | 0.882 | 45.6% | 77.4% | 0.646 |
| previous best ensemble (LightGBM + RF + XGB) | 0.683 | 0.880 | 44.2% | 75.0% | 0.626 |
| previous best single (random forest, tuned) | 0.681 | 0.880 | 44.2% | 74.9% | 0.622 |

- **CatBoost broke the 0.68 plateau**: alone +0.016 over the random forest (train PR-AUC 0.910, gap 0.21); averaged with the random forest +0.028 (different model types make different mistakes). Adding LightGBM / XGBoost does not help further.
- **Correction to 12b:** the plateau was partly the *representation* (one target-encoded number per code), not only missing information. Native categorical handling with category combinations recovers some of it.
- CatBoost top features (%): `PRI_PAYER_SUBGROUPING` 11.8, `SEC_PAYER_SUBGROUPING` 7.9, `PRIMARY_INSURANCE_NAME` 6.9, `CPT_BASE_CODE_ONLY` 6.8, `ENCOUNTER_REFERRING_PROVIDER` 5.0, `claim_total_charges` 4.6, `RENDERING_PROVIDER` 4.5, `MODIFIER_1` 4.2, `days_to_submit` 3.9, `DX1` 3.4, `PATIENT_AGE` 3.2, `claim_lines` 2.4, `MODIFIER_2` 2.3, `SPECIALTY_GROUP` 2.2, `MCARE_FEE` 2.1.
- Caution: CatBoost's stopping point and the ensemble choice were made on validation, so these scores are slightly optimistic; the untouched test months give the honest number.

### ✅ Step 13. Model comparison
- Table: baseline vs tuned, per model; advantages / disadvantages.

**Decision (2026-12-08): final model = average of CatBoost (native categoricals) and the tuned random forest** (validation PR-AUC 0.709, ROC-AUC 0.890, recall in the riskiest 10% 45.8%, precision 77.7%, best F1 0.649).

| Option | Valid PR-AUC | Why not chosen / chosen |
|---|---|---|
| **A. CatBoost + random forest (chosen)** | **0.709** | Best score; the two models make different mistakes |
| B. CatBoost alone | 0.697 | One model, but 0.012 lower |
| C. Random forest alone | 0.681 | Simplest, clearly behind |
| Adding LightGBM / XGBoost / MLP to the average | 0.674-0.702 | No gain or worse |

Cost: two models (~21 min CatBoost + ~10 min random forest to train). Scores are slightly optimistic (stopping point and ensemble picked on validation); confirm on the test months.

### ✅ Step 14. Error analysis and threshold
- Confusion matrix; recall by payer, by CPT group, by denial category; dollar-weighted results.
- Choose the decision threshold for the review capacity (e.g. the riskiest 10% of lines).

**Result (2026-12-08).** Final model (CatBoost + random forest average) trained and saved in `artifacts/` (22.6 min): reproduces valid PR-AUC 0.709 / ROC-AUC 0.890. Validation: 75,371 lines, 12,792 denied (17.0%), denied charges $4,778,729. Saved: `figures/step14_operating_points.csv`.

| Rule | Threshold | Flagged | Precision | Recall | Denied $ caught |
|---|---|---|---|---|---|
| Review top 5% | 0.78 | 3,769 | 90.8% | 26.8% | 21.2% |
| Review top 10% | 0.50 | 7,538 | 77.7% | 45.8% | 36.4% |
| Review top 15% | 0.32 | 11,306 | 68.2% | 60.3% | 58.4% |
| Review top 20% | 0.23 | 15,075 | 59.5% | 70.1% | 73.1% |
| Review top 30% | 0.12 | 22,612 | 46.1% | 81.6% | 84.2% |
| **Probability ≥ 0.3** (proposed) | 0.30 | 12,108 (16.1%) | **66.3%** | **62.8%** | **63.3%** |
| Best F1 | 0.27 | 13,252 (17.6%) | 63.8% | 66.1% | |

- Best-F1 confusion matrix (0.27): TP 8,454 · FN 4,338 · FP 4,798 · TN 57,781.
- **Decision (2026-12-08): threshold = 0.60** (precision first: a missed denial goes through the normal process, while false alarms cost reviewer time and trust). On validation: flags 8.0% of lines (≈ 700 per week), precision 82.1%, recall 38.6%, denied $ caught 30.4%. Plan: pilot at 0.60; lower to 0.50 once the team trusts the flags and has capacity; optional two tiers (≥ 0.70 fix before submitting, 0.30-0.70 check if time allows). The probability is the average of CatBoost and random forest; it is not calibrated, so rely on the measured precision at the threshold.
- Earlier proposal (0.30: precision 66.3%, recall 62.8%) not chosen.
- **Strong:** payers Pomona Valley (PR-AUC 0.86), IEHP 0.81, LA Care 0.72, Medicare 0.69; POS 65 dialysis 0.96, 31 SNF 0.76, 21 inpatient 0.72; A-codes 0.97, J-codes 0.76; hospitalist 0.81, dermatology 0.80, internal medicine 0.79.
- **Weak:** Health Care LA IPA 0.36 (3% denied), Kern 0.50, Blue Shield 0.50, Upland 0.59; POS 10 telehealth 0.59; G-codes 0.61; electrophysiology 0.55.
- **Recall by denial category (at 0.27):** Appeal Decision Upheld 94%, Primary Paid Maximum 87%, **Inclusive (bundling) 84%**, PQRS 75%, **Timely Filing 75%**, Maximum Benefit 73%, Eligibility 65%, Payer Guidelines 60%, Authorization 58%, Additional Information 46%, **Duplicate 27%**.
  - Duplicates depend on other claims sent around the same time: add a **rule-based duplicate check** before submission.
  - Authorization / eligibility need data not in this extract (auth numbers, eligibility checks).
- **Paid-then-denied** (`LBL_PAID_THEN_DENIED`): recall 58.5% vs 69.4% for denied-first, as expected (later events).

### ✅ Step 15. Final stage 1 model
- Refit on train + validation; report once on the untouched test months.
- Feature importance / SHAP: why lines are flagged.

**Done (2026-12-08):** the saved final model (`artifacts/`) is scored **once** on the test months (Nov 2025 - Jan 2026) at **threshold 0.60** (plus 0.3-0.7 for reference, and by month). Then **SHAP drivers** from the CatBoost half: top-3 features that raised each flagged line's risk (`artifacts/test_flagged_drivers.csv`, line level, git-ignored), the most common first driver, and global mean-|SHAP| importance (`figures/step15_shap_global.csv` / `.png`). Outputs: `figures/step15_test_thresholds.csv`, `figures/step15_shap_global.csv` / `.png`.

**Result (2026-12-08): Stage 1 holds on unseen months.**

| | Test (Nov 2025 - Jan 2026) | Validation |
|---|---|---|
| Lines / denied | 89,979 / 15,730 (17.5%); denied charges $7,278,362 | 75,371 / 12,792 (17.0%) |
| PR-AUC | **0.699** | 0.709 |
| ROC-AUC | **0.890** | 0.890 |
| At 0.60: flagged / precision / recall / denied $ | **7.7% / 81.1% / 35.9% / 25.9%** | 8.0% / 82.1% / 38.6% / 30.4% |

- Confusion matrix (test, 0.60): TP 5,640 · FN 10,090 · FP 1,311 · TN 72,938 (≈ 4 real denials per false alarm). *Superseded after the CO246 relabel (see Step 16): test precision 79.0%, recall 37.0%, PR-AUC 0.699.*
- By month (test): Nov PR-AUC 0.703, precision 79.2%, recall 39.0% · Dec 0.701, 82.0%, 32.3% · Jan 0.686, 84.3%, 36.1%: stable.
- Other thresholds (test): 0.30: 17.1% flagged, P 64.5%, R 63.2% · 0.40: 12.5%, 70.3%, 50.3% · 0.50: 9.7%, 75.4%, 41.8% · 0.70: 5.7%, 87.6%, 28.6%.
- **SHAP, main driver of a flag** (6,951 flagged test lines): `SEC_PAYER_SUBGROUPING` 32.3% (e.g. Medicare primary + Medi-Cal plan secondary: COB), `MODIFIER_1` 19.6%, `CPT_BASE_CODE_ONLY` 18.5%, `PRI_PAYER_SUBGROUPING` 12.3%, `days_to_submit` 4.9%; then plan, rendering provider, modifier 2, referring provider, POS, prior copies (1-3% each).
- **SHAP global importance** (mean |SHAP|, 20,000 test lines): payer subgrouping 0.30, plan 0.26, secondary payer 0.22, procedure code 0.21, rendering provider 0.14, referring provider 0.14, modifier 1 0.14, DX1 0.10, claim lines 0.09, age 0.09, Medicare fee 0.08, claim total charges 0.08, days to submit 0.08, same code repeated 0.08, prior copies 0.07.
- Driver text names providers when a provider is a driver (staff, not patients): keep that in mind when sharing `artifacts/test_flagged_drivers.csv`.

- SHAP note: CatBoost computes SHAP natively; the random forest half would need the `shap` library and is slow on 300 deep trees, so the explanation uses CatBoost (the stronger half). Values are in log-odds; they explain the model's reasoning, not real-world cause, and they are not the payer's denial reason (that is Stage 2).
- Still open for later: refit on train + validation before deployment (more recent data), and optional probability calibration (fitted on validation) if billers will see the probabilities.

---

## Part 5: Stage 2 (denial category) and delivery

### ✅ Step 16. Category model (Stage 2): "if this line is denied, which root cause?"
- Denied lines only (from Step 2), the 8-10 root-cause classes, the same split and features.
- Metrics: macro F1, per-class recall, top-3 accuracy.

**Plan (written 2026-12-08, to start after Step 15).** Same step-by-step way as Stage 1.

| Sub-step | Do | Decide |
|---|---|---|
| **16a. Data** | Take the denied lines (`is_denied = 1`, ≈ 69k) from `df_fe`, keeping the same `split` (train / valid / test by encounter month). Label source: `LBL_DENIAL_CATEGORY` (first listed category), `LBL_FIRST_DENIAL_MESSAGE` / `LBL_DENIAL_REASON` (reason codes) | Use the first category only, or the main one when several are listed |
| **16b. Category inventory** | Counts of `LBL_DENIAL_CATEGORY` (674 raw values in the denials table; often several joined with commas), the missing share (≈ 39% in the denials table), and reason codes (CARC / RARC) per category | |
| **16c. Root-cause classes** | Map raw categories + reason codes to **about 8-10 classes** (best-practices doc, section 2). Draft below | The final class list; what to do with non-root-cause categories |
| **16d. Fill missing categories** | Map missing categories from the reason codes (e.g. CO197 → Authorization, CO29 → Timely filing, CO97 / CO236 → Coding / bundling, CO16 → Additional information, CO18 → Duplicate, CO22 / CO23 → COB, CO119 → Benefit limits, CO27 / CO31 / CO109 → Eligibility) | Lines that stay unmapped: drop, or "Other" |
| **16e. Class balance** | Class shares on train; rare classes merged into "Other" | Class weights or not |
| **16f. Features** | Reuse the Stage 1 features (`preprocessor` / CatBoost raw columns). Note: the Stage 1 target encoding is for "denied yes / no"; Stage 2 needs its own encoding (multi-class target encoding, or CatBoost native categoricals) | |
| **16g. Models** | Baselines (most frequent, logistic regression), then CatBoost multi-class and random forest; tune on time-ordered folds as in Step 12 | |
| **16h. Evaluate** | Macro F1, per-class recall / precision, **top-3 accuracy**, confusion matrix between classes, on validation; one-time test check | |

**Draft root-cause classes** (from Step 14's category recall table; to confirm in 16c):

| Class | Raw categories / codes (examples) | Who fixes it |
|---|---|---|
| Eligibility / coverage | "Eligibility related issue"; CO27, CO31, CO109 | Front desk / registration |
| Authorization / referral | "Authorization"; CO197, CO198, CO15 | Prior-auth team |
| Coding: bundling / inclusive | "Inclusive"; CO97, CO236 | Coders |
| Coding: other (modifier, diagnosis, medical necessity) | CO4, CO11, CO50; "CPT Denial", "Diagnosis" | Coders |
| Timely filing | "Timely Filing"; CO29 | Billing |
| Missing information / records | "Additional Information Required", "Medical Records Required"; CO16 | Billing / clinic |
| Duplicate | "Duplicate"; CO18 | Billing |
| Coordination of benefits | "Primary Paid Maximum"; CO22 | Billing / COB |
| Benefit limits | "Maximum Benefit Reached"; CO119 | Patient / financial counselling |
| Payer guidelines / other | "Payer Guidelines", rare categories | Billing |

Open questions for 16c: "Appeal Decision Upheld" (an appeal outcome, not a root cause: map from its reason codes or drop), "PQRS codes" (quality-reporting codes: drop or "Other").

**16a / 16b result (2026-12-08).**
- **69,136 denied lines**: train 40,614 · valid 12,792 · test 15,730 (Stage 1 split).
- `LBL_DENIAL_CATEGORY`: **missing only 6.5%** (the 39% earlier included the $0 quality lines removed in Step 1); 378 raw values, **32 distinct first categories**; 15.8% of lines list several (up to 5).
- First categories: Eligibility 17.6% · Inclusive 17.4% · Authorization 8.4% · Additional Information 6.9% · Duplicate 6.9% · Timely Filing 6.8% · (missing) 6.5% · Maximum Benefit 4.4% · Payer Guidelines 4.3% · Primary Paid Maximum 3.7% · Appeal Decision Upheld 3.5% · CPT Denial 3.1% · Non Covered 2.5% · Provider Related 1.8% · Modifier Related 1.5% · PQRS codes 1.2% · others < 1%.
- **Reason codes (CARC) are present on 97.5% of denied lines, and only 0.8% have more than one.**
- **The categories are inconsistent; the CARC codes are not:** Inclusive = CO97 89%, Timely Filing = CO29 86%, Maximum Benefit = CO119 97%, Duplicate = CO18 / OA18 93%, Authorization = CO197 / OA197 77% (consistent); but **Appeal Decision Upheld = CO22 88%** and **Primary Paid Maximum = CO22 87%** (both really COB), Eligibility = CO22 27% + B11 31%, **Payer Guidelines = CO16 58%** (missing information), missing category = mostly CO16 (3,350); **PQRS codes = CO246 99%** (non-payable reporting code: not a real denial).

**16c decision (confirmed 2026-12-08): build the classes from the line's main CARC number** (any group prefix: CO / OA / PI / PR), with the category name only as a fallback.

| # | Class | CARC numbers (examples) | Who fixes it |
|---|---|---|---|
| 1 | Coordination of benefits / wrong payer | 22, B11, 109 | Billing / COB |
| 2 | Eligibility / coverage | 27, 31, 26, 177, 200 | Front desk |
| 3 | Authorization / referral | 197, 198, 15, 243 | Prior-auth team |
| 4 | Bundling / inclusive | 97, P14, 234 | Coders |
| 5 | Coding: modifier / diagnosis / procedure | 4, 11, 236, 5, 6, 167, 50 | Coders |
| 6 | Missing information / records | 16, 226, 252, A1 | Billing / clinic |
| 7 | Duplicate | 18, B13 | Billing |
| 8 | Timely filing | 29 | Billing |
| 9 | Non-covered / benefit limit | 96, 204, 49, 119, 35 | Patient / financial counselling |
| 10 | Provider / credentialing | B20, 208, B7 | Credentialing |
| - | Other | anything else | |
| - | **Exclude** | **246** (reporting-only code) | not a real denial |

**Stage 1 knock-on (confirmed 2026-12-08):** **CO246** (and OA / PI / PR 246) added to the expected adjustments, so these lines are no longer denied (~800 lines). The final-model block now saves the number of denied lines with the predictions and **retrains automatically when the target changes**; Stage 1 retrained on 2026-12-08 (33 min): `is_denied` 68,152 (15.3%; was 69,149). **Validation PR-AUC 0.700 / ROC-AUC 0.889** (was 0.709 / 0.890); at 0.60: 8.0% flagged, precision 80.8%, recall 40.1%, denied $ 30.8%. **Test PR-AUC 0.699 / ROC-AUC 0.891**; at 0.60: 8.1% flagged, **precision 79.0%, recall 37.0%**, denied $ 27.0% (TP 5,751 · FP 1,525 · FN 9,786 · TN 72,917). Precision fell ~2 points because the CO246 lines were easy 'denials'; the new numbers are the honest ones, and validation and test now agree (0.700 vs 0.699).

**16c / 16d implementation:** `CLASS_BY_CARC` (CARC numbers → class) in `claims_denials.py`; fallback `CLASS_BY_CATEGORY` (first category name → class) when no reason code maps; otherwise 'Other'. Output: class counts per split, the top codes left in 'Other', and a check of class vs original category.

**16c / 16d / 16e result (2026-12-08).** 68,139 denied lines: mapped by reason code 93.5%, by category fallback 5.4%, 'Other' 1.1%.

| Class | Train | Valid | Test | Total | Share | Original first category (check) |
|---|---|---|---|---|---|---|
| COB / wrong payer | 8,743 | 2,322 | 3,068 | 14,133 | 20.7% | Eligibility 63%, Primary Paid Maximum 17% |
| Bundling / inclusive | 8,098 | 2,226 | 2,369 | 12,693 | 18.6% | Inclusive 95% |
| Missing information | 7,039 | 1,949 | 2,643 | 11,631 | 17.1% | Additional Information 37%, (missing) 31% |
| Authorization / referral | 3,651 | 1,132 | 1,046 | 5,829 | 8.6% | Authorization 99% |
| Non-covered / benefit limit | 2,530 | 1,094 | 1,837 | 5,461 | 8.0% | Maximum Benefit 56%, Non Covered 31% |
| Duplicate | 2,958 | 861 | 1,291 | 5,110 | 7.5% | Duplicate 93% |
| Timely filing | 2,491 | 1,065 | 1,438 | 4,994 | 7.3% | Timely Filing 93% |
| Coding | 1,884 | 474 | 638 | 2,996 | 4.4% | CPT Denial 34%, Modifier 30% |
| Eligibility / coverage | 1,610 | 583 | 626 | 2,819 | 4.1% | Eligibility 87% |
| Provider / credentialing | 1,063 | 293 | 386 | 1,742 | 2.6% | Provider Related 69% |
| Other | 407 | 129 | 195 | 731 | 1.1% | codes 187, 2, 19, P7, 45, 105, … |

- Classes are clean (most match one original category at 87-99%). Biggest correction: 63% of "Eligibility" is really COB / wrong payer (CO22, B11).
- Balance is workable (largest 20.7%, smallest real class 2.6% = 1,063 train lines): no resampling; consider class weights for macro F1.
- 'Other' is small (1.1%); keep it as a class.
- Mix shifts over time: "Non-covered / benefit limit" and "Timely filing" are larger in the test months (benefit maximums are reached later in the year), so the test set will be slightly harder.

**16f / 16g result (2026-12-09), on validation** (12,128 denied lines; train 40,474; test 15,537 held back for 16h):

| Model | Accuracy | Macro F1 | Weighted F1 | Top-3 accuracy | Minutes |
|---|---|---|---|---|---|
| **Ensemble: CatBoost + RF (average)** | **0.661** | **0.572** | **0.658** | **0.859** | - |
| CatBoost (native categoricals, best iteration 580) | 0.658 | 0.569 | 0.655 | 0.853 | 94.6 |
| Random forest (one-hot, balanced) | 0.627 | 0.537 | 0.623 | 0.839 | 1.0 |
| Logistic regression | 0.608 | 0.495 | 0.599 | 0.828 | 1.3 |
| Dummy (most frequent) | 0.191 | 0.029 | 0.062 | 0.303 | 0.0 |

Per class (ensemble, F1): Bundling 0.85 · Timely filing 0.84 · COB 0.76 · Non-covered 0.65 · Missing info 0.59 · Provider 0.56 · Authorization 0.53 · Coding 0.48 · Duplicate 0.42 · Eligibility 0.31 · Other 0.31.
- Strong where the cause is visible before submission (code bundling, filing age, payer setup); weak for Eligibility (often predicted as Missing info / COB) and Duplicate (depends on other claims, not just this line: a rule-based duplicate check is the better fix, see Step 17).
- **Top-3 accuracy 86%**: the true cause is in the model's top 3 for most lines, so show the top 3 to billers rather than one answer.
- Main confusions: Authorization ↔ Non-covered (16%), Eligibility → Missing info (21%) / COB (16%), Duplicate → Missing info / COB (15% / 14%).
- Note: CatBoost ignores `metric_period` when early stopping is on (macro F1 is computed every iteration), so the run took ~95 min. Saved `artifacts/stage2_catboost.cbm`, `figures/step16_stage2_candidates.csv`. To save time on reruns, load the saved model instead of training (TODO, like Stage 1's `RETRAIN_FINAL`).

**16h result: one-time test check (2026-12-09).** CatBoost + RF average, trained on train, chosen on validation, scored once on the **15,537 test denied lines** (Nov 2025 – Jan 2026). Files: `figures/step16h_stage2_test.csv`, `step16h_stage2_test_per_class.csv`.

| Metric | Validation | Test | Change |
|---|---|---|---|
| Accuracy | 0.661 | 0.615 | -0.046 |
| Macro F1 | 0.572 | 0.519 | -0.053 |
| Weighted F1 | 0.658 | 0.617 | -0.041 |
| **Top-3 accuracy** | **0.859** | **0.852** | **-0.007** |

| Class | Test lines | Valid F1 | Test F1 | Test top-3 recall |
|---|---|---|---|---|
| COB / wrong payer | 3,068 | 0.76 | 0.74 | 0.91 |
| Missing information | 2,643 | 0.59 | 0.53 | 0.93 |
| Bundling / inclusive | 2,369 | 0.85 | 0.84 | 0.88 |
| Non-covered / benefit limit | 1,837 | 0.65 | 0.64 | 0.91 |
| Timely filing | 1,438 | 0.84 | 0.80 | 0.90 |
| Duplicate | 1,291 | 0.42 | 0.39 | 0.65 |
| Authorization / referral | 1,046 | 0.53 | 0.43 | 0.85 |
| Coding | 638 | 0.48 | 0.36 | 0.68 |
| Eligibility / coverage | 626 | 0.31 | 0.28 | 0.68 |
| Provider / credentialing | 386 | 0.56 | 0.59 | 0.80 |
| Other | 195 | 0.31 | 0.13 | 0.19 |

- **Top-3 holds (0.852 vs 0.859); the single best guess drops ~5 points.** Showing the top 3 (as the app does) is the right design.
- The big classes are stable (COB, Bundling, Non-covered, Timely filing: F1 change ≤ 0.04). The drop comes from smaller classes: Authorization (0.53 → 0.43; 25% predicted as Non-covered, up from 16%), Coding (0.48 → 0.36; 27% predicted as Missing information), Other (0.31 → 0.13).
- Likely cause: the class mix shifts at year end (Non-covered / benefit limit 11.8% of test vs ~9% earlier, because benefit maximums are reached later in the year). Stable by month: accuracy 0.63 / 0.59 / 0.62, top-3 0.85 / 0.86 / 0.84.
- Weak classes are still Duplicate, Eligibility, Coding and Other (top-3 recall 0.19-0.68). Duplicate → rule-based check (Step 17). Eligibility → a real-time eligibility check (270/271) before submission would beat any model.
- **Stage 2 complete.** Before deployment: refit on train + validation (includes the autumn months), and consider adding a "month of benefit year" feature for the Authorization ↔ Non-covered confusion.

### ▶️ Step 17. Putting it together

**17b. Duplicate check: closed, no rule (decided 2026-12-09).** Analysis on train (2,958 Duplicate denials, 1.06% of lines; data in `artifacts/dup_explore.pkl` from `scratch/save_dup_data.py`):

| Rule | Lines fired | Duplicate-denied | Duplicates caught |
|---|---|---|---|
| Earlier copy exists (same patient + DOS + code) | 15,882 | 4.7% | 25.1% |
| … and no repeat modifier (76/77/91/59/X*/LT/RT/50) | 14,790 | 4.8% | 23.8% |
| … and the copy is on another claim | 5,574 | 5.0% | 9.5% |
| 2+ earlier copies | 1,755 | 8.1% | 4.8% |

- 75% of Duplicate denials have **no copy in our data**: they come from resubmissions of the same claim (not tracked here) or another provider billing the same E/M (top codes 99214, 99233, 99291, G0439; Pomona Valley Medical Group 36%).
- **Decision:** the model scores a charge **before its first submission**, so resubmission duplicates do not apply. A real double-posting is in the current postings and is already a model feature (`prior_same_service_lines`). No separate rule.
- **Open check (label noise):** a line counts as denied even if a duplicate denial came from a resubmission and the line was paid. Check the share of Duplicate-denied lines that were paid in the end; if large, consider relabelling "duplicate denial but paid" as not denied (like CO246).

**17c. Label check: paid before / after the denial (2026-12-09).** Payment columns from `data/charges_2025.csv` (`LBL_TOTAL_PAID`, `LBL_FIRST_RESPONSE_DATE`, `LBL_FIRST_DENIAL_DATE`) joined to the 68,139 in-scope denied lines:

| Root cause | Denied lines | Paid in the end | Paid before the denial |
|---|---|---|---|
| COB / wrong payer | 14,133 | 79.5% | 74.1% |
| Duplicate | 5,110 | 76.8% | 64.2% (median 11 days after payment) |
| Eligibility / coverage | 2,819 | 68.5% | 54.6% |
| Coding | 2,996 | 47.9% | 36.5% |
| Missing information | 11,631 | 47.7% | 27.1% |
| Authorization / referral | 5,829 | 31.5% | 23.9% |
| Non-covered / benefit limit | 5,461 | 19.3% | 11.8% |
| Bundling / inclusive | 12,693 | 12.8% | 9.1% |
| Timely filing | 4,994 | 10.6% | 9.2% |
| All denied | 68,139 | 44.9% | 35.4% |

- Duplicate: mostly "already paid, a second copy rejected" = resubmission noise (not predictable before the first submission).
- COB: 74% after a payment, likely the secondary payer answering after the primary paid; needs the denying payer (primary vs secondary) to confirm.
- "Paid before" uses the first payment-table date (may be a $0 transaction): approximate.
- **Decision (2026-12-09, user): a first denial dated after a real payment is not a denial** (all classes, not only COB / Duplicate). Noise for a model that scores a charge before its first submission.
- **Implementation:** `input_data.sql` adds `LBL_FIRST_PAID_DATE` = first **insurance** payment > $0 (`STATUS` not 'Patient', so a copay never counts) (the old `LBL_FIRST_RESPONSE_DATE` includes $0 / adjustment-only transactions, so a 'denied, then paid after appeal' line could be miscounted). New Step 2f in `claims_denials.py`: `is_denied = 0` if `LBL_FIRST_PAID_DATE < LBL_FIRST_DENIAL_DATE`; same day stays denied. The script stops with a message if the column is missing.
- Stage 1 retrains automatically (denied counts change). Stage 2 now also retrains automatically when its class counts change (`artifacts/stage2_meta.json`; a missing file also triggers a retrain).
- **Re-extract done 2026-12-09** (1,055,398 rows; only the new column plus a small data refresh). Step 2f relabelled **13,956** in-scope lines (the old approximate date would have said 24,134: ~10k had a $0 / adjustment-only response first, so they stay denied); 185 same-day stay denied. **Target now 54,204 denied (12.2%)**; train 11.2%, valid 13.0%, test 14.4%.
- **Retrained results (2026-12-09):**

| | Old labels: valid | Old labels: test | **New labels: valid** | **New labels: test** |
|---|---|---|---|---|
| Stage 1 PR-AUC | 0.700 | 0.699 | **0.693** | **0.690** |
| Stage 1 ROC-AUC | 0.889 | 0.891 | **0.898** | **0.898** |
| Stage 1 at 0.60: flagged / precision / recall / F1 | 8.4% / 80.8% / 40.1% / 0.536 | 8.1% / 79.0% / 37.0% / 0.504 | **5.5% / 85.9% / 36.5% / 0.512** | **5.2% / 86.4% / 31.2% / 0.458** |
| Stage 1 at 0.50: flagged / precision / recall | | | 6.9% / 79.7% / 42.4% | 7.4% / 76.4% / 39.2% |
| Stage 2 macro F1 | 0.572 | 0.519 | **0.579** | **0.524** |
| Stage 2 top-3 accuracy | 0.859 | 0.852 | **0.870** | **0.848** |

  - PR-AUC is about the same on a lower base rate (13-14% vs 17%), so the ranking is as good as before; ROC-AUC is up.
  - At 0.60 the model is now more precise (86%) but flags fewer lines (5.2%). **Threshold decision pending:** keep 0.60 or move to 0.50 (≈ the old precision of ~80% on validation, with more recall). Choose on validation.
  - Stage 2: Duplicate improved (valid F1 0.42 → 0.51) and COB dropped (0.76 → 0.61): the removed lines were the easy-to-spot "secondary after primary paid" cases. Other classes are about the same.
- **Still to do:** threshold decision, then rebuild `build_results_table.py` (if the threshold changes) and check the app.

- For a new charge: stage 1 probability → if high, stage 2 top-3 categories and a suggested fix.
- Output per line: denial risk (Stage 1, threshold 0.60), likely reason (Stage 2 top-3), why (SHAP top-3 drivers), suggested action (from the class → who fixes it table). Add a rule-based duplicate check (Stage 1 catches only 27% of duplicate denials).
- Scoring script, retraining plan (monthly / quarterly), drift monitoring by payer, pilot to measure denial rate, first-pass yield and days in A/R.

### ▶️ Step 18. Simulate the real workflow: retrain on Jan 2025 - Nov 2026, score Dec 2026 (started 2026-12-10)

**Decisions (user, 2026-12-10):**
- **Extracts** (run from here with `extract_data.py`: Snowflake connector, SSO, streamed to CSV):
  - `input_data_train.sql` → `data/charges_2025jan_2026Nov.csv`: posted (`CHARGE_YEAR` / `CHARGE_MONTH`) Jan 2025 - Nov 2026, > $0, outcome known.
  - `input_data_dec2026.sql` → `data/charges_2026Dec.csv`: posted Dec 2026, > $0, **no "outcome known" filter** (new lines have no payer response yet); labels kept to check the predictions later.
- **"Posted" month = `CHARGE_YEAR` / `CHARGE_MONTH`** (same columns as the original SQL).
- **Split (v2):** train Jan 2025 - Jun 2026, validate Jul - Aug 2026, test Sep 2026 onwards (by the encounter's first submission month, as in Step 3). The newest months have incomplete labels (denials arrive 30-90 days later): their test numbers are read with that caveat.
- **Then refit on all labelled lines** (train + valid + test) and score Dec 2026 with that refit (new Step 18 in `claims_denials.py`).
- **Keep the current model:** the v2 run writes to `artifacts/v2_2026nov/` and `figures/v2_2026nov/` (`DENIAL_TAG=v2_2026nov`); the original run (no tag) is unchanged.
- **Score all Dec lines > $0** (already billed or answered too), minus the Step 1 / Step 7 exclusions (non-procedure code, no DX1, billed before service, Self Pay).
- Model settings are not re-tuned: Step 12 random-forest settings and Step 12c CatBoost iterations are reused; Stage 2 CatBoost is refit with the tree count early stopping chose on v2 validation. Threshold stays 0.60 (decision pending).

**Run:** `DENIAL_TAG=v2_2026nov DENIAL_SCORE=charges_2026Dec.csv python claims_denials.py`. Output: `artifacts/v2_2026nov/scored_charges_2026Dec.csv` (risk, band, flag, top-3 reasons, drivers for flagged lines, outcome so far) and `prod_*` model files.

**Change of plan (user, 2026-12-10):** the first run was too slow, so the user chose to restart and score Dec now with the v2 train-only models. The refit runs later.
- **Why it was slow:**
  - Stage 1 took 109 min on 664k training lines.
  - The process grew to 9.4 GB on the 16 GB laptop and was paged to disk, so Stage 2 CatBoost ran at ~24 s per iteration (2025 run: ~5.5 s).
  - Estimated ~10 more hours.
- **Fixes:**
  - Large objects are freed before Stage 2.
  - The v2 Stage 2 CatBoost uses `max_ctr_complexity=1` (no category pairs).
  - Step 18 scores with the **train-only v2 models** by default (`model_version = v2_2026nov-train-only`). `DENIAL_REFIT=1` runs the refit on all labelled lines (slow, run overnight) and saves the `prod_*` files.

**Results, v2 Stage 1 (train Jan 2025 - Jun 2026):**

| | Validation (Jul-Aug 2026) | Test (Sep 2026-) | Original model: test |
|---|---|---|---|
| Lines / denied | 79,656 / 19.3% | 121,255 / 17.8% | 14.4% denied |
| PR-AUC | **0.725** | **0.554** | 0.690 |
| ROC-AUC | 0.899 | 0.846 | 0.898 |
| At 0.60: flagged / precision / recall | | 5.7% / 71.4% / 22.6% | 5.2% / 86.4% / 31.2% |

Test by month:

| Month | Lines | Denied | PR-AUC | Precision at 0.60 | Recall at 0.60 |
|---|---|---|---|---|---|
| Sep 2026 | 44,916 | 21.4% | 0.631 | 75.7% | 23.4% |
| Oct 2026 | 49,892 | 16.9% | 0.518 | 68.5% | 21.5% |
| Nov 2026 | 26,048 | 13.5% | 0.479 | 66.9% | 23.2% |

- **The model gets worse in each test month.**
  - Likely causes: (1) incomplete labels in Oct-Nov (only lines with a quick payer answer are in the extract); (2) real change since mid-2026: volume +40% in May-Jul and denial rate 13% → 19-21%.
  - Sep is the most complete month and is still below validation, so part of the drop is likely real drift.
  - **To investigate:** which facilities, payers and codes are new since mid-2026; a re-extract in about 60 days, once Oct-Nov labels are complete.
- **Data (v2):** 866,572 in-scope lines; 125,236 denied (14.5%) after 85,828 expected adjustments and 26,664 denials after payment; train 664,150 (13.3%) | valid 79,871 (19.2%) | test 122,551 (17.7%).
- **New category "Billing Error":** 950 denied lines; 97% have CO125, which maps to "Missing information".
- **Stage 2 random forest (valid):** macro F1 0.517, top-3 0.859.
- **Second run, stopped by the user after 2 h of Stage 2 CatBoost (2026-12-10):**
  - It was still slowly improving: validation macro F1 0.536 at iteration 600, 0.540 at 1,000.
  - Nothing from Stage 2 was saved, and the Dec scoring did not run.
  - **v2 Stage 2 CatBoost is now capped at 600 iterations** (~75 min).
- **To resume:** run `DENIAL_TAG=v2_2026nov DENIAL_SCORE=charges_2026Dec.csv python claims_denials.py`.
  - Steps 1-12 run again (~45 min); Stage 1 loads from `artifacts/v2_2026nov/`.
  - Stage 2 then trains (~80 min) and Step 18 scores Dec, about 2 h in total.
  - Later improvement: cache the prepared data after Step 10, so a rerun can start at Stage 2.

**Third run, completed 2026-12-10.**

Stage 2 v2 (CatBoost 566 trees + random forest):

| | Valid | Test | Original model: test |
|---|---|---|---|
| Macro F1 | 0.535 | **0.492** | 0.524 |
| Top-3 accuracy | 0.872 | **0.861** | 0.848 |
| Accuracy | 0.650 | 0.641 | |

**Dec 2026 scored** (version `v2_2026nov-train-only`; output `artifacts/v2_2026nov/scored_charges_2026Dec.csv`):
- **Lines:** 10,953 extracted; 62 non-procedure / no DX1 / $0, 1 billed before service and 127 Self Pay removed; **10,763 scored**.
- **Flagged at 0.60:** **280 lines (2.6%)**, 73 of them high (≥ 0.80); $58,324 in charges on flagged lines.
- **Most likely reason on flagged lines:**
  - Non-covered / benefit limit 41%
  - Missing information 24%
  - Bundling / inclusive 18%
  - Coding 6%
- **Facilities with the most flagged lines:**
  - KERN ECM: 111 of 2,300 lines; mean risk 0.41
  - Chaparral Med Grp Art 220: 47
  - La ECM: 33
  - La Street Medicine: 30
- **2.6% flagged vs 5.7% on test:**
  - Most Dec lines are not billed yet (2,606 of 10,953), so `days_to_submit` uses the processing date and is short.
  - Long delays are a strong risk driver, so risk on new lines is likely understated. Re-score once lines are billed, or score at submission.
- **Early check: not meaningful yet.** Only 369 lines have an answer and 4 of them are denied (PR-AUC 0.027). Check again in ~60 days with a fresh Dec extract.

**Scoring script (2026-12-10): `score_new_charges.py` + `denial_pipeline.py`.**
- **What it does:** scores a fresh extract with the saved models, without training; takes ~2 min.
- **Daily use:** `python extract_data.py dec`, then `python score_new_charges.py --input data/charges_2026Dec.csv`. It writes `artifacts/<tag>/scored_charges_2026Dec.csv` (read by the dashboard) and a dated copy in `artifacts/<tag>/history/`.
- **`denial_pipeline.py`:** the Step 1-2 rules and the Step 7-9 cleaning, fills and features, plus the Step 16c root-cause mapping.
  - `claims_denials.py` keeps its own copy and must stay in sync. `--check FILE` compares the output line by line.
- **Extra files now saved by `claims_denials.py`:** `stage2_encoder.joblib`, `stage2_random_forest.joblib`, `fill_values.joblib`, `scoring_config.json`.
- **Check:** the scorer reproduces the Step 18 v2 Dec file exactly. All 10,763 lines have the same risk (max difference 0), flags, first reason and drivers; 101 s instead of ~1 h.

**v3 decision (user, 2026-12-10): score at posting, before billing.** "We are going to classify the charges even before it is billed." Anything created at billing is therefore removed from the model.
- **Why:**
  - `days_to_submit` and `days_left` used the billing date, which is not known before billing.
  - The claim-context inputs grouped by `CLAIM_ID`, which is created at billing: 0.1% of unbilled Dec lines have one, against 94% of billed lines.
  - Unbilled lines were therefore scored with mismatched inputs. Median gap: training 17 days vs Dec 9 days.
- **v3 changes** (`DENIAL_TAG=v3_posting`; v1 and v2 unchanged):

| | v1 / v2 | v3 |
|---|---|---|
| `SUBMIT_DATE` (timing inputs, date window, split month) | later of billed date and posting date | **posting date** (`CHARGE_PROCESS_DATE`) |
| `days_to_submit`, `days_left`, `past_filing_limit` | service → billing | **service → posting** (filing room at posting) |
| Claim context (`claim_lines`, `claim_total_charges`, `claim_distinct_cpt`, `claim_same_cpt_lines`) | whole claim (`CLAIM_ID`) | **encounter**, counting only lines **posted on or before** this one |
| Train / valid / test split | encounter's first submission month | encounter's first **posting** month (train to Jun 2026, valid Jul-Aug, test Sep-) |
| Billed date | used | only the "billed before service" data check and outcome checks |

- **Feature check** (Dec + Aug-Nov lines, 40 s):
  - No missing values; counts are consistent (same-code ≤ lines, distinct ≤ lines, total ≥ own charge).
  - The service → posting gap is now a median of **9 days in training vs 8 in Dec** (v2: 17 vs 9).
- Posting → billing is usually short in training: median 7 days, 90% within 14.
- **Run (user starts it later, ~3-4 h):** `DENIAL_TAG=v3_posting MPLBACKEND=Agg python claims_denials.py`. Then `python score_new_charges.py --input data/charges_2026Dec.csv --tag v3_posting`. The dashboard switches to v3 automatically once its scored file exists.

**v3 results (run 2026-12-11, ~2.5 h after freeing memory; log `scratch/run_v3.log`):**

| | v2 (billing) | v3 (posting) |
|---|---|---|
| Stage 1 valid PR-AUC / ROC | 0.725 / 0.899 | 0.707 / 0.895 |
| Stage 1 test PR-AUC / ROC | 0.554 / 0.846 | 0.545 / 0.847 |
| Test at 0.60: flagged / precision / recall | 5.7% / 71.4% / 22.6% | 6.3% / 66.3% / 24.1% |
| Test PR-AUC Sep / Oct / Nov | 0.631 / 0.518 / 0.479 | 0.626 / 0.510 / 0.473 |
| Stage 2 valid macro F1 / top-3 | 0.535 / 0.872 | 0.540 / 0.877 |
| Stage 2 test macro F1 / top-3 | 0.492 / 0.861 | 0.486 / 0.861 |
| Dec scored / flagged / high / $ flagged | 10,763 / 280 (2.6%) / 73 / $58,324 | 10,763 / 458 (4.3%) / 88 / $85,161 |
| Dec flagged: not billed / billed | 2.4% / 3.2% | 3.5% / 6.5% |

- Removing the billed date and claim ID costs very little (test PR-AUC -0.009). v3 is the model in use.
- At 0.50, v3 test gives precision 52.5%, recall 41.0%, 13.5% flagged. The threshold decision is still open.
- The decline by test month is the same in both runs, so it is real drift since mid-2026, not the anchor.
- Dec v2 vs v3: risk correlation 0.97. 260 lines flagged by both, 20 only by v2, 198 only by v3. Most likely reason among flagged: Non-covered 63%, Missing info 14%, Bundling 11%.
- Stage 2 test, weak classes: Missing info F1 0.31, Provider 0.31, Eligibility 0.29 (valid 0.50 / 0.47 / 0.37).

### ⬜ Step 19. New features after v3 (planned 2026-12-11)

**Why:**
- Step 12 found every model plateaus at PR-AUC ≈ 0.68, so the limit is the information in the inputs.
- A coverage check against a standard denial-feature checklist (`denial_prediction_best_practices.md`, section 10) shows the gaps: code-rule edits, authorization / eligibility, explicit interactions and history.

**Plan, in order** (each one tested on validation against v3, one at a time; keep it only if PR-AUC or Stage 2 macro F1 improves):

1. **Interaction rates** (no new data): payer × code, payer × modifier, diagnosis × procedure.
   - Denial rate over earlier months only, so nothing from the future leaks in; smoothed for rare pairs.
   - **Note (2026-12-11):** a static, cross-fitted payer × CPT target encoding was already tested in Step 12b and added nothing (0.667 vs 0.668). Only the time-aware version is new; it mainly targets drift, so expect a small gain. Payer × modifier and diagnosis × procedure were not tested.
2. **Rolling history** (no new data): the provider's, facility's and patient's denial rate over the last 90 days.
   - Only outcomes known before the line is posted.
   - Should also help with the mid-2026 drift.
2b. **Other features buildable from the current extract** (added 2026-12-11):
   - Patient: denials in the last 90 days, days since the last denial, number of earlier visits (new vs established).
   - Coverage change: primary insurance differs from the patient's previous line; first line ever with this payer.
   - Credentialing proxy: rendering provider × payer earlier lines and denial rate; first lines with this payer; provider new to the data.
   - NPI / taxonomy proxy: how common the code is for the specialty (share of the specialty's lines).
   - Charge-to-expected: `CHARGES / MCARE_FEE` and `/ MCAL_FEE`, per unit.
   - Outliers vs the same code: units / the code's median units; charge / the code's median charge (learned on train).
2c. **Needs extra Snowflake columns:** expected allowed amount per payer × code (from `CLAIMS__PAYMENTS`, earlier months only); rendering NPI + taxonomy (or the public NPPES file); member ID / NPI validity **flags** only (raw IDs are PHI, never kept).
2d. **Needs a new source (ask the data / billing teams):** credentialing enrollment (provider × payer × dates); eligibility (270/271) or patient insurance coverage dates; attachments (PWK).
3. **CMS NCCI PTP + MUE edits** (free public files):
   - `ncci_conflict`: an NCCI pair on the same encounter and day without the bypass modifier (25 / 59 / X{EPSU}).
   - `units_over_mue`: units above the code's daily limit.
   - Targets Bundling, the largest Stage 2 class. Medicare + Medicaid versions; Medi-Cal follows Medicaid.
   - **A/B result 2026-12-11** (`scratch/ab_ncci.py`, LightGBM, v3 data and split; Medicare practitioner PTP v33.0 + MUE 2027 Q1; `figures/v3_posting/step19_ab_ncci*.csv`).
     - Inputs built from lines posted on or before, same patient + service date (+ rendering provider for PTP): `ncci_ptp` (0 none, 1 edit + bypass modifier, 2 modifier allowed but missing, 3 no modifier allowed), `ncci_is_col1`, `mue`, `mue_mai`, `units_over_mue`, `day_units_over_mue`. PTP edits are checked against the service date (effective / deletion dates).
     - Train denial rate: ncci_ptp 0 13.4% | 1 12.7% | 2 31.8% (2,109 lines) | 3 43.0% (1,118); units over MUE 44.3% (13,277 lines, 31% Bundling); day units over MUE 25.0% (41,405).
     - Stage 1: no gain (valid PR-AUC 0.7023 -> 0.7030; test 0.537 -> 0.536).
     - Stage 2, 4 seeds: valid macro F1 +0.005 on average (better in 3 of 4), test +0.012 (better in 4 of 4). Means of seeds 1-3: valid 0.537 -> 0.543, test 0.466 -> 0.478.
     - **Recommendation: add to v3 (both stages; neutral for Stage 1, small consistent gain for Stage 2).** Needs: the functions in `denial_pipeline.py` + `claims_denials.py`, the reference files read at scoring, a retrain (~2.5 h). Medicaid NCCI (Medi-Cal) not downloaded yet.
     - **Decision (user, 2026-12-11): add the Medicare NCCI inputs now as run `v4_ncci`** (v3 kept); Medicaid NCCI later.
     - **Code (2026-12-11):** `denial_pipeline.ncci_features()` (+ `load_ptp`, `load_mue`, `ncci_files`, `NCCI_COLS`), called from Step 9 in both `claims_denials.py` (`RUNS['v4_ncci']['ncci'] = True`) and `score_new_charges.py` (`scoring_config.json` key `ncci`). Inputs added to Step 10: `ncci_ptp`, `mue`, `mue_mai` to SCALE; `ncci_is_col1`, `units_over_mue`, `day_units_over_mue` to FLAGS. Dashboard: prefers `artifacts/v4_ncci/`, NCCI inputs in plain words in the drivers column.
     - **Checks:** the shared function gives the same values as the A/B (ncci_ptp counts identical; 4 of 668,015 MUE flags differ because units are capped at 150 in Step 8); all other inputs unchanged; smoke run to Step 10: 54 inputs (48 + 6), none unassigned, split sizes as v3.
4. **LCD / NCD diagnosis support** (Medicare Coverage Database):
   - `dx_supports_cpt` for codes with an LCD article. Medicare only; the files need parsing.
   - **Feasibility check 2026-12-11** (`scratch/check_lcd.py`; 333 Noridian JE articles, contractors 360/364/365; 1,512 codes have a covered-diagnosis list). Lines with a known outcome:
     - Medicare, code has a policy and no DX1-4 is on the covered list: 1,532 lines, **23.2% denied**, 14.0% Non-covered or Coding.
     - Medicare, policy and diagnosis supported: 12,428 lines, 13.6% denied, 3.7%.
     - Medicare, no policy for the code: 112,687 lines, 8.1% denied, 1.0%.
     - Other payers: no signal (12.1% vs 8.5%, reversed). The articles are Medicare rules.
   - Strong signal but small volume (about 0.2% of lines). Expect a small PR-AUC gain; the main value is a concrete, fixable reason in the queue.
   - Limits: only the current article versions are used (not the version in force at service), and the code group to diagnosis group links are simplified to "any covered diagnosis".
   - **A/B result 2026-12-11** (`scratch/ab_lcd.py`, LightGBM, v3 data and split, 6 min; `figures/v3_posting/step19_ab_lcd.csv`). The article inputs cover 10.9% of lines; 16.2% of those have no covered diagnosis.
     - Stage 1 valid PR-AUC 0.7023 -> 0.7009 (-0.001); Medicare-only 0.554 -> 0.553; test 0.537 -> 0.537.
     - Stage 2 valid macro F1 0.536 -> 0.535; Non-covered F1 +0.002, Coding F1 -0.018; test macro F1 +0.009 (not used to decide).
     - The two inputs rank 43 and 49 of 50 by gain.
     - **Decision: not added as model inputs.** The model already sees the procedure code and DX1 to DX4 and learns their combinations from the outcomes. Possible later use: a rule-based note in the work queue ("diagnosis not on the Medicare covered list for this code") for Medicare lines.
   - **Rule hits the model does not flag (2026-12-11, `scratch/check_dec_rules.py`).** Dec: 279 lines break a CMS rule, 55 flagged, 224 not ($66k). Test period, not-flagged lines: with a rule hit 14.8% denied vs 14.0% without; MUE hits 11-15% (no better than average); bundled with no modifier allowed 28.6% (7 lines), modifier missing 18.6% (59), Medicare diagnosis not covered 28.9% (152). **Recommendation (not yet decided): no separate rule list**; the model already catches most rule risk. A note on flagged lines (and possibly the small bundling / Medicare-diagnosis group) is still an option.
5. **Authorization / eligibility data**, if it exists in Snowflake: targets the weakest Stage 2 classes.
6. **Retraining and monitoring plan:** monthly retrain; drift checks by payer and facility.

**Reference files:**
- The user downloads them, because CMS asks for acceptance of the AMA CPT licence and the sites block automated downloads from this laptop (HTTP 403).
- Place them in `data/reference/` (git-ignored).
- Links are in `denial_prediction_best_practices.md`, section 10.
- First check whether claim-scrubber edits are already in Snowflake.

---

## Decision log

Record each decision here as you go.

| Step | Decision | Reason |
|---|---|---|
| 0 | Excluded void (71,167), outcome-unknown (188,712) and placeholder (1) charges | No adjudicated outcome |
| 0 | Denied = denied on the **first** response, even if paid later | Pre-bill goal: the first submission failed and cost rework |
| 1 | **Group = `ENCOUNTER_NUMBER`** (not `CLAIM_ID`) for the split and for sampling | An encounter can have several claims (primary / secondary, split, resubmitted): 308,678 claims in 263,566 encounters. Grouping by encounter keeps a visit on one side of the split. `ENCOUNTER_NUMBER` is never missing, while 8,847 lines have no `CLAIM_ID` |
| 1 | **Period = the encounter's earliest `FIRST_BILLED_DATE` month** | First submission = the moment of prediction. Every encounter is billed within a single month, so no visit is split |
| 1 | Claim-context features (lines / charges on the claim) still use `CLAIM_ID`, with `ENCOUNTER_NUMBER` as the fallback | Payers adjudicate claim by claim |
| 1 | Sampling (~100k lines) only **after** Steps 2-3, from the training part, sampling whole encounters stratified by month × denied | Decisions use all the data; sampling keeps each visit's lines together |
| 1 | `MODIFIER_1-4` and `DX2-DX12` empty = **"not applicable"**, not missing data → fill `'NONE'` (Step 8) and add `n_modifiers` / `n_dx` (Step 9) | A modifier is not always needed; one diagnosis is enough |
| 1 | Use **`CPT_BASE_CODE_ONLY` + `MODIFIER_1-4`** as features; **drop `CPT`** | `CPT` sometimes has the modifier appended (26 / TC / 80: 17,206 lines, matching `MODIFIER_1` 99-100%), splitting one procedure into several categories |
| 1 | **Exclude non-procedure codes**: 5,274 lines (CAP, PROP56, INTEREST, COPAY, P4PCAP, BONUS, GRANT, MIPS, ECMFFS, settlement, penalty, …); validity checked on `CPT_BASE_CODE_ONLY` | Internal payment / accounting entries, not services on a claim (denial rate 1.1% vs 23.1%) |
| 1 | **Exclude lines with no `DX1`** (remaining after the rule above; mostly $0 99080 / 00010) | Not representative of claims scored before submission (denial rate 0.02%); would teach the shortcut "no DX → paid" |
| 1 | **Exclude all $0 lines** (602,098: 599,789 quality-reporting codes xxxxF / Gxxxx / Mxxxx + 2,309 others such as 99072, $0 J-codes, 99024). Model scope = **lines with `CHARGES > 0`** (≈ 448k) | Quality codes are reported for MIPS, never paid; their "denials" are remark-only (N620, M51, N56, N220, …: informational). The others are non-revenue |
| 1 | `CHARGE_YEAR` = the year the charge row was **created / processed**, not the service year | All in-scope lines have a 2025 process / created date; service dates go back to 2022 |
| 1 | **Prediction date `SUBMIT_DATE` = the later of `FIRST_BILLED_DATE` and `CHARGE_PROCESS_DATE`** | `FIRST_BILLED_DATE` looks claim-level: 21,061 lines are dated before their own charge was processed, and recreated charges keep an old billing date. A line cannot be submitted before it exists |
| 1 | **Drop lines billed before their date of service** (1,538) | Impossible dates: data error |
| 1 | **Keep `SUBMIT_DATE` 2025-01 to 2026-01** (445,951 lines); drop 2026-02 / 03 (219) | The 2025 submission year plus January 2026 (2025 charges with billing lag); the later months are too small |
| 2 | Reason codes parsed from `LBL_FIRST_DENIAL_MESSAGE` (fallback `LBL_DENIAL_REASON`); CARC pattern includes letter codes (COB11, COP14, COA1, …) | Letter-prefixed CARCs were first missed and wrongly counted as "no code" |
| 2 | **Expected adjustments → 0**: CO24, CO45, OA23, **CO23**, PR1-3 (53,916 lines relabelled) | Capitation, contractual, prior payer, patient share. CO23 = impact of prior payer adjudication (secondary after primary paid; category "Primary Paid Maximum"). CO22 (wrong payer order) stays a denial |
| 2 | **Remark-only messages (N- / M- codes) on lines > $0 → denied (1)** (1,683 lines) | On real charges they are actionable: Eligibility, Additional Information, Medical Records Required, Diagnosis |
| 2 | **Messages with no code → denied (1)** (14 lines: W9 form, tax ID, case rate) | Real administrative denials |
| 2 | **`is_denied` = any denial (other than expected adjustments), whether the line was paid before or after it**: 69,149 lines (15.5%) | Goal: the probability that a new charge line runs into a denial |
| 2 | Rate by month is stable (13-19%), with no drop in the latest months | No sign of late months missing denials |
| 2 | Analysis flag **`LBL_PAID_THEN_DENIED`** (24,154 lines: paid first, denied later; median 10 days) kept for error analysis, never a feature | These are likely harder to predict (duplicates of resubmissions, secondary payer, appeal outcomes): check in Step 14 |
| 3 | **Time-based split by the encounter's earliest `SUBMIT_DATE` month**: train Jan-Aug 2025, validation Sep-Oct 2025, test Nov 2025-Jan 2026 (confirmed 2026-12-07) | Payer rules change, so the model must be tested on later months; grouping by encounter keeps a visit on one side (0 encounters split) |
| 3 | Lines added to a visit later (4,269, 1%) follow their encounter into the earlier part | Keeping the visit together is safer than splitting it by line date |
| 3 | Pick the decision threshold on **validation**, not train | Denial rate rises over time (train 14.5%, valid 16.9%, test 17.4%) |
| 3 | **EDA / tuning sample** = 100,455 lines (57,672 whole encounters) from **train only**, stratified by month × any denied, `random_state=42`. Final models train on the full training part | Speed for EDA and tuning without touching validation / test |
| 4 | Money: keep all `CHARGES` (log1p); `UNITS` log1p + `units_gt_1`; keep `RVU_RATE`, **drop `RVU_RATE_BILLING`, `TOTAL_WRVU`**; `MEV_VALUE`, `MCARE_FEE`, `MCAL_FEE` log1p + "no fee" flags; `MCAL_PROF_COMP` → flag `mcal_prof_comp_missing` (confirmed 2026-12-07) | High charges / units are genuine (expensive procedures, drugs per dose unit); the RVU columns are identical on 99.8-100% of lines; MCAL_PROF_COMP is effectively two states with different denial rates (17.8% vs 11.1%). Log transforms are for the linear baseline: trees don't need them |
| 4 (closed in Step 6) | ~~Meaning of `MCAL_PROF_COMP`: ask the team~~ Filled only when a Medi-Cal fee exists (missing = `MCAL_FEE` 0 on 99.9%): redundant, dropped | Resolved from the data |
| 4 | Facility / patient / dates: **drop `FACILITY_TYPE`** (determined by POS) and **`CREATED_DATE`** (= process date 99.9%); `SNF_Y_N` to drop if Step 6 confirms it = POS 31; keep `FACILITY_NAME` (rare → "other"), `FACILITY_COUNTY`, `PATIENT_AGE` (median fill), `PATIENT_GENDER` (missing → 'U'); derive `days_to_entry`, `days_to_submit`, `past_filing_limit`, `days_left`, `service_weekday`, `service_month`, then drop raw dates (confirmed 2026-12-07) | 3.8% of lines were submitted after the payer's filing limit; 7.3% of services are from 2023-2024 |
| 4 | Providers: **drop `RP_SPECIALTY`, `REFERRING_PROVIDER_NAME`, `SUPERVISING_PROVIDER`, `SP_SPECIALTY`, `PHYSICIAN_TAX_ID`**; add `supervisor_differs`, `tax_id_differs`, `self_referred` flags; fill missing `SPECIALTY` with `'ECM'`; target-encode `RENDERING_PROVIDER` and `ENCOUNTER_REFERRING_PROVIDER`; `SPECIALTY`, `SPECIALTY_GROUP`, `PROVIDER_GROUP`, `PROVIDER_SUBGROUP`, `LOCATION_TAX_ID` as categories (rare → "other") (confirmed 2026-12-07) | Duplicates: specialty columns 100% / 97.9% the same, referring columns 99.3%, supervisor = rendering 91.5%, tax IDs 97.4%; all missing specialties are CMG-ECM program staff |
| 4 | Payer: plan → subgrouping → IPA hierarchy used at **all three levels** (target-encoded); `has_secondary` + `SEC_PAYER_SUBGROUPING` (`'NONE'`), drop secondary name / IPA; `CAP_FFS` category; `TFL_DAYS` numeric, missing filled with the plan's most common value (train) (confirmed 2026-12-07) | Names nest 100% into one subgrouping and one IPA; secondary columns are missing together (= no secondary); filing limit is set per plan |
| 4 | Diagnosis: **remove dots, uppercase** all DX; `DX1` at three levels (full code + 3-character category, both target-encoded, + chapter letter); `DX2-DX4` as 3-character categories (target-encoded, `'NONE'` when empty); keep `n_dx` (+ optional `dx_over_4`) (confirmed 2026-12-07) | 3.3% of codes lack the dot; 3,333 full codes vs 883 categories (rare lines 10.3% → 3.1%); spike at 4 diagnoses = the claim-form limit per line |
| 4 | Service: `CPT_BASE_CODE_ONLY` → target encoding (smoothed) + `code_type`; `MODIFIER_1-2` categories with `'NONE'` + `n_modifiers`; **drop `MODIFIER_GROUP`**; `PLACE_OF_SERVICE` category with places < 0.5% grouped as "other" (confirmed 2026-12-07) | 826 codes with a long tail (601 codes < 20 lines); `MODIFIER_GROUP` is the modifiers concatenated; a few places of service cover almost all lines |
| 5 | **Exclude Self Pay lines** (applied in Step 7) (confirmed 2026-12-07) | No insurer, so no payer denial (denial rate 0.7%); outside the question "will the payer deny this line?" |
| 5 | Keep the timing features (`days_to_submit`, `days_to_entry`, `days_left`, `past_filing_limit`) and flags with lift ≥ 1.2× (`old_service`, `no_mcare_fee`, `has_secondary`, `rvu_zero`, `units_gt_1`, `has_modifier`, `no_mcal_fee`, `mcal_prof_comp_missing`, `self_referred`, `weekend_service`); keep `supervisor_differs`; **drop `tax_id_differs` and `dx_over_4`**; keep weak numerics (age, `n_dx`, units) until Step 6 / feature importance (confirmed 2026-12-07) | Denial rate rises from 11% (≤ 7 days to submit) to 58% (> 365 days); past the filing limit 37.5% vs 13.6%. `tax_id_differs` lift 0.9×, `dx_over_4` 1.1× |
| 6 | **Drop 12 redundant columns / flags**: `days_to_entry`, `RVU_RATE`, `MEV_VALUE`, `mcal_prof_comp_missing`, `rvu_zero`, `dx1_Z59_homeless`, `PRIMARY_INSURANCE_IPA`, `PROVIDER_SUBGROUP`, `SPECIALTY`, `SNF_Y_N`, `LOCATION_TAX_ID`, `FEE_SCHEDULE_CLASSIFICATION` (confirmed 2026-12-07). **Supersedes** parts of the Step 4 / 5 entries above (payer now 2 levels: plan + subgrouping; `SPECIALTY_GROUP` kept instead of `SPECIALTY`; `MCARE_FEE` + `no_mcare_fee` kept instead of `RVU_RATE` / `rvu_zero`) | Near-duplicates: ρ 0.74-0.93 (numeric), agreement 94-99.9% (flags), Cramér's V 0.91-0.99 (categorical) |
| 7 | Cleaning implemented as `clean(df)` = `exclude_scope` → `fix_values` → `fix_types` → `drop_columns`; 21 columns dropped now, 15 kept until the Step 9 features are built (2026-12-07) | Same functions for train / valid / test; some dropped columns are inputs to Step 9 features (counts, flags, timing) |
| 8 | Missing values: `has_secondary` flag first; "not applicable" gaps → `'NONE'`; `PATIENT_AGE` → train median (67); `TFL_DAYS` → plan / subgrouping / overall train mode; caps at the train 99.9th percentile for `UNITS`, `CHARGES`, `MCARE_FEE`, `MCAL_FEE` (2026-12-07) | Fill values learned on train only; caps touch ≈ 0.1% of lines and behave the same in valid / test |
| 9 | Features built by `engineer()` (26 new: timing, counts, flags, code levels, claim context, prior copies); **`service_month` dropped**; history features left to target encoding (2026-12-07) | Time split makes test months unseen in train; target encoding gives each code its learned denial rate without hand-built history |
| 10 | One `ColumnTransformer` fitted on train: target encoding (12 high-cardinality columns), one-hot with < 0.5% → infrequent (10), log1p + scaling (5), scaling (11), flags (10): 48 → 121 features (2026-12-07) | Standard leakage-safe encoding; same transform for valid / test |
| 11 | Baselines: random forest best on validation (PR-AUC 0.676) but over-fits (train 0.92); boosting close (0.61-0.64) with defaults; logistic regression 0.47; dummy 0.17. Tune boosting and random forest next (2026-12-07) | Boosting is fast and less over-fitted, and its defaults are small (100 trees) |
| 12 | Tuned with RandomizedSearchCV on the training sample, time-ordered folds (May-Aug), scoring = PR-AUC; best settings refitted on full train. Result: random forest 0.681, XGBoost 0.669, LightGBM 0.658 on validation (2026-12-07) | CV and validation agree; models are close, so the next gains should come from representation and ensembling rather than more tuning |
| 12 | Experiments: LightGBM early stopping 0.668; payer × CPT encoding no gain (not used); MLP 0.601 (below trees); best ensemble 0.683 vs random forest 0.681 (2026-12-07) | All approaches plateau at ≈ 0.68: more gains need new information, not more modelling |
| 12 | CatBoost with native categoricals (Step 12c): 0.697 alone, **0.709 averaged with the random forest**, the best so far (2026-12-08) | Native categorical handling broke the 0.68 plateau; CatBoost and the random forest make different mistakes |
| 13 | **Final model = average of CatBoost and the tuned random forest** (valid PR-AUC 0.709) (decided 2026-12-08) | Best of all candidates (+0.012 over CatBoost alone, +0.028 over the random forest); more models in the average did not help |
| 14 | **Threshold = 0.60** on the averaged probability (2026-12-08). Valid: 8.0% flagged, precision 82.1%, recall 38.6%, denied $ 30.4% | Precision first: a missed denial goes through the normal process; false alarms cost reviewer time and trust. Pilot at 0.60, lower to 0.50 later if capacity allows |
| 15 | SHAP drivers from the CatBoost half of the model (native, fast); top-3 drivers per flagged line | Random forest SHAP is slow and needs another library; CatBoost is the stronger half |
| 16 (plan) | Stage 2 = multi-class root-cause model on denied lines; 8-10 classes; plan 16a-16h written | Gives the 'why' a biller acts on |
| 15 | **Test check (one-time):** PR-AUC 0.699 (valid 0.709), ROC-AUC 0.890; at 0.60 precision 81.1%, recall 35.9%, denied $ 25.9%; stable by month. **Stage 1 complete** (2026-12-08) | Validation was only slightly optimistic; the threshold behaves consistently on new months |
| 16 | 16a / 16b: 69,136 denied lines; category missing only 6.5%; CARC codes present on 97.5% (0.8% multiple); categories inconsistent (e.g. CO22 under three names) (2026-12-08) | Basis for building the Stage 2 classes from CARC codes |
| 2 (revised) | **CO246 / OA246 / PI246 / PR246 → expected adjustment (not denied)**; Stage 1 retrained (2026-12-08) | Reporting-only code (non-payable by design), like the N620 remarks on $0 quality codes |
| 16 | **Stage 2 classes from the main CARC number** (10 classes + Other; category name as fallback) (confirmed 2026-12-08) | CARC is a national standard present on 97.5% of denied lines; the categories file the same problem under different names |
| 16 | 11 root-cause classes built (93.5% by reason code); balance workable (2.6%-20.7%); 'Other' 1.1% kept as a class (2026-12-08) | Clean classes; class weights to consider for macro F1 |
| 16 | Stage 2 CatBoost evaluation every 50 iterations (`metric_period=50`) (2026-12-08) | The first run spent a long time scoring macro F1 at every iteration for 11 classes |
| 16 | Stage 2 model = **CatBoost + random forest average** (validation macro F1 0.572, top-3 0.859); show billers the **top-3 causes** (confirmed 2026-12-09) | Best on every metric; single-answer accuracy is 66% but the true cause is in the top 3 for 86% of lines |
| 17a | Stage 2 top-3 likely reasons + 'who fixes it' shown in the app queue for flagged test lines (2026-12-09) | The SHAP drivers explain the risk, not the denial reason |
| App | Demo v4: prediction work queue (pretend 1 Nov 2025, outcomes hidden, reveal switch) + history tab (2026-12-09) | Team feedback: v3 looked like historical analysis, not prediction |
| 16h | Stage 2 test check done: top-3 accuracy 0.852 (valid 0.859), macro F1 0.519 (valid 0.572); Stage 2 complete (2026-12-09) | Top-3 is stable on unseen months; single-guess drop comes from small classes and the year-end class-mix shift |
| 17b | No duplicate rule: scoring happens before the first submission, so resubmission duplicates do not apply; double-postings are already a feature (2026-12-09) | Best rule: 4.7% precision, 25% recall; 75% of duplicate denials have no copy in our data |
| 2 (revised) / 17c | **A first denial after a real payment (> $0) is not a denial** (all classes); new column `LBL_FIRST_PAID_DATE`; Stage 1 and Stage 2 retrain (2026-12-09) | Mostly a second copy rejected after payment (Duplicate 64%) or the secondary payer after the primary paid (COB 74%): not predictable before the first submission |
| 17c | Relabel applied and both stages retrained: 13,956 lines → not denied; test PR-AUC 0.690, precision at 0.60 86.4%, Stage 2 macro F1 0.524 (2026-12-09) | Ranking about the same on cleaner labels; threshold to revisit |
| 1 (revised) | **$0 filter moved into the SQL** (`c.CHARGES > 0` in the final WHERE, after the duplicate removal) (2026-12-10) | Extract shrinks from 1,055,398 to ≈ 448,655 lines; same in-scope result, so models and labels do not change |
| 18 | **v2 run:** train on charges posted Jan 2025 - Nov 2026 (CHARGE_YEAR / CHARGE_MONTH), split train to Jun 2026 / valid Jul-Aug / test Sep-; refit on all labelled lines; score charges posted Dec 2026 (all > $0, no outcome filter); keep the original model (separate artifacts/v2_2026nov) (2026-12-10) | Simulate the real workflow: score new postings with a model trained on everything known so far; recent months' labels are incomplete, so they are only tested, then included in the refit |
| 18 / v3 | **Score at posting, before billing** (user, 2026-12-10): v3_posting uses the posting date for all timing inputs and the split, and groups claim context by encounter (lines posted on or before); no billed date or CLAIM_ID in the model. v1 and v2 kept | The prediction is made before billing, so inputs created at billing (billed date, claim ID) are not available; v2 scored unbilled lines with mismatched inputs |
| 17 | **Scoring script** score_new_charges.py + denial_pipeline.py: saved models, no training, ~2 min; dated history copies (2026-12-10) | Daily scoring without the 1-hour training script; reproduces Step 18 exactly |
| 18 / v3 results | **v3 in use** (2026-12-11): test PR-AUC 0.545 vs 0.554 for v2; Stage 2 test macro F1 0.486 vs 0.492; Dec 458 flagged (4.3%) | Scoring before billing is the real use; the accuracy cost is small |
| 18 / threshold | **Keep 0.60** (user, 2026-12-11); no Dec refresh extract for now, work with the current Dec file | Smaller, more precise queue (v3 test: 6.3% flagged, precision 66%, recall 24%) |
| 19 / v4 | **Add Medicare NCCI PTP + MUE inputs as run v4_ncci** (user, 2026-12-11); `current_article` not used as an input (no gain); separate rule list not recommended (open) | A/B: Stage 2 macro F1 +0.005 valid / +0.012 test (4 seeds), Stage 1 neutral; article inputs no gain; unflagged rule hits barely riskier (14.8% vs 14.0%) |
| Slides | **Workflow diagrams updated** (2026-12-11): one PNG per option, `presentation/option_A_n8n_python.png` and `option_B_all_in_snowflake.png` (script `presentation/workflow_options.py`, rendered with headless Edge). They show scoring at posting, v4_ncci, the 0.60 flag, CMS files, the monthly outcome check and the retrain loop. The old combined `denial_scoring_workflows.png` is kept | The workflow changed (v3 / v4, CMS files); the user asked for icons and a separate slide per option |
| Slides | **Team deck extended** (2026-12-11): `presentation/claims_denials_model.pptx`, 41 slides with speaker notes (built by `presentation/build_deck.js`; the earlier 13-slide data-prep deck is kept, script `build_deck_data_prep_v1.js`). Sections: data preparation (first run), current runs (v1-v4, scored at posting), training (model choice, Stage 1 v3 results and drift, threshold 0.60, Stage 2 classes and per-class test results, per-line output), CMS reference data (the 4 files, the NCCI lookup with the 96372 / 99214 example, where the code uses them, signal, A/B tests, rule hits, quarterly refresh), dashboard (tabs, Dec 2026, queue columns with made-up rows, question box), daily workflow (Option A / B diagrams, routine), summary. Aggregates only; opened in PowerPoint without repair | User asked for a detailed update with training, dashboard and the CMS reference data |
| 19 | **Planned new features after v3** (2026-12-11): interaction rates, rolling 90-day history, NCCI PTP / MUE flags, LCD diagnosis support, auth / eligibility if available; each tested one at a time on validation | Model plateau is the inputs (Step 12); checklist coverage gaps (best-practices doc, section 10) |
| One version | **One model for everything** (user, 2026-12-11): the newest trained run (v4_ncci) gives (1) the history: trained Jan 2025 - Jun 2026, tuned Jul-Aug, tested Sep-Nov 2026, with the CMS NCCI lookups as inputs; (2) the work queue: all **unbilled** charges posted from Dec 2026 (`input_data_unbilled.sql`, `extract_data.py unbilled`). Billed lines leave the queue (`billed` column from the scorer). The queue uses the train-only model, not a refit on all months. `claims_denials.py` now saves `artifacts/<tag>/results_table.pkl` (valid + test lines with risk and flag); `app.py` v8 reads everything from that run's folder. Checked: AppTest with no errors; Dec rescored with v3 gave the same 458 flags, 291 of them not billed yet | The model in the queue is the one measured in the history tabs; no 2025-only v1 numbers in the dashboard after the retrain |
| 19 / v4 results | **v4_ncci trained 2026-12-12 and adopted** (one version). Stage 1 test (Sep-Nov 2026): PR-AUC 0.547 (v3 0.545), ROC-AUC 0.847 (same); at 0.60 flags 5.1% (v3 6.3%), precision 73.0% (66.3%), recall 21.5% (24.1%), denied $ caught 18.4% (19.9%). Valid at 0.60: precision 83.3%, recall 33.2%. Stage 2 ensemble valid: accuracy 0.664, macro F1 0.541 (0.540), top-3 0.880 (0.877); test: accuracy 0.638 (0.635), macro F1 0.490 (0.486), top-3 0.863 (0.861). Dec 2026 extract scored by v4: 337 flagged (v3 458), 213 of them not billed yet ($41,293); reasons on the unbilled flags: non-covered 42.7%, bundling 24.4% (v3: 11.1% of all flags), missing info 17.4%. Saved `artifacts/v4_ncci/results_table.pkl` (194,313 valid + test lines); dashboard history labels now come from the split dates | Small Stage 1 change, more precise queue, Stage 2 gain in line with the A/B; NCCI shows up as more bundling reasons |
| 19 / NCCI note | **CMS NCCI lookup shown to the reviewer** (user, 2026-12-12): new `ncci_note` column in the scored file and a "CMS NCCI lookup" column in the work queue (`dp.ncci_note`; `ncci_features(detail=True)` adds the paired codes and day units, scoring only, not model inputs, so training is unchanged). Check: Dec rescored with v4, risk, flags and reasons identical (max risk difference 4e-16). 869 of 10,763 lines have a note; 62 of the 213 flagged unbilled lines, 49 of them A4550 (surgical trays, MUE limit 0: Medicare does not pay it to practitioners; most at Pomona Valley 25, Upland 9), all with bundling as the likely reason | Reviewer sees the rule behind the risk; the score stays the model's (payer-specific weights) |
| Cleanup | **Folder cleanup** (user, 2026-12-12), about 2 GB freed (4.0 -> 2.1 GB). Deleted: v1 models / results (`artifacts/` root files incl. `dup_explore.pkl`), `artifacts/v2_2026nov/`, v1 and v2 figures (root `step4b`-`step16` files, `figures/v2_2026nov/`), `data/charges_2025.csv`, `charges_2025_old.csv`, `train.csv`, the old combined workflow image + `workflow_diagram.py`, the old data-prep deck + `build_deck_data_prep_v1.js`, `archive/` (first-version code), session backups / patch scripts / v2 logs in `scratch/`, `catboost_info/`, `__pycache__/`. Kept: v4_ncci (in use), v3_posting (fallback without CMS files), root `figures/step11_*` and `step12_*` (tuned settings every run reads), A/B scripts and logs, v3 / v4 training logs. The v1 / v2 entries stay in `RUNS` as a record | v4 replaces v1-v3; v3 kept so scoring still works if a quarter's NCCI files are missing |
| Cleanup | **Extract SQL trimmed** (user, 2026-12-12): deleted `input_data.sql` (v1 query; same as `input_data_train.sql` except `CHARGE_YEAR = '2025'` only) and `input_data_dec2026.sql` (replaced by `input_data_unbilled.sql`). `extract_data.py` jobs are now `train` and `unbilled`; with no argument it runs both. Mentions updated in `claims_denials.py`, `charges_2025.md` and the deck script (`build_deck.js`: speaker note and daily commands; the .pptx itself is not rebuilt yet) | Two queries left: training and the daily work queue |
| Queue / slides | **First unbilled extract scored, deck rebuilt** (user, 2026-12-12). Extract: 8,464 rows (76 columns, 11 s); scored 8,321 (40 non-procedure / no DX1 / $0, 103 Self Pay), all posted Dec 2026 and unbilled. v4 flags 247 (3.0%): 82 high, 165 medium, $52,280; reasons non-covered 49.4%, bundling 22.3%, missing info 17.8%; KERN ECM 119 of 1,082 lines, Kern Family Health Care 119 flagged; 69 flagged lines with a CMS NCCI note, 51 of them A4550. Deck `claims_denials_model.pptx` (41 slides) updated to v4: runs (v1 / v2 retired, v3 fallback), Stage 1 / 2 results, threshold table, dashboard tabs, unbilled queue slide, NCCI column in the example queue, routine and summary; checked as images through PowerPoint | Deck matches the model in use |
| Docs | **Dashboard user manual** (user, 2026-12-13): `DASHBOARD_USER_MANUAL.md` for new users: opening the page, layout, key ideas (risk, bands, 0.60, the 11 reasons + who fixes, NCCI), question box, every sidebar control and which tabs it affects, all 3 tabs (tiles, charts, table columns, NCCI note texts, reveal switch), worked examples, daily routine, messages, privacy, glossary. Linked from README. Label fixes made at the same time so the manual matches the screen: date column "Posted" (v3 / v4 score at posting; was "Posted / billed" / "Submit date"), grouping and month axis "Posting month", missing-history error names the training run (not `build_results_table.py`), question assistant updated to the v4 periods (Jul-Aug / Sep-Nov 2026) and the current tab names | New users can work the queue without a walkthrough |
| Docs | **Dashboard user guide deck** (user, 2026-12-13): the text manual was not easy to follow, so `presentation/dashboard_user_guide.pptx` (30 slides) replaces it as the main guide: start here, work queue, replay, performance, working with it, quick reference; numbered callouts on real screenshots. Screens use made-up demo data only (no PHI): `presentation/user_guide/make_demo_data.py` writes `artifacts/demo/`, the app reads it when `DASHBOARD_DATA_DIR=artifacts/demo` is set (shows an orange "Demo data" note), `take_screenshots.py` (Playwright + Edge, port 8502) takes the shots, `build_user_guide.js` builds the deck. Dashboard fixes made at the same time: "Stage 2 model" shown as "predicted by the reason model"; bar charts show every label and no clipped values; history tab uses plain column names (Lines, Denied, Precision, Recall ...). `DASHBOARD_USER_MANUAL.md` kept as the detailed reference | New users learn the screen from pictures, not text |
| Docs | **Reviewer trade-off slide** (user, 2026-12-14): guide slide 24 "More reviewers, lower threshold" (deck now 31 slides) plus `presentation/precision_recall_tradeoff.png` (`presentation/tradeoff_chart.py`). Real v4 totals on the 194,313 Jul-Nov 2026 lines, matching the history tab with both periods: 1 reviewer (about 12,000 lines) = threshold 0.60, 12,221 flagged, 9,611 denied, precision 78.6%, recall 27.1%; 2 reviewers = 0.49, 24,000, 14,995 (+5,384, 46% of the extra lines denied), 62.5% / 42.3%; 3 reviewers = 0.42, 36,000, 20,772 (+5,777, 48%), 57.7% / 58.5%. Slides 23-24 use a real screenshot of the history tiles (totals only, `real_history_tiles.py` against port 8501); slide 23 numbers changed from the test-only 73% / 22% to the dashboard's 78.6% / 27.1%, with test-only figures shown beside them | Shows what a second reviewer would buy |
| 19 / NCCI note | **NCCI note reworded for reviewers** (user, 2026-12-15): the note now describes the line as billed and says what to check, and names the modifier found (new `ncci_bypass_mods`, scoring only). Example, 99214 billed with 96372 and modifier 25: was "PTP: pair with 96372, bypass modifier present", now "Bundling (NCCI): billed with 96372 on the same visit; modifier 25 is already on this line, so it can be paid separately. Check the notes show a significant, separate visit beyond the 96372." Missing modifier suggests 25 for visit codes (99201-99499), 59 / XU otherwise. MUE: per-line limits (indicator 1) now judged on the line's own units and say "on this line" (was "that day" on the day total). The facts come from the CMS tables; the wording is ours. Unbilled queue rescored: risk / flags / reasons identical (max difference 2e-16), same 814 lines with a note. Model-driver text for ncci_ptp 1 / 2 now "bundled pair, modifier already on the line" / "bundled pair, modifier missing". Manual, guide slides 15-17 (example now 99214 + 96372, the right direction) and demo data updated | Reviewer reads the note the right way round: 25 already there = billed correctly, check the notes |
| Dashboard | **Payer-answer tile and outcome column removed from the unbilled work queue** (user, 2026-12-15): unbilled lines have no payer answer; the 3.2% (270 lines) that showed one have a single transaction posted 7-11 Dec, about half $0 adjustments and half small round payments ($10-$95, likely co-pays / pre-billing adjustments), none denied or flagged. Tab 1 now has 4 tiles and no "Outcome so far" column (also not in its CSV download); the replay tab keeps both. Manual and guide slides 11 and 15 updated (new demo screenshots). The team deck (`claims_denials_model.pptx`) still shows an outcome column in its example queue | Reviewers are not misled by pre-billing transactions |
| Dashboard | **Keyword reader period words fixed** (2026-12-16): with "Use Claude" off, month words mapped to the first run's periods ("sep" / "oct" = validation, "dec" / "jan" = test). Now v4: jul / aug / validation = validation, sep / oct / nov / test = test. Also "by provider group" was read as rendering provider (keyword order); fixed | Typed periods give the right months offline |
| Docs | **"What next" slide** (user, 2026-12-17): last slide (42) of `claims_denials_model.pptx`: three follow-on models on the same data and dashboard: denial appeal / overturn prediction, underpayment / contract variance, prior authorization need (what each predicts, who uses it, data, what it reuses). Suggested order in the notes: underpayment, appeal, prior auth. Same slide added as the last slide (32) of `dashboard_user_guide.pptx` | Next projects agreed in one place |
| Docs | **Financial impact deck** (user, 2026-12-17): `presentation/financial_impact.pptx` (11 slides), numbers from `presentation/financial/financial_figures.py` -> `financial_figures.json` (totals only), deck `build_financial_deck.js` reads the json. Test months Sep-Nov 2026, threshold 0.60: 4,005 flagged + denied lines, $1,015,263 denied charges (18.4% of $5.51M). Payment rate of NOT-denied lines: 31.1% of charges incl. lines not paid yet; 43.2% for the 78% already paid by insurance. Expected payment on the flagged denied lines (code + payer rate, else code, else 43.2%) $419,418 (41.3%), paid so far $23,026, at stake $396,391 a quarter; G9012 (Kern ECM / Kern Family) $250,418 of it. By real reason: billing-fixable (missing info, coding, COB, timely filing) $92,129, front-end (auth, eligibility, credentialing) $68,520, little new money (duplicate, bundling) $75,980, hard (non-covered, other) $159,762 -> realistically recoverable $92K-$161K a quarter, $369K-$643K a year (x4, assumes every line in those groups is fixed). Today's queue: 247 flagged, $52,280 charges, $22,173 expected payment | Money case for the model, every line defined |
| Dashboard | **Line of business filter** (user, 2026-12-17): first sidebar filter, above Facility: ECM = facility name contains the word ECM (KERN ECM, La ECM), Non-ECM = the other 54 facilities; filters all three tabs. Unbilled queue: ECM 1,983 lines / 142 flagged ($37,460), Non-ECM 6,338 / 105 ($14,820). History Jul-Nov: ECM 70,510 lines, 25,482 denied (72% of all 35,487 denials); Non-ECM 123,803 lines, 10,005 denied. Question box: 'ECM' / 'non-ECM' / 'non ecm' understood by Claude and the keyword reader (name matching now ignores spaces and dashes). Manual, guide slides 4 and 9 updated (demo data: two made-up ECM facilities) | Look at ECM and the rest of the business separately |
| Dashboard | **Street Medicine counted as ECM** (user, 2026-12-17): ECM = facility name contains ECM or Street Medicine (KERN ECM, La ECM, KERN STREET MEDICINE, La Street Medicine); the other 52 facilities = Non-ECM. Unbilled queue: ECM 2,211 lines / 169 flagged ($43,373), Non-ECM 6,110 / 78 ($8,907). History Jul-Nov: ECM 75,020 lines, 26,959 denied (76% of 35,487); Non-ECM 119,293, 8,528 denied. Manual and guide slide 9 updated | Street Medicine is part of the ECM business |
| Docs | **Shareable HTML dashboard** (user, 2026-12-17): `presentation/manager_dashboard/claims_denial_dashboard.html` (one file, offline, ~0.6 MB), built by `build_html.py` from `template.html`. Grouped totals only (no charge / claim / encounter IDs, no single lines, no patient fields; rendering provider names included at the user's request). Filters: line of business (All / ECM / Non-ECM), facility, payer, rendering provider (each All), period (performance). Sections: work queue (247 flagged, $52,280), model performance (78.6% / 27.1% both periods; 73.0% / 21.5% test), financial impact ($396,391 at stake, $92,129-$160,649 recoverable a quarter), reviewer trade-off (by line of business). Totals checked against the deck | Manager can explore without the laptop |
| Docs | **HTML dashboard rebuilt to mirror the app** (user, 2026-12-17: "close to the current dashboard with tabs, no financial impact"): same 3 tabs (Work queue unbilled · Replay of the test months with the reveal switch · Model performance) and the same sidebar (line of business, facility, payer, rendering provider, period; group by any of the 9 groupings, groups to show 5-40, order by denied lines / denial rate, minimum lines, chart / table, reset). CSV download under each table. Financial impact and trade-off sections removed. Not included: line-level review queue (privacy) and the question box (needs Claude). One cube per grouping, ~4.2 MB. Checked in Edge, no JS errors: tab 1 8,321 / 247 / 82 / $52,280 (ECM 2,211 / 169 / $43,373); tab 2 107,699 / 5,490 / 5.1% / $1,357,041, revealed 73.0%, first reason right 69%, top 3 94%, 14,594 denied not flagged ($4,496,213); tab 3 194,313 / 35,487 / 18.3% / 12,221 / 78.6% / 27.1% (test 73.0% / 21.5%) | Manager sees the dashboard as the team does |
| RAG | **Sizing check before any RAG work** (user, 2026-12-18, `scratch/count_ncci_mue_flagged_v4.py`, aggregates only). v4 flagged test lines (Sep-Nov 2026): 5,490 lines, $1.36M. **NCCI / MUE situation: 505 lines (9.2%), $82k (6.1%), 85% denied**: MUE line units over the limit 414, MUE day units 13, PTP bundled (missing / no modifier allowed) 7, PTP pair with a bypass modifier 81. Stage 2 "Bundling / inclusive" as reason 1: 468 lines, 384 of them break a rule (the MUE lines are reported by payers as bundling: 331 of 414 actual Bundling). "Non-covered / benefit limit" = 2,956 lines (54%), only 2 break an NCCI / MUE rule. The NCCI / MUE explanation already exists as the "CMS NCCI lookup" column (`dp.ncci_note`, 2026-12-15). **Not decided yet:** whether RAG should target the Non-covered / benefit limit group (needs payer coverage / benefit policy text; Medicare LCD articles cover only 370 flagged Medicare lines) | The lookup group is small and already explained by a rule note without an LLM; the large unexplained group is Non-covered / benefit limit |
| RAG | **Option A: who is the Non-covered / benefit limit group** (user, 2026-12-18, `scratch/size_noncovered_v4.py`, aggregates only). Flagged test lines with Stage 2 reason 1 = Non-covered: 2,958 (54%), $750k (55%), 65% denied. **Almost one payer and three codes:** Kern Family Health Care 2,858 lines (97%), facility KERN ECM 2,854; codes G9012 2,151 + G9008 369 + G9007 347 = 97% (ECM care-coordination codes). Actual denial code of the denied Non-covered lines: **CARC 119 "benefit maximum reached" 1,258 of 1,315 (96%)**. Other denials in this group: Duplicate 311, Authorization 220. **Recommendation (not yet decided): no RAG for this group.** It is one payer's frequency / benefit limit for ECM codes, so a fixed rule note (like the NCCI note) is better than document search, once the limit per member per period is known from the Kern Family Health Care ECM contract / billing guide | Retrieval is for many varied documents; here one rule explains ~96% of the denied lines in the biggest group |
| RAG | **PVMG-CMG PCP contract checked against flagged lines** (user, 2026-12-18, contract PDF uploaded; aggregates only). It is an IPA provider contract (Pomona Valley Medical Group / ProMed and Upland Medical Group with Chaparral Medical Group, 1999-2020 with amendments): capitation, Exhibit B / B-1 exclusions from capitation, fee schedules for injectables and vaccines, timely filing 90 days, later 120 days, disputes 365 days, auth for adult Medi-Cal vaccines. v4 flagged test lines: **PVMG 341 lines ($38.8k, 89% denied), Bundling as reason 1 on 273; A4550 surgical tray 228 lines, 92% denied**; Upland 44 lines, A4550 29 (93% denied). The contract says trays are not payable with 20526 / 20550-20553, and anything not listed in Exhibit B is included in capitation, which explains the A4550 denials. **Recommendation (not yet decided): extract each payer / IPA contract into a structured rules table** (payer, line of business, code, payable / in capitation, condition, rate, effective date; the latest amendment wins) and show it as a rule note like the NCCI note. Use RAG only for free-text questions across many contracts. **PHI: pages 46-50 hold a member eligibility list, so remove them before any LLM / RAG use** | The contract explains the second biggest Bundling cluster; exact rules are better as a lookup than as retrieval |
| RAG | **Contract rules document built** (user, 2026-12-18): `contracts/pvmg_upland_cmg_pcp_rules.md` (readable) + `contracts/pvmg_upland_cmg_pcp_rules.csv` (108 rows: 65 rules + 43 vaccine rates, with effective date, status, PDF pages). Full PDF is 288 pages (1999-2020), not 50; member lists on PDF pp. 46-51 and 78-79 were left out, and no member data is in the outputs. Key current rules: anything not in Exhibit B (11/2011) is in capitation; A4550 pays $40 ($25 Medi-Cal) except with 20526 / 20550-20553; timely filing 120 days from DOS (replaces 90); disputes 365 days; PVMG Medi-Cal FFS at 100% of Medi-Cal (2019); 5/11/2020 vaccine schedule. **Correction to the previous row:** `scratch/check_a4550_tray_v4.py` shows 0 of the 257 flagged PVMG / UMG A4550 lines are billed with 20526 / 20550-20553 (they come with 99214, 11102, 17000), so the contract tray rule does NOT explain the denials; on paper the tray should pay. **Open:** ask payer contracting whether a newer rule (later Exhibit B or CMS bundling, A4550 status B) applies, or whether these are appealable. Not yet wired into the dashboard | Exact rules as a lookup table; the tray finding needs the payer's answer before a rule note says "expected denial" |
| Dashboard | **Contract rules in the unbilled work queue** (user, 2026-12-18: "do 1 and 2"). New `contract_rules.py` looks up `contracts/*_rules.csv` (new `note` column = dashboard text) by payer -> IPA (PVMG, UMG), line of business from the insurance plan name (Sr -> Senior, Mcal -> Medi-Cal, else Commercial), code, date of service, and the other codes of the same person + day (tray rule). `score_new_charges.py` writes `DATE_OF_SERVICE`, `contract_lob`, `contract_note`, `contract_file_by` (DOS + 120 days); rescored unbilled: risk / flags / reasons / drivers 100% unchanged vs before. App tab 1: review queue gets "Contract rule", "Contract file-by", "Days left to file"; new section "Contract checks" over ALL unbilled lines of contracted payers: 1,564 lines, **4 past the filing limit ($766)**, 0 due within 14 days, 6 within 31-60; main rule: capitated / encounter only 1,367, tray R-026 40 (all 40 flagged), $15 EKG / spirometry 51, injectables 35. Reviewer info only, not a model input. UMG uses the PVMG exhibits (marked "[PVMG exhibit]") | Contract facts next to the risk score; timely filing caught before billing |
| Planning | **Corrective action when rebilling** (team demo feedback, 2026-12-18): options A-E (playbook by CARC / RARC, learn fixes from history, capture actions in the app, action model, Claude wording) and the suggested order are in `corrective_action_plan.md`. Not decided yet | Separate document so the plan and its decisions are in one place |
