# Denial Prediction: Best Practices

> **Source note:** compiled from established revenue-cycle and machine-learning practice (HFMA / AAPC-style denial taxonomies, CMS edit files, common claim-scrubber and RCM-analytics approaches), cross-checked against an independent online summary of industry practice that agreed on the main points and added several (soft vs hard denials, claim-level cascading, 837/835 data, appeal likelihood, impact measurement). It was not produced from a formal literature review. Check payer-specific details against your own team's rules and current payer policies.

---

## 1. Frame the problem in two stages

Most production systems split denial prediction into two models:

| Stage | Question | Type | What it drives |
|---|---|---|---|
| **1. Denial risk** | Will this charge line be denied? | Binary (probability) | Which lines to review **before submission** |
| **2. Denial category** | If it is denied, why? | Multi-class | **What to fix**, and which team fixes it |

A category-only model (stage 2), trained on denied lines only, answers *"if this line is denied, which category is most likely?"*. It **cannot** tell you whether a line will be denied at all: every line gets a category, including clean lines that would be paid.

### Data needed
- **Stage 1 needs both outcomes.** Without paid lines there is no baseline of what a clean claim looks like, so P(denial) cannot be estimated.
- The full population usually comes from joining **837 claim submissions** (what was billed) with **835 remittances** (what the payer decided), covering **all adjudicated lines, paid and denied, over the same period**.

### What denied-only data can still support
| Model | Question | Notes |
|---|---|---|
| **Denial reason / category** | Which root cause, if denied? | Multi-class over CARC / RARC codes or groupings |
| **Appeal / overturn likelihood** | Which denials are recoverable? | Often the **best return on investment**: it prioritises the post-denial work queue |
| **Clustering / pattern mining** | Where do denials concentrate? | No labels needed. Finds root causes by payer, provider or code combination |

### Grain: line and claim
- **Line level** is more precise and points to the exact service to fix.
- Denials often **cascade across a claim** (one problem denies several lines), so many teams model **both levels** (line risk plus claim risk) or add claim-context features to the line model.

### Prediction time
- **Pre-bill** (as a claim scrubber) or **post-submission** (prioritising follow-up). This decides which features are allowed: anything known only after adjudication is leakage.

---

## 2. Use a root-cause taxonomy, not raw categories

Raw reason codes (CARC / RARC) and free-text categories are too fine-grained and inconsistent to predict well. The common practice is to group them into a **small set of actionable root causes**:

| Root-cause group | Typical codes / categories | Who fixes it |
|---|---|---|
| **Front-end / access**: eligibility, coverage, registration | CO27, CO31, CO109; *Eligibility related issue* | Registration / front desk |
| **Authorization / referral** | CO197, CO198, CO15; *Authorization* | Prior-auth team |
| **Coding**: bundling, modifiers, medical necessity | CO97, CO4, CO11, CO50, CO236; *Inclusive* | Coders |
| **Billing / submission**: duplicate, timely filing, missing info | CO18, CO29, CO16; *Duplicate, Timely Filing, Additional Information Required* | Billing team |
| **Coordination of benefits** | CO22, CO23; *Primary Paid Maximum* | Billing / COB |
| **Benefit limits** | CO119; *Maximum Benefit Reached* | Patient / financial counselling |
| **Not real denials**: contractual, capitation, patient share | CO45, CO24, PR1-3; *Capitation* | **Exclude from the target** |

Two rules almost everyone applies:

- **Exclude contractual adjustments and capitation** (CO45, CO24, PR1-3). They are expected adjustments, not denials. Keeping them teaches the model "is this patient capitated?" instead of "what will go wrong?".
- **Aim for about 6-12 classes.** Fewer, well-separated classes are more accurate and more useful than hundreds of raw categories. Merge rare ones into "Other".

### Label definitions
- **Use initial denials**, and keep them **separate from final write-offs**. An initial denial may later be overturned and paid; a write-off is the final loss.
- **Soft vs hard denials** is a useful extra label or grouping:

| Type | Meaning | Examples |
|---|---|---|
| **Soft** | Fixable: correct and resubmit or appeal | Missing information (CO16), coding / modifier errors (CO4), authorization added later, COB corrections |
| **Hard** | Final: no resubmission will pay it | Benefit maximum reached (CO119), non-covered service, timely filing expired (CO29) |

  Soft denials are where pre-bill prevention and rework pay off. Hard denials are mainly prevented upstream (eligibility, authorization, filing on time).

---

## 3. Handle label maturity (right-censoring)

A line that looks paid today may still be denied later. This is right-censoring, and the standard fix is a **maturity window**:

- Treat a line as "not denied" only once its claim has been fully processed: typically **90-120 days after submission**, or once the remittance (835) is final.
- Leave recent, not-yet-processed lines out of training (or at least out of the "not denied" class).

---

## 4. Use features that reflect payer rules

Only use information that is known **before submission**.

**Strongest signals**
- **Payer × CPT** and **payer × diagnosis** combinations: denial rules are payer-specific.
- **Historical denial rates**, computed **only from the past** (time-safe target encoding). Example: "this payer denied 18% of this CPT in the previous 90 days".
- **Duplicate and bundling signals**: the same patient + date + CPT already billed, and the number of CPTs on the same claim.
- **Timeliness**: days from date of service to submission, compared with the payer's filing limit.
- **Authorization and eligibility flags**, if available (auth number present, eligibility checked).
- **Modifiers, units, place of service, provider specialty, referring provider.**

**External public data commonly added**
- **CMS NCCI edits**
  - *Procedure-to-procedure (PTP)* pairs: which CPT pairs are bundled. These explain many CO97 / CO236 denials.
  - *Medically Unlikely Edits (MUE)*: maximum units per CPT per day.
  - Free from CMS and updated quarterly.
- **LCD / NCD coverage rules**: which diagnoses justify which procedures (medical-necessity denials, CO50).

**Combine machine learning with rules.** A line that breaks an NCCI or MUE edit is effectively certain to be denied, so a deterministic rule catches it and the model handles everything else.

**Never use as features** (leakage, because they are only known after the payer responds): payments, adjustments, balances, claim status, and every denial field (reason, category, dates, counts, messages).

---

## 5. Validate properly

- **Time-based split:** train on earlier months, validate and test on later months. Payer policies change, so a random split overstates performance.
- **Group by claim or patient** so lines from the same claim never land on both sides of a split.
- **One row per charge:** for category models, use the **first** denial of each charge and drop repeat-denial rows.
- **Monitor drift after go-live** and **retrain regularly** (monthly or quarterly).

---

## 6. Choose metrics that match how the model is used

| Model | Metrics |
|---|---|
| **Denial risk (binary)** | **PR-AUC** (denials are rare, so accuracy is misleading); **recall at review capacity**, e.g. "if staff can review 10% of lines, what share of denials do we catch?" |
| **Denial category (multi-class)** | **Macro F1** (every class counts equally); **per-class recall**; **top-3 accuracy**, since showing a biller the 3 most likely reasons is useful |
| **Both** | **Dollar-weighted results** (charges caught vs missed; a missed $5,000 denial matters more than a $20 one); **calibration**, if probabilities drive work queues |

**Make the model value dollars, not just counts:** train with **sample weights based on the charge amount** (e.g. `sample_weight = log1p(charges)`), so high-dollar denials count more during training as well as in evaluation.

---

## 7. Models

- **Gradient-boosted trees** (LightGBM, XGBoost, CatBoost) are the standard choice for this kind of table data.
- **High-cardinality codes** (CPT, DX, payer, provider): native categorical handling or time-safe target encoding.
- **Class imbalance:** class weights or tuned decision thresholds; merge rare categories into "Other".
- **Explainability:** **SHAP** values per prediction, so a biller sees *why* a line was flagged (e.g. "payer X + CPT 99214 + modifier 25").
- Always compare against simple baselines (most-frequent class, logistic regression) to show the model adds value.

---

## 8. Privacy and operations

- **HIPAA:** use the minimum necessary data, keep extracts on approved machines and out of version control, and **never send claim data to external LLMs or APIs**.
- **Run before submission**, inside the claim-scrubbing workflow, and route high-risk lines to a **work queue with the predicted reason and a suggested fix**. Actionability is what makes these models valuable.
- **Close the loop:** record what staff did with each flag (fixed, ignored, still denied) and the **appeal outcomes**, and feed them into future training.
- **Monitor drift by payer**, since payer policies change constantly.

### Measure real impact, not just offline metrics
Run a **pilot or holdout** (some claims scored and worked, some not) and compare:

| Business metric | Meaning |
|---|---|
| **Denial rate** | Share of submitted lines / claims denied |
| **First-pass yield** | Share of claims paid on the first submission, with no rework |
| **Days in A/R** | How long charges stay unpaid |
| Recovered dollars, staff hours | Money saved vs effort spent on flagged lines |

---

## 9. What this means for our project

Current data: `GOLD.CLAIMS.claims__denials` (2025), which contains **denied lines only** (296,738 denial events, 243,043 unique charges).

1. **Group `DENIAL_CATEGORY` into about 8-10 root-cause classes** (table in section 2) instead of the 674 raw values. **Drop Capitation and contractual-only rows** from the target.
2. **Fill the missing categories (39%)** from the reason codes (`DENIAL_REASON` / CARC codes) where possible.
3. **Use the first denial only** (`DENIAL_TYPE = 'Fresh_Denial'`, one row per charge) and a **time-based split**.
4. **Consider a soft / hard label** alongside the category, since it says whether a denial is worth reworking.
5. **Plan stage 1 next.** 2025 is now mature enough that a denied yes/no model on *all* charge lines (837 claims / a charges table joined to the 835 remittances or this denials table on `CHARGE_ID`) is feasible. That is the industry-standard first step for pre-bill scoring, with the category model running second.
6. **A strong option with the current data: appeal / overturn likelihood.** About 21% of the denied rows later show a payment, so "will this denial be recovered?" can be predicted from denied-only data and helps prioritise the work queue.
7. **Later, add CMS NCCI (PTP) and MUE edits** as features or rules. They are free and directly relevant to bundling and unit denials.
8. **Before rollout, plan a pilot** and measure denial rate, first-pass yield and days in A/R.

---

## 10. Coverage check against a common feature checklist (2026-12-11)

How the model's inputs (v3, scored at posting) compare with a standard list of denial-prediction feature groups. ✅ covered · ◐ partly · ❌ missing.

| Group | Covered | Have | Missing |
|---|---|---|---|
| Payer | ◐ | plan, payer subgroup (target-encoded denial rate), secondary payer, cap / FFS | network status, payer policy-change dates (payer × code target encoding tested in Step 12b: no gain; only a time-aware version is untested) |
| Codes | ◐ | CPT / HCPCS, DX1-DX4 and groups, modifiers 1-2, counts, place of service, code type | diagnosis supports procedure (LCD / NCD), NCCI bundling pairs, MUE unit limits |
| Authorization / eligibility | ❌ | has secondary, referring provider | prior auth, eligibility check, coverage dates (Stage 2's weakest classes) |
| Timing | ✅ | service → posting gap, days left to file, past filing limit, weekday / weekend | (resubmissions out of scope: scored before the first submission) |
| Patient | ◐ | age, sex (no race / ethnicity / patient zip) | prior denial history, coverage changes |
| Provider / billing | ◐ | rendering provider, supervisor differs, specialty, provider group, facility | credentialing, NPI / taxonomy match |
| Financial | ◐ | charge, units, Medicare / Medi-Cal fees, caps | charge-to-expected ratio, outliers per code |
| Documentation / data quality | ❌ | | ID / NPI validity, attachments, eligibility mismatches |

Practical tips: leakage ✅ (v3 drops the billed date and claim ID) · reason model ✅ (Stage 2) · interactions ◐ (CatBoost pairs; payer × CPT encoding tested in Step 12b, no gain) · boosted trees ✅ · PR-AUC / review capacity ✅ · time split ✅, retraining / monitoring ◐ · SHAP ✅.

### Reference files (free; CMS asks you to accept the AMA CPT licence before downloading)

These sites block automated downloads, so a person downloads the files and places them in `data/reference/` (git-ignored).

| File | What it contains | Where |
|---|---|---|
| Medicare NCCI PTP edits, practitioner | Code pairs that are bundled, with modifier indicator 0 / 1 | https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits (search: "Medicare NCCI PTP edits practitioner") |
| Medicare NCCI MUE, practitioner | Maximum units per code per day | https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits (search: "Medicare NCCI medically unlikely edits") |
| Medicaid NCCI PTP + MUE (Medi-Cal follows these) | Medicaid versions | https://www.medicaid.gov/medicaid/program-integrity/national-correct-coding-initiative-medicaid/index.html (search: "Medicaid NCCI edit files") |
| Medicare Coverage Database (LCDs, articles, NCDs) | Diagnosis codes that support each procedure | https://www.cms.gov/medicare-coverage-database/downloads/downloads.aspx (search: "Medicare Coverage Database downloads") |

Before downloading, check whether the billing system's claim scrubber edits are already in Snowflake: same rules, and they match what billers see.
