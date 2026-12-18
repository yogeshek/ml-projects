# Corrective action when rebilling: options and plan

Started 2026-12-18, after the team demo. **Request:** along with the denial prediction, show the corrective action to take when the claim is fixed and rebilled.
Status: **options written down, nothing built yet, next step not decided.**

## 1. Two situations

| Situation | Where in the dashboard | What we know | What the action can be |
|---|---|---|---|
| Before billing | Work queue (unbilled charges) | Predicted risk and top 3 likely reasons (Stage 2) | A *likely* fix, to prevent the denial |
| After a denial (rebill) | Replay tab today; a future denied-claims queue | The actual denial code (CARC / RARC) and message | A *specific* fix for that denial |

## 2. What the data has today

- One row per charge line: codes, modifiers, units, diagnosis codes, payers, place of service and provider, plus the first denial (category, reason, message, date) and payment totals (`LBL_TOTAL_PAID`, `LBL_FIRST_PAID_DATE`, `LBL_N_TRANSACTIONS`).
- **It does not record what the biller changed before resubmitting.** A corrected claim, the modifier added and the payer switched are not stored as separate fields.
- Lookups already built that make an action specific to a line:
  - the CMS NCCI / MUE note (`dp.ncci_note`)
  - the contract rule note and file-by date (`contract_rules.py`, `contracts/*_rules.csv`)
  - the Stage 2 likely reason and "who fixes it"

## 3. Options

### A. Action playbook: denial code to corrective action (recommended first)

This is a rules table, like the contract CSV. Each row maps a root cause and CARC / RARC code (plus payer where needed) to:
- the action
- who does it
- the documents to attach
- whether to rebill, file a corrected claim, appeal or write off

| Denial | Action shown |
|---|---|
| CARC 97 bundling, NCCI pair with a modifier allowed | Add 25 (E/M) or 59 / XU only if the notes support a separate service; otherwise remove the line |
| CARC 97, PVMG surgical tray (A4550) | See the contract note. If the tray was billed without 20550-20553, dispute within 365 days |
| CARC 16 + RARC M-codes (missing information) | Fix the field the RARC names (referring NPI, authorization number, ...) and send a corrected claim (frequency code 7) |
| CARC 22 / 109 (COB / wrong payer) | Bill the correct primary payer; attach the primary EOB to the secondary claim |
| CARC 197 / 15 (authorization) | Get the retro authorization number, then resubmit with it |
| CARC 29 (timely filing) | Appeal only with proof of timely filing; otherwise write off |
| CARC 18 (duplicate) | Do not rebill; check the status of the original claim |
| CARC 119 (benefit maximum; mostly Kern Family Health Care ECM) | Do not rebill: the frequency limit was reached. Write off or move to the next period |

- **Pros:**
  - no new data needed
  - deterministic, with no LLM
  - combines with the NCCI note, contract rule and file-by date, so an action can be specific to a line, e.g. "Add modifier 25: billed with 11102 the same day; the CMS NCCI table allows a modifier"
- **Cons:** written by hand, so it needs review by billing and coding leads. It says what should work, not what has worked.
- **Work:** take the top denial codes per root cause from the training data; a few dozen codes cover most denials. Draft the actions, then review them with the team.

### B. Learn from history what actually fixed it

Take the lines that were denied and later paid. Compare the denied version with the paid one:
- modifier added or changed
- units changed
- diagnosis changed
- payer changed
- code changed

Then show the success rate per payer × code × reason. Example: "Last 12 months, PVMG / 99214 / bundling: 68% paid after adding modifier 25 (n = 140)."

- **Pros:** evidence-based, and specific to each payer.
- **Cons:** only possible if a fixed claim appears as a new charge line in the same encounter, or if the billing system keeps a correction / transaction history. Otherwise the extract SQL needs the rebill or transaction table.
- **Work:** first a quick count in the current extract: can denied lines be matched to a later paid line in the same encounter, and what changed?

### C. Capture the action taken in the dashboard

The biller picks the action they took from a dropdown, plus "paid after rebill? yes / no".

- **Pros:** builds real data on which fixes work, which is what B and D need. It also measures success over time.
- **Cons:** the dashboard is read-only today. This needs saved input (a local table or a database), user names, and a decision on where the data lives.

### D. Model that predicts the action

This is a classifier like the Stage 2 reason model, one level deeper: from the reason to the fix.

- **Needs:** labelled actions from B or C. This comes later.

### E. Claude to word the instructions (optional)

The facts come from A and B, and Claude only turns them into a short work instruction.

- **Rules:** grouped values only, never data rows, as in `query_assistant.py`.
- **Cost / benefit:** fixed templates are probably enough, so this only helps when the wording needs to vary a lot.

## 4. Suggested order

1. **A**: playbook for the top denial codes, reviewed with billing and coding.
2. **B count**: check whether rebilled lines can be matched to their originals in the current extract.
3. **C**: if the team will use it, capture the action and the result.
4. **D / E**: later, once there are enough recorded actions.

**Output in the dashboard:** a "Corrective action" column next to the likely reason, in both work queues. In the replay tab the actual denial code is known, so the action there is the exact one for that code.

## 5. Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-12-18 | Options A-E written down; A first, B count next suggested. **Not yet decided** | Team demo: the prediction alone is not enough, reviewers need the fix |
