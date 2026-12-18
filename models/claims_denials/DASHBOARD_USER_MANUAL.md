# Claims denial dashboard: user manual

This manual explains every part of the claims denial dashboard: what each number, chart, column and button means, and how to use them in daily work. You don't need to know how the model works. Where it matters, there is a short plain-language explanation.

*Version: 13 December 2026, for model **v4_ncci**. Example numbers come from the unbilled queue scored on 12 December 2026.*

---

## Contents

1. [What the dashboard does](#1-what-the-dashboard-does)
2. [Opening the dashboard](#2-opening-the-dashboard)
3. [The screen at a glance](#3-the-screen-at-a-glance)
4. [Key ideas in plain words](#4-key-ideas-in-plain-words)
5. [The question box](#5-the-question-box)
6. [The sidebar](#6-the-sidebar)
7. [Tab 1: Work queue (unbilled charges)](#7-tab-1-work-queue-unbilled-charges)
8. [Tab 2: Work queue (replay of the test months)](#8-tab-2-work-queue-replay-of-the-test-months)
9. [Tab 3: Model performance (history)](#9-tab-3-model-performance-history)
10. [Reading a flagged line: worked examples](#10-reading-a-flagged-line-worked-examples)
11. [A daily routine for reviewers](#11-a-daily-routine-for-reviewers)
12. [Messages you may see, and what to do](#12-messages-you-may-see-and-what-to-do)
13. [Privacy and data handling](#13-privacy-and-data-handling)
14. [Glossary](#14-glossary)

---

## 1. What the dashboard does

Every new charge line is scored **when it is posted, before it is billed**. For each line the model gives:

- **A denial risk** from 0 to 1: how likely the payer is to deny this line.
- **The 3 most likely denial reasons**, out of 11 root causes, with a percentage for each.
- **Who usually fixes it**, such as coders, billing or the prior-auth team.
- **Why it looks risky:** the details of the line that pushed its risk up most.
- **The CMS NCCI lookup:** whether the line breaks a Medicare bundling or unit-limit rule.

Lines with a risk of **0.60 or more are flagged** and appear in the review queue. The goal is to fix them before the claim goes out.

The dashboard has three tabs:

| Tab | What it is for | Are the answers known? |
|---|---|---|
| **Work queue (unbilled charges)** | Daily work: today's flagged lines that are not billed yet | No. This is a real forecast |
| **Work queue (replay of the test months)** | Training and demos: the same queue for past months, with a switch to see what really happened | Yes, hidden until you reveal them |
| **Model performance (history)** | How good the model is: denials and flags by facility, payer, month, and so on | Yes |

---

## 2. Opening the dashboard

1. Open a browser on the laptop that runs the dashboard.
2. Go to **http://localhost:8501**.

The page can only be opened **on that laptop**, because the data is patient-level. Other computers can't reach it.

**If the page does not open**, the dashboard isn't running. The person who maintains it starts it from the `models/claims_denials` folder:

```bash
streamlit run app.py
```

**When is the data updated?** The queue is refreshed when the daily scoring is run. The first line of the work-queue tab says when the current queue was scored, for example "scored on 12 Dec 2026". After a new scoring run, **refresh the browser page** to see the new lines.

---

## 3. The screen at a glance

```
+--------------------------------------------------------------------------------------------+
|  Claims denial model                                                                       |
|  [ Ask a question ...................................... ] [Ask]  (o) Use Claude           |  <- question box (section 5)
|  Understood as: ...                                                                        |
+----------------------+---------------------------------------------------------------------+
|  SIDEBAR (section 6) |  [ Work queue (unbilled) ] [ Work queue (replay) ] [ Model performance ]  <- tabs
|                      |                                                                     |
|  1. Filter the lines |   Caption: what you are looking at, scored on ..., filters applied  |
|   Facility           |                                                                     |
|   Payer              |   [ KPI ] [ KPI ] [ KPI ] [ KPI ] [ KPI ]      <- summary tiles      |
|   Rendering provider |                                                                     |
|   Period             |   Where the risk is (bar chart + table)                             |
|                      |                                                                     |
|  2. Break down by    |   Likely denial reasons (bar chart + table)                         |
|   Group by           |                                                                     |
|   Groups to show     |   Review queue: highest risk first (one row per flagged line)       |
|   Order by           |   [Download the review queue (CSV)]                                 |
|   Hide small groups  |                                                                     |
|   Show               |                                                                     |
|   [Reset all]        |                                                                     |
+----------------------+---------------------------------------------------------------------+
```

- **The sidebar** on the left is the same on every tab. If it is hidden, click the small arrow at the top left to open it.
- **Charts:** hover over any bar or point to see the exact numbers.
- **Tables:** click a column header to sort by it, and drag the column edges to make columns wider. Each table has a "Download" button under it.

---

## 4. Key ideas in plain words

**Charge line.** One billed service: a procedure or supply code on a date for a patient. A claim can have several lines. The model scores each line separately.

**Denial risk** (a number from 0 to 1). The model's score for how likely the payer is to deny the line: 0.10 is low and 0.90 is very high. It is a ranking score, not a guarantee. In the test months, about **3 of every 4 lines with a risk of 0.60 or more were really denied**.

**Flagged.** The risk is **0.60 or more**, so the line goes to the review queue.

**Risk band:**

| Band | Risk | What to do |
|---|---|---|
| **High** | 0.80 or more | Fix before billing |
| **Medium** | 0.60 to 0.80 | Check if time allows |
| Low | below 0.60 | Not in the queue; billed as normal |

**The two stages of the model:**

- **Stage 1** gives the risk: *will this line be denied?*
- **Stage 2** gives the reason: *if it is denied, why?* It names 3 likely reasons out of 11, with a percentage each, and the percentages show how sure it is.

**Why only 0.60?** A lower threshold would flag more of the denials, but many of the flags would be false alarms. At 0.60 the queue is small and mostly right. In the test months:

- **5.1%** of lines were flagged;
- **73%** of the flags were real denials;
- about **1 in 5** of all denied lines was caught.

Denials that aren't flagged still go through the normal denial process.

**The 11 denial reasons, and who usually fixes them:**

| Reason | Typical reason codes (CARC) | What it usually means | Who fixes it |
|---|---|---|---|
| Non-covered / benefit limit | 96, 204, 49, 119, 35 | The plan doesn't cover the service, or the benefit is used up | Patient / financial counselling |
| Authorization / referral | 197, 198, 15, 243 | Prior authorization or referral missing or not matching | Prior-auth team |
| Duplicate | 18, B13 | Billed twice, or already paid | Billing |
| Missing information | 16, 226, 252, A1, 125 | Claim data incomplete or invalid | Billing / clinic |
| COB / wrong payer | 22, B11, 109 | Another payer should pay first, or wrong payer | Billing / COB |
| Bundling / inclusive | 97, P14, 234 | Paid as part of another service on the same day | Coders |
| Provider / credentialing | B20, 208, B7 | Provider not eligible or not credentialed with the plan | Credentialing |
| Coding | 4, 11, 236, 5, 6, 167, 50 | Code, modifier or diagnosis doesn't fit | Coders |
| Eligibility / coverage | 27, 31, 26, 177, 200 | Patient not covered on the date of service | Front desk / registration |
| Timely filing | 29 | Sent too late | Billing |
| Other | anything else | Anything that fits none of the above | Billing |

**The CMS NCCI lookup.** NCCI files are public Medicare rules, updated every quarter:

- **PTP edits** list code pairs that are *bundled* when they are billed for the same patient on the same day by the same provider. Some pairs can be billed together if the line has the right modifier, such as 25, 59 or XU.
- **MUE limits** give the most units of a code that Medicare allows per patient per day.

The model already uses these rules when it calculates the risk. It also learned **how strictly each payer applies them**: some payers follow NCCI closely, others hardly at all. So a line that breaks a rule isn't automatically high risk. The "CMS NCCI lookup" column shows the rule in words so you can see the exact fix.

---

## 5. The question box

At the top of the page you can type a question in everyday words instead of setting the sidebar by hand. For example:

- `flagged lines by facility for Kern, as a table`
- `risky lines by rendering provider for Pomona`
- `denial rate by payer, top 10`
- `denials by month for Chaparral`
- `procedure codes with the most denials in the test period`

Click **Ask** or press Enter. The question box **sets the sidebar controls for you**: filters, grouping, number of groups, sort order, and chart or table. It does not create new kinds of charts.

**What you see after asking:**

- **"Understood as: …"** (blue box): how your question was read, and which settings were applied. For example: *Group by Facility · Payer = KERN FAMILY HEALTHCARE · Show table*.
- **"Source: …"**: either *Claude* or *keywords*, which tells you which reader understood the question (see below).
- **"No matching name found for …"** (yellow box): a name in your question didn't match any facility, payer or provider. Check the spelling, or pick the name in the sidebar.
- **"Not shown (this page can't do it yet): …"** (yellow box): part of the question asks for something the page can't show. Examples are a different measure, a side-by-side comparison, or a date range that isn't on the page.

**Names don't have to be exact.** The page matches what you type to the real names: first an exact match, then a name that contains your word, then the closest spelling. So "pomana" finds Pomona.

**The "Use Claude" switch:**

| Setting | What reads your question | When to use it |
|---|---|---|
| **On** (default) | Claude, an AI assistant | Best for free-form questions |
| **Off** | A simple keyword reader on the laptop | When the network or Claude is unavailable. Use plain words such as "by facility", "table", "top 10", "denial rate" |

If Claude can't be reached, the page switches to the keyword reader by itself and says so in the "Source" line.

**Privacy.** Claude receives **only the words you typed** and the list of controls the page has. It never receives patient data, rows or names from the data. All numbers are calculated on the laptop.

---

## 6. The sidebar

The sidebar controls what all three tabs show. Each control applies to a different set of tabs:

| Control | What it does | Tabs it affects |
|---|---|---|
| **Line of business (empty = all)** | **ECM** = facilities with "ECM" or "Street Medicine" in their name (KERN ECM, La ECM, KERN STREET MEDICINE, La Street Medicine); **Non-ECM** = every other facility. Pick one to see only that business | All three |
| **Facility (empty = all)** | Shows only the facilities you pick. Type to search; pick several if needed | All three |
| **Payer (subgrouping) (empty = all)** | Shows only the payers you pick | All three |
| **Rendering provider (empty = all)** | Shows only the providers you pick | All three |
| **Period (history tab only)** | **Validation (Jul 2026 – Aug 2026)**, **Test (Sep 2026 – Nov 2026)**, or both | Tab 3 only |
| **Group the results by** | What the main chart is broken down by: facility, rendering provider, payer, place of service, specialty group, provider group, procedure code type, procedure code, or posting month | All three (see note) |
| **Groups to show in the chart** | How many bars the chart shows, from 5 to 40. Tables always show every group | All three |
| **Order the history chart by** | *Denied lines* (count) or *Denial rate* (share) | Tab 3 only |
| **Hide groups with fewer lines than** | Hides small groups, whose percentages can mislead. The default is 20; set it to 0 to see every group | All three |
| **Show** | *Chart + table*, *Chart*, or *Table* | All three |
| **Reset all** | Clears every filter and setting, and the last question | All three |

**Notes:**

- **Filters combine.** Picking a facility *and* a payer shows lines that match both. An empty filter means "all".
- **The filter list includes names from all tabs.** A name can appear in the list and still have no lines in the tab you're viewing, for example a facility with no unbilled lines today. The tab then says "No … lines match the filters".
- **Grouping in Tab 1.** The work-queue file has no provider group, code type or month columns. If you pick one of those groupings, Tab 1 says so and groups by facility instead. Tabs 2 and 3 use your choice.
- **Active filters are listed** at the end of each tab's caption, after **Filters:**, so you always know what you're looking at.

---

## 7. Tab 1: Work queue (unbilled charges)

**This is the daily working view.** It shows charge lines **posted from 1 December 2026 that are not billed yet**, scored by the model. Nobody knows the payer's answer yet, so this is a real forecast. When a line is billed, it leaves the queue at the next daily refresh.

### 7.1 Caption

The grey text at the top says:

- **when the queue was scored**, for example "scored on 12 Dec 2026";
- **which model** scored it, for example "v4_ncci-train-only", and the months it learned from (Jan 2025 – Jun 2026);
- the 0.60 threshold, and any filters you have set.

If you see a blue box saying **"Showing the earlier December extract"**, the queue comes from an older file, not the daily unbilled extract. Ask the maintainer to run the daily refresh.

### 7.2 Summary tiles

| Tile | Meaning | Example (12 Dec) |
|---|---|---|
| **Lines scored** | Unbilled lines in the queue file, after your filters | 8,321 |
| **Flagged for review** | Lines with a risk of 0.60 or more | 247 |
| **High risk (>= 0.80)** | Flagged lines in the High band | 82 |
| **Charges at risk (flagged lines)** | The charge amount on the flagged lines: the money that may be denied | $52,280 |

There is no payer-answer tile or outcome column on this tab: these lines are not billed, so no payer has answered them yet. (The replay tab has both, because its outcomes are known.)

### 7.3 "Where the risk is: flagged lines by …"

- **Chart:** one bar per group (by default, per facility). The bar length is the **number of flagged lines** and the grey label is the **charges at risk**. The biggest groups are at the top. Hover over a bar for the lines scored, the flagged count, the share flagged and the charges at risk.
- **Table:** every group, not only those in the chart.

| Column | Meaning |
|---|---|
| (group name) | The facility, payer, provider, etc. |
| Lines scored | All unbilled lines of that group |
| Flagged | Lines with a risk of 0.60 or more |
| High risk (>= 0.80) | Flagged lines in the High band |
| Share flagged | Flagged ÷ lines scored. A high share points to a problem in that group's workflow |
| Average risk | The average risk of all the group's lines |
| Charges at risk | The charges on the flagged lines |

Groups with no flagged lines, or with fewer lines than the "Hide groups" setting, are left out.

**How to use it.** Compare **Flagged** with **Share flagged**. A big facility may have many flags simply because it has many lines. A small facility with a high share may have a repeated problem worth fixing at the source.

### 7.4 "Likely denial reasons in the queue (predicted by the reason model)"

The flagged lines are grouped by their **most likely reason** (reason 1).

- **Chart:** bar length is the number of flagged lines; the label is the charges at risk. Hover for **who fixes it**.
- **Table:** Likely reason · Who fixes it · Flagged lines · Share of queue · Charges at risk.

**How to use it.** This tells each team how much of the queue is theirs. For example, "Bundling / inclusive: 22% of the queue" goes to the coders.

### 7.5 "Review queue: highest risk first"

There is one row per flagged line, sorted from the highest risk down. Above the table, a caption says how many of the lines have a CMS NCCI note.

| Column | Meaning |
|---|---|
| **Charge ID** | The line's ID in the billing system. Use it to find the line |
| **Posted** | The date the charge was posted |
| **Denial risk** | The risk from 0 to 1, with a bar |
| **Risk band** | High (≥ 0.80) or Medium (0.60 – 0.80) |
| **Charge $** | The charge amount of the line |
| **Facility** · **Rendering provider** · **Payer** | Where, by whom, and the primary payer |
| **Code** | The procedure or supply code (CPT / HCPCS) |
| **Likely denial reason (top 3)** | The 3 most likely reasons with their percentages, for example `Bundling / inclusive 64% · Coding 15% · Missing information 9%`. A high first percentage means the model is fairly sure; three similar percentages mean it is unsure, so check all three |
| **Who fixes it** | The team for reason 1 (see the table in section 4) |
| **Why it looks risky (model drivers)** | Up to 3 details of the line that raised the risk most. See [section 10](#10-reading-a-flagged-line-worked-examples) |
| **CMS NCCI lookup** | The Medicare coding rule that applies to the line as billed, and what to check. Empty if none applies. See below |

**The CMS NCCI lookup note can say:**

The facts come from the CMS tables (code pairs, modifier indicator, unit limits); the wording is ours, and it describes the line **as billed**.

| Note (codes are examples) | Meaning | What to do |
|---|---|---|
| `Bundling (NCCI): 99214 on the same visit already covers this code, and no modifier can unbundle it. Usually remove this line.` | Medicare pays this code only as part of the other one. No modifier can change that | Usually remove the line; check with the coder |
| `Bundling (NCCI): billed with 96372 on the same visit and no modifier on this line, so it will be treated as part of 96372. Add modifier 25 (separate visit) only if the notes support it; otherwise remove it.` | A modifier could make it payable, but the line has none. For a visit code (99xxx) the note suggests 25; for a procedure, 59 / XU | Separate service in the notes? Add the modifier. If not, remove the line |
| `Bundling (NCCI): billed with 96372 on the same visit; modifier 25 is already on this line, so it can be paid separately. Check the notes show a significant, separate visit beyond the 96372.` | Billed the right way: the modifier named is already on the line. Payers may still check the documentation | Make sure the notes support a separate visit; no change needed if they do |
| `Bundling (NCCI): 99214 on the same visit is bundled into this code. This line is normally paid; the risk is on the 99214 line.` | This is the main code of a bundled pair; the *other* line is the one at risk | Look at the other line |
| `Unit limit (MUE): 3 units of this code that day, over the Medicare limit of 2 per day. This limit is absolute: reduce the units.` | More units than Medicare allows per patient per day; units above it are not paid | Correct the units |
| `Unit limit (MUE): … per day. Check the units; if they are right, it can be paid on appeal with records.` | The same, but the limit can be appealed with medical records | Check the units; keep the documentation ready |
| `Unit limit (MUE): N units on this line, over the Medicare limit of L per line. Check the units.` | The limit applies to each line | Check the units on the line |
| `Unit limit (MUE): Medicare allows 0 units of this code for practitioners (it is not paid separately). Check whether it should be billed.` | Medicare doesn't pay this code separately to practitioners. Example: **A4550** (surgical trays) | Check whether the code should be billed at all, and the payer's own policy |

When a line has more than one note, they are separated by `|`.

**Download the review queue (CSV)** saves the table, with the same columns and every flagged line, to share with the team that fixes the lines. See [section 13](#13-privacy-and-data-handling) first.

---

## 8. Tab 2: Work queue (replay of the test months)

This tab shows **exactly what the work queue would have looked like** on past months whose outcomes are now known. Use it to **learn the queue** and to **see how often the flags are right**.

### 8.1 The idea: "Pretend today is 1 September 2026"

The model learned from Jan 2025 – Jun 2026 and was tuned on Jul – Aug 2026. It has **never seen** the lines in this tab: Sep – Nov 2026, the *test months*. They were scored as if they were new, and their outcomes are **hidden** until you turn on the switch.

### 8.2 The "Reveal what actually happened" switch

| Switch | What changes |
|---|---|
| **Off** (default) | The tab looks like the real work queue: no outcomes |
| **On** | Adds the real outcomes: a 5th tile, extra columns, and "Reality check" notes |

### 8.3 Summary tiles

| Tile | Meaning |
|---|---|
| Incoming lines | Lines of the test months (after your filters) |
| Flagged for review | Lines with a risk of 0.60 or more |
| Share flagged | Flagged ÷ incoming |
| Charges at risk (flagged lines) | The charges on the flagged lines |
| **Flags that were really denied** (switch on) | Of the flagged lines, the share that was really denied (**precision**). About 73% overall |

### 8.4 Charts and tables

They work as in Tab 1: **"Where the risk is"** and **"Likely denial reasons"**. With the switch **on**, they add:

- **"Where the risk is" table:**
  - **Flagged & denied**: flagged lines that were really denied;
  - **Precision**: flagged & denied ÷ flagged;
  - **Denied, not flagged**: denials the model missed in that group.
- **Hover on a "where the risk is" bar:** *Actually denied (all lines)*.
- **"Likely denial reasons":** **Right (denied lines, 1st guess)**, how often reason 1 was the real reason for the flagged lines that were denied.
- **A "Reality check" note under the reasons:** how often the first reason was right, and how often the real reason was in the top 3 (about 86% overall).

### 8.5 Review queue

The columns are the same as in Tab 1, except that there is no CMS NCCI note or outcome column. With the switch **on**, two columns are added:

- **Actually denied?** Yes or No.
- **Actual reason:** the real root cause, from the payer's reason code.

The table shows the **top 500 rows**; the download has all of them. With the switch on, a note under the table says how many flagged lines were denied, and how many other lines were denied **without** being flagged (with their charges). This shows that 0.60 favours being right over catching every denial.

**Good exercise for new reviewers:** with the switch off, go through 20 high-risk lines and decide what you would fix. Then turn the switch on and compare.

---

## 9. Tab 3: Model performance (history)

This tab answers **"how good is the model?"** It uses months the model wasn't trained on, with their real outcomes:

- **Validation:** Jul – Aug 2026, used to tune the model.
- **Test:** Sep – Nov 2026, never used for any choice.

Pick either or both in the sidebar under **Period**.

### 9.1 Summary tiles

| Tile | Meaning |
|---|---|
| Lines | Lines in the chosen period(s) and filters |
| Denied | Lines that were really denied |
| Denial rate | Denied ÷ lines |
| Flagged by the model | Lines with a risk of 0.60 or more |
| **Precision (flags that were denied)** | Of the flagged lines, the share that was denied. *"When it flags, how often is it right?"* |
| **Recall (denials flagged)** | Of the denied lines, the share that was flagged. *"How many of the denials did it catch?"* |

Precision and recall trade off against each other. A lower threshold would raise recall and lower precision. The team chose **0.60** to keep the queue small and trustworthy.

### 9.2 "Denials by …" (your grouping)

- **Chart:** bars show **denied lines** or the **denial rate**, depending on "Order the history chart by". The label shows the other measure. Hover for flagged lines, precision, recall and denied charges.
- **Table:** every group, with Lines · Denied · Denial rate · Flagged · Precision · Recall · Denied charges.

**How to use it.**

- Sort by **Denied lines** to find where most of the denial work is.
- Sort by **Denial rate** to find where denials are most *likely*.
- Raise "Hide groups with fewer lines than" if small groups crowd the rate view.

### 9.3 "Denials by month: actual vs flagged"

There are two lines per posting month:

- **blue:** actually denied;
- **orange:** flagged by the model.

The table under the chart has the same measures for each month.

**Recent months look better than they are.** Denials often arrive 30 to 90 days after billing, so the latest months still miss some of their denials. Judge the model mainly on the older months.

---

## 10. Reading a flagged line: worked examples

*These rows are made up to show how to read them; they aren't real lines.*

**Example 1: a bundling problem**

| Denial risk | Code | Payer | Likely denial reason (top 3) | Why it looks risky | CMS NCCI lookup | Who fixes it |
|---|---|---|---|---|---|---|
| 0.86 (High) | 99214 | Medicare | Bundling / inclusive 64% · Coding 15% · Missing information 9% | NCCI bundling edit: bundled pair, modifier missing; Procedure code: 99214 | Bundling (NCCI): billed with 96372 on the same visit and no modifier on this line, so it will be treated as part of 96372. Add modifier 25 (separate visit) only if the notes support it; otherwise remove it. | Coders |

**How to read it:**

- The office visit (99214) was billed with an injection (96372) for the same patient, date and provider.
- Medicare treats the visit as part of the injection unless modifier 25 shows it was a separate visit, and the line has none.
- The model is fairly sure (64%) the reason would be bundling.

**Action:** a coder checks the notes. If the visit was separate from the injection, they add modifier 25; if not, the visit isn't billed.

If the line already had 25, the note would instead say *"modifier 25 is already on this line, so it can be paid separately. Check the notes show a significant, separate visit beyond the 96372"*: billed the right way, only the documentation needs to back it up.

**Example 2: units over the daily limit**

| Denial risk | Code | Payer | Likely denial reason (top 3) | Why it looks risky | CMS NCCI lookup | Who fixes it |
|---|---|---|---|---|---|---|
| 0.81 (High) | J1885 | Kern Family | Non-covered / benefit limit 71% · Authorization / referral 12% · Coding 6% | Payer: KERN FAMILY HEALTHCARE; Units over the daily limit: yes | Unit limit (MUE): 3 units of this code that day, over the Medicare limit of 2 per day. This limit is absolute: reduce the units. | Patient / financial counselling |

**How to read it:** three drug units were billed where Medicare allows two per day. The payer and the units are what pushed the risk up.

**Action:** check that the units are correct first. If they are, the first reason (non-covered) points to the counselling team.

**Example 3: a medium-risk line with no rule hit**

| Denial risk | Code | Payer | Likely denial reason (top 3) | Why it looks risky | CMS NCCI lookup | Who fixes it |
|---|---|---|---|---|---|---|
| 0.64 (Medium) | 99213 | Blue Shield | Missing information 40% · COB / wrong payer 22% · Eligibility / coverage 14% | Secondary payer: Medi-Cal; Days from service to posting: 41 | (empty) | Billing / clinic |

**How to read it:**

- The line was posted 41 days after the service, and has a secondary payer.
- Three reasons with similar percentages mean the model isn't sure *why*.

**Action:** billing checks the claim data and payer order (COB) before sending it.

**About "Why it looks risky."** This column shows the model's reasoning: the details that raised *this line's* score most compared with an average line. It isn't the payer's reason (that's the "likely reason" column) and it isn't proof of an error. The column can show:

- **Payer**, **Insurance plan** or **Secondary payer**;
- **Procedure code**, **Modifier 1/2** or **Number of modifiers**;
- **Primary diagnosis** or a **Diagnosis group**;
- **Days from service to posting** or **Days left to file**;
- **Charge amount**, **Medicare fee** or **Medi-Cal fee**;
- **Facility**, **Rendering provider**, **Referring provider**, **Place of service** or **Specialty**;
- **Earlier lines for the same service**;
- the NCCI items: **NCCI bundling edit**, **Units over the daily limit** and **Daily unit limit (MUE)**.

---

## 11. A daily routine for reviewers

1. **Open the dashboard** and check the scored date in the Tab 1 caption. If it isn't today's date, ask the maintainer to run the daily refresh, then refresh the page.
2. **Filter to your area** in the sidebar, by facility, payer or provider. You can also ask, for example: `flagged lines for KERN ECM as a table`.
3. **Start with High risk** (≥ 0.80): these lines are at the top of the review queue.
4. **For each line:**
   - read the likely reason and the CMS NCCI note;
   - fix the line, or send it to the team in "Who fixes it".
5. **Look for patterns** in "Where the risk is" and "Likely denial reasons". Many flags with the same code, payer or reason usually mean one fix at the source.

   For example, on 12 Dec, 51 flagged lines were **A4550** surgical trays, which Medicare doesn't pay separately to practitioners. That is one billing-rule question, not 51 separate fixes.
6. **Download** the queue when you need to hand lines to another team.

**New users:** spend some time in **Tab 2** with the reveal switch, to learn what flagged lines look like and how often they are right.

---

## 12. Messages you may see, and what to do

| Message | Meaning | What to do |
|---|---|---|
| "No scored file yet. Run `python extract_data.py unbilled` …" | The queue hasn't been scored yet | Ask the maintainer to run the daily extract and scoring |
| "Showing the earlier December extract …" | The queue comes from an older file, not the daily unbilled extract | Ask for the daily refresh |
| "No December lines match the filters." / "No incoming lines match the filters." / "No lines match the filters." | Your filters exclude every line in this tab | Clear a filter or click **Reset all** |
| "No group has flagged lines with these settings" | No group with flags has enough lines | Lower "Hide groups with fewer lines than", or clear filters |
| "No lines are flagged with these filters." | No line has a risk of 0.60 or more for this selection | That is good news. Clear filters to see the whole queue |
| "'Procedure code type' is not available for the December lines; grouped by facility instead." (or provider group, or month) | The queue file has no such column | Pick another grouping, or use Tab 2 or 3 |
| "No matching name found for …" (after a question) | A name in your question isn't in the data | Check the spelling, or pick it in the sidebar |
| "Not shown (this page can't do it yet): …" | Part of your question is something the page can't show | Rephrase using the sidebar options |
| "Source: keywords · Bedrock unavailable …" | Claude couldn't be reached; the keyword reader was used | No action needed; use simpler wording if needed |
| "Results table not found …" | The model's history files are missing | Tell the maintainer; the model needs to be retrained |
| The page doesn't open at http://localhost:8501 | The dashboard isn't running | The maintainer starts it with `streamlit run app.py` |

---

## 13. Privacy and data handling

- **The tables are patient-level data.** Charge IDs, dates, codes and amounts are about real patients' care. Treat them as PHI.
- **The dashboard runs only on this laptop.** No other computer can open it, and the data files stay on the laptop.
- **CSV downloads contain line-level data.** Share them only with staff who need them for the fix, through approved internal channels, never by personal email or in public tools. Delete old downloads when you're done.
- **Provider names** in the tables are staff, not patients.
- **The question box** sends only your typed words to Claude, never data. Don't type patient names, member IDs or other patient details into it.
- **CMS NCCI files** contain CPT codes (© American Medical Association). They are for internal use only.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **A4550** | HCPCS code for a surgical tray. Medicare's unit limit for practitioners is 0, so it isn't paid separately |
| **Bypass modifier** | A modifier (such as 25, 59, XE, XP, XS, XU, LT, RT) that tells the payer two bundled services were separate |
| **CARC** | Claim Adjustment Reason Code: the payer's code for why a line was denied or adjusted. Stage 2 learns its 11 reasons from these codes |
| **Charges at risk** | The charge amount on the flagged lines |
| **COB** | Coordination of benefits: which payer pays first when a patient has more than one |
| **CPT / HCPCS** | Procedure and supply codes |
| **Denial rate** | Denied lines ÷ all lines |
| **Drivers** | The details of a line that raised its risk score most |
| **Flagged** | A risk of 0.60 or more |
| **MUE** | Medically Unlikely Edit: Medicare's maximum units of a code per patient per day |
| **NCCI** | National Correct Coding Initiative: Medicare's coding rules (PTP and MUE) |
| **Posting date** | When the charge was entered (posted) in the billing system. The model scores the line at this point |
| **Precision** | Of the flagged lines, the share really denied |
| **PTP edit** | Procedure-to-procedure edit: a pair of codes that are bundled on the same day |
| **Recall** | Of the denied lines, the share that was flagged |
| **Risk band** | High (≥ 0.80), Medium (0.60 – 0.80), Low (< 0.60) |
| **Stage 1 / Stage 2** | Stage 1 gives the risk; Stage 2 gives the top 3 likely reasons |
| **Test months** | Sep – Nov 2026: months the model never saw, used to measure it honestly |
| **Threshold** | The risk at which a line is flagged: 0.60 |
| **Unbilled** | Posted but not yet sent to the payer |
| **Validation months** | Jul – Aug 2026: used to tune the model |
| **v4_ncci** | The current model version (trained 12 Dec 2026, with the CMS NCCI inputs) |

---

*Questions about the dashboard or the model: ask the analytics team that maintains it. Technical details are in `README.md` and `project_steps.md`.*
