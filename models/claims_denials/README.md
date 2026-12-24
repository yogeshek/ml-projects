# Claims denial prediction

Scores each new charge line **when it is posted, before billing**:

- **Stage 1:** the probability that the line will be denied (flagged at 0.60).
- **Stage 2:** the 3 most likely denial reasons (11 classes).

All decisions, results and the current status are in [docs/project_steps.md](docs/project_steps.md). Read its "Now" row first.

## Files

| File | What it does |
|---|---|
| `extract_data.py` + `input_data_*.sql` | Snowflake extracts to `data/` (SSO browser login) |
| `claims_denials.py` | Training record: Steps 0-18, all models (`DENIAL_TAG` selects the run) |
| `denial_pipeline.py` | Data preparation and features, shared by training and scoring |
| `score_new_charges.py` | Daily scoring of new lines with the saved models (about 2 min) |
| `app.py` | Dashboard: `streamlit run app.py`, then open http://localhost:8501 |
| [`presentation/ppt/2 Dashboard User Guide.pptx`](<presentation/ppt/2 Dashboard User Guide.pptx>) | Dashboard user guide for new users: 30 slides with annotated screenshots (made-up demo data). Rebuild: `presentation/user_guide/` |
| [`docs/DASHBOARD_USER_MANUAL.md`](docs/DASHBOARD_USER_MANUAL.md) | User manual for the dashboard: every tab, control, chart and column, for new users |

## Quick start

```bash
# daily: extract all unbilled lines posted from Dec 2026, then score them (dashboard reads the result)
python extract_data.py unbilled
python score_new_charges.py --input data/charges_unbilled.csv    # default model: v4_ncci if trained, else v3_posting

# retrain (about 2.5 h; close Docker / WSL first on a 16 GB laptop)
DENIAL_TAG=v4_ncci MPLBACKEND=Agg python claims_denials.py
```

`data/`, `artifacts/` and all `*.csv` files are git-ignored. They contain patient-level data and must stay local.

## Reference files (CMS)

These are public CMS files, downloaded by hand into `data/reference/` (git-ignored). The CMS sites block automated downloads, so open each page in a browser. If a link has moved, search for the term in brackets.

| File | Used for | Download page | Update |
|---|---|---|---|
| **Medicare NCCI PTP edits, practitioner** (4 files, f1-f4) | `ncci_ptp`, `ncci_is_col1` in run v4_ncci: code pairs that are bundled, and whether a modifier can bypass the edit | https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits ("Medicare NCCI PTP edits practitioner") | Quarterly |
| **Medicare NCCI MUE, practitioner services** | `mue`, `mue_mai`, `units_over_mue`, `day_units_over_mue` in run v4_ncci: maximum units per code per day | https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-medically-unlikely-edits ("Medicare NCCI medically unlikely edits") | Quarterly |
| Medicare Coverage Database, **current articles** (CSV) | Not a model input (tested 2026-12-11, no gain). Possible note in the work queue: Medicare diagnosis not on the covered list | https://www.cms.gov/medicare-coverage-database/downloads/downloads.aspx ("Medicare Coverage Database downloads") | Weekly on the site; refresh before using |
| Medicaid NCCI PTP + MUE, practitioner (Medi-Cal plans follow these) | Not downloaded yet. Planned: Medicaid edits for Medi-Cal payers | https://www.medicaid.gov/medicaid/program-integrity/national-correct-coding-initiative-medicaid/index.html ("Medicaid NCCI edit files") | Quarterly |

**Folder layout the code expects.** `denial_pipeline.ncci_files()` stops with a message if a file is missing.

```
data/reference/
  Medicare_NCCI_PTP_edits/
    ccipra-v330r0-f1_0/ccipra-v330r0-f1.TXT     # one folder per file; the 4 tab-separated .txt files are read
    ccipra-v330r0-f2/ccipra-v330r0-f2.TXT
    ccipra-v330r0-f3/ccipra-v330r0-f3.txt
    ccipra-v330r0-f4/ccipra-v330r0-f4.txt
  practitionerservicesmuetable-effective-<date>.../
    MCR_MUE_PractitionerServices_Eff_<date>.csv   # exactly one MUE csv
  current_article/current_article_csv/*.csv       # Medicare Coverage Database articles
```

**Each quarter:**

1. Download the new PTP and MUE files.
2. Replace the old folders, keeping the same layout: 4 PTP files and 1 MUE csv.
3. Retrain, so that training and scoring use the same edition. The scorer reads whatever is in `data/reference/`, so score only after the retrain.

**Licence:** the NCCI files contain CPT codes © American Medical Association. Use them internally only, and do not commit or share the files.
