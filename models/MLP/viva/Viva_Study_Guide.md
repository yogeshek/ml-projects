# Viva study guide - 24ds3000035-notebook-2026t3_viva

One section per Part / Step of the notebook, 3-4 points each: **what it does, why, the key numbers, and the question you are most likely to get.**

---

## Imports (cells 0-1)
* One cell with every library: pandas / numpy, matplotlib / seaborn, scipy (chi-square), scikit-learn (split, CV, search, preprocessing, models, metrics), XGBoost, LightGBM, CatBoost.
* The `os.walk('/kaggle/input')` loop lists the input files - shows the data is loaded from the competition folder.
* *Q: why import everything at the top?* So every later cell runs on its own and the notebook reads cleanly.

---

# Part 1 - Problem statement and dataset

### Problem statement
* Each row is a **workspace listing**: operator, location, size, amenities, booking rules, availability, reviews. Predict **`price_tier` 1 (cheapest) - 4 (most expensive)**.
* **4-class classification**: the tiers are ordered, but predicted as classes (the model never outputs 2.5).
* **Metric: macro F1** - F1 of each tier, averaged with equal weight, so every tier counts the same.
* *Q: why macro, not accuracy?* Accuracy lets the biggest tier dominate; macro F1 forces all four tiers to be predicted well.

### Data loading + Step 1. Overview
* Train **279,746 rows x 60 columns**, test **114,538 x 59** (the only difference is `price_tier`).
* **43 numeric, 17 text** columns; text includes dates and the `facilities` list stored as strings.
* **30 columns have missing values** (worst: `borough` 76.7%); **1,116 exact duplicates** (ignoring `space_id`); 4 near-constant columns (`bookable` 99.3%, `operator_id_verified` 98.4%, `operator_metro_shared` 98.2%, `operator_has_avatar` 95.6%).
* *Q: why ignore `space_id` in the duplicate check?* It is unique per row, so with it no two rows could ever be identical.

### Step 2. The target
* Tier shares **23.9 / 29.1 / 21.8 / 25.2%**; largest / smallest = **1.34** -> nearly balanced.
* **No missing targets.**
* Consequence: **no resampling needed**; macro F1 already gives every tier equal weight.
* *Q: when would you resample?* With strong imbalance (e.g. 95/5) - then class weights, threshold tuning or SMOTE on the training folds only.

### Step 3. Validation split
* **Duplicates removed first**, then a **stratified 80/20 split** (`random_state=42`): **222,904 training / 55,726 validation** rows. `train_df_full` (278,630 rows) is kept for the final refit.
* The split comes **before any EDA or fitting** -> nothing is learned from the validation rows (no leakage).
* The commented **group-split cell** is the check for repeated listings (the same listing appears in several snapshots): kept for reference.
* *Q: why stratify?* So both parts keep the same tier mix.

---

# Part 2 - End-to-end analytical reasoning
* A table linking **each finding to the decision it caused**, step by step (target -> EDA -> cleaning -> features -> models -> tuning -> final).
* Plus a **Findings** cell after every step.
* Best examples to quote: *missingness predicts the tier -> missing flags before filling*; *40 redundant pairs -> 29 columns dropped*; *tier 3 weakest -> tier-3 probability weight*.
* *Q: what does "end-to-end reasoning" mean?* Every step is justified by evidence from the step before it, not done by habit.

---

# Part 3 - Exploratory Data Analysis

### Step 4. Univariate EDA (4a-4d)
* **4a** - one summary table for all columns: missing %, distinct, min / median / max, skew, IQR outlier % (numeric) and top value / share (text).
* **4b / 4c** - columns grouped by meaning (Operator, Location, Property, Amenities, Snapshot, Stay rules, Availability, Reviews, Compliance), each with a **Spearman heatmap** and decision notes.
* **4d** - histograms of 8 key columns, each showing a problem that led to a decision: skew -> log1p (`review_count`), impossible values -> cap (`max_term_days` up to 577 million days, capped at 1,125), spike at 30 days -> `monthly_min` flag, spike at 365 -> `fully_available` flag, pile-up at 255 -> `booked_load` dropped.
* *Q: why not plot every column?* The summary table covers all of them; the plots show the shapes that changed preprocessing.

### Step 5. Bivariate EDA (feature vs target)
* **5a Spearman** (rank-based, robust to skew): strongest are size - `max_seats` **0.50**, `zones` 0.45, `workstations` 0.43; `operator_metro_private` **-0.29** (large private-unit operators are cheap).
* **5b Cramer's V** (categorical): `metro_zone`/`zone` 0.40 (inflated by ~1,370 values), `metro` 0.32, `space_class` 0.25, `access_type` 0.21, `compliance_status` 0.18.
* **5c / 5d** - box plots and tier mix: shared zones are ~84% tier 1, managed suites / licensed listings lean tier 4.
* **5e missingness** - no operator profile -> ~48% tier 4 and almost no tier 1; missing `zones` -> ~41% tier 1 -> **missing flags are added before filling**.

### Step 6. Multivariate EDA (features vs each other)
* Spearman heatmap of all numeric columns; **40 pairs with |rho| >= 0.7**.
* Redundant families: stay-rule variants (`min_term_floor` = `min_term_days`, rho 1.00), availability windows (`open_slots_b` vs `c` 0.97), review counts (0.72-0.85), sub-scores vs `score_overall`, `operator_metro_units` vs `operator_portfolio_size` (0.96).
* **Size columns are related (0.73-0.82) but kept** - they describe different things and all predict the tier; only near-copies are dropped.
* *Q: why 0.7?* A common threshold for "strongly related"; each drop was also checked for meaning.

---

# Part 4 - Systematic preprocessing

### Step 7. Data cleaning (`clean()`)
* **29 columns dropped**, each with a written reason: ID-like (`operator_ref`), near-constant, mostly missing (`borough`), redundant (Step 6).
* **Fixed rules** (nothing learned): `max_term_days` capped at **1,125** ("no limit"), `operator_certified` t/f -> 1/0, dates converted, `metro_zone` = metro + zone (10 zone codes appear in two metros).
* Applied identically to train, validation and test -> shapes (222,904, 31) / (55,726, 31) / (114,538, 30).
* *Q: why a function?* The same steps run on every set - reproducible, no copy-pasted code.

### Step 8. Missing values and outliers (`handle_missing_and_outliers()`)
* **Flags first** (`has_reviews`, `operator_missing`, `*_missing`), because filling would hide which rows were empty.
* **Known values:** `reviews_per_month` and `operator_certified` -> 0. **Learned on train:** medians, room counts by **access type** (a whole unit has more rooms than a shared desk).
* **p99 caps learned on train:** zones 5, workstations 8, utility rooms 4.5, max_seats 12 (values up to 50-60 are impossible with max 16 seats).
* *Q: how do you avoid leakage here?* Every median and cap is computed on `train_clean` only, then applied to validation and test.

---

# Part 5 - Feature engineering

### Step 9. Feature engineering (`engineer()`)
* **Dates -> numbers:** `years_since_first_review`, `days_since_last_review` (reference 2024-07-31; **no reviews -> -1**, an impossible value trees can isolate), `snapshot_month`, `snapshot_length_days`.
* **Shifted coordinates -> `dist_from_centre`** (metro centre learned on train) - raw lat/lon are anonymised per metro.
* **Flags and counts:** `monthly_min` (min stay >= 28 days), `fully_available` (free all 30 days), `facility_count` (number of `FCL-` codes).
* Importance (Step 15f): `metro_zone` ranks **6th**, `monthly_min` **11th**, `snapshot_length_days` **17th** of 192 -> engineering added real information.

### Step 10. Encoding and scaling (one ColumnTransformer)
* **log1p** for long tails, **StandardScaler** for numeric columns (needed by Logistic Regression / KNN; trees ignore scale), **passthrough** for flags.
* **One-hot** for few values (metro, access type, compliance, operator class); **rare-grouped one-hot** for `space_class` (types < 1% merged); **TargetEncoder** (cross-fitted) for `metro_zone`; **CountVectorizer multi-hot** for `facilities`.
* **`fit_transform` on train, `transform` on validation and test** -> **192 features**, no missing values, identical columns in all three.
* *Q: why target encoding for `metro_zone`?* ~1,370 values is too many for one-hot; cross-fitting stops a row from seeing its own tier.

---

# Part 6 - Models and tuning

### Step 11. Baselines (default settings)
* Dummy most frequent **0.113**, stratified **0.250** -> the floor.
* KNN **0.651**, Logistic Regression **0.664**, LightGBM 0.695, HGB 0.702, XGBoost 0.711, Random Forest 0.717, **CatBoost 0.719** (best default).
* Tree ensembles beat linear / distance models by 0.03-0.07 -> the tier depends on **non-linear effects and interactions**.
* The `score()` helper fits, predicts and stores macro F1 for every model the same way (XGBoost needs tiers 0-3: `label_shift`).

### Step 12. Hyperparameter tuning
* **RandomizedSearchCV**, **3-fold StratifiedKFold**, scored with **macro F1**, on a **90k sample** (speed), for the 4 best models.
* Best CV: **XGBoost 0.713** (600 trees, depth 8, lr 0.1, 50% columns, 80% rows), HGB 0.708 (127 leaves, min leaf 200, L2 5, lr 0.05), CatBoost 0.706 (depth 8, lr 0.05), RF 0.693 (max_features 0.2, depth 30).
* *Q: why random rather than grid search?* Thousands of combinations; random search finds near-best settings in a fraction of the fits.
* *Q: why is the CV score lower than validation?* Each fold trained on 60k rows, not 223k.

---

# Part 7 - Model comparison

### Step 13. Baseline vs tuned
* Each tuned model **refitted on all training rows** and scored on the **same validation rows** (fair comparison).
* **XGBoost 0.711 -> 0.737 (+0.026)**, HGB 0.702 -> 0.731 (+0.029), RF 0.717 -> 0.723 (+0.007), CatBoost 0.719 -> 0.721 (+0.002).
* Boosting with small defaults gains most; CatBoost's defaults are already near-tuned.

### Step 14a. Advantages and disadvantages
* Table of all 8 models: family, strengths, weaknesses, default and tuned score.
* Key contrasts: **linear** (fast, readable, no interactions) vs **bagging** (strong without tuning, memory-heavy) vs **boosting** (best after tuning, many settings).

### Step 14b. Error analysis
* Per tier F1: **0.833 / 0.710 / 0.592 / 0.813** - **tier 3 weakest** (recall 0.563), tier 2 over-predicted (recall 0.744 > precision 0.679).
* Confusion matrix: almost all errors are **between neighbouring tiers** -> the model has learned the order of prices.

### Step 14c. Tier-3 weight
* Multiply tier-3 probabilities by **1.2** -> macro F1 **0.7371 -> 0.7409**; Kaggle improved by the same +0.004 (**0.70519 -> 0.70919**), so it generalises.
* Trades a little tier-2 precision for tier-3 recall - exactly what macro F1 rewards.
* *Q: is this overfitting the validation set?* Only one weight was tuned, the best value was in the middle of the range, and the Kaggle gain matched.

---

# Part 8 - Best-performing model

### Step 15. Final model on all rows
* `clean` -> **re-learn** medians, caps and centres on all **278,630** rows -> `engineer` -> preprocessor `fit_transform` on all rows, `transform` on test.
* **`clone(xgb_search.best_estimator_)`** = the best tuned settings, fresh copy -> fit with `y_full - 1`.
* More data (train + validation) usually gives a better test score.

### Step 15f. Feature importance
* Gain-based importance of the final XGBoost, top 20, engineered features in orange.
* Engineered ranks: `metro_zone` 6, `monthly_min` 11, `snapshot_length_days` 17, `has_reviews` 28, `operator_missing` 31.
* Low ranks (e.g. `years_since_first_review` 146) -> candidates to drop.

### Step 16. Submission
* `np.argmax(predict_proba * best_w) + 1` -> the tier-3 weight and back to tiers 1-4.
* Columns `ID`, `price_tier`, one row per test listing (114,538).
* **Best Kaggle score: 0.70919.**

---

## Numbers to know by heart
| | |
|---|---|
| Train / test | 279,746 / 114,538 rows |
| Duplicates removed | 1,116 -> 278,630 rows |
| Split | 222,904 train / 55,726 validation |
| Columns dropped | 29 |
| Features after encoding | 192 |
| Best default model | CatBoost 0.719 |
| Final model | tuned XGBoost + tier-3 weight, **0.7409** validation |
| Kaggle | **0.70919** |

## Honest limitation (say it before you are asked)
About 15% of validation rows are repeated listings also present in training (only 1.7% of test rows), so validation is a little optimistic (0.741 vs Kaggle 0.709). A group split by listing changed default scores by at most 0.004 with the same ranking; validation is used to **compare** options, Kaggle as the final measure.

## Before the viva - quick fixes in the notebook
* **Run All once:** cell 7 (Step 1) currently shows `train_df shape: (222904, 60)` because it was re-run after the split; a clean run shows **279,746**.
* **Step 15f Findings** still has "..." - fill in the top features from the chart.
* **Step 8 print:** "earned form train" -> "learned from train".
