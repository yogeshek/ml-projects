<style>
table { border-collapse: collapse; }
th, td { border: 1px solid #888; padding: 4px 8px; }
th { background-color: rgba(128, 128, 128, 0.15); }
</style>

# MLP Project Milestone 5: Model Evaluation and Comparison

**Roll number:** 24DS3000035

All results come from the final notebook [24ds3000035-notebook-2026t3_viva.ipynb](24ds3000035-notebook-2026t3_viva.ipynb): stratified 80/20 split of the de-duplicated training data (222,904 training / 55,726 validation rows), the Step 7-10 pipeline (192 features), and the four models tuned in Step 12 (XGBoost, HistGradientBoosting, Random Forest, CatBoost), each refitted on all training rows and scored on the same validation rows. The Milestone 5 code is in [milestone5_cells.py](milestone5_cells.py) (one `# ===== Qn =====` block per question, run at the end of the notebook). The figures and numbers below were produced by [milestone5.py](milestone5.py), which rebuilds the same pipeline and retrains the tuned models with the notebook's best settings; it reproduces the notebook's validation scores within 0.002 (XGBoost 0.7376 vs 0.7371, Random Forest 0.7233 vs 0.7233, HGB 0.7330 vs 0.7313).

---

## Q1. Importance of Model Evaluation and Comparison

**Your answer**

**Purpose.** A model is only useful if it predicts well on **new** data, not on the rows it was trained on. Evaluation measures that, on data the model has not seen (here the 55,726 validation rows, held out before any EDA or fitting), with a metric that matches the goal of the problem.

**Role in the workflow.** Evaluation is used at every decision point, not only at the end:
* **Choosing preprocessing and features** - e.g. the missing-value flags and engineered features were kept because the models used them (feature importance, Step 15f).
* **Choosing and tuning models** - eight model families were compared on the same rows with the same metric (Dummy 0.113 -> CatBoost 0.719 default); hyperparameters were selected by cross-validated macro F1.
* **Checking generalisation** - training vs validation scores reveal over-fitting (a fully grown decision tree scored 1.00 on training but 0.58 on validation in Milestone 4).
* **Deciding what to deploy** - the final model (tuned XGBoost with a tier-3 weight, 0.741) was chosen because it beat every alternative on the same evaluation.

**What comparison adds.** A single score has no meaning on its own: 0.74 macro F1 is only "good" because the dummy baselines reach 0.11-0.25 and a linear model 0.66. Comparing models on **identical data and metrics** shows which approach really helps (tree ensembles > linear, boosting gains most from tuning) and whether an extra complexity (ensembles, stacking) is worth it - here it was not (Q4).

**It also protects against misleading results.** In this project, comparing validation with Kaggle showed that the random split was optimistic (14.8% of validation rows are repeated listings, only 1.7% of test rows) - an insight that only careful evaluation reveals.

---

## Q2. Understanding Prediction Errors and Evaluation Metrics

**Your answer**

**The problem is 4-class classification** (price tier 1-4), so an error is a listing assigned to the **wrong tier**. All errors are summarised in the **confusion matrix** (true tier x predicted tier). For each tier *k*, treated as "tier *k* vs the rest":
* **TP** - predicted *k*, truly *k*; **FP** - predicted *k*, truly another tier (false alarm); **FN** - truly *k*, predicted another tier (missed).
* Because the tiers are **ordered**, errors also differ in **size**: predicting tier 3 for a tier-2 listing (one tier off) is less wrong than predicting tier 4 for a tier-1 listing.

**Metrics built from these counts:**

| Metric | Measures | Strength | Limitation |
|---|---|---|---|
| **Accuracy** | share of rows predicted correctly | simple, intuitive | dominated by large classes; hides a weak class |
| **Precision (per tier)** | TP / (TP + FP): how trustworthy a "tier *k*" prediction is | shows false alarms | ignores missed cases |
| **Recall (per tier)** | TP / (TP + FN): share of real tier-*k* listings found | shows missed cases | ignores false alarms |
| **F1 (per tier)** | harmonic mean of precision and recall | low if either is low | per class only; needs an average |
| **Macro F1** | plain mean of the 4 tier F1 scores | every tier counts equally | does not account for how far off an error is |
| **Weighted F1 / micro F1** | F1 averaged by class size / pooled (= accuracy) | reflect overall correctness | let large tiers dominate |
| **Balanced accuracy** | mean recall over the tiers | robust to class size | ignores precision |
| **Quadratic weighted kappa** | agreement beyond chance, penalising errors by squared tier distance | uses the **order** of tiers | harder to explain; not the competition metric |
| **MAE in tiers** | average number of tiers off | intuitive for ordered classes | treats tiers as equally spaced numbers |
| **Log loss** | how much probability the model gave the true tier | judges **confidence** and calibration | punishes confident mistakes heavily; not about decisions |
| **ROC-AUC (one-vs-rest)** | how well each tier is **ranked** above the others, over all thresholds | threshold-free view of separation | can look good while the actual decisions (F1) are mediocre |

**How their characteristics shape interpretation.** Label-based metrics (accuracy, F1, kappa) judge the **final decisions**; probability-based ones (log loss, ROC-AUC) judge the **scores before** a decision rule is applied. A model can therefore rank well (high AUC) but decide poorly at the default rule - which is why re-weighting tier 3 raised macro F1 without changing the model. Averaging choices matter too: with nearly balanced tiers macro, weighted and micro F1 are close, but with a weak class only **macro** F1 exposes it.

---

## Q3. Selection of Evaluation Metrics

**Your answer**

**Characteristics of the problem** (see the code output):
* **4 classes, nearly balanced:** validation shares about 23.7 / 29.2 / 21.8 / 25.2%, largest / smallest about 1.34 - no class is rare, so accuracy is not grossly misleading, but tier 3 is the hardest class.
* **The competition is scored with macro F1**, so all four tiers must be predicted well, including the weakest.
* **The tiers are ordered** (1 = cheapest, 4 = most expensive), so a one-tier error is less serious than a three-tier error.
* **Models output probabilities**, which matter if predictions are used with a confidence threshold.

**Selected metrics:**
1. **Macro F1 (primary)** - the competition metric; equal weight per tier, so a model cannot score well by ignoring tier 3. All model selection and tuning used it.
2. **Per-tier precision, recall and F1** - shows *where* macro F1 is lost (Q6).
3. **Accuracy and balanced accuracy** - simple overall checks; with balanced tiers they should agree with macro F1, which makes disagreements informative.
4. **Quadratic weighted kappa and MAE in tiers** - respect the order of the tiers: they reward models whose mistakes are only one tier off.
5. **Log loss and ROC-AUC (one-vs-rest)** - judge the probabilities: how well each tier is separated and how trustworthy the confidence is (Q7).

**Why this set is meaningful:** macro F1 measures what the task rewards; the per-class view explains it; the ordinal metrics capture business seriousness of errors (a "cheap" listing predicted "premium" is the costly mistake); the probability metrics show whether the model's confidence can be used for decisions such as manual review of uncertain listings.

**Your code**

```python
tier_share = (y_val.value_counts(normalize=True).sort_index() * 100).round(1)
print('validation tier shares (%):', tier_share.to_dict(),
      '| largest / smallest:', round(tier_share.max() / tier_share.min(), 2))
```

---

## Q4. Overall Predictive Performance

**Your answer**

**Results on the 55,726 validation rows** (models trained on the 222,904 training rows; Figure Q4.1):

| Model | Macro F1 | Accuracy | Balanced acc. | Quadratic kappa | MAE (tiers) | Log loss | ROC-AUC (ovr) |
|---|---|---|---|---|---|---|---|
| **XGBoost + tier-3 weight** | **0.7398** | 0.7402 | **0.7386** | **0.8622** | **0.283** | 0.607 | **0.927** |
| XGBoost (tuned) | 0.7376 | **0.7410** | 0.7365 | 0.8618 | 0.284 | **0.605** | **0.927** |
| HistGradientBoosting (tuned) | 0.7330 | 0.7363 | 0.7318 | 0.8586 | 0.289 | 0.614 | 0.924 |
| Random Forest (tuned) | 0.7233 | 0.7264 | 0.7227 | 0.8488 | 0.304 | 0.673 | 0.918 |
| Logistic Regression | 0.6635 | 0.6701 | 0.6631 | 0.8146 | 0.369 | 0.786 | 0.884 |

(Tuned CatBoost scored macro F1 0.7212 in the notebook; it is not in the table because it was not available in the environment used for these plots.)

**Interpretation per model.**
* **XGBoost** is the best model on every metric: about 74% of listings are placed in the right tier, and on average a prediction is only 0.28 tiers off.
* **HGB** is close behind (-0.005 macro F1): the same boosting idea with leaf-wise trees.
* **Random Forest** trails the boosting models by about 0.015 and has a clearly worse log loss (0.673): its averaged votes give less sharp probabilities.
* **Logistic Regression** is 0.07-0.08 lower on every metric: a linear model cannot represent the thresholds and interactions (size x location x access type) that drive the tier.

**Do the metrics agree?** Yes - the **ranking is identical** for macro F1, accuracy, balanced accuracy, kappa, MAE, log loss and ROC-AUC (XGBoost > HGB > Random Forest > Logistic Regression). Because the tiers are nearly balanced, macro F1, accuracy and balanced accuracy are within 0.004 of each other for every model.

**Important observations.**
* **The tier-3 weight trades a little accuracy for macro F1:** accuracy 0.7410 -> 0.7402 and log loss 0.605 -> 0.607 get slightly worse, while macro F1, balanced accuracy and kappa improve - it moves some borderline tier-2 predictions to tier 3, which helps the weakest tier more than it costs the largest one. Since the task is scored with macro F1, the weighted model is the final choice.
* **Quadratic kappa is high (0.86) while accuracy is 0.74:** most mistakes are only one tier off (confirmed in Q6).
* **ROC-AUC (0.93) is much higher than macro F1:** the model ranks listings well; the remaining errors come from borderline listings between neighbouring tiers.

**Your code**

```python
probas = {name: tuned_models[name].predict_proba(X_val_enc) for name in ['XGBoost', 'HGBoost', 'Random Forest', 'CatBoost']}
probas['Logistic Regression'] = LogisticRegression(max_iter=2000).fit(X_train_enc, y_train).predict_proba(X_val_enc)
probas['XGBoost + tier-3 weight'] = weighted(probas['XGBoost'])

metrics_table = pd.DataFrame([evaluate(n, p) for n, p in probas.items()]).set_index('model')
metrics_table = metrics_table.sort_values('macro_F1', ascending=False).round(4)
display(metrics_table)
print('rank by macro F1   :', metrics_table['macro_F1'].rank(ascending=False).astype(int).to_dict())
print('rank by ROC-AUC    :', metrics_table['ROC_AUC_ovr'].rank(ascending=False).astype(int).to_dict())
print('rank by log loss   :', metrics_table['log_loss'].rank(ascending=True).astype(int).to_dict())

fig, ax = plt.subplots(figsize=(11, 4))
metrics_table[['macro_F1', 'accuracy', 'balanced_accuracy', 'quadratic_kappa']].plot(kind='bar', ax=ax, rot=15)
ax.set_ylim(0.5, 0.9)
ax.set_ylabel('score (validation)')
ax.set_title('Figure Q4.1: validation metrics of the selected models', loc='left', fontweight='bold')
ax.legend(loc='upper right', ncol=4, fontsize=8)
save(fig, 'm5_q4_1_metrics.png')
```

## Q5. Comparison with Baseline Models

**Your answer**

**Three baselines that ignore every feature** (scikit-learn `DummyClassifier`), scored on the same validation rows as the real models (Figure Q5.1):
* **Most frequent:** always predicts tier 2 (the largest tier).
* **Stratified:** random tiers in the training proportions.
* **Uniform:** random tiers with equal probability.

| Model | Macro F1 | Accuracy | Balanced acc. | Quadratic kappa | Log loss | Macro F1 gain vs best baseline |
|---|---|---|---|---|---|---|
| Dummy: most frequent | 0.113 | 0.292 | 0.250 | 0.000 | 24.45 | -0.137 |
| Dummy: stratified | **0.250** | 0.253 | 0.250 | 0.003 | 25.81 | 0 (best baseline) |
| Dummy: uniform | 0.249 | 0.249 | 0.250 | 0.002 | 1.386 | -0.001 |
| Logistic Regression | 0.664 | 0.670 | 0.663 | 0.815 | 0.786 | +0.414 |
| XGBoost (tuned) | 0.738 | 0.741 | 0.737 | 0.862 | 0.605 | +0.488 |
| **XGBoost + tier-3 weight** | **0.740** | 0.740 | **0.739** | **0.862** | 0.607 | **+0.490** |

**Observations:**
* **Accuracy alone would be misleading:** "always tier 2" already reaches 29% accuracy, more than random guessing (25%), yet its macro F1 is only **0.113** because three tiers are never predicted. Macro F1 exposes this immediately.
* **Every learning model is far above every baseline:** the best model adds **+0.49 macro F1** over the best baseline (0.250 -> 0.740) - the features carry strong information about the tier. Even the simple linear model gains +0.41.
* **Kappa makes the gap clearest:** all baselines are at about **0** (no agreement beyond chance), the best model at **0.86**.
* **Log loss shows why confidence matters:** the "most frequent" and "stratified" baselines put probability 1 on a single tier, so every wrong answer is extremely costly (log loss 24-26). The uniform baseline is "honest" (always 25%, log loss 1.39 = ln 4), but still far worse than the model (0.61).
* **The step from linear to boosting (+0.07) is about one fifth of the step from the baselines to the linear model (+0.41)** - most of the information is captured by any model that learns from the features; the extra gain comes from modelling non-linear effects and interactions.

**Your code**

```python
baselines = {'Dummy: most frequent': DummyClassifier(strategy='most_frequent'),
             'Dummy: stratified': DummyClassifier(strategy='stratified', random_state=42),
             'Dummy: uniform': DummyClassifier(strategy='uniform', random_state=42)}
base_rows = []
for n, m in baselines.items():
    m.fit(X_train_enc, y_train)
    base_rows.append(evaluate(n, m.predict_proba(X_val_enc), m.predict(X_val_enc)))   # dummies: score their own predictions
compare = pd.concat([pd.DataFrame(base_rows).set_index('model'),
                     metrics_table.loc[['Logistic Regression', 'XGBoost', 'XGBoost + tier-3 weight']]])
compare = compare[['macro_F1', 'accuracy', 'balanced_accuracy', 'quadratic_kappa', 'log_loss']].round(4)
best_base = compare.loc[list(baselines), 'macro_F1'].max()
compare['macro_F1_gain_vs_best_baseline'] = (compare['macro_F1'] - best_base).round(4)
display(compare)

fig, ax = plt.subplots(figsize=(9, 3.8))
s = compare['macro_F1'].sort_values()
ax.barh(s.index, s.values, color=['#bbbbbb' if 'Dummy' in i else '#2a78d6' for i in s.index])
for i, v in enumerate(s.values):
    ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8)
ax.set_xlabel('validation macro F1')
ax.set_title('Figure Q5.1: baselines (grey) vs developed models (blue)', loc='left', fontweight='bold')
save(fig, 'm5_q5_1_baselines.png')
```

## Q6. Performance Across Classes and Target-value Ranges

**Your answer**

**The models are not equally good on every tier** (Figure Q6.1). F1 per tier:

| Model | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---|---|---|
| **XGBoost + tier-3 weight** | **0.835** | 0.706 | **0.612** | 0.807 |
| XGBoost | 0.835 | 0.710 | 0.593 | 0.813 |
| HistGradientBoosting | 0.830 | 0.705 | 0.587 | 0.809 |
| Random Forest | 0.823 | 0.693 | 0.580 | 0.797 |
| Logistic Regression | 0.771 | 0.636 | 0.484 | 0.763 |

Best model, per tier: precision / recall = **0.83 / 0.84** (tier 1), **0.69 / 0.72** (tier 2), **0.60 / 0.62** (tier 3), **0.85 / 0.77** (tier 4).

**Pattern - the same for every model:**
* **The cheapest and most expensive tiers are easy** (F1 0.81-0.84): a shared desk or a small private zone is clearly tier 1; a large whole unit or managed suite clearly tier 4.
* **The middle tiers are hard, tier 3 most of all** (F1 0.61 at best, 0.48 for Logistic Regression): a middle tier has neighbours on **both** sides, and listings at its edges look like those of tier 2 or tier 4.

**Confusion matrix of the best model** (share of each true tier, Figure Q6.1 right):
* Tier 1: 84% correct, 15% predicted as tier 2.
* Tier 2: 72% correct, 12% -> tier 1, 15% -> tier 3.
* **Tier 3: 62% correct, 22% -> tier 2, 14% -> tier 4** - the most confused tier.
* Tier 4: 77% correct, 18% -> tier 3.
* Of the 14,475 errors, **92.2% are between neighbouring tiers**; only 7.8% are two or more tiers off. The model has learned the **order** of prices; its mistakes are boundary mistakes, not random ones.

**Effect of the tier-3 weight:** tier-3 F1 rises from 0.593 to **0.612**, at a small cost for tier 2 (0.710 -> 0.706) and tier 4 (0.813 -> 0.807) - the improvement goes exactly to the weakest class, which is what macro F1 rewards.

**Your code**

```python
per_class = []
for name in ['XGBoost + tier-3 weight', 'XGBoost', 'HGBoost', 'Random Forest', 'CatBoost', 'Logistic Regression']:
    pred = np.argmax(probas[name], axis=1) + 1
    p, r, f, sup = precision_recall_fscore_support(y_val, pred, labels=TIERS)
    for t, pi, ri, fi, si in zip(TIERS, p, r, f, sup):
        per_class.append({'model': name, 'tier': t, 'precision': pi, 'recall': ri, 'F1': fi, 'support': si})
per_class = pd.DataFrame(per_class)
display(per_class.pivot(index='model', columns='tier', values='F1').round(3))
display(per_class[per_class['model'] == 'XGBoost + tier-3 weight'].set_index('tier').round(3))

best_pred = np.argmax(probas['XGBoost + tier-3 weight'], axis=1) + 1
cm = confusion_matrix(y_val, best_pred, labels=TIERS)
errors = cm.sum() - np.trace(cm)
adjacent = sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1)
print(f'errors: {errors:,} of {cm.sum():,} | between neighbouring tiers: {adjacent / errors:.1%} | 2+ tiers apart: {1 - adjacent / errors:.1%}')

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
per_class.pivot(index='tier', columns='model', values='F1')[
    ['Logistic Regression', 'Random Forest', 'CatBoost', 'HGBoost', 'XGBoost', 'XGBoost + tier-3 weight']].plot(kind='bar', ax=axes[0], rot=0)
axes[0].set_ylim(0.4, 0.9)
axes[0].set_ylabel('F1 per tier')
axes[0].legend(fontsize=7, ncol=2)
axes[0].set_title('F1 per tier and model', loc='left', fontweight='bold')
ConfusionMatrixDisplay(confusion_matrix(y_val, best_pred, labels=TIERS, normalize='true'), display_labels=TIERS).plot(
    ax=axes[1], cmap='Blues', values_format='.2f', colorbar=False)
axes[1].set_title('Confusion matrix of the best model\n(share of each true tier)', loc='left', fontweight='bold')
fig.suptitle('Figure Q6.1: performance across tiers', x=0.01, ha='left', fontweight='bold')
save(fig, 'm5_q6_1_per_class.png')
```

---

## Q7. Visual Analysis of Model Predictions

**Your answer**

**1. How well each tier is separated - ROC and precision-recall curves (Figure Q7.1).** Each tier is scored "one vs the rest":

| Tier | ROC-AUC | Average precision |
|---|---|---|
| 1 | **0.973** | **0.920** |
| 2 | 0.898 | 0.766 |
| 3 | 0.876 | 0.630 |
| 4 | **0.959** | **0.905** |

The curves of tiers 1 and 4 rise steeply to the top-left (ROC) and stay near precision 1.0 up to high recall (PR): the extreme tiers are separated well. Tiers 2 and 3 have flatter curves, and the **tier-3 precision-recall curve drops fastest** - to find more tier-3 listings the model must accept many false alarms from tiers 2 and 4. This confirms visually what Q6 showed in numbers: the limitation is the **overlap of the middle tiers**, not a general weakness.

**2. How trustworthy the confidence is (Figure Q7.2).**

| Highest probability | Rows | Accuracy |
|---|---|---|
| up to 0.5 | 4,905 | about 0.46 |
| 0.5-0.7 | 20,001 | about 0.60 |
| 0.7-0.9 | 17,293 | about 0.80 |
| **above 0.9** | **13,527** | **0.97** |

* **The model is well calibrated:** in every confidence band the accuracy matches the mean confidence (e.g. 0.85 vs 0.85, 0.97 vs 0.97) - the reliability curve lies on the diagonal.
* **Wrong predictions have clearly lower confidence:** median 0.60 vs 0.79 for correct ones (histogram in Figure Q7.2).
* **Practical meaning:** about a quarter of the listings (confidence > 0.9) can be trusted almost completely (97% correct), while the 9% with confidence below 0.5 are wrong more often than right and should be reviewed by a person.

**Your code**

```python
proba_best = probas['XGBoost + tier-3 weight']
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for k, t in enumerate(TIERS):
    y_bin = (y_val.values == t).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, proba_best[:, k])
    axes[0].plot(fpr, tpr, label=f'tier {t} (AUC {auc(fpr, tpr):.3f})')
    prec, rec, _ = precision_recall_curve(y_bin, proba_best[:, k])
    axes[1].plot(rec, prec, label=f'tier {t} (AP {average_precision_score(y_bin, proba_best[:, k]):.3f})')
axes[0].plot([0, 1], [0, 1], '--', color='grey', label='random')
axes[0].set_xlabel('false positive rate')
axes[0].set_ylabel('true positive rate')
axes[0].set_title('ROC curves (one tier vs the rest)', loc='left', fontweight='bold')
axes[1].set_xlabel('recall')
axes[1].set_ylabel('precision')
axes[1].set_title('Precision-recall curves', loc='left', fontweight='bold')
for ax in axes:
    ax.legend(fontsize=8)
fig.suptitle('Figure Q7.1: how well the best model separates each tier', x=0.01, ha='left', fontweight='bold')
save(fig, 'm5_q7_1_roc_pr.png')

confidence = proba_best.max(axis=1)
correct = best_pred == y_val.values
bins = pd.cut(confidence, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
calib = pd.DataFrame({'bin': bins, 'correct': correct, 'conf': confidence}).groupby('bin', observed=True).agg(
    rows=('correct', 'size'), accuracy=('correct', 'mean'), mean_confidence=('conf', 'mean')).round(3)
display(calib)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist([confidence[correct], confidence[~correct]], bins=30, label=['correct', 'wrong'], color=['#2a78d6', '#eb6834'])
axes[0].set_xlabel('highest predicted probability (confidence)')
axes[0].set_ylabel('validation rows')
axes[0].legend()
axes[0].set_title('Confidence of correct vs wrong predictions', loc='left', fontweight='bold')
axes[1].plot(calib['mean_confidence'], calib['accuracy'], marker='o', label='model')
axes[1].plot([0.3, 1], [0.3, 1], '--', color='grey', label='perfect calibration')
axes[1].set_xlabel('mean confidence in bin')
axes[1].set_ylabel('accuracy in bin')
axes[1].legend()
axes[1].set_title('Reliability: is the confidence trustworthy?', loc='left', fontweight='bold')
fig.suptitle('Figure Q7.2: prediction confidence of the best model', x=0.01, ha='left', fontweight='bold')
save(fig, 'm5_q7_2_confidence.png')
```

---

## Q8. What-if Analysis of Model Predictions

**Your answer**

Three validation listings were selected, and one feature at a time was changed while all other features stayed fixed (best model: XGBoost with the tier-3 weight; Figure Q8.1):

| Case | Listing | True | Predicted |
|---|---|---|---|
| **A** | whole unit, MTR-05, 2 seats, 1 zone, 1 workstation, **monthly minimum (32 days)** | 3 | 2 (wrong) |
| **B** | private zone, MTR-12, 2 seats, 1 zone, 1.5 utility rooms, 1-day minimum | 1 | 1 |
| **C** | whole unit, MTR-11, 5 seats, 1 zone, 3 workstations | 4 | 4 |

**Smallest change that flips the prediction:**

| Case | `max_seats` | `zones` | `access_type` |
|---|---|---|---|
| A (tier 2) | 2 -> **8** gives tier 3 (and back to tier 2 above 9) | 1 -> **3** gives tier 3 | any other type -> **tier 1** |
| B (tier 1) | never changes (1-12) | never changes (0-5) | private zone -> **whole unit gives tier 2** |
| C (tier 4) | 5 -> **3** gives tier 3 | never changes | never changes |

**What this reveals:**
* **Access type is the strongest switch:** for listing B no size change moves it out of tier 1, but turning a private zone into a whole unit does. For listing A, every other access type drops it to tier 1.
* **Size acts through thresholds:** listing C stays tier 4 for 4 seats or more and drops to tier 3 at 3 seats - a realistic boundary (median seats: 4 for tier 3, 5 for tier 4 in the EDA).
* **Listing A needs an unrealistic change:** it would need 8 seats or 3 zones to be predicted correctly. The model only sees "a small whole unit" and has no information on what makes this small, monthly-rented unit tier 3 (location quality, interior, demand) - its error is a **missing-information** error, not a near miss.
* **A non-monotonic jump** (tier 3 at 8-9 seats, tier 2 again at 10+) shows that tree models are piecewise and can behave oddly where data is sparse: very few whole units have 10+ seats but only one zone, so the model has nothing to learn from there.

**Your code**

```python
best_model = tuned_models['XGBoost']
pre_tr = clone(preprocessor).fit(X_train, y_train)            # the preprocessor exactly as fitted on the training rows
check = np.abs(pre_tr.transform(X_val.head(200)) - X_val_enc.head(200).values).max()
print('preprocessor check (should be ~0):', round(float(check), 6))


def predict_tier(rows):
    enc = pd.DataFrame(pre_tr.transform(rows), columns=pre_tr.get_feature_names_out(), index=rows.index)
    return np.argmax(best_model.predict_proba(enc) * TIER_W, axis=1) + 1


val_pred = pd.Series(predict_tier(X_val), index=X_val.index)
cases = {
    'A: tier 3 predicted as tier 2': X_val[(y_val == 3) & (val_pred == 2)].index[0],
    'B: tier 1 predicted correctly': X_val[(y_val == 1) & (val_pred == 1)].index[0],
    'C: tier 4 predicted correctly': X_val[(y_val == 4) & (val_pred == 4)].index[0],
}
show_cols = ['access_type', 'metro', 'max_seats', 'zones', 'workstations', 'utility_rooms', 'min_term_days']
display(X_val.loc[list(cases.values()), show_cols].assign(true_tier=y_val.loc[list(cases.values())].values,
                                                          predicted=val_pred.loc[list(cases.values())].values))

what_if = []
for label, idx in cases.items():
    base = X_val.loc[[idx]]
    for col, values in [('max_seats', range(1, 13)), ('zones', [0, 1, 2, 3, 4, 5]),
                        ('access_type', ['shared_zone', 'private_zone', 'whole_unit', 'managed_suite'])]:
        trial = pd.concat([base] * len(values), ignore_index=True)
        trial[col] = list(values)
        for v, p in zip(values, predict_tier(trial)):
            what_if.append({'case': label, 'feature': col, 'value': v, 'original': base[col].iloc[0], 'predicted_tier': p})
what_if = pd.DataFrame(what_if)

# Smallest change of each feature that changes the predicted tier
summary = []
for (label, col), g in what_if.groupby(['case', 'feature']):
    orig_pred = val_pred.loc[cases[label]]
    changed = g[g['predicted_tier'] != orig_pred]
    if col == 'access_type' or changed.empty:
        summary.append({'case': label, 'feature': col, 'original': g['original'].iloc[0],
                        'flips_at': ', '.join(f"{r.value}->{r.predicted_tier}" for r in changed.itertuples()) or 'never'})
    else:
        nearest = changed.iloc[(changed['value'] - g['original'].iloc[0]).abs().argsort()].iloc[0]
        summary.append({'case': label, 'feature': col, 'original': g['original'].iloc[0],
                        'flips_at': f"{nearest['value']} -> tier {nearest['predicted_tier']}"})
display(pd.DataFrame(summary))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, (label, idx) in zip(axes, cases.items()):
    g = what_if[(what_if['case'] == label) & (what_if['feature'] == 'max_seats')]
    ax.step(g['value'], g['predicted_tier'], where='mid', color='#2a78d6')
    ax.axvline(X_val.loc[idx, 'max_seats'], color='#eb6834', linestyle='--', label='actual max_seats')
    ax.set_title(label, loc='left', fontsize=9, fontweight='bold')
    ax.set_xlabel('max_seats (other features fixed)')
    ax.set_yticks(TIERS)
    ax.legend(fontsize=7)
axes[0].set_ylabel('predicted tier')
fig.suptitle('Figure Q8.1: what-if - predicted tier as max_seats changes', x=0.01, ha='left', fontweight='bold')
save(fig, 'm5_q8_1_what_if.png')
```

---

## Q9. Error Analysis

**Your answer**

The best model makes **14,475 errors** on 55,726 validation listings (26%).

**How the errors look:**
* **92.2% are one tier off**, 6.8% two tiers, 1.0% three tiers.
* **They are uncertain:** median confidence 0.60 for wrong predictions vs 0.79 for correct ones.
* **They are not unusual listings:** the medians of the key features are the same for wrong and correct predictions (seats 3, zones 1, workstations 2, minimum term 2 days, distance from centre 0.04), with only slightly smaller operators (portfolio 3 vs 5) and slightly fewer facilities (30 vs 31). The distributions overlap almost completely (Figure Q9.1). The errors are **typical listings that sit on a tier boundary**.

**Where errors are more frequent (error rate):**

| Group | Error rate |
|---|---|
| no operator profile (`operator_missing` = 1) | **29.4%** (vs 26.0%) |
| no reviews (`has_reviews` = 0) | 27.1% (vs 25.7%) |
| room counts missing (`zones_missing` = 1) | 26.1% (vs 25.3%) |
| monthly minimum stay (`monthly_min` = 1) | 22.7% (vs 26.6%) - easier |
| whole unit / private zone / managed suite | 26.4% / 25.2% / 23.9% |
| shared zone | **9.0%** - almost always correctly tier 1 |
| hardest metros: MTR-10, MTR-12, MTR-02 | **31.6%, 31.2%, 29.4%** |

A sample of misclassified listings is dominated by **whole units with 2-4 seats and 1-2 zones**, predicted one tier too low or too high - the most common, most "average" kind of listing.

**Possible reasons:**
1. **Information the data does not contain** - quality, interior, exact location within the zone, demand - decides between neighbouring tiers for otherwise similar listings.
2. **Overlap of the middle tiers** - the same size and location can be tier 2 or tier 3 (Q6, Q7).
3. **Less information for some listings** - missing operator profile or reviews raise the error rate.
4. **Some metros are harder** - their price levels are less tied to size and access type.

**Ways to reduce the errors:**
* **New features** for the boundary cases: size ratios (seats per zone, workstations per zone), interactions of size with metro and access type, operator-level statistics.
* **Metro-specific treatment** - target encoding of metro x access type, or separate models for the hardest metros.
* **Use the order of the tiers:** a regression on the tier with tuned thresholds, or an ordinal loss, so that one-tier errors are reduced first.
* **Decision rule:** tune the weight of every tier (not only tier 3) with cross-validation; send low-confidence predictions (< 0.5) to manual review.
* **Group-aware validation** (by listing) so that tuning favours models that generalise to new listings.

**Your code**

```python
err = X_val.copy()
err['true'], err['pred'] = y_val.values, best_pred
err['correct'] = err['true'] == err['pred']
err['confidence'] = confidence
err['tiers_off'] = (err['true'] - err['pred']).abs()

num_check = ['max_seats', 'zones', 'workstations', 'utility_rooms', 'dist_from_centre', 'review_count',
             'min_term_days', 'facility_count', 'operator_portfolio_size']
display(err.groupby('correct')[num_check].median().T.round(2))                     # medians: wrong vs correct
print('confidence: correct', err.loc[err.correct, 'confidence'].median().round(3),
      '| wrong', err.loc[~err.correct, 'confidence'].median().round(3))
print('tiers off among errors:', err.loc[~err.correct, 'tiers_off'].value_counts(normalize=True).round(3).to_dict())

flag_rates = pd.DataFrame({f: err.groupby(f)['correct'].apply(lambda s: 1 - s.mean())
                           for f in ['zones_missing', 'has_reviews', 'operator_missing', 'monthly_min']}).T.round(3)
display(flag_rates.rename(columns={0: 'error rate if 0', 1: 'error rate if 1'}))
by_access = err.groupby('access_type')['correct'].agg(rows='size', error_rate=lambda s: 1 - s.mean()).round(3)
by_metro = err.groupby('metro')['correct'].agg(rows='size', error_rate=lambda s: 1 - s.mean()).sort_values('error_rate', ascending=False).round(3)
display(by_access)
display(by_metro.head(5))
display(err.loc[~err.correct, show_cols + ['true', 'pred', 'confidence']].sample(8, random_state=42))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, col in zip(axes, ['max_seats', 'zones', 'dist_from_centre']):
    clip = err[col].quantile(0.99)
    ax.hist([err.loc[err.correct, col].clip(upper=clip), err.loc[~err.correct, col].clip(upper=clip)], bins=20,
            density=True, label=['correct', 'wrong'], color=['#2a78d6', '#eb6834'])
    ax.set_title(col, loc='left', fontweight='bold')
    ax.legend(fontsize=8)
fig.suptitle('Figure Q9.1: feature distributions of correct vs wrong predictions (density)', x=0.01, ha='left', fontweight='bold')
save(fig, 'm5_q9_1_errors.png')
```

---

## Q10. Practical Application, Limitations and Risk Mitigation

**Your answer**

**Application: automatic price-tier suggestion for new listings.** When an operator lists a new workspace on the platform, the model can suggest its price tier from the listing details (size, location, access type, licence, amenities, booking rules). This helps operators price new spaces consistently with the market, helps the platform flag listings priced far outside their expected tier (possible errors or overpricing), and supports search filters ("show tier 1-2 spaces") before enough booking history exists.

**Is the performance suitable?** Partly - as **decision support, not an automatic price setter**:
* The model is right on about **74%** of validation listings (macro F1 0.741; Kaggle 0.709 on unseen listings), far above guessing (0.25).
* Most errors are **one tier off** (Q6), so a suggestion is usually close; a confident mistake of two or more tiers is rare.
* **Tier 3 is the weakest** (F1 0.61, against 0.81-0.84 for tiers 1 and 4), so mid-to-upper listings are the most likely to be mis-tiered.

**Risks and mitigation:**

| Risk | Consequence | Mitigation |
|---|---|---|
| Wrong tier suggested, operator follows it | under- or over-pricing, lost income or bookings | show the suggestion **with its confidence**; ask for manual review when confidence is low (Q7) |
| Validation is optimistic (repeated listings) | real accuracy lower than measured (Kaggle 0.709 vs 0.741) | evaluate with a **group split by listing**; monitor accuracy on new listings after launch |
| Data drift (prices, new metros, seasonal effects) | the model slowly becomes outdated | retrain regularly; watch the predicted tier mix and errors over time |
| Bias from location features (`metro_zone` is a top feature) | whole neighbourhoods pushed to a tier regardless of quality | review error rates per metro / zone (Q9); combine with human judgement |
| Unseen categories (new zones, space types) | encoders fall back to averages, less reliable | flag such listings for review; add them at the next retraining |
| Missing information (no reviews, missing room counts) | weaker predictions | keep the missing flags; prompt operators to complete the listing |

**In short:** useful to **suggest** a tier and **flag** unusual prices, provided its confidence is shown, low-confidence cases are reviewed by a person, and its accuracy is monitored on genuinely new listings.

---

## Figures

### Figures for Q1. Importance of Model Evaluation and Comparison
### Figures for Q2. Understanding Prediction Errors and Evaluation Metrics
### Figures for Q3. Selection of Evaluation Metrics
### Figures for Q4. Overall Predictive Performance
**Figure Q4.1: validation metrics of the selected models** - `figures/m5_q4_1_metrics.png`
### Figures for Q5. Comparison with Baseline Models
**Figure Q5.1: baselines vs developed models (macro F1)** - `figures/m5_q5_1_baselines.png`
### Figures for Q6. Performance Across Classes and Target-value Ranges
**Figure Q6.1: F1 per tier and confusion matrix of the best model** - `figures/m5_q6_1_per_class.png`
### Figures for Q7. Visual Analysis of Model Predictions
**Figure Q7.1: ROC and precision-recall curves per tier** - `figures/m5_q7_1_roc_pr.png`
**Figure Q7.2: prediction confidence and reliability** - `figures/m5_q7_2_confidence.png`
### Figures for Q8. What-if Analysis of Model Predictions
**Figure Q8.1: predicted tier as max_seats changes** - `figures/m5_q8_1_what_if.png`
### Figures for Q9. Error Analysis
**Figure Q9.1: feature distributions of correct vs wrong predictions** - `figures/m5_q9_1_errors.png`
### Figures for Q10. Practical Application, Limitations and Risk Mitigation
