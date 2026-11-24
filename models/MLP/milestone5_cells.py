# MLP Project - Milestone 5: Model Evaluation and Comparison
# Paste each "# ===== Qn =====" block into its own cell at the END of 24ds3000035-notebook-2026t3_viva.ipynb
# (after Step 14c). It uses the variables already in the notebook: tuned_models, X_train, y_train,
# X_train_enc, X_val, X_val_enc, y_val, preprocessor, best_w. Figures are saved to /kaggle/working/figures.

# ===== Setup =====
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             cohen_kappa_score, log_loss, roc_auc_score, mean_absolute_error,
                             precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, auc, precision_recall_curve, average_precision_score)

FIG_DIR = '/kaggle/working/figures'
os.makedirs(FIG_DIR, exist_ok=True)
TIERS = [1, 2, 3, 4]
TIER_W = np.asarray(best_w)                       # tier-3 weight found in Step 14c, e.g. [1, 1, 1.2, 1]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=120)
    plt.show()


def weighted(proba):
    """Apply the tier-3 weight and renormalise, so the result is still a probability per row."""
    p = proba * TIER_W
    return p / p.sum(axis=1, keepdims=True)


def evaluate(name, proba, pred=None):
    """All metrics from one probability matrix (columns = tiers 1-4); pred = the predicted tiers (default: highest probability)."""
    pred = np.argmax(proba, axis=1) + 1 if pred is None else pred
    return {'model': name,
            'macro_F1': f1_score(y_val, pred, average='macro'),
            'accuracy': accuracy_score(y_val, pred),
            'balanced_accuracy': balanced_accuracy_score(y_val, pred),
            'macro_precision': precision_score(y_val, pred, average='macro', zero_division=0),
            'macro_recall': recall_score(y_val, pred, average='macro'),
            'weighted_F1': f1_score(y_val, pred, average='weighted'),
            'quadratic_kappa': cohen_kappa_score(y_val, pred, weights='quadratic'),
            'MAE_tiers': mean_absolute_error(y_val, pred),
            'log_loss': log_loss(y_val, np.clip(proba, 1e-15, 1), labels=TIERS),
            'ROC_AUC_ovr': roc_auc_score(y_val, proba, multi_class='ovr', average='macro')}


# ===== Q3 =====  Characteristics that decide the metric: class balance and order of the target
tier_share = (y_val.value_counts(normalize=True).sort_index() * 100).round(1)
print('validation tier shares (%):', tier_share.to_dict(),
      '| largest / smallest:', round(tier_share.max() / tier_share.min(), 2))
print('rows in validation:', len(y_val))


# ===== Q4 =====  Overall performance of the selected models (all metrics, same validation rows)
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


# ===== Q5 =====  Comparison with baselines that ignore the features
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


# ===== Q6 =====  Performance per class (tier)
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


# ===== Q7 =====  Visual analysis: ROC / precision-recall curves and prediction confidence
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


# ===== Q8 =====  What-if analysis: change one feature at a time and watch the predicted tier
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


# ===== Q9 =====  Error analysis of the best model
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
