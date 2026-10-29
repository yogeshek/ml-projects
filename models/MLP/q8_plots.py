import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(BASE_DIR, 'figures')

SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
SERIES_1 = '#2a78d6'
SERIES_2 = '#eb6834'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_SECONDARY, 'axes.titlecolor': TEXT_PRIMARY,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
})

# ========== Figure 4: ranked feature importance ==========
imp = pd.read_csv(os.path.join(FIG_DIR, 'q8_importance.csv'), index_col=0).head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(imp.index, imp['drop_in_macro_f1'], color=SERIES_1, edgecolor=SURFACE, linewidth=2, height=0.7)
for i, v in enumerate(imp['drop_in_macro_f1']):
    ax.text(v + 0.002, i, f'{v:.3f}', va='center', color=TEXT_PRIMARY, fontsize=8)
ax.set_xlabel('Drop in validation macro F1 when the feature is shuffled')
ax.grid(axis='y', visible=False)
ax.set_title('Figure 4. Top 15 features by permutation importance', loc='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig4_importance.png'), dpi=110)
plt.close(fig)

# ========== Figure 5: form of the main relationships ==========
d = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False).drop(columns='space_id').drop_duplicates()
y = d['price_tier']

centres = d.groupby('metro')[['geo_lat', 'geo_lon']].transform('median')
dist = np.sqrt((d['geo_lat'] - centres['geo_lat']) ** 2 + (d['geo_lon'] - centres['geo_lon']) ** 2)
dist_q = dist.groupby(d['metro']).transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False)) + 1

panels = [
    ('max_seats (10 = 10 or more)', d['max_seats'].clip(upper=10)),
    ('zones / bedrooms (5 = 5 or more)', d['zones'].clip(upper=5)),
    ('facility_count (amenities)', pd.cut(d['facilities'].str.count(r'FCL-\d+'), [-1, 10, 20, 30, 40, 50, 200],
                                          labels=['0-10', '11-20', '21-30', '31-40', '41-50', '51+'])),
    ('Distance from centre (quintile, 1 = central)', dist_q),
]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, (title, x) in zip(axes, panels):
    g = pd.DataFrame({'x': x, 'y': y}).dropna().groupby('x', observed=True)['y']
    stats = pd.DataFrame({'n': g.size(), 'mean': g.mean()})
    stats = stats[stats['n'] >= 300]
    labels = [str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v) for v in stats.index]
    ax.plot(labels, stats['mean'], color=SERIES_1, linewidth=2, marker='o', markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_title(title, loc='left')
    ax.set_ylim(1, 4)
    ax.set_yticks([1, 2, 3, 4])
axes[0].set_ylabel('Average price tier')
fig.suptitle('Figure 5. Average price tier across the main numeric features',
             x=0.01, ha='left', fontsize=12, fontweight='bold', color=TEXT_PRIMARY)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(FIG_DIR, 'fig5_relationship_form.png'), dpi=110)
plt.close(fig)

# ========== Figure 6: min_term_days x metro interaction ==========
monthly = d['min_term_days'] >= 28
t = d.groupby(['metro', monthly])['price_tier'].mean().unstack()
t.columns = ['shorter', 'monthly']
t = t.sort_values('shorter')
fig, ax = plt.subplots(figsize=(9, 6))
yy = np.arange(len(t))
ax.hlines(yy, t['monthly'], t['shorter'], color=GRID, linewidth=2)
ax.scatter(t['shorter'], yy, color=SERIES_1, s=64, zorder=3, edgecolor=SURFACE, linewidth=2,
           label='Minimum stay under 28 days')
ax.scatter(t['monthly'], yy, color=SERIES_2, s=64, zorder=3, edgecolor=SURFACE, linewidth=2,
           label='Minimum stay 28+ days (monthly)')
ax.set_yticks(yy)
ax.set_yticklabels(t.index)
ax.set_xlabel('Average price tier')
ax.set_xlim(1, 4)
ax.grid(axis='y', visible=False)
ax.legend(loc='lower right', frameon=False)
ax.set_title('Figure 6. Monthly-minimum listings are cheaper within every metro', loc='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig6_min_term_by_metro.png'), dpi=110)
plt.close(fig)

print('Saved figures 4-6 to', FIG_DIR)
