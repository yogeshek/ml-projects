import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BASE_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(BASE_DIR, 'figures')
SURFACE, TEXT_PRIMARY, TEXT_SECONDARY = '#fcfcfb', '#0b0b0b', '#52514e'

d = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False).drop(columns='space_id').drop_duplicates()
d['facility_count'] = d['facilities'].str.count(r'FCL-\d+')

# Columns ordered by family so redundant groups appear as blocks along the diagonal
order = ['max_seats', 'workstations', 'zones', 'utility_rooms', 'facility_count',
         'min_term_days', 'min_term_floor', 'min_term_ceiling', 'min_term_avg',
         'max_term_days', 'max_term_floor', 'max_term_ceiling', 'max_term_avg',
         'open_slots_a', 'open_slots_b', 'open_slots_c', 'open_slots_e', 'open_slots_d',
         'review_count', 'review_count_12m', 'review_count_30d', 'review_count_prev_yr', 'reviews_per_month', 'booked_load',
         'score_overall', 'score_accuracy', 'score_value', 'score_condition', 'score_support',
         'operator_portfolio_size', 'operator_metro_units', 'operator_metro_whole', 'operator_metro_private',
         'operator_platform_age_years', 'operator_active_years']
corr = d[order].corr(method='spearman')

# Diverging blue <-> red with a neutral grey midpoint (no hue at zero)
cmap = LinearSegmentedColormap.from_list('div', ['#104281', '#2a78d6', '#9ec5f4', '#f0efec', '#f3b4b3', '#e34948', '#a8292a'])

fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(order)))
ax.set_yticks(range(len(order)))
ax.set_xticklabels(order, rotation=90, fontsize=8, color=TEXT_SECONDARY)
ax.set_yticklabels(order, fontsize=8, color=TEXT_SECONDARY)
for i in range(len(order)):
    for j in range(len(order)):
        v = corr.values[i, j]
        if i != j and abs(v) >= 0.7:
            ax.text(j, i, f'{v:.2f}'.lstrip('0').replace('-0', '-'), ha='center', va='center', fontsize=6,
                    color='#ffffff' if abs(v) >= 0.85 else TEXT_PRIMARY)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
ax.grid(which='minor', color=SURFACE, linewidth=1)
ax.tick_params(which='both', length=0)
cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cbar.set_label('Spearman correlation', color=TEXT_SECONDARY)
cbar.outline.set_visible(False)
ax.set_title('Figure 8. Spearman correlation between numeric features (values shown where |r| ≥ 0.70)',
             loc='left', fontsize=12, fontweight='bold', color=TEXT_PRIMARY, pad=12)
fig.patch.set_facecolor(SURFACE)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig8_correlation_heatmap.png'), dpi=110)
plt.close(fig)
print('Saved figure 8')
