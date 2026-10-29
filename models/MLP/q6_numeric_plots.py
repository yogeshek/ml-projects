import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
SERIES = '#2a78d6'
TIER_RAMP = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']  # ordinal blue, validated light->dark

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_SECONDARY, 'axes.titlecolor': TEXT_PRIMARY,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
})

train_df = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False)


def hist(ax, values, title, bins=40, xlabel=None):
    ax.hist(values.dropna(), bins=bins, color=SERIES, edgecolor=SURFACE, linewidth=0.8)
    ax.set_title(title, loc='left')
    ax.set_xlabel(xlabel or '')
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))


# ========== Figure 1: shape of the key numeric columns (raw scale) ==========
fig1_cols = [
    ('max_seats', 'max_seats (capacity)', np.arange(0.5, 17.5, 1)),
    ('zones', 'zones (bedrooms), clipped at 8', np.arange(-0.5, 8.5, 1)),
    ('workstations', 'workstations (beds), clipped at 10', np.arange(0.5, 10.5, 1)),
    ('utility_rooms', 'utility_rooms (baths), clipped at 5', np.arange(0.25, 5.25, 0.5)),
    ('open_slots_c', 'open_slots_c (days free in next 90)', 30),
    ('open_slots_d', 'open_slots_d (days free in next 365)', 30),
    ('booked_load', 'booked_load', 30),
    ('score_overall', 'score_overall, from 7 to 10', np.arange(7, 10.05, 0.1)),
    ('review_count', 'review_count, clipped at 400', 40),
    ('operator_portfolio_size', 'operator_portfolio_size, clipped at 100', 40),
    ('min_term_days', 'min_term_days, clipped at 35', np.arange(0.5, 35.5, 1)),
    ('max_term_days', 'max_term_days, capped at 1,125', 40),
]
clip = {'zones': 8, 'workstations': 10, 'utility_rooms': 5, 'review_count': 400,
        'operator_portfolio_size': 100, 'min_term_days': 35, 'max_term_days': 1125}

fig, axes = plt.subplots(3, 4, figsize=(15, 9))
for ax, (col, title, bins) in zip(axes.flat, fig1_cols):
    s = train_df[col]
    if col in clip:
        s = s.clip(upper=clip[col])
    if col == 'score_overall':
        s = s[s >= 7]
    hist(ax, s, title, bins=bins)
fig.suptitle('Figure 1. Distributions of key numeric columns (train, 279,746 rows)',
             x=0.01, ha='left', fontsize=12, fontweight='bold', color=TEXT_PRIMARY)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(FIG_DIR, 'fig1_distributions.png'), dpi=110)
plt.close(fig)

# ========== Figure 2: raw vs log1p for right-skewed counts ==========
skewed = ['review_count', 'operator_portfolio_size', 'reviews_per_month', 'operator_metro_units']
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for i, col in enumerate(skewed):
    s = train_df[col].dropna()
    hist(axes[0, i], s, f'{col} (raw), skew {s.skew():.1f}', bins=50)
    hist(axes[1, i], np.log1p(s), f'log1p({col}), skew {np.log1p(s).skew():.1f}', bins=50)
fig.suptitle('Figure 2. Right-skewed counts before (top) and after (bottom) a log1p transform',
             x=0.01, ha='left', fontsize=12, fontweight='bold', color=TEXT_PRIMARY)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(FIG_DIR, 'fig2_log_transform.png'), dpi=110)
plt.close(fig)

# ========== Figure 3: size features by price tier ==========
by_tier = [('max_seats', 'max_seats'), ('workstations', 'workstations (likely beds)'),
           ('zones', 'zones (likely bedrooms)'), ('utility_rooms', 'utility_rooms (likely bathrooms)')]
tiers = [1, 2, 3, 4]
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, (col, title) in zip(axes, by_tier):
    means = train_df.groupby('price_tier')[col].mean().reindex(tiers)
    bars = ax.bar([f'Tier {t}' for t in tiers], means, color=TIER_RAMP, edgecolor=SURFACE, linewidth=2, width=0.6)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f'{value:.2f}', ha='center', va='bottom',
                color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylim(0, means.max() * 1.18)
    ax.set_title(title, loc='left')
fig.suptitle('Figure 3. Average size features by price tier',
             x=0.01, ha='left', fontsize=12, fontweight='bold', color=TEXT_PRIMARY)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(FIG_DIR, 'fig3_size_by_tier.png'), dpi=110)
plt.close(fig)

print('Saved figures to', FIG_DIR)
