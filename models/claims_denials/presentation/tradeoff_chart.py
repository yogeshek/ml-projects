"""Precision / recall trade-off vs reviewer workload (v4_ncci, Jul-Nov 2026 history lines).
Writes presentation/precision_recall_tradeoff.png. Aggregates only, no rows leave the laptop.
Run: python presentation/tradeoff_chart.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_pickle(os.path.join(HERE, '..', 'artifacts', 'v4_ncci', 'results_table.pkl'))
CAP = 12_000                       # lines one reviewer can work in the period
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'

order = np.argsort(-d['p'].values)
den = d['is_denied'].values[order]
cum = np.cumsum(den)
n = np.arange(1, len(den) + 1)
D = den.sum()
prec, rec = cum / n * 100, cum / D * 100
p_sorted = d['p'].values[order]


def at(k):
    k = int(k)
    return dict(k=k, t=p_sorted[k - 1], prec=prec[k - 1], rec=rec[k - 1], caught=int(cum[k - 1]))


k1 = int((d['p'] >= 0.60).sum())   # today: threshold 0.60 = 12,221 lines, about one reviewer
pts = [('1 reviewer', at(k1)), ('2 reviewers', at(2 * CAP)), ('3 reviewers', at(3 * CAP))]

def draw(out, deck=False):
    """deck=True: no title / table (the slide has them), sized for the user-guide slide."""
    if deck:
        fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=200)
        fig.subplots_adjust(left=0.06, right=0.80, top=0.86, bottom=0.12)
    else:
        fig, ax = plt.subplots(figsize=(12, 6.6), dpi=160)
        fig.subplots_adjust(left=0.07, right=0.86, top=0.80, bottom=0.30)
    xmax = 60_000
    m = n <= xmax
    ax.plot(n[m], prec[m], color=BLUE, lw=2.2)
    ax.plot(n[m], rec[m], color=ORANGE, lw=2.2)
    ax.text(xmax * 1.01, prec[xmax - 1], f'Precision\n(flags really denied)', color=INK, va='center', fontsize=10)
    ax.text(xmax * 1.01, rec[xmax - 1], f'Recall\n(denials caught)', color=INK, va='center', fontsize=10)

    for i, (lab, q) in enumerate(pts):
        ax.axvline(q['k'], color='#bbbbbb', lw=1, ls=(0, (3, 3)), zorder=0)
        hi = max(q['prec'], q['rec'])
        for y, c in ((q['prec'], BLUE), (q['rec'], ORANGE)):
            ax.scatter([q['k']], [y], s=60, color=c, edgecolor='white', linewidth=2, zorder=5)
            ax.annotate(f'{y:.1f}%', (q['k'], y), xytext=(8, 6) if y == hi else (8, -18), textcoords='offset points',
                        fontsize=10, color=INK, fontweight='bold')
        ax.text(q['k'], 104, f'{lab}{" (today)" if i == 0 else ""}\nthreshold {q["t"]:.2f}', ha='center', va='bottom', fontsize=10, color=INK)

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Lines sent for review, Jul-Nov 2026 (one reviewer works about 12,000)', color=INK2, fontsize=10)
    ax.set_ylabel('%', color=INK2, fontsize=10)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#bbbbbb')
    ax.tick_params(colors=INK2, labelsize=9, length=0)

    if not deck:
        fig.text(0.07, 0.95, 'More reviewers catch more denials, but each extra line is less likely to be denied',
                 fontsize=15, fontweight='bold', color=INK)
        fig.text(0.07, 0.905, f'Risk model v4, {len(d):,} charge lines Jul-Nov 2026, {D:,} denied '
                 f'({D / len(d):.1%}). Lowering the threshold sends more lines to review.', fontsize=10.5, color=INK2)

        cols = ['', 'Threshold', 'Lines\nreviewed', 'Really\ndenied', 'Precision', 'Recall',
                'Extra denials\ncaught', 'Extra lines\nthat were denied']
        rows, prev = [], None
        for lab, q in pts:
            extra = '' if prev is None else f'+{q["caught"] - prev["caught"]:,}'
            marg = '' if prev is None else f'{(q["caught"] - prev["caught"]) / (q["k"] - prev["k"]):.0%}'
            rows.append([lab, f'{q["t"]:.2f}', f'{q["k"]:,}', f'{q["caught"]:,}', f'{q["prec"]:.1f}%',
                         f'{q["rec"]:.1f}%', extra, marg])
            prev = q
        tab = fig.add_axes([0.07, 0.03, 0.79, 0.17]); tab.axis('off')
        t = tab.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
        t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.55)
        for c in range(len(cols)): t[0, c].set_height(t[0, c].get_height() * 1.6)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.get_text().set_color(INK)
            if r == 0:
                cell.get_text().set_color(INK2)
                cell.set_facecolor('#f5f5f5')
    fig.savefig(out, facecolor='white')
    plt.close(fig)
    print('written', out)


draw(os.path.join(HERE, 'precision_recall_tradeoff.png'))
draw(os.path.join(HERE, 'user_guide', 'shots', '51_tradeoff_chart.png'), deck=True)
for lab, q in pts:
    print(lab, q)
