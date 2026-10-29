# Column-by-column EDA helpers. Use alongside transform.md:
#   from column_eda import profile, vs_target, vs_features, within_group, plot_column
#   profile(train_df, 'zones'); vs_target(train_df, 'zones'); vs_features(train_df, 'zones'); within_group(train_df, 'zones', 'access_type')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

TARGET = 'price_tier'
pd.set_option('display.width', 200)


# cramers_v(a, b)
#   What:    Measures how strongly two CATEGORICAL columns are associated.
#   Inputs:  a, b - two pandas Series (columns) of the same length.
#   Returns: a number from 0 to 1.
#              0   = no association (knowing one tells you nothing about the other)
#              1   = one column fully determines the other
#   How:     Counts how often each pair of values appears together (a crosstab), runs a
#            chi-square test, and rescales the result to 0-1 so tables of any size compare.
#   Notes:   Missing values are treated as their own category 'MISSING'.
#            Columns with very many values (e.g. IDs) give inflated scores.
def cramers_v(a, b):
    table = pd.crosstab(a.fillna('MISSING'), b.fillna('MISSING'))
    chi2 = chi2_contingency(table, correction=False)[0]
    return np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))


# is_numeric(df, col)
#   What:    Checks whether a column holds numbers (int or float) rather than text.
#   Returns: True for numeric columns, False for text/category columns.
#   Used by: the other helpers, to choose numeric statistics or category statistics.
def is_numeric(df, col):
    return pd.api.types.is_numeric_dtype(df[col])


# ---------------------------------------------------------------- 1. What is in the column?
# profile(df, col, test_df=None)
#   What:    Summarises one column: how complete it is, its range and shape, or its values.
#   Inputs:  df      - the training DataFrame
#            col     - the column name, e.g. 'zones'
#            test_df - optional test DataFrame, to compare missing values and spot test-only values
#   Prints for NUMERIC columns:
#            missing %, number of distinct values,
#            min / Q1 / median / Q3 / 99th percentile / max,
#            mean, standard deviation, skew (above 1 = strongly lopsided),
#            share of zeros, and % of IQR outliers (outside Q1 - 1.5*IQR .. Q3 + 1.5*IQR).
#   Prints for CATEGORY columns:
#            missing %, number of distinct values, the 8 most common values with their share,
#            how many values are rare (< 1% of rows), and values found only in the test set.
#   Use it to decide: impute? cap? log? group rare values? handle unseen values?
def profile(df, col, test_df=None):
    s = df[col]
    print(f'===== {col} ({s.dtype}) =====')
    print(f'missing: {s.isna().mean() * 100:.2f}%  | distinct: {s.nunique():,}'
          + (f'  | test missing: {test_df[col].isna().mean() * 100:.2f}%' if test_df is not None else ''))
    if is_numeric(df, col):
        x = s.dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        outliers = ((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).mean() * 100
        print(f'min {x.min():g} | Q1 {q1:g} | median {x.median():g} | Q3 {q3:g} | p99 {x.quantile(0.99):g} | max {x.max():g}')
        print(f'mean {x.mean():.3f} | std {x.std():.3f} | skew {x.skew():.2f} | zeros {(x == 0).mean() * 100:.1f}% | IQR outliers {outliers:.1f}%')
    else:
        top = s.value_counts(normalize=True, dropna=False).head(8) * 100
        print('top values (% of rows):', top.round(1).to_dict())
        print(f'values under 1% of rows: {(s.value_counts(normalize=True) < 0.01).sum()}')
        if test_df is not None:
            unseen = set(test_df[col].dropna()) - set(s.dropna())
            print(f'test-only values: {len(unseen)} ({test_df[col].isin(unseen).mean() * 100:.2f}% of test rows)')


# ---------------------------------------------------------------- 2. How does it relate to the target?
# vs_target(df, col, bins=10)
#   What:    Shows how one column relates to the target (price_tier).
#   Inputs:  df   - the training DataFrame (must contain price_tier)
#            col  - the column name
#            bins - number of equal-sized groups for numeric columns (10 = deciles)
#   Prints:
#            If the column has missing values: the tier mix (% in tiers 1-4) for missing rows vs
#            present rows. A big difference means missingness itself predicts the tier -> add a flag.
#   NUMERIC: Spearman (any steady up/down trend) and Pearson (straight-line trend) correlation,
#            then a decile table: rows sorted by the column and split into 10 equal-sized groups,
#            with each group's median value and mean tier. The mean-tier column shows the SHAPE
#            (straight, curving, flat, or a jump at one end).
#   CATEGORY: tier mix (%) for each of the 10 most common values (the rest grouped as 'OTHER'),
#            with row counts, and Cramer's V with the target (0 = no link, 1 = perfect link).
def vs_target(df, col, bins=10):
    s, y = df[col], df[TARGET]
    print(f'===== {col} vs {TARGET} =====')
    if s.isna().any():
        mix = pd.crosstab(s.isna(), y, normalize='index').mul(100).round(1)
        print('tier % when missing :', mix.loc[True].tolist())
        print('tier % when present :', mix.loc[False].tolist())
    if is_numeric(df, col):
        print(f'Spearman: {s.corr(y, method="spearman"):.3f} | Pearson: {s.corr(y):.3f}')
        grp = pd.qcut(s.rank(method='first'), bins, labels=False).rename('decile')
        table = pd.DataFrame({'value': s, 'tier': y}).groupby(grp).agg(
            median_value=('value', 'median'), mean_tier=('tier', 'mean'), rows=('tier', 'size'))
        print(table.round(2).to_string())
    else:
        top = s.value_counts().index[:10]
        mix = pd.crosstab(s.where(s.isin(top), 'OTHER'), y, normalize='index').mul(100).round(1)
        mix['rows'] = s.where(s.isin(top), 'OTHER').value_counts()
        print(mix.sort_values('rows', ascending=False).to_string())
        print(f"Cramers V with {TARGET}: {cramers_v(s, y):.3f}")


# ---------------------------------------------------------------- 3. How does it relate to other features?
# vs_features(df, col, top=10, max_categories=200)
#   What:    Finds the other features this column is most related to (redundancy / overlap check).
#   Inputs:  df             - the training DataFrame
#            col            - the column name
#            top            - how many related features to list
#            max_categories - category columns with more distinct values than this are skipped
#                             (they are slow and give inflated scores, e.g. zone, operator_ref)
#   Prints for NUMERIC columns:
#            the numeric features with the strongest Spearman correlation (|rho| >= 0.90 = redundant),
#            and the category columns that explain it most, by correlation ratio eta
#            (0 = the category says nothing about this column, 1 = it fully determines it).
#   Prints for CATEGORY columns:
#            the category columns with the highest Cramer's V (close to 1 = nested / redundant).
#   Use it to decide: is this column a near-copy of another? which one to keep?
def vs_features(df, col, top=10, max_categories=200):
    print(f'===== {col} vs other features =====')
    others_num = [c for c in df.select_dtypes('number').columns if c not in (col, TARGET, 'space_id')]
    others_cat = [c for c in df.select_dtypes('object').columns if c != col and df[c].nunique() <= max_categories]
    if is_numeric(df, col):
        rho = df[others_num].corrwith(df[col], method='spearman').dropna()
        print('most correlated numeric features (Spearman):')
        print(rho.reindex(rho.abs().sort_values(ascending=False).index).head(top).round(3).to_string())
        eta = {}
        for c in others_cat:
            d = df[[c, col]].dropna()
            m = d[col].mean()
            ssb = d.groupby(c)[col].apply(lambda g: len(g) * (g.mean() - m) ** 2).sum()
            eta[c] = np.sqrt(ssb / ((d[col] - m) ** 2).sum())
        print('categories that explain it most (correlation ratio eta):')
        print(pd.Series(eta).sort_values(ascending=False).head(5).round(3).to_string())
    else:
        v = pd.Series({c: cramers_v(df[col], df[c]) for c in others_cat}).sort_values(ascending=False)
        print("most associated categorical features (Cramers V):")
        print(v.head(top).round(3).to_string())


# ---------------------------------------------------------------- 4. Does it behave differently within groups?
# within_group(df, col, group, min_rows=300)
#   What:    Breaks one column down by the values of another (grouping) column, e.g. zones by access_type.
#   Inputs:  df       - the training DataFrame
#            col      - the column to examine
#            group    - the column to group by (e.g. 'metro', 'access_type')
#            min_rows - groups with fewer rows than this are hidden (too small to trust)
#   Prints for NUMERIC columns, one row per group:
#            row count, missing %, median, mean, and the Spearman correlation with the tier
#            INSIDE that group. If this correlation differs a lot between groups, the column's
#            effect depends on the group -> an interaction worth engineering.
#            If missing % differs a lot between groups, the gaps depend on the group (MAR).
#   Prints for CATEGORY columns:
#            for each group, the % of rows taking each of the 8 most common values.
def within_group(df, col, group, min_rows=300):
    print(f'===== {col} within each {group} =====')
    g = df.groupby(group)
    if is_numeric(df, col):
        out = g[col].agg(rows='size', missing_pct=lambda s: s.isna().mean() * 100, median='median', mean='mean')
        out['spearman_with_tier'] = g.apply(lambda d: d[col].corr(d[TARGET], method='spearman'))
    else:
        out = pd.crosstab(df[group], df[col], normalize='index').mul(100)
        out = out[out.sum().sort_values(ascending=False).index[:8]]
        out.insert(0, 'rows', g.size())
    print(out[out['rows'] >= min_rows].round(2).to_string())


# ---------------------------------------------------------------- Optional: one picture of the column
# plot_column(df, col, bins=40, clip_pct=0.99)
#   What:    Draws two charts side by side for a quick visual check.
#   Inputs:  df       - the training DataFrame
#            col      - the column name
#            bins     - number of histogram bars (numeric columns)
#            clip_pct - values above this percentile are clipped in the histogram, so a few
#                       extreme values don't squash the rest into one bar (0.99 = 99th percentile)
#   NUMERIC: left  = histogram (the shape of the distribution)
#            right = mean tier by decile (the shape of the relationship with the target)
#   CATEGORY: left  = counts of the 12 most common values
#            right = mean tier for each of those values
def plot_column(df, col, bins=40, clip_pct=0.99):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    if is_numeric(df, col):
        s = df[col].clip(upper=df[col].quantile(clip_pct))
        axes[0].hist(s.dropna(), bins=bins, color='#2a78d6', edgecolor='white')
        axes[0].set_title(f'{col} distribution (clipped at p{int(clip_pct * 100)})')
        grp = pd.qcut(df[col].rank(method='first'), 10, labels=False)
        t = pd.DataFrame({'x': df[col], 'y': df[TARGET]}).groupby(grp)
        axes[1].plot(t['x'].median(), t['y'].mean(), marker='o', color='#2a78d6')
        axes[1].set_title(f'Mean {TARGET} by decile of {col}')
    else:
        vc = df[col].value_counts().head(12)
        axes[0].barh(vc.index.astype(str)[::-1], vc.values[::-1], color='#2a78d6')
        axes[0].set_title(f'{col}: top values')
        m = df.groupby(col)[TARGET].mean().reindex(vc.index)
        axes[1].barh(m.index.astype(str)[::-1], m.values[::-1], color='#2a78d6')
        axes[1].set_title(f'Mean {TARGET} by {col}')
    plt.tight_layout()
    plt.show()
