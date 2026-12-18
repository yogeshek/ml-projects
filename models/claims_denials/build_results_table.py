"""
Build the results table used by the demo app (app.py).

Runs claims_denials.py up to the end of Stage 1 (Stage 2 skipped, saved models loaded from artifacts/),
then saves one row per validation / test line with the key columns, the actual outcome and the
model's probability and flag. Output: artifacts/results_table.pkl (git-ignored: line-level data).

Usage (from models/claims_denials/):  python build_results_table.py
"""
import os
import runpy

os.environ['RUN_STAGE2'] = '0'
HERE = os.path.dirname(os.path.abspath(__file__))
g = runpy.run_path(os.path.join(HERE, 'claims_denials.py'), run_name='__main__')

pd = g['pd']
THRESHOLD = g['THRESHOLD']
cols = ['CHARGE_ID', 'SUBMIT_DATE', 'FACILITY_NAME', 'RENDERING_PROVIDER', 'PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE',
        'SPECIALTY_GROUP', 'PROVIDER_GROUP', 'CPT_BASE_CODE_ONLY', 'code_type', 'CHARGES', 'is_denied']
frames = []
for part, probs in [('valid', g['p_valid']), ('test', g['p_test'])]:
    d = g['parts'][part][cols].copy()
    d['split'] = part
    d['p'] = probs
    frames.append(d)
results = pd.concat(frames)
results['flag'] = (results['p'] >= THRESHOLD).astype(int)
results['month'] = results['SUBMIT_DATE'].dt.to_period('M').astype(str)

out = os.path.join(HERE, 'artifacts', 'results_table.pkl')
results.to_pickle(out)
print(f"\nSaved {out}: {len(results):,} lines | threshold {THRESHOLD} | "
      f"denied {int(results['is_denied'].sum()):,} | flagged {int(results['flag'].sum()):,}")
