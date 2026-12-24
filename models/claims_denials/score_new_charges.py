"""
Score new charge lines with the saved models: no training (Step 17, 2026-12-10). Takes a few minutes.

    python extract_data.py unbilled                                  # 1. daily extract: posted Dec 2026 onwards, not billed yet
    python score_new_charges.py --input data/charges_unbilled.csv    # 2. score it -> artifacts/<tag>/scored_charges_unbilled.csv

The dashboard's work-queue tab reads that file (refresh the page). One model is used for everything (decision
2026-12-11): the newest run, v4_ncci once trained, else v3_posting. A dated copy goes to
artifacts/<tag>/history/ so earlier scores can be compared with later outcomes.

Options:
    --tag v4_ncci           which saved model folder (artifacts/<tag>/); default: v4_ncci if trained, else v3_posting
                            (v4_ncci = v3 + CMS NCCI inputs, needs the NCCI files in data/reference/)
    --context FILE          earlier lines (default: the training extract of that model), used only for the claim and
                            repeat-service counts; --no-context skips it (faster, slightly different counts)
    --out FILE              where to write (default: artifacts/<tag>/scored_<input name>.csv)
    --check FILE            compare the result with an earlier scored file (e.g. the Step 18 output) line by line

Model files (from claims_denials.py, git-ignored): preprocessor.joblib, final_random_forest.joblib, final_catboost.cbm
(Stage 1); stage2_encoder.joblib, stage2_random_forest.joblib, stage2_catboost.cbm (Stage 2); fill_values.joblib,
scoring_config.json. Only counts are printed: no claim rows go to the screen.
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

import contract_rules
import denial_pipeline as dp

HERE = os.path.dirname(os.path.abspath(__file__))
# =====================================================================================================================
# How this script works (read with the box at the top)
#   1. load_models()  read the saved Stage 1 + Stage 2 models and settings from artifacts/<tag>/ (no training)
#   2. main() reads   the new extract (--input) and, for context, earlier lines (the model's training extract)
#   3. score()        prepare the new lines exactly like training (denial_pipeline.py), then
#                       Stage 1: denial risk p = average of random forest and CatBoost; flag if p >= 0.60
#                       Stage 2: top-3 likely reasons = average of CatBoost and random forest
#                       drivers(): the 3 inputs that raised each flagged line's risk most (SHAP)
#   4. main() writes  artifacts/<tag>/scored_<input>.csv (read by the dashboard) + a dated copy in history/
#   5. check()        optional (--check): compare with an earlier scored file, line by line
# =====================================================================================================================
OUT_COLS = ['CHARGE_ID', 'CLAIM_ID', 'ENCOUNTER_NUMBER', 'SUBMIT_DATE', 'FACILITY_NAME', 'RENDERING_PROVIDER',
            'PRI_PAYER_SUBGROUPING', 'PLACE_OF_SERVICE', 'SPECIALTY_GROUP', 'CPT_BASE_CODE_ONLY', 'CHARGES',
            'p', 'risk_band', 'flag', 'reason_1', 'reason_1_p', 'reason_2', 'reason_2_p', 'reason_3', 'reason_3_p',
            'top_3_drivers', 'ncci_note', 'outcome_known', 'is_denied', 'actual_reason', 'billed', 'model_version', 'scored_at',
            'DATE_OF_SERVICE', 'contract_lob', 'contract_note', 'contract_file_by']   # contract lookup (2026-12-18)
OUT_COLS += ['CAP_FFS']                # capitated (cap) or fee-for-service (ffs), shown in the queue (2026-12-23)
OUT_COLS += ['PERSON_NUMBER', 'SPECIALTY']   # person and charge-line specialty (CLAIMS__CHARGES), shown in the queue (2026-12-23)
OUT_COLS += ['contract_name', 'PROVIDER_GROUP', 'PROVIDER_SUBGROUP']   # which contract applies, and why (2026-12-24)
CONTEXT_DAYS = 120                      # earlier lines kept for the claim / repeat-service counts (as in Step 18)
MODEL_TAGS = ('v4_ncci', 'v3_posting')  # default model: the first one that is trained (one version, decision 2026-12-11)


def path(p):
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def load_models(art):
    # Stage 1: preprocessor + random forest + CatBoost. Stage 2: encoder + random forest + CatBoost.
    # Settings: scoring_config.json (threshold, classes, column lists, anchor) and fill_values.joblib (Step 8 values).
    need = ['scoring_config.json', 'fill_values.joblib', 'preprocessor.joblib', 'final_random_forest.joblib',
            'final_catboost.cbm', 'stage2_encoder.joblib', 'stage2_random_forest.joblib', 'stage2_catboost.cbm']
    missing = [f for f in need if not os.path.exists(os.path.join(art, f))]
    if missing:
        raise SystemExit(f"missing model files in {art}: {missing}. Run claims_denials.py for this tag first.")
    m = {'cfg': json.load(open(os.path.join(art, 'scoring_config.json'))),
         'fill': joblib.load(os.path.join(art, 'fill_values.joblib')),
         'prep': joblib.load(os.path.join(art, 'preprocessor.joblib')),
         'rf': joblib.load(os.path.join(art, 'final_random_forest.joblib')),
         'enc2': joblib.load(os.path.join(art, 'stage2_encoder.joblib')),
         'rf2': joblib.load(os.path.join(art, 'stage2_random_forest.joblib'))}
    m['cat'], m['cat2'] = CatBoostClassifier(), CatBoostClassifier()
    m['cat'].load_model(os.path.join(art, 'final_catboost.cbm'))
    m['cat2'].load_model(os.path.join(art, 'stage2_catboost.cbm'))
    return m


def drivers(cat, rows, cb_cat, cb_num, k=3):
    """Top-k SHAP contributions that raised the risk (CatBoost half), same text format as Step 15b."""
    if rows.empty:
        return pd.Series(dtype=str)
    sv = cat.get_feature_importance(Pool(dp.cb_frame(rows, cb_cat, cb_num), cat_features=cb_cat), type='ShapValues')[:, :-1]
    con = pd.DataFrame(sv, columns=cb_cat + cb_num, index=rows.index)
    return pd.Series(['; '.join(f"{c} = {rows.at[i, c]} (+{v:.2f})" for c, v in con.loc[i][con.loc[i] > 0].nlargest(k).items())
                      for i in rows.index], index=rows.index)


def score(raw, m, context=None):
    # Steps: (a) drop lines already in the training data, (b) Steps 1-2 + 7 on the new lines, (c) add the last
    # 120 days of earlier lines so claim / repeat-service counts see them, (d) Steps 8-9, (e) Stage 1, (f) Stage 2,
    # (g) actual reason for lines already denied, (h) SHAP drivers for flagged lines.
    cfg, fv = m['cfg'], m['fill']
    cb_cat, cb_num, thr, high = cfg['cb_cat'], cfg['cb_num'], cfg['threshold'], cfg['high']
    anchor = cfg.get('anchor', 'billing')          # v3: scored at posting (no billing date / claim ID)
    info = {'lines in the extract': len(raw)}
    if context is not None:
        overlap = raw['CHARGE_ID'].isin(context['CHARGE_ID'])
        info['already in the training data'] = int(overlap.sum())
        raw = raw[~overlap]
    raw_lines = raw[['CHARGE_ID'] + [c for c in ('PERSON_NUMBER', 'SPECIALTY', 'PROVIDER_GROUP', 'PROVIDER_SUBGROUP')
                                     if c in raw]]   # reference columns for the queue
    new, removed = dp.prepare(raw, anchor)
    info.update(removed)
    new_clean = dp.clean(new)
    info['Self Pay'] = len(new) - len(new_clean)
    new_clean = new_clean.assign(split='score')
    parts = [new_clean]
    if context is not None:
        ctx, _ = dp.prepare(context, anchor)
        ctx = dp.clean(ctx)
        ctx = ctx[ctx['SUBMIT_DATE'] >= ctx['SUBMIT_DATE'].max() - pd.Timedelta(days=CONTEXT_DAYS)].assign(split='context')
        parts = [ctx, new_clean]
    # v4: the CMS NCCI inputs too (files in data/reference/, the same lookup as in training)
    both = dp.engineer(dp.handle_missing_and_outliers(pd.concat(parts, ignore_index=True), fv), anchor,
                       ncci=cfg.get('ncci', False), ncci_detail=True)
    sc = both[both['split'] == 'score'].copy()
    info['scored'] = len(sc)

    # Stage 1: denial risk = average of random forest and CatBoost
    sc['p'] = (m['rf'].predict_proba(m['prep'].transform(sc[cfg['x_cols']]))[:, 1]
               + m['cat'].predict_proba(Pool(dp.cb_frame(sc, cb_cat, cb_num), cat_features=cb_cat))[:, 1]) / 2
    sc['flag'] = (sc['p'] >= thr).astype(int)
    sc['risk_band'] = np.select([sc['p'] >= high, sc['p'] >= thr], ['High', 'Medium'], 'Low')
    # Stage 2: top-3 likely reasons = average of CatBoost and random forest
    proba = (m['cat2'].predict_proba(Pool(dp.cb_frame(sc, cb_cat, cb_num), cat_features=cb_cat))
             + m['rf2'].predict_proba(m['enc2'].transform(sc[cb_cat + cb_num]))) / 2
    order = np.argsort(-proba, axis=1)[:, :3]
    for k in range(3):
        sc[f'reason_{k + 1}'] = [cfg['classes'][j] for j in order[:, k]]
        sc[f'reason_{k + 1}_p'] = proba[np.arange(len(sc)), order[:, k]].round(3)
    # actual reason for lines already denied (empty = not denied so far)
    sc['actual_reason'] = [dp.root_cause(msg, rsn, cat) if den == 1 else np.nan for msg, rsn, cat, den in
                           zip(sc['LBL_FIRST_DENIAL_MESSAGE'], sc['LBL_DENIAL_REASON'], sc['LBL_DENIAL_CATEGORY'], sc['is_denied'])]
    # billed already? (the work queue shows unbilled lines only; the unbilled extract has none billed)
    sc['billed'] = pd.to_datetime(sc['CHARGE_ID'].map(new_clean.set_index('CHARGE_ID')['FIRST_BILLED_DATE']),
                                  errors='coerce').notna().astype(int)
    # CMS NCCI lookup in words, for the reviewer (the score already uses it)
    sc['ncci_note'] = sc.apply(dp.ncci_note, axis=1) if cfg.get('ncci', False) else ''
    # payer / IPA contract rules in words + timely filing date (contracts/*_rules.csv; reviewer info, not a model input).
    # Looked up on the raw lines incl. context, so other codes of the same person and day are seen (tray rule).
    lines = pd.concat(parts, ignore_index=True)
    # our group and provider subgroup from the raw extract (clean() drops the subgroup); context lines get no contract
    grp = raw_lines.drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')
    for c in ['PROVIDER_GROUP', 'PROVIDER_SUBGROUP']:
        lines[c] = lines['CHARGE_ID'].map(grp[c]).where(lines['split'] == 'score')
    cc = lines[['CHARGE_ID', 'DATE_OF_SERVICE']].join(contract_rules.contract_columns(lines))
    cc = cc[lines['split'] == 'score'].drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')
    for c in ['DATE_OF_SERVICE', 'contract_name', 'contract_lob', 'contract_note', 'contract_file_by']:
        sc[c] = sc['CHARGE_ID'].map(cc[c])
    # capitated or fee-for-service, as on the charge line (GOLD CAP_FFS); already a model input, copied for the queue
    sc['CAP_FFS'] = sc['CHARGE_ID'].map(new_clean.drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')['CAP_FFS'])
    # person number and specialty from CLAIMS__CHARGES, for the reviewer (not model inputs)
    # taken from the raw extract: clean() drops SPECIALTY (only SPECIALTY_GROUP is a model input)
    ref = raw_lines.drop_duplicates('CHARGE_ID').set_index('CHARGE_ID')
    for c in ['PERSON_NUMBER', 'SPECIALTY', 'PROVIDER_GROUP', 'PROVIDER_SUBGROUP']:
        sc[c] = sc['CHARGE_ID'].map(ref[c]) if c in ref else np.nan
    sc['top_3_drivers'] = ''
    flagged = sc[sc['flag'] == 1]
    sc.loc[flagged.index, 'top_3_drivers'] = drivers(m['cat'], flagged, cb_cat, cb_num)
    for c in ['PERSON_NUMBER', 'ENCOUNTER_NUMBER']:      # whole numbers: write 123, not 123.0
        sc[c] = pd.to_numeric(sc[c], errors='coerce').astype('Int64')
    sc['model_version'] = f"{cfg['run_tag'] or 'original'}-train-only"
    sc['scored_at'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    return sc[OUT_COLS], info


def check(out, ref_file):
    ref = pd.read_csv(ref_file, dtype={'CHARGE_ID': str})
    a = out.assign(CHARGE_ID=out['CHARGE_ID'].astype(str)).set_index('CHARGE_ID')
    b = ref.set_index('CHARGE_ID')
    common = a.index.intersection(b.index)
    print(f"\ncheck vs {os.path.relpath(ref_file, HERE)}: lines {len(a):,} here / {len(b):,} there / {len(common):,} in both")
    if len(common):
        a, b = a.loc[common], b.loc[common]
        print(f"  max risk difference {np.abs(a['p'] - b['p']).max():.6f} | same flag {(a['flag'] == b['flag']).mean():.2%} | "
              f"same 1st reason {(a['reason_1'] == b['reason_1']).mean():.2%} | "
              f"same drivers {(a['top_3_drivers'].fillna('') == b['top_3_drivers'].fillna('')).mean():.2%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--tag', default=next((t for t in MODEL_TAGS if os.path.exists(
        os.path.join(HERE, 'artifacts', t, 'stage2_catboost.cbm'))), MODEL_TAGS[-1]))
    ap.add_argument('--context', default=None)
    ap.add_argument('--no-context', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--check', default=None)
    args = ap.parse_args()

    t0 = time.time()
    art = os.path.join(HERE, 'artifacts', args.tag)
    m = load_models(art)
    raw = pd.read_csv(path(args.input), low_memory=False)
    context = None
    if not args.no_context:
        ctx_file = path(args.context or os.path.join('data', m['cfg']['data']))
        context = pd.read_csv(ctx_file, low_memory=False)
    print(f"models: artifacts/{args.tag} | input {args.input} | context "
          f"{'none' if context is None else os.path.relpath(ctx_file, HERE)} ({time.time() - t0:.0f}s to load)")

    out, info = score(raw, m, context)
    stem = os.path.splitext(os.path.basename(args.input))[0]
    out_file = path(args.out) if args.out else os.path.join(art, f'scored_{stem}.csv')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    out.to_csv(out_file, index=False)
    hist = os.path.join(art, 'history')
    os.makedirs(hist, exist_ok=True)
    out.to_csv(os.path.join(hist, f"scored_{stem}_{pd.Timestamp.now():%Y%m%d_%H%M}.csv"), index=False)

    thr = m['cfg']['threshold']
    fl = out[out['flag'] == 1]
    print(' | '.join(f'{k} {v:,}' for k, v in info.items()))
    print(f"flagged at {thr}: {len(fl):,} ({out['flag'].mean():.1%}) | high: {int((out['risk_band'] == 'High').sum()):,} | "
          f"charges on flagged lines ${fl['CHARGES'].sum():,.0f} | average risk {out['p'].mean():.3f} | "
          f"payer answer so far {out['outcome_known'].mean():.1%}")
    print(f"-> {os.path.relpath(out_file, HERE)} (+ dated copy in {os.path.relpath(hist, HERE)}) | {time.time() - t0:.0f}s")
    if args.check:
        check(out, path(args.check))


if __name__ == '__main__':
    main()
