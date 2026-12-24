"""
Build the Streamlit in Snowflake version of the dashboard from app.py (2026-12-24). app.py itself is not changed.

Run from models/claims_denials/:   python build_snowflake_app.py
Writes artifacts/snowflake_upload/ (git-ignored):
  app/   2 code files  -> add to the Streamlit app in Snowsight
  data/  6 data files  -> upload to the internal stage STAGE
Left out on purpose: the models (the dashboard only shows scored lines) and every contract rule / contract column
(confidential; the test schema is readable by the whole DATA-TEAM role). Claude is off (no external access set up).
Run it again after each scoring run, then upload data/scored_charges_unbilled.csv again.
"""
import json
import os
import shutil

import pandas as pd

STAGE = '@CLONE_KYOGESH__GOLD.CLAIMS_DENIALS_TEST.APP_DATA'
THRESHOLD = 0.60       # Snowflake stays at 0.60 whatever the local scoring_config.json says (user, 2026-12-24)
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'artifacts', 'v4_ncci')
OUT = os.path.join(HERE, 'artifacts', 'snowflake_upload')
APP, DATA = os.path.join(OUT, 'app'), os.path.join(OUT, 'data')
FILES = ['results_table.parquet', 'test_flagged_drivers.csv', 'test_flagged_stage2.csv', 'rebill_what_worked.csv',
         'scoring_config.json', 'scored_charges_unbilled.csv']

LOADER = f'''
# ---- Snowflake: copy the data files from the internal stage to a temp folder (checked again every hour) ----
from snowflake.snowpark.context import get_active_session
import tempfile

STAGE = {STAGE!r}
STAGE_FILES = {FILES!r}


@st.cache_resource(ttl=3600, show_spinner=False)
def fetch_files():
    session = get_active_session()
    folder = os.path.join(tempfile.gettempdir(), 'claims_denials_data')
    os.makedirs(folder, exist_ok=True)
    for name in STAGE_FILES:
        with session.file.get_stream(f'{{STAGE}}/{{name}}') as f:
            new = f.read()
        path = os.path.join(folder, name)
        old = open(path, 'rb').read() if os.path.exists(path) else None
        if new != old:                       # same content: keep the file time, so the page cache stays valid
            with open(path, 'wb') as out:
                out.write(new)
    return folder

'''


def swap(text, old, new):
    assert text.count(old) == 1, f'app.py changed: expected this text exactly once, found {text.count(old)}: {old[:80]}'
    return text.replace(old, new)


def build_app():
    t = open(os.path.join(HERE, 'app.py'), encoding='utf-8').read()
    t = swap(t, "st.set_page_config(page_title='Claims denial model', layout='wide')\n", '')
    t = swap(t, "\nHERE = os.path.dirname(os.path.abspath(__file__))\n",
             "\nst.set_page_config(page_title='Claims denial model', layout='wide')\n" + LOADER + "HERE = fetch_files()\n")
    a, b = t.index('MODEL_TAG = next('), t.index('DEMO_DIR = os.environ')
    t = t[:a] + "MODEL_TAG = MODEL_TAGS[0]\nART = HERE\n" + t[b:]
    t = swap(t, "DEMO_DIR = os.environ.get('DASHBOARD_DATA_DIR')", 'DEMO_DIR = None')
    t = t.replace('results_table.pkl', 'results_table.parquet')
    t = swap(t, 'pd.read_pickle(path)', 'pd.read_parquet(path)')
    # the file time is the download time here, so take the scoring date from the data
    t = swap(t, "pd.Timestamp(mtime(DEC), unit='s')", "pd.Timestamp(dec['scored_at'].iloc[0])")
    t = swap(t, "c_col.toggle('Use Claude', value=True, help='Off = simple keyword parser (works offline)')",
             "c_col.toggle('Use Claude', value=False, disabled=True, help='Not set up in Snowflake: questions use the keyword parser')")
    # 'Mark as worked' needs a table in Snowflake (the files there are temporary): off until it is set up
    t = swap(t, 'WORKED_ON = True\n', 'WORKED_ON = False\n')
    # contract terms out of the text
    a = t.index(" (unless the contract pays it: '")
    b = t.index(' and do not rework the denial.', a)
    t = t[:a] + t[b:]
    for word in ('R-026', 'U-011', 'pays the tray'):
        assert word not in t, word
    compile(t, 'streamlit_app.py', 'exec')
    open(os.path.join(APP, 'streamlit_app.py'), 'w', encoding='utf-8', newline='\n').write(t)
    shutil.copy(os.path.join(HERE, 'query_assistant.py'), APP)


def build_data():
    pd.read_pickle(os.path.join(SRC, 'results_table.pkl')).to_parquet(os.path.join(DATA, 'results_table.parquet'), index=False)
    for f in FILES[1:5]:
        shutil.copy(os.path.join(SRC, f), DATA)
    cfg_file = os.path.join(DATA, 'scoring_config.json')
    cfg = json.load(open(cfg_file))
    cfg['threshold'] = THRESHOLD
    json.dump(cfg, open(cfg_file, 'w'), indent=1)
    q = pd.read_csv(os.path.join(SRC, 'scored_charges_unbilled.csv'), dtype=str, keep_default_na=False)
    q = q.drop(columns=[c for c in q.columns if c.startswith('contract')])
    q.to_csv(os.path.join(DATA, 'scored_charges_unbilled.csv'), index=False)


if __name__ == '__main__':
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(APP), os.makedirs(DATA)
    build_app()
    build_data()
    for d in (APP, DATA):
        for f in sorted(os.listdir(d)):
            print(f'{os.path.relpath(os.path.join(d, f), HERE):70s}{os.path.getsize(os.path.join(d, f)) / 1e6:8.2f} MB')
