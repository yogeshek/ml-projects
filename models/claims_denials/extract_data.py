"""
Run the extract SQL files in Snowflake and stream the results to CSV in data/ (one SSO login for all).

    python extract_data.py              # check + training extract + unbilled work-queue extract
    python extract_data.py unbilled     # DAILY work-queue extract: posted Dec 2026 onwards, not billed yet
    python extract_data.py demo         # DEMO only: posted Dec 2026 onwards, billed or not (same SQL without the billed filter)
    python extract_data.py train        # only the training extract (before a retrain)
    python extract_data.py rebill       # claim versions of denied lines (what was changed when rebilled)

Uses the [default] connection in ~/.snowflake/connections.toml (externalbrowser SSO).
Rows are written in chunks to a .part file and renamed at the end, so a failed run never leaves a half file.
Only counts are printed: no claim rows go to the screen.
"""
import csv
import os
import sys
import time

import snowflake.connector

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = {
    'train': ('input_data_train.sql', 'data/charges_2025jan_2026Nov.csv'),
    'unbilled': ('input_data_unbilled.sql', 'data/charges_unbilled.csv'),     # the daily work queue (2026-12-11)
    'demo': ('input_data_unbilled.sql', 'data/charges_demo.csv'),             # demo: billed lines too (2026-12-24)
    'rebill': ('input_data_rebill_history.sql', 'data/rebill_history.csv'),   # claim versions of denied lines (2026-12-18)
}
CHECK = """
SELECT CHARGE_YEAR, CHARGE_MONTH, COUNT(*) AS N, SUM(IFF(CHARGES > 0, 1, 0)) AS N_ABOVE_0
FROM GOLD.CLAIMS.CLAIMS__CHARGES
WHERE CHARGE_YEAR IN ('2025', '2026')
GROUP BY 1, 2 ORDER BY 1, MIN(CHARGE_PROCESS_DATE)
"""


BILLED_FILTER = '  AND c.FIRST_BILLED_DATE IS NULL'      # line in input_data_unbilled.sql that the demo extract leaves out


def run(cur, sql_file, out_file, keep_billed=False):
    # Run one SQL file and stream its rows to CSV in chunks of 50,000 (to a .part file, renamed when complete).
    sql = open(os.path.join(HERE, sql_file), encoding='utf-8').read().strip().rstrip(';')
    if keep_billed:
        assert sql.count(BILLED_FILTER) == 1, 'billed filter not found in ' + sql_file
        sql = sql.replace(BILLED_FILTER, '  -- demo: billed lines kept')
    out = os.path.join(HERE, out_file)
    t0 = time.time()
    cur.execute(sql)
    cols = [c[0] for c in cur.description]
    n = 0
    with open(out + '.part', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        while True:
            rows = cur.fetchmany(50_000)
            if not rows:
                break
            w.writerows(rows)
            n += len(rows)
            print(f'  {out_file}: {n:,} rows', flush=True)
    os.replace(out + '.part', out)
    print(f'{sql_file} -> {out_file}: {n:,} rows, {len(cols)} columns, {time.time() - t0:.0f}s', flush=True)


def main(which):
    # One Snowflake connection (one SSO login) for all jobs. 'train' also prints the line counts by posted month.
    con = snowflake.connector.connect(connection_name='default')
    try:
        cur = con.cursor()
        if 'train' in which:
            print('Charges by posted month (CHARGE_YEAR / CHARGE_MONTH):')
            for y, m, n, n0 in cur.execute(CHECK).fetchall():
                print(f'  {y} {m}: {n:>9,} lines, {n0:>9,} > $0')
        for key in which:
            run(cur, *JOBS[key], keep_billed=(key == 'demo'))
    finally:
        con.close()


if __name__ == '__main__':
    main(sys.argv[1:] or ['train', 'unbilled'])
