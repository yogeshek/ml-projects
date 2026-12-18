"""Screenshot of the REAL dashboard's history-tab tiles (aggregate numbers only, no rows) for the
precision / recall trade-off slide, so that slide matches the live dashboard exactly.
Needs the real dashboard running:  streamlit run app.py --server.port 8501
Run:  python presentation/user_guide/real_history_tiles.py  -> shots/50_real_history_tiles.png
"""
import os
from take_screenshots import wait_idle, panel, box_between, h3, tab, shot, W
from playwright.sync_api import sync_playwright

URL = os.environ.get('REAL_URL', 'http://localhost:8501')

with sync_playwright() as p:
    b = p.chromium.launch(channel='msedge', headless=True)
    page = b.new_page(viewport={'width': W, 'height': 2400}, device_scale_factor=1.25)
    page.goto(URL)
    wait_idle(page, 3000)
    tab(page, 'Model performance (history)')
    cap = panel(page).locator('[data-testid="stCaptionContainer"]').first
    shot(page, '50_real_history_tiles', box_between(page, cap, h3(page, 'Denials by'), pad=12))
    b.close()
