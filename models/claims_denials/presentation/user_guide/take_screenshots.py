"""
Screenshots of the DEMO dashboard (made-up data) for the user guide.

Start the demo first (from models/claims_denials/):
    DASHBOARD_DATA_DIR=artifacts/demo streamlit run app.py --server.port 8502
Then:  python presentation/user_guide/take_screenshots.py      -> presentation/user_guide/shots/*.png
Uses the Edge installed on this laptop (Playwright channel 'msedge').
"""
import os
import sys

from playwright.sync_api import sync_playwright

URL = os.environ.get('DEMO_URL', 'http://localhost:8502')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shots')
W, H = 1600, 5200           # tall window: Streamlit scrolls inside the page, so render everything at once


def wait_idle(page, ms=1500):
    page.wait_for_selector('[data-testid="stApp"]', timeout=60000)
    for _ in range(120):                                   # wait until Streamlit has finished running the script
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(ms)


def panel(page):
    """The visible tab panel."""
    return page.locator('[data-baseweb="tab-panel"]:visible').first


def box_between(page, top_loc, bottom_loc=None, pad=12, bottom=None):
    t = top_loc.bounding_box()
    main = page.locator('[data-testid="stMain"], section.main').first.bounding_box()
    y0 = t['y'] - pad
    if bottom_loc is not None:
        y1 = bottom_loc.bounding_box()['y'] - pad
    else:
        y1 = bottom if bottom is not None else t['y'] + t['height'] + pad
    return {'x': main['x'] + 8, 'y': max(0, y0), 'width': main['width'] - 16, 'height': y1 - y0}


def shot(page, name, clip):
    page.screenshot(path=os.path.join(OUT, name + '.png'), clip=clip)
    print('  ', name, int(clip['width']), 'x', int(clip['height']))


def h3(page, text):
    return panel(page).locator(f'h3:has-text("{text}")').first


def scroll_right(page, grid):
    page.mouse.move(grid['x'] + grid['width'] / 2, grid['y'] + 120)
    page.mouse.wheel(4000, 0)                              # horizontal scroll inside the table
    page.wait_for_timeout(1200)


def tab(page, label):
    page.get_by_role('tab', name=label).click()
    wait_idle(page)


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel='msedge', headless=True)
        page = b.new_page(viewport={'width': W, 'height': H}, device_scale_factor=1.25)
        page.goto(URL)
        wait_idle(page, 3000)

        # 1. whole screen as a user first sees it (normal window size)
        page.set_viewport_size({'width': W, 'height': 950})
        wait_idle(page, 1500)
        page.screenshot(path=os.path.join(OUT, '01_overview.png'))
        print('   01_overview')
        page.set_viewport_size({'width': W, 'height': H})
        wait_idle(page, 1500)

        # 2. sidebar
        sb = page.locator('[data-testid="stSidebar"]').first.bounding_box()
        last = page.locator('[data-testid="stSidebar"] button:has-text("Reset all")').bounding_box()
        shot(page, '02_sidebar', {'x': sb['x'], 'y': sb['y'], 'width': sb['width'], 'height': last['y'] + last['height'] + 24})

        # ---- tab 1: work queue (unbilled)
        tp = panel(page)
        cap = tp.locator('[data-testid="stCaptionContainer"]').first
        shot(page, '10_queue_top', box_between(page, cap, h3(page, 'Where the risk is')))
        shot(page, '11_queue_where', box_between(page, h3(page, 'Where the risk is'), h3(page, 'Likely denial reasons')))
        shot(page, '12_queue_reasons', box_between(page, h3(page, 'Likely denial reasons'), h3(page, 'Review queue')))
        rq = h3(page, 'Review queue')
        grid = tp.locator('[data-testid="stDataFrame"]').last.bounding_box()
        shot(page, '13_queue_table', box_between(page, rq, bottom=grid['y'] + min(grid['height'], 560) + 70))
        scroll_right(page, grid)
        shot(page, '14_queue_table_right', {'x': grid['x'], 'y': grid['y'] - 6, 'width': grid['width'], 'height': min(grid['height'], 470) + 12})

        # ---- tab 2: replay, reveal off then on
        tab(page, 'Work queue (replay of the test months)')
        tp = panel(page)
        cap = tp.locator('[data-testid="stCaptionContainer"]').first
        shot(page, '20_replay_top', box_between(page, cap, h3(page, 'Where the risk is')))
        page.get_by_text('Reveal what actually happened').click()
        wait_idle(page)
        tp = panel(page)
        cap = tp.locator('[data-testid="stCaptionContainer"]').first
        shot(page, '21_replay_reveal_top', box_between(page, cap, h3(page, 'Where the risk is')))
        shot(page, '22_replay_reveal_reasons', box_between(page, h3(page, 'Likely denial reasons'), h3(page, 'Review queue')))
        rq = h3(page, 'Review queue')
        grid = tp.locator('[data-testid="stDataFrame"]').last.bounding_box()
        shot(page, '23_replay_reveal_table', box_between(page, rq, bottom=grid['y'] + min(grid['height'], 520) + 110))
        scroll_right(page, grid)
        shot(page, '24_replay_table_right', {'x': grid['x'], 'y': grid['y'] - 6, 'width': grid['width'], 'height': min(grid['height'], 470) + 12})

        # ---- tab 3: history
        tab(page, 'Model performance (history)')
        tp = panel(page)
        cap = tp.locator('[data-testid="stCaptionContainer"]').first
        shot(page, '30_history_top', box_between(page, cap, h3(page, 'Denials by'), pad=12))
        shot(page, '31_history_group', box_between(page, h3(page, 'Denials by'), h3(page, 'Denials by month')))
        dm = h3(page, 'Denials by month')
        charts = tp.locator('[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"]')
        ch = charts.last.bounding_box()
        shot(page, '32_history_month', box_between(page, dm, bottom=ch['y'] + ch['height'] + 16))

        # ---- question box (keyword reader, so nothing leaves the laptop)
        tab(page, 'Work queue (unbilled charges)')
        page.get_by_text('Use Claude').click()                     # switch off
        wait_idle(page, 800)
        page.get_by_placeholder('e.g. risky lines by rendering provider for Pomona').fill('flagged lines by payer as a table')
        page.get_by_role('button', name='Ask').click()
        wait_idle(page, 2000)
        title = page.locator('h1').first
        info = page.locator('[data-testid="stAlert"]').first
        ib = info.bounding_box()
        shot(page, '40_question', box_between(page, title, bottom=ib['y'] + ib['height'] + 14))
        tp = panel(page)
        shot(page, '41_question_result', box_between(page, h3(page, 'Where the risk is'), h3(page, 'Likely denial reasons')))
        b.close()


if __name__ == '__main__':
    sys.exit(main())
