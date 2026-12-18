"""
Daily denial-scoring workflow, one slide per option (updated 2026-12-11 for v4: scored at posting, CMS NCCI files):
    option_A_n8n_python.png        (A) n8n schedules, Python scores on an internal server, Snowflake stores results
    option_B_all_in_snowflake.png  (B) everything inside Snowflake (Task, Snowpark, Model Registry, Streamlit in Snowflake)

    python workflow_options.py     # writes the .svg files and converts them to .png with headless Microsoft Edge

The icons are simple line drawings made here, not vendor logos. Replaces denial_scoring_workflows.png (both options on
one page; its script workflow_diagram.py is kept).
"""
import math
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1920, 1080
SCALE = 1.5                                            # PNG = 2880 x 1620
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = "Segoe UI, Calibri, Arial, sans-serif"
INK, MUTED, LINE = "#1F2A30", "#5B6B72", "#C9D4D8"

# colour per kind of component: (main colour, light fill, platform tag)
SNOW = ("#1A9BD7", "#E6F5FC", "Snowflake")
SERVER = ("#3776AB", "#EAF1F8", "Internal server")
N8N = ("#E0466B", "#FDECF0", "n8n")
DASH = ("#E8473F", "#FDEDEC", "")
PEOPLE = ("#2E9E6B", "#E7F6EE", "")
CMS = ("#6B5CC7", "#EFEDFA", "CMS files")
MON = ("#E08A1E", "#FDF3E6", "")


# ===================================================================================================== icons (24 x 24)
def _snowflake_paths():
    p = []
    for k in range(6):
        a = math.radians(90 + 60 * k)
        x2, y2 = 12 + 9.5 * math.cos(a), 12 - 9.5 * math.sin(a)
        p.append(f"M12 12 L{x2:.2f} {y2:.2f}")
        bx, by = 12 + 6 * math.cos(a), 12 - 6 * math.sin(a)          # small V branch
        for s in (-1, 1):
            b = a + s * math.radians(40)
            p.append(f"M{bx:.2f} {by:.2f} L{bx + 3.2 * math.cos(b):.2f} {by - 3.2 * math.sin(b):.2f}")
    return " ".join(p)


ICONS = {
    'clock': '<circle cx="12" cy="12" r="9"/><path d="M12 7 V12 L15.5 14.5"/>',
    'snowflake': f'<path d="{_snowflake_paths()}"/>',
    'database': '<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5 V18.5 A8 3 0 0 0 20 18.5 V5.5"/>'
                '<path d="M4 12 A8 3 0 0 0 20 12"/>',
    'code': '<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 9.5 L6.5 12 L9 14.5 M15 9.5 L17.5 12 L15 14.5 M13 8.5 L11 15.5"/>',
    'nodes': '<circle cx="4.5" cy="12" r="2.4"/><circle cx="12" cy="5.5" r="2.4"/><circle cx="12" cy="18.5" r="2.4"/>'
             '<circle cx="19.5" cy="12" r="2.4"/><path d="M6.4 10.6 L10.1 7 M6.4 13.4 L10.1 17 M13.9 7 L17.6 10.6 M13.9 17 L17.6 13.4"/>',
    'table': '<rect x="3" y="4.5" width="18" height="15" rx="2"/><path d="M3 9.5 H21 M3 14.5 H21 M9.5 9.5 V19.5"/>',
    'filter': '<path d="M3.5 5 H20.5 L14 12.5 V18.5 L10 20.5 V12.5 Z"/>',
    'dashboard': '<rect x="3" y="3.5" width="18" height="13.5" rx="2"/><path d="M7.5 13.5 V10.5 M11.5 13.5 V7.5 M15.5 13.5 V9.5 M9 21 H15 M12 17 V21"/>',
    'people': '<circle cx="9" cy="8" r="3.2"/><path d="M3 19.5 C3 15.8 5.7 13.8 9 13.8 C12.3 13.8 15 15.8 15 19.5"/>'
              '<circle cx="17" cy="9" r="2.5"/><path d="M16.2 13.4 C19 13.4 21 15.2 21 18"/>',
    'chat': '<path d="M4 4.5 H20 V15.5 H10.5 L5.5 19.5 V15.5 H4 Z"/><path d="M8 9 H16 M8 12 H13"/>',
    'mail': '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3.5 6.5 L12 13 L20.5 6.5"/>',
    'files': '<rect x="7" y="2.5" width="13" height="16" rx="1.5"/><path d="M4 6 V21.5 H16.5 M10 7.5 H17 M10 10.5 H17 M10 13.5 H14.5"/>',
    'tree': '<circle cx="12" cy="4.5" r="2.2"/><circle cx="6" cy="12" r="2.2"/><circle cx="18" cy="12" r="2.2"/>'
            '<circle cx="3.8" cy="19.5" r="1.8"/><circle cx="8.6" cy="19.5" r="1.8"/><circle cx="15.4" cy="19.5" r="1.8"/>'
            '<circle cx="20.2" cy="19.5" r="1.8"/><path d="M10.6 6.2 L7.3 10.3 M13.4 6.2 L16.7 10.3 M5.2 14 L4.3 17.8 '
            'M6.9 14 L8 17.8 M17.1 14 L16 17.8 M18.8 14 L19.7 17.8"/>',
    'refresh': '<path d="M19.5 10 A8 8 0 0 0 5.2 7.5 M4 3.5 V8 H8.5 M4.5 14 A8 8 0 0 0 18.8 16.5 M20 20.5 V16 H15.5"/>',
    'chart': '<path d="M3.5 3.5 V20.5 H20.5 M7 15.5 L11 10.5 L14 13.5 L20 6.5"/>',
    'shield': '<path d="M12 2.8 L19.5 6 V11.2 C19.5 16 16.2 19.6 12 21.2 C7.8 19.6 4.5 16 4.5 11.2 V6 Z"/>'
              '<rect x="9.3" y="11" width="5.4" height="4.4" rx="1"/><path d="M10.4 11 V9.6 A1.6 1.6 0 0 1 13.6 9.6 V11"/>',
    'bolt': '<path d="M13 2.5 L4.5 13.5 H11 L10 21.5 L19.5 9.5 H13 Z"/>',
    'box': '<path d="M12 2.8 L20.5 7.2 V16.8 L12 21.2 L3.5 16.8 V7.2 Z M3.5 7.2 L12 11.6 L20.5 7.2 M12 11.6 V21.2"/>',
    'pen': '<path d="M4 20 L5 15.5 L15.5 5 L19 8.5 L8.5 19 Z M13.5 7 L17 10.5"/>',
}


class Slide:
    def __init__(self):
        self.o = []

    def add(self, s):
        self.o.append(s)

    @staticmethod
    def esc(t):
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def text(self, x, y, t, size=15, weight="normal", color=INK, anchor="start", style="normal"):
        self.add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                 f'font-style="{style}" fill="{color}" text-anchor="{anchor}">{self.esc(t)}</text>')

    def icon(self, name, cx, cy, size, color, width=1.8):
        s = size / 24
        self.add(f'<g transform="translate({cx - size / 2:.1f},{cy - size / 2:.1f}) scale({s:.4f})" fill="none" '
                 f'stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</g>')

    def badge(self, name, cx, cy, kind, r=26):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{kind[1]}" stroke="{kind[0]}" stroke-width="1.5"/>')
        self.icon(name, cx, cy, r * 1.15, kind[0])

    def card(self, x, y, w, h, kind, icon, title, lines=(), tag=None, small=False):
        """White card with a coloured top bar, an icon badge, a platform tag and a few short lines."""
        main, light, label = kind
        tag = label if tag is None else tag
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#FFFFFF" stroke="{LINE}" '
                 f'stroke-width="1.2" filter="url(#shadow)"/>')
        self.add(f'<path d="M{x} {y + 14} A14 14 0 0 1 {x + 14} {y} H{x + w - 14} A14 14 0 0 1 {x + w} {y + 14} V{y + 6} '
                 f'H{x} Z" fill="{main}"/>')
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="6" rx="3" fill="{main}"/>')
        if small:                                       # one row: icon left, title + one line
            self.badge(icon, x + 34, y + h / 2 + 3, kind, r=20)
            self.text(x + 64, y + h / 2 - 2, title, 17, "bold")
            for i, ln in enumerate(lines):
                self.text(x + 64, y + h / 2 + 19 + i * 18, ln, 13.5, color=MUTED)
            return
        self.badge(icon, x + 40, y + 46, kind)
        if tag:
            tw = len(tag) * 7.4 + 18
            self.add(f'<rect x="{x + w - tw - 12}" y="{y + 18}" width="{tw}" height="22" rx="11" fill="{light}" '
                     f'stroke="{main}" stroke-width="1"/>')
            self.text(x + w - tw / 2 - 12, y + 33, tag, 12, "bold", main, "middle")
        self.text(x + 18, y + 98, title, 18, "bold")
        for i, ln in enumerate(lines):
            self.text(x + 18, y + 123 + i * 21, ln, 14, color=INK if i == 0 else MUTED)

    def arrow(self, pts, dashed=False, color=INK, label=None, lx=None, ly=None, width=2.2):
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="7 6"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#arr)"/>')
        if label:
            self.add(f'<rect x="{lx - len(label) * 3.4 - 8}" y="{ly - 15}" width="{len(label) * 6.8 + 16}" height="21" '
                     f'rx="10" fill="#F7FAFA"/>')
            self.text(lx, ly, label, 12.5, color=MUTED, anchor="middle", style="italic")

    def band(self, y, h, label, icon=None, color=MUTED):
        self.add(f'<rect x="30" y="{y}" width="{W - 60}" height="{h}" rx="16" fill="#FFFFFF" fill-opacity="0.55" '
                 f'stroke="{LINE}" stroke-dasharray="2 5"/>')
        if icon:
            self.icon(icon, 60, y + 20, 18, color)
        self.text(76 if icon else 50, y + 26, label.upper(), 13, "bold", color)

    def chips(self, x, y, items):
        for t, kind in items:
            w = len(t) * 7.3 + 30
            self.add(f'<rect x="{x}" y="{y}" width="{w}" height="28" rx="14" fill="{kind[1]}" stroke="{kind[0]}" stroke-width="1"/>')
            self.text(x + w / 2, y + 19, t, 13.5, "bold", kind[0], "middle")
            x += w + 10

    def pros_cons(self, y, pros, cons, note):
        self.add(f'<rect x="30" y="{y}" width="{W - 60}" height="{H - y - 24}" rx="16" fill="#FFFFFF" stroke="{LINE}"/>')
        for col, (title, items, color, mark) in enumerate([("Strengths", pros, "#2E9E6B", "+"),
                                                           ("Watch-outs", cons, "#D9822B", "!")]):
            x = 60 + col * 640
            self.text(x, y + 34, title, 17, "bold", color)
            for i, t in enumerate(items):
                cy = y + 62 + i * 27
                self.add(f'<circle cx="{x + 9}" cy="{cy - 5}" r="9" fill="{color}"/>')
                self.text(x + 9, cy - 0.5, mark, 13, "bold", "#FFFFFF", "middle")
                self.text(x + 26, cy, t, 14.5)
        x = 1340
        self.badge('shield', x + 26, y + 50, PEOPLE, r=24)
        self.text(x + 62, y + 40, "Patient data (PHI)", 17, "bold", PEOPLE[0])
        for i, t in enumerate(note):
            self.text(x + 62, y + 64 + i * 22, t, 14.5)

    def svg(self, title, subtitle):
        head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
                '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>',
                '<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%">'
                '<feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#1F2A30" flood-opacity="0.10"/></filter>',
                '<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F4F8FA"/>'
                '<stop offset="1" stop-color="#EEF3F5"/></linearGradient></defs>',
                f'<rect width="{W}" height="{H}" fill="url(#bg)"/>']
        t = Slide()
        t.text(50, 58, title, 32, "bold")
        t.text(50, 90, subtitle, 17, color=MUTED)
        return "\n".join(head + t.o + self.o + ["</svg>"])


FACTS = [("Scored at posting, before billing", SNOW), ("Stage 1: risk · flag at ≥ 0.60", DASH),
         ("Stage 2: top-3 likely reasons", MON), ("Model v4_ncci = v3 + CMS NCCI edits", CMS),
         ("Daily scoring ~2 min · retrain ~2.5 h", SERVER)]
XS = [50 + i * 310 for i in range(6)]          # 6 columns of cards
CW = 280
B1, B2, B3 = 150, 312, 640                     # band tops: orchestration, daily flow, keep-current
C1, C2, C3 = B1 + 40, B2 + 40, B3 + 40         # card tops
H1, H2, H3 = 86, 210, 182
MID = C2 + H2 + 30                             # y for elbow arrows under the daily flow


def daily_flow(s, kinds):
    """Band 2: the 6 cards of the daily flow and the arrows between them. kinds = list of (kind, icon, title, lines)."""
    for i, (kind, icon, title, lines) in enumerate(kinds):
        s.card(XS[i], C2, CW, H2, kind, icon, title, lines)
    for i in range(5):
        s.arrow([(XS[i] + CW, C2 + 105), (XS[i + 1] - 4, C2 + 105)])


def keep_current(s, data, cms, model, retrain, check, into="fresh extract + CMS files go into the retrain"):
    """Band 3: CMS files + model files feed the scoring; outcome check -> retrain -> new model version."""
    s.card(XS[0], C3, CW, H3, data[0], 'database', data[1], data[2], tag=data[3])
    s.card(XS[1], C3, CW, H3, CMS, 'files', cms[0], cms[1], tag=cms[2])
    s.card(XS[2], C3, CW, H3, model[0], 'tree', model[1], model[2], tag=model[3])
    s.card(XS[3], C3, CW, H3, retrain[0], 'refresh', retrain[1], retrain[2], tag=retrain[3])
    s.card(XS[4], C3, CW + 310, H3, check[0], 'chart', check[1], check[2], tag=check[3])
    s.arrow([(XS[1] + 90, C3), (XS[1] + 90, C2 + H2 + 4)], label="lookup tables", lx=XS[1] + 90, ly=MID + 5)
    s.arrow([(XS[2] + 140, C3), (XS[2] + 140, MID - 6), (XS[1] + 210, MID - 6), (XS[1] + 210, C2 + H2 + 4)])
    s.text(XS[2] + 60, MID - 13, "models", 12.5, color=MUTED, anchor="middle", style="italic")
    s.arrow([(XS[3], C3 + 85), (XS[2] + CW + 4, C3 + 85)])
    s.arrow([(XS[4], C3 + 85), (XS[3] + CW + 4, C3 + 85)])
    yb = C3 + H3 + 16                                  # training extract + CMS files also go into the retrain
    s.add(f'<path d="M{XS[0] + 140} {C3 + H3} V{yb} M{XS[1] + CW - 30} {C3 + H3} V{yb}" fill="none" stroke="{INK}" '
          f'stroke-width="2.2" stroke-dasharray="7 6"/>')
    s.arrow([(XS[0] + 140, yb), (XS[3] + 140, yb), (XS[3] + 140, C3 + H3 + 4)], dashed=True,
            label=into, lx=XS[2] + 60, ly=yb + 5)
    # predictions + biller actions + payer outcomes feed the monthly check
    s.arrow([(XS[3] + 230, C2 + H2), (XS[3] + 230, MID + 6), (XS[4] + 120, MID + 6), (XS[4] + 120, C3 - 4)], dashed=True)
    s.arrow([(XS[5] + 140, C2 + H2), (XS[5] + 140, C3 - 4)], dashed=True,
            label="actions + payer outcomes", lx=XS[5] + 140, ly=MID + 5)


def write(name, s, title, subtitle):
    svg = os.path.join(HERE, name + ".svg")
    png = os.path.join(HERE, name + ".png")
    with open(svg, "w", encoding="utf-8") as f:
        f.write(s.svg(title, subtitle))
    html = os.path.join(HERE, "_render.html")
    with open(html, "w", encoding="utf-8") as f:
        f.write(f'<html><body style="margin:0"><img src="{name}.svg" width="{W}" height="{H}"></body></html>')
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    f"--force-device-scale-factor={SCALE}", f"--screenshot={png}", "file:///" + html.replace("\\", "/")],
                   check=True, capture_output=True)
    os.remove(html)
    print("wrote", png)


# ===================================================================================================== Option A
a = Slide()
a.chips(50, 104, FACTS)
a.band(B1, 140, "Every day 06:00 · n8n (self-hosted)", 'nodes', N8N[0])
a.card(XS[0], C1, CW, H1, N8N, 'clock', "Schedule trigger", ["06:00 daily · retries on failure"], small=True)
a.card(XS[1], C1, CW, H1, N8N, 'bolt', "Execute command", ["extract + score scripts"], small=True)
a.card(XS[3], C1, CW, H1, N8N, 'snowflake', "Snowflake node", ["today's summary from the queue"], small=True)
a.card(XS[5], C1, CW, H1, N8N, 'chat', "Teams / email", ["“38 high-risk lines, $21k”"], small=True)
a.arrow([(XS[0] + CW, C1 + 43), (XS[1] - 4, C1 + 43)])
a.arrow([(XS[1] + CW, C1 + 43), (XS[3] - 4, C1 + 43)])
a.arrow([(XS[3] + CW, C1 + 43), (XS[5] - 4, C1 + 43)])
a.arrow([(XS[1] + 140, C1 + H1), (XS[1] + 140, C2 - 4)], dashed=True)
a.arrow([(XS[3] + 140, C1 + H1), (XS[3] + 140, C2 - 4)], dashed=True)
a.arrow([(XS[5] + 140, C1 + H1), (XS[5] + 140, C2 - 4)], dashed=True)
a.band(B2, 300, "Daily flow: new charge lines → work queue", 'snowflake', SNOW[0])
daily_flow(a, [
    (SNOW, 'database', "GOLD.CLAIMS", ["charges posted today", "not billed yet", "+ payer outcomes later"]),
    (SERVER, 'code', "Python scoring", ["score_new_charges.py", "same prep as training", "risk · reasons · drivers"]),
    (SNOW, 'table', "Prediction tables", ["DENIAL_PREDICTIONS", "append-only · model version", "DENIAL_ACTIONS"]),
    (SNOW, 'filter', "Views", ["V_WORK_QUEUE", "open flagged lines", "V_PREDICTION_OUTCOMES"]),
    ((DASH[0], DASH[1], "Internal server"), 'dashboard', "Dashboard", ["Streamlit work queue", "filters · question box", "(Bedrock: question only)"]),
    (PEOPLE, 'people', "Billers fix it", ["before the claim is billed", "modifier · units · auth", "record the action"]),
])
a.band(B3 - 30, 262, "Keeps the model current", 'refresh', MON[0])
keep_current(a,
             (SNOW, "Training extract", ["extract_data.py (monthly)", "charges Jan 2025 → last month", "with payer outcomes"], "Snowflake"),
             ("CMS reference files", ["NCCI PTP + MUE (practitioner)", "download each quarter", "into data/reference/"], "CMS · quarterly"),
             (SERVER, "Model files", ["Stage 1 RF + CatBoost", "Stage 2 CatBoost + RF", "artifacts/v4_ncci/"], "Internal server"),
             (SERVER, "Retrain", ["claims_denials.py (~2.5 h)", "new version folder", "old versions kept"], "Internal server"),
             (MON, "Outcome check (monthly)", ["precision / recall of flags by month, after ~60 days",
                                               "drift since mid-2026 · reason accuracy (top-3)",
                                               "retrain when it drops or new CMS files arrive"], "Monitoring"))
a.pros_cons(912,
            ["Python models run as they are today", "Quick to build; n8n shows every run",
             "Easy Teams / email alerts"],
            ["PHI rows leave Snowflake for the server", "More parts to run and patch (n8n, server)",
             "Snowflake credentials stored on the server"],
            ["Stays inside your network; dashboard on", "localhost / internal server only.",
             "Claude (Bedrock) sees the question, never rows."])
write("option_A_n8n_python", a, "Option A · n8n + Python + Snowflake tables",
      "n8n runs the schedule and alerts · a Python script scores on an internal server · Snowflake stores predictions")

# ===================================================================================================== Option B
b = Slide()
b.chips(50, 104, FACTS)
b.band(B1, 140, "Every day 06:00 · Snowflake Task", 'snowflake', SNOW[0])
b.card(XS[0], C1, CW, H1, SNOW, 'clock', "Task · CRON 06:00", ["small warehouse · retries"], small=True)
b.card(XS[1], C1, CW, H1, SNOW, 'bolt', "CALL procedure", ["SCORE_NEW_CHARGES()"], small=True)
b.card(XS[3], C1, CW, H1, SNOW, 'filter', "Summary query", ["today's flagged lines"], small=True)
b.card(XS[5], C1, CW, H1, SNOW, 'mail', "Alert / email", ["SYSTEM$SEND_EMAIL"], small=True)
b.arrow([(XS[0] + CW, C1 + 43), (XS[1] - 4, C1 + 43)])
b.arrow([(XS[1] + CW, C1 + 43), (XS[3] - 4, C1 + 43)])
b.arrow([(XS[3] + CW, C1 + 43), (XS[5] - 4, C1 + 43)])
b.arrow([(XS[1] + 140, C1 + H1), (XS[1] + 140, C2 - 4)], dashed=True)
b.arrow([(XS[3] + 140, C1 + H1), (XS[3] + 140, C2 - 4)], dashed=True)
b.arrow([(XS[5] + 140, C1 + H1), (XS[5] + 140, C2 - 4)], dashed=True)
b.band(B2, 300, "Daily flow: never leaves Snowflake", 'shield', SNOW[0])
daily_flow(b, [
    (SNOW, 'database', "GOLD.CLAIMS", ["charges posted today", "not billed yet", "+ payer outcomes later"]),
    (SNOW, 'code', "Snowpark scoring", ["Python procedure", "denial_pipeline ported", "risk · reasons · drivers"]),
    (SNOW, 'table', "Prediction tables", ["DENIAL_PREDICTIONS", "append-only · model version", "DENIAL_ACTIONS"]),
    (SNOW, 'filter', "Views", ["V_WORK_QUEUE", "open flagged lines", "V_PREDICTION_OUTCOMES"]),
    ((DASH[0], DASH[1], "Snowflake"), 'dashboard', "Streamlit in Snowflake", ["work queue · filters", "Snowflake login + roles", "question box via Cortex"]),
    (PEOPLE, 'people', "Billers fix it", ["before the claim is billed", "modifier · units · auth", "record the action"]),
])
b.band(B3 - 30, 262, "Keeps the model current", 'refresh', MON[0])
keep_current(b,
             (SNOW, "Training table", ["charges Jan 2025 → last month", "with payer outcomes", "a view, no file export"], "Snowflake"),
             ("CMS reference tables", ["REF.NCCI_PTP · REF.NCCI_MUE", "uploaded to a stage", "each quarter"], "CMS · quarterly"),
             (SNOW, "Model Registry", ["DENIAL_STAGE1 / STAGE2", "versions · default version", "MODEL!PREDICT"], "Snowflake"),
             (SNOW, "Retrain job", ["Snowpark ML / container", "registers a new version", "old versions kept"], "Snowflake"),
             (MON, "Outcome check (monthly Task)", ["precision / recall of flags by month, after ~60 days",
                                                    "drift since mid-2026 · reason accuracy (top-3)",
                                                    "retrain when it drops or new CMS files arrive"], "Monitoring"),
             into="training table + CMS tables go into the retrain")
b.pros_cons(912,
            ["PHI never leaves Snowflake", "One login, roles and audit trail; fewer parts",
             "Model versions managed in the registry"],
            ["Pipeline must be ported to Snowpark", "Warehouse credits (+ Cortex tokens for questions)",
             "CMS files uploaded to a stage each quarter"],
            ["Rows stay in Snowflake end to end;", "access through Snowflake roles.",
             "Cortex runs inside Snowflake."])
write("option_B_all_in_snowflake", b, "Option B · all inside Snowflake",
      "A Snowflake Task runs the schedule · Snowpark scores · Model Registry holds versions · Streamlit in Snowflake is the dashboard")
