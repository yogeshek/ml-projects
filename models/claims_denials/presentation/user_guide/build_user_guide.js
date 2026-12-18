// Dashboard user guide (slides) for new users. Screenshots come from the DEMO dashboard (made-up data):
//   python presentation/user_guide/make_demo_data.py
//   DASHBOARD_DATA_DIR=artifacts/demo streamlit run app.py --server.port 8502
//   python presentation/user_guide/take_screenshots.py
//   NODE_PATH=<deckbuild>/node_modules node presentation/user_guide/build_user_guide.js
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require("C:/Users/YogeshEkambaramK/.claude/skills/synced/812d1596-f5e4-441c-8b12-fcee09f1a194_219ca4cc-7a3f-433e-899f-f56d5be54d05/pptx/scripts/apply_theme.js");

const DIR = "D:/projects/ML/ml-projects/models/claims_denials/presentation/";
const SHOTS = DIR + "user_guide/shots/";
const OUT = process.env.GUIDE_OUT || (DIR + "dashboard_user_guide.pptx");

const THEME = {
  name: "Denial Dashboard Guide", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2A30", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EAF2F2", accent1: "0F7C80", accent2: "E4572E",
    accent3: "F2A541", accent4: "4F8A5B", accent5: "7A8B91", accent6: "2F5D73", hlink: "0F7C80", folHlink: "2F5D73" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Claims denial dashboard: user guide";
pres.author = "Claims denial model";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: HEX.dk2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.8, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.4, fontSize: 20, color: C.background2, valign: "top", align: "left" }, text: "" } },
] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: HEX.lt1 }, margin: [0.5, 0.5, 0.6, 0.5], objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: C.text2, valign: "middle" }, text: "" } },
  { text: { text: "Dashboard user guide · screens show made-up demo data", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
], slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" } });

// ---------------------------------------------------------------- helpers
async function icon(name, hex = "FFFFFF") {
  if (!fa[name]) throw new Error("unknown icon " + name);
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + hex, size: 256 }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}
async function iconCircle(s, name, x, y, d, fill, label) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: label + " circle" });
  const pad = d * 0.24;
  s.addImage({ data: await icon(name), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, altText: label, objectName: label + " icon" });
}
const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1 }, o));
const bul = (s, items, o) => s.addText(items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })),
  Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1, paraSpaceAfter: 6 }, o));
const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: HEX.dk2 } } });
const B = (t) => ({ text: t, options: { bold: true } });
const tbl = (s, rows, o) => s.addTable(rows, Object.assign({ x: 0.6, y: 1.5, w: 12.1, fontSize: 13, color: C.text1, valign: "middle", margin: 0.06,
  border: { type: "solid", pt: 0.75, color: HEX.lt2 }, fill: { color: HEX.lt1 } }, o));

async function shot(s, file, x, y, maxW, maxH, alt, align = "center") {   // screenshot, fitted, with a thin frame
  const m = await sharp(SHOTS + file).metadata();
  let w = maxW, h = (maxW * m.height) / m.width;
  if (h > maxH) { h = maxH; w = (maxH * m.width) / m.height; }
  const bx = align === "left" ? x : x + (maxW - w) / 2;
  s.addImage({ path: SHOTS + file, x: bx, y, w, h, altText: alt, objectName: alt });
  s.addShape(pres.shapes.RECTANGLE, { x: bx, y, w, h, fill: { type: "none" }, line: { color: "C9D6D8", width: 1 }, objectName: alt + " frame" });
  return { x: bx, y, w, h };
}
function callout(s, box, n, fx, fy, d = 0.38) {                        // numbered marker on a screenshot
  const x = box.x + fx * box.w - d / 2, y = box.y + fy * box.h - d / 2;
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: HEX.accent2 }, line: { color: "FFFFFF", width: 1.5 }, objectName: `Callout ${n}` });
  text(s, String(n), { x, y, w: d, h: d, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function callAbove(s, box, n, fx, d = 0.36) {                        // marker just above a screenshot, over a column
  callout(s, { x: box.x, y: box.y - 0.24 - d / 2 + d / 2, w: box.w, h: 0 }, n, fx, 0, d);
}
async function crop(file, topFrac, out) {                              // drop the heading part of a screenshot
  const m = await sharp(SHOTS + file).metadata();
  const top = Math.round(topFrac * m.height);
  await sharp(SHOTS + file).extract({ left: 0, top, width: m.width, height: m.height - top }).toFile(SHOTS + out);
  return out;
}
function legend(s, items, x, y, w, rowH = 0.78, fs = 13) {             // numbered explanations next to a screenshot
  items.forEach(([title, body], i) => {
    const yy = y + i * rowH, d = 0.34;
    s.addShape(pres.shapes.OVAL, { x, y: yy + 0.02, w: d, h: d, fill: { color: HEX.accent2 }, line: { color: HEX.accent2 }, objectName: `Legend ${i + 1}` });
    text(s, String(i + 1), { x, y: yy + 0.02, w: d, h: d, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, [{ text: title + "  ", options: { bold: true, color: C.text2 } }, { text: body }], { x: x + 0.48, y: yy, w: w - 0.48, h: rowH - 0.05, fontSize: fs });
  });
}
function tip(s, x, y, w, h, title, body, fill = HEX.dk2) {
  card(s, x, y, w, h, fill, title + " card");
  text(s, [{ text: title + "  ", options: { bold: true, color: C.accent3 } }, { text: body, options: { color: C.background1 } }],
    { x: x + 0.25, y: y + 0.12, w: w - 0.5, h: h - 0.24, fontSize: 13.5, valign: "middle" });
}
const divider = (title, body, section, notes) => {
  pres.addSection({ title: section });
  const d = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
  d.addText(title, { placeholder: "title" }); d.addText(body, { placeholder: "body" }); d.addNotes(notes);
};
const slide = (title, section, notes) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s;
};

(async () => {
  // ============================================================ 1. title
  pres.addSection({ title: "Start here" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Start here" });
  s.addText("Using the claims denial dashboard", { placeholder: "title" });
  s.addText("A guide for new users: the work queue, the replay and the model's track record. All screens use made-up demo data.", { placeholder: "body" });
  s.addNotes("This guide walks through every part of the dashboard. The screenshots come from a demo copy filled with made-up lines, so no real charges or patients appear. The real dashboard looks the same.");

  // ============================================================ 2. what it does
  s = slide("What the dashboard does for you", "Start here",
    "The model scores each charge line at posting, before billing. The dashboard turns those scores into a work queue so problems are fixed before the claim goes out.");
  const flow = [["FaFileInvoiceDollar", "A charge is posted", "Every new charge line, before it is billed"],
    ["FaGaugeHigh", "The model scores it", "Denial risk 0 to 1, the 3 likely reasons, the Medicare rule that applies"],
    ["FaListCheck", "Risky lines are queued", "Risk 0.60 or more: sorted, highest first, with who fixes it"],
    ["FaScrewdriverWrench", "Fixed before billing", "Coders, billing, front desk or prior-auth fix the line"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.9, 2.55, HEX.lt2, flow[i][1]);
    await iconCircle(s, flow[i][0], x + 1.05, 1.7, 0.8, HEX.accent1, flow[i][1]);
    text(s, flow[i][1], { x: x + 0.15, y: 2.6, w: 2.6, h: 0.45, fontSize: 16, bold: true, color: C.text2, align: "center" });
    text(s, flow[i][2], { x: x + 0.2, y: 3.05, w: 2.5, h: 0.95, fontSize: 13, align: "center" });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.92, y: 2.55, w: 0.14, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Flow arrow ${i + 1}` });
  }
  text(s, "Three tabs", { x: 0.6, y: 4.35, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const tabs3 = [["FaInbox", "Work queue (unbilled charges)", "Your daily list: today's flagged lines, not billed yet. A real forecast.", HEX.accent1],
    ["FaClockRotateLeft", "Work queue (replay)", "The same queue for past months, with a switch to see what really happened. For learning.", HEX.accent6],
    ["FaChartColumn", "Model performance", "How often the flags were right, by facility, payer, month and more.", HEX.accent4]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.85, 3.9, 1.85, HEX.lt2, tabs3[i][1] + " card");
    await iconCircle(s, tabs3[i][0], x + 0.25, 5.05, 0.65, tabs3[i][3], tabs3[i][1]);
    text(s, tabs3[i][1], { x: x + 1.05, y: 5.05, w: 2.7, h: 0.65, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    text(s, tabs3[i][2], { x: x + 0.25, y: 5.8, w: 3.45, h: 0.85, fontSize: 13 });
  }

  // ============================================================ 3. open it
  s = slide("Opening the dashboard", "Start here",
    "The page only opens on the laptop that runs it, because the data is patient-level. If the page does not load, the person who maintains it starts it with: streamlit run app.py (from models/claims_denials).");
  const open = [["FaGlobe", "1 · Open the page", "In a browser on the dashboard laptop, go to http://localhost:8501"],
    ["FaCalendarCheck", "2 · Check the date", "The first line of the work queue says when it was scored, e.g. \"scored on 13 Dec 2026\""],
    ["FaRotateRight", "3 · Refresh after scoring", "The queue is refreshed by the daily scoring run. Reload the page to see the newest lines"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.55, 3.9, 3.0, HEX.lt2, open[i][1]);
    await iconCircle(s, open[i][0], x + 1.5, 1.8, 0.9, HEX.accent1, open[i][1]);
    text(s, open[i][1], { x: x + 0.2, y: 2.85, w: 3.5, h: 0.45, fontSize: 18, bold: true, color: C.text2, align: "center" });
    text(s, open[i][2], { x: x + 0.3, y: 3.35, w: 3.3, h: 1.1, fontSize: 14, align: "center" });
  }
  tip(s, 0.6, 4.9, 12.1, 0.9, "Only this laptop.", "Other computers cannot open the page: the data is patient-level and stays on the laptop.");
  tip(s, 0.6, 5.95, 12.1, 0.8, "Page does not open?", "The dashboard is not running. Ask the maintainer to start it (streamlit run app.py).", HEX.accent6);

  // ============================================================ 4. screen at a glance
  s = slide("The screen at a glance", "Start here",
    "Numbers on the screenshot match the list on the right. The sidebar on the left is the same on every tab; if it is hidden, click the arrow at the top left.");
  let bx = await shot(s, "01_overview.png", 0.6, 1.45, 8.3, 5.4, "Dashboard overview", "left");
  callout(s, bx, 1, 0.60, 0.27); callout(s, bx, 2, 0.67, 0.35); callout(s, bx, 3, 0.19, 0.115); callout(s, bx, 4, 0.19, 0.655);
  callout(s, bx, 5, 0.235, 0.41); callout(s, bx, 6, 0.235, 0.50); callout(s, bx, 7, 0.235, 0.62);
  legend(s, [["Question box", "type a question in plain words"], ["Tabs", "work queue · replay · performance"], ["Filters", "line of business, facility, payer, provider, period"],
    ["Break down by", "grouping, groups shown, sort, chart or table"], ["Caption", "what you see and when it was scored"],
    ["Summary tiles", "the key numbers"], ["Chart and table", "hover a bar for details"]], 9.2, 1.5, 3.55, 0.76, 13);

  // ============================================================ 5. key ideas
  s = slide("Four ideas to know before you start", "Start here",
    "The risk is a ranking score, not a guarantee. In the test months (Sep-Nov 2026) the real model flagged 5.1% of lines and 73% of those were really denied. Denials that are not flagged still go through the normal denial process.");
  const segs = [[0, 0.60, "7A8B91", "Low: billed as normal"], [0.60, 0.80, HEX.accent3, "Medium: check if time allows"], [0.80, 1.0, HEX.accent2, "High: fix before billing"]];
  const sx = 0.9, sw = 11.5;
  segs.forEach(([a, b, col, lab], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: sx + a * sw, y: 1.75, w: (b - a) * sw, h: 0.55, fill: { color: col }, line: { color: "FFFFFF", width: 2 }, objectName: lab });
    text(s, lab, { x: sx + a * sw + 0.1, y: 1.75, w: (b - a) * sw - 0.2, h: 0.55, fontSize: 14, bold: true, color: C.background1, valign: "middle", align: "center" });
  });
  [["0", 0], ["0.60 flag", 0.60], ["0.80", 0.80], ["1", 1]].forEach(([t, v]) =>
    text(s, t, { x: sx + v * sw - 0.6, y: 2.38, w: 1.2, h: 0.35, fontSize: 13, bold: true, color: C.text2, align: "center" }));
  text(s, "Denial risk", { x: 0.9, y: 1.35, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  const ideas = [["FaGaugeHigh", "Denial risk", "A score from 0 to 1 for each line: how likely the payer is to deny it."],
    ["FaFlag", "Flagged", "Risk 0.60 or more. Only flagged lines go to the review queue."],
    ["FaLayerGroup", "Two bands", "High (0.80+) first, then Medium (0.60-0.80)."],
    ["FaBullseye", "How often right", "In testing, about 3 of 4 flagged lines were really denied."]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 3.0, 2.9, 3.7, HEX.lt2, ideas[i][1]);
    await iconCircle(s, ideas[i][0], x + 1.05, 3.25, 0.8, HEX.accent1, ideas[i][1]);
    text(s, ideas[i][1], { x: x + 0.15, y: 4.2, w: 2.6, h: 0.45, fontSize: 17, bold: true, color: C.text2, align: "center" });
    text(s, ideas[i][2], { x: x + 0.25, y: 4.7, w: 2.4, h: 1.8, fontSize: 14, align: "center" });
  }

  // ============================================================ 6. two models
  s = slide("Two models: one for the risk, one for the reason", "Start here",
    "The risk model learns from all lines with a known outcome. The reason model learns only from denied lines and their payer reason codes (CARC). The reasons are a prediction, not the payer's answer.");
  const mods = [["FaGaugeHigh", "Risk model", "Will this line be denied?", ["Gives the denial risk from 0 to 1", "Decides which lines are flagged (0.60)", "Seen as: Denial risk, Risk band"], HEX.accent1],
    ["FaMagnifyingGlass", "Reason model", "If it is denied, why?", ["Picks 3 likely reasons out of 11, with a % each", "A high first % = fairly sure; similar %s = unsure", "Seen as: Likely denial reason, Who fixes it"], HEX.accent6]];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * 6.25;
    card(s, x, 1.55, 5.85, 3.9, HEX.lt2, mods[i][1]);
    await iconCircle(s, mods[i][0], x + 0.35, 1.8, 0.95, mods[i][4], mods[i][1]);
    text(s, mods[i][1], { x: x + 1.5, y: 1.8, w: 4.1, h: 0.5, fontSize: 22, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, mods[i][2], { x: x + 1.5, y: 2.3, w: 4.1, h: 0.45, fontSize: 16, italic: true, color: C.accent1 });
    bul(s, mods[i][3], { x: x + 0.4, y: 3.05, w: 5.1, h: 2.2, fontSize: 15 });
  }
  s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.47, y: 3.3, w: 0.36, h: 0.45, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: "Model arrow" });
  tip(s, 0.6, 5.75, 12.1, 0.95, "Also on each line:", "the 3 details that pushed its risk up most (\"Why it looks risky\") and the Medicare coding rule that applies, if any, with what to check (\"CMS NCCI lookup\").");

  // ============================================================ 7. reasons
  s = slide("The 11 denial reasons and who fixes them", "Start here",
    "'Who fixes it' in the queue comes from the first likely reason. Reason codes are the payer's CARC codes the reason model learned from.");
  tbl(s, [[H("Likely reason"), H("What it usually means"), H("Who fixes it")],
    [B("Non-covered / benefit limit"), "Plan does not cover the service, or the benefit is used up", "Patient / financial counselling"],
    [B("Authorization / referral"), "Prior auth or referral missing or not matching", "Prior-auth team"],
    [B("Duplicate"), "Billed twice, or already paid", "Billing"],
    [B("Missing information"), "Claim data incomplete or invalid", "Billing / clinic"],
    [B("COB / wrong payer"), "Another payer should pay first, or the wrong payer", "Billing / COB"],
    [B("Bundling / inclusive"), "Paid as part of another service on the same day", "Coders"],
    [B("Provider / credentialing"), "Provider not eligible or not credentialed with the plan", "Credentialing"],
    [B("Coding"), "Code, modifier or diagnosis does not fit", "Coders"],
    [B("Eligibility / coverage"), "Patient not covered on the date of service", "Front desk / registration"],
    [B("Timely filing"), "Sent too late", "Billing"],
    [B("Other"), "Anything else", "Billing"]], { y: 1.45, colW: [3.2, 5.9, 3.0], rowH: 0.43, fontSize: 13 });

  // ============================================================ 8. question box
  s = slide("Ask a question in plain words", "Start here",
    "The question box only sets the sidebar controls; it does not invent new charts. With 'Use Claude' on, Claude reads the words you typed and nothing else: no patient data, no rows. With it off, a simple keyword reader on the laptop is used.");
  bx = await shot(s, "40_question.png", 0.6, 1.45, 7.4, 2.4, "Question box with answer", "left");
  callout(s, bx, 1, 0.07, 0.49); callout(s, bx, 2, 0.70, 0.49); callout(s, bx, 3, 0.80, 0.49); callout(s, bx, 4, 0.05, 0.78);
  legend(s, [["Type", "a question about the lines"], ["Ask", "or press Enter"], ["Use Claude", "on = AI reader; off = keyword reader (offline)"],
    ["Understood as", "what was applied; change anything in the sidebar"]], 8.35, 1.5, 4.4, 0.6, 13);
  text(s, "Try these", { x: 0.6, y: 4.2, w: 5, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  card(s, 0.6, 4.65, 5.95, 2.05, HEX.lt2, "Examples card");
  bul(s, ["flagged lines by facility for Kern, as a table", "risky lines by rendering provider for Pomona", "denial rate by payer, top 10", "denials by month for Chaparral"],
    { x: 0.85, y: 4.8, w: 5.5, h: 1.8, fontSize: 14, fontFace: "Consolas" });
  text(s, "Good to know", { x: 6.75, y: 4.2, w: 5, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  card(s, 6.75, 4.65, 5.95, 2.05, HEX.lt2, "Good to know card");
  bul(s, ["Names can be partial or misspelt: \"pomana\" finds Pomona", "Yellow box \"No matching name\": check the spelling", "Yellow box \"Not shown\": the page cannot do that part yet", "Never type patient names or member IDs"],
    { x: 7.0, y: 4.8, w: 5.5, h: 1.8, fontSize: 13.5 });

  // ============================================================ 9. sidebar
  s = slide("The sidebar controls every tab", "Start here",
    "Filters combine: a facility AND a payer shows lines that match both. Active filters are listed at the end of each tab's caption. 'Reset all' clears everything, including the last question.");
  await shot(s, "02_sidebar.png", 0.6, 1.4, 2.4, 5.45, "Sidebar", "left");
  tbl(s, [[H("Control"), H("What it does"), H("Tabs")],
    [B("Line of business"), "ECM (facilities with ECM or Street Medicine in the name, e.g. KERN ECM, La Street Medicine) or Non-ECM (all others). Empty = all", "All"],
    [B("Facility · Payer · Rendering provider"), "Show only the names you pick (type to search). Empty = all", "All"],
    [B("Period"), "Validation (Jul-Aug 2026), Test (Sep-Nov 2026), or both", "History"],
    [B("Group the results by"), "What the main chart is broken down by: facility, provider, payer, code, posting month…", "All*"],
    [B("Groups to show in the chart"), "5 to 40 bars. Tables always list every group", "All"],
    [B("Order the history chart by"), "Denied lines (count) or Denial rate (share)", "History"],
    [B("Hide groups with fewer lines than"), "Hides small groups whose % can mislead (default 20; 0 = show all)", "All"],
    [B("Show"), "Chart + table, Chart, or Table", "All"],
    [B("Reset all"), "Back to the start: no filters, default settings", "All"]],
    { x: 3.3, y: 1.4, w: 9.4, colW: [2.9, 5.4, 1.1], rowH: [0.38, 0.55, 0.5, 0.45, 0.62, 0.45, 0.45, 0.55, 0.42, 0.42], fontSize: 12 });
  text(s, "* The work queue has no provider-group, code-type or month column: it groups by facility instead and says so.",
    { x: 3.3, y: 6.45, w: 9.4, h: 0.4, fontSize: 12, italic: true, color: C.accent6 });

  // ============================================================ TAB 1
  divider("Tab 1 · Work queue (unbilled charges)", "Your daily list: charge lines posted from 1 December 2026 that are not billed yet, scored by the model. Fix the flagged lines before billing.",
    "Work queue", "This is a real forecast: no payer answer exists yet. When a line is billed it leaves the queue at the next daily refresh.");

  s = slide("First look: the caption and four numbers", "Work queue",
    "If a blue box says 'Showing the earlier December extract', the queue comes from an older file: ask for the daily refresh.");
  bx = await shot(s, "10_queue_top.png", 0.6, 1.45, 12.1, 1.6, "Work queue caption and tiles");
  [0.04, 0.265, 0.49, 0.715].forEach((fx, i) => callout(s, bx, i + 1, fx, 0.62));
  const tiles = [["Lines scored", "Unbilled lines in the queue file (after your filters)"], ["Flagged for review", "Lines with a risk of 0.60 or more"],
    ["High risk", "Flagged lines at 0.80 or more: start here"], ["Charges at risk", "The charge amount on the flagged lines"]];
  for (let i = 0; i < 4; i++) {          // no payer-answer tile: unbilled lines have no payer answer (2026-12-15)
    const x = 0.6 + i * 3.08;
    card(s, x, 3.35, 2.9, 2.1, HEX.lt2, tiles[i][0]);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 3.5, w: 0.38, h: 0.38, fill: { color: HEX.accent2 }, line: { color: HEX.accent2 }, objectName: `Tile number ${i + 1}` });
    text(s, String(i + 1), { x: x + 0.2, y: 3.5, w: 0.38, h: 0.38, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, tiles[i][0], { x: x + 0.7, y: 3.48, w: 2.1, h: 0.45, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    text(s, tiles[i][1], { x: x + 0.2, y: 4.05, w: 2.55, h: 1.3, fontSize: 14 });
  }
  tip(s, 0.6, 5.75, 12.1, 0.95, "Check the caption first:", "it says when the queue was scored, which model scored it, and which filters are on. Old date? Ask for the daily refresh.");

  s = slide("Where the risk is: which groups have the most flags", "Work queue",
    "Bar length = flagged lines; grey label = charges at risk. The table lists every group. Average risk = the mean risk of all the group's lines.");
  await shot(s, "11_queue_where.png", 0.6, 1.4, 7.9, 5.45, "Flagged lines by facility", "left");
  text(s, "How to read it", { x: 8.85, y: 1.5, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  bul(s, ["Bars: flagged lines per group, biggest first", "Label: the charges on those flagged lines", "Hover a bar for lines scored and share flagged",
    "Change the grouping in the sidebar: payer, provider, code…"], { x: 8.85, y: 1.95, w: 3.9, h: 2.4, fontSize: 14 });
  tip(s, 8.85, 4.55, 3.9, 2.15, "Look at Share flagged.", "A big facility has many flags simply because it has many lines. A high share points to a repeated problem worth fixing at the source.", HEX.accent6);

  s = slide("Likely reasons: which team gets the work", "Work queue",
    "Flagged lines grouped by their first likely reason. Hover a bar to see the team that usually fixes it. The table adds the share of the queue.");
  await shot(s, "12_queue_reasons.png", 0.6, 1.4, 7.9, 5.45, "Likely denial reasons", "left");
  text(s, "How to use it", { x: 8.85, y: 1.5, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  bul(s, ["Each team sees how much of the queue is theirs", "Bundling and coding → coders", "Authorization → prior-auth team", "Non-covered → financial counselling"],
    { x: 8.85, y: 1.95, w: 3.9, h: 2.4, fontSize: 14 });
  tip(s, 8.85, 4.55, 3.9, 2.15, "A prediction.", "The reason model's best guess from past denials. The payer's real reason is only known after a denial.", HEX.accent6);

  s = slide("The review queue (left side): one row per flagged line", "Work queue",
    "Sorted by risk, highest first. Click a column header to sort; drag column edges to widen. The download has every flagged line.");
  bx = await shot(s, await crop("13_queue_table.png", 0.255, "13b_queue_grid.png"), 0.6, 1.85, 8.1, 4.95, "Review queue left side", "left");
  legend(s, [["Charge ID", "find the line in the billing system"], ["Posted", "the date the charge was posted"], ["Denial risk", "0 to 1, with a bar"],
    ["Risk band", "High (0.80+) or Medium"], ["Charge $ · Facility · Provider · Payer", "where, by whom, who pays"], ["Code", "the procedure or supply code"]],
    8.95, 1.5, 3.8, 0.85, 13);
  [0.09, 0.18, 0.28, 0.365, 0.52, 0.835].forEach((fx, i) => callAbove(s, bx, i + 1, fx));

  s = slide("The review queue (right side): what to fix and who fixes it", "Work queue",
    "Scroll the table sideways to see these columns. Long text is cut off on screen: widen the column, or hover a cell to read all of it. The CSV download has the full text.");
  bx = await shot(s, "14_queue_table_right.png", 0.6, 1.85, 7.7, 3.6, "Review queue right side", "left");
  [0.195, 0.46, 0.82].forEach((fx, i) => callAbove(s, bx, i + 1, fx));
  legend(s, [["Who fixes it", "the team for the first likely reason"], ["Why it looks risky", "the 3 details that raised this line's risk most"],
    ["CMS NCCI lookup", "the Medicare rule that applies and what to check (empty = none)"]],
    8.6, 1.5, 4.15, 1.1, 13.5);
  tip(s, 0.6, 5.65, 12.1, 1.05, "\"Likely denial reason (top 3)\"", "(just left of these columns) e.g. Bundling / inclusive 64% · Coding 15% · Missing information 9%. A high first % = fairly sure; three similar %s = unsure, check all three.");

  s = slide("Reading the CMS NCCI note", "Work queue",
    "NCCI = Medicare's coding rules. PTP edits: code pairs that are bundled on the same day for the same patient and provider. MUE: the most units Medicare allows per patient per day. The risk score already uses these rules, weighted by how strictly each payer applied them, so a rule hit is not automatically high risk.");
  tbl(s, [[H("The note says (shortened)"), H("Meaning"), H("What to do")],
    ["Bundling (NCCI): 99214 on the same visit already covers this code, and no modifier can unbundle it. Usually remove this line.", "Medicare pays this code only as part of the other one; no modifier changes that", "Remove the line; check with a coder"],
    ["Bundling (NCCI): billed with 96372 on the same visit and no modifier on this line … Add modifier 25 (separate visit) only if the notes support it; otherwise remove it.", "A modifier could make it payable, but the line has none", "Separate visit in the notes? Add 25. If not, remove the line"],
    ["Bundling (NCCI): billed with 96372 on the same visit; modifier 25 is already on this line, so it can be paid separately. Check the notes show a significant, separate visit …", "Billed the right way, with the modifier. Payers may still check the notes", "Make sure the notes support a separate visit; no change if they do"],
    ["Bundling (NCCI): 99214 on the same visit is bundled into this code. This line is normally paid; the risk is on the 99214 line.", "This is the main code; the other line is the one at risk", "Look at the other line"],
    ["Unit limit (MUE): 3 units of this code that day, over the Medicare limit of 2 per day. This limit is absolute: reduce the units.", "Units over the daily cap are not paid", "Correct the units"],
    ["Unit limit (MUE): … per day. Check the units; if they are right, it can be paid on appeal with records.", "Same cap, but it can be appealed", "Check the units; keep the records ready"],
    ["Unit limit (MUE): Medicare allows 0 units of this code for practitioners (it is not paid separately) …", "Medicare does not pay it separately (e.g. A4550 trays)", "Check whether it should be billed at all"]],
    { y: 1.4, colW: [5.3, 3.8, 3.0], rowH: [0.36, 0.66, 0.66, 0.66, 0.66, 0.66, 0.6, 0.6], fontSize: 11.5 });
  text(s, "Several notes on one line are separated by  |   ·   The facts come from the CMS tables; the wording is ours", { x: 0.6, y: 6.62, w: 12, h: 0.3, fontSize: 12, italic: true, color: C.accent6 });

  s = slide("Reading a flagged line: an example", "Work queue",
    "Made-up example. The drivers are the model's reasoning for this line, not the payer's reason and not proof of an error.");
  tbl(s, [[H("Denial risk"), H("Code"), H("Payer"), H("Likely denial reason (top 3)"), H("Why it looks risky"), H("CMS NCCI lookup"), H("Who fixes it")],
    [{ text: "0.86 High", options: { bold: true, color: C.accent2 } }, "99214", "Medicare", "Bundling / inclusive 64% · Coding 15% · Missing information 9%",
      "NCCI bundling edit: bundled pair, modifier missing; Procedure code: 99214", "Bundling (NCCI): billed with 96372 on the same visit and no modifier on this line, so it will be treated as part of 96372. Add modifier 25 (separate visit) only if the notes support it; otherwise remove it.", "Coders"]],
    { y: 1.5, colW: [1.05, 0.75, 1.0, 2.25, 2.25, 3.7, 1.1], rowH: [0.42, 1.3], fontSize: 11.5 });
  const steps = [["FaGaugeHigh", "High risk", "0.86: fix before billing"], ["FaMagnifyingGlass", "Likely reason", "Bundling, fairly sure (64%)"],
    ["FaLink", "The rule", "Office visit billed with an injection, and no modifier 25"], ["FaUserGear", "Action", "A coder checks the notes: a separate visit? Add 25. If not, do not bill the visit"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 3.45, 2.9, 3.25, i === 3 ? HEX.dk2 : HEX.lt2, steps[i][1]);
    await iconCircle(s, steps[i][0], x + 1.05, 3.65, 0.8, i === 3 ? HEX.accent3 : HEX.accent1, steps[i][1]);
    text(s, steps[i][1], { x: x + 0.15, y: 4.6, w: 2.6, h: 0.45, fontSize: 17, bold: true, color: i === 3 ? C.accent3 : C.text2, align: "center" });
    text(s, steps[i][2], { x: x + 0.25, y: 5.1, w: 2.4, h: 1.5, fontSize: 14, align: "center", color: i === 3 ? C.background1 : C.text1 });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.92, y: 4.9, w: 0.14, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Example arrow ${i + 1}` });
  }

  // ============================================================ TAB 2
  divider("Tab 2 · Work queue (replay of the test months)", "The same queue for Sep-Nov 2026, months the model never saw. Their outcomes are known but hidden until you turn on the switch. Use it to learn the queue and to see how often the flags are right.",
    "Replay", "Pretend today is 1 September 2026: the model learned from Jan 2025 - Jun 2026 and was tuned on Jul-Aug 2026.");

  s = slide("Replay: turn on the switch to see what happened", "Replay",
    "Switch off = exactly what the work queue looked like at the time. Switch on = the real outcomes are added.");
  text(s, "Switch off: like the real queue", { x: 0.6, y: 1.4, w: 8, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  await shot(s, "20_replay_top.png", 0.6, 1.85, 12.1, 1.85, "Replay with switch off");
  text(s, "Switch on: a fifth tile shows how many flags were really denied", { x: 0.6, y: 3.95, w: 10, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  bx = await shot(s, "21_replay_reveal_top.png", 0.6, 4.4, 12.1, 1.85, "Replay with switch on");
  callout(s, bx, 1, 0.045, 0.45); callout(s, bx, 2, 0.762, 0.69, 0.32);
  text(s, [B("1 "), { text: "Reveal what actually happened   " }, B("2 "), { text: "Flags that were really denied (precision)" }],
    { x: 0.6, y: 6.4, w: 12.1, h: 0.4, fontSize: 13.5, color: C.accent6 });

  s = slide("Was the reason right? The reality check", "Replay",
    "With the switch on, the reasons table adds 'Right (denied lines, 1st guess)': how often the first likely reason was the real one, for the flagged lines that were denied. The note below the table gives the top-3 hit rate.");
  await shot(s, "22_replay_reveal_reasons.png", 0.6, 1.4, 7.6, 5.45, "Replay reasons with reality check", "left");
  text(s, "What the switch adds", { x: 8.55, y: 1.5, w: 4.2, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  bul(s, ["Right (1st guess): how often reason 1 was the real reason", "Reality check: first reason right, and real reason in the top 3",
    "'Where the risk is' table: Flagged & denied, Precision, Denied but not flagged"], { x: 8.55, y: 1.95, w: 4.2, h: 2.6, fontSize: 14 });
  tip(s, 8.55, 4.7, 4.2, 2.0, "Real model, test months:", "the real reason was in the top 3 for about 86% of denied lines.", HEX.accent6);

  s = slide("The replay queue shows the real outcome", "Replay",
    "Good exercise for new reviewers: with the switch off, go through 20 high-risk lines and decide what you would fix. Then turn the switch on and compare.");
  await shot(s, "24_replay_table_right.png", 0.6, 1.4, 7.7, 4.0, "Replay queue with outcomes", "left");
  text(s, "Two extra columns", { x: 8.6, y: 1.5, w: 4.1, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  bul(s, ["Actually denied? Yes or No", "Actual reason: the real root cause, from the payer's reason code", "Shows the top 500 rows; the download has all"],
    { x: 8.6, y: 1.95, w: 4.1, h: 2.2, fontSize: 14 });
  tip(s, 0.6, 5.65, 12.1, 1.05, "Practice here first.", "Go through 20 high-risk lines with the switch off and decide what you would fix. Then switch on and compare with what really happened.");

  // ============================================================ TAB 3
  divider("Tab 3 · Model performance (history)", "How good is the model? Months it was not trained on, with their real outcomes: validation (Jul-Aug 2026) and test (Sep-Nov 2026).",
    "Performance", "Pick validation, test or both under Period in the sidebar. The numbers on the screenshots are made up; the real model's numbers are on the next two slides.");

  s = slide("How good is the model? Precision and recall", "Performance",
    "Precision and recall trade off. A lower threshold catches more denials but adds false alarms. The team chose 0.60 to keep the queue small and trustworthy.");
  await shot(s, "50_real_history_tiles.png", 0.6, 1.4, 9.9, 1.3, "Real dashboard history tiles", "left");
  card(s, 10.75, 1.55, 1.95, 0.75, HEX.accent4, "Real data badge");
  text(s, "Real dashboard\nnot demo data", { x: 10.75, y: 1.55, w: 1.95, h: 0.75, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
  // real dashboard values (v4_ncci, history tab, both periods = the default view); test months alone in brackets
  const pr = [["FaBullseye", "Precision", "Of the flagged lines, the share that was really denied.", "When it flags, how often is it right?", "78.6%", "73.0%"],
    ["FaNetworkWired", "Recall", "Of the denied lines, the share the model flagged.", "How many denials did it catch?", "27.1%", "21.5%"]];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * 6.15;
    card(s, x, 3.0, 5.95, 2.5, HEX.lt2, pr[i][1]);
    await iconCircle(s, pr[i][0], x + 0.3, 3.25, 0.85, HEX.accent1, pr[i][1]);
    text(s, pr[i][1], { x: x + 1.4, y: 3.2, w: 2.6, h: 0.5, fontSize: 22, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, pr[i][3], { x: x + 1.4, y: 3.7, w: 3.0, h: 0.4, fontSize: 14, italic: true, color: C.accent1 });
    text(s, pr[i][2], { x: x + 0.3, y: 4.8, w: 5.4, h: 0.6, fontSize: 14 });
    text(s, pr[i][4], { x: x + 3.75, y: 3.3, w: 2.0, h: 0.8, fontSize: 32, bold: true, color: C.accent2, fontFace: THEME.headFontFace, align: "right" });
    text(s, `real dashboard, Jul-Nov 2026\n(test months only: ${pr[i][5]})`, { x: x + 3.45, y: 4.1, w: 2.3, h: 0.55, fontSize: 11, color: C.accent5, align: "right" });
  }
  tip(s, 0.6, 5.8, 12.1, 0.9, "Missed denials are fine.", "Lines that are not flagged still go through the normal denial process. The queue focuses on lines that are very likely to be denied.");
  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 6.95, w: 9, h: 0.4, fill: { color: HEX.lt1 }, line: { color: HEX.lt1 }, objectName: "Footer mask" });
  text(s, "Dashboard user guide · this slide uses the real model's totals (v4, Jul-Nov 2026), not demo data", { x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent5 });

  // ---- slide 24: precision / recall trade-off vs reviewers (REAL numbers; chart from presentation/tradeoff_chart.py,
  //      tiles from user_guide/real_history_tiles.py against the live dashboard)
  s = slide("More reviewers, lower threshold: what changes", "Performance",
    "Real numbers, not demo data: the v4 model on the 194,313 Jul-Nov 2026 lines, the same as the Model performance tab with both periods selected. " +
    "Assumes one reviewer works about 12,000 lines in that period (about 2,400 a month). A second reviewer means lowering the threshold to 0.49: " +
    "5,384 more denials caught, but only 46% of the extra lines are denied, so precision falls from 78.6% to 62.5%. " +
    "These figures include the validation months the threshold was tuned on; the test months alone are lower (0.60: 73.0% precision, 21.5% recall).");
  await shot(s, "50_real_history_tiles.png", 0.6, 1.3, 9.9, 1.0, "Real dashboard history tiles", "left");
  card(s, 10.75, 1.42, 1.95, 0.75, HEX.accent4, "Real data badge");
  text(s, "Real dashboard\nnot demo data", { x: 10.75, y: 1.42, w: 1.95, h: 0.75, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
  s.addImage({ path: SHOTS + "51_tradeoff_chart.png", x: 0.5, y: 2.5, w: 8.31, h: 4.35, altText: "Precision and recall by number of reviewers", objectName: "Trade-off chart" });
  const rv = [
    ["1 reviewer (today)", "threshold 0.60 · 12,221 lines", "9,611 denials caught", "precision 78.6% · recall 27.1%", HEX.dk2],
    ["2 reviewers", "threshold 0.49 · 24,000 lines", "14,995 caught (+5,384)", "precision 62.5% · recall 42.3%\n46% of the extra lines denied", HEX.accent6],
    ["3 reviewers", "threshold 0.42 · 36,000 lines", "20,772 caught (+5,777)", "precision 57.7% · recall 58.5%\n48% of the extra lines denied", HEX.accent1],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 2.5 + i * 1.47;
    card(s, 9.05, y, 3.65, 1.37, rv[i][4], rv[i][0]);
    text(s, [{ text: rv[i][0], options: { bold: true, color: C.accent3, breakLine: true } },
      { text: rv[i][1], options: { breakLine: true } }, { text: rv[i][2], options: { bold: true, breakLine: true } }, { text: rv[i][3] }],
      { x: 9.25, y: y + 0.08, w: 3.3, h: 1.21, fontSize: 11.5, color: C.background1, valign: "middle" });
  }
  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 6.95, w: 9, h: 0.4, fill: { color: HEX.lt1 }, line: { color: HEX.lt1 }, objectName: "Footer mask" });
  text(s, "Dashboard user guide · this slide uses the real model's totals (v4, Jul-Nov 2026), not demo data", { x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent5 });

  s = slide("Denials by group: where the denial work is", "Performance",
    "Sort by 'Denied lines' to find where most of the work is; by 'Denial rate' to find where denials are most likely. Raise 'Hide groups with fewer lines than' if small groups crowd the rate view.");
  await shot(s, "31_history_group.png", 0.6, 1.4, 7.9, 5.45, "Denials by facility", "left");
  text(s, "How to read it", { x: 8.85, y: 1.5, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  bul(s, ["Bars: denied lines (or denial rate)", "Label: the other measure", "Hover: flags, precision, recall, denied $", "Table: every group, with CSV download"],
    { x: 8.85, y: 1.95, w: 3.9, h: 2.3, fontSize: 14 });
  tip(s, 8.85, 4.45, 3.9, 2.25, "Two sort orders.", "Denied lines = where the volume is. Denial rate = where a line is most likely to be denied. Set it under 'Order the history chart by'.", HEX.accent6);

  s = slide("Denials by month: actual vs flagged", "Performance",
    "Denials often arrive 30 to 90 days after billing, so the latest months still miss some of their denials. Judge the model mainly on the older months.");
  await shot(s, "32_history_month.png", 0.6, 1.4, 12.1, 4.1, "Denials by month");
  tip(s, 0.6, 5.75, 5.95, 0.95, "Blue", "= lines that were really denied. Orange = lines the model flagged.", HEX.accent6);
  tip(s, 6.75, 5.75, 5.95, 0.95, "Recent months:", "look better than they are: late denials are still to come.");

  // ============================================================ WORKING
  divider("Working with the dashboard", "A daily routine · messages you may see · handling the data safely", "Working with it",
    "A short routine keeps the queue moving: check the date, filter to your area, start with High risk, look for patterns.");

  s = slide("A daily routine in six steps", "Working with it",
    "Patterns matter: many flags with the same code, payer or reason usually mean one fix at the source. Example from the real queue: 51 flagged lines were A4550 surgical trays, which Medicare does not pay separately to practitioners: one billing-rule question, not 51 separate fixes.");
  const day = [["FaCalendarCheck", "Check the date", "Caption: scored today?"], ["FaFilter", "Filter", "Your facility, payer or provider"],
    ["FaTriangleExclamation", "High risk first", "0.80+ at the top of the queue"], ["FaWrench", "Fix or route", "Use the reason, the NCCI note, who fixes it"],
    ["FaMagnifyingGlassChart", "Look for patterns", "Same code, payer or reason = one fix at the source"], ["FaFileArrowDown", "Hand over", "Download the queue for another team"]];
  for (let i = 0; i < 6; i++) {
    const x = 0.6 + i * 2.05;
    card(s, x, 1.6, 1.9, 3.3, HEX.lt2, day[i][1]);
    await iconCircle(s, day[i][0], x + 0.55, 1.85, 0.8, HEX.accent1, day[i][1]);
    text(s, `${i + 1} · ${day[i][1]}`, { x: x + 0.1, y: 2.8, w: 1.7, h: 0.7, fontSize: 14.5, bold: true, color: C.text2, align: "center" });
    text(s, day[i][2], { x: x + 0.15, y: 3.5, w: 1.6, h: 1.3, fontSize: 13, align: "center" });
  }
  tip(s, 0.6, 5.2, 12.1, 1.5, "Patterns save time.", "Many flags with the same code, payer or reason usually mean one fix at the source. Example from the real queue: 51 flagged lines were A4550 surgical trays, which Medicare does not pay separately to practitioners.");

  s = slide("Messages you may see, and what to do", "Working with it");
  tbl(s, [[H("Message"), H("What it means"), H("What to do")],
    ["No scored file yet", "The queue has not been scored", "Ask for the daily extract and scoring"],
    ["Showing the earlier December extract", "The queue is from an older file", "Ask for the daily refresh"],
    ["No … lines match the filters", "Your filters exclude every line in this tab", "Clear a filter or click Reset all"],
    ["No group has flagged lines with these settings", "No group with flags has enough lines", "Lower 'Hide groups with fewer lines than'"],
    ["No lines are flagged with these filters", "No line reaches 0.60 for this selection", "Good news; clear filters to see the whole queue"],
    ["'…' is not available … grouped by facility instead", "The work queue has no such column", "Pick another grouping, or use Tab 2 or 3"],
    ["No matching name found for …", "A name in your question is not in the data", "Check the spelling or pick it in the sidebar"],
    ["Source: keywords · Bedrock unavailable", "Claude could not be reached", "Nothing; use simpler wording if needed"],
    ["Page does not open", "The dashboard is not running", "Ask the maintainer to start it"]],
    { y: 1.45, colW: [4.3, 4.0, 3.8], rowH: 0.52, fontSize: 12.5 });

  s = slide("Handle the data with care", "Working with it",
    "The tables are patient-level: charge IDs, dates, codes and amounts are about real patients' care. Provider names are staff, not patients. CMS NCCI files contain CPT codes (American Medical Association): internal use only.");
  const priv = [["FaLaptopMedical", "Stays on this laptop", "The page and the data never leave this laptop; other computers cannot open it."],
    ["FaFileShield", "Downloads are PHI", "CSV downloads hold line-level data. Share only with staff who need them, through approved channels. Delete when done."],
    ["FaCommentSlash", "Question box", "Claude gets only the words you type, never data. Never type patient names or member IDs."],
    ["FaCopyright", "CMS NCCI files", "They contain CPT codes (© AMA): internal use only."]];
  for (let i = 0; i < 4; i++) {
    const col = i % 2, row = Math.floor(i / 2), x = 0.6 + col * 6.15, y = 1.55 + row * 2.6;
    card(s, x, y, 5.95, 2.35, HEX.lt2, priv[i][1]);
    await iconCircle(s, priv[i][0], x + 0.3, y + 0.35, 0.9, i === 1 ? HEX.accent2 : HEX.accent1, priv[i][1]);
    text(s, priv[i][1], { x: x + 1.45, y: y + 0.35, w: 4.3, h: 0.5, fontSize: 19, bold: true, color: C.text2 });
    text(s, priv[i][2], { x: x + 1.45, y: y + 0.9, w: 4.3, h: 1.3, fontSize: 14 });
  }

  // ============================================================ quick reference
  pres.addSection({ title: "Quick reference" });
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Quick reference" });
  s.addText("Quick reference", { placeholder: "title" });
  const qr = [["localhost:8501", "where the dashboard opens"], ["0.60", "flag threshold · 0.80 = High"], ["3 of 4", "flags really denied (test months)"], ["11", "denial reasons, each with an owner"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.8 + i * 2.98;
    card(s, x, 4.15, 2.78, 1.75, HEX.accent6, `Quick ${i + 1}`);
    text(s, qr[i][0], { x: x + 0.2, y: 4.3, w: 2.4, h: 0.7, fontSize: i === 0 ? 20 : 30, bold: true, color: C.accent3, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, qr[i][1], { x: x + 0.2, y: 5.05, w: 2.4, h: 0.75, fontSize: 14, color: C.background1 });
  }
  text(s, "Questions: ask the analytics team that maintains the dashboard. Full text version: DASHBOARD_USER_MANUAL.md.",
    { x: 0.8, y: 6.3, w: 11.7, h: 0.5, fontSize: 14, color: C.background2 });
  s.addNotes("Keep this slide as a one-page reminder.");

  // ============================================================ what next (same slide as the team deck, 2026-12-17)
  pres.addSection({ title: "What next" });
  s = slide("What next", "What next",
    "Suggested order: underpayment first (money already owed, easy to measure in dollars), then appeal / overturn (the step after the denial model: what to do once a line is denied), then prior authorization (needs scheduling and auth data we do not extract yet). Each one would appear in the dashboard the same way as today's work queue.");
  text(s, "Three more models on the same claims data, the same pipeline and the same work-queue dashboard",
    { x: 0.6, y: 1.2, w: 12.1, h: 0.4, fontSize: 16, italic: true, color: C.accent1 });
  const wn = [
    ["FaScaleBalanced", "Denial appeal / overturn prediction", "After a denial", HEX.accent2, [
      ["Predicts", "For each denied line: the chance an appeal wins and the dollars it would recover"],
      ["Used by", "Denial management / appeals: work the denials worth appealing first"],
      ["Data", "Denials table + later payments on the same charge (paid after a denial = overturned)"],
      ["Reuses", "Stage 2 reasons, the features, the queue layout"]]],
    ["FaMoneyBillTrendUp", "Underpayment / contract variance", "After payment", HEX.accent6, [
      ["Predicts", "The expected payment per payer, code, modifier and units; flags payments well below it"],
      ["Used by", "Payment posting / managed care: send underpaid lines back to the payer"],
      ["Data", "Payments table (already used for the labels); payer fee schedules if available"],
      ["Reuses", "The extract, payer groupings, the dashboard"]]],
    ["FaClipboardCheck", "Prior authorization need", "Before the visit", HEX.accent1, [
      ["Predicts", "Which scheduled services, for which payer, will need an authorization"],
      ["Used by", "Front desk / patient access: get the auth before the service"],
      ["Data", "Denials with the Authorization / referral reason as labels; scheduling and auth records (new extract)"],
      ["Reuses", "The reason labels, payer and code features"]]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1, w = 3.9;
    card(s, x, 1.8, w, 4.25, HEX.lt2, `${wn[i][1]} card`);
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.8, w, h: 0.08, fill: { color: wn[i][3] }, line: { color: wn[i][3] }, objectName: `${wn[i][1]} top edge` });
    await iconCircle(s, wn[i][0], x + 0.25, 2.05, 0.75, wn[i][3], wn[i][1]);
    text(s, wn[i][1], { x: x + 1.15, y: 2.0, w: w - 1.3, h: 0.6, fontSize: 15.5, bold: true, color: C.text2, valign: "middle" });
    text(s, wn[i][2], { x: x + 1.15, y: 2.58, w: w - 1.3, h: 0.3, fontSize: 12, italic: true, color: C.accent5 });
    text(s, wn[i][4].flatMap(([k, v], j) => [
      { text: k + "  ", options: { bold: true, color: C.text2 } },
      { text: v, options: { breakLine: j < wn[i][4].length - 1 } }]),
      { x: x + 0.25, y: 3.05, w: w - 0.45, h: 2.9, fontSize: 12.5, paraSpaceAfter: 7 });
  }
  card(s, 0.6, 6.2, 12.1, 0.62, HEX.dk2, "Pattern card");
  text(s, [{ text: "Same pattern each time: ", options: { bold: true, color: C.accent3 } },
    { text: "score the lines → a work queue with the reason → the team that fixes it. Claim data stays local; only the question goes to Claude.", options: { color: C.background1 } }],
    { x: 0.9, y: 6.2, w: 11.6, h: 0.62, fontSize: 14, valign: "middle" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 6.95, w: 9, h: 0.4, fill: { color: HEX.lt1 }, line: { color: HEX.lt1 }, objectName: "Footer mask" });
  text(s, "Dashboard user guide · ideas for the next models, not on the dashboard yet", { x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent5 });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
