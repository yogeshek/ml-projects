// Claims denial model: data preparation, training, CMS reference data, dashboard and daily workflow (team presentation).
// Slides 2-12: the data-preparation method, shown with the first run (2025 charges, 2026-12-09 extract).
// Later sections: the current runs (Jan 2025 - Nov 2026; v4_ncci in use, v3 fallback, v1 / v2 retired), as of 2026-12-12.
// All numbers are aggregates from claims_denials.py, score_new_charges.py and the scratch/ A/B tests. No patient rows.
// Build: NODE_PATH=<deckbuild>/node_modules node build_deck.js   (build_deck_data_prep_v1.js = the earlier 13-slide deck)
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require("C:/Users/YogeshEkambaramK/.claude/skills/synced/812d1596-f5e4-441c-8b12-fcee09f1a194_219ca4cc-7a3f-433e-899f-f56d5be54d05/pptx/scripts/apply_theme.js");

const OUT = "D:/projects/ML/ml-projects/models/claims_denials/presentation/claims_denials_model.pptx";
const PRES_DIR = "D:/projects/ML/ml-projects/models/claims_denials/presentation/";

const THEME = {
  name: "Denial Data Prep",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EAF2F2",
    accent1: "0F7C80", accent2: "E4572E", accent3: "F2A541", accent4: "4F8A5B",
    accent5: "7A8B91", accent6: "2F5D73", hlink: "0F7C80", folHlink: "2F5D73",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                       // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Claims denial model: data, training, CMS reference data and dashboard";
pres.author = "Claims denial model";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.7,
        fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.2,
        fontSize: 20, color: C.background2, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.8, w: 11.7, h: 1.0,
        fontSize: 40, bold: true, color: C.background1, valign: "middle", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9,
        fontSize: 32, bold: true, color: C.text2, valign: "middle" }, text: "" } },
    { text: { text: "Claims denial model", options: { x: 0.6, y: 7.0, w: 6, h: 0.3,
        fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

pres.defineSlideMaster({                           // full-slide picture (the workflow diagrams carry their own title)
  title: "IMAGE",
  background: { color: HEX.lt1 },
  objects: [],
});

// ---------------------------------------------------------------- helpers
async function icon(name, hex = "FFFFFF") {
  if (!fa[name]) throw new Error("unknown icon " + name);
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + hex, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
async function iconCircle(slide, name, x, y, d, fill, label) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: label + " circle" });
  const pad = d * 0.24;
  slide.addImage({ data: await icon(name), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, altText: label, objectName: label + " icon" });
}
function card(slide, x, y, w, h, fill, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
}
function text(slide, t, opts) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1 }, opts));
}
const fmt = (n) => n.toLocaleString("en-US");

(async () => {
  // ============================================================ 1. title
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  s.addText("Predicting charge-line denials before billing", { placeholder: "title" });
  s.addText("Data preparation · training · CMS reference data · dashboard · daily workflow", { placeholder: "body" });
  s.addNotes("Agenda: 1) how the data is prepared and labelled (shown with the first 2025 run), 2) the current runs: scored at posting, trained on Jan 2025 - Nov 2026, 3) the two models and their results on unseen months, 4) the CMS reference files: what they are, how and where they are used, 5) the dashboard, 6) how it runs every day. All numbers are aggregates; no patient rows.");

  // ============================================================ 2. goal + golden rule
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("The model scores a charge line when it is posted, before billing", { placeholder: "title" });
  const stages = [
    ["FaGaugeHigh", "Stage 1 · Will this line be denied?", "A probability from 0 to 1 for every new charge line. Lines at 0.60 or more go to a review queue."],
    ["FaMagnifyingGlass", "Stage 2 · If so, why?", "The likely root cause out of 11 classes (bundling, COB, missing information, timely filing, …) and who fixes it."],
  ];
  for (let i = 0; i < 2; i++) {
    const x = 0.6 + i * 6.15;
    card(s, x, 1.55, 5.95, 2.6, HEX.lt2, `Stage ${i + 1} card`);
    await iconCircle(s, stages[i][0], x + 0.35, 1.85, 0.8, HEX.accent1, `Stage ${i + 1}`);
    text(s, stages[i][1], { x: x + 1.4, y: 1.9, w: 4.3, h: 0.7, fontSize: 20, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    text(s, stages[i][2], { x: x + 1.4, y: 2.65, w: 4.3, h: 1.3, fontSize: 15 });
  }
  card(s, 0.6, 4.5, 12.1, 2.1, HEX.dk2, "Golden rule card");
  await iconCircle(s, "FaClock", 1.0, 5.05, 1.0, HEX.accent3, "Golden rule");
  text(s, "The rule behind every data decision", { x: 2.35, y: 4.8, w: 10, h: 0.5, fontSize: 16, color: C.accent3, bold: true });
  text(s, "Use only what is known when the line is posted, and learn only from lines whose outcome is known.",
    { x: 2.35, y: 5.3, w: 10, h: 1.1, fontSize: 22, color: C.background1, fontFace: THEME.headFontFace });
  s.addNotes("Two stages. Stage 1 is the risk score you will see in the work queue; Stage 2 explains the likely reason. Keep the golden rule in mind: each removal or relabel in the next slides follows from it.");

  // ============================================================ 3. sources
  pres.addSection({ title: "Data preparation (first run)" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("Three Snowflake tables, joined on the charge line", { placeholder: "title" });
  const src = [
    ["FaFileInvoiceDollar", "CLAIMS__CHARGES", "One row per charge line", "Codes, modifiers, diagnoses, providers, facility, payer, dates, fees", "→ the model inputs"],
    ["FaBan", "CLAIMS__DENIALS", "Every denial of a line", "The initial denial: category, reason codes, message, date", "→ the label (denied or not)"],
    ["FaMoneyBillWave", "CLAIMS__PAYMENTS", "Every payment and adjustment", "Did an insurer answer? When was the first payment? Was the charge voided?", "→ label checks and exclusions"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.55, 3.9, 4.0, HEX.lt2, `${src[i][1]} card`);
    await iconCircle(s, src[i][0], x + 0.3, 1.85, 0.8, i === 0 ? HEX.accent1 : i === 1 ? HEX.accent2 : HEX.accent4, src[i][1]);
    text(s, src[i][1], { x: x + 0.3, y: 2.85, w: 3.4, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    text(s, src[i][2], { x: x + 0.3, y: 3.3, w: 3.4, h: 0.4, fontSize: 15, italic: true, color: C.accent6 });
    text(s, src[i][3], { x: x + 0.3, y: 3.8, w: 3.4, h: 1.0, fontSize: 14 });
    text(s, src[i][4], { x: x + 0.3, y: 4.9, w: 3.4, h: 0.4, fontSize: 15, bold: true, color: C.accent1 });
  }
  text(s, [
    { text: "Result: ", options: { bold: true, color: C.text2 } },
    { text: "data/charges_2025.csv · 1,055,398 charge lines from CHARGE_YEAR 2025 · 76 columns (11 of them label or filter-only, never model inputs)" },
  ], { x: 0.6, y: 5.9, w: 12.1, h: 0.6, fontSize: 16 });
  s.addNotes("CHARGE_YEAR is the year the charge was created or processed, not the date of service. The query is in input_data_train.sql; the column reference is charges_2025.md.");

  // ============================================================ 4. funnel
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("From 1.3 million charges to 444,257 training lines", { placeholder: "title" });
  const funnel = [
    ["All 2025 charges", 1315280], ["Outcome known (extract)", 1055398], ["Real procedure with a diagnosis", 1049804],
    ["Charge above $0", 447706], ["Valid dates, Jan 2025 – Jan 2026", 445949], ["Insured (Self Pay removed)", 444257],
  ];
  s.addChart(pres.charts.BAR, [{ name: "Charge lines", labels: funnel.map((f) => f[0]), values: funnel.map((f) => f[1]) }], {
    x: 0.6, y: 1.45, w: 8.0, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin",
    chartColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0",
    dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, valAxisMaxVal: 1600000,
    showLegend: false, showTitle: false, barGapWidthPct: 45,
  });
  card(s, 9.0, 1.6, 3.7, 2.4, HEX.lt2, "Biggest cut card");
  text(s, "602,098", { x: 9.3, y: 1.8, w: 3.2, h: 0.8, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
  text(s, "$0 lines removed: the biggest cut. Almost all are quality-reporting codes that are never paid.", { x: 9.3, y: 2.65, w: 3.2, h: 1.2, fontSize: 14 });
  card(s, 9.0, 4.25, 3.7, 2.4, HEX.lt2, "Outcome card");
  text(s, "259,880", { x: 9.3, y: 4.45, w: 3.2, h: 0.8, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
  text(s, "removed in the SQL: voided charges and charges with no known outcome.", { x: 9.3, y: 5.3, w: 3.2, h: 1.2, fontSize: 14 });
  s.addNotes("Read top to bottom. The next two slides explain each step: first the SQL, then the Python scope filters. 259,880 = 71,167 void + 188,712 outcome unknown + 1 placeholder (Dec 3 extract); the 9 Dec re-extract has 2 lines fewer.");

  // ============================================================ 5. SQL exclusions
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("In the SQL: learn only from lines with a known outcome", { placeholder: "title" });
  const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: HEX.dk2 } } });
  const sqlRows = [
    [H("Removed"), H("Charges"), H("Why")],
    ["Voided charges", "71,167", "Voided in the system, never adjudicated"],
    ["Outcome unknown", "188,712", "No denial and no insurance response. 98% are $0 informational lines; the rest are still pending, so we cannot tell paid from denied"],
    ["Placeholder charge", "1", "One CHARGE_ID that holds 3.7 million unapplied (no-insurance) transactions"],
    ["Duplicate rows", "442 rows", "Same CHARGE_ID twice: keep the earliest row"],
  ];
  s.addTable(sqlRows, {
    x: 0.6, y: 1.5, w: 12.1, colW: [2.6, 1.6, 7.9], fontSize: 15, color: C.text1, valign: "middle",
    border: { type: "solid", pt: 0.75, color: HEX.lt2 }, rowH: [0.5, 0.6, 0.95, 0.6, 0.6], margin: 0.08,
    fill: { color: HEX.lt1 },
  });
  card(s, 0.6, 5.2, 12.1, 1.45, HEX.lt2, "Label meaning card");
  await iconCircle(s, "FaCircleCheck", 0.9, 5.45, 0.9, HEX.accent4, "Label 0");
  text(s, [
    { text: "So \"not denied\" really means: ", options: { bold: true, color: C.text2 } },
    { text: "the insurer processed the line without denying it, not \"not denied yet\". 2025 charges have had about a year to be processed." },
  ], { x: 2.1, y: 5.45, w: 10.3, h: 1.0, fontSize: 17, valign: "middle" });
  s.addNotes("Counting the pending lines as paid would add false zeros: some of them will still be denied. Only 3,164 lines above $0 were still open, under 1% of the scope.");

  // ============================================================ 6. Python scope filters
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("In Python: keep only the lines the model should score", { placeholder: "title" });
  const pyRows = [
    [H("Filter"), H("Lines removed"), H("Why")],
    ["Non-procedure codes (CAP, COPAY, BONUS, …)", "5,274", "Accounting entries, not services on a claim"],
    ["No primary diagnosis", "320", "Not a real claim line (0.02% denied)"],
    [{ text: "$0 charges", options: { bold: true } }, { text: "602,098", options: { bold: true, color: C.accent2 } },
      "Quality-reporting codes (MIPS, e.g. G8427, 3074F) that are never paid; their \"denials\" are informational remarks"],
    ["Billed before the date of service", "1,538", "Impossible dates: data error"],
    ["Submitted outside Jan 2025 – Jan 2026", "219", "Too few lines in Feb–Mar 2026"],
    ["Self Pay", "1,692", "No insurer, so no payer denial"],
  ];
  s.addTable(pyRows, {
    x: 0.6, y: 1.5, w: 12.1, colW: [4.2, 1.9, 6.0], fontSize: 15, color: C.text1, valign: "middle",
    border: { type: "solid", pt: 0.75, color: HEX.lt2 }, rowH: [0.5, 0.55, 0.55, 0.85, 0.55, 0.55, 0.55], margin: 0.08,
    fill: { color: HEX.lt1 },
  });
  text(s, [
    { text: "Submission date ", options: { bold: true, color: C.text2 } },
    { text: "= the later of the first billed date and the charge processing date (a line cannot be billed before it exists). It drives the date filter and the time split." },
  ], { x: 0.6, y: 5.85, w: 12.1, h: 0.8, fontSize: 15 });
  s.addNotes("The $0 filter removed 57% of the extract. Those lines would have taught the model that quality codes are 'denied' with remark codes like N620, which is not a payer denial.");

  // ============================================================ 7. target
  
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("Not every denial in the data is a real denial", { placeholder: "title" });
  const steps = [
    ["123,072", "denials on in-scope lines", HEX.dk2, C.background1],
    ["− 54,912", "expected adjustments only, not problems", HEX.lt2, C.accent2],
    ["− 13,956", "first denial came after an insurance payment", HEX.lt2, C.accent2],
    ["54,192", "real denials used for training (12.2% of lines)", HEX.accent1, C.background1],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.6, 2.8, 2.3, steps[i][2], `Target step ${i + 1}`);
    const dark = i === 0 || i === 3;
    text(s, steps[i][0], { x: x + 0.2, y: 1.85, w: 2.4, h: 0.8, fontSize: 34, bold: true, color: steps[i][3], fontFace: THEME.headFontFace, align: "center" });
    text(s, steps[i][1], { x: x + 0.2, y: 2.75, w: 2.4, h: 1.0, fontSize: 14, color: dark ? C.background1 : C.text1, align: "center" });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.83, y: 2.55, w: 0.24, h: 0.4, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Arrow ${i + 1}` });
  }
  text(s, "Expected adjustments (relabelled to not denied)", { x: 0.6, y: 4.25, w: 7, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const codes = [["CO45", "Contractual write-off"], ["CO24", "Capitation"], ["CO23 · OA23", "Prior payer already adjudicated"],
    ["PR1–3", "Patient deductible / coinsurance / copay"], ["CO246", "Reporting-only code"]];
  for (let i = 0; i < codes.length; i++) {
    const x = 0.6 + i * 2.45;
    card(s, x, 4.8, 2.3, 1.2, HEX.lt2, `Code ${codes[i][0]}`);
    text(s, codes[i][0], { x: x + 0.15, y: 4.92, w: 2.0, h: 0.4, fontSize: 17, bold: true, color: C.accent1 });
    text(s, codes[i][1], { x: x + 0.15, y: 5.35, w: 2.0, h: 0.6, fontSize: 13 });
  }
  text(s, "Kept as denied: remark-only or no-code messages on lines above $0. The final count also excludes 12 denials on Self Pay lines (removed by the scope filter).",
    { x: 0.6, y: 6.25, w: 12.1, h: 0.5, fontSize: 13, italic: true, color: C.accent5 });
  s.addNotes("A denial row whose only reason codes are expected adjustments is the payer applying the contract, not rejecting the line. The after-payment rule is on the next slide.");

  // ============================================================ 8. denial after payment
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("A denial that comes after a payment is not a denial", { placeholder: "title" });
  const after = [["COB / wrong payer", 74.1], ["Duplicate", 64.2], ["Eligibility / coverage", 54.6], ["Coding", 36.5],
    ["Missing information", 27.1], ["Authorization / referral", 23.9], ["Non-covered / benefit limit", 11.8], ["Timely filing", 9.2], ["Bundling / inclusive", 9.1]];
  s.addChart(pres.charts.BAR, [{ name: "Share of denials that came after a payment", labels: after.map((a) => a[0]), values: after.map((a) => a[1] / 100) }], {
    x: 0.6, y: 1.45, w: 6.6, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin",
    chartColors: [HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
    dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, valAxisMaxVal: 0.9,
    showLegend: false, showTitle: true, title: "Share of each root cause's denials that came after a payment (first check, approximate)",
    titleFontSize: 13, titleColor: HEX.dk1, titleFontFace: "+mn-lt", barGapWidthPct: 40,
  });
  const why = [
    ["FaCodeBranch", "What happened", "The primary paid, then the secondary answered \"other coverage\" (COB), or a second copy was rejected about 11 days after payment (Duplicate)."],
    ["FaClock", "Why it is noise", "Nothing about the line caused it, and it cannot be seen before the first submission."],
    ["FaScaleBalanced", "The rule", "First insurance payment above $0 earlier than the first denial → not denied. Patient copays do not count. Same day stays denied."],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.55 + i * 1.75;
    await iconCircle(s, why[i][0], 7.6, y, 0.7, HEX.accent1, why[i][1]);
    text(s, why[i][1], { x: 8.5, y: y - 0.02, w: 4.2, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, why[i][2], { x: 8.5, y: y + 0.4, w: 4.2, h: 1.2, fontSize: 14 });
  }
  s.addNotes("Shares are from the first label check, before the relabel. Using the first real insurance payment, not the first transaction of any kind, mattered: the rough date would have relabelled 24,134 lines; the precise one relabels 13,956. The other 10,000 had only a $0 or adjustment response before the denial and correctly stay denied.");

  // ============================================================ 9. leakage + privacy
  
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("Only facts known before submission go into the model", { placeholder: "title" });
  const cols = [
    ["FaTriangleExclamation", HEX.accent2, "Left out: leakage", [
      "Payments, adjustments, balances: known only after the payer answers",
      "Last billed date: rebilling usually happens because of a denial",
      "Current claim status: filter only, never an input",
      "All label columns (denial category, dates, amounts paid)"]],
    ["FaUserShield", HEX.accent6, "Left out: privacy", [
      "Patient name and date of birth (age is kept)",
      "Member and external IDs",
      "Line-level data stays on the laptop; only aggregates are shared"]],
    ["FaCircleQuestion", HEX.accent3, "Left out: meaning unclear", [
      "MODIFIER_IMPACT, MEV_MOD_IMPACT, CLAIM_FILING_DAYS",
      "Could be calculated after payment: excluded until confirmed"]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.55, 3.9, 4.3, HEX.lt2, `${cols[i][2]} card`);
    await iconCircle(s, cols[i][0], x + 0.3, 1.85, 0.75, cols[i][1], cols[i][2]);
    text(s, cols[i][2], { x: x + 1.2, y: 1.95, w: 2.6, h: 0.6, fontSize: 18, bold: true, color: C.text2, valign: "middle" });
    s.addText(cols[i][3].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < cols[i][3].length - 1 } })),
      { x: x + 0.3, y: 2.85, w: 3.35, h: 2.8, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 8 });
  }
  text(s, [
    { text: "Rule of thumb: ", options: { bold: true, color: C.text2 } },
    { text: "if a column is filled only after the payer answers, it cannot be a model input." },
  ], { x: 0.6, y: 6.1, w: 12.1, h: 0.5, fontSize: 16 });
  s.addNotes("Leakage is the main risk in denial models: a column that is only filled after adjudication makes the model look great in testing and useless in real time.");

  // ============================================================ 10. time split
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("Split by time, the way the model will be used", { placeholder: "title" });
  const parts = [
    ["Train", "Jan – Aug 2025", 278908, "11.3%", HEX.accent1, "Models learn here"],
    ["Validation", "Sep – Oct 2025", 75370, "13.0%", HEX.accent6, "Choose model and threshold"],
    ["Test", "Nov 2025 – Jan 2026", 89979, "14.4%", HEX.dk2, "Checked once, at the end"],
  ];
  const total = 444257, span = 12.1, minW = 3.1;
  const raw = parts.map((p) => (p[2] / total) * span);
  const small = raw.map((r) => r < minW);
  const rest = span - minW * small.filter(Boolean).length;
  const bigSum = raw.filter((r, k) => !small[k]).reduce((a, b) => a + b, 0);
  const widths = raw.map((r, k) => (small[k] ? minW : (r / bigSum) * rest));
  let px = 0.6;
  for (let k = 0; k < parts.length; k++) {
    const p = parts[k], w = widths[k];
    card(s, px, 1.6, w - 0.1, 2.2, p[4], `${p[0]} block`);
    text(s, p[0], { x: px + 0.25, y: 1.8, w: w - 0.5, h: 0.5, fontSize: 22, bold: true, color: C.background1, fontFace: THEME.headFontFace });
    text(s, p[1], { x: px + 0.25, y: 2.3, w: w - 0.5, h: 0.4, fontSize: 15, color: C.background2 });
    text(s, `${fmt(p[2])} lines · ${p[3]} denied`, { x: px + 0.25, y: 2.8, w: w - 0.5, h: 0.4, fontSize: 15, bold: true, color: C.background1 });
    text(s, p[5], { x: px + 0.25, y: 3.25, w: w - 0.5, h: 0.4, fontSize: 14, italic: true, color: C.background2 });
    px += w;
  }
  const splitPts = [
    ["FaLayerGroup", "Whole visits stay together", "All lines of an encounter go to the part of its earliest submission month, so no visit is split between train and test."],
    ["FaArrowTrendUp", "Denials rise over time", "11.3% → 13.0% → 14.4%. A random split would hide this; the threshold is chosen on validation, not train."],
    ["FaLock", "Test stays closed", "Nov – Jan is used once, after every choice is made, to report honest results."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    await iconCircle(s, splitPts[i][0], x, 4.3, 0.7, HEX.accent3, splitPts[i][1]);
    text(s, splitPts[i][1], { x: x + 0.9, y: 4.32, w: 3.0, h: 0.65, fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, splitPts[i][2], { x: x, y: 5.15, w: 3.85, h: 1.5, fontSize: 14 });
  }
  s.addNotes("This mimics real use: train on the past, predict the future. Block widths roughly follow the line counts (train 62.8%, validation 17.0%, test 20.3%).");

  // ============================================================ 11. columns
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("From 76 extracted columns to 48 model inputs", { placeholder: "title" });
  const chips = [["76", "columns in the extract"], ["61", "candidate inputs after removing keys, labels and filters"], ["48", "model inputs after cleanup and new features"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.2;
    card(s, x, 1.5, 3.7, 1.3, i === 2 ? HEX.accent1 : HEX.lt2, `Column count ${i + 1}`);
    text(s, chips[i][0], { x: x + 0.25, y: 1.62, w: 1.1, h: 1.0, fontSize: 40, bold: true, color: i === 2 ? C.background1 : C.text2, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, chips[i][1], { x: x + 1.4, y: 1.62, w: 2.15, h: 1.0, fontSize: 13, color: i === 2 ? C.background1 : C.text1, valign: "middle" });
    if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 3.825, y: 1.95, w: 0.25, h: 0.4, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Column arrow ${i + 1}` });
  }
  const colCards = [
    ["Dropped as redundant (12)", HEX.accent2, ["Three RVU columns are identical; RVU ≈ Medicare fee (ρ 0.80)", "Payer IPA ≈ payer subgrouping (V 0.99)", "Specialty ≈ specialty group; SNF flag = place of service 31", "Tax ID ≈ provider group; created date = processing date"]],
    ["Dropped as empty or constant", HEX.accent5, ["Billing source (one value) and modifiers 3 and 4", "Diagnoses 5–12 (kept as a count)", "Secondary insurance name (kept as a flag + subgrouping)"]],
    ["Added: 26 new features", HEX.accent4, ["Timing: days to submit, days left before the filing limit", "Claim context: lines on the claim, total charges, same code repeated", "Earlier copies of the same service; counts of diagnoses and modifiers"]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.2;
    card(s, x, 3.15, 3.7, 3.5, HEX.lt2, `${colCards[i][0]} card`);
    text(s, colCards[i][0], { x: x + 0.25, y: 3.3, w: 3.4, h: 0.5, fontSize: 17, bold: true, color: C.text2 });
    s.addText(colCards[i][2].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < colCards[i][2].length - 1 } })),
      { x: x + 0.25, y: 3.9, w: 3.25, h: 2.6, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 6 });
  }
  s.addNotes("Redundancy checks used Spearman correlation for numbers and Cramer's V for categories (Step 6). The 48 inputs become 121 numeric features after encoding; CatBoost uses the raw codes directly.");

  // ============================================================ 12. missing values + outliers
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data preparation (first run)" });
  s.addText("Gaps and outliers: learned on training months only", { placeholder: "title" });
  const fixes = [
    ["FaBan", "Not applicable → \"NONE\"", "No modifier, no secondary payer, no second diagnosis: an empty value is information, so it becomes its own category with a flag."],
    ["FaChartLine", "Filled from training data", "Patient age: training median (67). Filing-limit days: the plan's usual value."],
    ["FaRulerHorizontal", "Capped at the 99.9th percentile", "Units 90 · charges $3,195 · Medicare fee $1,660 · Medi-Cal fee $299. Genuine expensive procedures stay in."],
    ["FaWandMagicSparkles", "Skewed money on a log scale", "Charges and fees are heavily skewed; log scale keeps a few large lines from dominating."],
  ];
  for (let i = 0; i < 4; i++) {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 6.15, y = 1.55 + row * 2.45;
    card(s, x, y, 5.95, 2.2, HEX.lt2, `${fixes[i][1]} card`);
    await iconCircle(s, fixes[i][0], x + 0.3, y + 0.3, 0.75, HEX.accent1, fixes[i][1]);
    text(s, fixes[i][1], { x: x + 1.3, y: y + 0.3, w: 4.4, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
    text(s, fixes[i][2], { x: x + 1.3, y: y + 0.85, w: 4.4, h: 1.2, fontSize: 14 });
  }
  s.addNotes("Everything that is learned (medians, caps, encodings) is fitted on the training months and applied unchanged to validation and test. Otherwise future information leaks back into training.");

  // ================================================================================================ helpers (new)
  const tbl = (slide, rows, opts) => slide.addTable(rows, Object.assign({
    x: 0.6, y: 1.5, w: 12.1, fontSize: 14, color: C.text1, valign: "middle", margin: 0.07,
    border: { type: "solid", pt: 0.75, color: HEX.lt2 }, fill: { color: HEX.lt1 },
  }, opts));
  const bul = (slide, items, opts) => slide.addText(
    items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })),
    Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1, paraSpaceAfter: 6 }, opts));
  const divider = (title, body, section, notes) => {
    pres.addSection({ title: section });
    const d = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
    d.addText(title, { placeholder: "title" });
    d.addText(body, { placeholder: "body" });
    d.addNotes(notes);
  };
  const B = (t) => ({ text: t, options: { bold: true } });
  const HL = (t) => ({ text: t, options: { bold: true, color: C.accent1 } });
  const chartStyle = (extra) => Object.assign({
    dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    titleFontSize: 13, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
  }, extra);
  const statCard = (slide, x, y, w, h, value, label, fill, valueColor, labelColor, name) => {
    card(slide, x, y, w, h, fill, name);
    text(slide, value, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.75, fontSize: 32, bold: true, color: valueColor, fontFace: THEME.headFontFace });
    text(slide, label, { x: x + 0.2, y: y + 0.9, w: w - 0.4, h: h - 1.0, fontSize: 13, color: labelColor });
  };

  // ================================================================================================ CURRENT RUNS
  divider("From the first run to the model in use",
    "Four runs, each kept in its own folder · trained on Jan 2025 – Nov 2026 · scored at posting, before billing",
    "Current model runs",
    "The data-preparation rules you just saw are unchanged. What changed: more months of data, the moment of scoring (posting instead of billing), and new inputs from CMS reference files.");

  // ---------------------------------------------------------------- runs timeline
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Current model runs" });
  s.addText("Four runs so far; v4 with the CMS NCCI inputs is in use", { placeholder: "title" });
  const runs = [
    ["v1 · original", "2025 charges", "Scored at billing. First results: test PR-AUC 0.690", HEX.accent5, "Retired"],
    ["v2_2026nov", "Jan 2025 – Nov 2026", "Scored at billing. Simulates the real use: train on the past, score Dec 2026", HEX.accent6, "Retired"],
    ["v3_posting", "Jan 2025 – Nov 2026", "Scored at posting, before billing: no billed date, no claim ID", HEX.accent6, "Fallback"],
    ["v4_ncci", "Jan 2025 – Nov 2026", "v3 + 6 inputs from the CMS NCCI files (bundling, unit limits). Trained 12 Dec 2026", HEX.accent1, "In use"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.9, 2.75, runs[i][3], `Run ${runs[i][0]}`);
    text(s, runs[i][0], { x: x + 0.2, y: 1.65, w: 2.5, h: 0.45, fontSize: 19, bold: true, color: C.background1, fontFace: THEME.headFontFace });
    text(s, runs[i][1], { x: x + 0.2, y: 2.12, w: 2.5, h: 0.35, fontSize: 14, bold: true, color: C.background1 });
    text(s, runs[i][2], { x: x + 0.2, y: 2.55, w: 2.5, h: 1.05, fontSize: 13.5, color: C.background1 });
    card(s, x + 0.2, 3.7, 2.5, 0.38, HEX.lt1, `Run status ${i + 1}`);
    text(s, runs[i][4], { x: x + 0.2, y: 3.7, w: 2.5, h: 0.38, fontSize: 13, bold: true, color: C.text2, align: "center", valign: "middle" });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.92, y: 2.7, w: 0.14, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Run arrow ${i + 1}` });
  }
  text(s, "Data used by v2, v3 and v4 (charges posted Jan 2025 – Nov 2026, above $0)", { x: 0.6, y: 4.5, w: 12.1, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  const runStats = [["869,132", "lines extracted from Snowflake (extract_data.py)"], ["862,328", "insured lines in scope after the Step 1 and Self Pay rules"],
    ["14.5%", "really denied, after removing 85,828 expected adjustments and 26,664 denials after payment"],
    ["668k · 87k · 108k", "train Jan 2025 – Jun 2026 · validation Jul – Aug · test Sep – Nov 2026"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 5.0, 2.9, 1.65, HEX.lt2, `Run data ${i + 1}`);
    text(s, runStats[i][0], { x: x + 0.2, y: 5.1, w: 2.5, h: 0.55, fontSize: i === 3 ? 20 : 24, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, runStats[i][1], { x: x + 0.2, y: 5.7, w: 2.5, h: 0.9, fontSize: 12.5 });
  }
  s.addNotes("DENIAL_TAG selects the run; each one writes to artifacts/<tag>/ and figures/<tag>/, so nothing is overwritten. v4_ncci is the one model in use (trained 2026-12-12): the work queue and the history tabs all use it. v3 is kept as a fallback because it needs no CMS files; v1 and v2 were retired and their files deleted on 2026-12-12. Train / validation / test sizes are the same for v3 and v4 (lines after the Self Pay rule).");

  // ---------------------------------------------------------------- posting vs billing
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Current model runs" });
  s.addText("Scored at posting: nothing created at billing goes in", { placeholder: "title" });
  tbl(s, [
    [H("Input"), H("v1 / v2: scored at billing"), H("v3 / v4: scored at posting")],
    [B("Moment of scoring"), "Later of first billed date and posting date", { text: "Posting date (CHARGE_PROCESS_DATE)", options: { bold: true, color: C.accent1 } }],
    [B("Timing inputs"), "Days from service to billing; days left to file at billing", "Days from service to posting; filing room at posting"],
    [B("Claim context"), "Whole claim (CLAIM_ID): lines, total charges, distinct codes", "The visit (encounter), counting only lines posted on or before this one"],
    [B("Train / test split"), "Encounter's first billing month", "Encounter's first posting month"],
    [B("Billed date"), "Model input", "Only for the data check \"billed before service\" and to check outcomes later"],
  ], { w: 8.2, colW: [1.9, 3.1, 3.2], rowH: [0.45, 0.7, 0.75, 0.85, 0.6, 0.85] });
  card(s, 9.1, 1.5, 3.6, 2.4, HEX.dk2, "Why card");
  text(s, "Why", { x: 9.35, y: 1.65, w: 3.1, h: 0.4, fontSize: 17, bold: true, color: C.accent3 });
  text(s, "Only 0.1% of unbilled lines have a claim ID (94% of billed lines do), so v2 scored new lines with inputs they don't have yet.",
    { x: 9.35, y: 2.1, w: 3.1, h: 1.7, fontSize: 14, color: C.background1 });
  card(s, 9.1, 4.1, 3.6, 2.6, HEX.lt2, "Cost card");
  text(s, "Cost of the change", { x: 9.35, y: 4.25, w: 3.1, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  text(s, "0.554 → 0.545", { x: 9.35, y: 4.7, w: 3.1, h: 0.6, fontSize: 28, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, "Test PR-AUC, v2 vs v3. Removing billing-time inputs costs very little, and the scores now match how the model is used.",
    { x: 9.35, y: 5.35, w: 3.1, h: 1.3, fontSize: 13 });
  s.addNotes("User decision 2026-12-10: 'we are going to classify the charges even before it is billed'. The service-to-posting gap is a median of 9 days in training and 8 days in December, so new lines now look like the training lines. Posting to billing is usually short: median 7 days, 90% within 14.");

  // ================================================================================================ TRAINING
  divider("Training: two stages, two models each",
    "Stage 1: will the line be denied? · Stage 2: if so, which root cause? · both are an average of CatBoost and a random forest",
    "Training",
    "This section: how the models were chosen, how they do on months they never saw, the threshold, and what each scored line gets.");

  // ---------------------------------------------------------------- architecture
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("From a charge line to a risk, a reason and an owner", { placeholder: "title" });
  const flow = [
    ["FaFileInvoiceDollar", "Charge line at posting", "54 inputs (48 + 6 CMS NCCI): codes, modifiers, diagnoses, payer, provider, facility, fees, timing, visit context", HEX.accent6],
    ["FaGaugeHigh", "Stage 1 · risk", "CatBoost (1,324 trees, depth 8, raw codes) + random forest (300 trees). Average = risk 0 to 1", HEX.accent1],
    ["FaFlag", "Flag", "Risk ≥ 0.60 → review queue. High band ≥ 0.80", HEX.accent2],
    ["FaMagnifyingGlass", "Stage 2 · reason", "CatBoost multi-class (600 iterations) + balanced random forest → top 3 of 11 root causes", HEX.accent3],
    ["FaUserGear", "Owner + drivers", "Who fixes it (from the class) and the 3 inputs that raised the risk most (SHAP)", HEX.accent4],
  ];
  for (let i = 0; i < 5; i++) {
    const x = 0.6 + i * 2.47;
    card(s, x, 1.55, 2.27, 3.55, HEX.lt2, `${flow[i][1]} card`);
    await iconCircle(s, flow[i][0], x + 0.73, 1.8, 0.8, flow[i][3], flow[i][1]);
    text(s, flow[i][1], { x: x + 0.15, y: 2.75, w: 1.97, h: 0.6, fontSize: 16, bold: true, color: C.text2, align: "center" });
    text(s, flow[i][2], { x: x + 0.15, y: 3.4, w: 1.97, h: 1.6, fontSize: 13, align: "center" });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.29, y: 3.15, w: 0.16, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Flow arrow ${i + 1}` });
  }
  card(s, 0.6, 5.35, 5.95, 1.35, HEX.dk2, "Stage 1 learns card");
  text(s, [{ text: "Stage 1 learns from ", options: { color: C.background2 } }, { text: "all lines", options: { bold: true, color: C.accent3 } },
    { text: " with a known outcome: denied or not (14.5% denied).", options: { color: C.background2 } }], { x: 0.85, y: 5.5, w: 5.5, h: 1.05, fontSize: 15, valign: "middle" });
  card(s, 6.75, 5.35, 5.95, 1.35, HEX.dk2, "Stage 2 learns card");
  text(s, [{ text: "Stage 2 learns from ", options: { color: C.background2 } }, { text: "denied lines only", options: { bold: true, color: C.accent3 } },
    { text: " (125,216): the class comes from the line's reason code (CARC).", options: { color: C.background2 } }], { x: 7.0, y: 5.5, w: 5.5, h: 1.05, fontSize: 15, valign: "middle" });
  s.addNotes("Why two models in each stage: CatBoost reads the codes as text and learns combinations (payer x code x modifier); the random forest makes different mistakes, so the average is better than either one. Stage 2 runs on every line, but its answer matters for flagged lines.");

  // ---------------------------------------------------------------- model comparison
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("CatBoost + random forest won a fair comparison", { placeholder: "title" });
  const cmp = [["Dummy (guess)", 0.169], ["Logistic regression", 0.471], ["Neural net (MLP)", 0.601], ["LightGBM", 0.668], ["XGBoost", 0.669],
    ["Random forest", 0.681], ["CatBoost", 0.697], ["CatBoost + random forest", 0.709]];
  s.addChart(pres.charts.BAR, [{ name: "Validation PR-AUC", labels: cmp.map((c) => c[0]), values: cmp.map((c) => c[1]) }], chartStyle({
    x: 0.6, y: 1.45, w: 7.4, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMaxVal: 0.85, valAxisMinVal: 0,
    showLegend: false, showTitle: true, title: "Validation PR-AUC (first run; higher is better, a random guess = 0.169)", barGapWidthPct: 40,
  }));
  const cmpPts = [
    ["FaScaleBalanced", "Fair test", "Time-ordered folds and a separate validation period: no model saw the months it was scored on."],
    ["FaCodeMerge", "Why the pair wins", "CatBoost reads codes as text and combines them; the forest makes different mistakes. Averaging adds +0.012."],
    ["FaCircleInfo", "PR-AUC", "Precision-recall area: the right score when only 1 line in 7 is denied. Accuracy would look high for a model that flags nothing."],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.55 + i * 1.75;
    await iconCircle(s, cmpPts[i][0], 8.35, y, 0.7, HEX.accent1, cmpPts[i][1]);
    text(s, cmpPts[i][1], { x: 9.25, y: y - 0.02, w: 3.45, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
    text(s, cmpPts[i][2], { x: 9.25, y: y + 0.4, w: 3.45, h: 1.25, fontSize: 13.5 });
  }
  s.addNotes("Settings were tuned with RandomizedSearchCV on time-ordered folds (Step 12) and are reused by every later run. Combining LightGBM or XGBoost with the pair did not help. Adding a payer x procedure-code rate also added nothing: the trees already combine payer and code.");

  // ---------------------------------------------------------------- stage 1 results
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("Stage 1 on months it never saw (v4)", { placeholder: "title" });
  const s1 = [["0.708", "validation PR-AUC (Jul – Aug 2026, 19.5% denied)"], ["0.547", "test PR-AUC (Sep – Nov 2026, 17.3% denied)"],
    ["0.847", "test ROC-AUC: ranks a denied line above a paid one 85% of the time"], ["73%", "precision at 0.60 on test: about three of four flagged lines were denied"]];
  for (let i = 0; i < 4; i++) statCard(s, 0.6 + i * 3.08, 1.5, 2.9, 1.75, s1[i][0], s1[i][1], i === 3 ? HEX.accent1 : HEX.lt2,
    i === 3 ? C.background1 : C.accent1, i === 3 ? C.background1 : C.text1, `Stage 1 stat ${i + 1}`);
  s.addChart(pres.charts.BAR, [{ name: "Test PR-AUC", labels: ["Sep 2026", "Oct 2026", "Nov 2026"], values: [0.629, 0.512, 0.473] }], chartStyle({
    x: 0.6, y: 3.5, w: 5.6, h: 3.25, barDir: "col", chartColors: [HEX.accent6], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.000", valAxisMaxVal: 0.8, valAxisMinVal: 0, showLegend: false, showTitle: true, title: "Test PR-AUC by month", barGapWidthPct: 60,
  }));
  card(s, 6.5, 3.55, 6.2, 3.15, HEX.lt2, "Drift card");
  await iconCircle(s, "FaArrowTrendDown", 6.8, 3.8, 0.7, HEX.accent2, "Drift");
  text(s, "Scores fall month by month: two reasons", { x: 7.7, y: 3.85, w: 4.8, h: 0.6, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
  bul(s, [
    "Incomplete labels: denials arrive 30-90 days later, so Oct-Nov hold only the quick answers.",
    "Real change since mid-2026: volume +40% in May-Jul and denial rate 13% → 19-21%. Sep, the most complete month, is still below validation.",
    "Same pattern in v2, v3 and v4, so it is not the posting change or the NCCI inputs. Next: find what is new by facility, payer and code; re-check in ~60 days.",
  ], { x: 6.8, y: 4.6, w: 5.7, h: 2.0, fontSize: 13.5 });
  s.addNotes("v4 test: 107,699 lines, 17.3% denied. At 0.60: 5.1% flagged, precision 73.0%, recall 21.5%, denied $ caught 18.4% (v3: 6.3%, 66.3%, 24.1%, 19.9%). By month: Sep precision 82.4% / recall 20.0%; Oct 67.7% / 23.4%; Nov 66.9% / 21.1%. For comparison, the first run (2025 data) had test PR-AUC 0.690 with very stable months.");

  // ---------------------------------------------------------------- threshold
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("Threshold 0.60: a smaller queue the team can trust", { placeholder: "title" });
  tbl(s, [
    [H("Threshold (v4 test)"), H("Lines flagged"), H("Precision"), H("Recall"), H("What it means")],
    ["0.50", "12.5%", "53.1%", "38.5%", "2.5× the queue; about one flag in two is a false alarm"],
    [{ text: "0.60 (chosen)", options: { bold: true, color: C.accent1 } }, { text: "5.1%", options: { bold: true } },
      { text: "73.0%", options: { bold: true } }, { text: "21.5%", options: { bold: true } }, "About three of four flags are real denials"],
  ], { w: 12.1, colW: [2.3, 1.7, 1.6, 1.5, 5.0], rowH: [0.45, 0.6, 0.6] });
  const thr = [
    ["FaUserCheck", "Precision first", "A missed denial still goes through the normal process. False alarms cost reviewer time and trust in the flags."],
    ["FaLayerGroup", "Two bands", "High ≥ 0.80: fix before billing. Medium 0.60-0.80: check if time allows. Unbilled queue: 82 high, 165 medium."],
    ["FaSliders", "Can move later", "Once the team trusts the flags and has capacity, 0.50 gives 2.5× the queue and catches 39% of denials."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 3.55, 3.9, 3.1, HEX.lt2, `${thr[i][1]} card`);
    await iconCircle(s, thr[i][0], x + 0.3, 3.8, 0.75, HEX.accent1, thr[i][1]);
    text(s, thr[i][1], { x: x + 1.2, y: 3.85, w: 2.55, h: 0.65, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    text(s, thr[i][2], { x: x + 0.3, y: 4.75, w: 3.3, h: 1.8, fontSize: 14 });
  }
  s.addNotes("Decision confirmed by the user on 2026-12-11: keep 0.60. The risk is an average of two models, not a calibrated probability, so we rely on the measured precision at the threshold. In the first run the score was well calibrated at the top: 0.95-1.00 meant 99.7% denied.");

  // ---------------------------------------------------------------- stage 2 classes
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("Stage 2: 11 root causes, built from the reason code", { placeholder: "title" });
  tbl(s, [
    [H("Root cause"), H("Reason codes (CARC, examples)"), H("Who fixes it")],
    ["Non-covered / benefit limit", "96, 204, 49, 119, 35", "Patient / financial counselling"],
    ["Authorization / referral", "197, 198, 15, 243", "Prior-auth team"],
    ["Duplicate", "18, B13", "Billing"],
    ["Missing information", "16, 226, 252, A1, 125", "Billing / clinic"],
    ["COB / wrong payer", "22, B11, 109", "Billing / COB"],
    ["Bundling / inclusive", "97, P14, 234", "Coders"],
    ["Provider / credentialing", "B20, 208, B7", "Credentialing"],
    ["Coding", "4, 11, 236, 5, 6, 167, 50", "Coders"],
    ["Eligibility / coverage", "27, 31, 26, 177, 200", "Front desk"],
    ["Timely filing · Other", "29 · anything else", "Billing"],
  ], { w: 8.0, colW: [2.9, 2.6, 2.5], rowH: 0.43, fontSize: 13 });
  card(s, 8.9, 1.5, 3.8, 2.45, HEX.lt2, "Mapping card");
  text(s, "93.5%", { x: 9.15, y: 1.62, w: 3.3, h: 0.7, fontSize: 32, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, "of denied lines map by their reason code; 5.4% by the category name; 1.1% are 'Other'. The category names alone are inconsistent (63% of 'Eligibility' is really COB).",
    { x: 9.15, y: 2.35, w: 3.3, h: 1.5, fontSize: 13 });
  card(s, 8.9, 4.15, 3.8, 2.5, HEX.dk2, "Classes v3 card");
  text(s, "v4 denied lines", { x: 9.15, y: 4.3, w: 3.3, h: 0.4, fontSize: 16, bold: true, color: C.accent3 });
  text(s, "125,216 in total: train 89,729 · validation 16,888 · test 18,599. Largest class Non-covered (39% of test lines), smallest Timely filing (0.8%).",
    { x: 9.15, y: 4.75, w: 3.3, h: 1.8, fontSize: 13.5, color: C.background1 });
  s.addNotes("CO246 (reporting-only code) is excluded: not a real denial. The 'who fixes it' column drives the work-queue routing in the dashboard.");

  // ---------------------------------------------------------------- stage 2 per class
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("Stage 2 on test: the real cause is in the top 3 for 86%", { placeholder: "title" });
  const cls = [["Non-covered", 0.859, 0.964], ["Duplicate", 0.687, 0.944], ["Timely filing", 0.647, 0.940], ["Bundling", 0.583, 0.510],
    ["Authorization", 0.543, 0.947], ["Coding", 0.390, 0.717], ["COB / wrong payer", 0.381, 0.715], ["Other", 0.356, 0.659],
    ["Missing information", 0.321, 0.780], ["Provider", 0.317, 0.631], ["Eligibility", 0.305, 0.587]];
  s.addChart(pres.charts.BAR, [
    { name: "F1 of the first guess", labels: cls.map((c) => c[0]), values: cls.map((c) => c[1]) },
    { name: "Real cause in the top 3", labels: cls.map((c) => c[0]), values: cls.map((c) => c[2]) },
  ], chartStyle({
    x: 0.6, y: 1.45, w: 8.3, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.accent6, HEX.accent3],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10, valAxisMaxVal: 1.15, valAxisMinVal: 0,
    showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
    showTitle: true, title: "v4 test, 18,599 denied lines (Sep – Nov 2026)", barGapWidthPct: 35,
  }));
  const s2 = [["0.490", "macro F1 on test (validation 0.541; v3 0.486)"], ["0.863", "top-3 accuracy on test (validation 0.880)"]];
  for (let i = 0; i < 2; i++) statCard(s, 9.2, 1.5 + i * 1.75, 3.5, 1.55, s2[i][0], s2[i][1], HEX.lt2, C.accent1, C.text1, `Stage 2 stat ${i + 1}`);
  card(s, 9.2, 5.0, 3.5, 1.7, HEX.dk2, "Stage 2 design card");
  text(s, "So the queue shows three likely reasons with their probabilities, not one answer.", { x: 9.4, y: 5.12, w: 3.1, h: 1.45, fontSize: 14, color: C.background1, valign: "middle" });
  s.addNotes("Weak classes need data this extract does not have: eligibility (a 270/271 check before billing), authorization numbers, credentialing status. The NCCI inputs in v4 target bundling and coding.");

  // ---------------------------------------------------------------- per-line output
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
  s.addText("What every scored line gets", { placeholder: "title" });
  const outs = [
    ["FaGaugeHigh", "Risk and band", "p from 0 to 1; Low, Medium (≥ 0.60) or High (≥ 0.80); flag = 1 when p ≥ 0.60"],
    ["FaListOl", "Top-3 likely reasons", "e.g. Non-covered 71% · Missing information 12% · Coding 6% (Stage 2)"],
    ["FaUserGear", "Who fixes it", "From the first reason: coders, billing, front desk, prior-auth, credentialing, counselling"],
    ["FaMagnifyingGlassChart", "Why it looks risky", "The 3 inputs that raised the risk most (SHAP, CatBoost half), in plain words"],
    ["FaClockRotateLeft", "Outcome so far", "No answer yet · answered, not denied · denied (with the actual reason)"],
    ["FaTag", "Model version and time", "e.g. v4_ncci-train-only, scored_at; a dated copy is kept in history/. Plus the CMS NCCI note"],
  ];
  for (let i = 0; i < 6; i++) {
    const col = i % 3, row = Math.floor(i / 3);
    const x = 0.6 + col * 4.1, y = 1.55 + row * 2.6;
    card(s, x, y, 3.9, 2.35, HEX.lt2, `${outs[i][1]} card`);
    await iconCircle(s, outs[i][0], x + 0.3, y + 0.3, 0.75, HEX.accent1, outs[i][1]);
    text(s, outs[i][1], { x: x + 1.2, y: y + 0.32, w: 2.55, h: 0.7, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    text(s, outs[i][2], { x: x + 0.3, y: y + 1.2, w: 3.3, h: 1.05, fontSize: 14 });
  }
  s.addNotes("SHAP values explain the model's reasoning, not the real-world cause, and they are not the payer's reason: that is Stage 2. Drivers can name rendering providers (staff, not patients).");

  // ================================================================================================ CMS REFERENCE DATA
  divider("CMS reference data: public rules as lookup tables",
    "What the files are · how the lookup works · where the code uses them · what we tested · how to keep them current",
    "CMS reference data",
    "The model learns from our own outcomes. The CMS files add facts the charge line cannot show on its own: which code pairs are bundled on the same day, and how many units a code allows per day.");

  // ---------------------------------------------------------------- the files
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("Four public CMS files, downloaded by hand", { placeholder: "title" });
  const files = [
    ["FaLink", "NCCI PTP edits", "Medicare, practitioner", ["4 tab-separated files (f1-f4), ~2.64M code pairs", "Column 1 / Column 2 code, effective and deletion date, modifier indicator 0 / 1 / 9"], "Used in v4", HEX.accent1],
    ["FaRulerHorizontal", "NCCI MUE", "Medicare, practitioner services", ["15,275 codes", "Maximum units per patient per day, and how it is applied (per line or per day)"], "Used in v4", HEX.accent1],
    ["FaBookMedical", "Coverage articles", "Medicare Coverage Database", ["333 Noridian (California) articles", "1,512 codes with a list of covered diagnoses"], "Tested, not used", HEX.accent5],
    ["FaHospital", "Medicaid NCCI", "PTP + MUE (Medi-Cal plans)", ["Not downloaded yet", "Medi-Cal managed-care plans are about 20-25% of our lines"], "Next", HEX.accent3],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.9, 4.45, HEX.lt2, `${files[i][1]} card`);
    await iconCircle(s, files[i][0], x + 0.25, 1.72, 0.75, files[i][5], files[i][1]);
    card(s, x + 1.15, 1.9, 1.55, 0.4, files[i][5], `${files[i][1]} status`);
    text(s, files[i][4], { x: x + 1.15, y: 1.9, w: 1.55, h: 0.4, fontSize: 11.5, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, files[i][1], { x: x + 0.25, y: 2.65, w: 2.45, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
    text(s, files[i][2], { x: x + 0.25, y: 3.1, w: 2.45, h: 0.4, fontSize: 13.5, italic: true, color: C.accent6 });
    bul(s, files[i][3], { x: x + 0.25, y: 3.6, w: 2.45, h: 2.25, fontSize: 13.5 });
  }
  text(s, [B("Where: "), { text: "data/reference/ (git-ignored, like all data). Download pages and the folder layout are in README.md. CMS updates NCCI every quarter." }],
    { x: 0.6, y: 6.15, w: 12.1, h: 0.5, fontSize: 14.5 });
  s.addNotes("The CMS sites block automated downloads, so the files are downloaded by hand in a browser. The NCCI files contain CPT codes, (c) American Medical Association: internal use only, never committed or shared. Coverage articles are per contractor; Noridian JE covers California Part B.");

  // ---------------------------------------------------------------- how the lookup works
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("How the NCCI lookup turns the files into six inputs", { placeholder: "title" });
  const steps4 = [
    ["1", "Find the other lines", "Same patient, same service date, same rendering provider, posted on or before this line"],
    ["2", "Look up the pair", "Is there a PTP edit (Column 1 code, this code as Column 2) in force on the service date?"],
    ["3", "Check the modifier", "Edit allows a modifier (indicator 1)? Does the line carry a bypass modifier (25, 59, XS, LT …)?"],
    ["4", "Check the units", "Units on the line, and units so far that day for the code, against the MUE limit"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.9, 2.05, HEX.lt2, `Lookup step ${i + 1}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.65, w: 0.55, h: 0.55, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: `Step number ${i + 1}` });
    text(s, steps4[i][0], { x: x + 0.2, y: 1.65, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, steps4[i][1], { x: x + 0.9, y: 1.65, w: 1.9, h: 0.55, fontSize: 15.5, bold: true, color: C.text2, valign: "middle" });
    text(s, steps4[i][2], { x: x + 0.2, y: 2.35, w: 2.55, h: 1.15, fontSize: 13 });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.92, y: 2.35, w: 0.14, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Lookup arrow ${i + 1}` });
  }
  tbl(s, [
    [H("New input"), H("Value")],
    ["ncci_ptp", "0 no edit · 1 edit, bypass modifier present · 2 modifier allowed but missing · 3 no modifier allowed"],
    ["ncci_is_col1", "1 if this line is the Column 1 (main) code of such a pair"],
    ["mue · mue_mai", "The code's daily unit limit (−1 = none) and how it is applied"],
    ["units_over_mue", "Units on this line above the limit"],
    ["day_units_over_mue", "Units for the patient, date and code so far (all providers) above the limit"],
  ], { y: 3.8, w: 7.6, colW: [2.1, 5.5], rowH: [0.4, 0.6, 0.45, 0.45, 0.45, 0.6], fontSize: 13 });
  card(s, 8.5, 3.8, 4.2, 2.95, HEX.dk2, "Example card");
  text(s, "Example (from the CMS file)", { x: 8.75, y: 3.92, w: 3.8, h: 0.4, fontSize: 15.5, bold: true, color: C.accent3 });
  text(s, "A 99214 visit is posted for the same patient, date and provider as a 96372 injection. CMS lists 96372 / 99214 as a pair (modifier allowed, in force since Oct 2020). Without modifier 25 on the 99214 line: ncci_ptp = 2. With 25: ncci_ptp = 1.",
    { x: 8.75, y: 4.35, w: 3.8, h: 2.3, fontSize: 13, color: C.background1 });
  s.addNotes("Only lines posted on or before the scored line are used, so the inputs are known at posting. Edits are matched to the service date with their effective and deletion dates, so 2025 lines are checked against the rules in force in 2025. The MUE table is the current one only.");

  // ---------------------------------------------------------------- where in the code
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("Where the CMS files are used in the code", { placeholder: "title" });
  const where = [
    ["FaFolderOpen", "data/reference/", ["PTP edits: 4 .txt files", "MUE: 1 .csv file", "Checked at start: run stops if missing"], HEX.accent5],
    ["FaGears", "denial_pipeline.py", ["ncci_files() · load_ptp() · load_mue()", "ncci_features(): the 6 inputs", "Shared by training and scoring"], HEX.accent6],
    ["FaGraduationCap", "claims_denials.py", ["Run v4_ncci (RUNS['v4_ncci'], ncci = True)", "Step 9 builds the inputs", "Step 10 adds them to both stages"], HEX.accent1],
    ["FaBoxArchive", "artifacts/v4_ncci/", ["Stage 1 + Stage 2 models", "scoring_config.json: ncci = true", "v3 kept as fallback"], HEX.accent4],
    ["FaCalendarDay", "score_new_charges.py", ["Daily: reads ncci from the config", "Same lookup on the new lines", "Writes the CMS NCCI note per line"], HEX.accent2],
  ];
  for (let i = 0; i < 5; i++) {
    const x = 0.6 + i * 2.47;
    card(s, x, 1.55, 2.27, 3.65, HEX.lt2, `${where[i][1]} card`);
    await iconCircle(s, where[i][0], x + 0.75, 1.75, 0.75, where[i][3], where[i][1]);
    text(s, where[i][1], { x: x + 0.12, y: 2.62, w: 2.03, h: 0.5, fontSize: 14.5, bold: true, color: C.text2, align: "center" });
    bul(s, where[i][2], { x: x + 0.15, y: 3.15, w: 2.0, h: 2.0, fontSize: 12.5 });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.29, y: 3.2, w: 0.16, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Code arrow ${i + 1}` });
  }
  card(s, 0.6, 5.45, 12.1, 1.25, HEX.dk2, "Same lookup card");
  await iconCircle(s, "FaEquals", 0.9, 5.65, 0.85, HEX.accent3, "Same lookup");
  text(s, [{ text: "One function, two places. ", options: { bold: true, color: C.accent3 } },
    { text: "Training and daily scoring call the same ncci_features(), so December lines get exactly the inputs the model learned from. The coverage articles are only in the test scripts (scratch/).", options: { color: C.background1 } }],
    { x: 2.0, y: 5.55, w: 10.5, h: 1.05, fontSize: 14.5, valign: "middle" });
  s.addNotes("Check run on 2026-12-11: the shared function reproduces the A/B test inputs exactly for the bundling inputs; 4 of 668,015 unit flags differ because units are capped at 150 in Step 8. All other inputs are unchanged, and the smoke run to Step 10 has 54 inputs (48 + 6).");

  // ---------------------------------------------------------------- NCCI signal
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("Lines that break an NCCI rule are denied 2-3× as often", { placeholder: "title" });
  const sig = [["No bundling edit", 0.134], ["Edit, bypass modifier present", 0.127], ["Edit, modifier missing", 0.318], ["Edit, no modifier allowed", 0.430],
    ["Units within the limit", 0.128], ["Units over the line limit", 0.443], ["Day total over the limit", 0.250]];
  s.addChart(pres.charts.BAR, [{ name: "Denied", labels: sig.map((x) => x[0]), values: sig.map((x) => x[1]) }], chartStyle({
    x: 0.6, y: 1.45, w: 7.6, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", valAxisMaxVal: 0.55, valAxisMinVal: 0,
    showLegend: false, showTitle: true, title: "Share denied, v3 training lines (Jan 2025 – Jun 2026)", barGapWidthPct: 40,
  }));
  tbl(s, [
    [H("Group (train)"), H("Lines"), H("Bundling")],
    ["No edit", "636,786", "2.3%"], ["Bypass present", "28,002", "3.7%"], ["Modifier missing", "2,109", "16.4%"],
    ["No modifier allowed", "1,118", "20.6%"], ["Units over limit", "13,277", "31.1%"], ["Day over limit", "41,405", "11.9%"],
  ], { x: 8.5, y: 1.5, w: 4.2, colW: [1.9, 1.15, 1.15], rowH: 0.42, fontSize: 13 });
  text(s, "Bundling = share of the group denied for bundling. A bypass modifier brings the risk back to normal, which is how NCCI is meant to work.",
    { x: 8.5, y: 4.65, w: 4.2, h: 1.2, fontSize: 13.5, italic: true, color: C.accent6 });
  s.addNotes("Most of our payers are not Medicare, and they apply NCCI to different degrees: that is why a rule hit is 32-44% denied, not 100%. The model learns, per payer, how much to trust these inputs.");

  // ---------------------------------------------------------------- A/B tests
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("Tested before adding: NCCI in, coverage articles out", { placeholder: "title" });
  tbl(s, [
    [H("Quick test (LightGBM, v3 data and split)"), H("Stage 1 valid PR-AUC"), H("Stage 2 valid macro F1"), H("Stage 2 test macro F1"), H("Decision")],
    ["v3 inputs (baseline)", "0.702", "0.536", "0.474", ""],
    [B("+ NCCI PTP + MUE (6 inputs)"), "0.703 (+0.001)", { text: "+0.005 avg, 4 seeds", options: { bold: true, color: C.accent1 } },
      { text: "+0.012 avg, 4 seeds", options: { bold: true, color: C.accent1 } }, { text: "Add: run v4_ncci", options: { bold: true, color: C.accent4 } }],
    [B("+ Coverage articles (2 inputs)"), "0.701 (−0.001)", "0.535 (−0.001)", "0.484", { text: "Not used", options: { bold: true, color: C.accent2 } }],
  ], { w: 12.1, colW: [3.5, 2.0, 2.2, 2.2, 2.2], rowH: [0.55, 0.5, 0.6, 0.6] });
  const ab = [
    ["FaCheck", HEX.accent4, "Why NCCI helps", "It describes how lines relate to other lines and unit limits: things the model cannot see on one line. Gain is in Stage 2 (sharper reasons); Stage 1 is neutral."],
    ["FaXmark", HEX.accent2, "Why the articles don't", "The model already sees the code and diagnoses DX1-4 and learned their combinations from 668k outcomes. The two inputs ranked 43rd and 49th of 50."],
    ["FaRuler", HEX.accent6, "How we decide", "One idea at a time, same data and settings, judged on validation. Several seeds when the change is small."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.0, 3.9, 2.7, HEX.lt2, `${ab[i][2]} card`);
    await iconCircle(s, ab[i][0], x + 0.3, 4.2, 0.7, ab[i][1], ab[i][2]);
    text(s, ab[i][2], { x: x + 1.15, y: 4.22, w: 2.6, h: 0.65, fontSize: 16.5, bold: true, color: C.text2, valign: "middle" });
    text(s, ab[i][3], { x: x + 0.3, y: 5.05, w: 3.35, h: 1.6, fontSize: 13 });
  }
  s.addNotes("Coverage articles: Medicare lines whose code has an article and no covered diagnosis were 23.2% denied (1,532 lines) vs 13.6% when a diagnosis is covered, a real pattern but small (0.2% of lines) and already learned. Limits of that test: current article versions only, and code-group to diagnosis-group links simplified. NCCI seeds: Stage 2 valid better in 3 of 4, test better in 4 of 4.");

  // ---------------------------------------------------------------- rule hits not flagged
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("Rule hits the model doesn't flag are barely riskier", { placeholder: "title" });
  tbl(s, [
    [H("Rule"), H("Dec lines not flagged"), H("Test lines not flagged"), H("Denied")],
    ["Bundled, no modifier allowed", "3", "7", "28.6%"],
    ["Bundled, modifier missing", "11", "59", "18.6%"],
    ["Medicare: diagnosis not covered", "12", "152", "28.9%"],
    ["Units over the line limit", "94", "826", "11.4%"],
    ["Day units over the limit", "104", "1,521", "15.2%"],
    [B("Any rule"), B("224"), B("2,563"), B("14.8%")],
    [{ text: "No rule hit (comparison)", options: { italic: true } }, "", "", { text: "14.0%", options: { italic: true } }],
  ], { w: 7.9, colW: [3.1, 1.7, 1.7, 1.4], rowH: 0.5, fontSize: 13.5 });
  card(s, 8.8, 1.5, 3.9, 2.3, HEX.lt2, "December rule card");
  text(s, "279", { x: 9.05, y: 1.62, w: 3.4, h: 0.7, fontSize: 32, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, "December lines break a CMS rule: 55 are already flagged, 224 are not ($66k).", { x: 9.05, y: 2.35, w: 3.4, h: 1.3, fontSize: 14 });
  card(s, 8.8, 4.0, 3.9, 2.7, HEX.dk2, "Recommendation card");
  text(s, "Recommendation", { x: 9.05, y: 4.12, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: C.accent3 });
  text(s, "No separate rule list: the model already catches the risky hits. Done 12 Dec: every scored line now carries the rule note (\"bundled into 99214, modifier missing\"), shown in the queue as \"CMS NCCI lookup\".",
    { x: 9.05, y: 4.55, w: 3.4, h: 2.05, fontSize: 13.5, color: C.background1 });
  s.addNotes("Test period = Sep - Nov 2026 lines with an outcome; 'not flagged' = below 0.60 with the v3 model. Unit-limit hits make most of the list but carry no extra risk: many payers count units differently.");

  // ---------------------------------------------------------------- keeping current
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "CMS reference data" });
  s.addText("Keeping the reference files current", { placeholder: "title" });
  const keep = [
    ["FaCalendarCheck", "Every quarter", "CMS publishes new NCCI PTP and MUE files (Jan, Apr, Jul, Oct)."],
    ["FaDownload", "Download by hand", "From the CMS pages in README.md; the sites block automated downloads."],
    ["FaFolderTree", "Replace the folders", "Same layout in data/reference/: 4 PTP files and 1 MUE csv. The run stops if one is missing."],
    ["FaRotate", "Retrain, then score", "Training and daily scoring must use the same edition, so retrain (~2.5 h) before scoring with new files."],
  ];
  for (let i = 0; i < 4; i++) {
    const y = 1.5 + i * 1.28;
    card(s, 0.6, y, 7.3, 1.12, HEX.lt2, `${keep[i][1]} card`);
    await iconCircle(s, keep[i][0], 0.8, y + 0.16, 0.8, HEX.accent1, keep[i][1]);
    text(s, keep[i][1], { x: 1.85, y: y + 0.1, w: 5.85, h: 0.4, fontSize: 16.5, bold: true, color: C.text2 });
    text(s, keep[i][2], { x: 1.85, y: y + 0.5, w: 5.85, h: 0.55, fontSize: 13.5 });
  }
  card(s, 8.2, 1.5, 4.5, 2.45, HEX.dk2, "Licence card");
  await iconCircle(s, "FaFileShield", 8.45, 1.7, 0.7, HEX.accent3, "Licence");
  text(s, "Licence", { x: 9.35, y: 1.75, w: 3.2, h: 0.6, fontSize: 17, bold: true, color: C.accent3, valign: "middle" });
  text(s, "The NCCI files contain CPT codes (© American Medical Association). Internal use only; never committed or shared.",
    { x: 8.45, y: 2.55, w: 4.05, h: 1.3, fontSize: 13.5, color: C.background1 });
  card(s, 8.2, 4.15, 4.5, 2.55, HEX.lt2, "Next card");
  await iconCircle(s, "FaHospital", 8.45, 4.35, 0.7, HEX.accent3, "Next");
  text(s, "Next: Medicaid NCCI", { x: 9.35, y: 4.4, w: 3.2, h: 0.6, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
  text(s, "Medi-Cal plans (IEHP, LA Care, Kern Family Health Care, part of Health Net) follow the Medicaid edits. Use them for those payers, Medicare edits for the rest.",
    { x: 8.45, y: 5.15, w: 4.05, h: 1.5, fontSize: 13.5 });
  s.addNotes("The MUE file is the current edition only (no history), so older lines are checked against today's unit limits; PTP edits carry their own dates. Medicaid NCCI needs a payer list: which plans count as Medi-Cal (some plans also have Medicare lines, so the plan name may be needed).");

  // ================================================================================================ DASHBOARD
  divider("The dashboard: a work queue for new charges",
    "Local Streamlit page · unbilled work queue · replay of the test months · model performance · question box",
    "Dashboard",
    "Run with streamlit run app.py; it opens at localhost:8501 and only this computer can open it. All numbers on the page come from local files.");

  // ---------------------------------------------------------------- three tabs
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Dashboard" });
  s.addText("One local page, three tabs", { placeholder: "title" });
  const tabs = [
    ["FaInbox", "Work queue (unbilled)", "Real forecast", ["Unbilled lines posted from Dec 2026, scored by v4", "Billed lines leave the queue", "Likely reasons, who fixes them, CMS NCCI note", "Flagged lines by facility, payer, provider…"], HEX.accent1],
    ["FaClockRotateLeft", "Replay of the test months", "Demo with known answers", ["\"Pretend it is 1 Sep 2026\": v4 test lines, outcomes hidden", "Reveal switch: was it really denied?", "Shows precision and missed denials"], HEX.accent6],
    ["FaChartColumn", "Model performance", "History: how good is v4?", ["Validation Jul – Aug, test Sep – Nov 2026", "Denied vs flagged by any grouping and by month", "Tables with CSV download under every chart"], HEX.accent4],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.9, 4.2, HEX.lt2, `${tabs[i][1]} card`);
    await iconCircle(s, tabs[i][0], x + 0.3, 1.75, 0.8, tabs[i][4], tabs[i][1]);
    text(s, tabs[i][1], { x: x + 1.25, y: 1.72, w: 2.55, h: 0.55, fontSize: 16.5, bold: true, color: C.text2, valign: "middle" });
    text(s, tabs[i][2], { x: x + 1.25, y: 2.25, w: 2.55, h: 0.35, fontSize: 13, italic: true, color: C.accent6 });
    bul(s, tabs[i][3], { x: x + 0.3, y: 2.85, w: 3.35, h: 2.75, fontSize: 13.5 });
  }
  card(s, 0.6, 5.9, 12.1, 0.85, HEX.dk2, "Sidebar card");
  text(s, [{ text: "Sidebar on every tab: ", options: { bold: true, color: C.accent3 } },
    { text: "filters (period, facility, payer, provider), group by, number of groups, sort, chart / table. The question box fills these controls.", options: { color: C.background1 } }],
    { x: 0.9, y: 5.95, w: 11.6, h: 0.75, fontSize: 14.5, valign: "middle" });
  s.addNotes("One model for all three tabs: the newest trained run (v4_ncci, else v3_posting). The queue reads artifacts/v4_ncci/scored_charges_unbilled.csv; the replay and history tabs read the same run's results_table.pkl, so the history measures the model that fills the queue. Refresh the page after scoring.");

  // ---------------------------------------------------------------- december
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Dashboard" });
  s.addText("Unbilled queue (posted Dec 2026): 247 lines to review", { placeholder: "title" });
  const dec = [["8,321", "unbilled lines scored"], ["247", "flagged at 0.60 (3.0%)"], ["82", "high risk (≥ 0.80)"], ["$52,280", "charges on flagged lines"], ["69", "flagged lines with a CMS NCCI note"]];
  for (let i = 0; i < 5; i++) statCard(s, 0.6 + i * 2.47, 1.5, 2.3, 1.55, dec[i][0], dec[i][1], i === 1 ? HEX.accent1 : HEX.lt2,
    i === 1 ? C.background1 : C.accent1, i === 1 ? C.background1 : C.text1, `December stat ${i + 1}`);
  const rs = [["Non-covered / benefit limit", 0.494], ["Bundling / inclusive", 0.223], ["Missing information", 0.178], ["COB / wrong payer", 0.032], ["Coding", 0.032], ["Authorization / referral", 0.020], ["Other reasons", 0.020]];
  s.addChart(pres.charts.BAR, [{ name: "Share of flagged lines", labels: rs.map((r) => r[0]), values: rs.map((r) => r[1]) }], chartStyle({
    x: 0.6, y: 3.3, w: 6.6, h: 3.45, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.accent3],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", valAxisMaxVal: 0.8, valAxisMinVal: 0,
    showLegend: false, showTitle: true, title: "Most likely reason, flagged unbilled lines", barGapWidthPct: 35,
  }));
  tbl(s, [
    [H("Facility"), H("Lines"), H("Flagged")],
    ["KERN ECM", "1,082", "119"], ["Chaparral Med Grp Art 220", "596", "52"], ["La Street Medicine", "138", "27"], ["La ECM", "901", "23"], ["Chaparral Med Grp 790 Bon", "620", "8"],
  ], { x: 7.5, y: 3.35, w: 5.2, colW: [3.0, 1.1, 1.1], rowH: 0.42, fontSize: 13 });
  text(s, "By payer, Kern Family Health Care has 119 of the 247. 51 flagged lines are A4550 (surgical trays): Medicare limit 0, bundled.", { x: 7.5, y: 6.0, w: 5.2, h: 0.7, fontSize: 13.5, italic: true, color: C.accent6 });
  s.addNotes("v4_ncci model, unbilled extract of 2026-12-12 (charges posted from 1 Dec 2026, not billed yet). Average risk 0.137. These lines are not billed, so the outcome check comes in about 60 days after billing. On the earlier December extract (all lines, billed or not) v4 flagged 337 and v3 458: v4 flags fewer, more precise lines.");

  // ---------------------------------------------------------------- queue row
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Dashboard" });
  s.addText("Each flagged line: a reason, an owner and the fix", { placeholder: "title" });
  text(s, "Review queue, illustrative rows (made-up values, same columns as the dashboard)", { x: 0.6, y: 1.45, w: 12.1, h: 0.35, fontSize: 13, italic: true, color: C.accent5 });
  tbl(s, [
    [H("Risk"), H("Code"), H("Payer"), H("Likely reason (top 3)"), H("Why it looks risky (drivers)"), H("CMS NCCI lookup"), H("Who fixes it"), H("Outcome so far")],
    [{ text: "0.86 High", options: { bold: true, color: C.accent2 } }, "96372", "Medicare", "Bundling 64% · Coding 15% · Missing info 9%", "NCCI bundling edit: modifier missing; Procedure code: 96372", "PTP: bundled into 99214; a modifier (e.g. 59/XU/25) is allowed but missing", "Coders", "No answer yet"],
    [{ text: "0.81 High", options: { bold: true, color: C.accent2 } }, "J1885", "Kern Family", "Non-covered 71% · Auth 12% · Coding 6%", "Payer: Kern Family; Units over the daily limit: yes", "MUE: 3 units that day > limit 2 (per day, hard limit)", "Counselling", "No answer yet"],
    [{ text: "0.64 Medium", options: { bold: true, color: C.accent3 } }, "99213", "Blue Shield", "Missing info 40% · COB 22% · Eligibility 14%", "Secondary payer: Medi-Cal; Days from service to posting: 41", "", "Billing / clinic", "Answered, not denied"],
  ], { y: 1.9, w: 12.1, colW: [1.05, 0.75, 1.05, 2.2, 2.35, 2.5, 1.1, 1.1], rowH: [0.45, 0.9, 0.9, 0.75], fontSize: 11 });
  const q = [
    ["FaArrowDownWideShort", "Sorted by risk", "High first; filters and grouping from the sidebar; CSV download for the team."],
    ["FaUserGear", "Routed by reason", "The first reason sets who fixes it: coders, billing, front desk, prior-auth, credentialing."],
    ["FaEye", "Outcome so far", "As payer answers arrive, the column fills in: the basis for the 60-day check."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 5.05, 3.9, 1.65, HEX.lt2, `${q[i][1]} card`);
    await iconCircle(s, q[i][0], x + 0.25, 5.25, 0.65, HEX.accent1, q[i][1]);
    text(s, q[i][1], { x: x + 1.05, y: 5.25, w: 2.7, h: 0.4, fontSize: 15.5, bold: true, color: C.text2 });
    text(s, q[i][2], { x: x + 1.05, y: 5.65, w: 2.7, h: 1.0, fontSize: 13 });
  }
  s.addNotes("These rows are invented to show the layout; the real queue is line level and stays on the local machine. The CMS NCCI lookup column is information for the reviewer: the risk already uses those inputs, weighted by how strictly each payer applied the edits in training. Empty when the line hits no edit.");

  // ---------------------------------------------------------------- question box
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Dashboard" });
  s.addText("Question box: Claude reads the question, never the data", { placeholder: "title" });
  const qb = [
    ["FaKeyboard", "1 · Type a question", "\"Flagged lines by facility for Kern, as a table\""],
    ["FaRobot", "2 · Claude fills a form", "Group by, filters, period, sort, top N, chart or table (Bedrock, ~1,100 tokens)"],
    ["FaSpellCheck", "3 · Names matched locally", "Exact → contains → closest spelling (\"pomana\" → Pomona)"],
    ["FaSliders", "4 · Sidebar is set", "\"Understood as …\" shows what was applied; anything unsupported is listed"],
    ["FaCalculator", "5 · Pandas computes", "All numbers come from the local files"],
  ];
  for (let i = 0; i < 5; i++) {
    const x = 0.6 + i * 2.47;
    card(s, x, 1.55, 2.27, 3.3, HEX.lt2, `${qb[i][1]} card`);
    await iconCircle(s, qb[i][0], x + 0.73, 1.8, 0.8, i === 1 ? HEX.accent3 : HEX.accent1, qb[i][1]);
    text(s, qb[i][1], { x: x + 0.12, y: 2.75, w: 2.03, h: 0.6, fontSize: 15, bold: true, color: C.text2, align: "center" });
    text(s, qb[i][2], { x: x + 0.15, y: 3.4, w: 1.97, h: 1.35, fontSize: 13, align: "center" });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.29, y: 3.0, w: 0.16, h: 0.32, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `Question arrow ${i + 1}` });
  }
  card(s, 0.6, 5.1, 12.1, 1.6, HEX.dk2, "Privacy card");
  await iconCircle(s, "FaUserShield", 0.95, 5.45, 0.9, HEX.accent3, "Privacy");
  text(s, [{ text: "Privacy: ", options: { bold: true, color: C.accent3 } },
    { text: "Claude (on Bedrock) receives only the typed question and the list of allowed fields, never rows or names from the data, and never writes code. If Bedrock is off or fails, a keyword parser does the same job.", options: { color: C.background1 } }],
    { x: 2.15, y: 5.2, w: 10.3, h: 1.4, fontSize: 14.5, valign: "middle" });
  s.addNotes("Code: query_assistant.py. The model fills a fixed template through tool use; the page applies it. After changing app.py or query_assistant.py, restart Streamlit.");

  // ================================================================================================ DAILY WORKFLOW
  divider("Running it every day",
    "Two ways to automate the daily scoring · what runs daily, monthly and quarterly",
    "Daily workflow",
    "Both options run the same steps; they differ in where the scoring runs and where patient data travels.");
  for (const [img, ttl, note] of [
    ["option_A_n8n_python.png", "Option A: n8n, Python and Snowflake tables",
      "n8n runs the schedule and alerts; score_new_charges.py runs on an internal server; Snowflake stores predictions and views; the dashboard runs on the internal server. Quick to build, but rows leave Snowflake for the server (inside the network)."],
    ["option_B_all_in_snowflake.png", "Option B: everything inside Snowflake",
      "A Snowflake Task calls a Snowpark procedure; models live in the Model Registry; Streamlit in Snowflake is the dashboard. Rows never leave Snowflake, but the pipeline must be ported to Snowpark."],
  ]) {
    s = pres.addSlide({ masterName: "IMAGE", sectionTitle: "Daily workflow" });
    s.addImage({ path: PRES_DIR + img, x: 0.33, y: 0.19, w: 12.67, h: 7.127, altText: ttl, objectName: ttl });
    s.addNotes(note);
  }

  // ---------------------------------------------------------------- routine
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Daily workflow" });
  s.addText("Daily, monthly, quarterly: the routine", { placeholder: "title" });
  const rt = [
    ["FaSun", "Daily · ~2 min", ["python extract_data.py unbilled", "python score_new_charges.py --input data/charges_unbilled.csv", "Refresh the dashboard"], HEX.accent1],
    ["FaCalendarDays", "Monthly", ["Outcome check after ~60 days: precision and recall of the flags by month", "Drift by facility, payer and code", "Reason accuracy (top 3)"], HEX.accent6],
    ["FaRotate", "Quarterly or on drift · ~2.5 h", ["Download new CMS NCCI files", "python extract_data.py train", "DENIAL_TAG=v4_ncci python claims_denials.py → new version folder"], HEX.accent3],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.5, 3.9, 4.3, HEX.lt2, `${rt[i][1]} card`);
    await iconCircle(s, rt[i][0], x + 0.3, 1.75, 0.8, rt[i][3], rt[i][1]);
    text(s, rt[i][1], { x: x + 1.25, y: 1.75, w: 2.5, h: 0.8, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    bul(s, rt[i][2], { x: x + 0.3, y: 2.8, w: 3.35, h: 2.9, fontSize: 13.5 });
  }
  card(s, 0.6, 6.0, 12.1, 0.72, HEX.dk2, "Laptop card");
  text(s, [{ text: "On the 16 GB laptop: ", options: { bold: true, color: C.accent3 } },
    { text: "close Docker / WSL before a retrain, or Stage 2 slows ~4× from paging. Extracts need an SSO login in the browser.", options: { color: C.background1 } }],
    { x: 0.9, y: 6.05, w: 11.6, h: 0.62, fontSize: 14, valign: "middle" });
  s.addNotes("Every scoring run writes the dashboard file and a dated copy in artifacts/<tag>/history/, so earlier scores can be compared with later outcomes. Each retrain writes its version folder; v3 is kept as a fallback, v1 and v2 were retired on 2026-12-12.");

  // ================================================================================================ SUMMARY
  pres.addSection({ title: "Summary" });
  s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Summary" });
  s.addText("Where we are and what comes next", { placeholder: "title" });
  const fin = [["0.547", "test PR-AUC, v4 with CMS NCCI, scored at posting"], ["73%", "of flagged lines were really denied (threshold 0.60)"],
    ["86%", "of denied lines have the real cause in the top 3"], ["247", "unbilled lines in the work queue, 82 high risk"]];
  for (let i = 0; i < 4; i++) {
    const x = 0.8 + i * 2.98;
    card(s, x, 2.0, 2.78, 2.2, HEX.accent6, `Summary stat ${i + 1}`);
    text(s, fin[i][0], { x: x + 0.25, y: 2.2, w: 2.3, h: 0.8, fontSize: 34, bold: true, color: C.accent3, fontFace: THEME.headFontFace });
    text(s, fin[i][1], { x: x + 0.25, y: 3.0, w: 2.3, h: 1.1, fontSize: 14, color: C.background1 });
  }
  text(s, "Next steps", { x: 0.8, y: 4.5, w: 11.7, h: 0.45, fontSize: 18, bold: true, color: C.accent3 });
  const nxt = ["Work the daily unbilled queue; start with the 51 A4550 surgical-tray lines (bundled under the Medicare edits)",
    "Medicaid NCCI for Medi-Cal plans: download the files and confirm the payer list",
    "Find the mid-2026 change by facility, payer and code; check December outcomes in ~60 days",
    "Choose Option A or B for the daily run, then a pilot: denial rate, first-pass yield, days in A/R"];
  s.addText(nxt.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < nxt.length - 1 } })),
    { x: 0.8, y: 5.0, w: 11.7, h: 2.0, fontSize: 15, color: C.background1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 6 });
  s.addNotes("Done on 2026-12-12: v4_ncci trained and used for every tab; CMS NCCI note on every scored line; unbilled extract scored. Open decisions: Option A or B; when to refit on all labelled months.");

  // ================================================================================================ WHAT NEXT (added 2026-12-17)
  pres.addSection({ title: "What next" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What next" });
  s.addText("What next", { placeholder: "title" });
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
  s.addNotes("Suggested order: underpayment first (money already owed, easy to measure in dollars), then appeal / overturn (the step after this model: what to do once a line is denied), then prior authorization (needs scheduling and auth data we do not extract yet). Each one reuses the time-based split, threshold-by-capacity and work-queue approach of the denial model.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
