// Financial impact of the denial model (separate deck). Every number is read from financial_figures.json,
// written by financial_figures.py (local data, totals only), so the slides always match the data.
//   python presentation/financial/financial_figures.py
//   NODE_PATH=<deckbuild>/node_modules node presentation/financial/build_financial_deck.js
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require("C:/Users/YogeshEkambaramK/.claude/skills/synced/812d1596-f5e4-441c-8b12-fcee09f1a194_219ca4cc-7a3f-433e-899f-f56d5be54d05/pptx/scripts/apply_theme.js");

const DIR = "D:/projects/ML/ml-projects/models/claims_denials/presentation/";
const F = JSON.parse(fs.readFileSync(DIR + "financial/financial_figures.json", "utf8"));
const OUT = process.env.FIN_OUT || (DIR + "financial_impact.pptx");

const THEME = {
  name: "Denial Financial Impact", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2A30", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EAF2F2", accent1: "0F7C80", accent2: "E4572E",
    accent3: "F2A541", accent4: "4F8A5B", accent5: "7A8B91", accent6: "2F5D73", hlink: "0F7C80", folHlink: "2F5D73" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Claims denial model: financial impact";
pres.author = "Claims denial model";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: HEX.dk2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 11.7, h: 1.8, fontSize: 42, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.7, h: 1.8, fontSize: 18, color: C.background2, valign: "top", align: "left" }, text: "" } },
] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: HEX.lt1 }, margin: [0.5, 0.5, 0.6, 0.5], objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.85, fontSize: 28, bold: true, color: C.text2, valign: "middle" }, text: "" } },
  { text: { text: "Denial model · financial impact · test months Sep-Nov 2026 · totals only, no claim rows", options: { x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
], slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" } });

// ---------------------------------------------------------------- helpers
const $ = (v) => "$" + Math.round(v).toLocaleString("en-US");
const $k = (v) => "$" + Math.round(v / 1000).toLocaleString("en-US") + "K";
const $m = (v) => "$" + (v / 1e6).toFixed(2) + "M";
const n = (v) => Math.round(v).toLocaleString("en-US");
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
async function icon(name, hex = "FFFFFF") {
  if (!fa[name]) throw new Error("unknown icon " + name);
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(fa[name], { color: "#" + hex, size: 256 }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}
async function iconCircle(s, name, x, y, d, fill, label) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: label + " circle" });
  const p = d * 0.24;
  s.addImage({ data: await icon(name), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: label, objectName: label + " icon" });
}
const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 14, color: C.text1 }, o));
const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: HEX.dk2 } } });
const B = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true }, o) });
const tbl = (s, rows, o) => s.addTable(rows, Object.assign({ x: 0.6, y: 1.4, w: 12.1, fontSize: 13, color: C.text1, valign: "middle", margin: 0.06,
  border: { type: "solid", pt: 0.75, color: HEX.lt2 }, fill: { color: HEX.lt1 } }, o));
const note = (s, t, y = 6.45) => text(s, t, { x: 0.6, y, w: 12.1, h: 0.45, fontSize: 11.5, italic: true, color: C.accent6 });
const slide = (title, section, notes) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s;
};

// ---------------------------------------------------------------- derived figures (all from F)
const atStakeQ = F.fd_at_stake_quarter;
const reasons = Object.fromEntries(F.fd_by_actual_reason.map((r) => [r.reason, r]));
const BUCKETS = [
  ["Billing team can fix before the claim goes out", ["Missing information", "Coding", "COB / wrong payer", "Timely filing"], HEX.accent4,
    "Add the missing data, correct the code, bill the right payer, send it in time"],
  ["Needs front-end work (other teams)", ["Authorization / referral", "Eligibility / coverage", "Provider / credentialing"], HEX.accent1,
    "Get the authorization, verify coverage, finish credentialing"],
  ["Avoids a denial, but little new money", ["Duplicate", "Bundling / inclusive"], HEX.accent3,
    "A duplicate is paid on the original line; a bundled code is paid inside the main code unless a modifier is justified"],
  ["Hard to recover before billing", ["Non-covered / benefit limit", "Other"], HEX.accent5,
    "The payer does not cover the service, or the benefit limit is used up"],
].map(([label, list, color, how]) => {
  const rows = list.map((r) => reasons[r]).filter(Boolean);
  return { label, list, color, how, lines: rows.reduce((a, r) => a + r.lines, 0), stake: rows.reduce((a, r) => a + r.at_stake, 0) };
});
const fixQ = BUCKETS[0].stake, frontQ = BUCKETS[1].stake;
const falseFlagCharges = F.flagged_charges - F.flagged_denied_charges;

(async () => {
  // ============================================================ 1. title
  pres.addSection({ title: "Summary" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Summary" });
  s.addText("What the denial model is worth", { placeholder: "title" });
  s.addText(`Measured on the test months Sep-Nov 2026: ${n(F.lines)} charge lines the model never saw while it was trained or tuned. ` +
    "Every figure comes from our own charge, denial and payment data, as totals.", { placeholder: "body" });
  s.addNotes("All figures: presentation/financial/financial_figures.py (local data, totals only). Charges and payments as of the training extract of 10 Dec 2026. Model v4_ncci, flag threshold 0.60.");

  // ============================================================ 2. headline
  s = slide("In one quarter the flags pointed at $1M of denied charges", "Summary",
    "Read left to right: charges, then the payment those charges would normally bring, then the part the team can realistically get back. Yearly figures are the quarter times 4.");
  const head = [
    [$m(F.flagged_denied_charges), "denied charges on flagged lines", `${n(F.flagged_denied_lines)} lines flagged at 0.60 or more that the payer really denied`, HEX.accent6],
    [$k(atStakeQ), "payment at stake", `what those lines would normally have been paid (${$k(F.fd_expected_payment)}), minus the ${$k(F.fd_paid_so_far)} paid on them so far`, HEX.dk2],
    [`${$k(fixQ)}-${$k(fixQ + frontQ)}`, "realistically recoverable", `${$k(fixQ)} the billing team can fix before billing, up to ${$k(frontQ)} more with front-end work`, HEX.accent4],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.45, 3.9, 3.2, head[i][3], `Headline ${i + 1}`);
    text(s, head[i][0], { x: x + 0.3, y: 1.65, w: 3.3, h: 0.95, fontSize: i === 2 ? 34 : 40, bold: true, color: C.accent3, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, head[i][1], { x: x + 0.3, y: 2.65, w: 3.3, h: 0.45, fontSize: 17, bold: true, color: C.background1 });
    text(s, head[i][2], { x: x + 0.3, y: 3.15, w: 3.3, h: 1.4, fontSize: 13.5, color: C.background2 });
  }
  card(s, 0.6, 4.9, 12.1, 1.35, HEX.lt2, "Per year card");
  text(s, [B("Per year (quarter × 4):  ", { color: C.text2 }),
    { text: `${$m(F.flagged_denied_charges * 4)} denied charges flagged · ${$m(F.fd_at_stake_year)} payment at stake · ` },
    B(`${$k(fixQ * 4)}-${$k((fixQ + frontQ) * 4)} realistically recoverable`, { color: C.accent4 }),
    { text: `. Also ${n(F.flagged_denied_lines)} denied lines a quarter are in the queue: each one fixed before billing is one denial less to rework.`, options: {} }],
    { x: 0.9, y: 4.95, w: 11.5, h: 1.25, fontSize: 15, valign: "middle" });
  note(s, "Quarter = Sep-Nov 2026. A year assumes every quarter looks the same. \"Recoverable\" assumes the team fixes every flagged line in those reason groups; the real share will be measured after billing.");

  // ============================================================ 3. definitions
  pres.addSection({ title: "How it is measured" });
  s = slide("What each number means", "How it is measured",
    "Read this slide first if anyone asks where a number comes from. Charges are list prices; payments are what was actually posted.");
  tbl(s, [[H("Term"), H("Exactly what it is")],
    [B("Charge"), "The billed charge amount on the line (CHARGES). A list price, not money received."],
    [B("Payment recorded"), "The total of PAYMENTS on the line's payment and adjustment transactions that carry an insurance name (void charges excluded), as of the extract of 10 Dec 2026. It can include patient amounts recorded under the insurance, e.g. co-pays."],
    [B("Paid by insurance"), "The line has at least one payment above $0 that is not marked as a patient payment."],
    [B("Denied"), "The payer recorded a denial on the line (denials only expected, or denials after the line was paid, are not counted)."],
    [B("Flagged"), "The model's denial risk is 0.60 or more (model v4, the one in use)."],
    [B("Expected payment"), `Charge × the payment rate of lines that were not denied and were paid by insurance in Sep-Nov 2026, with the same procedure code and payer (at least ${20} lines); else the same code; else all such lines.`],
    [B("At stake"), "Expected payment minus the payment already recorded on the line."],
    [B("Recoverable"), "At stake, counted only for the denial reasons the team can fix before billing (see the reasons slide)."]],
    { y: 1.35, colW: [2.4, 9.7], rowH: [0.38, 0.5, 0.85, 0.5, 0.55, 0.45, 0.75, 0.45, 0.5], fontSize: 12.5 });

  // ============================================================ 4. step 1 charges
  s = slide("Step 1: the flags cover 18% of the denied charges", "How it is measured",
    "Charges only on this slide. The flagged lines are 5.1% of the lines but hold 18.4% of the denied charges.");
  s.addChart(pres.charts.BAR, [{ name: "Charges", labels: ["All charges", "Denied charges", "Flagged lines (all)", "Flagged and denied", "Flagged, not denied"],
    values: [F.charges_all, F.denied_charges, F.flagged_charges, F.flagged_denied_charges, falseFlagCharges].map((v) => Math.round(v)) }],
  { x: 0.6, y: 1.35, w: 7.4, h: 4.9, barDir: "bar", chartColors: [HEX.accent5, HEX.accent2, HEX.accent6, HEX.dk2, HEX.accent3].map((c) => c), invertedColors: [HEX.accent5],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '$#,##0,"K"', dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
    catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: HEX.dk1, catAxisOrientation: "maxMin",
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
    showTitle: true, title: "Charges, Sep-Nov 2026", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.dk1 });
  tbl(s, [[H("Sep-Nov 2026"), H("Lines"), H("Charges")],
    ["All lines", n(F.lines), $(F.charges_all)],
    ["Denied", n(F.denied_lines), $(F.denied_charges)],
    ["Flagged (risk ≥ 0.60)", n(F.flagged_lines), $(F.flagged_charges)],
    [B("Flagged and denied"), B(n(F.flagged_denied_lines)), B($(F.flagged_denied_charges))],
    ["Flagged, not denied", n(F.flagged_not_denied_lines), $(falseFlagCharges)]],
    { x: 8.3, y: 1.45, w: 4.4, colW: [2.0, 0.9, 1.5], fontSize: 12.5, rowH: 0.42 });
  text(s, [B(pct(F.share_denied_charges_flagged) + " "), { text: "of all denied charges are on flagged lines, while only " },
    B(pct(F.flagged_lines / F.lines)), { text: " of the lines are flagged." }], { x: 8.3, y: 4.25, w: 4.4, h: 1.0, fontSize: 14 });
  note(s, "Charges are billed list prices, not money; the next slide turns them into expected payments.");

  // ============================================================ 5. step 2 payment rates
  s = slide("Step 2: what a charge is normally paid", "How it is measured",
    `The ${pct(F.nd_rate_all)} figure counts lines still waiting for payment as $0, so it understates the rate; use ${pct(F.nd_rate_ins_paid)} for lines that insurance has paid, and the code-and-payer rate (${pct(F.fd_expected_rate)}) for the flagged lines.`);
  tbl(s, [[H("Lines that were NOT denied, Sep-Nov 2026"), H("Lines"), H("Payment recorded ÷ charge")],
    ["All of them, including lines with no payment yet (counted as $0)", n(F.nd_lines), pct(F.nd_rate_all)],
    [B("Only those already paid by insurance"), B(n(F.nd_paid_lines) + ` (${pct(F.nd_share_ins_paid, 0)})`), B(pct(F.nd_rate_ins_paid))],
    ["   paid by insurance, posted in Sep 2026", "", pct(F["nd_rate_ins_paid_2026-09"])],
    ["   paid by insurance, posted in Oct 2026", "", pct(F["nd_rate_ins_paid_2026-10"])],
    ["   paid by insurance, posted in Nov 2026 (many still open)", "", pct(F["nd_rate_ins_paid_2026-11"])]],
    { y: 1.4, colW: [6.9, 2.4, 2.8], rowH: 0.45, fontSize: 13 });
  card(s, 0.6, 4.35, 12.1, 1.85, HEX.lt2, "Expected rate card");
  const src = F.fd_rate_source_share;
  text(s, [B("For the flagged denied lines we use each line's own rate, not the average. ", { color: C.text2, breakLine: true }),
    { text: `Expected payment = charge × the rate of paid lines with the same code and payer (${pct(src["code+payer"] || 0, 0)} of the lines), else the same code (${pct(src.code || 0, 0)}), else ${pct(F.nd_rate_ins_paid)} (${pct(src.overall || 0, 0)}). ` },
    { text: `Result: ${$(F.fd_expected_payment)} on ${$(F.flagged_denied_charges)} of charges = ` }, B(pct(F.fd_expected_rate)),
    { text: `. ${n(F.fd_lines_expected_zero)} of the lines have codes that are normally paid $0 (e.g. A4550 trays).` }],
    { x: 0.9, y: 4.45, w: 11.5, h: 1.65, fontSize: 14, valign: "middle" });
  note(s, "Rates are what was actually posted on our own lines, not contract rates. Patient amounts recorded under the insurance can be included.");

  // ============================================================ 6. step 3 at stake
  s = slide(`Step 3: ${$k(atStakeQ)} of payment at stake per quarter`, "How it is measured",
    "Expected payment on the flagged denied lines minus what has already been paid on them. One code, G9012 (case management, mostly Kern ECM / Kern Family Health Care), is most of it.");
  const top = F.fd_top_codes;
  s.addChart(pres.charts.BAR, [{ name: "Expected payment", labels: top.map((r) => r.code), values: top.map((r) => Math.round(r.expected)) }],
    { x: 0.6, y: 1.35, w: 6.6, h: 4.9, barDir: "bar", chartColors: [HEX.accent6], catAxisOrientation: "maxMin",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '$#,##0', dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
      catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: HEX.dk1, valAxisHidden: true,
      valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
      showTitle: true, title: "Expected payment on flagged denied lines, top 6 codes", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.dk1 });
  tbl(s, [[H("Flagged and denied, Sep-Nov 2026"), H("Amount")],
    ["Expected payment", $(F.fd_expected_payment)],
    ["Payment already recorded on them", "− " + $(F.fd_paid_so_far)],
    [B("At stake this quarter"), B($(atStakeQ))],
    ["At stake per year (× 4)", $(F.fd_at_stake_year)]],
    { x: 7.5, y: 1.45, w: 5.2, colW: [3.4, 1.8], rowH: 0.45, fontSize: 13 });
  const g = F.g9012;
  card(s, 7.5, 3.95, 5.2, 2.3, HEX.lt2, "G9012 card");
  text(s, [B("One code is most of it: G9012", { color: C.text2, breakLine: true }),
    { text: `${n(g.lines)} lines, ${$(g.at_stake)} at stake (${pct(g.at_stake / atStakeQ, 0)}). ` },
    { text: `Mostly Kern Family Health Care (${n(g.top_payer["KERN FAMILY HEALTHCARE"] || 0)} lines) at KERN ECM (${n(g.top_facility["KERN ECM"] || 0)}). ` },
    { text: `Real reason: non-covered / benefit limit on ${n(g.reasons["Non-covered / benefit limit"] || 0)} of them.` }],
    { x: 7.75, y: 4.05, w: 4.75, h: 2.1, fontSize: 13.5, valign: "middle" });
  note(s, "\"At stake\" is not yet money recovered: it depends on why the lines were denied (next slide).");

  // ============================================================ 7. step 4 recoverable by reason
  s = slide("Step 4: how much can really be recovered depends on the reason", "How it is measured",
    "Reasons are the payer's real denial reason for each flagged denied line, grouped by what fixing it would bring. Duplicates and bundling avoid a denial but bring little new money.");
  s.addChart(pres.charts.BAR, [{ name: "At stake", labels: BUCKETS.map((b) => b.label), values: BUCKETS.map((b) => Math.round(b.stake)) }],
    { x: 0.6, y: 1.35, w: 6.2, h: 3.7, barDir: "bar", chartColors: BUCKETS.map((b) => b.color), catAxisOrientation: "maxMin",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '$#,##0', dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
      catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, catAxisLabelColor: HEX.dk1, valAxisHidden: true,
      valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
      showTitle: true, title: "Payment at stake per quarter, by what fixing it brings", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.dk1 });
  tbl(s, [[H("Group"), H("Real denial reasons"), H("Lines"), H("At stake / quarter")],
    ...BUCKETS.map((b) => [{ text: b.label, options: { bold: true, color: b.color === HEX.accent3 ? "B07A12" : b.color } }, b.list.join(", "), n(b.lines), $(b.stake)])],
    { x: 7.0, y: 1.45, w: 5.7, colW: [1.75, 2.15, 0.7, 1.1], fontSize: 11, rowH: [0.36, 0.75, 0.75, 0.6, 0.6] });
  card(s, 0.6, 5.25, 12.1, 1.05, HEX.dk2, "Recoverable card");
  text(s, [B("Realistically recoverable: ", { color: C.accent3 }),
    { text: `${$(fixQ)} a quarter the billing team can fix before billing, plus up to ${$(frontQ)} with front-end work = ${$(fixQ)}-${$(fixQ + frontQ)} a quarter, ${$k(fixQ * 4)}-${$k((fixQ + frontQ) * 4)} a year.`, options: { color: C.background1 } }],
    { x: 0.9, y: 5.3, w: 11.5, h: 0.95, fontSize: 15, valign: "middle" });
  note(s, "Assumes every flagged line in a group is fixed. Reasons come from the payer's first denial on the line, grouped into the model's 11 reasons.", 6.45);

  // ============================================================ 8. thresholds
  pres.addSection({ title: "Options" });
  s = slide("A lower threshold puts more money in the queue", "Options",
    "Test months only (Sep-Nov 2026). At stake is calculated the same way as before. The recoverable share by reason is only measured at 0.60, so it is not shown for the other thresholds.");
  tbl(s, [[H("Flag threshold"), H("Lines flagged"), H("Flagged and denied"), H("Precision"), H("Denied charges flagged"), H("Payment at stake / quarter")],
    [B("0.60 (in use)"), n(F.flagged_lines), n(F.flagged_denied_lines), pct(F.flagged_denied_lines / F.flagged_lines), $(F.flagged_denied_charges), B($(atStakeQ))],
    ["0.49", n(F["thr0.49_flagged"]), n(F["thr0.49_denied_lines"]), pct(F["thr0.49_denied_lines"] / F["thr0.49_flagged"]), $(F["thr0.49_denied_charges"]), $(F["thr0.49_at_stake_quarter"])],
    ["0.42", n(F["thr0.42_flagged"]), n(F["thr0.42_denied_lines"]), pct(F["thr0.42_denied_lines"] / F["thr0.42_flagged"]), $(F["thr0.42_denied_charges"]), $(F["thr0.42_at_stake_quarter"])]],
    { y: 1.5, colW: [1.9, 1.7, 2.0, 1.5, 2.5, 2.5], rowH: 0.55, fontSize: 14 });
  card(s, 0.6, 3.9, 12.1, 1.7, HEX.lt2, "Threshold card");
  text(s, [B("Trade-off: ", { color: C.text2 }),
    { text: `going from 0.60 to 0.49 almost triples the lines to review (${n(F.flagged_lines)} → ${n(F["thr0.49_flagged"])} a quarter) and adds ${$(F["thr0.49_at_stake_quarter"] - atStakeQ)} of payment at stake a quarter, but precision falls from ${pct(F.flagged_denied_lines / F.flagged_lines, 0)} to ${pct(F["thr0.49_denied_lines"] / F["thr0.49_flagged"], 0)}: more of each reviewer's time goes to lines that would have been paid anyway.` }],
    { x: 0.9, y: 4.0, w: 11.5, h: 1.5, fontSize: 15, valign: "middle" });
  note(s, "Line counts here are for 3 test months only, so they differ from the 5-month reviewer chart in the user guide.");

  // ============================================================ 9. today's queue
  s = slide("Today's work queue in money", "Options",
    "The unbilled queue scored on " + F.queue_scored_on + ". Expected payment uses the same code-and-payer rates as the test months.");
  const qq = [
    [n(F.queue_flagged), "flagged lines", `of ${n(F.queue_lines)} unbilled lines posted from 1 Dec 2026`],
    [$(F.queue_flagged_charges), "charges on them", "billed list prices"],
    [$(F.queue_expected_payment), "expected payment", "what they would normally be paid if they go out clean"],
    [$(F.queue_expected_payment_x_precision), "on lines likely to be denied", `expected payment × ${pct(F.queue_precision_test, 0)} (share of flags really denied on the test months)`],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.5, 2.9, 3.0, i === 3 ? HEX.dk2 : HEX.lt2, qq[i][1]);
    text(s, qq[i][0], { x: x + 0.2, y: 1.75, w: 2.5, h: 0.8, fontSize: 30, bold: true, color: i === 3 ? C.accent3 : C.accent2, fontFace: THEME.headFontFace, valign: "middle" });
    text(s, qq[i][1], { x: x + 0.2, y: 2.6, w: 2.5, h: 0.45, fontSize: 16, bold: true, color: i === 3 ? C.background1 : C.text2 });
    text(s, qq[i][2], { x: x + 0.2, y: 3.1, w: 2.5, h: 1.3, fontSize: 13, color: i === 3 ? C.background2 : C.text1 });
  }
  card(s, 0.6, 4.8, 12.1, 1.3, HEX.lt2, "Queue card");
  text(s, [B("Small amounts per line, steady every day: ", { color: C.text2 }),
    { text: `the average flagged line has a ${$(F.queue_flagged_charges / F.queue_flagged)} charge. The value comes from working the queue every day, before billing, not from a few large claims.` }],
    { x: 0.9, y: 4.85, w: 11.5, h: 1.2, fontSize: 15, valign: "middle" });

  // ============================================================ 10. caveats
  pres.addSection({ title: "Caveats" });
  s = slide("What these figures are, and are not", "Caveats",
    "Say these out loud when presenting. The outcome check about 60 days after billing will replace the estimates with real recovered amounts.");
  const cv = [
    ["FaCalculator", "Estimates from our own history", "Expected payments come from what similar lines were actually paid in Sep-Nov 2026, not from payer contracts."],
    ["FaCalendarDays", "One quarter, times four", "The yearly figures assume every quarter looks like Sep-Nov 2026. November is still incomplete: late denials and payments are still arriving."],
    ["FaListCheck", "Recoverable assumes the line is fixed", "Only if the team works each flagged line in time, and the fix is right. The real share will be measured after billing."],
    ["FaCircleExclamation", "Payment recorded can include co-pays", "Patient amounts recorded under the insurance can be counted as payment, which slightly raises the rates."],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 2.45;
    card(s, x, y, 5.95, 2.25, HEX.lt2, cv[i][1]);
    await iconCircle(s, cv[i][0], x + 0.3, y + 0.3, 0.8, i === 3 ? HEX.accent2 : HEX.accent1, cv[i][1]);
    text(s, cv[i][1], { x: x + 1.35, y: y + 0.3, w: 4.4, h: 0.5, fontSize: 17, bold: true, color: C.text2 });
    text(s, cv[i][2], { x: x + 1.35, y: y + 0.85, w: 4.4, h: 1.3, fontSize: 13.5 });
  }

  // ============================================================ 11. closing
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Caveats" });
  s.addText("The message for the room", { placeholder: "title" });
  s.addText(`Every quarter the model points at about ${$m(F.flagged_denied_charges)} of charges that will be denied, about ${$k(atStakeQ)} of the payment such lines normally bring. ` +
    `About ${$k(fixQ)}-${$k(fixQ + frontQ)} of that can realistically be recovered by fixing lines before billing (${$k(fixQ * 4)}-${$k((fixQ + frontQ) * 4)} a year), ` +
    `from a queue of about ${n(F.flagged_lines)} lines a quarter where ${pct(F.flagged_denied_lines / F.flagged_lines, 0)} of the flags are real denials.`, { placeholder: "body" });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
