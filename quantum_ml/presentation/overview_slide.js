// "How the study works" map slide. Shapes carry objectName "aN_..." so the click animation can reveal them in order.
module.exports = function addOverview(pres, { C, HEX, kicker, card }) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Our study" });
  kicker(s, "Our study: the full map", HEX.green);
  s.addText("How the study works, step by step", { placeholder: "title" });

  const badge = (n, x, y, fill, name) => s.addText(String(n), {
    shape: pres.shapes.OVAL, x, y, w: 0.3, h: 0.3, fill: { color: fill }, line: { color: HEX.navy, width: 1 },
    fontSize: 11, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name });
  const step = (n, x, y, w, h, fill, title, note, tag, badgeFill = HEX.orange) => {
    card(s, x, y, w, h, fill, `${tag}_box${n}`);
    badge(n, x + 0.08, y + (h - 0.3) / 2, badgeFill, `${tag}_num${n}`);
    s.addText([{ text: title, options: { bold: true, fontSize: 12, breakLine: true } }, { text: note, options: { fontSize: 10 } }], {
      x: x + 0.46, y: y + 0.03, w: w - 0.52, h: h - 0.06, color: C.text1, margin: 0, valign: "middle", isTextBox: true,
      objectName: `${tag}_txt${n}` });
  };
  const head = (text, x, w, colorHex, tag) => s.addText(text, { x, y: 1.32, w, h: 0.26, fontSize: 12, bold: true,
    color: colorHex, margin: 0, isTextBox: true, objectName: `${tag}_head` });
  const line = (x, y, w, h, tag, arrow) => s.addShape(pres.shapes.LINE, { x, y, w, h,
    line: { color: HEX.navy, width: 1.5, ...(arrow ? { endArrowType: "triangle" } : {}) }, objectName: tag });

  // ---- stage 1: prepare the data (x 0.5 .. 3.5)
  const ax = 0.5, aw = 3.0, bh = 0.52, gap = 0.08, y0 = 1.62;
  const A = [
    ["CT data: 97 patients", "384 numbers per slice (379 used)"],
    ["Split by patient", "77 to learn · 20 hidden until the end"],
    ["Shrink to 4, 6 or 8 numbers", "PCA or cluster averages"],
    ["Numbers become angles", "0 to π, one per qubit"],
    ["Pick 20 slices per patient", "random; only hgb_full uses all slices"],
  ];
  head("1  PREPARE THE DATA", ax, aw, "5E5E5E", "a01");
  A.forEach(([t, nte], i) => step(i + 1, ax, y0 + i * (bh + gap), aw, bh, "FFFFFF", t, nte, `a0${i + 1}`));

  // ---- stage 2: seven models (x 3.85 .. 6.4)
  const bx = 3.85, bw = 2.55;
  head("2  TRAIN SEVEN MODELS", bx, bw, "534AB7", "a06");
  step(6, bx, 3.05, bw, 0.62, "E6E1F4", "3 quantum models", "q_product, q_iqp, vqr", "a06", "B9AEE0");
  s.addText("same inputs, angles and slices", { x: bx, y: 3.69, w: bw, h: 0.25, fontSize: 10,
    italic: true, color: C.text1, align: "center", margin: 0, isTextBox: true, objectName: "a06_same" });
  step(6, bx, 3.97, bw, 0.62, "D9EEF2", "4 classical models", "rbf_krr, mlp, hgb_sub, hgb_full", "a06_c", "7FD3DC");
  line(ax + aw, 4.28, 3.68 - ax - aw, 0, "a06_l0");
  line(3.68, 3.36, 0, 0.92, "a06_l1");
  line(3.68, 3.36, bx - 3.68, 0, "a06_arr1", true);
  line(3.68, 4.28, bx - 3.68, 0, "a06_arr2", true);

  // ---- the CV loop around steps 3-6
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.38, y: 2.82, w: 6.17, h: 2.27, rectRadius: 0.12, fill: { type: "none" },
    line: { color: HEX.red, width: 1.75, dashType: "dash" }, objectName: "a07_loop" });
  s.addText("↻ steps 3–6 repeated in each of 5 folds, on that fold's training patients only", { x: 0.55, y: 4.78, w: 5.9, h: 0.26,
    fontSize: 10.5, bold: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "a07_label" });

  // ---- stage 3: evaluate (x 6.95 .. 9.5)
  const cx = 6.95, cw = 2.55;
  head("3  EVALUATE", cx, cw, "993C1D", "a08");
  line(6.55, 3.3, 0.2, 0, "a08_l1");
  line(6.75, 1.93, 0, 1.37, "a08_l2");
  line(6.75, 1.93, 0.2, 0, "a08_l3", true);
  step(7, cx, 1.62, cw, 0.62, "FFFFFF", "Choose the best setup", "lowest CV error, for each model", "a08", HEX.red);
  step(8, cx, 2.44, cw, 0.62, "FFFFFF", "Refit on all 77 patients", "best setup, 20 slices per patient", "a09", HEX.red);
  step(9, cx, 3.26, cw, 0.62, "FFFFFF", "Final test, once", "20 hidden patients · error = RMSE", "a10", HEX.red);
  s.addText("Results → next slides", { x: cx, y: 4.08, w: cw, h: 0.35, fontSize: 13, bold: true, italic: true,
    color: C.accent5, align: "center", margin: 0, isTextBox: true, objectName: "a10_next" });
  s.addNotes("This is the map of the whole study. Stage 1 prepares the data: 97 patients, 384 numbers per slice, of which 379 vary. We split by patient: 77 to learn from, 20 hidden until the very end. Then we shrink the numbers to 4, 6 or 8, either PCA components or Study 2's cluster averages, turn each into an angle between 0 and pi for one qubit, and pick 20 random slices per patient. Stage 2 trains seven models, three quantum and four classical, all with the same inputs, angles and slices; only hgb_full uses all slices. Important: steps 3 to 6 were repeated inside each of the 5 cross-validation folds, using only that fold's training patients, so the hidden patients never influence anything. Stage 3: we chose the setup with the lowest cross-validation error, refit on all 77 patients, and tested once on the 20 hidden patients, measuring the error as RMSE. The results follow on the next slides.");
  return s;
};
