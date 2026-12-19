// Quantum ML presentation (Study 3). Every number comes from quantum_ml/README.md / Report 4 / results files.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const THEME = {
  name: "Quantum Map",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2D3D", lt1: "FFFFFF", dk2: "16222F", lt2: "E7F2F5",
    accent1: "F6A623", accent2: "3FB8C4", accent3: "6CC04A", accent4: "8E7CC3",
    accent5: "E4572E", accent6: "2E86DE", hlink: "2E86DE", folHlink: "8E7CC3",
  },
};
const HEX = { navy: "1F2D3D", ink: "16222F", panel: "D3E9EF", light: "E7F2F5", orange: "F6A623",
  teal: "3FB8C4", green: "6CC04A", purple: "8E7CC3", red: "E4572E", blue: "2E86DE", grey: "9AA6B2" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Karen Emad Hanna Allah";
pres.title = "CT Slice Localization: Quantum Machine Learning in Simulation";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.background1 },
  objects: [
    { rect: { x: 0, y: 0, w: 10, h: 5.625, fill: { color: C.text2 } } },
  ],
  slideNumber: { x: 9.3, y: 5.25, w: 0.5, h: 0.25, fontSize: 10, color: C.background2, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.62, w: 9, h: 0.62, fontSize: 28,
        bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Karen Emad Hanna Allah  ·  CT slice localization, Study 3: quantum ML",
        options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 10, color: C.text1, transparency: 35, margin: 0 } } },
  ],
  slideNumber: { x: 9.3, y: 5.25, w: 0.5, h: 0.25, fontSize: 10, color: C.text1, align: "right" },
});

// ------------------------------------------------------------------ helpers
function kicker(slide, text, colorHex = HEX.orange, x = 0.5, y = 0.22) {
  const w = 0.105 * text.length + 0.45;
  slide.addText(text.toUpperCase(), {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, x, y, w, h: 0.32,
    fill: { color: colorHex }, line: { color: HEX.navy, width: 1.5 },
    fontSize: 11, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0,
    fontFace: "Arial", isTextBox: true, objectName: "Section tag",
  });
}
function card(slide, x, y, w, h, fillHex, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fillHex },
    line: { color: HEX.navy, width: 1.5 }, objectName: name });
}
function gif(slide, file, x, y, w, alt) {
  slide.addImage({ path: file, x, y, w, h: w * 9 / 16, altText: alt, objectName: alt });
}
function para(slide, runs, opt) {
  slide.addText(runs, { isTextBox: true, color: C.text1, fontSize: 15, valign: "top", margin: 0,
    paraSpaceAfter: 8, ...opt });
}
const b = (t, extra = {}) => ({ text: t, options: { bold: true, ...extra } });
const n = (t, extra = {}) => ({ text: t, options: { ...extra } });

// ================================================================== 1. Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
kicker(s, "DS630 · Advanced Bayesian Inference", HEX.orange, 0.6, 0.7);
s.addText("CT Slice Localization:\nQuantum Machine Learning in Simulation", {
  x: 0.6, y: 1.2, w: 8.8, h: 1.3, fontSize: 32, bold: true, color: C.background1, fontFace: "Arial",
  valign: "top", margin: 0, isTextBox: true, objectName: "Deck title" });
s.addText("Do quantum models predict where a CT slice sits in the body better than classical models, when both get the same inputs and the same training data?", {
  x: 0.6, y: 2.75, w: 6.8, h: 0.85, fontSize: 16, italic: true, color: C.background2, valign: "top", margin: 0,
  isTextBox: true, objectName: "Research question" });
s.addText([b("Karen Emad Hanna Allah", { breakLine: true }), n("December 2026", { fontSize: 13 })], {
  x: 0.6, y: 4.2, w: 6, h: 0.8, fontSize: 18, color: C.background1, margin: 0, isTextBox: true, objectName: "Presenter" });
s.addImage({ path: "qubit_badge.png", x: 7.75, y: 3.55, w: 1.65, h: 1.65, objectName: "Qubit badge",
  altText: "A qubit drawn as a sphere with an arrow" });
s.addNotes("This is the third study on the CT slice data. Studies 1 and 2 compared feature selection and feature clustering with classical models. Study 3 asks one question: if quantum models and classical models get exactly the same inputs, the same training rows and the same protocol, do the quantum models predict slice position better? Everything quantum was simulated on a computer.");

// ================================================================== 2. Classical vs quantum
pres.addSection({ title: "Quantum computing concepts" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Quantum computing concepts" });
kicker(s, "Classical vs quantum");
s.addText("Bits hold one state; qubits hold many at once", { placeholder: "title" });
gif(s, "gif_classical_quantum.gif", 0.5, 1.45, 5.9, "Animation: three bits flip through one state at a time, three qubits hold all eight states together");
card(s, 6.7, 1.45, 2.8, 3.32, "FFFFFF", "Doubling card");
s.addText("Each extra qubit doubles the list of numbers a computer must track", {
  x: 6.9, y: 1.58, w: 2.45, h: 0.75, fontSize: 13, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
const dbl = [["4 qubits", "16"], ["6 qubits", "64"], ["8 qubits", "256"], ["20 qubits", "≈ 1 million"]];
dbl.forEach(([q, v], i) => {
  const y = 2.45 + i * 0.55;
  s.addText(q, { x: 6.9, y, w: 1.05, h: 0.42, fontSize: 13, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText(v, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, x: 7.95, y, w: 1.4, h: 0.42,
    fill: { color: [HEX.teal, HEX.green, HEX.orange, HEX.red][i] }, line: { color: HEX.navy, width: 1 },
    fontSize: 14, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0, isTextBox: true });
});
s.addNotes("A classical bit is 0 or 1, one state at a time, and bits are independent. A qubit can hold a mix of 0 and 1, and a group of qubits holds all combinations together until it is measured. To describe them, a computer must store one number for every combination: 16 numbers at 4 qubits, 64 at 6, 256 at 8 and about a million at 20. This is why small circuits are easy to simulate and large ones are not.");

// ================================================================== 3. Superposition
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Quantum computing concepts" });
kicker(s, "Superposition");
s.addText("A qubit can be 0 and 1 at the same time", { placeholder: "title" });
gif(s, "gif_superposition.gif", 0.5, 1.45, 5.9, "Animation: a rotation turns a sure 0 into an equal mix; measuring gives 0 or 1 with 50% chance each");
para(s, [
  b("Like an arrow pointing between 0 and 1.", { breakLine: true }),
  n("An ordinary bit is either 0 or 1. A qubit can hold a mix of both.", { breakLine: true }),
  b("Measuring gives just one answer, ", {}), n("0 or 1, with a chance set by the arrow. A 90° rotation gives 50% / 50%.", { breakLine: true }),
], { x: 6.7, y: 1.5, w: 2.85, h: 2.2 });
card(s, 6.7, 3.75, 2.85, 1.02, HEX.panel, "In our models card");
para(s, [b("In our models: "), n("each input rotates one qubit, so a slice's feature value is stored in the mix.")],
  { x: 6.85, y: 3.85, w: 2.6, h: 0.85, fontSize: 13 });
s.addNotes("Superposition: the arrow can point anywhere between 0 at the top and 1 at the bottom. When we measure, we get only one answer, 0 or 1, and the arrow's direction sets the chances. In the animation, a 90 degree rotation turns a sure 0 into an equal mix, so each answer comes up half the time. In our models, each input value rotates one qubit by an angle, which is how the CT features go into the circuit.");

// ================================================================== 4. Entanglement
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Quantum computing concepts" });
kicker(s, "Entanglement");
s.addText("Entangled qubits are linked", { placeholder: "title" });
gif(s, "gif_entanglement.gif", 0.5, 1.45, 5.9, "Animation: after the linking gate only outcomes 00 and 11 remain; measuring A tells you B");
para(s, [
  b("They can no longer be described one at a time.", { breakLine: true }),
  n("Each qubit alone looks random, yet both always give the same answer: after the linking gate (CNOT) only 00 and 11 are possible.", { breakLine: true }),
  b("Knowing A tells you B."),
], { x: 6.7, y: 1.5, w: 2.85, h: 2.2, fontSize: 14 });
card(s, 6.7, 3.75, 2.85, 1.02, HEX.panel, "In our models card");
para(s, [b("In our models: "), n("CNOT gates in the vqr and the q_iqp kernel combine features. q_product has no entanglement.")],
  { x: 6.85, y: 3.85, w: 2.6, h: 0.85, fontSize: 13 });
s.addNotes("Entanglement: two qubits become linked. In the animation, qubit A is put into a mix, then a linking gate called CNOT connects it to B. After that, only the outcomes 00 and 11 are possible. Each qubit on its own still looks random, but they always agree, so knowing A tells you B. In our study, the variational circuit and the q_iqp kernel use entangling gates; the q_product kernel deliberately has none, so we can compare with and without entanglement.");

// ================================================================== 4b. CNOT
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Quantum computing concepts" });
kicker(s, "CNOT: the linking gate");
s.addText("CNOT lets qubits influence each other", { placeholder: "title" });
gif(s, "gif_cnot.gif", 0.5, 1.45, 4.75, "Animation: CNOT goes through the four inputs; B is flipped only when A is 1");
card(s, 0.5, 4.22, 4.75, 0.55, HEX.panel, "Rule card");
para(s, [b("The rule, like an if statement: "), n("if A is 1, flip B; if A is 0, do nothing.")],
  { x: 0.62, y: 4.27, w: 4.55, h: 0.48, fontSize: 12.5, valign: "middle" });
card(s, 5.55, 1.45, 3.95, 1.75, "FFFFFF", "Why needed card");
para(s, [
  b("Why we need it", { breakLine: true, fontSize: 15 }),
  n("Rotations act on one qubit at a time: each qubit holds one input and works alone. CNOT makes one qubit depend on another, so the circuit can combine features.", { fontSize: 12.5 }),
], { x: 5.7, y: 1.55, w: 3.7, h: 1.6, paraSpaceAfter: 4 });
card(s, 5.55, 3.35, 3.95, 1.42, HEX.panel, "In our study card");
para(s, [
  b("In our study", { breakLine: true, fontSize: 14 }),
  n("q_product has no CNOT, so it is exactly a classical formula. q_iqp and the vqr link their qubits. Here linking made no real difference (CV RMSE 8.58 vs 8.70).", { fontSize: 12 }),
], { x: 5.7, y: 3.43, w: 3.7, h: 1.3, paraSpaceAfter: 3 });
s.addText("Without CNOT, every qubit works alone; CNOT lets qubits influence each other, which is what allows a quantum circuit to combine features.", {
  x: 0.5, y: 4.88, w: 9, h: 0.3, fontSize: 10.5, italic: true, color: C.text1, margin: 0, isTextBox: true, objectName: "Key sentence" });
s.addNotes("CNOT stands for controlled NOT. It works like an if statement between two qubits: if A is 1, flip B; if A is 0, leave B alone. The animation goes through all four inputs: 00 stays 00, 01 stays 01, 10 becomes 11 and 11 becomes 10. Why do we need it? The rotation gates act on one qubit at a time, and in our circuits each qubit holds one input, so without CNOT every qubit works alone and the circuit can never combine features. CNOT makes one qubit depend on another. When A is in a mix of 0 and 1, both branches of the if happen together, which is exactly how the entangled pair 00 or 11 on the previous slide is made. In our study, q_product has no CNOT, so it reduces to a classical formula, which our unit test confirmed. q_iqp and the variational circuit do link their qubits, but on this data it made no real difference: 8.58 against 8.70 in cross-validation.");

// ================================================================== 5. Interference
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Quantum computing concepts" });
kicker(s, "Interference", HEX.orange);
s.addText("Amplitudes can reinforce or cancel", { placeholder: "title" });
gif(s, "gif_interference.gif", 0.5, 1.45, 5.9, "Animation: two waves in step add up; two waves out of step cancel");
para(s, [
  b("Quantum interference: ", {}),
  n("quantum probability amplitudes can reinforce or cancel one another.", { breakLine: true }),
  n("Quantum algorithms use this effect to increase the probability of desired outcomes and reduce unwanted ones."),
], { x: 6.7, y: 1.5, w: 2.85, h: 2.2 });
card(s, 6.7, 3.75, 2.85, 1.02, HEX.panel, "In our models card");
para(s, [b("In our models: "), n("training the vqr adjusts its angles so the paths add up towards the right slice position.")],
  { x: 6.85, y: 3.85, w: 2.6, h: 0.85, fontSize: 13 });
s.addNotes("Interference: unlike probabilities, amplitudes can be positive or negative. When several paths lead to the same outcome, their amplitudes are added first and only then turned into a probability. In step, they reinforce; out of step, they cancel. Quantum algorithms use this to make the right answers more likely and the wrong ones less likely. In our variational circuit, training adjusts the angles so the paths add up towards the right slice position.");

// ================================================================== 6. Hardware: microwaves + cooling
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Quantum computing concepts" });
kicker(s, "On real hardware", HEX.teal);
s.addText("Microwaves control qubits; cold protects them", { placeholder: "title" });
gif(s, "gif_microwave.gif", 0.5, 1.45, 4.75, "Animation: a microwave pulse rotates a qubit; a pulse between two qubits entangles them");
card(s, 0.5, 4.22, 4.75, 0.55, HEX.panel, "Control card");
para(s, [b("Control: "), n("microwave pulses change a qubit's state; a pulse between two qubits entangles them.")],
  { x: 0.62, y: 4.27, w: 4.55, h: 0.48, fontSize: 12, valign: "middle" });
card(s, 5.55, 1.45, 3.95, 1.75, "FFFFFF", "Temperature card");
s.addText("≈ −273.1 °C", { x: 5.7, y: 1.55, w: 3.7, h: 0.6, fontSize: 32, bold: true, color: C.accent5, margin: 0,
  fontFace: "Arial", isTextBox: true, objectName: "Temperature" });
para(s, [n("A few hundredths of a kelvin above absolute zero (0 K = −273.15 °C).")],
  { x: 5.7, y: 2.2, w: 3.7, h: 0.9, fontSize: 14 });
card(s, 5.55, 3.35, 3.95, 1.42, HEX.panel, "Cooling card");
para(s, [b("Cooling: "), n("quantum computers operate at very low temperatures to reduce thermal noise and unwanted interactions that can disturb qubits and cause them to lose quantum coherence.")],
  { x: 5.7, y: 3.43, w: 3.7, h: 1.3, fontSize: 12.5 });
s.addText("Cooling protects the quantum state; interference is a principle used in computation. Our study used a noise-free simulator, not real hardware.", {
  x: 0.5, y: 4.88, w: 9, h: 0.3, fontSize: 10.5, italic: true, color: C.text1, margin: 0, isTextBox: true, objectName: "Distinction note" });
s.addNotes("How real quantum computers do this. We change the state of a qubit, the direction of its arrow, using microwave pulses. If we apply a microwave pulse between two qubits, we can entangle them. The machines have to be extremely cold: a few hundredths of a kelvin above absolute zero, which is about minus 273.1 degrees Celsius. The cold reduces thermal noise and unwanted interactions that would disturb the qubits and make them lose coherence. Note the difference: cooling protects the quantum state, while interference, from the previous slide, is a principle used in the computation itself. Our study did not use real hardware; everything ran on an exact, noise-free simulator.");

// ================================================================== 7. Where we used quantum
pres.addSection({ title: "Our study" });
require("./overview_slide.js")(pres, { C, HEX, kicker, card });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Our study" });
kicker(s, "Where quantum enters our study", HEX.green);
s.addText("From a CT slice to a quantum prediction", { placeholder: "title" });
const steps = [
  ["CT slice", "384 features describing bone and air", HEX.grey],
  ["Reduce to d inputs", "PCA components or Study 2 cluster averages; d = 4, 6, 8", HEX.green],
  ["Inputs → angles", "each input becomes an angle in [0, π] that rotates one qubit", HEX.orange],
];
steps.forEach(([h, d], i) => {
  const x = 0.5 + i * 2.35;
  card(s, x, 1.5, 2.05, 1.45, i === 0 ? "FFFFFF" : (i === 1 ? "E3F3DA" : "FDEBC8"), `Step ${i + 1}`);
  s.addText([b(h, { breakLine: true, fontSize: 14 }), n(d, { fontSize: 12 })], { x: x + 0.12, y: 1.6, w: 1.82, h: 1.28,
    color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText("→", { x: x + 2.05, y: 1.95, w: 0.3, h: 0.5, fontSize: 22, bold: true, color: C.text1, align: "center",
    margin: 0, isTextBox: true });
});
card(s, 7.55, 1.5, 1.95, 3.27, "1F2D3D", "Output card");
s.addText([b("Predicted slice position", { breakLine: true, fontSize: 14 }), n("0 = head, 100 = feet", { fontSize: 12 })], {
  x: 7.65, y: 2.6, w: 1.75, h: 1.0, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
const branches = [
  ["Quantum kernel (q_product, q_iqp)", "compares the qubit states of two slices; the similarity feeds a Gaussian process", "D8E8FA"],
  ["Variational circuit (vqr)", "trainable rotations + entangling layers, 3 times; read qubit 0", "E6E1F4"],
];
branches.forEach(([h, d, f], i) => {
  const y = 3.15 + i * 0.85;
  card(s, 0.5, y, 6.7, 0.72, f, `Model branch ${i + 1}`);
  s.addText([b(h + ":  "), n(d)], { x: 0.65, y: y + 0.06, w: 6.45, h: 0.6, fontSize: 12.5, color: C.text1,
    valign: "middle", margin: 0, isTextBox: true });
  s.addText("→", { x: 7.2, y: y + 0.1, w: 0.35, h: 0.5, fontSize: 22, bold: true, color: C.text1, align: "center",
    margin: 0, isTextBox: true });
});
s.addText("Simulated on a PC with PennyLane: exact and noise-free. 77 development patients (43,275 slices), 20 test patients (10,162 slices).", {
  x: 0.5, y: 4.88, w: 9, h: 0.3, fontSize: 10.5, italic: true, color: C.text1, margin: 0, isTextBox: true });
s.addNotes("Here is where quantum enters. Each CT slice has 384 features. Each input needs its own qubit, so we reduce them to d inputs, either principal components or Study 2's cluster averages, with d equal to 4, 6 or 8. Each input is mapped to an angle between 0 and pi, which rotates one qubit. Then there are two kinds of quantum model. A quantum kernel compares the qubit states of two slices, and that similarity is used inside a Gaussian process. A variational circuit has trainable rotations and entangling layers, repeated three times, and we read one qubit to get the prediction. Everything was simulated exactly with PennyLane.");

// ================================================================== 7b. One real slice -> angles
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Our study" });
kicker(s, "Numbers to angles: a real slice", HEX.green);
s.addText("One slice becomes eight qubit angles", { placeholder: "title" });
const pcRows = [["PC1", "-0.43", "-9.90", "21.53", "54°"], ["PC2", "5.30", "-13.19", "12.32", "130°"],
  ["PC3", "-8.01", "-8.10", "11.55", "1°"], ["PC4", "0.74", "-12.23", "15.47", "84°"], ["PC5", "-0.32", "-11.64", "8.31", "102°"],
  ["PC6", "2.91", "-6.28", "8.14", "115°"], ["PC7", "0.90", "-6.62", "8.44", "90°"], ["PC8", "-2.84", "-6.21", "9.11", "40°"]];
const hdr = ["", "PCA value", "Low end", "High end", "Angle"].map(t => ({ text: t, options: { bold: true, color: HEX.navy,
  fill: { color: HEX.panel }, align: t ? "right" : "left" } }));
const body = pcRows.map((r, i) => r.map((t, j) => ({ text: t.replace("-", "−"), options: {
  bold: j === 0 || j === 4 || i === 2, align: j ? "right" : "left",
  color: (i === 2 && j === 4) ? HEX.red : HEX.navy, fill: { color: i === 2 ? "FDEBC8" : "FFFFFF" } } })));
s.addTable([hdr, ...body], { x: 0.5, y: 1.45, w: 4.6, colW: [0.7, 1.0, 0.95, 1.0, 0.95], rowH: 0.3, fontSize: 12,
  fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: "C9D6DC" }, margin: [0, 0.06, 0, 0.06], valign: "middle",
  objectName: "PCA to angle table" });
s.addImage({ path: "slice_qubits.png", x: 5.5, y: 1.45, w: 3.85, h: 3.85 * 3.4 / 4.6, objectName: "Eight qubits",
  altText: "Eight qubits, each arrow turned by the angle of one PCA number" });
para(s, [b("Patient 55, slice at position 50. "), n("379 bone/air numbers → 8 PCA numbers → each rescaled from its low end (0°) to its high end (180°) → 8 rotated qubits. PC3 sits at its low end, so qubit 3 stays at 0.")],
  { x: 5.35, y: 4.4, w: 4.15, h: 0.75, fontSize: 11 });
s.addText("Low and high ends = 1st and 99th percentiles of the training slices. Example: PCA fitted once on all 77 learning patients; in the study it was refitted in each fold.", {
  x: 0.5, y: 4.3, w: 4.6, h: 0.5, fontSize: 10, italic: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Here is one real slice from our data: patient 55, at position 50, the middle of the body. It starts as 379 bone and air numbers. PCA turns them into 8 summary numbers, PC1 to PC8. Each one is rescaled to an angle: its low end, the 1st percentile of the training slices, becomes 0 degrees, and its high end, the 99th percentile, becomes 180 degrees, which is pi. Each angle then rotates one qubit. For example, PC3 is minus 8.01, right at its low end of minus 8.10, so its angle is about 1 degree and qubit 3 stays pointing at 0. PC7 is in the middle of its range, so it gets 90 degrees, halfway. Every training and test slice goes through exactly these steps, and the classical models receive these same angles. For this illustration PCA was fitted once on all 77 learning patients; in the study it was refitted inside each fold, so exact values differ slightly.");

// ================================================================== 8. What we tried (fair test)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Our study" });
kicker(s, "What we tried", HEX.green);
s.addText("Seven models, one fair test", { placeholder: "title" });
const qm = [["q_product", "quantum kernel, no entanglement"], ["q_iqp", "quantum kernel, entangling"], ["vqr", "variational quantum regressor"]];
const cm = [["rbf_krr", "classical RBF kernel, matched to the quantum kernels"], ["mlp", "small neural network, same parameter count as the vqr"],
  ["hgb_sub", "gradient boosting, same subsample"], ["hgb_full", "gradient boosting, all training rows"]];
card(s, 0.5, 1.45, 3.0, 3.32, "E6E1F4", "Quantum models card");
s.addText("QUANTUM", { x: 0.65, y: 1.55, w: 2.7, h: 0.3, fontSize: 12, bold: true, color: C.accent4, margin: 0, isTextBox: true });
s.addText(qm.flatMap(([m, d], i) => [b(m, { breakLine: true, fontSize: 14 }), n(d, { fontSize: 12, breakLine: i < qm.length - 1 })]),
  { x: 0.65, y: 1.9, w: 2.75, h: 2.8, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
card(s, 3.7, 1.45, 3.0, 3.32, "D9EEF2", "Classical models card");
s.addText("CLASSICAL", { x: 3.85, y: 1.55, w: 2.7, h: 0.3, fontSize: 12, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText(cm.flatMap(([m, d], i) => [b(m, { breakLine: true, fontSize: 14 }), n(d, { fontSize: 12, breakLine: i < cm.length - 1 })]),
  { x: 3.85, y: 1.9, w: 2.75, h: 2.8, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
const rules = ["Same patient split as Studies 1 and 2", "5 patient-grouped CV folds", "Same inputs and angles for every model",
  "Same 20 slices per patient (except hgb_full)", "Test patients used once, at the end"];
s.addText("SAME RULES FOR ALL", { x: 6.95, y: 1.5, w: 2.6, h: 0.3, fontSize: 12, bold: true, color: C.text1, margin: 0, isTextBox: true });
s.addText(rules.map((r, i) => ({ text: r, options: { bullet: true, breakLine: i < rules.length - 1 } })), {
  x: 6.95, y: 1.9, w: 2.6, h: 2.85, fontSize: 13, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 7, isTextBox: true });
s.addNotes("We tested seven models: three quantum and four classical. The classical RBF kernel is the direct match for the quantum kernels, and the small neural network has about the same number of parameters as the variational circuit. Gradient boosting was trained once on the same subsample and once on all training rows, to show what the subsample costs. Every model followed the same rules: the same patient split as the earlier studies, five folds grouped by patient, the same inputs, the same 20 slices per patient, and the test patients used only once at the end.");

require("./models_slide.js")(pres, { C, HEX, kicker, card });

// ================================================================== 9. Results: final test
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Results: final test", HEX.red);
s.addText("Quantum kernels tie the classical kernel", { placeholder: "title" });
const models = ["hgb_full", "q_iqp", "rbf_krr", "q_product", "hgb_sub", "mlp", "vqr"];
const rmse = [5.60, 6.01, 6.07, 6.36, 6.86, 8.86, 9.86];
const isQ = { q_iqp: 1, q_product: 1, vqr: 1 };
s.addChart(pres.charts.BAR, [{ name: "Test RMSE", labels: models, values: rmse }], {
  x: 0.5, y: 1.4, w: 5.6, h: 3.4, barDir: "bar", catAxisOrientation: "maxMin",
  chartColors: models.map(m => isQ[m] ? HEX.purple : HEX.teal),
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HEX.navy, dataLabelFormatCode: "0.00",
  dataLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.navy, valAxisLabelColor: HEX.navy, catAxisLabelFontSize: 12, valAxisLabelFontSize: 10,
  valAxisMinVal: 0, valAxisMaxVal: 11, valGridLine: { color: "C9D6DC", size: 0.5 }, catGridLine: { style: "none" },
  showLegend: false, showTitle: true, title: "Test RMSE on 20 held-out patients (lower is better)", titleFontSize: 12,
  titleColor: HEX.navy, titleFontFace: "+mn-lt", objectName: "Final test chart",
});
s.addText([b("■ ", { color: C.accent4 }), n("quantum   "), b("■ ", { color: C.accent2 }), n("classical")], {
  x: 0.6, y: 4.85, w: 3, h: 0.28, fontSize: 11, color: C.text1, margin: 0, isTextBox: true });
const calls = [
  ["6.01 vs 6.07", "q_iqp vs rbf_krr: a tie. In CV the classical kernel was ahead (8.19 vs 8.70), and the gap is far below the fold SD (2.62)."],
  ["9.86 vs 8.86", "vqr vs an MLP of the same size, and 48 s vs 0.5 s to train."],
  ["5.24 · 4.63", "Earlier studies (all features; Study 2). Every model here sees ≤ 8 inputs."],
];
calls.forEach(([big, txt], i) => {
  const y = 1.4 + i * 1.15;
  card(s, 6.35, y, 3.15, 1.02, i === 0 ? "FFFFFF" : HEX.panel, `Callout ${i + 1}`);
  s.addText([b(big, { fontSize: 17, breakLine: true, color: i === 0 ? C.accent5 : C.text1 }), n(txt, { fontSize: 11 })],
    { x: 6.47, y: y + 0.07, w: 2.93, h: 0.9, color: C.text1, margin: 0, valign: "top", isTextBox: true });
});
s.addNotes("Final test on the 20 held-out patients, each model at its best cross-validation setup, which was PCA with 8 inputs for all seven. Gradient boosting on all rows is best at 5.60. Among the models on the subsample, the entangling quantum kernel q_iqp scored 6.01 and the classical RBF kernel 6.07. That 0.06 gap is the reverse of the cross-validation order and far smaller than the fold-to-fold spread, so it is a tie, not an advantage. The variational circuit is the weakest, behind a classical network of the same size, and it took 48 seconds to train against half a second. All models are behind the earlier studies because they see at most 8 inputs and a subsample.");

// ================================================================== 10. Follow-up: bigger quantum networks
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Follow-up: bigger quantum networks", HEX.red);
s.addText("More qubits did not help the quantum layer", { placeholder: "title" });
const qx = ["4", "6", "8", "10", "12"];
s.addChart(pres.charts.LINE, [
  { name: "hybrid (quantum layer)", labels: qx, values: [14.50, 10.97, 9.78, 9.68, 9.63] },
  { name: "twin (classical layer)", labels: qx, values: [14.31, 10.05, 8.96, 8.87, 8.15] },
  { name: "rbf_krr", labels: qx, values: [13.14, 9.60, 8.19, 8.04, 8.44] },
], {
  x: 0.5, y: 1.4, w: 5.6, h: 3.45, chartColors: [HEX.purple, HEX.teal, HEX.orange], lineSize: 3, lineDataSymbol: "circle",
  lineDataSymbolSize: 8, catAxisLabelColor: HEX.navy, valAxisLabelColor: HEX.navy, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, valAxisMinVal: 6, valAxisMaxVal: 16,
  showCatAxisTitle: true, catAxisTitle: "Qubits (= inputs)", catAxisTitleColor: HEX.navy, catAxisTitleFontSize: 11,
  showValAxisTitle: true, valAxisTitle: "CV RMSE", valAxisTitleColor: HEX.navy, valAxisTitleFontSize: 11,
  valGridLine: { color: "C9D6DC", size: 0.5 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: HEX.navy, legendFontFace: "+mn-lt",
  showTitle: true, title: "Cross-validation, PCA inputs (lower is better)", titleFontSize: 12, titleColor: HEX.navy,
  titleFontFace: "+mn-lt", objectName: "Hybrid vs twin chart",
});
const fu = [
  ["5 of 5 folds", "the classical twin beats the hybrid network at 8 qubits (by 0.82 RMSE)"],
  ["145 s vs 3.8 s", "one hybrid fit vs one twin fit at 8 qubits"],
  ["GPU: 4.4–4.8×", "faster on an RTX 3060, with the same results"],
];
fu.forEach(([big, txt], i) => {
  const y = 1.4 + i * 1.15;
  card(s, 6.35, y, 3.15, 1.02, i === 0 ? "FFFFFF" : HEX.panel, `Callout ${i + 1}`);
  s.addText([b(big, { fontSize: 17, breakLine: true, color: i === 0 ? C.accent5 : C.text1 }), n(txt, { fontSize: 11.5 })],
    { x: 6.47, y: y + 0.07, w: 2.93, h: 0.9, color: C.text1, margin: 0, valign: "top", isTextBox: true });
});
s.addNotes("After the final test we checked whether a stronger quantum network changes the conclusion, using cross-validation only. The hybrid network has a quantum layer; its twin is identical but with a classical layer in place of the quantum one, so only a win of hybrid over twin would show that the quantum layer helps. The twin won in 5 of 5 folds at 8 qubits, and the gap stayed or grew at 10 and 12 qubits, which we ran on a GPU. The stronger design did beat the original vqr, but the classical RBF kernel stayed ahead. The hybrid fit was also much slower: 145 seconds against 3.8.");

// ================================================================== 11. Diagnostics
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Why it gets harder", HEX.red);
s.addText("More qubits make quantum models harder", { placeholder: "title" });
const diag = [
  ["Kernel concentration", "Entangling kernel (q_iqp), bandwidth γ = 1: average similarity between two different slices", "0.41", "0.008",
    "Almost every pair looks the same, so the kernel cannot tell slices apart.", "E6E1F4"],
  ["Flat training signal", "Variational circuit, 3 layers: variance of the gradients at a random start", "7.7e-02", "4.3e-04",
    "Gradients shrink, so training from a random start gets harder ('barren plateau').", HEX.panel],
];
diag.forEach(([h, d, a, z, note, f], i) => {
  const x = 0.5 + i * 4.6;
  card(s, x, 1.45, 4.4, 3.32, f, `Diagnostic ${i + 1}`);
  s.addText(h, { x: x + 0.2, y: 1.55, w: 4.0, h: 0.38, fontSize: 16, bold: true, color: C.text1, margin: 0, isTextBox: true });
  s.addText(d, { x: x + 0.2, y: 1.95, w: 4.0, h: 0.62, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText([b(a, { fontSize: 26, color: C.text1 }), n("  →  ", { fontSize: 22 }), b(z, { fontSize: 26, color: C.accent5 })],
    { x: x + 0.2, y: 2.65, w: 4.0, h: 0.6, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText("from 2 qubits to 10 qubits", { x: x + 0.2, y: 3.25, w: 4.0, h: 0.28, fontSize: 11, color: C.text1,
    margin: 0, isTextBox: true });
  s.addText(note, { x: x + 0.2, y: 3.7, w: 4.0, h: 0.9, fontSize: 13, italic: true, color: C.text1, margin: 0, valign: "top",
    isTextBox: true });
});
s.addNotes("Two diagnostics explain why bigger is not simply better. First, kernel concentration: with the entangling kernel at bandwidth 1, the average similarity between two different slices falls from 0.41 at 2 qubits to 0.008 at 10, so almost every pair looks the same. Tuning the bandwidth avoided this region in our runs, but the usable range shrinks as qubits are added; the product kernel falls more gently, from 0.55 to 0.17. Second, gradients: for the variational circuit the gradient variance falls from 7.7 times ten to the minus 2 at 2 qubits to 4.3 times ten to the minus 4 at 10, the start of a barren plateau. At the 4 to 8 qubits we used, the gradients were still usable.");

// ================================================================== 12. Conclusion
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
kicker(s, "Conclusion", HEX.orange, 0.6, 0.45);
s.addText("No quantum advantage on this classical data", { x: 0.6, y: 0.9, w: 8.8, h: 0.7, fontSize: 28, bold: true,
  color: C.background1, fontFace: "Arial", margin: 0, isTextBox: true, objectName: "Conclusion title" });
const concl = [
  ["Accuracy", "Quantum kernels tie the classical RBF kernel; quantum networks lose to classical networks of the same size."],
  ["Cost", "Quantum models were slower in simulation; on hardware each kernel value would need its own circuit and many shots."],
  ["What they do give", "A valid Gaussian process: 95% intervals covered 95–97% of test slices."],
  ["Scaling", "More qubits concentrate the kernels and flatten the gradients."],
];
concl.forEach(([h, d], i) => {
  const x = 0.6 + (i % 2) * 4.45, y = 1.8 + Math.floor(i / 2) * 1.2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 4.25, h: 1.05, rectRadius: 0.1, fill: { color: "2A3B4F" },
    line: { color: [HEX.orange, HEX.teal, HEX.green, HEX.purple][i], width: 2 }, objectName: `Conclusion card ${i + 1}` });
  s.addText([b(h, { breakLine: true, fontSize: 14, color: ["F6A623", "3FB8C4", "6CC04A", "B9AEE0"][i] }), n(d, { fontSize: 12.5 })],
    { x: x + 0.15, y: y + 0.08, w: 3.95, h: 0.92, color: C.background1, margin: 0, valign: "top", isTextBox: true });
});
s.addText("A finding about this set-up (simulation, ≤ 12 qubits, matched inputs), not about quantum computing in general. Next: finite shots and noise, a small run on real hardware, and a marginal-likelihood GP.", {
  x: 0.6, y: 4.3, w: 8.8, h: 0.65, fontSize: 13, italic: true, color: C.background2, margin: 0, valign: "top", isTextBox: true,
  objectName: "Scope and next steps" });
s.addNotes("To conclude: under matched conditions, on this dataset and at this scale, we found no quantum advantage. The quantum kernels tie a classical kernel, and the quantum networks lose to classical networks of the same size. They were also slower, and on real hardware every kernel value would need its own circuit and many measurements. What the quantum kernels do give is a valid Gaussian process with well-calibrated uncertainty on the test patients. And adding qubits makes the models harder to use. This is a finding about this set-up, not about quantum computing in general. Next steps are to add shot noise and device noise, run a small kernel on real hardware, and choose the GP settings by marginal likelihood.");

(async () => {
  await pres.writeFile({ fileName: "Quantum_ML_Presentation.pptx" });
  await applyTheme("Quantum_ML_Presentation.pptx", THEME);
  require("child_process").execSync("python3 add_click_reveal.py Quantum_ML_Presentation.pptx 8", { stdio: "inherit" });
  console.log("written");
})();
