// "What each model is trying to do": three families, each with a picture and its models.
module.exports = function addModels(pres, { C, HEX, kicker, card }) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Our study" });
  kicker(s, "The seven models", HEX.green);
  s.addText("What each model is trying to do", { placeholder: "title" });
  const Q = C.accent4, K = C.accent2;   // quantum purple, classical teal
  const fams = [
    { name: "Similarity models", goal: "Guess from look-alike training slices", img: "m_similarity.png",
      how: "Compare with the 1,540 slices it learned from; look-alikes count most.",
      models: [["rbf_krr", K, "distance between the 8 angles"], ["q_product", Q, "compares unlinked qubit states"],
               ["q_iqp", Q, "compares entangled qubit states"]],
      extra: "Each guess also gets a 95% range." },
    { name: "Learning-knob models", goal: "Tune knobs until the guess is right", img: "m_knobs.png",
      how: "8 angles in, one number out. Training set the knobs to match true positions.",
      models: [["vqr", Q, "74 knobs = rotation angles in a circuit"], ["mlp", K, "71 knobs = weights of a small network"]],
      extra: "" },
    { name: "Gradient boosting", goal: "Strong standard method, for comparison", img: "m_trees.png",
      how: "200 trees ask yes/no questions about the angles; their answers add up.",
      models: [["hgb_sub", K, "learns from 1,540 slices (20 per patient), like quantum → fair test"],
               ["hgb_full", K, "learns from all 43,275 → shows what the limit costs"]],
      extra: "" },
  ];
  fams.forEach((f, i) => {
    const x = 0.5 + i * 3.05, w = 2.85, y = 1.42, h = 3.42;
    card(s, x, y, w, h, "FFFFFF", `Family card ${i + 1}`);
    s.addText([{ text: f.name, options: { bold: true, fontSize: 14, breakLine: true } }, { text: f.goal, options: { fontSize: 11 } }],
      { x: x + 0.14, y: y + 0.08, w: w - 0.28, h: 0.5, color: C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addImage({ path: f.img, x: x + 0.2, y: y + 0.58, w: 2.45, h: 1.45, objectName: `Picture ${i + 1}`, altText: f.name });
    const runs = [{ text: "How it guesses: ", options: { bold: true, fontSize: 10 } },
                  { text: f.how, options: { fontSize: 10, breakLine: true } }];
    f.models.forEach(([mname, col, d], j) => {
      runs.push({ text: mname + ": ", options: { bold: true, fontSize: 10.5, color: col } });
      runs.push({ text: d, options: { fontSize: 10, breakLine: j < f.models.length - 1 || !!f.extra } });
    });
    if (f.extra) runs.push({ text: f.extra, options: { fontSize: 10, italic: true } });
    s.addText(runs, { x: x + 0.14, y: y + 2.06, w: w - 0.28, h: 1.32, color: C.text1, margin: 0, valign: "top",
      paraSpaceAfter: 3, isTextBox: true });
  });
  s.addText([{ text: "quantum", options: { bold: true, color: C.accent4 } }, { text: " / " },
    { text: "classical", options: { bold: true, color: C.accent2 } }, { text: ".   Matched twins: ", options: { bold: true } },
    { text: "q_product, q_iqp ↔ rbf_krr  ·  vqr ↔ mlp  →  any gap is quantum vs classical" }], {
    x: 0.5, y: 4.92, w: 9, h: 0.28, fontSize: 11, color: C.text1, margin: 0, isTextBox: true, objectName: "Twins line" });
  s.addNotes("There are three families. Similarity models predict a new slice from the training slices that look most like it, giving more weight to the more similar ones; they differ only in how they measure similarity. rbf_krr uses the ordinary distance between the 8 angles, q_product compares the qubit states with no linking, and q_iqp compares them with the qubits entangled. As Gaussian processes, they also give a 95% range for each guess. Learning-knob models start with random knobs and adjust them in training until the angles give the right position: the vqr's 74 knobs are rotation angles in a quantum circuit, the mlp's 71 knobs are the weights of a small neural network, chosen to match. Gradient boosting adds up 200 small decision trees, each asking yes/no questions about the angles and fixing the earlier trees’ mistakes. hgb_sub learns from the same 1,540 slices as the quantum models, so it is a fair comparison; hgb_full is the same model on all 43,275 training slices, which shows how much accuracy the 20-slice limit costs. The limit exists because similarity models need a table comparing every training slice with every other one, which for all slices would be about 1.9 billion comparisons. Each quantum model has a classical twin of the same kind, so any difference comes from quantum versus classical and nothing else.");
  return s;
};
