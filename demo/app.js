// All values below are copied from saved files in the repository; nothing is computed by a model at runtime.
// Examples: data/roars/eval_*.jsonl and
//   outputs/prompt_evaluation/dspy_gepa_suite_luna_none_20260918T005324Z/<condition>/
//   {dspy_author_zero_shot,gepa_manual}_predictions.jsonl
// Results: .../dspy_gepa_suite_luna_none_20260918T005324Z/significance.csv

const SOURCES = [
  ["manual", "Typed (original)"],
  ["ctx", "GPT-4o, with context"],
  ["noprompt", "GPT-4o, no prompt"],
  ["parakeet", "Parakeet"],
  ["qwen", "Qwen3-ASR"],
];

// [transcript, baseline score, GEPA (manual-trained) score]
const EXAMPLES = {
  night: {
    question: "When did Lucy reach the road?",
    target: 2,
    rows: {
      manual: ["in the night", 2, 2],
      ctx: ["Middle of the night", 2, 2],
      noprompt: ["Modena night.", 1, 2],
      parakeet: ["", 0, 0],
      qwen: ["but then the knight", 0, 0],
    },
    takeaway:
      "GEPA recovers the full score when the meaning survives (“Modena night”). When the transcript is empty or turns into “but then the knight”, no prompt can recover the answer.",
  },
  control: {
    question: "What did Jack try to do with Lucy?",
    target: 2,
    rows: {
      manual: ["Jack want to Control Lucy.", 2, 2],
      ctx: ["Jack want to control Lucy.", 2, 2],
      noprompt: ["Jack want to control Lucy.", 2, 2],
      parakeet: ["jack want to control lucy", 2, 2],
      qwen: ["jack won't let me control lucy", 1, 2],
    },
    takeaway:
      "Qwen3-ASR turned “want to” into “won't let me”. The baseline prompt dropped the answer to partial; the optimized prompt, which tells the grader to look past wording errors, kept it correct.",
  },
  flood: {
    question: "Why were the animals trying to climb to the treetops?",
    target: 1,
    rows: {
      manual: ["flood river was splash to the animals", 1, 1],
      ctx: ["Flood river was splashed to the animals", 1, 1],
      noprompt: ["Blood river was splashed to the animals", 0, 0],
      parakeet: ["was splashed to the animals", 0, 0],
      qwen: ["blood river was splashed to the animals", 0, 1],
    },
    takeaway:
      "A single misheard word, “flood” → “blood”, removes the reason. The optimized prompt recovered the partial credit on one transcript but not on the other two.",
  },
  farm: {
    question: "Where did the animals need to go to get help?",
    target: 1,
    rows: {
      manual: ["The animals need to go to the Farm.", 2, 2],
      ctx: ["The animals need to go to the farm", 1, 2],
      noprompt: ["The animals need to go to the farm.", 1, 2],
      parakeet: ["the animals need to go to the farm", 2, 2],
      qwen: ["the animals need to go to the farm", 1, 2],
    },
    takeaway:
      "An honest counter-example: the human gave partial credit, but the optimized prompt became more lenient and marked every version fully correct. Here the baseline matched the human more often.",
  },
};

const SCORE_NAMES = ["Wrong", "Partially correct", "Correct"];

function scoreCell(value, target) {
  const td = document.createElement("td");
  td.className = "num";
  const ok = value === target;
  const pill = document.createElement("span");
  pill.className = "score " + (ok ? "score-ok" : "score-miss");
  pill.innerHTML =
    `<span class="score-num">${value}</span>` +
    `<span class="score-mark" aria-hidden="true">${ok ? "✓" : "✗"}</span>` +
    `<span class="visually-hidden">${ok ? "matches human" : "does not match human"}</span>`;
  td.appendChild(pill);
  return td;
}

function renderExample(key) {
  const ex = EXAMPLES[key];
  document.getElementById("ex-question").textContent = ex.question;
  document.getElementById("ex-target").innerHTML =
    `<span class="big">${ex.target}</span> <span class="muted">${SCORE_NAMES[ex.target]}</span>`;
  const body = document.getElementById("ex-rows");
  body.replaceChildren();
  for (const [id, label] of SOURCES) {
    const [text, base, gepa] = ex.rows[id];
    const tr = document.createElement("tr");
    if (base !== gepa) tr.className = "changed";
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = label;
    const tdText = document.createElement("td");
    tdText.className = "transcript";
    if (text) {
      tdText.textContent = `“${text}”`;
    } else {
      tdText.innerHTML = `<em class="muted">(empty transcript)</em>`;
    }
    tr.append(th, tdText, scoreCell(base, ex.target), scoreCell(gepa, ex.target));
    body.appendChild(tr);
  }
  document.getElementById("ex-takeaway").textContent = ex.takeaway;
  document.querySelectorAll("[data-example]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.example === key));
  });
}

document.querySelectorAll("[data-example]").forEach((btn) => {
  btn.addEventListener("click", () => renderExample(btn.dataset.example));
});
renderExample("night");

// ---------- Results ----------
const COLUMNS = ["Baseline", "Typed", "GPT-4o ctx", "GPT-4o no prompt", "Parakeet", "Qwen3-ASR", "Whisper"];
// Each GEPA cell: [QWK, raw one-sided p]
const MATRIX = [
  ["Typed (original)", 0.8415, [0.8698, 0.0221], [0.8813, 0.0155], [0.8516, 0.3322], [0.8336, 0.6312], [0.8342, 0.6057], [0.8323, 0.7153]],
  ["GPT-4o, with context", 0.6957, [0.7338, 0.0185], [0.7028, 0.367], [0.707, 0.3214], [0.7064, 0.2772], [0.698, 0.4462], [0.7183, 0.2423]],
  ["GPT-4o, no prompt", 0.6731, [0.7158, 0.0027], [0.657, 0.7366], [0.7061, 0.0856], [0.6539, 0.8129], [0.6803, 0.355], [0.6872, 0.3326]],
  ["Parakeet", 0.6876, [0.7003, 0.2448], [0.6918, 0.4176], [0.6944, 0.371], [0.7195, 0.0484], [0.7112, 0.1176], [0.7023, 0.1848]],
  ["Qwen3-ASR", 0.6723, [0.6829, 0.3095], [0.6675, 0.5516], [0.6604, 0.6788], [0.695, 0.1333], [0.6792, 0.3643], [0.7016, 0.2334]],
  ["Whisper large-v3", 0.6799, [0.7027, 0.1422], [0.689, 0.3582], [0.6919, 0.3265], [0.6964, 0.2257], [0.6782, 0.5244], [0.7069, 0.2596]],
];

function renderMatrix() {
  const head = document.getElementById("matrix-head");
  const tr = document.createElement("tr");
  tr.innerHTML =
    `<th scope="col">Evaluated on ↓ / prompt trained on →</th>` +
    COLUMNS.map((c) => `<th scope="col" class="num">${c}</th>`).join("");
  head.appendChild(tr);

  const body = document.getElementById("matrix-body");
  for (const [label, base, ...cells] of MATRIX) {
    const best = Math.max(base, ...cells.map((c) => c[0]));
    const row = document.createElement("tr");
    let html = `<th scope="row">${label}</th>`;
    const fmt = (v) => (v === best ? `<strong>${v.toFixed(3)}</strong>` : v.toFixed(3));
    html += `<td class="num">${fmt(base)}</td>`;
    for (const [q, p] of cells) {
      const sig = p < 0.05;
      html += `<td class="num${sig ? " sig" : ""}">${fmt(q)}${sig ? "*" : ""}<span class="p">p=${p.toFixed(3)}</span></td>`;
    }
    row.innerHTML = html;
    body.appendChild(row);
  }
}
renderMatrix();

// Dumbbell: baseline vs manual-trained GEPA prompt, per evaluation transcript.
function renderDumbbell() {
  const host = document.getElementById("dumbbell");
  const tip = document.getElementById("chart-tip");
  const rows = MATRIX.map(([label, base, gepa]) => ({ label, base, gepa: gepa[0], p: gepa[1] }));
  const min = 0.6;
  const max = 0.95;
  host.replaceChildren();
  const W = Math.max(280, host.clientWidth - 16);
  const narrow = W < 520;
  const rowH = 46;
  const top = 28;
  const left = 0;
  const H = top + rows.length * rowH + 8;
  const x = (v) => left + ((v - min) / (max - min)) * (W - left);
  const NS = "http://www.w3.org/2000/svg";

  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `-8 0 ${W + 16} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    "Baseline vs GEPA QWK by transcript type: " +
      rows.map((r) => `${r.label} ${r.base.toFixed(3)} to ${r.gepa.toFixed(3)}`).join("; ")
  );

  const el = (name, attrs, parent = svg) => {
    const n = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    parent.appendChild(n);
    return n;
  };

  const step = narrow ? 0.1 : 0.05;
  for (let t = 0.6; t <= 0.9001; t += step) {
    const xv = x(t);
    el("line", { x1: xv, x2: xv, y1: top - 8, y2: H - 8, class: "grid" });
    const lbl = el("text", { x: xv, y: 14, class: "tick", "text-anchor": "middle" });
    lbl.textContent = t.toFixed(2);
  }

  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2 + 6;
    const g = el("g", { class: "row", tabindex: "0" });
    const name = el("text", { x: x(min) + 4, y: y - 12, class: "row-label" }, g);
    name.textContent = r.label;
    el("line", { x1: x(r.base), x2: x(r.gepa), y1: y, y2: y, class: "connector" }, g);
    el("circle", { cx: x(r.base), cy: y, r: 6, class: "dot-base" }, g);
    el("circle", { cx: x(r.gepa), cy: y, r: 6.5, class: r.p < 0.05 ? "dot-gepa" : "dot-gepa hollow" }, g);
    const val = el("text", { x: x(r.gepa) + 12, y: y + 4, class: "value" }, g);
    val.textContent = `+${(r.gepa - r.base).toFixed(3)}${r.p < 0.05 ? " *" : ""}`;
    el("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, class: "hit" }, g);

    const show = (evt) => {
      tip.hidden = false;
      tip.innerHTML =
        `<strong>${r.label}</strong><br>Baseline ${r.base.toFixed(3)} → GEPA ${r.gepa.toFixed(3)}` +
        `<br><span class="muted">p = ${r.p.toFixed(4)}${r.p < 0.05 ? " (raw)" : ""}</span>`;
      const box = host.getBoundingClientRect();
      const fig = host.parentElement.getBoundingClientRect();
      const px = (x(r.gepa) + 8) / (W + 16) * box.width + (box.left - fig.left);
      const py = (y / H) * box.height + (box.top - fig.top);
      tip.style.left = `${Math.min(px + 12, fig.width - 220)}px`;
      tip.style.top = `${py - 70}px`;
    };
    const hide = () => (tip.hidden = true);
    g.addEventListener("mouseenter", show);
    g.addEventListener("focus", show);
    g.addEventListener("mouseleave", hide);
    g.addEventListener("blur", hide);
  });

  host.appendChild(svg);
}
renderDumbbell();
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(renderDumbbell, 120);
});

// Reveal the paper button only once a real URL has been set.
document.querySelectorAll("[data-paper-link]").forEach((a) => {
  if (a.getAttribute("href") && a.getAttribute("href") !== "#") a.hidden = false;
});
