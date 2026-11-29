const labelNames = ["Wrong", "Partially correct", "Correct"];

const publicExamples = {
  wrong: {
    question: "Where did the animals need to go to get help?",
    target: 0,
    sources: {
      manual: { label: "Manual", response: "because the shepherd fell over and broke his leg.", baseline: 0, gepa: 0 },
      qwen: { label: "Qwen3-ASR", response: "because the shepherd fell over and broke his leg", baseline: 1, gepa: 0 },
      whisper: { label: "Whisper", response: "because the shepherd fell over and broke his leg.", baseline: 0, gepa: 0 },
    },
  },
  partial: {
    question: "Why were the animals trying to climb to the treetops?",
    target: 1,
    sources: {
      manual: { label: "Manual", response: "flood river was splash to the animals", baseline: 1, gepa: 1 },
      qwen: { label: "Qwen3-ASR", response: "blood river was splashed to the animals", baseline: 0, gepa: 1 },
      whisper: { label: "Whisper", response: "River was splashed to the animals.", baseline: 0, gepa: 0 },
    },
  },
  correct: {
    question: "Where did the animals need to go to get help?",
    target: 2,
    sources: {
      manual: { label: "Manual", response: "they want to go to the farmers", baseline: 2, gepa: 2 },
      qwen: { label: "Qwen3-ASR", response: "they want to go to the farmer's", baseline: 1, gepa: 2 },
      whisper: { label: "Whisper", response: "They want to go to the farmers.", baseline: 2, gepa: 2 },
    },
  },
};

const matrix = {
  columns: ["Zero-shot", "Manual GEPA", "GPT-4o context GEPA", "GPT-4o no prompt GEPA", "Parakeet GEPA", "Qwen3-ASR GEPA", "Whisper GEPA"],
  rows: [
    ["Manual", 0.8415, 0.8698, 0.8813, 0.8516, 0.8336, 0.8342, 0.8323],
    ["GPT-4o context", 0.6957, 0.7338, 0.7028, 0.7070, 0.7064, 0.6980, 0.7183],
    ["GPT-4o no prompt", 0.6731, 0.7158, 0.6570, 0.7061, 0.6539, 0.6803, 0.6872],
    ["Parakeet", 0.6876, 0.7003, 0.6918, 0.6944, 0.7195, 0.7112, 0.7023],
    ["Qwen3-ASR", 0.6723, 0.6829, 0.6675, 0.6604, 0.6950, 0.6792, 0.7016],
    ["Whisper", 0.6799, 0.7027, 0.6890, 0.6919, 0.6964, 0.6782, 0.7069],
  ],
};

const experiments = {
  minibatch: {
    controlLabel: "Choose a minibatch size",
    note: "Each option is an independent GEPA optimization using the native reflection prompt.",
    comparisonTitle: "All minibatch results",
    baseline: 0.8088550345,
    defaultChoice: "5",
    options: {
      "3": { label: "Minibatch 3", button: "3", score: 0.7924528302, interpretation: "Below the author zero-shot baseline on held-out Qwen3-ASR transcripts." },
      "5": { label: "Minibatch 5", button: "5", score: 0.8396803009, interpretation: "The strongest external result in the minibatch comparison." },
      "10": { label: "Minibatch 10", button: "10", score: 0.8085795225, interpretation: "Selected internally by GEPA, but not the held-out winner." },
      "20": { label: "Minibatch 20", button: "20", score: 0.7831348819, interpretation: "The lowest external QWK among the tested minibatch sizes." },
    },
  },
  prompt: {
    controlLabel: "Choose a reflection prompt style",
    note: "All prompt styles use minibatch 10, the internal optimization winner.",
    comparisonTitle: "All prompt-style results at minibatch 10",
    baseline: 0.8116079924,
    defaultChoice: "native",
    options: {
      native: { label: "Native GEPA prompt", button: "Native", score: 0.8169240024, interpretation: "The best external QWK in the prompt-style comparison." },
      detailed: { label: "Detailed generalization", button: "Detailed", score: 0.8104721414, interpretation: "Detailed generalization instructions did not improve on the native prompt." },
      lightAsr: { label: "Light ASR guidance", button: "Light ASR", score: 0.8126834997, interpretation: "Narrowly exceeded the repeated baseline, but not the native prompt." },
      detailedAsr: { label: "Detailed ASR guidance", button: "Detailed ASR", score: 0.8123476848, interpretation: "Narrowly exceeded the repeated baseline, but not the native prompt." },
    },
  },
};

let exampleKey = "wrong";
let sourceKey = "qwen";
let mode = "minibatch";
let choice = experiments[mode].defaultChoice;

function scoreCard(title, value, target, detail) {
  const matches = value === target;
  return `
    <article class="prediction-card ${matches ? "matches" : "misses"}">
      <span>${title}</span>
      <strong>${value}</strong>
      <p>${labelNames[value]}</p>
      <small>${detail || (matches ? "Matches human label" : "Does not match human label")}</small>
    </article>
  `;
}

function renderExample() {
  const example = publicExamples[exampleKey];
  const source = example.sources[sourceKey];
  document.querySelector("#example-question").textContent = example.question;
  document.querySelector("#example-response").textContent = source.response;
  document.querySelector("#source-label").textContent = source.label;
  document.querySelector("#prediction-cards").innerHTML = [
    scoreCard("Human label", example.target, example.target, "Reference score"),
    scoreCard("Author zero-shot", source.baseline, example.target),
    scoreCard("Manual-trained GEPA", source.gepa, example.target),
  ].join("");

  const sourceChoices = document.querySelector("#source-choices");
  sourceChoices.replaceChildren();
  Object.entries(example.sources).forEach(([key, item]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `source-choice${key === sourceKey ? " active" : ""}`;
    button.textContent = item.label;
    button.setAttribute("aria-pressed", String(key === sourceKey));
    button.addEventListener("click", () => {
      sourceKey = key;
      renderExample();
    });
    sourceChoices.append(button);
  });
}

function renderMatrix() {
  const table = document.querySelector("#result-matrix");
  const header = `<thead><tr><th scope="col">Eval transcripts</th>${matrix.columns.map((column) => `<th scope="col">${column}</th>`).join("")}</tr></thead>`;
  const rows = matrix.rows.map((row) => {
    const scores = row.slice(1);
    const bestGepa = Math.max(...scores.slice(1));
    const cells = scores.map((score, index) => {
      const intensity = Math.max(0.16, Math.min(0.92, (score - 0.62) / 0.29));
      const bestClass = index > 0 && score === bestGepa ? " best" : "";
      return `<td class="heat-cell${bestClass}" style="--heat:${Math.round(intensity * 72)}%" title="${row[0]} · ${matrix.columns[index]}: ${score.toFixed(4)}">${score.toFixed(4)}</td>`;
    }).join("");
    return `<tr><th scope="row">${row[0]}</th>${cells}</tr>`;
  }).join("");
  table.innerHTML = `${header}<tbody>${rows}</tbody>`;
}

const choicesElement = document.querySelector("#choices");
const barsElement = document.querySelector("#bars");

function renderQwenChoices() {
  const experiment = experiments[mode];
  choicesElement.replaceChildren();
  Object.entries(experiment.options).forEach(([key, option]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `choice${key === choice ? " active" : ""}`;
    button.textContent = option.button;
    button.setAttribute("aria-pressed", String(key === choice));
    button.addEventListener("click", () => {
      choice = key;
      renderQwen();
    });
    choicesElement.append(button);
  });
}

function renderQwenBars() {
  const experiment = experiments[mode];
  barsElement.replaceChildren();
  Object.entries(experiment.options).forEach(([key, option]) => {
    const row = document.createElement("div");
    row.className = `bar-row${key === choice ? " selected" : ""}`;
    row.innerHTML = `
      <span class="bar-label">${option.label}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${option.score * 100}%"></span></span>
      <span class="bar-value">${option.score.toFixed(4)}</span>
    `;
    barsElement.append(row);
  });
}

function renderQwen() {
  const experiment = experiments[mode];
  const option = experiment.options[choice];
  const delta = option.score - experiment.baseline;
  document.querySelector("#control-label").textContent = experiment.controlLabel;
  document.querySelector("#mode-note").textContent = experiment.note;
  document.querySelector("#selection-label").textContent = option.label;
  document.querySelector("#score").textContent = option.score.toFixed(4);
  const deltaElement = document.querySelector("#delta");
  deltaElement.textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(4)} vs baseline`;
  deltaElement.className = `delta ${delta >= 0 ? "positive" : "negative"}`;
  document.querySelector("#meter-fill").style.width = `${option.score * 100}%`;
  document.querySelector("#interpretation").textContent = option.interpretation;
  document.querySelector("#comparison-title").textContent = experiment.comparisonTitle;
  renderQwenChoices();
  renderQwenBars();
}

document.querySelector("#example-select").addEventListener("change", (event) => {
  exampleKey = event.target.value;
  renderExample();
});

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    mode = tab.dataset.mode;
    choice = experiments[mode].defaultChoice;
    document.querySelectorAll(".tab").forEach((candidate) => {
      const active = candidate === tab;
      candidate.classList.toggle("active", active);
      candidate.setAttribute("aria-selected", String(active));
    });
    renderQwen();
  });
});

renderExample();
renderMatrix();
renderQwen();
