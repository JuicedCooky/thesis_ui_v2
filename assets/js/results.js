// Result tables transcribed from the thesis (Tables 1–4, 6, 7 and 5).
(function () {
  const METHODS = ["ZSCL", "ZSCL + OGD", "ZSCL + LoRA", "ZSCL + ShareLoRA", "ZSCL + SFAO"];

  const TABLES = [
    {
      id: "avg-all",
      tab: "Avg. accuracy (all)",
      title: "Table 1 — Average accuracy on all 11 datasets after each task",
      better: "higher",
      unit: "%",
      cols: ["Base", "DTD", "→ MNIST", "→ EuroSAT", "→ Flowers"],
      rows: [
        [65.86, 68.60, 70.52, 70.29, 75.70],
        [65.86, 68.99, 69.91, 67.51, 74.72],
        [65.86, 68.07, 70.28, 72.82, 76.61],
        [65.86, 67.59, 70.00, 72.44, 75.46],
        [65.86, 65.88, 53.92, 49.14, 70.17],
      ],
      note: "Covers seen and unseen datasets, so it measures overall generalization at each point in the sequence. OGD and SFAO score lowest because their stored gradients do not cover domains they have not yet trained on.",
    },
    {
      id: "bwt",
      tab: "Backward transfer",
      title: "Table 2 — Backward transfer on trained datasets",
      better: "higher",
      cols: ["DTD", "MNIST", "EuroSAT", "Flowers", "Average"],
      rows: [
        [-2.18, -0.17, -0.17, 0.00, -0.62],
        [-1.81, -0.04, -0.28, 0.00, -0.53],
        [-2.23, -0.11, -0.26, 0.00, -0.65],
        [-4.15, -0.40, -0.50, 0.00, -1.26],
        [-4.89, -0.05, -0.35, 0.00, -1.32],
      ],
      note: "Final accuracy minus accuracy right after training on that task. Closer to 0 means less forgetting. Flowers is the last task, so its value is 0 for every method.",
    },
    {
      id: "fwt",
      tab: "Forward transfer",
      title: "Table 3 — Forward transfer (zero-shot gain before training on a task)",
      better: "higher",
      cols: ["MNIST", "EuroSAT", "Flowers", "Average"],
      rows: [
        [5.78, 0.22, -11.90, -1.48],
        [7.56, 2.43, -18.64, -2.16],
        [1.03, -3.28, -8.80, -2.76],
        [0.70, -4.36, -11.29, -3.74],
        [9.03, -17.52, -49.19, -14.42],
      ],
      note: "Plain ZSCL keeps the most zero-shot ability on average. SFAO adapts tightly to each task and pays for it on the next domain (−49.19 on Flowers).",
    },
    {
      id: "best-task",
      tab: "Accuracy right after training",
      title: "Table 4 — Accuracy on each task right after training on it",
      better: "higher",
      unit: "%",
      cols: ["DTD", "MNIST", "EuroSAT", "Flowers", "Average"],
      rows: [
        [80.00, 99.21, 97.76, 97.58, 93.64],
        [79.47, 99.30, 98.57, 97.56, 93.73],
        [79.10, 99.37, 98.50, 97.95, 93.73],
        [77.98, 99.29, 98.33, 97.38, 93.25],
        [81.06, 99.56, 98.83, 97.58, 94.26],
      ],
      note: "SFAO fits each current task best, because it fully accepts updates that align with previous gradients.",
    },
    {
      id: "final",
      tab: "Final accuracy",
      title: "Table 6 — Accuracy on each trained task after the full sequence",
      better: "higher",
      unit: "%",
      cols: ["DTD", "MNIST", "EuroSAT", "Flowers", "Average"],
      rows: [
        [77.82, 97.65, 97.58, 99.04, 93.02],
        [77.66, 98.30, 97.56, 99.26, 93.19],
        [76.86, 98.24, 97.95, 99.26, 93.08],
        [73.83, 97.83, 97.38, 98.89, 91.98],
        [76.17, 98.48, 97.58, 99.51, 92.93],
      ],
      note: "Measured after training DTD → MNIST → EuroSAT → Flowers. OGD has the highest average on the datasets it was trained on.",
    },
    {
      id: "trained-avg",
      tab: "Avg. accuracy (trained)",
      title: "Table 7 — Average accuracy on trained datasets only, after each task",
      better: "higher",
      unit: "%",
      cols: ["Base", "DTD", "→ MNIST", "→ EuroSAT", "→ Flowers"],
      rows: [
        [57.61, 66.46, 74.89, 83.00, 93.02],
        [57.61, 67.87, 74.81, 81.44, 93.19],
        [57.61, 64.89, 73.48, 84.59, 93.08],
        [57.62, 64.55, 72.84, 83.27, 91.98],
        [57.61, 66.33, 62.91, 73.41, 92.93],
      ],
      note: "The same as Table 1, restricted to datasets the model has been trained on so far.",
    },
  ];

  const PARAMS = [
    { m: "ZSCL", n: 151, pct: 100 },
    { m: "ZSCL + OGD", n: 151, pct: 100 },
    { m: "ZSCL + LoRA", n: 3.9, pct: 2.56 },
    { m: "ZSCL + ShareLoRA", n: 1.2, pct: 0.81 },
    { m: "ZSCL + SFAO", n: 151, pct: 100 },
  ];

  const fmt = (v) => (v < 0 ? "−" + Math.abs(v).toFixed(2) : v.toFixed(2));

  function bestIndexes(rows, col, better) {
    const vals = rows.map((r) => r[col]);
    if (vals.every((v) => v === vals[0])) return new Set(); // no winner when all tie
    const target = better === "higher" ? Math.max(...vals) : Math.min(...vals);
    return new Set(vals.map((v, i) => (v === target ? i : -1)).filter((i) => i >= 0));
  }

  function renderTable(t) {
    const best = t.cols.map((_, c) => bestIndexes(t.rows, c, t.better));
    const head = t.cols.map((c) => `<th scope="col">${c}</th>`).join("");
    const body = t.rows
      .map((r, i) => {
        const cells = r
          .map((v, c) => {
            const cls = [best[c].has(i) ? "best" : "", v < 0 ? "neg" : ""].join(" ").trim();
            return `<td class="${cls}">${fmt(v)}</td>`;
          })
          .join("");
        return `<tr><th scope="row">${METHODS[i]}</th>${cells}</tr>`;
      })
      .join("");
    return `
      <h3 class="table-title">${t.title}</h3>
      <div class="table-scroll">
        <table>
          <thead><tr><th scope="col">Method</th>${head}</tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
      <p class="note">${t.note}${t.unit ? " Values are accuracy in %." : ""}</p>`;
  }

  const tabs = document.getElementById("result-tabs");
  const panel = document.getElementById("result-panel");

  function select(id) {
    const t = TABLES.find((x) => x.id === id);
    panel.innerHTML = renderTable(t);
    tabs.querySelectorAll("button").forEach((b) => {
      const on = b.dataset.id === id;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    });
  }

  TABLES.forEach((t) => {
    const b = document.createElement("button");
    b.type = "button";
    b.role = "tab";
    b.dataset.id = t.id;
    b.textContent = t.tab;
    b.addEventListener("click", () => select(t.id));
    tabs.appendChild(b);
  });

  tabs.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const btns = [...tabs.querySelectorAll("button")];
    const i = btns.indexOf(document.activeElement);
    if (i < 0) return;
    const next = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
    next.focus();
    select(next.dataset.id);
  });

  select(TABLES[0].id);

  // Parameter bars
  document.getElementById("params").innerHTML = PARAMS.map(
    (p) => `
    <div class="param-row">
      <span class="param-name">${p.m}</span>
      <span class="param-bar"><span style="width:${Math.max(p.pct, 0.6)}%"></span></span>
      <span class="param-val">${p.n} M <small>(${p.pct}%)</small></span>
    </div>`
  ).join("");

  // Copy BibTeX
  const copyBtn = document.getElementById("copy-bibtex");
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById("bibtex-text").textContent);
      copyBtn.textContent = "Copied";
    } catch {
      copyBtn.textContent = "Select & copy";
    }
    setTimeout(() => (copyBtn.textContent = "Copy"), 1800);
  });
})();
