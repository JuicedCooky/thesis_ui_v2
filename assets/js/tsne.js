// Interactive t-SNE transition viewer: morphs CLIP embeddings between training steps.
// Data comes from tools/build_tsne_data.py (assets/data/tsne).
const DATA = "assets/data/tsne/";

const METHOD_LABELS = {
  base: "Base CLIP",
  finetune: "Fine-tune (baseline)",
  zscl: "ZSCL",
  ogd: "ZSCL + OGD",
  sfao: "ZSCL + SFAO",
  lora: "ZSCL + LoRA",
  sharelora: "ZSCL + ShareLoRA",
};

// Distinct on the dark plot background.
const COLORS = {
  Aircraft: "#ff6b6b",
  Caltech101: "#4ecdc4",
  CIFAR10: "#5b8def",
  CIFAR100: "#a3e05e",
  DTD: "#ffd166",
  EuroSAT: "#c77dff",
  Flowers: "#ff8fc7",
  Food: "#ff9f43",
  MNIST: "#e8e8e8",
  OxfordPet: "#2ec4f1",
};
const TRAINED = new Set(["DTD", "MNIST", "EuroSAT", "Flowers"]);
const SAMPLE_OPTIONS = [50, 100, 250, 500, 1000, 2500, Infinity];
const PLOT_BG = "#0f1117";
const SCENE_HALF = 15;

const root = document.getElementById("tsne");
const $ = (sel) => root.querySelector(sel);

const state = {
  dim: "2d",
  selected: ["finetune", "zscl"],
  t: 0,
  playing: false,
  speed: 1,
  snap: true,
  showBase: false,
  autoRotate: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  depthFade: true,
  sampleIdx: 3, // 500 per dataset
  classLimit: 10,
  hidden: new Set(),
};

let meta = null;
let pointDs = null; // Uint8Array dataset index per point
let pointCls = null; // Uint8Array class index per point
let vis = new Uint32Array(0); // visible point indices, grouped by dataset
let visDsRanges = []; // [dsIndex, start, end] runs in vis
const cache = { "2d": {}, "3d": {} }; // name -> Promise<Float32Array>
let plots = [];
let THREE = null, OrbitControls = null, sharedCamera = null;

// ---------- data ----------
function load(dim, name) {
  if (!cache[dim][name]) {
    cache[dim][name] = fetch(`${DATA}${dim}/${name}.bin`)
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${name}`);
        return r.arrayBuffer();
      })
      .then((buf) => {
        const q = new Uint16Array(buf);
        const { axes, min, max } = meta.dims[dim];
        const out = new Float32Array(q.length);
        for (let i = 0; i < q.length; i++) {
          const a = i % axes;
          out[i] = min[a] + (q[i] / 65535) * (max[a] - min[a]);
        }
        return out;
      });
  }
  return cache[dim][name];
}

// Returns [from, to, f] coordinate arrays for a panel at time t.
function frames(panel, t) {
  const axes = meta.dims[state.dim].axes;
  const stride = meta.count * axes;
  if (panel.method === "base") return [panel.base, panel.base, 0];
  const seg = Math.min(Math.floor(t), 3);
  const f = t - seg;
  const step = (k) => (k === 0 ? panel.base : panel.data.subarray((k - 1) * stride, k * stride));
  return [step(seg), step(seg + 1), f];
}

function computeVisible() {
  const limit = SAMPLE_OPTIONS[state.sampleIdx];
  const perDs = meta.datasets.map(() => []);
  for (let i = 0; i < meta.count; i++) {
    const d = pointDs[i];
    if (state.hidden.has(meta.datasets[d])) continue;
    if (pointCls[i] >= state.classLimit) continue;
    perDs[d].push(i);
  }
  const out = [];
  visDsRanges = [];
  perDs.forEach((idx, d) => {
    const start = out.length;
    if (idx.length <= limit) out.push(...idx);
    else for (let k = 0; k < limit; k++) out.push(idx[Math.floor((k * idx.length) / limit)]); // even stride
    if (out.length > start) visDsRanges.push([d, start, out.length]);
  });
  vis = Uint32Array.from(out);
  $("#tsne-count").textContent = `${vis.length.toLocaleString()} points`;
  plots.forEach((p) => p.onVisibleChange?.());
}

// ---------- 2D panel ----------
function make2D(panel) {
  const canvas = document.createElement("canvas");
  panel.stage.appendChild(canvas);
  const ctx = canvas.getContext("2d");
  const { min, max } = meta.dims["2d"];
  let geom = null;

  function layout() {
    const W = canvas.width, H = canvas.height, pad = 14 * (window.devicePixelRatio || 1);
    const rx = max[0] - min[0], ry = max[1] - min[1];
    const s = Math.min((W - 2 * pad) / rx, (H - 2 * pad) / ry);
    geom = { s, ox: (W - s * rx) / 2, oy: (H - s * ry) / 2 };
  }

  panel.resize = (w) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = canvas.height = Math.round(w * dpr);
    layout();
  };

  panel.draw = () => {
    if (!geom) panel.resize(panel.stage.clientWidth || 300);
    ctx.fillStyle = PLOT_BG;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!panel.ready) return;
    const [a, b, f] = frames(panel, state.t);
    const { s, ox, oy } = geom;
    const r = Math.max(1.6, canvas.width / 360);
    ctx.globalAlpha = 0.85;
    for (const [d, start, end] of visDsRanges) {
      ctx.fillStyle = COLORS[meta.datasets[d]] || "#fff";
      for (let k = start; k < end; k++) {
        const i = vis[k] * 2;
        const x = a[i] + f * (b[i] - a[i]);
        const y = a[i + 1] + f * (b[i + 1] - a[i + 1]);
        ctx.fillRect(ox + (x - min[0]) * s - r / 2, oy + (max[1] - y) * s - r / 2, r, r);
      }
    }
    ctx.globalAlpha = 1;
  };

  panel.pick = (cx, cy) => {
    if (!panel.ready || !geom) return -1;
    const rect = canvas.getBoundingClientRect();
    const k = canvas.width / rect.width;
    const mx = (cx - rect.left) * k, my = (cy - rect.top) * k;
    const [a, b, f] = frames(panel, state.t);
    const { s, ox, oy } = geom;
    let best = -1, bd = (10 * k) ** 2;
    for (let j = 0; j < vis.length; j++) {
      const i = vis[j] * 2;
      const px = ox + (a[i] + f * (b[i] - a[i]) - min[0]) * s;
      const py = oy + (max[1] - (a[i + 1] + f * (b[i + 1] - a[i + 1]))) * s;
      const d = (px - mx) ** 2 + (py - my) ** 2;
      if (d < bd) { bd = d; best = vis[j]; }
    }
    return best;
  };
  panel.dispose = () => {};
}

// ---------- 3D panel ----------
let circleTex = null;
function getCircleTexture() {
  if (circleTex) return circleTex;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  g.beginPath();
  g.arc(32, 32, 30, 0, Math.PI * 2);
  g.fillStyle = "#fff";
  g.fill();
  circleTex = new THREE.CanvasTexture(c);
  return circleTex;
}

async function ensureThree() {
  if (THREE) return;
  THREE = await import("three");
  ({ OrbitControls } = await import("three/addons/controls/OrbitControls.js"));
  sharedCamera = new THREE.PerspectiveCamera(55, 1, 0.1, 500);
  sharedCamera.position.set(0, 0, 42);
}

function make3D(panel) {
  const canvas = document.createElement("canvas");
  panel.stage.appendChild(canvas);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setClearColor(PLOT_BG);
  const scene = new THREE.Scene();
  // Depth cueing: points farther from the camera fade toward the background.
  const fog = new THREE.Fog(PLOT_BG, 1, 100);
  const { min, max } = meta.dims["3d"];
  const c = min.map((m, i) => (m + max[i]) / 2);
  const scale = (2 * SCENE_HALF) / Math.max(...max.map((m, i) => m - min[i]));

  const geometry = new THREE.BufferGeometry();
  const pos = new Float32Array(meta.count * 3);
  const col = new Float32Array(meta.count * 3);
  geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
  geometry.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const material = new THREE.PointsMaterial({
    size: 0.32, vertexColors: true, sizeAttenuation: true,
    map: getCircleTexture(), alphaTest: 0.5, transparent: false, fog: true,
  });
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  scene.add(points);
  const axes = new THREE.AxesHelper(SCENE_HALF * 0.6);
  axes.material.transparent = true;
  axes.material.opacity = 0.35;
  scene.add(axes);

  const controls = new OrbitControls(sharedCamera, canvas);
  controls.enableDamping = false;
  controls.autoRotateSpeed = 1.5; // about one orbit every 40 s
  // Hold the spin while the user drags, then resume after a short pause.
  controls.addEventListener("start", () => { clearTimeout(resumeTimer); interacting = true; });
  controls.addEventListener("end", () => {
    resumeTimer = setTimeout(() => { interacting = false; startSpin(); }, 1500);
  });
  controls.addEventListener("change", () => {
    plots.forEach((p) => p !== panel && p.controls && p.controls.target.copy(controls.target));
    requestDraw();
  });
  panel.controls = controls;

  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 0.35;

  panel.onVisibleChange = () => {
    const tmp = new THREE.Color();
    for (const [d, start, end] of visDsRanges) {
      tmp.set(COLORS[meta.datasets[d]] || "#fff");
      for (let k = start; k < end; k++) { col[k * 3] = tmp.r; col[k * 3 + 1] = tmp.g; col[k * 3 + 2] = tmp.b; }
    }
    geometry.attributes.color.needsUpdate = true;
    geometry.setDrawRange(0, vis.length);
  };
  panel.onVisibleChange();

  panel.resize = (w) => {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, w, false);
  };

  panel.draw = () => {
    if (panel.ready) {
      const [a, b, f] = frames(panel, state.t);
      for (let k = 0; k < vis.length; k++) {
        const i = vis[k] * 3;
        pos[k * 3] = (a[i] + f * (b[i] - a[i]) - c[0]) * scale;
        pos[k * 3 + 1] = (a[i + 1] + f * (b[i + 1] - a[i + 1]) - c[1]) * scale;
        pos[k * 3 + 2] = (a[i + 2] + f * (b[i + 2] - a[i + 2]) - c[2]) * scale;
      }
      geometry.attributes.position.needsUpdate = true;
    }
    points.visible = !!panel.ready;
    // Fit the fog range to the cloud at the current zoom. Most points sit within
    // about half of SCENE_HALF of the centre, so the fade is concentrated there:
    // front points keep full colour, the centre fades ~30%, the back ~65%+.
    scene.fog = state.depthFade ? fog : null;
    if (state.depthFade) {
      const d = sharedCamera.position.distanceTo(controls.target);
      fog.near = Math.max(0.1, d - SCENE_HALF * 0.4);
      fog.far = d + SCENE_HALF;
    }
    renderer.render(scene, sharedCamera);
  };

  panel.pick = (cx, cy) => {
    if (!panel.ready) return -1;
    const rect = canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((cx - rect.left) / rect.width) * 2 - 1, -((cy - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, sharedCamera);
    const hit = raycaster.intersectObject(points)[0];
    return hit ? vis[hit.index] : -1;
  };

  panel.dispose = () => {
    controls.dispose();
    geometry.dispose();
    material.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
  };
}

// ---------- 3D auto-rotate ----------
// One panel's controls drive the shared camera; the others follow through the
// shared camera and their synced targets. The loop runs only while it is needed.
let spinning = false, interacting = false, resumeTimer = null, sectionVisible = false, lastSpin = null;

function spinNeeded() {
  return state.autoRotate && state.dim === "3d" && !interacting && sectionVisible && !document.hidden
    && plots.some((p) => p.controls);
}

function spin(now) {
  if (!spinNeeded()) { spinning = false; return; }
  const lead = plots.find((p) => p.controls).controls;
  const dt = lastSpin === null ? 1 / 60 : Math.min((now - lastSpin) / 1000, 0.1);
  lastSpin = now;
  lead.autoRotate = true;
  lead.update(dt); // fires "change", which redraws every panel
  lead.autoRotate = false;
  requestAnimationFrame(spin);
}

function startSpin() {
  if (spinning || !spinNeeded()) return;
  spinning = true;
  lastSpin = null;
  requestAnimationFrame(spin);
}

new IntersectionObserver((entries) => {
  sectionVisible = entries.some((e) => e.isIntersecting);
  startSpin();
}).observe(root);
document.addEventListener("visibilitychange", startSpin);

// ---------- panels ----------
const resizeObs = new ResizeObserver((entries) => {
  for (const e of entries) {
    const p = plots.find((x) => x.stage === e.target);
    if (p) p.resize(e.contentRect.width);
  }
  requestDraw();
});

async function buildPanels() {
  plots.forEach((p) => { resizeObs.unobserve(p.stage); p.dispose(); });
  plots = [];
  const grid = $("#tsne-grid");
  grid.innerHTML = "";
  const names = [...(state.showBase ? ["base"] : []), ...state.selected];
  grid.dataset.count = names.length;
  if (!names.length) {
    grid.innerHTML = `<p class="tsne-empty">Select at least one method.</p>`;
    return;
  }
  if (state.dim === "3d") {
    try { await ensureThree(); } catch (e) {
      grid.innerHTML = `<p class="tsne-empty">The 3D view could not load (${e.message}).</p>`;
      return;
    }
  }
  const dim = state.dim;
  for (const method of names) {
    const el = document.createElement("figure");
    el.className = "tsne-panel" + (method === "base" ? " is-base" : "");
    el.innerHTML = `<div class="tsne-stage" role="img" aria-label="t-SNE of ${METHOD_LABELS[method]}"></div>
      <figcaption>${METHOD_LABELS[method]}</figcaption>
      <div class="tsne-loading">Loading…</div>
      <div class="tsne-tip" hidden></div>`;
    grid.appendChild(el);
    const panel = { method, el, stage: el.querySelector(".tsne-stage"), ready: false };
    (dim === "3d" ? make3D : make2D)(panel);
    plots.push(panel);
    resizeObs.observe(panel.stage);
    attachHover(panel);

    Promise.all([load(dim, "base"), method === "base" ? null : load(dim, method)])
      .then(([base, data]) => {
        if (state.dim !== dim || !plots.includes(panel)) return;
        Object.assign(panel, { base, data, ready: true });
        el.querySelector(".tsne-loading").remove();
        requestDraw();
      })
      .catch((e) => (el.querySelector(".tsne-loading").textContent = `Failed to load (${e.message})`));
  }
  el3dHint(dim === "3d");
  root.querySelectorAll(".only-3d").forEach((el) => (el.hidden = dim !== "3d"));
  startSpin();
}

function el3dHint(on) {
  $("#tsne-hint").textContent = on
    ? "Drag to rotate, scroll to zoom, right-drag to pan. All panels share one camera. Auto-rotate pauses while you drag."
    : "Hover a point to see its dataset and class.";
}

function attachHover(panel) {
  const tip = panel.el.querySelector(".tsne-tip");
  let pending = null;
  panel.stage.addEventListener("pointermove", (e) => {
    if (e.buttons) { tip.hidden = true; return; }
    pending = e;
    requestAnimationFrame(() => {
      if (!pending) return;
      const ev = pending; pending = null;
      const i = panel.pick(ev.clientX, ev.clientY);
      if (i < 0) { tip.hidden = true; return; }
      const d = meta.datasets[pointDs[i]];
      tip.innerHTML = `<b style="color:${COLORS[d]}">${d}</b><span>${meta.classes[pointDs[i]][pointCls[i]]}</span>`;
      const r = panel.el.getBoundingClientRect();
      tip.style.left = `${ev.clientX - r.left + 12}px`;
      tip.style.top = `${ev.clientY - r.top + 12}px`;
      tip.hidden = false;
    });
  });
  panel.stage.addEventListener("pointerleave", () => { pending = null; tip.hidden = true; });
}

let drawQueued = false;
function requestDraw() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => {
    drawQueued = false;
    plots.forEach((p) => p.draw());
  });
}

// ---------- timeline ----------
const slider = () => $("#tsne-slider");
function setT(t, fromSlider = false) {
  state.t = Math.max(0, Math.min(4, t));
  if (!fromSlider) slider().value = Math.round(state.t * 100);
  const near = Math.round(state.t);
  root.querySelectorAll(".tsne-steps button").forEach((b, i) => b.classList.toggle("active", i === near));
  $("#tsne-step-label").textContent = Number.isInteger(state.t)
    ? (state.t === 0 ? "Base CLIP (before training)" : `After training on ${meta.steps[state.t]}`)
    : `${meta.steps[Math.floor(state.t)]} → ${meta.steps[Math.ceil(state.t)]}`;
  requestDraw();
}

let last = null;
function tick(now) {
  if (!state.playing) return;
  if (last !== null) {
    const next = state.t + ((now - last) / 1000) * state.speed;
    if (next >= 4) { setT(4); setPlaying(false); return; }
    setT(next);
  }
  last = now;
  requestAnimationFrame(tick);
}
function setPlaying(on) {
  state.playing = on;
  $("#tsne-play").textContent = on ? "❚❚ Pause" : "▶ Play";
  $("#tsne-play").setAttribute("aria-pressed", String(on));
  if (on) {
    if (state.t >= 4) setT(0);
    last = null;
    requestAnimationFrame(tick);
  }
}

// ---------- controls ----------
function renderControls() {
  $("#tsne-methods").innerHTML = meta.methods
    .map((m) => `<button type="button" class="chip" data-m="${m}" aria-pressed="${state.selected.includes(m)}">${METHOD_LABELS[m]}</button>`)
    .join("");
  $("#tsne-steps").innerHTML = meta.steps.map((s) => `<button type="button">${s}</button>`).join("");
  renderLegend();
}

function renderLegend() {
  $("#tsne-legend").innerHTML = meta.datasets
    .map((d) => `<button type="button" class="legend-item" data-d="${d}" aria-pressed="${!state.hidden.has(d)}">
      <i style="background:${COLORS[d]}"></i>${d}${TRAINED.has(d) ? '<small>trained</small>' : ""}</button>`)
    .join("");
}

function wire() {
  root.querySelectorAll("[data-dim]").forEach((b) =>
    b.addEventListener("click", () => {
      if (state.dim === b.dataset.dim) return;
      state.dim = b.dataset.dim;
      root.querySelectorAll("[data-dim]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      buildPanels();
    })
  );
  $("#tsne-methods").addEventListener("click", (e) => {
    const b = e.target.closest("[data-m]");
    if (!b) return;
    const m = b.dataset.m;
    state.selected = state.selected.includes(m)
      ? state.selected.filter((x) => x !== m)
      : meta.methods.filter((x) => x === m || state.selected.includes(x));
    b.setAttribute("aria-pressed", String(state.selected.includes(m)));
    buildPanels();
  });
  $("#tsne-base").addEventListener("change", (e) => { state.showBase = e.target.checked; buildPanels(); });
  const rotate = $("#tsne-rotate");
  rotate.checked = state.autoRotate;
  rotate.addEventListener("change", () => { state.autoRotate = rotate.checked; startSpin(); });
  const fade = $("#tsne-fade");
  fade.checked = state.depthFade;
  fade.addEventListener("change", () => { state.depthFade = fade.checked; requestDraw(); });
  $("#tsne-play").addEventListener("click", () => setPlaying(!state.playing));
  $("#tsne-speed").addEventListener("change", (e) => (state.speed = Number(e.target.value)));
  $("#tsne-snap").addEventListener("change", (e) => (state.snap = e.target.checked));

  const s = slider();
  s.addEventListener("input", () => {
    setPlaying(false);
    let t = s.value / 100;
    if (state.snap && Math.abs(t - Math.round(t)) < 0.12) t = Math.round(t);
    setT(t, true);
  });
  s.addEventListener("change", () => { if (state.snap) setT(Math.round(s.value / 100)); });
  $("#tsne-steps").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    setPlaying(false);
    setT([...b.parentNode.children].indexOf(b));
  });

  const samples = $("#tsne-samples");
  samples.max = SAMPLE_OPTIONS.length - 1;
  samples.value = state.sampleIdx;
  const sampleLabel = () => {
    const v = SAMPLE_OPTIONS[state.sampleIdx];
    $("#tsne-samples-val").textContent = v === Infinity ? "All" : `${v} / dataset`;
  };
  sampleLabel();
  samples.addEventListener("input", () => { state.sampleIdx = Number(samples.value); sampleLabel(); computeVisible(); requestDraw(); });

  const classes = $("#tsne-classes");
  classes.addEventListener("input", () => {
    state.classLimit = Number(classes.value);
    $("#tsne-classes-val").textContent = `${state.classLimit} / dataset`;
    computeVisible();
    requestDraw();
  });

  $("#tsne-legend").addEventListener("click", (e) => {
    const b = e.target.closest("[data-d]");
    if (!b) return;
    const d = b.dataset.d;
    state.hidden.has(d) ? state.hidden.delete(d) : state.hidden.add(d);
    b.setAttribute("aria-pressed", String(!state.hidden.has(d)));
    computeVisible();
    requestDraw();
  });
  $("#tsne-legend-trained").addEventListener("click", () => {
    state.hidden = new Set(meta.datasets.filter((d) => !TRAINED.has(d)));
    renderLegend(); computeVisible(); requestDraw();
  });
  $("#tsne-legend-all").addEventListener("click", () => {
    state.hidden.clear();
    renderLegend(); computeVisible(); requestDraw();
  });
}

// ---------- init (lazy: only once the section is near the viewport) ----------
async function init() {
  try {
    const [m, pts] = await Promise.all([
      fetch(DATA + "meta.json").then((r) => r.json()),
      fetch(DATA + "points.bin").then((r) => r.arrayBuffer()),
    ]);
    meta = m;
    const p = new Uint8Array(pts);
    pointDs = new Uint8Array(meta.count);
    pointCls = new Uint8Array(meta.count);
    for (let i = 0; i < meta.count; i++) { pointDs[i] = p[2 * i]; pointCls[i] = p[2 * i + 1]; }
  } catch (e) {
    $("#tsne-grid").innerHTML = `<p class="tsne-empty">Could not load embedding data. Serve the site over HTTP (see README).</p>`;
    return;
  }
  if (new URLSearchParams(location.search).get("view") === "3d") {
    state.dim = "3d";
    root.querySelectorAll("[data-dim]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.dim === "3d")));
  }
  renderControls();
  wire();
  computeVisible();
  setT(0);
  buildPanels();
}

const io = new IntersectionObserver((entries) => {
  if (entries.some((e) => e.isIntersecting)) { io.disconnect(); init(); }
}, { rootMargin: "400px 0px" });
io.observe(root);
