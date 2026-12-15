// In-page PDF viewer built on PDF.js. It renders pages on demand, so mobile browsers
// without a built-in PDF viewer can still read the report. If PDF.js cannot load
// (offline, or opened from file://), it falls back to the browser's native viewer.
const PDF_URL = "assets/2026_alan_undergraduate_honors_thesis.pdf";
const PDFJS = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/";

const pagesEl = document.getElementById("viewer-pages");
const loadingEl = document.getElementById("viewer-loading");
const pageInput = document.getElementById("page-input");
const pageCountEl = document.getElementById("page-count");
const zoomLabel = document.getElementById("zoom-level");

let pdf = null;
let zoom = null; // null = fit width
let pageViews = []; // { wrap, canvas, rendered, task }
let observer = null;
let currentPage = 1;
let baseWidth = 612; // page width in PDF points, updated once the PDF loads

function fallback() {
  document.getElementById("viewer").classList.add("native");
  pagesEl.innerHTML = `
    <iframe class="native-frame" src="${PDF_URL}#view=FitH" title="Thesis PDF"></iframe>
    <p class="viewer-fallback">If the report does not appear, <a href="${PDF_URL}" target="_blank" rel="noopener">open it in a new tab</a> or <a href="${PDF_URL}" download>download it</a>.</p>`;
}

function fitScale(page) {
  const vp = page.getViewport({ scale: 1 });
  const avail = pagesEl.clientWidth - 32;
  return Math.max(0.4, Math.min(avail / vp.width, 2.5));
}

async function renderPage(i) {
  const pv = pageViews[i];
  if (pv.rendered) return;
  pv.rendered = true;
  const page = await pdf.getPage(i + 1);
  const scale = zoom ?? fitScale(page);
  const vp = page.getViewport({ scale });
  const dpr = window.devicePixelRatio || 1;
  const canvas = pv.canvas;
  canvas.width = Math.floor(vp.width * dpr);
  canvas.height = Math.floor(vp.height * dpr);
  canvas.style.width = `${Math.floor(vp.width)}px`;
  canvas.style.height = `${Math.floor(vp.height)}px`;
  pv.wrap.style.width = canvas.style.width;
  pv.wrap.style.height = canvas.style.height;
  pv.task = page.render({
    canvasContext: canvas.getContext("2d"),
    viewport: vp,
    transform: dpr !== 1 ? [dpr, 0, 0, dpr, 0, 0] : null,
  });
  try {
    await pv.task.promise;
  } catch (e) {
    if (e?.name !== "RenderingCancelledException") console.error(e);
  }
}

async function layout() {
  // Size placeholders so scroll height and page positions are right before rendering.
  const first = await pdf.getPage(1);
  baseWidth = first.getViewport({ scale: 1 }).width;
  const scale = zoom ?? fitScale(first);
  const vp = first.getViewport({ scale });
  zoomLabel.textContent = zoom ? `${Math.round(zoom * 100)}%` : "Fit";
  pageViews.forEach((pv) => {
    pv.task?.cancel();
    pv.rendered = false;
    pv.wrap.style.width = `${Math.floor(vp.width)}px`;
    pv.wrap.style.height = `${Math.floor(vp.height)}px`;
    pv.canvas.style.width = pv.wrap.style.width;
    pv.canvas.style.height = pv.wrap.style.height;
  });
  observer?.disconnect();
  observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) renderPage(Number(e.target.dataset.index));
      });
      updateCurrent();
    },
    { root: pagesEl, rootMargin: "600px 0px" }
  );
  pageViews.forEach((pv) => observer.observe(pv.wrap));
}

function updateCurrent() {
  const mid = pagesEl.scrollTop + pagesEl.clientHeight / 3;
  let n = 1;
  for (const pv of pageViews) {
    if (pv.wrap.offsetTop - pagesEl.offsetTop <= mid) n = Number(pv.wrap.dataset.index) + 1;
  }
  currentPage = n;
  if (document.activeElement !== pageInput) pageInput.value = n;
}

function goTo(n) {
  n = Math.min(Math.max(1, n), pdf.numPages);
  const target = pageViews[n - 1].wrap;
  pagesEl.scrollTo({ top: target.offsetTop - pagesEl.offsetTop - 12, behavior: "smooth" });
}

async function setZoom(z) {
  const ratio = pagesEl.scrollTop / Math.max(1, pagesEl.scrollHeight);
  zoom = z;
  await layout();
  pagesEl.scrollTop = ratio * pagesEl.scrollHeight;
}

async function init() {
  let pdfjsLib;
  try {
    if (location.protocol === "file:") throw new Error("file:// cannot fetch the PDF");
    pdfjsLib = await import(PDFJS + "pdf.min.mjs");
    pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.mjs";
    pdf = await pdfjsLib.getDocument(PDF_URL).promise;
  } catch (e) {
    console.warn("PDF.js unavailable, falling back to the native viewer:", e);
    fallback();
    return;
  }

  loadingEl.remove();
  pageCountEl.textContent = pdf.numPages;
  pageInput.max = pdf.numPages;

  for (let i = 0; i < pdf.numPages; i++) {
    const wrap = document.createElement("div");
    wrap.className = "pdf-page";
    wrap.dataset.index = i;
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-label", `Page ${i + 1}`);
    canvas.setAttribute("role", "img");
    wrap.appendChild(canvas);
    pagesEl.appendChild(wrap);
    pageViews.push({ wrap, canvas, rendered: false, task: null });
  }
  await layout();

  pagesEl.addEventListener("scroll", () => requestAnimationFrame(updateCurrent), { passive: true });
  document.getElementById("prev-page").addEventListener("click", () => goTo(currentPage - 1));
  document.getElementById("next-page").addEventListener("click", () => goTo(currentPage + 1));
  pageInput.addEventListener("change", () => goTo(Number(pageInput.value) || 1));
  document.getElementById("zoom-in").addEventListener("click", () => setZoom(Math.min(3, currentScale() + 0.2)));
  document.getElementById("zoom-out").addEventListener("click", () => setZoom(Math.max(0.4, currentScale() - 0.2)));
  document.getElementById("zoom-fit").addEventListener("click", () => setZoom(null));

  let lastWidth = pagesEl.clientWidth;
  let t;
  window.addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(() => {
      if (zoom === null && pagesEl.clientWidth !== lastWidth) {
        lastWidth = pagesEl.clientWidth;
        layout();
      }
    }, 200);
  });
}

function currentScale() {
  if (zoom) return zoom;
  const w = parseFloat(pageViews[0]?.wrap.style.width) || baseWidth;
  return w / baseWidth;
}

init();
