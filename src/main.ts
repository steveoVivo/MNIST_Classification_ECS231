import { contributions, loadModel, Model, predict, ProjectionModel } from "./models.js";
import { toMnist } from "./preprocess.js";

const MODELS = [
  { key: "pca_lda", name: "PCA + LDA", file: "models/pca_lda.json" },
  { key: "lda", name: "LDA (raw pixels)", file: "models/lda.json" },
  { key: "per_digit_pca", name: "Per-digit PCA", file: "models/per_digit_pca.json" },
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const pad = $<HTMLCanvasElement>("pad");
const preview = $<HTMLCanvasElement>("preview");
const heat = $<HTMLCanvasElement>("heat");
const pctx = pad.getContext("2d")!;
const loaded: Record<string, Model> = {};

// ---------------------------------------------------------------- drawing
function clearPad() {
  pctx.fillStyle = "black";
  pctx.fillRect(0, 0, pad.width, pad.height);
  render(null);
}

let drawing = false;
let last: [number, number] | null = null;

function pos(e: PointerEvent): [number, number] {
  const r = pad.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * pad.width, ((e.clientY - r.top) / r.height) * pad.height];
}

function stroke(to: [number, number]) {
  pctx.strokeStyle = "white";
  pctx.lineWidth = 20;
  pctx.lineCap = pctx.lineJoin = "round";
  pctx.beginPath();
  const from = last ?? to;
  pctx.moveTo(from[0], from[1]);
  pctx.lineTo(to[0], to[1]);
  pctx.stroke();
  last = to;
  schedule();
}

pad.addEventListener("pointerdown", (e) => {
  drawing = true;
  last = null;
  pad.setPointerCapture(e.pointerId);
  stroke(pos(e));
});
pad.addEventListener("pointermove", (e) => drawing && stroke(pos(e)));
pad.addEventListener("pointerup", () => { drawing = false; last = null; });
pad.addEventListener("pointercancel", () => { drawing = false; last = null; });
$("clear").addEventListener("click", clearPad);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") clearPad(); });

// ---------------------------------------------------------------- inference
let pending = false;
function schedule() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; render(toMnist(pad)); });
}

function render(x: Float32Array | null) {
  drawImage(preview, x ?? new Float32Array(784), (v) => [v * 255, v * 255, v * 255]);
  for (const m of MODELS) {
    const card = $(`card-${m.key}`);
    const model = loaded[m.key];
    const digit = card.querySelector(".digit")!;
    const runners = card.querySelector(".runners")!;
    if (!model) { digit.textContent = "…"; runners.textContent = "loading"; continue; }
    if (!x) { digit.textContent = "–"; runners.textContent = "draw a digit"; continue; }
    const p = predict(model, x);
    digit.textContent = String(p.label);
    runners.textContent = `then ${p.ranking[1]}, ${p.ranking[2]}`;
  }
  renderWhy(x);
}

function renderWhy(x: Float32Array | null) {
  const model = loaded["pca_lda"] as ProjectionModel | undefined;
  const caption = $("why-caption");
  if (!model || !x) {
    drawImage(heat, new Float32Array(784), () => GRAY);
    caption.textContent = "Draw a digit to see which strokes drove the PCA + LDA answer.";
    return;
  }
  const [a, b] = predict(model, x).ranking;
  const c = contributions(model, x, a, b);
  // Scale colors to the 98th-percentile size so a few extreme pixels don't wash out the rest.
  const sorted = Array.from(c, Math.abs).sort((p, q) => p - q);
  const scale = Math.max(sorted[Math.floor(sorted.length * 0.98)], 1e-9);
  drawImage(heat, c, (v) => diverging(v / scale));
  caption.innerHTML = `Why <b>${a}</b> and not <b>${b}</b>: red pixels pushed toward ${a}, blue toward ${b}.`;
}

// ---------------------------------------------------------------- 28x28 rendering
const GRAY: [number, number, number] = [239, 239, 239];
const RED: [number, number, number] = [196, 39, 42];
const BLUE: [number, number, number] = [23, 87, 172];

function diverging(t: number): [number, number, number] {
  const end = t > 0 ? RED : BLUE;
  const s = Math.min(1, Math.abs(t));
  return [0, 1, 2].map((k) => GRAY[k] + (end[k] - GRAY[k]) * s) as [number, number, number];
}

function drawImage(canvas: HTMLCanvasElement, values: Float32Array, color: (v: number) => number[]) {
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const [r, g, b] = color(values[i]);
    img.data.set([r, g, b, 255], i * 4);
  }
  ctx.putImageData(img, 0, 0);
}

// ---------------------------------------------------------------- start
clearPad();
for (const m of MODELS) {
  loadModel(m.file)
    .then((model) => { loaded[m.key] = model; schedule(); })
    .catch((err) => {
      $(`card-${m.key}`).querySelector(".runners")!.textContent = "failed to load";
      console.error(err);
    });
}
