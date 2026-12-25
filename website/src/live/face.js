// Project A in the browser: find the face, line it up, classify it. A line-by-line port of fer/faces.py, fer/images.py
// and the MTCNN detector of facenet-pytorch (MIT licence). `nets` maps a name to a function(data, shape) -> outputs.
export const NAMES = ["anger", "disgust", "fear", "happy", "neutral", "sad"];
const SIZE = 128, INPUT = 112, EYES = [[0.33 * SIZE, 0.38 * SIZE], [0.67 * SIZE, 0.38 * SIZE]];

// Mean of every source pixel under each target pixel (the "area" mode of PyTorch), scaled as MTCNN expects
function resample(img, x0, y0, w, h, tw, th, out, at) {
  const { data, width } = img, n = tw * th;
  for (let j = 0; j < th; j++) {
    const ya = y0 + Math.floor((j * h) / th), yb = y0 + Math.ceil(((j + 1) * h) / th);
    for (let i = 0; i < tw; i++) {
      const xa = x0 + Math.floor((i * w) / tw), xb = x0 + Math.ceil(((i + 1) * w) / tw);
      let r = 0, g = 0, b = 0;
      for (let y = ya; y < yb; y++) for (let x = xa, p = 4 * (y * width + xa); x < xb; x++, p += 4) { r += data[p]; g += data[p + 1]; b += data[p + 2]; }
      const c = (yb - ya) * (xb - xa), o = at + j * tw + i;
      out[o] = (r / c - 127.5) / 128; out[o + n] = (g / c - 127.5) / 128; out[o + 2 * n] = (b / c - 127.5) / 128;
    }
  }
}

function suppress(boxes, limit, smaller = false) { // boxes: [x1, y1, x2, y2, score, ...]
  const e = smaller ? 1 : 0, area = (b) => (b[2] - b[0] + e) * (b[3] - b[1] + e), kept = [];
  for (const b of [...boxes].sort((p, q) => q[4] - p[4])) {
    if (kept.every((k) => {
      const s = Math.max(0, Math.min(b[2], k[2]) - Math.max(b[0], k[0]) + e) * Math.max(0, Math.min(b[3], k[3]) - Math.max(b[1], k[1]) + e);
      return s / (smaller ? Math.min(area(b), area(k)) : area(b) + area(k) - s) <= limit;
    })) kept.push(b);
  }
  return kept;
}
const square = (b) => { const w = b[2] - b[0], h = b[3] - b[1], l = Math.max(w, h), x = b[0] + w / 2 - l / 2, y = b[1] + h / 2 - l / 2; return [x, y, x + l, y + l, ...b.slice(4)]; };
const shift = (b, r) => { const w = b[2] - b[0] + 1, h = b[3] - b[1] + 1; return [b[0] + r[0] * w, b[1] + r[1] * h, b[2] + r[2] * w, b[3] + r[3] * h, ...b.slice(4)]; };

async function look(img, boxes, size, net) {
  const good = [], { width: w, height: h } = img;
  for (const b of boxes) {
    const x = Math.max(1, Math.trunc(b[0])), y = Math.max(1, Math.trunc(b[1])), ex = Math.min(w, Math.trunc(b[2])), ey = Math.min(h, Math.trunc(b[3]));
    if (ey > y - 1 && ex > x - 1) good.push([b, x - 1, y - 1, ex - x + 1, ey - y + 1]);
  }
  if (!good.length) return [[], null];
  const n = 3 * size * size, input = new Float32Array(good.length * n);
  good.forEach(([, x, y, bw, bh], i) => resample(img, x, y, bw, bh, size, size, input, i * n));
  return [good.map((g) => g[0]), await net(input, [good.length, 3, size, size])];
}

/** Eye centres [[x, y], [x, y]] and box of the largest clear face, or null. img: {data (RGBA), width, height}. */
export async function findEyes(img, nets, minFace = 60) {
  const { width: w, height: h } = img;
  let boxes = [];
  for (let m = 12 / minFace, side = Math.min(w, h) * m; side >= 12; m *= 0.709, side *= 0.709) {
    const tw = Math.trunc(w * m + 1), th = Math.trunc(h * m + 1), input = new Float32Array(3 * tw * th);
    resample(img, 0, 0, w, h, tw, th, input, 0);
    const { box, prob } = await nets.pnet(input, [1, 3, th, tw]), [, , rows, cols] = prob.dims, n = rows * cols, found = [];
    for (let i = 0; i < n; i++) if (prob.data[n + i] >= 0.6) {
      const x = i % cols, y = (i - x) / cols, f = (v) => Math.floor(v / m);
      found.push([f(2 * x + 1), f(2 * y + 1), f(2 * x + 12), f(2 * y + 12), prob.data[n + i], ...[0, 1, 2, 3].map((k) => box.data[k * n + i])]);
    }
    boxes.push(...suppress(found, 0.5));
  }
  boxes = suppress(boxes, 0.7).map((b) => { const bw = b[2] - b[0], bh = b[3] - b[1]; return square([b[0] + b[5] * bw, b[1] + b[6] * bh, b[2] + b[7] * bw, b[3] + b[8] * bh, b[4]]); });
  let [used, out] = await look(img, boxes, 24, nets.rnet);
  if (!used.length) return null;
  boxes = suppress(used.map((b, i) => [...b.slice(0, 4), out.prob.data[2 * i + 1], ...out.box.data.slice(4 * i, 4 * i + 4)]).filter((b) => b[4] > 0.7), 0.7)
    .map((b) => square(shift(b.slice(0, 5), b.slice(5))));
  [used, out] = await look(img, boxes, 48, nets.onet);
  boxes = suppress(used.map((b, i) => {
    const p = out.points.data.slice(10 * i, 10 * i + 10), bw = b[2] - b[0] + 1, bh = b[3] - b[1] + 1;
    return [...shift([...b.slice(0, 4), out.prob.data[2 * i + 1]], out.box.data.slice(4 * i, 4 * i + 4)), [[bw * p[0] + b[0] - 1, bh * p[5] + b[1] - 1], [bw * p[1] + b[0] - 1, bh * p[6] + b[1] - 1]]];
  }).filter((b) => b[4] > 0.7), 0.7, true);
  if (!boxes.length) return null;
  const size = (b) => (b[2] - b[0]) * (b[3] - b[1]) * b[4], best = boxes.reduce((p, q) => (size(q) > size(p) ? q : p));
  return { eyes: best[5], box: best.slice(0, 4) };
}

/** The middle 112 x 112 of the 128 x 128 face with both eyes in fixed places: RGB in 0..1, one colour after the other. */
export function alignFace(img, [[x1, y1], [x2, y2]]) {
  const { data, width: w, height: h } = img, a = (EYES[1][0] - EYES[0][0]) / Math.max(Math.hypot(x2 - x1, y2 - y1), 1e-3), t = Math.atan2(y2 - y1, x2 - x1);
  const c = Math.cos(t) / a, s = Math.sin(t) / a, mx = (x1 + x2) / 2, my = (y1 + y2) / 2, cx = (EYES[0][0] + EYES[1][0]) / 2, cy = EYES[0][1];
  const out = new Float32Array(3 * INPUT * INPUT), n = INPUT * INPUT, edge = (SIZE - INPUT) / 2, cl = (v, top) => Math.min(Math.max(v, 0), top);
  for (let j = 0; j < INPUT; j++) for (let i = 0; i < INPUT; i++) {
    const u = i + edge - cx, v = j + edge - cy, x = mx + c * u - s * v, y = my + s * u + c * v, xf = Math.floor(x), yf = Math.floor(y), fx = x - xf, fy = y - yf;
    const xa = cl(xf, w - 1), xb = cl(xf + 1, w - 1), ya = cl(yf, h - 1) * w, yb = cl(yf + 1, h - 1) * w;
    for (let k = 0; k < 3; k++) {
      const top = data[4 * (ya + xa) + k] * (1 - fx) + data[4 * (ya + xb) + k] * fx, low = data[4 * (yb + xa) + k] * (1 - fx) + data[4 * (yb + xb) + k] * fx;
      out[k * n + j * INPUT + i] = Math.round(top * (1 - fy) + low * fy) / 255;
    }
  }
  return out;
}

/** Everything app.py of the project does for one picture. */
export async function classify(img, nets, minFace) {
  const found = await findEyes(img, nets, minFace);
  if (!found) return null;
  const face = alignFace(img, found.eyes), { prob, heat } = await nets.expression(face, [1, 3, INPUT, INPUT]);
  return { ...found, face, prob: Array.from(prob.data), heat: heat.data };
}

/** Grad-CAM map of one expression, 112 x 112 in 0..1. */
export function heatMap(heat, k) {
  const g = Math.round(Math.sqrt(heat.length / 6)), m = heat.slice(k * g * g, (k + 1) * g * g), out = new Float32Array(INPUT * INPUT), at = (v) => Math.min(Math.max(((v + 0.5) * g) / INPUT - 0.5, 0), g - 1);
  let top = 1e-9;
  for (let j = 0; j < INPUT; j++) for (let i = 0; i < INPUT; i++) {
    const x = at(i), y = at(j), xa = Math.floor(x), ya = Math.floor(y), xb = Math.min(xa + 1, g - 1), yb = Math.min(ya + 1, g - 1), fx = x - xa, fy = y - ya;
    const v = (m[ya * g + xa] * (1 - fx) + m[ya * g + xb] * fx) * (1 - fy) + (m[yb * g + xa] * (1 - fx) + m[yb * g + xb] * fx) * fy;
    out[j * INPUT + i] = v; top = Math.max(top, v);
  }
  return out.map((v) => v / top);
}
