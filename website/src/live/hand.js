// Project B in the browser: a port of veinemo/hand.py, veinemo/video.py and veinemo/pulse.py.
// MIN_QUALITY is the limit of the project for infrared videos. For an ordinary camera and the fixed square, the share of the
// final wave that lies at one rate separated real from false pulses better in simulated videos, so MIN_CLEAR is used there.
export const SIZE = 128, MIN_QUALITY = 0.4, MIN_CLEAR = 0.65;
const GRID = 8, clamp = (v, a, b) => Math.min(Math.max(v, a), b);
export function percentile(x, q) { const s = Float64Array.from(x).sort(), p = (q / 100) * (s.length - 1), i = Math.floor(p); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (p - i); }
const median = (x) => percentile(x, 50), mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;

/* ---------- pictures: {data, w, h}, one number per pixel ---------- */
const mirror = (i, n) => { while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return i; };
function filter({ data, w, h }, kx, ky) {
  const rx = kx.length >> 1, ry = ky.length >> 1, mid = new Float32Array(w * h), out = new Float32Array(w * h), line = new Float32Array(w + 2 * rx), n = kx.length;
  for (let y = 0; y < h; y++) {
    for (let x = -rx; x < w + rx; x++) line[x + rx] = data[y * w + (x >= 0 && x < w ? x : mirror(x, w))];
    for (let x = 0, o = y * w; x < w; x++, o++) { let s = 0; for (let k = 0; k < n; k++) s += kx[k] * line[x + k]; mid[o] = s; }
  }
  for (let y = 0; y < h; y++) for (let k = -ry, o = y * w; k <= ry; k++) { const v = y + k, r = (v >= 0 && v < h ? v : mirror(v, h)) * w, c = ky[k + ry]; for (let x = 0; x < w; x++) out[o + x] += c * mid[r + x]; }
  return { data: out, w, h };
}
export function blur({ data, w, h }, sigma, reach = 4) { // symmetric, so each weight is used for two neighbours at once
  const r = Math.round(sigma * reach * 2 + 1) >> 1, k = Float64Array.from({ length: r + 1 }, (_, i) => Math.exp(-(i * i) / (2 * sigma * sigma))), sum = 2 * k.reduce((a, b) => a + b) - k[0];
  for (let i = 0; i <= r; i++) k[i] /= sum;
  const mid = new Float32Array(w * h), out = new Float32Array(w * h), line = new Float32Array(w + 2 * r), row = (y) => (y >= 0 && y < h ? y : mirror(y, h)) * w;
  for (let y = 0; y < h; y++) {
    for (let x = -r; x < w + r; x++) line[x + r] = data[y * w + (x >= 0 && x < w ? x : mirror(x, w))];
    for (let x = 0, o = y * w; x < w; x++, o++) { let s = k[0] * line[x + r]; for (let i = 1; i <= r; i++) s += k[i] * (line[x + r - i] + line[x + r + i]); mid[o] = s; }
  }
  for (let y = 0; y < h; y++) {
    const o = y * w; for (let x = 0; x < w; x++) out[o + x] = k[0] * mid[o + x];
    for (let i = 1; i <= r; i++) { const u = row(y - i), v = row(y + i), c = k[i]; for (let x = 0; x < w; x++) out[o + x] += c * (mid[u + x] + mid[v + x]); }
  }
  return { data: out, w, h };
}
/** Shrink by averaging, with partly covered pixels counted by their share. */
export function shrink({ data, w, h }, tw, th) {
  const line = (n, t) => Array.from({ length: t }, (_, i) => { const a = (i * n) / t, b = ((i + 1) * n) / t, l = []; for (let p = Math.floor(a); p < Math.min(n, Math.ceil(b - 1e-9)); p++) l.push([p, ((Math.min(b, p + 1) - Math.max(a, p)) * t) / n]); return l; });
  const cols = line(w, tw), rows = line(h, th), out = new Float32Array(tw * th);
  for (let j = 0; j < th; j++) for (let i = 0; i < tw; i++) { let s = 0; for (const [y, a] of rows[j]) for (const [x, b] of cols[i]) s += a * b * data[y * w + x]; out[j * tw + i] = s; }
  return { data: out, w: tw, h: th };
}
/** Read `p` through the 2 x 3 matrix m, which takes target points to source points. outside: null repeats the border. */
function warp({ data, w, h }, m, tw, th, outside = null) {
  const out = new Float32Array(tw * th), at = (x, y) => (outside === null ? data[clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)] : x < 0 || y < 0 || x >= w || y >= h ? outside : data[y * w + x]);
  for (let j = 0; j < th; j++) for (let i = 0; i < tw; i++) {
    const x = m[0] * i + m[1] * j + m[2], y = m[3] * i + m[4] * j + m[5], xa = Math.floor(x), ya = Math.floor(y), fx = x - xa, fy = y - ya;
    if (xa >= 0 && ya >= 0 && xa < w - 1 && ya < h - 1) { const q = ya * w + xa; out[j * tw + i] = (data[q] * (1 - fx) + data[q + 1] * fx) * (1 - fy) + (data[q + w] * (1 - fx) + data[q + w + 1] * fx) * fy; }
    else out[j * tw + i] = (at(xa, ya) * (1 - fx) + at(xa + 1, ya) * fx) * (1 - fy) + (at(xa, ya + 1) * (1 - fx) + at(xa + 1, ya + 1) * fx) * fy;
  }
  return { data: out, w: tw, h: th };
}
const inverse = ([a, b, c, d, e, f]) => { const k = a * e - b * d; return [e / k, -b / k, (b * f - c * e) / k, -d / k, a / k, (c * d - a * f) / k]; };
const times = (p, q) => [p[0] * q[0] + p[1] * q[3], p[0] * q[1] + p[1] * q[4], p[0] * q[2] + p[1] * q[5] + p[2], p[3] * q[0] + p[4] * q[3], p[3] * q[1] + p[4] * q[4], p[3] * q[2] + p[4] * q[5] + p[5]];

/* ---------- the hand ---------- */
/** The hand is bright and the background dark: Otsu threshold, then the largest blob. */
export function handMask(p) {
  const b = blur(p, 3, 3).data.map(Math.round), { w, h } = p, n = w * h, hist = new Float64Array(256);
  for (const v of b) hist[v]++;
  let sum = 0, best = -1, cut = 0, q = 0, m1 = 0;
  for (let i = 0; i < 256; i++) sum += (i * hist[i]) / n;
  for (let i = 0; i < 256; i++) { const pi = hist[i] / n; m1 = m1 * q + i * pi; q += pi; if (q < 1e-7 || q > 1 - 1e-7) { m1 = q ? m1 / q : 0; continue; } m1 /= q; const s = q * (1 - q) * (m1 - (sum - q * m1) / (1 - q)) ** 2; if (s > best) { best = s; cut = i; } }
  const part = new Int32Array(n); let label = 0, top = 0, win = 0; const stack = [];
  for (let i = 0; i < n; i++) if (b[i] > cut && !part[i]) {
    let size = 0; part[i] = ++label; stack.push(i);
    while (stack.length) { const p0 = stack.pop(), x = p0 % w, y = (p0 - x) / w; size++; for (let v = Math.max(0, y - 1); v <= Math.min(h - 1, y + 1); v++) for (let u = Math.max(0, x - 1); u <= Math.min(w - 1, x + 1); u++) { const r = v * w + u; if (b[r] > cut && !part[r]) { part[r] = label; stack.push(r); } } }
    if (size > top) { top = size; win = label; }
  }
  if (!label) throw new Error("No hand found: the picture has no bright region.");
  return { data: Float32Array.from(part, (v) => (v === win ? 1 : 0)), w, h };
}
/** Rotation, zoom and shift that put the back of the hand upright in a SIZE x SIZE square. */
export function roiTransform({ data, w, h }) {
  const left = new Float64Array(h).fill(-1), right = new Float64Array(h); let a = h, b = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (data[y * w + x]) { if (left[y] < 0) left[y] = x; right[y] = x; a = Math.min(a, y); b = y; }
  const H = b - a, L = Array.from({ length: 25 }, (_, i) => Math.trunc(b - 0.7 * H + (i / 24) * 0.45 * H)), M = L.map((r) => (left[r] + right[r]) / 2), lm = mean(L), mm = mean(M);
  const slope = clamp(L.reduce((s, l, i) => s + (l - lm) * (M[i] - mm), 0) / L.reduce((s, l) => s + (l - lm) ** 2, 0), -0.6, 0.6), t = Math.atan(slope), c = Math.cos(t), s = Math.sin(t), X = [], Y = [];
  for (let y = 0; y < h; y++) if (y > b - 0.75 * H) for (let x = 0; x < w; x++) if (data[y * w + x]) { X.push(x * c - y * s); Y.push(x * s + y * c); }
  const bottom = percentile(Y, 99.5), band = X.filter((_, i) => Y[i] < bottom - 0.2 * H && Y[i] > bottom - 0.5 * H);
  if (!band.length) throw new Error("No hand found: the bright region is too small.");
  const l = percentile(band, 1), r = percentile(band, 99), side = 0.84 * (r - l), top = bottom - 0.16 * H - side, z = SIZE / side, x0 = (l + r) / 2 - side / 2;
  return [c * z, -s * z, -x0 * z, s * z, c * z, -top * z];
}
/** The square in the middle of the picture that the person fills with the hand (ordinary cameras, any background). */
export const boxTransform = (w, h) => { const side = 0.6 * Math.min(w, h), z = SIZE / side; return [z, 0, (-(w - side) / 2) * z, 0, z, (-(h - side) / 2) * z]; };
const boxMask = (w, h) => { const side = 0.72 * Math.min(w, h), d = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d[y * w + x] = Math.abs(x - w / 2) < side / 2 && Math.abs(y - h / 2) < side / 2 ? 1 : 0; return { data: d, w, h }; };
export const corners = (m) => { const i = inverse(m); return [[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]].map(([x, y]) => [i[0] * x + i[1] * y + i[2], i[3] * x + i[4] * y + i[5]]); };
export const region = (p, m) => { const r = warp(p, inverse(m), SIZE, SIZE); r.data = r.data.map(Math.round); return r; };

/** Local contrast stretching (CLAHE, limit 3, 4 x 4 tiles), so faint veins become visible. */
export function enhance({ data, w, h }) {
  const T = 4, tw = w / T, th = h / T, area = tw * th, limit = Math.max(1, Math.trunc((3 * area) / 256)), luts = [];
  for (let j = 0; j < T; j++) for (let i = 0; i < T; i++) {
    const hist = new Int32Array(256); let extra = 0, sum = 0;
    for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) hist[data[(j * th + y) * w + i * tw + x]]++;
    for (let v = 0; v < 256; v++) if (hist[v] > limit) { extra += hist[v] - limit; hist[v] = limit; }
    const each = Math.trunc(extra / 256); let rest = extra - 256 * each;
    if (each) for (let v = 0; v < 256; v++) hist[v] += each;
    if (rest) for (let v = 0, step = Math.max(Math.trunc(256 / rest), 1); v < 256 && rest > 0; v += step, rest--) hist[v]++;
    luts.push(Float32Array.from(hist, (n) => { sum += n; return clamp(Math.round((sum * 255) / area), 0, 255); }));
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = data[y * w + x], u = x / tw - 0.5, r = y / th - 0.5, i = Math.floor(u), j = Math.floor(r), fx = u - i, fy = r - j, ia = Math.max(i, 0), ib = Math.min(i + 1, T - 1), ja = Math.max(j, 0) * T, jb = Math.min(j + 1, T - 1) * T;
    out[y * w + x] = Math.round((luts[ja + ia][v] * (1 - fx) + luts[ja + ib][v] * fx) * (1 - fy) + (luts[jb + ia][v] * (1 - fx) + luts[jb + ib][v] * fx) * fy);
  }
  return { data: out, w, h };
}
/** Strength of dark lines, 0..1: the larger Hessian eigenvalue, best over three vein widths. */
export function veinMap(roi) {
  const e = enhance(roi), x = { ...e, data: e.data.map((v) => v / 255) }, best = new Float32Array(roi.w * roi.h);
  for (const s of [2, 3, 4]) {
    const g = blur(x, s); g.data = g.data.map((v) => v * s * s);
    const xx = filter(g, [1, -2, 1], [1, 2, 1]).data, yy = filter(g, [1, 2, 1], [1, -2, 1]).data, xy = filter(g, [-1, 0, 1], [-1, 0, 1]).data;
    for (let i = 0; i < best.length; i++) { const a = xx[i] / 4, b = yy[i] / 4, c = xy[i] / 4, root = Math.sqrt((a - b) ** 2 / 4 + c * c); best[i] = Math.max(best[i], (a + b) / 2 + root - Math.abs((a + b) / 2 - root)); }
  }
  const top = Math.max(percentile(best, 99), 1e-6);
  return { data: best.map((v) => clamp(v / top, 0, 1)), w: roi.w, h: roi.h };
}

/* ---------- following the hand ---------- */
/** Shift and small rotation of the hand against the first frame (ECC, Evangelidis and Psarakis 2008, as in OpenCV). */
class Tracker {
  constructor(first, mask) {
    this.scale = Math.min(1, 160 / Math.max(first.w, first.h));
    this.first = this.prepare(first); this.move = [1, 0, 0, 0, 1, 0]; this.lost = 0;
    const { w, h } = this.first; this.mask = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) this.mask[y * w + x] = mask.data[Math.min(mask.h - 1, Math.floor((y * mask.h) / h)) * mask.w + Math.min(mask.w - 1, Math.floor((x * mask.w) / w))];
  }
  prepare(p) {
    const x = this.scale < 1 ? shrink(p, Math.round(p.w * this.scale), Math.round(p.h * this.scale)) : p, a = blur(x, 1), b = blur(x, 8).data;
    a.data = a.data.map((v, i) => v / (b[i] + 5)); return a;
  }
  follow(frame) {
    const next = this.align(this.prepare(frame));
    if (next) this.move = next; else this.lost++;
    const m = [...this.move]; m[2] /= this.scale; m[5] /= this.scale; return m;
  }
  align(img) {
    const { w, h } = img, n = w * h, T = this.first.data, half = [-0.5, 0, 0.5];
    const gx = filter(img, half, [1]).data, gy = filter(img, [1], half).data, I = img.data;
    for (let i = 0; i < n; i++) { gx[i] *= this.mask[i]; gy[i] *= this.mask[i]; }
    const V = new Float64Array(n), A = new Float64Array(n), B = new Float64Array(n), on = new Uint8Array(n);
    let m = [...this.move], rho = -1, last = -1e-3;
    for (let step = 1; step <= 15 && Math.abs(rho - last) >= 1e-3; step++) {
      let count = 0, si = 0, st = 0;
      for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
        const u = m[0] * x + m[1] * y + m[2], v = m[3] * x + m[4] * y + m[5], xa = Math.floor(u), ya = Math.floor(v);
        on[i] = 0; // only places on the hand carry weight, so the rest is skipped
        if (xa < 0 || ya < 0 || xa >= w - 1 || ya >= h - 1) continue;
        const q = ya * w + xa, fx = u - xa, fy = v - ya, r = (fy >= 0.5 ? q + w : q) + (fx >= 0.5 ? 1 : 0);
        if (!this.mask[r]) continue;
        const c0 = (1 - fx) * (1 - fy), c1 = fx * (1 - fy), c2 = (1 - fx) * fy, c3 = fx * fy;
        V[i] = c0 * I[q] + c1 * I[q + 1] + c2 * I[q + w] + c3 * I[q + w + 1];
        A[i] = c0 * gx[q] + c1 * gx[q + 1] + c2 * gx[q + w] + c3 * gx[q + w + 1];
        B[i] = c0 * gy[q] + c1 * gy[q + 1] + c2 * gy[q + w] + c3 * gy[q + w + 1];
        on[i] = 1; count++; si += V[i]; st += T[i];
      }
      if (count < 100) return null;
      si /= count; st /= count;
      const c = m[0], s = m[3], pi = [0, 0, 0], pt = [0, 0, 0];
      let h0 = 0, h1 = 0, h2 = 0, h4 = 0, h5 = 0, h8 = 0, p0 = 0, p1 = 0, p2 = 0, t0 = 0, t1 = 0, t2 = 0, ii = 0, tt = 0, it = 0;
      for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) if (on[i]) {
        const a = A[i], b = B[i], j0 = a * (-x * s - y * c) + b * (x * c - y * s), p = V[i] - si, t = T[i] - st;
        h0 += j0 * j0; h1 += j0 * a; h2 += j0 * b; h4 += a * a; h5 += a * b; h8 += b * b;
        p0 += j0 * p; p1 += a * p; p2 += b * p; t0 += j0 * t; t1 += a * t; t2 += b * t; ii += p * p; tt += t * t; it += t * p;
      }
      pi[0] = p0; pi[1] = p1; pi[2] = p2; pt[0] = t0; pt[1] = t1; pt[2] = t2;
      const inv = invert3([h0, h1, h2, h1, h4, h5, h2, h5, h8]);
      last = rho; rho = it / Math.sqrt(ii * tt);
      if (!inv || Number.isNaN(rho)) return null;
      const mul = (v) => [0, 1, 2].map((r) => inv[3 * r] * v[0] + inv[3 * r + 1] * v[1] + inv[3 * r + 2] * v[2]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const ph = mul(pi), below = it - dot(pt, ph);
      if (below <= 0) return null;
      const k = (ii - dot(pi, ph)) / below, d = mul([0, 1, 2].map((q) => k * pt[q] - pi[q])), t = d[0] + Math.asin(clamp(s, -1, 1));
      m = [Math.cos(t), -Math.sin(t), m[2] + d[1], Math.sin(t), Math.cos(t), m[5] + d[2]];
    }
    return m;
  }
}
function invert3([a, b, c, d, e, f, g, h, i]) { const k = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g); return Math.abs(k) < 1e-30 ? null : [e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d].map((v) => v / k); }

/** Give it one frame after the other; it returns the mean brightness of the 8 x 8 tiles of the hand region. */
export class HandReader {
  constructor(first, automatic, every = 1) {
    const mask = automatic ? handMask(first) : boxMask(first.w, first.h);
    this.base = automatic ? roiTransform(mask) : boxTransform(first.w, first.h);
    this.track = new Tracker(first, mask); this.move = [1, 0, 0, 0, 1, 0]; this.every = every; this.n = 0;
  }
  read(frame) {
    if (this.n && this.n % this.every === 0) this.move = this.track.follow(frame);
    this.n++;
    return shrink(region(frame, times(this.base, inverse(this.move))), GRID, GRID).data;
  }
  get outline() { return corners(times(this.base, inverse(this.move))); }
}

/* ---------- the pulse ---------- */
/** Butterworth band-pass of order 3, run forwards and backwards, like scipy.signal.sosfiltfilt. */
export function bandpass(x, hz, low, high) {
  const W = (f) => 4 * Math.tan((Math.PI * f) / hz), lo = W(low), hi = W(high), bw = hi - lo, w2 = lo * hi, C = (re, im = 0) => ({ re, im });
  const mul = (a, b) => C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re), div = (a, b) => { const d = b.re * b.re + b.im * b.im; return C((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d); };
  const root = (a) => { const r = Math.hypot(a.re, a.im), re = Math.sqrt((r + a.re) / 2); return C(re, (a.im < 0 ? -1 : 1) * Math.sqrt(Math.max(0, (r - a.re) / 2))); };
  const poles = []; let below = C(1);
  for (const k of [-2, 0, 2]) {
    const p = C((-Math.cos((Math.PI * k) / 6) * bw) / 2, (-Math.sin((Math.PI * k) / 6) * bw) / 2), sq = mul(p, p), r = root(C(sq.re - w2, sq.im));
    for (const s of [1, -1]) { const q = C(p.re + s * r.re, p.im + s * r.im), d = C(4 - q.re, -q.im); below = mul(below, d); poles.push(div(C(4 + q.re, q.im), d)); }
  }
  const pairs = poles.filter((p) => p.im > 1e-9).map((p) => [-2 * p.re, p.re * p.re + p.im * p.im]), real = poles.filter((p) => Math.abs(p.im) <= 1e-9).map((p) => p.re);
  if (real.length) pairs.push([-(real[0] + real[1]), real[0] * real[1]]);
  const gain = (bw ** 3 * 64) / below.re, pad = 21, n = x.length;
  if (n <= pad) throw new Error("The recording is too short.");
  let y = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) { y[i] = 2 * x[0] - x[pad - i]; y[n + pad + i] = 2 * x[n - 1] - x[n - 2 - i]; }
  y.set(x, pad);
  const run = (v) => {
    let level = v[0];
    pairs.forEach(([a1, a2], k) => {
      const g = k ? 1 : gain; let z1 = -g * level, z2 = -g * level; level = 0; // steady state for a constant input
      for (let i = 0; i < v.length; i++) { const u = v[i], o = g * u + z1; z1 = z2 - a1 * o; z2 = -g * u - a2 * o; v[i] = o; }
    });
  };
  run(y); y.reverse(); run(y); y.reverse();
  return y.slice(pad, n + pad);
}
const power = (x, freq, hz) => { const w = (2 * Math.PI * freq) / hz, c = 2 * Math.cos(w); let a = 0, b = 0; for (const v of x) { const t = v + c * a - b; b = a; a = t; } return a * a + b * b - c * a * b; };
/** Heart rate in Hz: the strongest frequency between 0.7 and 3 per second. */
export function rateFromSpectrum(x, hz) {
  const n = x.length, t = (n - 1) / 2, m = mean(x); let up = 0, down = 0;
  for (let i = 0; i < n; i++) { up += (i - t) * (x[i] - m); down += (i - t) ** 2; }
  const flat = Array.from(x, (v, i) => v - m - ((i - t) * up) / down), fm = mean(flat), y = flat.map((v, i) => (v - fm) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n))), nfft = Math.max(n, Math.trunc(hz * 120));
  let best = -1, rate = 0;
  for (let k = Math.ceil((0.7 * nfft) / hz - 1e-9); k <= (3 * nfft) / hz + 1e-9; k++) { const p = power(y, (k * hz) / nfft, hz); if (p > best) { best = p; rate = (k * hz) / nfft; } }
  return rate;
}
/** Combine the tiles into one wave: tiles with a clear rhythm count more. Darker skin = more blood = up. */
export function pulseWave(rows, hz) {
  const n = rows.length, cols = Array.from({ length: GRID * GRID }, (_, k) => { const c = rows.map((r) => r[k]), m = mean(c); return c.map((v) => -(v / m - 1)); });
  const wide = cols.map((c) => bandpass(c, hz, 0.5, Math.min(8, 0.45 * hz))), narrow = cols.map((c) => bandpass(c, hz, 0.7, 3));
  const rate = rateFromSpectrum(Array.from({ length: n }, (_, i) => median(narrow.map((c) => c[i]))), hz);
  const share = (c, rate) => { const y = c.map((v, i) => v * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)))); let near = 0, all = 0; for (let k = 1; (k * hz) / n < 3 && k <= n / 2; k++) { const f = (k * hz) / n, p = f > 0.58 ? power(y, f, hz) : 0; if (Math.abs(f - rate) < 0.12) near += p; if (f > 0.7) all += p; } return near / Math.max(all, 1e-30); };
  const quality = narrow.map((c) => share(c, rate));
  const mid = median(quality), weight = quality.map((q) => (q >= mid ? q : 0)), sum = weight.reduce((a, b) => a + b, 0);
  const wave = Array.from({ length: n }, (_, i) => wide.reduce((s, c, k) => s + (c[i] * weight[k]) / sum, 0)), slim = bandpass(wave, hz, 0.7, 3);
  return { wave, quality: mid, clear: share(slim, rateFromSpectrum(slim, hz)) };
}
/** Sample positions of the pulse peaks, found near the dominant rate. */
export function beats(x, hz) {
  const rate = rateFromSpectrum(bandpass(x, hz, 0.7, 3), hz), y = bandpass(x, hz, 0.5, Math.min(2.5 * rate, 0.45 * hz)), n = y.length, m = mean(y), sd = Math.sqrt(mean(y.map((v) => (v - m) ** 2))), gap = Math.max(1, Math.trunc((0.6 * hz) / rate));
  let peaks = [];
  for (let i = 1; i < n - 1; i++) if (y[i] > y[i - 1]) { let j = i; while (j < n - 1 && y[j + 1] === y[i]) j++; if (j < n - 1 && y[j + 1] < y[i]) peaks.push((i + j) >> 1); i = j; }
  const keep = new Set(peaks);
  for (const p of [...peaks].sort((a, b) => y[b] - y[a] || b - a)) if (keep.has(p)) for (const q of peaks) if (q !== p && Math.abs(q - p) < gap) keep.delete(q);
  peaks = peaks.filter((p) => keep.has(p));
  return peaks.filter((p) => { let a = y[p], b = y[p]; for (let i = p; i >= 0 && y[i] <= y[p]; i--) a = Math.min(a, y[i]); for (let i = p; i < n && y[i] <= y[p]; i++) b = Math.min(b, y[i]); return y[p] - Math.max(a, b) >= 0.4 * sd; });
}
/** For drawings only: the highest point of the wave within 0.15 seconds of every beat. */
export const crests = (x, peaks, hz) => { const r = Math.max(1, Math.trunc(0.15 * hz)); return peaks.map((p) => { let b = Math.max(0, p - r); for (let i = b; i <= Math.min(x.length - 1, p + r); i++) if (x[i] > x[b]) b = i; return b; }); };
/** Beats per minute from the gaps between beats, or null when fewer than ten gaps are plausible. */
export function heartRate(x, hz) {
  const p = beats(x, hz), gaps = p.slice(1).map((v, i) => (v - p[i]) / hz); if (!gaps.length) return null;
  const mid = median(gaps), good = gaps.filter((g) => Math.abs(g - mid) < 0.3 * mid && g > 0.33 && g < 1.5);
  return good.length < 10 ? null : 60 / mean(good);
}
/** Cameras deliver frames at uneven times: put the tiles on an even clock. */
export function even(times, rows, top = 30) {
  const steps = times.slice(1).map((t, i) => t - times[i]), hz = Math.min(top, Math.max(1, Math.round(1 / median(steps)))), n = Math.floor((times.at(-1) - times[0]) * hz + 1e-6) + 1, out = []; let j = 0;
  for (let i = 0; i < n; i++) { const t = times[0] + i / hz; while (j < times.length - 2 && times[j + 1] < t) j++; const f = clamp((t - times[j]) / (times[j + 1] - times[j]), 0, 1); out.push(rows[j].map((v, k) => v + (rows[j + 1][k] - v) * f)); }
  return { hz, rows: out, worst: Math.max(...steps) };
}
