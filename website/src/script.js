// Draws a hand the way a near-infrared camera sees it: bright skin, dark veins,
// brightness that falls slightly with each heartbeat. It is a drawing, not data.
const canvas = document.getElementById("hand");
const trace = document.getElementById("trace");
const pause = document.getElementById("pause");
const W = canvas.width, H = canvas.height, N = W * H;
const ctx = canvas.getContext("2d");

// Tapered bones: x1, y1, r1, x2, y2, r2
const bones = [
  [225, 500, 62, 225, 640, 66], [200, 480, 56, 138, 292, 42], [214, 480, 52, 195, 268, 41],
  [236, 480, 52, 251, 276, 41], [248, 480, 54, 306, 310, 38],
  [139, 285, 37, 122, 185, 31], [122, 185, 31, 108, 80, 26],
  [195, 262, 37, 190, 150, 32], [190, 150, 32, 187, 42, 27],
  [251, 272, 36, 265, 165, 31], [265, 165, 31, 279, 64, 26],
  [306, 308, 34, 334, 225, 27], [334, 225, 27, 357, 148, 22],
  [172, 445, 48, 96, 368, 35], [96, 368, 35, 40, 274, 27],
];
const inside = (x, y) => {
  let sum = 0;
  for (const [ax, ay, ar, bx, by, br] of bones) {
    const dx = bx - ax, dy = by - ay;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
    sum += Math.exp((ar + (br - ar) * t - Math.hypot(x - ax - dx * t, y - ay - dy * t)) / 7);
  }
  return 7 * Math.log(sum); // smooth distance to the edge, positive inside
};

// Veins: width, then points from the wrist upward
const veins = [
  [11, 176, 610, 172, 555, 162, 490, 156, 425, 159, 365, 169, 318, 168, 268],
  [5, 168, 268, 152, 225, 143, 180, 131, 120], [5, 168, 268, 178, 225, 178, 170, 182, 110],
  [9, 236, 610, 229, 560, 221, 500, 214, 435, 219, 372, 223, 315, 223, 262],
  [4, 223, 262, 208, 215, 203, 160, 199, 100], [4, 223, 262, 240, 220, 248, 165, 259, 110],
  [10, 280, 610, 283, 550, 290, 480, 288, 415, 279, 355, 276, 300, 276, 262],
  [4, 276, 262, 280, 215, 285, 160], [4, 278, 320, 300, 282, 314, 235, 326, 190],
  [6, 159, 365, 188, 341, 219, 356, 250, 334, 279, 355],
  [5, 172, 555, 198, 530, 221, 500], [5, 214, 435, 252, 446, 290, 480], [4, 156, 425, 184, 408, 214, 435],
  [6, 162, 490, 128, 432, 96, 384, 64, 322],
];
const layer = document.createElement("canvas");
layer.width = W; layer.height = H;
const pen = layer.getContext("2d", { willReadFrequently: true });
pen.strokeStyle = "#fff"; pen.lineCap = pen.lineJoin = "round";
for (const [width, ...p] of veins) {
  pen.lineWidth = width;
  pen.beginPath();
  pen.moveTo(p[0], p[1]);
  for (let i = 2; i < p.length - 2; i += 2) pen.quadraticCurveTo(p[i], p[i + 1], (p[i] + p[i + 2]) / 2, (p[i + 1] + p[i + 3]) / 2);
  pen.lineTo(p.at(-2), p.at(-1));
  pen.stroke();
}
const drawn = pen.getImageData(0, 0, W, H).data;
let vein = new Float32Array(N);
for (let i = 0; i < N; i++) vein[i] = drawn[i * 4 + 3] / 255;
for (let pass = 0; pass < 2; pass++) for (const step of [1, W]) { // soften, as tissue does
  const out = new Float32Array(N);
  for (let i = 3 * W; i < N - 3 * W; i++) out[i] = (vein[i - 2 * step] + vein[i - step] + vein[i] + vein[i + step] + vein[i + 2 * step]) / 5;
  vein = out;
}

const skin = new Float32Array(N), grain = new Float32Array(N), sample = [];
for (let i = 0; i < N; i++) {
  const x = i % W, y = (i / W) | 0, d = inside(x, y);
  const edge = Math.max(0, Math.min(1, (d + 1) / 15));
  skin[i] = edge * edge * (3 - 2 * edge) * (0.8 + 0.1 * Math.sin(x / 47) * Math.sin(y / 61));
  grain[i] = (Math.random() - 0.5) * 0.06;
  if (d > 6 && i % 37 === 0) sample.push(i);
}

// False colour, after infrared film: teal shadows, crimson midtones, pink highlights
const stops = [[0, 11, 59, 70], [0.22, 60, 30, 62], [0.48, 168, 22, 74], [0.74, 238, 98, 140], [1, 255, 212, 222]];
const colour = new Uint32Array(256);
for (let v = 0, s = 0; v < 256; v++) {
  const f = v / 255;
  if (f > stops[s + 1][0]) s++;
  const [a, b] = [stops[s], stops[s + 1]], k = (f - a[0]) / (b[0] - a[0]);
  const c = (j) => Math.round(a[j] + (b[j] - a[j]) * k);
  colour[v] = (255 << 24) | (c(3) << 16) | (c(2) << 8) | c(1);
}

const beat = (t) => {
  const p = (((t * 1.15) % 1) + 1) % 1;
  const rise = p < 0.14 ? Math.sin((p / 0.14) * (Math.PI / 2)) ** 2 : 1;
  const fall = p < 0.14 ? 1 : (Math.exp(-(p - 0.14) * 3.2) - 0.064) / 0.936;
  return rise * fall + 0.16 * Math.exp(-(((p - 0.48) / 0.07) ** 2));
};
const light = (i, t) => {
  const b = beat(t - (H - i / W) / 5000); // the beat reaches the fingers last
  return skin[i] * (1 - 0.05 * b) - vein[i] * skin[i] * (0.42 + 0.1 * b);
};
const average = (t) => sample.reduce((sum, i) => sum + light(i, t), 0) / sample.length;

const image = ctx.createImageData(W, H), pixels = new Uint32Array(image.data.buffer);
function drawHand(t) {
  const rows = Array.from({ length: H }, (_, y) => beat(t - (H - y) / 5000));
  const shift = (Math.random() * N) | 0;
  for (let i = 0; i < N; i++) {
    const s = skin[i];
    if (s === 0) { pixels[i] = colour[0]; continue; }
    const b = rows[(i / W) | 0];
    const v = s * (1 - 0.05 * b) - vein[i] * s * (0.42 + 0.1 * b) + grain[(i + shift) % N] * s;
    pixels[i] = colour[Math.max(0, Math.min(255, (v * 285) | 0))];
  }
  ctx.putImageData(image, 0, 0);
}

const pen2 = trace.getContext("2d");
const history = [], RATE = 30, GAP = 2.4;
for (let i = 1100; i > 0; i--) history.push(average(-i / RATE));
const low = Math.min(...history), high = Math.max(...history);
function drawTrace() {
  const w = trace.clientWidth, h = trace.clientHeight, dpr = window.devicePixelRatio || 1;
  if (trace.width !== Math.round(w * dpr)) { trace.width = Math.round(w * dpr); trace.height = Math.round(h * dpr); }
  pen2.setTransform(dpr, 0, 0, dpr, 0, 0);
  pen2.clearRect(0, 0, w, h);
  pen2.strokeStyle = "#FF9DB8"; pen2.lineWidth = 2; pen2.lineJoin = "round";
  pen2.beginPath();
  for (let i = 0; i < history.length; i++) {
    const x = w - (history.length - 1 - i) * GAP;
    if (x < -GAP) continue;
    pen2.lineTo(x, h - 14 - ((history[i] - low) / (high - low)) * (h - 28));
  }
  pen2.stroke();
}

drawHand(0.15);
drawTrace();
addEventListener("resize", drawTrace);

if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  let running = true, visible = true, clock = 0, last = 0;
  pause.hidden = false;
  pause.addEventListener("click", () => {
    running = !running;
    pause.textContent = running ? "Pause" : "Play";
  });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(document.querySelector(".hero"));
  requestAnimationFrame(function frame(now) {
    requestAnimationFrame(frame);
    if (!running || !visible || now - last < 1000 / RATE - 2) return;
    last = now;
    clock += 1 / RATE;
    drawHand(clock);
    history.push(average(clock));
    history.shift();
    drawTrace();
  });
}
