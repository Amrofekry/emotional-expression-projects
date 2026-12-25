import { NAMES, heatMap } from "./face.js";
import { HandReader, MIN_CLEAR, MIN_QUALITY, SIZE, beats, corners, crests, enhance, even, handMask, heartRate, pulseWave, region, roiTransform, boxTransform, veinMap } from "./hand.js";

const $ = (id) => document.getElementById(id), wait = (ms) => new Promise((r) => setTimeout(r, ms));
const grabber = document.createElement("canvas"), pen = grabber.getContext("2d", { willReadFrequently: true });

/** Picture or video frame as pixels, made smaller when `scale(w, h)` is below 1. */
function grab(source, w, h, scale) {
  const s = Math.min(1, scale(w, h)); w = Math.round(w * s); h = Math.round(h * s);
  if (grabber.width !== w || grabber.height !== h) { grabber.width = w; grabber.height = h; pen.imageSmoothingQuality = "high"; }
  pen.drawImage(source, 0, 0, w, h);
  return pen.getImageData(0, 0, w, h);
}

/* ---------- camera: one at a time ---------- */
let stream = null, owner = null;
const WHY = { NotAllowedError: "The browser has no permission to use the camera. Allow it in the address bar or in the settings, then press Start camera again.", NotFoundError: "No camera was found. Connect one, or choose a file instead.", NotReadableError: "Another program is using the camera. Close it, then press Start camera again." };
function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop()); stream = null;
  if (owner) { const o = owner; owner = null; o.video.srcObject = null; o.start.textContent = "Start camera"; o.off(); }
}
async function startCamera(tool) {
  const chosen = tool.list.value; stopCamera();
  if (!navigator.mediaDevices?.getUserMedia) { tool.say("This browser cannot open the camera here. Choose a file instead."); return false; }
  tool.say("Waiting for the camera. Allow it if the browser asks."); tool.start.disabled = true;
  try {
    const s = await navigator.mediaDevices.getUserMedia({ audio: false, video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 }, ...(chosen ? { deviceId: { exact: chosen } } : { facingMode: tool.facing }) } });
    stopCamera(); stream = s; owner = tool; tool.video.srcObject = s; await tool.video.play();
    s.getVideoTracks()[0].addEventListener("ended", () => { if (stream === s) { stopCamera(); tool.say("The camera was disconnected."); } });
    const all = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput" && d.deviceId), now = s.getVideoTracks()[0].getSettings();
    tool.list.replaceChildren(...all.map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === now.deviceId))); tool.list.hidden = all.length < 2;
    tool.video.classList.toggle("mirror", tool.facing === "user" && now.facingMode !== "environment"); tool.marks.className = `marks-layer ${tool.video.classList.contains("mirror") ? "mirror" : ""}`;
    tool.start.textContent = "Stop camera"; tool.say(""); return true;
  } catch (e) { tool.say(WHY[e.name] || `The camera did not start (${e.name}).`); return false; }
  finally { tool.start.disabled = false; }
}
addEventListener("pagehide", stopCamera);
function draw(marks, w, h, paint) { marks.width = w; marks.height = h; const c = marks.getContext("2d"); c.lineWidth = Math.max(2, w / 200); c.lineJoin = "round"; paint(c); }
function put(canvas, size, colour) { const c = canvas.getContext("2d"), d = c.createImageData(size, size); for (let i = 0; i < size * size; i++) { const [r, g, b] = colour(i); d.data.set([r, g, b, 255], 4 * i); } c.putImageData(d, 0, 0); }

/* ---------- face ---------- */
const face = { video: $("face-video"), start: $("face-start"), list: $("face-camera"), marks: $("face-marks"), facing: "user", say: (t) => { $("face-status").textContent = t; }, off: () => { face.marks.width = 1; last = []; } };
let last = [], worker = null, calls = new Map(), next = 0;
$("face-bars").innerHTML = NAMES.map((n) => `<li><span>${n}</span><i><b></b></i><span>–</span></li>`).join("");
const bars = [...$("face-bars").children];
function model() {
  worker ??= new Promise((ok, bad) => {
    const w = new Worker(new URL("./face-worker.js", import.meta.url), { type: "module" });
    w.onmessage = ({ data }) => { if (data.ready) ok(w); else if (data.failed) bad(new Error(data.failed)); else { const c = calls.get(data.id); calls.delete(data.id); data.error ? c.bad(new Error(data.error)) : c.ok(data.result); } };
    w.onerror = (e) => { bad(new Error(e.message || "worker")); for (const c of calls.values()) c.bad(new Error("worker")); calls.clear(); };
  });
  worker.catch(() => { worker = null; });
  return worker;
}
async function ask(img, minFace) {
  const w = await model(), id = next++;
  return new Promise((ok, bad) => { calls.set(id, { ok, bad }); w.postMessage({ id, img: { data: img.data, width: img.width, height: img.height }, minFace }, [img.data.buffer]); });
}
const LOADING = "Loading the model, about 40 MB the first time.", BROKEN = "The model could not be loaded. Check the connection, then try again.";
function showFace(r, prob) {
  const k = prob.indexOf(Math.max(...prob)), heat = heatMap(r.heat, k), n = 112 * 112;
  $("face-answer").textContent = NAMES[k];
  bars.forEach((li, i) => { li.classList.toggle("first", i === k); li.querySelector("b").style.width = `${100 * prob[i]}%`; li.lastElementChild.textContent = `${Math.round(100 * prob[i])}%`; });
  put($("face-seen"), 112, (i) => [0, 1, 2].map((c) => 255 * r.face[i + c * n]));
  put($("face-heat"), 112, (i) => { const h = heat[i], warm = [255 * Math.min(1, 2 * h), 255 * h * h, 130 * h * (1 - h)]; return warm.map((v, c) => 255 * r.face[i + c * n] * (1 - 0.6 * h) + v * 0.6 * h); });
}
const box = (r) => (c) => { const [x1, y1, x2, y2] = r.box; c.strokeStyle = c.fillStyle = "#7FE0F5"; c.strokeRect(x1, y1, x2 - x1, y2 - y1); for (const [x, y] of r.eyes) { c.beginPath(); c.arc(x, y, c.lineWidth * 1.4, 0, 7); c.fill(); } };
face.start.onclick = async () => {
  if (owner === face) { stopCamera(); face.say("Camera stopped."); return; }
  if (!await startCamera(face)) return;
  const mine = stream; $("face-photo").hidden = true; face.video.hidden = false; $("face-hint").hidden = true; last = []; face.say(LOADING);
  try { await model(); } catch { if (stream === mine) { stopCamera(); face.say(BROKEN); } return; }
  let shown = "";
  while (stream === mine) {
    const w = face.video.videoWidth, h = face.video.videoHeight; if (!w || document.hidden) { await wait(200); continue; }
    const img = grab(face.video, w, h, (a, b) => 640 / Math.max(a, b)), size = [img.width, img.height]; let r;
    try { r = await ask(img, 60); } catch { stopCamera(); face.say("The model stopped working. Reload the page, then try again."); return; }
    if (stream !== mine) return;
    const text = r ? "Try a smile, a frown or an open mouth." : "No face found. Come closer, face the camera and add light.";
    if (r) { last.push(r.prob); last = last.slice(-5); showFace(r, NAMES.map((_, i) => last.reduce((s, p) => s + p[i], 0) / last.length)); draw(face.marks, ...size, box(r)); } else { last = []; face.marks.width = 1; }
    if (text !== shown) face.say(shown = text);
    await wait(60);
  }
};
$("face-file").onchange = async ({ target }) => {
  const file = target.files[0]; target.value = ""; if (!file) return;
  stopCamera(); face.say(LOADING);
  try {
    const pic = await createImageBitmap(file).catch(() => null); if (!pic) { face.say("This file is not a picture the browser can open. Choose a JPG or PNG."); return; }
    const img = grab(pic, pic.width, pic.height, (a, b) => 800 / Math.max(a, b)), c = $("face-photo"), size = [img.width, img.height];
    [c.width, c.height] = size; c.getContext("2d").putImageData(img, 0, 0); c.hidden = false; face.video.hidden = true; $("face-hint").hidden = true; face.marks.width = 1; face.marks.className = "marks-layer";
    const r = await ask(img, 30);
    if (!r) { $("face-answer").textContent = "No face found"; face.say("Use a bright picture of one person facing the camera."); return; }
    showFace(r, r.prob); draw(face.marks, ...size, box(r)); face.say("Answer for this photo.");
  } catch { face.say(BROKEN); }
};
face.list.onchange = () => { stopCamera(); face.start.click(); };

/* ---------- hand ---------- */
const hand = { video: $("hand-video"), start: $("hand-start"), list: $("hand-camera"), marks: $("hand-marks"), facing: "environment", say: (t) => { $("hand-status").textContent = t; }, off: () => { run++; $("hand-measure").hidden = true; $("hand-progress").hidden = true; hand.marks.width = 1; } };
let run = 0; // grows whenever the current measurement or preview becomes outdated
const infrared = () => document.querySelector("[name=kind]:checked").value === "infrared";
function plane(img, weights) { const n = img.width * img.height, out = new Float32Array(n), d = img.data, [r, g, b] = weights; for (let i = 0, p = 0; i < n; i++, p += 4) out[i] = Math.round(r * d[p] + g * d[p + 1] + b * d[p + 2]); return { data: out, w: img.width, h: img.height }; }
const GREY = [0.299, 0.587, 0.114], GREEN = [0, 1, 0], RED = [1, 0, 0]; // visible light: blood shows best in green, veins in red
const handFrame = () => grab(hand.video, hand.video.videoWidth, hand.video.videoHeight, (a, b) => 240 / Math.min(a, b));
const outline = (points, w, h) => draw(hand.marks, w, h, (c) => { c.strokeStyle = "#FF9DB8"; c.beginPath(); points.forEach(([x, y]) => c.lineTo(x, y)); c.closePath(); c.stroke(); });
function showVeins(img, ir) {
  const p = plane(img, ir ? GREY : RED), m = ir ? roiTransform(handMask(p)) : boxTransform(p.w, p.h), roi = region(p, m), e = enhance(roi).data, v = veinMap(roi).data;
  put($("hand-region"), SIZE, (i) => [e[i], e[i], e[i]]); put($("hand-veins"), SIZE, (i) => { const x = v[i]; return [11 + 244 * x, 59 + 98 * x, 70 + 114 * x]; });
  outline(corners(m), p.w, p.h);
}
async function preview() {
  const mine = ++run;
  while (run === mine && owner === hand) {
    if (hand.video.videoWidth && !document.hidden) { try { showVeins(handFrame(), infrared()); hand.say(""); } catch (e) { hand.marks.width = 1; hand.say(e.message); } }
    await wait(250);
  }
}
hand.start.onclick = async () => {
  if (owner === hand) { stopCamera(); hand.say("Camera stopped."); return; }
  hand.video.removeAttribute("src");
  if (!await startCamera(hand)) return;
  $("hand-hint").hidden = true; $("hand-measure").hidden = false; $("hand-measure").disabled = false; preview();
};
const nextFrame = (v) => new Promise((ok) => { if (v.requestVideoFrameCallback) v.requestVideoFrameCallback((now, m) => ok(m.mediaTime || now / 1000)); else requestAnimationFrame((t) => ok(t / 1000)); });

/** Read frames until `seconds` have passed, `ended()` says so, or something newer started. */
async function collect(mine, seconds, ended) {
  const ir = infrared(), times = [], rows = []; let reader = null, first = null;
  $("hand-progress").hidden = false; $("hand-answer").textContent = "Measuring"; $("hand-wave").setAttribute("hidden", ""); $("hand-note").textContent = "Keep the hand still until the bar is full.";
  while (run === mine) {
    const t = await Promise.race([nextFrame(hand.video), wait(1500).then(() => null)]);
    if (run !== mine) return;
    if (t === null) { if (ended()) break; if (document.hidden) throw new Error("The measurement stopped because the page was hidden. Start again and keep it open."); if (!times.length) continue; throw new Error("The camera stopped sending pictures. Start again."); }
    if (times.length && t <= times.at(-1)) { if (ended()) break; continue; }
    const img = handFrame(), p = plane(img, ir ? GREY : GREEN);
    if (!reader) { showVeins(img, ir); reader = new HandReader(p, ir); first = t; }
    rows.push(reader.read(p)); times.push(t);
    if (rows.length % 5 === 0) { outline(reader.outline, p.w, p.h); $("hand-progress").value = (t - first) / seconds; }
    if (t - first >= seconds || ended()) break;
  }
  if (run === mine) showPulse(times, rows, ir);
}
function showPulse(times, rows, ir) {
  const span = times.at(-1) - times[0], cannot = (t) => { $("hand-answer").textContent = "No reliable pulse"; $("hand-note").textContent = t; };
  if (!(span >= 10)) return cannot("The recording must be at least 10 seconds long.");
  const { hz, rows: tiles, worst } = even(times, rows);
  if (hz < 12) return cannot(`Only ${hz} pictures per second arrived. Close other programs or use more light, then measure again.`);
  const { wave, ...signal } = pulseWave(tiles, hz), quality = ir ? signal.quality : signal.clear, limit = ir ? MIN_QUALITY : MIN_CLEAR, peaks = beats(wave, hz), rate = heartRate(wave, hz), good = quality >= limit && rate !== null;
  drawWave(wave, good ? crests(wave, peaks, hz) : [], hz);
  if (!good) return cannot(`The pulse was too weak or the hand moved (signal quality ${quality.toFixed(2)}, needed ${limit.toFixed(2)}). The wave above is not a pulse you can trust. Use more light, rest the hand and measure again.`);
  $("hand-answer").textContent = `${Math.round(rate)} beats per minute`;
  $("hand-note").textContent = `Measured from ${Math.round(span)} seconds at ${hz} pictures per second. Signal quality ${quality.toFixed(2)} of 1.${worst > 0.5 ? " Some pictures were missing, so measure again to be sure." : ""} To check it, count your pulse at the wrist for 30 seconds and double the number.`;
}
function drawWave(wave, dots, hz) {
  const n = wave.length, from = Math.max(0, n - Math.round(15 * hz)), part = wave.slice(from), top = Math.max(...part.map(Math.abs)) || 1, X = (i) => (62 + ((i - from) / (n - 1 - from)) * 515).toFixed(1), Y = (v) => (92 - (v / top) * 78).toFixed(1), t0 = from / hz, len = (n - 1 - from) / hz, tick = [];
  for (let t = Math.ceil(t0 / 5) * 5; t <= t0 + len + 0.01; t += 5) tick.push(`<text x="${X(t * hz)}" y="194" text-anchor="middle">${t} s</text>`);
  $("hand-wave").innerHTML = `<line x1="62" x2="577" y1="92" y2="92"/><text x="56" y="${Number(Y(top)) + 5}" text-anchor="end">+${(100 * top).toFixed(2)}%</text><text x="56" y="${Number(Y(-top)) + 5}" text-anchor="end">−${(100 * top).toFixed(2)}%</text><path d="M${part.map((v, i) => `${X(i + from)} ${Y(v)}`).join("L")}"/>${dots.filter((p) => p >= from).map((p) => `<circle cx="${X(p)}" cy="${Y(wave[p])}" r="4.5"/>`).join("")}${tick.join("")}`;
  $("hand-wave").setAttribute("aria-label", `Pulse wave of the last ${Math.round(len)} seconds with ${dots.filter((p) => p >= from).length} beats marked`); $("hand-wave").removeAttribute("hidden");
}
function finish() { $("hand-progress").hidden = true; $("hand-measure").disabled = false; }
$("hand-measure").onclick = async () => {
  const mine = ++run; $("hand-measure").disabled = true; hand.say("");
  try { await collect(mine, 30, () => owner !== hand); } catch (e) { if (run === mine) { $("hand-answer").textContent = "No measurement"; $("hand-note").textContent = e.message; } }
  finish(); if (run === mine && owner === hand) preview();
};
$("hand-file").onchange = async ({ target }) => {
  const file = target.files[0]; target.value = ""; if (!file) return;
  stopCamera(); const mine = ++run, v = hand.video, url = URL.createObjectURL(file); v.srcObject = null; v.classList.remove("mirror"); hand.marks.className = "marks-layer"; $("hand-hint").hidden = true;
  try {
    v.src = url; await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error("This video cannot be opened by the browser. Use an MP4 or WebM file.")); });
    hand.say("Reading the video at normal speed."); const length = Math.min(60, Number.isFinite(v.duration) ? v.duration : 60), job = collect(mine, length, () => v.ended); await v.play(); await job; hand.say("");
  } catch (e) { if (run === mine) { hand.say(e.message); $("hand-answer").textContent = "No measurement"; } }
  finally { v.pause(); URL.revokeObjectURL(url); finish(); }
};
hand.list.onchange = () => { stopCamera(); hand.start.click(); };
