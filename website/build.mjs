// Checks every file against checksums.txt, draws the charts from src/results.json, zips the starter code.
import { createHash } from "node:crypto";
import { copyFileSync, cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { zipSync } from "fflate";

const wrong = [], starter = {};
for (const line of readFileSync("checksums.txt", "utf8").trim().split("\n")) {
  const [hash, file] = line.split("  ");
  const data = readFileSync(file);
  if (createHash("sha256").update(data).digest("hex") !== hash) wrong.push(file);
  if (file.startsWith("starter/")) starter[file.replace("starter/", "emotion-project/").replace("/gitignore", "/.gitignore")] = new Uint8Array(data);
}
if (wrong.length) { console.error("Checksum mismatch: " + wrong.join(", ")); process.exit(1); }

// Balanced accuracy, interval low, interval high (percent), from the starter code on synthetic data
const rows = ["One still frame", "Change over time", "Change over time, minus each person’s average"];
const sets = [
  ["A", [[9, 6, 13], [14, 10, 19], [14, 9, 20]], "No emotion. Nothing in this set (<code>veins_none</code>) depends on emotion, and every model scores near chance, as it should."],
  ["B", [[23, 17, 29], [21, 16, 26], [49, 39, 59]], "No emotion either. In this set (<code>veins_order</code>) everyone was recorded in the same emotion order while the hand slowly warmed up. The model learned the warming. <code>check_confounds.py</code> catches it."],
  ["C", [[14, 9, 19], [66, 59, 74], [76, 71, 81]], "Emotion, in the pulse. This set (<code>veins_pulse</code>) gives each emotion its own pulse rate. A still frame cannot show that, but change over time can."],
];
const html = sets.map(([name, scores, answer]) => `<div class="set"><h3>Set ${name}</h3>${scores.map(([v, lo, hi], i) =>
  `<div class="score"><p>${rows[i]}: <b>${v}%</b> <span>(${lo} to ${hi})</span></p><div class="plot" style="--v:${v};--lo:${lo};--hi:${hi}" aria-hidden="true"><i></i><em></em></div></div>`).join("")}
<div class="ends" aria-hidden="true"><span>0%</span><span>100%</span></div><details><summary>What is in set ${name}?</summary><p>${answer}</p></details></div>`).join("\n");

// Charts for the two project pages
const data = JSON.parse(readFileSync("src/results.json", "utf8")), { faces: f, veins: v } = data;
const row = (label, [x, lo, hi], cls = "") => `<li class="${cls}"><span>${label}</span><div class="plot" style="--v:${x}${lo ? `;--lo:${lo};--hi:${hi}` : ""}" aria-hidden="true">${lo ? "<i></i>" : ""}<em></em></div><span><b>${x.toFixed(1)}%</b>${lo ? ` (${lo.toFixed(1)} to ${hi.toFixed(1)})` : ""}</span></li>`;
const plot = (chance, cls, list) => `<ul class="rows ${cls}" style="--c:${chance}%">${list.join("")}</ul>`;
const grid = (corner, heads, body) => `<div class="scroll"><table class="grid"><thead><tr><th scope="col">${corner}</th>${heads.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${body.map(([h, cells]) =>
  `<tr><th scope="row">${h}</th>${cells.map((c) => `<td style="--s:${c}%"${c > 55 ? ' class="strong"' : ""}>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const names = Object.keys(f.recall);
const charts = {
  models: plot(16.7, "face", [row("ResNet-18 (delivered)", f.image, "main"), row("MobileNetV3", f.models.mobile), row("EfficientNet-B0", f.models.efficient), row("Small network", f.models.small),
    row("ResNet-18 without pretraining", f.models.scratch), row("Classical method (HOG)", f.models.hog), row("One person, silent clip", f.human, "other")]),
  recall: `<p class="key"><span class="dot"></span> Model <span class="dot other"></span> One person</p><ul class="rows face two">${names.map((n) => { const [m, p] = f.recall[n];
    return `<li><span>${n}</span><div class="plot" style="--v:${m};--p:${p}" aria-hidden="true"><em class="p"></em><em></em></div><span>model <b>${m.toFixed(1)}%</b>, person <b>${p.toFixed(1)}%</b></span></li>`; }).join("")}</ul>`,
  confusion: `<div class="face">${grid("Shown / named", names, names.map((n, i) => [n, f.confusion[i]]))}</div>`,
  split: plot(16.7, "face", [row("New actors in the test (right)", f.image, "main"), row("Same actors in both (wrong)", f.leaky, "other")]),
  leak: plot(14.3, "vein", [row("Pictures split at random (wrong)", [v.random], "other"), row("People split (right)", [v.person], "main")]),
  pulse: plot(25, "vein", [row("New people", v.main, "main"), row("New people and a new film", v.unseen), row("Neural network on the pulse wave", v.cnn), row("Control: order instead of film type", v.order, "other")]),
  camera: `<div class="vein">${grid("Pulse strength", ["none", "0.02%", "0.05%", "0.1%", "0.2%", "0.5%"], Object.entries(v.camera))}</div>`,
  power: plot(14.3, "vein", Object.entries(v.power).map(([n, x]) => row(`${n} people`, [x]))),
};
const fill = (text) => text.replace(/\{\{([\w.]+)\}\}|\[\[(\w+)\]\]/g, (_, path, chart) => {
  const out = chart ? charts[chart] : path.split(".").reduce((o, k) => o?.[k], data);
  if (out === undefined) throw new Error("No value for " + (path || chart));
  return Number.isInteger(out) && !chart && path !== "veins.luck" ? out.toFixed(1) : out;
});

rmSync("public", { recursive: true, force: true });
mkdirSync("public");
const page = readFileSync("src/index.html", "utf8"), slot = '<div class="sets" id="sets"></div>';
if (!page.includes(slot)) throw new Error("No place for the results in index.html");
writeFileSync("public/index.html", fill(page.replace(slot, `<div class="sets">${html}</div>`)));
for (const name of ["faces", "veins"]) {
  const [, title, about, body] = readFileSync(`src/${name}.html`, "utf8").match(/^<!-- title: (.*) -->\n<!-- description: (.*) -->\n([\s\S]*)$/);
  const head = page.slice(0, page.indexOf("<body>")).replace(/<title>.*<\/title>/, `<title>${title}</title>`).replace(/(name="description" content=")[^"]*/, `$1${about}`);
  writeFileSync(`public/${name}.html`, `${head}<body>\n${fill(body)}</body>\n</html>\n`);
}
for (const f of ["styles.css", "script.js", "favicon.svg"]) copyFileSync(`src/${f}`, `public/${f}`);
copyFileSync("node_modules/@fontsource-variable/mona-sans/files/mona-sans-latin-wdth-normal.woff2", "public/mona-sans.woff2");

// The camera tool used to be a page of its own: old links lead to its place on the main page
writeFileSync("public/try.html", `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Try both projects with your camera</title><link rel="canonical" href="./"><meta http-equiv="refresh" content="1; url=./#try-face">
<script>location.replace("./#" + (location.hash === "#hand" ? "try-hand" : "try-face"));</script></head>
<body><p><a href="./#try-face">Try both projects with your camera</a></p></body></html>
`);

// Camera tool: the program, the runtime for the networks, and the networks themselves
cpSync("src/live", "public/live", { recursive: true });
const ort = "node_modules/onnxruntime-web/dist/";
copyFileSync(ort + "ort.wasm.min.mjs", "public/live/ort.min.mjs");
copyFileSync(ort + "ort-wasm-simd-threaded.mjs", "public/live/ort-wasm.mjs");
copyFileSync(ort + "ort-wasm-simd-threaded.wasm", "public/live/ort.wasm");
const store = "https://raw.githubusercontent.com/Amrofekry/emotional-expression-projects/main/website/models/";
for (const line of readFileSync("models/checksums.txt", "utf8").trim().split("\n")) {
  const [hash, file] = line.split("  ");
  let data;
  if (existsSync("models/" + file)) data = readFileSync("models/" + file);
  else { const r = await fetch(store + file); if (!r.ok) throw new Error(`${file}: GitHub answered ${r.status}`); data = Buffer.from(await r.arrayBuffer()); }
  if (createHash("sha256").update(data).digest("hex") !== hash) throw new Error("Wrong content: " + file);
  writeFileSync("public/live/" + file, data);
}
writeFileSync("public/emotion-project.zip", zipSync(starter, { level: 9, mtime: "2026-12-25T00:00:00Z" }));
console.log(`Built the site with ${Object.keys(starter).length} starter files`);
