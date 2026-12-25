// Runs the networks away from the page, so the camera picture stays smooth.
import * as ort from "./ort.min.mjs";
import { classify } from "./face.js";

ort.env.wasm.wasmPaths = { wasm: new URL("./ort.wasm", import.meta.url).href, mjs: new URL("./ort-wasm.mjs", import.meta.url).href };
ort.env.wasm.numThreads = 1;
const nets = {};
async function load() {
  const names = ["pnet", "rnet", "onet", "expression"], files = await Promise.all(names.map(async (n) => {
    const r = await fetch(new URL(`./${n}.onnx`, import.meta.url));
    if (!r.ok) throw new Error(`${n}: ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  }));
  for (const [i, n] of names.entries()) {
    const s = await ort.InferenceSession.create(files[i], { executionProviders: ["wasm"] });
    nets[n] = (data, shape) => s.run({ x: new ort.Tensor("float32", data, shape) });
  }
}
const ready = load();
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ failed: String(e) }));
onmessage = async ({ data: { id, img, minFace } }) => {
  try { await ready; postMessage({ id, result: await classify(img, nets, minFace) }); }
  catch (e) { postMessage({ id, error: String(e) }); }
};
