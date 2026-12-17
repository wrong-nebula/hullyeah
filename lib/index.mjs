import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { loadHullyeah, hullyeahWasmImports } from "./edge.mjs";

export { loadHullyeah, hullyeahWasmImports };

let _cached = null;

export async function getHullyeah() {
  if (!_cached) {
    const wasmPath = fileURLToPath(new URL("../wasm/hullyeah.wasm", import.meta.url));
    _cached = loadHullyeah(await readFile(wasmPath), {
      readFile(path) {
        return readFileSync(path);
      },
    });
  }
  return _cached;
}

export async function evalPipe(code, opts = {}) {
  const engine = await getHullyeah();
  const s = engine.createSession();
  try { return s.eval(code, opts); }
  finally { s.free(); }
}

export async function exportAsset(code, format = "glb", opts = {}) {
  const engine = await getHullyeah();
  const s = engine.createSession();
  try {
    const r = s.eval(code, { strict: opts.strict ?? true });
    if (!r.ok) throw new Error(r.text);
    return s.exportBytes(format, opts);
  } finally { s.free(); }
}
