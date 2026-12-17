// Zero-dependency edge/browser/Node ESM wrapper for `wasm/hullyeah.wasm` (zero `node:*` imports).
// wasm/hullyeah.wasm requires env.hullyeah_host_fs_read / hullyeah_host_fs_free at instantiate
// time (in-pipe load()). loadHullyeah always provides stubs; pass { readFile } to actually read.
// Optional `{ readFile }` host lets in-pipe load("path") read bytes the same way loadMesh does.

const enc = new TextEncoder();
const dec = new TextDecoder();

/** Import object required to instantiate wasm/hullyeah.wasm. Stubs return rc=1 unless readFile is set. */
export function hullyeahWasmImports(readFile, getInstance) {
  return {
    env: {
      hullyeah_host_fs_read(pathPtr, pathLen, outPtrPtr, outLenPtr) {
        if (typeof readFile !== "function") return 1;
        const instance = getInstance();
        const mem = () => new Uint8Array(instance.exports.memory.buffer);
        const path = dec.decode(mem().subarray(pathPtr >>> 0, (pathPtr >>> 0) + (pathLen >>> 0)));
        let bytes;
        try {
          bytes = readFile(path);
        } catch (err) {
          if (typeof console !== "undefined" && console.error) {
            console.error(`hullyeah_host_fs_read(${JSON.stringify(path)}): ${err && err.message ? err.message : err}`);
          }
          return 1;
        }
        if (bytes == null) return 1;
        const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
        const dest = instance.exports.hullyeah_alloc(u8.length) >>> 0;
        mem().set(u8, dest);
        const view = new DataView(instance.exports.memory.buffer);
        view.setUint32(outPtrPtr >>> 0, dest, true);
        view.setUint32(outLenPtr >>> 0, u8.length, true);
        return 0;
      },
      hullyeah_host_fs_free(ptr, len) {
        getInstance().exports.hullyeah_dealloc(ptr >>> 0, len >>> 0);
      },
    },
  };
}

export async function loadHullyeah(wasmSource, opts = {}) {
  const readFile = typeof opts.readFile === "function" ? opts.readFile : null;
  let instance;
  const imports = hullyeahWasmImports(readFile, () => instance);

  if (wasmSource instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(wasmSource, imports);
  } else if (wasmSource instanceof ArrayBuffer || ArrayBuffer.isView(wasmSource)) {
    instance = (await WebAssembly.instantiate(wasmSource, imports)).instance;
  } else if (typeof Response !== "undefined" && wasmSource instanceof Response) {
    instance = (await WebAssembly.instantiate(await wasmSource.arrayBuffer(), imports)).instance;
  } else {
    throw new Error("loadHullyeah expects a WebAssembly.Module, ArrayBuffer, Uint8Array, or Response");
  }

  const ex = instance.exports;

  function mem() {
    return new Uint8Array(instance.exports.memory.buffer);
  }

  function withBytes(bytes, fn) {
    const ptr = ex.hullyeah_alloc(bytes.length);
    mem().set(bytes, ptr);
    try { return fn(ptr, bytes.length); }
    finally { ex.hullyeah_dealloc(ptr, bytes.length); }
  }
  function withStr(str, fn) { return withBytes(enc.encode(str), fn); }
  function readRes() {
    const ptr = ex.hullyeah_result_ptr();
    const len = ex.hullyeah_result_len();
    const isErr = ex.hullyeah_result_is_err() !== 0;
    return { bytes: mem().slice(ptr, ptr + len), isErr };
  }

  return {
    spec(gbnf = false) {
      ex.hullyeah_spec(gbnf ? 1 : 0);
      return dec.decode(readRes().bytes);
    },
    createSession() {
      const id = ex.hullyeah_session_new();
      return {
        id,
        loadMesh(name, ext, bytes) {
          const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
          withStr(name, (np, nl) =>
            withStr(ext, (ep, el) =>
              withBytes(u8, (dp, dl) => ex.hullyeah_session_load(id, np, nl, ep, el, dp, dl))
            )
          );
          const { bytes: out, isErr } = readRes();
          return { ok: !isErr, text: dec.decode(out) };
        },
        eval(code, { strict = true } = {}) {
          withStr(code, (p, n) => ex.hullyeah_session_eval(id, p, n, strict ? 1 : 0));
          const { bytes, isErr } = readRes();
          return { ok: !isErr, text: dec.decode(bytes) };
        },
        inspect() {
          ex.hullyeah_session_inspect(id);
          return dec.decode(readRes().bytes);
        },
        tx(action, tag = "default") {
          withStr(String(action), (ap, al) =>
            withStr(String(tag ?? "default"), (tp, tl) => ex.hullyeah_session_tx(id, ap, al, tp, tl))
          );
          const { bytes, isErr } = readRes();
          return { ok: !isErr, text: dec.decode(bytes) };
        },
        exportBytes(format, { includeHulls = true } = {}) {
          withStr(format, (p, n) => ex.hullyeah_session_export(id, p, n, includeHulls ? 1 : 0));
          const { bytes, isErr } = readRes();
          if (isErr) throw new Error(dec.decode(bytes));
          return bytes;
        },
        free() { ex.hullyeah_session_free(id); },
      };
    },
  };
}
