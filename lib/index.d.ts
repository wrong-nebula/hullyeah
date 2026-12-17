export interface EvalResult {
  ok: boolean;
  text: string;
}

export type ExportFormat = "glb" | "obj" | "stl" | "usda" | "usda_ue" | "tscn" | "mjcf" | "xml" | "urdf" | "svg" | "png" | "zebra_png" | "normal_png" | "ao_png" | "orm_png" | "albedo_png";
export type TxAction = "checkpoint" | "rollback" | "undo" | "reset";

export interface HullyeahSession {
  id: number;
  loadMesh(name: string, ext: "glb" | "obj" | "stl", bytes: Uint8Array): EvalResult;
  eval(code: string, opts?: { strict?: boolean }): EvalResult;
  inspect(): string;
  tx(action: TxAction, tag?: string): EvalResult;
  exportBytes(format: ExportFormat, opts?: { includeHulls?: boolean }): Uint8Array;
  free(): void;
}

export interface HullyeahEngine {
  spec(gbnf?: boolean): string;
  createSession(): HullyeahSession;
}

export function hullyeahWasmImports(
  readFile: ((path: string) => Uint8Array | Buffer | null) | null,
  getInstance: () => WebAssembly.Instance
): { env: Record<string, Function> };
export function loadHullyeah(
  wasmSource: WebAssembly.Module | ArrayBuffer | Uint8Array | Response,
  opts?: { readFile?: (path: string) => Uint8Array | Buffer | null }
): Promise<HullyeahEngine>;
export function getHullyeah(): Promise<HullyeahEngine>;
export function evalPipe(code: string, opts?: { strict?: boolean }): Promise<EvalResult>;
export function exportAsset(
  code: string,
  format?: ExportFormat,
  opts?: { strict?: boolean; includeHulls?: boolean }
): Promise<Uint8Array>;
