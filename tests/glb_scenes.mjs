import assert from "node:assert/strict";

function chunks(bytes) {
  const glb = Buffer.from(bytes);
  const jsonEnd = 20 + glb.readUInt32LE(12);
  return { doc: JSON.parse(glb.toString("utf8", 20, jsonEnd)), binChunk: glb.subarray(jsonEnd) };
}

function withScenes(bytes) {
  const { doc, binChunk } = chunks(bytes);
  const [near, far] = doc.scenes[0].nodes;
  doc.scenes = [{ name: "LOD0", nodes: [near] }, { name: "LOD1", nodes: [far] }];
  doc.scene = 1;
  const data = Buffer.from(JSON.stringify(doc));
  const json = Buffer.alloc(Math.ceil(data.length / 4) * 4, 0x20);
  data.copy(json);
  const header = Buffer.from(bytes.subarray(0, 20));
  header.writeUInt32LE(20 + json.length + binChunk.length, 8);
  header.writeUInt32LE(json.length, 12);
  return Buffer.concat([header, json, binChunk]);
}

function imageFor(doc, bin, textureIndex) {
  const tex = doc.textures[textureIndex];
  assert.ok(doc.samplers[tex.sampler]);
  const view = doc.bufferViews[doc.images[tex.source].bufferView];
  const start = view.byteOffset ?? 0;
  assert.equal(view.buffer, 0);
  assert.ok(start + view.byteLength <= bin.length);
  assert.deepEqual([...bin.subarray(start, start + 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  return tex.source;
}

export function checkSceneBakes(engine, source) {
  const s = engine.createSession();
  try {
    const loaded = s.loadMesh("levels", "glb", withScenes(source));
    assert.ok(loaded.ok, loaded.text);
    const baked = s.eval("| uv_pack() | bake_maps(res=32, samples=4)");
    assert.ok(baked.ok, baked.text);
    for (const format of ["glb", "glb_q"]) {
      const { doc, binChunk } = chunks(s.exportBytes(format, { includeHulls: false }));
      assert.deepEqual(doc.scenes.map(scene => scene.name), ["LOD0", "LOD1"]);
      assert.equal(doc.scene, 1);
      const images = new Set();
      for (const scene of doc.scenes) {
        const [node] = scene.nodes;
        const [primitive] = doc.meshes[doc.nodes[node].mesh].primitives;
        const material = doc.materials[primitive.material];
        for (const map of [material.normalTexture, material.occlusionTexture]) {
          images.add(imageFor(doc, binChunk.subarray(8), map.index));
        }
      }
      assert.equal(images.size, 4, "each conditioned scene owns its normal and occlusion images");
    }
  } finally {
    s.free();
  }
}
