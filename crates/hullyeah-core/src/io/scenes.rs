//! A static GLB may contain independently authored scenes, including LODs.
use super::{append_glb_scene, glb_chunks, json_escape_str, parse_scene_mesh, JVal};
use crate::mesh::{AssetState, Mesh};
use std::collections::BTreeMap;
use std::ops::Range;

#[derive(Default, Clone, Debug)]
struct Scene {
    name: Option<String>,
    extras: Option<JVal>,
}

impl Scene {
    fn read(value: &JVal) -> Result<Self, String> {
        if !matches!(value, JVal::Obj(_)) {
            return Err("invalid GLB scene".into());
        }
        Ok(Self {
            name: value.get("name").and_then(JVal::as_str).map(str::to_owned),
            extras: value.get("extras").cloned(),
        })
    }

    fn json(&self, nodes: Range<usize>) -> String {
        let mut fields = Vec::new();
        if let Some(name) = &self.name {
            fields.push(format!(r#""name":{}"#, json_escape_str(name)));
        }
        if let Some(extras) = &self.extras {
            fields.push(format!(r#""extras":{}"#, extras.json()));
        }
        if !nodes.is_empty() {
            let indices = nodes.map(|i| i.to_string()).collect::<Vec<_>>().join(",");
            fields.push(format!(r#""nodes":[{indices}]"#));
        }
        format!("{{{}}}", fields.join(","))
    }
}

#[derive(Clone, Debug)]
pub struct GlbSceneLayout {
    scenes: Vec<Scene>,
    default: Option<usize>,
    asset_extras: Option<JVal>,
}

impl GlbSceneLayout {
    pub fn default_scene(&self) -> Option<usize> {
        self.default
    }

    pub fn scene_name(&self, index: usize) -> Option<&str> {
        self.scenes.get(index)?.name.as_deref()
    }

    pub fn is_plain_single(&self) -> bool {
        matches!(
            &self.scenes[..],
            [Scene {
                name: None,
                extras: None
            }]
        ) && self.asset_extras.is_none()
            && self.default == Some(0)
    }
}

pub(super) fn default_scene(root: &JVal, count: usize) -> Result<Option<usize>, String> {
    root.get("scene")
        .map(|v| {
            v.as_usize()
                .filter(|&i| i < count)
                .ok_or_else(|| "invalid GLB default scene".to_owned())
        })
        .transpose()
}

/// Read static world-space meshes in source scene order, including empty scenes.
pub fn parse_glb_scenes(bytes: &[u8], name: &str) -> Result<(GlbSceneLayout, Vec<Mesh>), String> {
    let (root, bin) = glb_chunks(bytes)?;
    let asset_extras = root.get("asset").and_then(|v| v.get("extras")).cloned();
    let mut images = BTreeMap::new();
    let Some(table) = root.get("scenes") else {
        default_scene(&root, 0)?;
        let mesh = parse_scene_mesh(&root, bin, name.into(), None, &mut images)?;
        let layout = GlbSceneLayout {
            scenes: vec![Scene::default()],
            default: Some(0),
            asset_extras,
        };
        return Ok((layout, vec![mesh]));
    };
    let table = table.as_arr().ok_or("GLB scenes must be an array")?;
    let default = default_scene(&root, table.len())?;
    let mut scenes = Vec::with_capacity(table.len());
    let mut meshes = Vec::with_capacity(table.len());
    for (i, item) in table.iter().enumerate() {
        let scene = Scene::read(item)?;
        let label = scene.name.as_deref().unwrap_or(name);
        let mesh_name = if table.len() == 1 { name } else { label };
        let mesh = parse_scene_mesh(&root, bin, mesh_name.into(), Some(item), &mut images)
            .map_err(|e| format!("GLB scene {i} ({label}): {e}"))?;
        scenes.push(scene);
        meshes.push(mesh);
    }
    Ok((
        GlbSceneLayout {
            scenes,
            default,
            asset_extras,
        },
        meshes,
    ))
}

/// Global tables for both single- and multi-scene output. Each scene appends
/// directly to the same BIN chunk and allocates indices from these same tables.
#[derive(Default)]
pub(super) struct GlbOutput {
    pub bin: Vec<u8>,
    pub bvs: Vec<String>,
    pub accs: Vec<String>,
    pub meshes_json: Vec<String>,
    pub nodes_json: Vec<String>,
    pub materials_json: Vec<String>,
    pub images: Vec<String>,
}

impl GlbOutput {
    pub(super) fn finish(
        mut self,
        scenes: Vec<String>,
        default: Option<usize>,
        extras: Option<&JVal>,
        quantize: bool,
    ) -> Result<Vec<u8>, String> {
        let extras = extras.map_or_else(String::new, |e| format!(r#","extras":{}"#, e.json()));
        let mut fields = vec![format!(
            r#""asset":{{"version":"2.0","generator":"hullyeah"{extras}}}"#
        )];
        if let Some(i) = default {
            fields.push(format!(r#""scene":{i}"#));
        }
        fields.push(format!(r#""scenes":[{}]"#, scenes.join(",")));
        if quantize {
            fields.push(r#""extensionsUsed":["KHR_mesh_quantization"],"extensionsRequired":["KHR_mesh_quantization"]"#.into());
        }
        if !self.images.is_empty() {
            // Each embedded image has one texture and shares this sampler.
            let textures: Vec<_> = (0..self.images.len())
                .map(|i| format!(r#"{{"sampler":0,"source":{i}}}"#))
                .collect();
            fields.push(
                r#""samplers":[{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}]"#
                    .into(),
            );
            fields.push(format!(r#""textures":[{}]"#, textures.join(",")));
        }
        for (key, values) in [
            ("nodes", self.nodes_json),
            ("meshes", self.meshes_json),
            ("materials", self.materials_json),
            ("images", self.images),
            ("bufferViews", self.bvs),
            ("accessors", self.accs),
        ] {
            if !values.is_empty() {
                fields.push(format!(r#""{key}":[{}]"#, values.join(",")));
            }
        }
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        if !self.bin.is_empty() {
            fields.push(format!(
                r#""buffers":[{{"byteLength":{}}}]"#,
                self.bin.len()
            ));
        }
        pack_glb(format!("{{{}}}", fields.join(",")), &self.bin)
    }
}

pub(super) fn single_scene(output: GlbOutput, quantize: bool) -> Vec<u8> {
    let nodes = 0..output.nodes_json.len();
    output
        .finish(vec![Scene::default().json(nodes)], Some(0), None, quantize)
        .expect("GLB exceeds 4 GiB")
}

/// Write each conditioned mesh in its original scene slot. A missing mesh keeps
/// the scene empty. Materials, geometry, baked maps and hulls use one shared encoder.
pub fn write_glb_scenes<'a>(
    layout: &GlbSceneLayout,
    include_hulls: bool,
    quantize: bool,
    mut asset_at: impl FnMut(usize) -> Option<&'a AssetState>,
) -> Result<Vec<u8>, String> {
    let mut output = GlbOutput::default();
    let mut scenes = Vec::with_capacity(layout.scenes.len());
    for (i, scene) in layout.scenes.iter().enumerate() {
        let first_node = output.nodes_json.len();
        if let Some(asset) = asset_at(i).filter(|a| !a.mesh.tris.is_empty()) {
            output = append_glb_scene(asset, include_hulls, quantize, output);
        }
        scenes.push(scene.json(first_node..output.nodes_json.len()));
    }
    output.finish(
        scenes,
        layout.default,
        layout.asset_extras.as_ref(),
        quantize,
    )
}

fn pack_glb(json: String, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut json = json.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let len = 20u64
        + json.len() as u64
        + if bin.is_empty() {
            0
        } else {
            8 + bin.len() as u64
        };
    let len = u32::try_from(len).map_err(|_| "GLB exceeds 4 GiB")?;
    let mut glb = Vec::with_capacity(len as usize);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&len.to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json);
    if !bin.is_empty() {
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(bin);
    }
    Ok(glb)
}

impl JVal {
    fn json(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Bool(b) => b.to_string(),
            Self::Num(n) => n.to_string(),
            Self::ExactNum(n) => n.clone(),
            Self::Str(s) => json_escape_str(s),
            Self::Arr(a) => format!(
                "[{}]",
                a.iter().map(Self::json).collect::<Vec<_>>().join(",")
            ),
            Self::Obj(o) => {
                let fields = o
                    .iter()
                    .map(|(k, v)| format!("{}:{}", json_escape_str(k), v.json()));
                format!("{{{}}}", fields.collect::<Vec<_>>().join(","))
            }
        }
    }
}
