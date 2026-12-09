//! Copy-on-write session state for the presented mesh and its sibling GLB scenes.
use hullyeah_core::io::{
    detect_mesh_format, export_glb_with_options, parse_glb_scenes, parse_obj, parse_stl,
    write_glb_scenes, GlbSceneLayout,
};
use hullyeah_core::mesh::{AssetState, Mesh};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(super) struct SceneGroup {
    layout: Arc<GlbSceneLayout>,
    active_index: usize,
    // One slot per source scene. Empty scenes and the separately held active mesh have no slot value.
    siblings: Vec<Option<Arc<AssetState>>>,
}

#[derive(Clone, Debug)]
pub(super) struct Snapshot {
    pub asset: Arc<AssetState>,
    pub scenes: Option<Arc<SceneGroup>>,
}

impl Snapshot {
    pub fn single(mesh: Mesh) -> Self {
        Self {
            asset: Arc::new(AssetState {
                mesh,
                ..AssetState::new()
            }),
            scenes: None,
        }
    }

    pub fn load(name: &str, extension: &str, bytes: &[u8]) -> Result<Self, String> {
        let ext = extension.trim_start_matches('.').to_ascii_lowercase();
        let format = match ext.as_str() {
            "" | "auto" => detect_mesh_format(bytes).ok_or(
                "could not auto-detect mesh format from bytes (pass --in-fmt glb|obj|stl)",
            )?,
            other => other,
        };
        match format {
            "glb" => Self::glb(name, bytes),
            "stl" => Ok(Self::single(parse_stl(bytes, name)?)),
            "obj" => Ok(Self::single(parse_obj(
                std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in OBJ")?,
                name,
            )?)),
            other => Err(format!(
                "unsupported input mesh format '{other}' (use .glb, .obj, or .stl)"
            )),
        }
    }

    fn glb(name: &str, bytes: &[u8]) -> Result<Self, String> {
        let (layout, meshes) = parse_glb_scenes(bytes, name)?;
        let mut siblings: Vec<_> = meshes
            .into_iter()
            .map(|mesh| {
                if mesh.tris.is_empty() {
                    None
                } else {
                    Some(Self::single(mesh).asset)
                }
            })
            .collect();
        let active_index = layout
            .default_scene()
            .filter(|&i| siblings[i].is_some())
            .or_else(|| siblings.iter().position(Option::is_some))
            .ok_or("GLB contained no mesh triangles")?;
        let asset = siblings[active_index].take().unwrap();
        let scenes = if layout.is_plain_single() {
            None
        } else {
            Some(Arc::new(SceneGroup {
                layout: Arc::new(layout),
                active_index,
                siblings,
            }))
        };
        Ok(Self { asset, scenes })
    }

    pub fn has_siblings(&self) -> bool {
        self.scenes
            .as_ref()
            .is_some_and(|group| group.siblings.iter().any(Option::is_some))
    }

    pub fn visit_mut(
        &mut self,
        mut f: impl FnMut(&mut AssetState) -> Result<(), String>,
    ) -> Result<(), String> {
        let Some(scenes) = &mut self.scenes else {
            return f(Arc::make_mut(&mut self.asset));
        };
        let scenes = Arc::make_mut(scenes);
        f(Arc::make_mut(&mut self.asset))
            .map_err(|e| describe(&scenes.layout, scenes.active_index, e))?;
        for (index, sibling) in scenes.siblings.iter_mut().enumerate() {
            if let Some(asset) = sibling {
                f(Arc::make_mut(asset)).map_err(|e| describe(&scenes.layout, index, e))?;
            }
        }
        Ok(())
    }

    pub fn check_contracts(
        &mut self,
        active_stats: &super::MeshStats,
        asserts: &[String],
    ) -> Vec<String> {
        let mut errors = Vec::new();
        if asserts.is_empty() {
            return errors;
        }
        let mut check = |asset: &mut AssetState,
                         stats: &super::MeshStats,
                         scene: Option<(&GlbSceneLayout, usize)>| {
            for expr in asserts {
                if let Err(e) = super::check_assert(asset, stats, expr) {
                    errors.push(match scene {
                        Some((s, i)) => describe(s, i, e),
                        None => e,
                    });
                }
            }
        };
        let active = self
            .scenes
            .as_ref()
            .map(|s| (s.layout.as_ref(), s.active_index));
        check(Arc::make_mut(&mut self.asset), active_stats, active);
        if let Some(scenes) = &mut self.scenes {
            let scenes = Arc::make_mut(scenes);
            for (i, sibling) in scenes.siblings.iter_mut().enumerate() {
                if let Some(asset) = sibling {
                    let stats = asset.mesh.stats();
                    check(Arc::make_mut(asset), &stats, Some((&scenes.layout, i)));
                }
            }
        }
        errors
    }

    pub fn export_glb(&self, hulls: bool, quantize: bool) -> Result<Vec<u8>, String> {
        let Some(group) = &self.scenes else {
            return Ok(export_glb_with_options(&self.asset, hulls, quantize));
        };
        write_glb_scenes(&group.layout, hulls, quantize, |i| {
            if i == group.active_index {
                Some(&*self.asset)
            } else {
                group.siblings[i].as_deref()
            }
        })
    }
}

fn describe(layout: &GlbSceneLayout, index: usize, message: String) -> String {
    match layout.scene_name(index) {
        Some(name) => format!("scene {index} ({name}): {message}"),
        None => format!("scene {index}: {message}"),
    }
}
