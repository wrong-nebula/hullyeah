use hullyeah_core::io::{parse_glb, parse_glb_scenes};
use hullyeah_lang::Session;

// Both scenes reference mesh zero. The near scene instances it through a translated
// parent and adds another material. All other nodes must stay out of the far scene.
fn fixture(default: Option<usize>) -> Vec<u8> {
    fixture_with_scenes(
        default,
        r#"[{"name":"近景\ud83e\udd85","nodes":[2,1],"extras":{"tags":["近",3]}},
                  {"name":"far","nodes":[0]}, {"name":"empty"}]"#,
    )
}

fn fixture_with_scenes(default: Option<usize>, scenes: &str) -> Vec<u8> {
    let json = r#"{
        "asset":{"version":"2.0","extras":{"forma_yup":true,"serial":9007199254740993}},
        DEFAULT
        "scenes":SCENES,
        "nodes":[{"name":"shared","mesh":0},{"name":"other","mesh":1,"translation":[3,0,0]},
                 {"children":[0],"translation":[1,0,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]},
                  {"primitives":[{"attributes":{"POSITION":0},"material":1}]}],
        "materials":[{"name":"amber","pbrMetallicRoughness":{"baseColorFactor":[1,0.5,0,1]}},
                     {"name":"jade","pbrMetallicRoughness":{"baseColorFactor":[0,0.5,0,1]}}],
        "buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]
    }"#;
    let json = json.replace(
        "DEFAULT",
        &default.map_or(String::new(), |i| format!(r#""scene":{i},"#)),
    );
    pack_fixture(json.replace("SCENES", scenes))
}

fn pack_fixture(json: String) -> Vec<u8> {
    let mut json = json.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let positions = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bin: Vec<_> = positions.into_iter().flat_map(f32::to_le_bytes).collect();
    let total = (28 + json.len() + bin.len()) as u32;
    let mut result = b"glTF".to_vec();
    result.extend(2u32.to_le_bytes());
    result.extend(total.to_le_bytes());
    result.extend((json.len() as u32).to_le_bytes());
    result.extend(b"JSON");
    result.extend(json);
    result.extend((bin.len() as u32).to_le_bytes());
    result.extend(b"BIN\0");
    result.extend(bin);
    result
}

fn load(default: Option<usize>) -> Session {
    let mut session = Session::new();
    session
        .load_bytes("example", "glb", &fixture(default))
        .unwrap();
    session
}

fn json(bytes: &[u8]) -> &str {
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    std::str::from_utf8(&bytes[20..20 + len]).unwrap()
}

fn verify_meshes(bytes: &[u8], shift: f64, factor: f64) {
    let (layout, levels) = parse_glb_scenes(bytes, "output").unwrap();
    assert_eq!(layout.scene_name(0), Some("近景🦅"));
    assert_eq!(layout.scene_name(1), Some("far"));
    assert_eq!(layout.scene_name(2), Some("empty"));
    assert_eq!(
        levels.iter().map(|m| m.tris.len()).collect::<Vec<_>>(),
        [2, 1, 0]
    );
    let expected = [[1.0, 4.0], [0.0, 1.0]];
    for (mesh, [lo, hi]) in levels.iter().zip(expected) {
        let bbox = mesh.stats().bbox;
        assert!((bbox.min.x - (lo + shift) * factor).abs() < 1e-4);
        assert!((bbox.max.x - (hi + shift) * factor).abs() < 1e-4);
    }
    let mats = |i: usize| {
        let mesh = &levels[i];
        mesh.tri_mat
            .iter()
            .map(|&slot| mesh.materials[slot as usize].name.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(mats(0), ["amber", "jade"]);
    assert_eq!(mats(1), ["amber"]);
}

#[test]
fn edit_preserves_scene_roots_materials_extras_and_nonzero_default() {
    let mut s = load(Some(1));
    assert_eq!(s.asset.mesh.tris.len(), 1);
    assert!(s.eval("| move(x=2)", true).ok);
    s.scale_uniform(0.5);
    for quantized in [false, true] {
        let bytes = s.export_glb(false, quantized).unwrap();
        verify_meshes(&bytes, 2.0, 0.5);
        let doc = json(&bytes);
        assert!(doc.contains(r#""scene":1"#));
        assert!(doc.contains(r#""serial":9007199254740993"#));
        assert!(doc.contains(r#""forma_yup":true"#));
        assert!(doc.contains(r#""tags":["近",3]"#));
        assert_eq!(doc.contains("KHR_mesh_quantization"), quantized);
        assert_eq!(parse_glb(&bytes, "default").unwrap().tris.len(), 1);
    }
}

#[test]
fn missing_and_empty_defaults_remain_distinct() {
    for default in [None, Some(2)] {
        let s = load(default);
        assert_eq!(s.asset.mesh.tris.len(), 2);
        let bytes = s.export_glb(false, false).unwrap();
        let (layout, _) = parse_glb_scenes(&bytes, "export").unwrap();
        assert_eq!(layout.default_scene(), default);
        verify_meshes(&bytes, 0.0, 1.0);
        assert_eq!(json(&bytes).contains(r#""scene":"#), default.is_some());
    }
}

#[test]
fn contract_failure_in_a_sibling_rolls_back_the_whole_document() {
    let mut s = load(Some(1));
    let before = s.export_glb(false, false).unwrap();
    let result = s.eval("| move(x=2) | assert(tris <= 1)", true);
    assert!(result.contract_failed);
    assert!(result
        .errors
        .iter()
        .any(|msg| msg.contains("scene 0 (近景🦅)")));
    assert_eq!(s.export_glb(false, false).unwrap(), before);
    let result = s.eval("| move(x=2) | assert(tris <= 1)", false);
    assert!(result.contract_failed);
    verify_meshes(&s.export_glb(false, false).unwrap(), 2.0, 1.0);
}

#[test]
fn reload_reset_undo_and_checkpoint_restore_all_scenes() {
    let mut s = load(Some(1));
    let original = s.export_glb(false, false).unwrap();
    s.checkpoint("before");
    assert!(s.eval("| move(x=2)", true).ok);
    let moved = s.export_glb(false, false).unwrap();
    s.load_bytes("item", "obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        .unwrap();
    assert!(!json(&s.export_glb(false, false).unwrap()).contains("forma_yup"));
    s.undo().unwrap();
    assert_eq!(s.export_glb(false, false).unwrap(), moved);
    s.reset();
    s.undo().unwrap();
    assert_eq!(s.export_glb(false, false).unwrap(), moved);
    s.rollback("before").unwrap();
    assert_eq!(s.export_glb(false, false).unwrap(), original);
}

#[test]
fn invalid_default_does_not_replace_session() {
    let mut s = load(Some(1));
    let previous = s.export_glb(false, false).unwrap();
    assert!(s.load_bytes("broken", "glb", &fixture(Some(3))).is_err());
    assert_eq!(s.export_glb(false, false).unwrap(), previous);
}

#[test]
fn named_single_scene_preserves_the_callers_mesh_name() {
    let bytes = fixture_with_scenes(None, r#"[{"name":"authored scene","nodes":[0]}]"#);
    let mut session = Session::new();
    session.load_bytes("callers_alias", "glb", &bytes).unwrap();
    assert_eq!(session.asset.mesh.name, "callers_alias");
    let bytes = session.export_glb(false, false).unwrap();
    let (layout, _) = parse_glb_scenes(&bytes, "other_alias").unwrap();
    assert_eq!(layout.scene_name(0), Some("authored scene"));
    assert_eq!(layout.default_scene(), None);
}

#[test]
fn operation_error_does_not_commit_a_partial_scene_edit_in_lenient_mode() {
    let mut s = load(Some(1));
    let before = s.export_glb(false, false).unwrap();
    let failed = s.eval("| move(x=2) | unknown_operation()", false);
    assert!(!failed.ok);
    assert_eq!(s.export_glb(false, false).unwrap(), before);
}
