use hullyeah_core::bake::bake_pbr_maps;
use hullyeah_core::hull::compute_convex_hull;
use hullyeah_core::io::{export_glb, export_glb_with_options, parse_glb};
use hullyeah_core::math::{Vec2, Vec3};
use hullyeah_core::mesh::{generate_scan_fixture, AssetState, HullReport, Mesh, PbrMaterial};
use hullyeah_core::repair::{decimate_qem, weld};
use std::sync::Arc;

fn quad(seam: bool) -> Mesh {
    let mut mesh = Mesh::new("paint");
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::new(1., 0., 0.),
        Vec3::new(1., 1., 0.),
        Vec3::new(0., 1., 0.),
    ];
    mesh.tris = vec![[0, 1, 2], [0, 2, 3]];
    mesh.colors = vec![
        [0.125, 0.25, 0.375, 0.5],
        [1., 0., 0., 1.],
        [0., 1., 0., 1.],
        [0., 0., 1., 1.],
    ];
    if seam {
        mesh.uvs = vec![
            [Vec2::ZERO, Vec2::new(1., 0.), Vec2::new(1., 1.)],
            [Vec2::new(0.25, 0.), Vec2::new(1., 1.), Vec2::new(0., 1.)],
        ];
    }
    mesh
}

#[test]
fn colors_follow_vertices_across_uv_seams_and_quantization() {
    for seam in [false, true] {
        let asset = AssetState {
            mesh: quad(seam),
            ..Default::default()
        };
        for quantize in [false, true] {
            let out = export_glb_with_options(&asset, false, quantize);
            let mesh = parse_glb(&out, "paint").unwrap();
            assert_eq!(mesh.tri_mat.len(), 2);
            assert_eq!(mesh.materials[0].base_color, [1.; 4]);
            assert_eq!(mesh.colors.len(), if seam { 5 } else { 4 });
            for (original, imported) in asset.mesh.tris.iter().zip(&mesh.tris) {
                for (&src, &dst) in original.iter().zip(imported) {
                    let expected = asset.mesh.colors[src];
                    for (before, after) in expected.iter().zip(mesh.colors[dst]) {
                        let error = if quantize { 0.5 / 255. + 1e-7 } else { 0. };
                        assert!((before - after).abs() <= error);
                    }
                }
            }
        }
    }
}

// Each primitive references the same triangle. Only the middle one is painted.
// Every attribute starts partway into the interleaved stream. The final vertex
// has only its payload after each offset. Alpha defaults to one for VEC3.
fn mixed_primitives(normalized: bool) -> Vec<u8> {
    let mut bin = Vec::new();
    let positions = [[0.0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let colors = [[65535u16, 0, 0], [0, 32768, 0], [0, 0, 65535]];
    for (position, color) in positions.into_iter().zip(colors) {
        bin.extend_from_slice(&[0; 4]);
        for uv in &position[..2] {
            bin.extend_from_slice(&uv.to_le_bytes());
        }
        for v in color {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        bin.extend_from_slice(&[0; 2]);
        for v in position {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut json = format!(r#"{{
        "asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,"nodes":[{{"mesh":0}}],
        "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":2}}}},
          {{"attributes":{{"POSITION":0,"COLOR_0":1,"TEXCOORD_0":2}},"material":0}},
          {{"attributes":{{"POSITION":0,"TEXCOORD_0":2}}}}]}}],
        "materials":[{{"pbrMetallicRoughness":{{"roughnessFactor":0.5}}}}],
        "buffers":[{{"byteLength":96}}],"bufferViews":[{{"buffer":0,"byteLength":96,"byteStride":32}}],
        "accessors":[{{"bufferView":0,"byteOffset":20,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
          {{"bufferView":0,"byteOffset":12,"componentType":5123,"type":"VEC3","count":3,"normalized":{normalized}}},
          {{"bufferView":0,"byteOffset":4,"componentType":5126,"type":"VEC2","count":3}}]}}"#).into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let mut out = b"glTF".to_vec();
    for value in [
        2,
        (28 + json.len() + bin.len()) as u32,
        json.len() as u32,
        0x4E4F534A,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend(json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend(bin);
    out
}

#[test]
fn painted_and_unpainted_primitives_keep_their_linear_factors() {
    let input = parse_glb(&mixed_primitives(true), "mixed").unwrap();
    assert_eq!(input.colors.len(), 9);
    assert!(input.has_uvs());
    assert_eq!(input.uvs[0][2], Vec2::ZERO);
    assert_eq!(&input.colors[0..3], &[[1.; 4]; 3]);
    assert_eq!(
        &input.colors[3..6],
        &[
            [1., 0., 0., 1.],
            [0., 32768. / 65535., 0., 1.],
            [0., 0., 1., 1.]
        ]
    );
    assert_eq!(&input.colors[6..9], &[[1.; 4]; 3]);
    assert!(input.materials.iter().all(|m| m.base_color == [1.; 4]));
    let out = export_glb(
        &AssetState {
            mesh: input,
            ..Default::default()
        },
        false,
    );
    let mesh = parse_glb(&out, "again").unwrap();
    let green = mesh
        .tris
        .iter()
        .find(|t| mesh.colors[t[0]][1] == 0.)
        .unwrap();
    assert_eq!(mesh.colors[green[1]], [0., 32768. / 65535., 0., 1.]);
    let non_normalized = parse_glb(&mixed_primitives(false), "non_normalized").unwrap();
    assert_eq!(non_normalized.tris.len(), 3);
    assert!(!non_normalized.has_colors());
}

fn build_glb(json_str: String, bin: Vec<u8>) -> Vec<u8> {
    let mut json = json_str.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let mut bin = bin;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let mut out = b"glTF".to_vec();
    for value in [
        2u32,
        (28 + json.len() + bin.len()) as u32,
        json.len() as u32,
        0x4E4F534A,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend(json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend(bin);
    out
}

fn glb_with_float_colors(colors: [[f32; 4]; 3], color_extra: &str, count: usize) -> Vec<u8> {
    let mut bin = Vec::new();
    let positions = [[0.0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    for p in positions {
        for v in p {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let valid_colors = [[0.25f32, 0.5, 0.75, 1.0]; 3];
    for c in valid_colors {
        for v in c {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    for c in colors {
        for v in c {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let json = format!(
        r#"{{
        "asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"scene":0,"nodes":[{{"mesh":0}}],
        "meshes":[{{"primitives":[
          {{"attributes":{{"POSITION":0,"COLOR_0":1}}}},
          {{"attributes":{{"POSITION":0,"COLOR_0":2}}}}
        ]}}],
        "buffers":[{{"byteLength":{len}}}],
        "bufferViews":[
          {{"buffer":0,"byteOffset":0,"byteLength":36}},
          {{"buffer":0,"byteOffset":36,"byteLength":48}},
          {{"buffer":0,"byteOffset":84,"byteLength":48}}
        ],
        "accessors":[
          {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
          {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC4"}},
          {{"bufferView":2,"componentType":5126,"count":{count},"type":"VEC4"{color_extra}}}
        ]}}"#,
        len = bin.len()
    );
    build_glb(json, bin)
}

#[test]
fn out_of_range_and_malformed_colors_still_load() {
    let hdr = [
        [-0.25, 1.25, 0.5, 1.5],
        [0.25, 2.0, -0.5, 0.75],
        [0.0, 1.0, 0.5, 1.0],
    ];
    let clamped = parse_glb(&glb_with_float_colors(hdr, "", 3), "hdr").unwrap();
    assert_eq!(clamped.tris.len(), 2);
    assert_eq!(&clamped.colors[0..3], &[[0.25, 0.5, 0.75, 1.0]; 3]);
    assert_eq!(
        &clamped.colors[3..6],
        &[
            [0.0, 1.0, 0.5, 1.0],
            [0.25, 1.0, 0.0, 0.75],
            [0.0, 1.0, 0.5, 1.0],
        ]
    );
    for quantize in [false, true] {
        let out = export_glb_with_options(
            &AssetState {
                mesh: clamped.clone(),
                ..Default::default()
            },
            false,
            quantize,
        );
        let reloaded = parse_glb(&out, "hdr_reloaded").unwrap();
        assert_eq!(reloaded.tris.len(), 2);
        assert!(reloaded.has_colors());
    }

    let malformed_cases = [
        glb_with_float_colors([[0.5; 4]; 3], "", 2),
        glb_with_float_colors(
            [[0.5; 4]; 3],
            r#","sparse":{"count":1,"indices":{"bufferView":0,"componentType":5123},"values":{"bufferView":2}}"#,
            3,
        ),
        glb_with_float_colors([[f32::NAN, 0.5, 0.5, 1.0], [0.5; 4], [0.5; 4]], "", 3),
    ];
    for bytes in malformed_cases {
        let mesh = parse_glb(&bytes, "malformed").unwrap();
        assert_eq!(mesh.tris.len(), 2);
        assert_eq!(&mesh.colors[0..3], &[[0.25, 0.5, 0.75, 1.0]; 3]);
        assert_eq!(&mesh.colors[3..6], &[[1.0; 4]; 3]);
    }
}

#[test]
fn decimation_exports_the_colors_of_the_remaining_triangle_corners() {
    let mut mesh = generate_scan_fixture("crate", 4, 0., 0, 0, 0., 1.).unwrap();
    mesh.colors = mesh
        .verts
        .iter()
        .map(|v| [(v.x + 0.5) as f32, (v.y + 0.5) as f32, v.z as f32, 1.])
        .collect();
    let factor = [0.123456, 0.75, 0.625, 1.];
    mesh.materials.push(PbrMaterial {
        base_color: factor,
        ..Default::default()
    });
    mesh.tri_mat.resize(mesh.tris.len(), 0);
    weld(&mut mesh, 1e-5);
    let target = mesh.tris.len() / 2;
    decimate_qem(&mut mesh, target);
    assert!(mesh.tris.len() <= target && mesh.has_colors());
    let asset = AssetState {
        mesh,
        ..Default::default()
    };
    let result = parse_glb(&export_glb(&asset, false), "low").unwrap();
    assert_eq!(result.materials[0].base_color, factor);
    for (before, after) in asset.mesh.tris.iter().zip(&result.tris) {
        assert_eq!(
            before.map(|i| asset.mesh.colors[i]),
            after.map(|i| result.colors[i])
        );
    }
}

#[test]
fn colors_follow_each_part_and_lod_and_stay_off_collision() {
    let mut base = quad(false);
    base.tri_part = vec![0, 1];
    base.part_names = vec!["stone".into(), "wood".into()];
    let mut lod = base.clone();
    lod.colors.fill([0.3, 0.2, 0.1, 1.]);
    let mut hull_points = base.verts.clone();
    hull_points.push(Vec3::new(0., 0., 1.));
    let hull = compute_convex_hull(&hull_points, 32, "UCX_paint_01").unwrap();
    let hulls = HullReport {
        hulls: vec![hull],
        total_hull_volume: 0.,
        mesh_volume: 0.,
        concavity_ratio: 0.,
        max_verts_per_hull: 32,
    };
    let asset = AssetState {
        mesh: base,
        lods: Arc::new(vec![("LOD1".into(), lod)]),
        hull_report: Some(Arc::new(hulls)),
        ..Default::default()
    };
    let bytes = export_glb(&asset, true);
    let json_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json = std::str::from_utf8(&bytes[20..20 + json_size]).unwrap();
    assert_eq!(json.matches("\"COLOR_0\"").count(), 4);
    let mesh = parse_glb(&bytes, "all").unwrap();
    for (ti, &part) in mesh.tri_part.iter().enumerate() {
        let color = mesh.colors[mesh.tris[ti][0]];
        match mesh.part_names[part as usize].as_str() {
            "stone" | "wood" => assert_eq!(color, [0.125, 0.25, 0.375, 0.5]),
            "stone_LOD1" | "wood_LOD1" => assert_eq!(color, [0.3, 0.2, 0.1, 1.]),
            "UCX_paint_01" => assert_eq!(color, [1.; 4]),
            name => panic!("unexpected part {name}"),
        }
    }
}

#[test]
fn baked_albedo_applies_vertex_rgb_once_and_keeps_vertex_alpha() {
    let mesh = quad(true);
    let bake = bake_pbr_maps(&mesh, &mesh, 32, 2).unwrap();
    assert!(bake.albedo_png.is_some());
    let mut asset = AssetState {
        mesh,
        bake_report: Some(Arc::new(bake)),
        ..Default::default()
    };
    let baked = parse_glb(&export_glb(&asset, false), "baked").unwrap();
    assert!(baked.albedo_tex.is_some());
    assert!(baked.colors.iter().all(|c| c[..3] == [1.; 3]));
    assert_eq!(baked.colors[baked.tris[0][0]][3], 0.5);
    for c in &mut asset.mesh.colors {
        c[3] = 1.;
    }
    assert!(!parse_glb(&export_glb(&asset, false), "opaque")
        .unwrap()
        .has_colors());
    asset.mesh.colors.clear();
    asset.bake_report = None;
    assert!(!parse_glb(&export_glb(&asset, false), "unpainted")
        .unwrap()
        .has_colors());
}
