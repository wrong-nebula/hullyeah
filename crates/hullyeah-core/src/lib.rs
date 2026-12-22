pub mod ao_policy;
pub mod bake;
pub mod bvh;
pub mod cad;
pub mod form;
pub mod gpu;
pub mod hull;
pub mod hull_policy;
pub mod io;
pub mod local;
pub mod math;
pub mod mesh;
pub mod parallel;
pub mod pave;
pub(crate) mod pave_curved;
pub(crate) mod pave_organic;
pub mod physics;
pub mod png;
pub mod qem_policy;
pub mod quad;
pub mod remesh;
pub mod repair;
pub mod subdiv;
pub mod tissot;
pub mod uv;
pub mod uv_policy;
pub(crate) mod uv_quad;
pub mod voxel;

#[cfg(test)]
mod tests {
    use crate::bake::bake_pbr_maps;
    use crate::bvh::TriBvh;
    use crate::cad::{align_principal, flatten_base, simplify_planar};
    use crate::form::{
        audit_mesh, fair_mesh, stabilize_mesh, AuditOptions, FairOptions, StabilizeOptions,
    };
    use crate::hull::{decompose_convex_hulls, decompose_convex_hulls_per_part};
    use crate::io::{
        detect_mesh_format, export_albedo_png, export_glb, export_godot_tscn, export_mujoco_mjcf,
        export_obj, export_orm_png, export_stl_binary, export_studio_png, export_svg_sheet,
        export_urdf, export_usda, export_zebra_png, parse_glb, parse_obj, parse_stl,
    };
    use crate::local::{local_remesh, LocalRemeshOptions, LocalSelection};
    use crate::math::Vec3;
    use crate::mesh::{generate_scan_fixture, AssetState, Mesh, PbrMaterial, Texture2D};
    use crate::physics::{compute_physics_report, infer_density_from_material};
    use crate::png::{decode_png, encode_png_rgb};
    use crate::quad::{quadrify_mesh, QuadOptions};
    use crate::remesh::remesh_isotropic;
    use crate::repair::{
        decimate_qem, fill_holes, fix_normals, normalize, prune_components, reorient_up,
        repair_non_manifold, rotate_euler, weld, weld_ex,
    };
    use crate::subdiv::{subdivide_loop, SubdivOptions};
    use crate::uv::unwrap_and_pack_uvs;
    use crate::voxel::voxel_remesh;
    use std::sync::Arc;

    #[test]
    fn messy_genai_statue_repairs_to_watertight_and_decimates_cleanly() {
        // Generate messy raw scan: 1200+ tris, 4 holes, 5 floating debris shards, 20% flipped tris, 100x cm scale!
        let mut m = generate_scan_fixture("statue", 6, 0.008, 4, 5, 0.20, 100.0).unwrap();
        let raw = m.stats();
        assert!(!raw.watertight, "raw scan must start non-watertight");
        assert!(raw.components > 1, "raw scan must have floaters");

        weld(&mut m, 1e-4);
        prune_components(&mut m, Some(1), 0.01);
        fix_normals(&mut m);
        let filled = fill_holes(&mut m, 64);
        assert!(filled >= 4, "expected >=4 holes filled, got {filled}");
        normalize(&mut m, Some(1.8), true, true);

        let repaired = m.stats();
        assert!(
            repaired.watertight,
            "repaired statue must be watertight: B={} NM={} WC={}",
            repaired.boundary_edges, repaired.non_manifold_edges, repaired.winding_conflicts
        );
        assert_eq!(repaired.components, 1);
        assert!(repaired.grounded);
        assert!((repaired.bbox.size().z - 1.8).abs() < 1e-3);

        // Garland-Heckbert QEM decimate down to 250 tris while keeping watertightness!
        decimate_qem(&mut m, 250);
        let dec = m.stats();
        assert!(
            dec.tris <= 260,
            "decimated tris should hit budget, got {}",
            dec.tris
        );
        assert!(
            dec.watertight,
            "QEM decimation must preserve watertightness: B={} NM={} WC={}",
            dec.boundary_edges, dec.non_manifold_edges, dec.winding_conflicts
        );

        // UV unwrap & pack
        let uv = unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        assert!(uv.charts >= 1);
        assert!(uv.coverage > 0.20, "UV coverage too low: {}", uv.coverage);
        assert_eq!(uv.overlapping_charts, 0);

        // Convex hull decomposition
        let hr = decompose_convex_hulls(&m, 6, 0.08, 32);
        assert!(!hr.hulls.is_empty() && hr.hulls.len() <= 6);
        assert!(hr.max_verts_per_hull <= 32);

        let mut lod1 = m.clone();
        decimate_qem(&mut lod1, 120);
        let asset = AssetState {
            mesh: m,
            high_mesh: None,
            lods: Arc::new(vec![("LOD1".into(), lod1)]),
            hull_report: Some(Arc::new(hr)),
            uv_report: Some(uv),
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let glb = export_glb(&asset, true);
        assert_eq!(&glb[0..4], b"glTF");
        assert!(
            String::from_utf8_lossy(&glb).contains("_LOD1"),
            "GLB must export LOD1 node"
        );
        let reparsed = parse_glb(&glb, "roundtrip").unwrap();
        assert!(reparsed.tris.len() >= asset.mesh.tris.len());

        let obj = export_obj(&asset);
        let obj_m = parse_obj(&obj, "obj_rt").unwrap();
        assert_eq!(obj_m.tris.len(), asset.mesh.tris.len());
        assert!(obj_m.has_uvs(), "OBJ parser must preserve vt UVs");

        let stl = export_stl_binary(&asset.mesh);
        let stl_m = parse_stl(&stl, "stl_rt").unwrap();
        assert_eq!(stl_m.tris.len(), asset.mesh.tris.len());

        let usda = export_usda(&asset, 1.0);
        assert!(usda.contains("PhysicsMeshCollisionAPI"));
        assert!(usda.contains("def Mesh \"LOD1\""), "USDA must export LOD1");
        let tscn = export_godot_tscn(&asset);
        assert!(tscn.contains("ConvexPolygonShape3D"));
        let png = export_studio_png(&asset, 320, 240);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(
            png.len() < 80_000,
            "compressed studio PNG should be compact, got {}B",
            png.len()
        );
        let svg = export_svg_sheet(&asset);
        assert!(svg.starts_with("<svg"));
    }

    #[test]
    fn concave_arch_convex_decomposition_dramatically_reduces_concavity() {
        let mut m = generate_scan_fixture("arch", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, None, true, true);

        let single = decompose_convex_hulls(&m, 1, 0.01, 32);
        let multi = decompose_convex_hulls(&m, 6, 0.05, 32);

        assert!(
            single.concavity_ratio > 0.35,
            "single hull on U-arch must have large concavity: {}",
            single.concavity_ratio
        );
        assert!(
            multi.hulls.len() >= 3,
            "U-arch should split into >=3 hulls, got {}",
            multi.hulls.len()
        );
        assert!(
            multi.concavity_ratio < single.concavity_ratio * 0.35,
            "multi-hull decomposition must slash concavity: single={:.3} vs multi={:.3}",
            single.concavity_ratio,
            multi.concavity_ratio
        );
    }

    #[test]
    fn remesh_and_high_to_low_bake_embeds_pbr_textures_in_glb() {
        let mut m = generate_scan_fixture("statue", 6, 0.008, 2, 2, 0.15, 10.0).unwrap();
        weld(&mut m, 1e-4);
        prune_components(&mut m, Some(1), 0.01);
        fix_normals(&mut m);
        fill_holes(&mut m, 64);
        normalize(&mut m, Some(1.8), true, true);
        let high = m.clone();

        // Isotropic remesh preserves watertightness
        remesh_isotropic(&mut m, 500, 2);
        let rm = m.stats();
        assert!(
            rm.watertight,
            "remesh must remain watertight: B={} NM={} WC={}",
            rm.boundary_edges, rm.non_manifold_edges, rm.winding_conflicts
        );

        // Decimate + ARAP + OBB MaxRects UV pack
        decimate_qem(&mut m, 300);
        let uv = unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        assert!(
            uv.coverage >= 0.45,
            "OBB+MaxRects UV coverage expected >= 45%, got {:.1}%",
            uv.coverage * 100.0
        );
        assert_eq!(uv.overlapping_charts, 0);

        // Bake tangent-space normal + Fast-SDF-AO from high -> low
        let br = bake_pbr_maps(&m, &high, 128, 8).unwrap();
        assert!(
            br.baked_texels > 4000,
            "expected substantial baked texels, got {}",
            br.baked_texels
        );
        assert!(
            br.mean_ao > 0.15 && br.mean_ao <= 1.0,
            "unexpected mean_ao={}",
            br.mean_ao
        );
        assert_eq!(&br.normal_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&br.ao_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let asset = AssetState {
            mesh: m,
            high_mesh: Some(Arc::new(high)),
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: Some(uv),
            bake_report: Some(Arc::new(br)),
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let glb = export_glb(&asset, false);
        assert_eq!(&glb[0..4], b"glTF");
        let glb_str = String::from_utf8_lossy(&glb);
        assert!(
            glb_str.contains("\"normalTexture\""),
            "GLB must embed normalTexture"
        );
        assert!(
            glb_str.contains("\"occlusionTexture\""),
            "GLB must embed occlusionTexture"
        );
        assert!(
            glb_str.contains("\"TANGENT\""),
            "GLB must emit VEC4 TANGENT attribute"
        );
    }

    #[test]
    fn weld_bridges_spatial_hash_cell_boundaries() {
        // Two triangles whose shared seam vertices straddle x = 1.0 (cell boundary at eps = 1e-2)
        let mut m = Mesh::new("seam");
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.9995, 0.0, 0.0),
            Vec3::new(0.9995, 1.0, 0.0),
            Vec3::new(1.0005, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0005, 1.0, 0.0),
        ];
        m.tris = vec![[0, 1, 2], [3, 4, 5]];
        weld(&mut m, 1e-2);
        assert_eq!(
            m.verts.len(),
            4,
            "vertices 0.001 apart across cell boundary must weld"
        );
    }

    #[test]
    fn repair_non_manifold_strips_fins_and_duplicates() {
        let mut m = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-5);
        assert!(m.stats().watertight);
        // Inject a duplicate reversed face and a dangling non-manifold fin on an existing edge
        let t0 = m.tris[0];
        m.tris.push([t0[0], t0[2], t0[1]]);
        let fin_v = m.verts.len();
        m.verts.push(Vec3::new(5.0, 5.0, 5.0));
        m.tris.push([t0[0], t0[1], fin_v]);
        assert!(m.stats().non_manifold_edges > 0);

        let fixed = repair_non_manifold(&mut m);
        assert!(fixed >= 2);
        fix_normals(&mut m);
        let st = m.stats();
        assert_eq!(st.non_manifold_edges, 0);
        assert!(
            st.watertight,
            "repaired mesh must be watertight: B={} NM={} WC={}",
            st.boundary_edges, st.non_manifold_edges, st.winding_conflicts
        );
    }

    #[test]
    fn rotated_arch_pca_decomposition_beats_axis_only_bounds() {
        let mut m = generate_scan_fixture("arch", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        // Rotate arch 45° around Z and 25° around X so doorway is completely off-axis!
        rotate_euler(&mut m, 25.0, 0.0, 45.0);
        normalize(&mut m, Some(2.0), true, true);

        let single = decompose_convex_hulls(&m, 1, 0.01, 32);
        let multi = decompose_convex_hulls(&m, 6, 0.06, 32);
        assert!(multi.hulls.len() >= 3);
        assert!(
            multi.concavity_ratio < single.concavity_ratio * 0.45,
            "PCA splits on rotated arch must slash concavity: single={:.3} vs multi={:.3}",
            single.concavity_ratio,
            multi.concavity_ratio
        );
    }

    #[test]
    fn png_deflate_roundtrip_and_compression() {
        let w = 128u32;
        let h = 128u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 3) as usize;
                rgb[o] = ((x * 2) & 255) as u8;
                rgb[o + 1] = ((y * 2) & 255) as u8;
                rgb[o + 2] = if (x / 16 + y / 16) % 2 == 0 { 220 } else { 40 };
            }
        }
        let encoded = encode_png_rgb(&rgb, w, h);
        let raw_sz = (w * h * 3) as usize;
        assert!(
            encoded.len() < raw_sz / 3,
            "expected strong DEFLATE compression: {} vs raw {}",
            encoded.len(),
            raw_sz
        );
        let decoded = decode_png(&encoded).expect("decode_png must succeed");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        for i in 0..(w * h) as usize {
            assert_eq!(decoded.rgba[i * 4], rgb[i * 3]);
            assert_eq!(decoded.rgba[i * 4 + 1], rgb[i * 3 + 1]);
            assert_eq!(decoded.rgba[i * 4 + 2], rgb[i * 3 + 2]);
            assert_eq!(decoded.rgba[i * 4 + 3], 255);
        }
    }

    #[test]
    fn glb_albedo_transfer_rebake_and_node_transform_roundtrip() {
        // Create textured high-poly statue with embedded checkerboard albedo texture
        let mut high = generate_scan_fixture("statue", 5, 0.005, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut high, 1e-4);
        fix_normals(&mut high);
        normalize(&mut high, Some(1.8), true, true);
        unwrap_and_pack_uvs(&mut high, 45.0, 0.01);

        let tw = 32u32;
        let th = 32u32;
        let mut tex_rgba = vec![0u8; (tw * th * 4) as usize];
        for y in 0..th {
            for x in 0..tw {
                let o = ((y * tw + x) * 4) as usize;
                let red = (x / 4 + y / 4) % 2 == 0;
                tex_rgba[o] = if red { 220 } else { 30 };
                tex_rgba[o + 1] = 80;
                tex_rgba[o + 2] = if red { 40 } else { 210 };
                tex_rgba[o + 3] = 255;
            }
        }
        high.albedo_tex = Some(Arc::new(Texture2D {
            width: tw,
            height: th,
            rgba: tex_rgba,
        }));

        // Decimate, repack UVs, and bake Normal + AO + Albedo transfer
        let mut low = high.clone();
        decimate_qem(&mut low, 180);
        let uv = unwrap_and_pack_uvs(&mut low, 45.0, 0.01);
        let br = bake_pbr_maps(&low, &high, 64, 8).unwrap();
        assert!(
            br.albedo_png.is_some(),
            "bake_pbr_maps must transfer albedo texture"
        );

        let asset = AssetState {
            mesh: low,
            high_mesh: Some(Arc::new(high)),
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: Some(uv),
            bake_report: Some(Arc::new(br)),
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let alb_png = export_albedo_png(&asset).unwrap();
        assert_eq!(&alb_png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let glb = export_glb(&asset, false);
        assert!(
            String::from_utf8_lossy(&glb).contains("\"baseColorTexture\""),
            "GLB must embed baked baseColorTexture"
        );

        // Reloading exported GLB must preserve UVs and decode the embedded baseColorTexture PNG!
        let reloaded = parse_glb(&glb, "reloaded").unwrap();
        assert!(reloaded.has_uvs(), "reloaded GLB must keep TEXCOORD_0");
        assert!(
            reloaded.albedo_tex.is_some(),
            "reloaded GLB must decode embedded baseColorTexture PNG"
        );
        let rt = reloaded.albedo_tex.as_ref().unwrap();
        assert_eq!((rt.width, rt.height), (64, 64));

        // Verify reorient_up works cleanly
        let mut y_up = reloaded.clone();
        let before_z = y_up.aabb().size().z;
        reorient_up(&mut y_up, "y").unwrap();
        assert!((y_up.aabb().size().y - before_z).abs() < 1e-3);
    }

    #[test]
    fn glb_keeps_source_albedo_texture_without_bake() {
        // A textured asset that is only transformed (no bake) must keep its baseColorTexture.
        let mut m = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        let (tw, th) = (8u32, 4u32);
        let rgba: Vec<u8> = (0..tw * th * 4).map(|i| (i * 37 % 251) as u8).collect();
        let tex = Arc::new(Texture2D { width: tw, height: th, rgba: rgba.clone() });
        m.materials = vec![PbrMaterial {
            name: "painted".into(),
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            albedo_tex: Some(Arc::clone(&tex)),
        }];
        m.tri_mat = vec![0; m.tris.len()];
        m.albedo_tex = Some(tex);
        let mut asset = AssetState::new();
        asset.mesh = m;

        let reloaded = parse_glb(&export_glb(&asset, false), "reloaded").unwrap();
        assert!(reloaded.has_uvs());
        let rt = reloaded.albedo_tex.as_ref().expect("baseColorTexture dropped on export");
        assert_eq!((rt.width, rt.height, &rt.rgba), (tw, th, &rgba));
        assert!(reloaded.materials[0].albedo_tex.is_some());
    }

    #[test]
    fn glb_metallic_roughness_texture_scales_the_factors() {
        // One triangle, metallicFactor 1, texture with B (metallic) 0 and G (roughness) 128.
        let png = encode_png_rgb(&[0, 128, 0].repeat(4), 2, 2);
        let mut bin: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.].iter().flat_map(|v| v.to_le_bytes()).collect();
        bin.extend_from_slice(&png);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut json = format!(
            concat!(
                r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"#,
                r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"material":0}}]}}],"#,
                r#""materials":[{{"pbrMetallicRoughness":{{"metallicFactor":1,"roughnessFactor":1,"metallicRoughnessTexture":{{"index":0}}}}}}],"#,
                r#""textures":[{{"source":0}}],"images":[{{"bufferView":1,"mimeType":"image/png"}}],"#,
                r#""accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}}],"#,
                r#""bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":{}}}],"#,
                r#""buffers":[{{"byteLength":{}}}]}}"#
            ),
            png.len(),
            bin.len()
        )
        .into_bytes();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut glb = b"glTF".to_vec();
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((28 + json.len() + bin.len()) as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);

        let mat = &parse_glb(&glb, "mr").unwrap().materials[0];
        assert!(mat.metallic.abs() < 1e-6, "metallic {}", mat.metallic);
        assert!((mat.roughness - 128.0 / 255.0).abs() < 1e-3, "roughness {}", mat.roughness);
    }

    #[test]
    fn glb_scene_node_transforms_are_applied() {
        // Build a minimal GLB with a translated & 2x-scaled child node
        let mut bin: Vec<u8> = Vec::new();
        // Single triangle in Y-up: (0,0,0), (1,0,0), (0,1,0)
        for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"translation":[0,5,0],"children":[1]},{"mesh":0,"scale":[2,2,2]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}]}"#;
        let mut jb = json.as_bytes().to_vec();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let m = parse_glb(&glb, "xform").unwrap();
        let bb = m.aabb();
        // glTF Y in [5, 7] maps to HullYeah Z in [5, 7], X in [0, 2]
        assert!(
            (bb.min.z - 5.0).abs() < 1e-4,
            "expected min.z=5.0, got {}",
            bb.min.z
        );
        assert!(
            (bb.max.z - 7.0).abs() < 1e-4,
            "expected max.z=7.0, got {}",
            bb.max.z
        );
        assert!(
            (bb.max.x - 2.0).abs() < 1e-4,
            "expected max.x=2.0, got {}",
            bb.max.x
        );
    }

    #[test]
    fn concave_hole_ear_clipping_closes_without_adding_center_spike() {
        let mut m = generate_scan_fixture("crate", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-5);
        fix_normals(&mut m);
        // Punch an L-shaped multi-triangle concave hole on the top (+Z) face (z > 0.99)
        let mut drop_set = std::collections::HashSet::new();
        for (ti, &t) in m.tris.iter().enumerate() {
            let c = (m.verts[t[0]] + m.verts[t[1]] + m.verts[t[2]]) / 3.0;
            if c.z > 0.99
                && ((c.x > -0.25 && c.x < 0.25 && c.y > -0.25 && c.y < 0.0)
                    || (c.x > -0.25 && c.x < 0.0 && c.y >= 0.0 && c.y < 0.25))
            {
                drop_set.insert(ti);
            }
        }
        assert!(
            drop_set.len() >= 4,
            "expected concave L-shaped hole of >=4 tris"
        );
        m.tris = m
            .tris
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !drop_set.contains(i))
            .map(|(_, t)| t)
            .collect();
        let verts_before = m.verts.len();
        assert!(!m.stats().watertight);

        let filled = fill_holes(&mut m, 64);
        assert_eq!(filled, 1);
        let st = m.stats();
        assert!(
            st.watertight,
            "ear-clipped concave hole must be watertight: B={} NM={} WC={}",
            st.boundary_edges, st.non_manifold_edges, st.winding_conflicts
        );
        assert_eq!(
            m.verts.len(),
            verts_before,
            "ear-clipping should close concave hole without adding a centroid vertex"
        );
    }

    #[test]
    fn malformed_inputs_never_panic() {
        for bad in [
            &[][..],
            b"glTF",
            b"glTF\x02\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xffJSON{}",
            b"not a file",
        ] {
            assert!(parse_glb(bad, "bad").is_err());
            assert!(parse_stl(bad, "bad").is_err());
            assert!(decode_png(bad).is_err());
        }
        assert!(parse_obj("v nan inf 0\nf 999 1000 1001\n", "bad").is_err());
        // Valid-looking PNG header with corrupt zlib payload
        let mut corrupt_png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        corrupt_png.extend_from_slice(&[0, 0, 0, 13]);
        corrupt_png.extend_from_slice(b"IHDR");
        corrupt_png.extend_from_slice(&[0, 0, 0, 4, 0, 0, 0, 4, 8, 2, 0, 0, 0, 0, 0, 0, 0]);
        corrupt_png.extend_from_slice(&[0, 0, 0, 4]);
        corrupt_png.extend_from_slice(b"IDAT");
        corrupt_png.extend_from_slice(&[0x78, 0x01, 0xFF, 0xFF, 0, 0, 0, 0]);
        assert!(decode_png(&corrupt_png).is_err());
    }

    #[test]
    fn multi_material_pbr_preservation_and_packed_orm_bake_roundtrip() {
        let mut high = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut high, 1e-4);
        fix_normals(&mut high);
        normalize(&mut high, Some(1.6), true, true);

        // Assign two distinct Forma-style PBR materials by Z height: anodized_teal (metal) + rubber_grip (matte)
        high.materials = vec![
            PbrMaterial {
                name: "anodized_teal".into(),
                base_color: [0.18, 0.56, 0.60, 1.0],
                metallic: 0.85,
                roughness: 0.25,
                emissive: [0.0, 0.0, 0.0],
                albedo_tex: None,
            },
            PbrMaterial {
                name: "rubber_grip".into(),
                base_color: [0.08, 0.08, 0.09, 1.0],
                metallic: 0.05,
                roughness: 0.90,
                emissive: [0.0, 0.0, 0.0],
                albedo_tex: None,
            },
        ];
        high.tri_mat = high
            .tris
            .iter()
            .map(|&t| {
                let cz = (high.verts[t[0]].z + high.verts[t[1]].z + high.verts[t[2]].z) / 3.0;
                if cz < 0.8 {
                    0u16
                } else {
                    1u16
                }
            })
            .collect();
        assert_eq!(high.used_material_count(), 2);

        // 1) Unbaked multi-material GLB round-trip preserves names, baseColorFactor, metallic, roughness, tri_mat!
        let unbaked_asset = AssetState {
            mesh: high.clone(),
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let raw_glb = export_glb(&unbaked_asset, false);
        let reloaded = parse_glb(&raw_glb, "reloaded_multi").unwrap();
        assert_eq!(
            reloaded.used_material_count(),
            2,
            "reloaded GLB must preserve both PBR materials"
        );
        let teal = reloaded
            .materials
            .iter()
            .find(|m| m.name == "anodized_teal")
            .expect("anodized_teal missing");
        let rubber = reloaded
            .materials
            .iter()
            .find(|m| m.name == "rubber_grip")
            .expect("rubber_grip missing");
        assert!((teal.metallic - 0.85).abs() < 1e-3 && (teal.roughness - 0.25).abs() < 1e-3);
        assert!((teal.base_color[1] - 0.56).abs() < 1e-3);
        assert!((rubber.metallic - 0.05).abs() < 1e-3 && (rubber.roughness - 0.90).abs() < 1e-3);

        // 2) Geometry ops (remesh + QEM decimate + UV pack) preserve both materials and watertightness!
        let mut low = reloaded.clone();
        weld(&mut low, 1e-4);
        remesh_isotropic(&mut low, 420, 2);
        assert!(low.stats().watertight);
        assert_eq!(
            low.used_material_count(),
            2,
            "remesh must preserve multi-material assignments"
        );
        decimate_qem(&mut low, 220);
        assert!(low.stats().watertight);
        assert_eq!(
            low.used_material_count(),
            2,
            "QEM decimate must preserve multi-material assignments"
        );
        let uv = unwrap_and_pack_uvs(&mut low, 45.0, 0.01);

        // 3) Unbaked OBJ & USDA exports emit usemtl & UsdPreviewSurface + GeomSubset bindings
        let unbaked_low = AssetState {
            mesh: low.clone(),
            high_mesh: Some(Arc::new(reloaded.clone())),
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: Some(uv.clone()),
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let obj = export_obj(&unbaked_low);
        assert!(obj.contains("usemtl anodized_teal") && obj.contains("usemtl rubber_grip"));
        let usda = export_usda(&unbaked_low, 1.0);
        assert!(usda.contains("UsdPreviewSurface") && usda.contains("GeomSubset"));
        assert!(usda.contains("anodized_teal") && usda.contains("rubber_grip"));

        // 4) Single-draw-call Packed ORM (`R=AO, G=Roughness, B=Metallic`) + multi-material Albedo bake
        let br = bake_pbr_maps(&low, &reloaded, 64, 8).unwrap();
        assert!(
            br.albedo_png.is_some(),
            "multi-material bake must generate albedo_png"
        );
        assert!(br.orm_png.is_some(), "bake must generate packed orm_png");

        let baked_asset = AssetState {
            mesh: low,
            high_mesh: Some(Arc::new(reloaded)),
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: Some(uv),
            bake_report: Some(Arc::new(br)),
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let orm_bytes = export_orm_png(&baked_asset).unwrap();
        let orm_img = decode_png(&orm_bytes).unwrap();
        // Verify ORM pixels actually encode BOTH metallic/smooth teal (B>180, G<90) and matte rubber (B<40, G>200)
        let mut saw_metal = false;
        let mut saw_matte = false;
        for px in orm_img.rgba.chunks_exact(4) {
            if px[2] > 180 && px[1] < 90 {
                saw_metal = true;
            }
            if px[2] < 40 && px[1] > 200 {
                saw_matte = true;
            }
        }
        assert!(
            saw_metal && saw_matte,
            "ORM texture must contain both metallic and matte regions"
        );

        let baked_glb = export_glb(&baked_asset, false);
        let glb_str = String::from_utf8_lossy(&baked_glb);
        assert!(
            glb_str.contains("\"baseColorTexture\""),
            "baked multi-material GLB must embed baseColorTexture"
        );
        assert!(
            glb_str.contains("\"metallicRoughnessTexture\""),
            "baked multi-material GLB must embed metallicRoughnessTexture (ORM)"
        );
        assert!(glb_str.contains("\"normalTexture\"") && glb_str.contains("\"occlusionTexture\""));
    }

    #[test]
    fn multi_part_assembly_preserve_parts_and_per_part_hulls_roundtrip() {
        // Build a 3-part touching assembly: concave arch `housing` + touching `lid` + `knob`
        let mut housing = generate_scan_fixture("arch", 3, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut housing, 1e-4);
        fix_normals(&mut housing);
        normalize(&mut housing, Some(1.0), true, true);

        let mut lid = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut lid, 1e-4);
        fix_normals(&mut lid);
        // Scale & rest `lid` directly flush on top of `housing` (z = 1.0) so touching seam tests weld isolation!
        for v in &mut lid.verts {
            v.x *= 0.6;
            v.y *= 0.4;
            v.z = (v.z + 1.0) * 0.08 + 1.0;
        }

        let mut knob = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut knob, 1e-4);
        fix_normals(&mut knob);
        for v in &mut knob.verts {
            v.x *= 0.14;
            v.y *= 0.14;
            v.z = (v.z + 1.0) * 0.08 + 1.16;
        }

        let mut asm = Mesh::new("enclosure_asm");
        asm.part_names = vec!["housing".into(), "lid".into(), "knob".into()];
        asm.materials = vec![
            PbrMaterial {
                name: "anodized_teal".into(),
                base_color: [0.18, 0.56, 0.60, 1.0],
                metallic: 0.75,
                roughness: 0.30,
                ..Default::default()
            },
            PbrMaterial {
                name: "brushed_steel".into(),
                base_color: [0.76, 0.80, 0.86, 1.0],
                metallic: 0.92,
                roughness: 0.22,
                ..Default::default()
            },
            PbrMaterial {
                name: "rubber_grip".into(),
                base_color: [0.08, 0.08, 0.09, 1.0],
                metallic: 0.05,
                roughness: 0.90,
                ..Default::default()
            },
        ];
        for (pid, part) in [(0u16, &housing), (1u16, &lid), (2u16, &knob)] {
            let base = asm.verts.len();
            asm.verts.extend_from_slice(&part.verts);
            for &t in &part.tris {
                asm.tris.push([base + t[0], base + t[1], base + t[2]]);
                asm.tri_part.push(pid);
                asm.tri_mat.push(pid);
            }
        }
        assert_eq!(asm.used_part_count(), 3);

        // Export multi-part GLB -> re-import via parse_glb and verify all 3 named parts survive!
        let init_asset = AssetState {
            mesh: asm,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let raw_glb = export_glb(&init_asset, false);
        let mut reloaded = parse_glb(&raw_glb, "reloaded_asm").unwrap();
        assert_eq!(
            reloaded.used_part_count(),
            3,
            "parse_glb must preserve all 3 named sub-parts"
        );
        assert_eq!(reloaded.part_names, vec!["housing", "lid", "knob"]);

        // Part-isolated weld keeps touching parts strictly separate (3 watertight components!)
        weld_ex(&mut reloaded, 1e-4, true);
        fix_normals(&mut reloaded);
        let st = reloaded.stats();
        assert!(
            st.watertight,
            "multi-part welded assembly must remain watertight: B={} NM={}",
            st.boundary_edges, st.non_manifold_edges
        );
        assert_eq!(
            st.components, 3,
            "preserve_parts=true weld must not fuse touching parts"
        );
        assert_eq!(reloaded.used_part_count(), 3);

        // Decimate + UV pack + per-part convex hull decomposition
        decimate_qem(&mut reloaded, 220);
        assert_eq!(reloaded.used_part_count(), 3);
        let uv = unwrap_and_pack_uvs(&mut reloaded, 45.0, 0.01);
        let hr = decompose_convex_hulls_per_part(&reloaded, 7, 0.08, 32);
        assert!(hr.hulls.len() >= 3 && hr.hulls.len() <= 7);
        assert!(hr.hulls.iter().any(
            |h| h.name.starts_with("UCX_housing_") && h.part_name.as_deref() == Some("housing")
        ));
        assert!(hr
            .hulls
            .iter()
            .any(|h| h.name.starts_with("UCX_lid_") && h.part_name.as_deref() == Some("lid")));
        assert!(hr
            .hulls
            .iter()
            .any(|h| h.name.starts_with("UCX_knob_") && h.part_name.as_deref() == Some("knob")));

        let final_asset = AssetState {
            mesh: reloaded,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: Some(Arc::new(hr)),
            uv_report: Some(uv),
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let glb = export_glb(&final_asset, true);
        let glb_s = String::from_utf8_lossy(&glb);
        assert!(
            glb_s.contains("\"housing\"")
                && glb_s.contains("\"lid\"")
                && glb_s.contains("\"knob\"")
        );
        assert!(
            glb_s.contains("\"UCX_housing_01\"")
                && glb_s.contains("\"UCX_lid_01\"")
                && glb_s.contains("\"UCX_knob_01\"")
        );

        let usda = export_usda(&final_asset, 1.0);
        assert!(
            usda.contains("def Xform \"housing\"")
                && usda.contains("def Xform \"lid\"")
                && usda.contains("def Xform \"knob\"")
        );
        assert!(usda.contains("UCX_lid_01"));

        let tscn = export_godot_tscn(&final_asset);
        assert!(tscn.contains("[node name=\"Asset\" type=\"Node3D\"]"));
        assert!(tscn.contains("[node name=\"housing\" type=\"StaticBody3D\" parent=\".\"]"));
        assert!(tscn.contains("[node name=\"lid\" type=\"StaticBody3D\" parent=\".\"]"));
        assert!(tscn.contains("parent=\"lid\""));

        let obj = export_obj(&final_asset);
        assert!(obj.contains("o housing") && obj.contains("o lid") && obj.contains("o knob"));
        let obj_rt = parse_obj(&obj, "obj_asm").unwrap();
        assert_eq!(obj_rt.used_part_count(), 3);
    }

    #[test]
    fn exact_polyhedral_inertia_matches_analytical_box_and_tipping_stability() {
        // 1) Watertight rectangular solid: sx=2.0, sy=1.0, sz=0.5, density=2700 kg/m^3 (aluminum)
        // Analytical volume = 1.0 m^3, mass = 2700.0 kg
        // Ixx = m*(sy^2 + sz^2)/12 = 2700 * 1.25 / 12 = 281.25
        // Iyy = m*(sx^2 + sz^2)/12 = 2700 * 4.25 / 12 = 956.25
        // Izz = m*(sx^2 + sy^2)/12 = 2700 * 5.00 / 12 = 1125.00
        let mut bx = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut bx, 1e-5);
        fix_normals(&mut bx);
        let bb = bx.aabb();
        let sz = bb.size();
        for v in &mut bx.verts {
            v.x = (v.x - bb.min.x) / sz.x * 2.0 + 3.0; // offset center to (4.0, -1.5, 0.25) to test parallel-axis shift!
            v.y = (v.y - bb.min.y) / sz.y * 1.0 - 2.0;
            v.z = (v.z - bb.min.z) / sz.z * 0.5;
        }
        assert!(bx.stats().watertight);
        assert_eq!(infer_density_from_material("anodized_aluminum"), 2700.0);
        assert_eq!(infer_density_from_material("brushed_steel"), 7850.0);
        assert_eq!(infer_density_from_material("rubber_grip"), 1150.0);

        let phys = compute_physics_report(&bx, Some(2700.0), None);
        let t = &phys.total;
        assert!((t.volume - 1.0).abs() < 1e-5, "vol={}", t.volume);
        assert!((t.mass - 2700.0).abs() < 1e-2, "mass={}", t.mass);
        assert!(
            (t.com.x - 4.0).abs() < 1e-5
                && (t.com.y + 1.5).abs() < 1e-5
                && (t.com.z - 0.25).abs() < 1e-5,
            "com={:?}",
            t.com
        );
        assert!((t.inertia[0] - 281.25).abs() < 1e-2, "Ixx={}", t.inertia[0]);
        assert!((t.inertia[1] - 956.25).abs() < 1e-2, "Iyy={}", t.inertia[1]);
        assert!((t.inertia[2] - 1125.0).abs() < 1e-2, "Izz={}", t.inertia[2]);
        assert!(
            t.inertia[3].abs() < 1e-3 && t.inertia[4].abs() < 1e-3 && t.inertia[5].abs() < 1e-3,
            "off-diag={:?}",
            &t.inertia[3..]
        );
        assert!(phys.stable, "centered box must be stable");
        assert!(
            (phys.support_margin - 0.5).abs() < 1e-4,
            "expected support_margin=0.5, got {}",
            phys.support_margin
        );

        // 2) Severe cantilever overhang: small grounded foot + massive heavy cantilevered arm -> unstable!
        let mut foot = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut foot, 1e-5);
        fix_normals(&mut foot);
        for v in &mut foot.verts {
            v.x = v.x * 0.10;
            v.y = v.y * 0.10;
            v.z = (v.z + 1.0) * 0.10; // z in [0, 0.20]
        }
        let mut arm = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut arm, 1e-5);
        fix_normals(&mut arm);
        for v in &mut arm.verts {
            v.x = v.x * 0.50 + 0.80; // overhanging +X in [0.30, 1.30]
            v.y = v.y * 0.20;
            v.z = (v.z + 1.0) * 0.20 + 0.20; // z in [0.20, 0.60], off the ground!
        }
        let mut cant = Mesh::new("cantilever");
        cant.verts.extend_from_slice(&foot.verts);
        cant.tris.extend_from_slice(&foot.tris);
        let base = cant.verts.len();
        cant.verts.extend_from_slice(&arm.verts);
        for &tri in &arm.tris {
            cant.tris
                .push([base + tri[0], base + tri[1], base + tri[2]]);
        }
        let cant_phys = compute_physics_report(&cant, Some(1000.0), None);
        assert!(
            !cant_phys.stable,
            "heavily cantilevered mesh must report unstable (margin={})",
            cant_phys.support_margin
        );
        assert!(
            cant_phys.support_margin < -0.2,
            "expected negative support margin, got {}",
            cant_phys.support_margin
        );
    }

    #[test]
    fn multipart_robotics_mjcf_urdf_and_usd_physics_export() {
        // Two-part multi-material assembly: aluminum base + brushed_steel top block
        let mut base_part = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut base_part, 1e-5);
        fix_normals(&mut base_part);
        let bbb = base_part.aabb();
        let bsz = bbb.size();
        for v in &mut base_part.verts {
            v.x = ((v.x - bbb.min.x) / bsz.x - 0.5) * 0.4;
            v.y = ((v.y - bbb.min.y) / bsz.y - 0.5) * 0.4;
            v.z = (v.z - bbb.min.z) / bsz.z * 0.2; // 0.4 x 0.4 x 0.2 -> vol = 0.032 m^3
        }
        let mut top_part = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut top_part, 1e-5);
        fix_normals(&mut top_part);
        let tbb = top_part.aabb();
        let tsz = tbb.size();
        for v in &mut top_part.verts {
            v.x = ((v.x - tbb.min.x) / tsz.x - 0.5) * 0.2;
            v.y = ((v.y - tbb.min.y) / tsz.y - 0.5) * 0.2;
            v.z = (v.z - tbb.min.z) / tsz.z * 0.2 + 0.2; // 0.2 x 0.2 x 0.2 -> vol = 0.008 m^3
        }

        let mut asm = Mesh::new("robot_base");
        asm.part_names = vec!["chassis".into(), "turret".into()];
        asm.materials = vec![
            PbrMaterial {
                name: "anodized_aluminum".into(),
                base_color: [0.3, 0.5, 0.7, 1.0],
                metallic: 0.8,
                roughness: 0.3,
                ..Default::default()
            },
            PbrMaterial {
                name: "brushed_steel".into(),
                base_color: [0.7, 0.7, 0.75, 1.0],
                metallic: 0.9,
                roughness: 0.2,
                ..Default::default()
            },
        ];
        for (pid, p) in [(0u16, &base_part), (1u16, &top_part)] {
            let b = asm.verts.len();
            asm.verts.extend_from_slice(&p.verts);
            for &t in &p.tris {
                asm.tris.push([b + t[0], b + t[1], b + t[2]]);
                asm.tri_part.push(pid);
                asm.tri_mat.push(pid);
            }
        }

        // Auto-infer density from material names: chassis=2700 * 0.032 = 86.4 kg, turret=7850 * 0.008 = 62.8 kg -> total = 149.2 kg
        let phys = compute_physics_report(&asm, None, None);
        assert_eq!(phys.parts.len(), 2);
        assert!(
            (phys.parts[0].mass - 86.4).abs() < 0.05,
            "chassis mass={}",
            phys.parts[0].mass
        );
        assert!(
            (phys.parts[1].mass - 62.8).abs() < 0.05,
            "turret mass={}",
            phys.parts[1].mass
        );
        assert!(
            (phys.total.mass - 149.2).abs() < 0.1,
            "total mass={}",
            phys.total.mass
        );
        assert!(phys.stable);

        let hr = decompose_convex_hulls_per_part(&asm, 6, 0.08, 32);
        let asset = AssetState {
            mesh: asm,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: Some(Arc::new(hr)),
            uv_report: None,
            bake_report: None,
            physics_report: Some(Arc::new(phys)),
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };

        let mjcf = export_mujoco_mjcf(&asset);
        assert!(mjcf.contains("<mujoco model=\"robot_base\">"));
        assert!(mjcf.contains("<body name=\"chassis\""));
        assert!(mjcf.contains("<body name=\"turret\""));
        assert!(mjcf.contains("fullinertia="));
        assert!(mjcf.contains("mesh=\"chassis_vis\"") && mjcf.contains("mesh=\"turret_vis\""));
        assert!(
            mjcf.contains("mesh=\"UCX_chassis_01\"") && mjcf.contains("mesh=\"UCX_turret_01\"")
        );

        let urdf = export_urdf(&asset, "robot_base");
        assert!(urdf.contains("<robot name=\"robot_base\">"));
        assert!(
            urdf.contains("<link name=\"chassis\">") && urdf.contains("<link name=\"turret\">")
        );
        assert!(urdf.contains("<joint name=\"joint_turret\" type=\"fixed\">"));
        assert!(urdf.contains("<inertia ixx="));

        let usda = export_usda(&asset, 1.0);
        assert!(usda.contains("PhysicsRigidBodyAPI") && usda.contains("PhysicsMassAPI"));
        assert!(usda.contains("physics:mass = 86.400000"));
        assert!(usda.contains("physics:mass = 62.800000"));
        assert!(usda.contains("physics:diagonalInertia ="));
        assert!(usda.contains("physics:principalAxes ="));
    }

    #[test]
    fn scan_to_cad_align_principal_snaps_tilted_part_and_pca_organic() {
        let mut bx = generate_scan_fixture("crate", 3, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut bx, 1e-5);
        fix_normals(&mut bx);
        let bb0 = bx.aabb();
        let sz0 = bb0.size();
        for v in &mut bx.verts {
            v.x = ((v.x - bb0.min.x) / sz0.x - 0.5) * 2.0;
            v.y = ((v.y - bb0.min.y) / sz0.y - 0.5) * 1.0;
            v.z = ((v.z - bb0.min.z) / sz0.z - 0.5) * 0.5;
        }
        let orig_vol = bx.stats().signed_volume;
        // Tilt arbitrarily off-axis!
        rotate_euler(&mut bx, 22.0, -14.0, 37.0);
        assert!(bx.aabb().size().z > 0.8, "tilted box AABB must be inflated");

        let rep = align_principal(&mut bx, "z", "auto");
        assert_eq!(rep.method, "faces");
        assert!(
            rep.axis_aligned_area_ratio > 0.999,
            "aligned ratio={}",
            rep.axis_aligned_area_ratio
        );
        let sz1 = bx.aabb().size();
        assert!(
            (sz1.x - 2.0).abs() < 1e-3 && (sz1.y - 1.0).abs() < 1e-3 && (sz1.z - 0.5).abs() < 1e-3,
            "aligned size={:?}",
            sz1
        );
        let st = bx.stats();
        assert!(st.watertight);
        assert!((st.signed_volume - orig_vol).abs() < 1e-5);

        // PCA fallback mode on organic statue preserves volume & watertightness
        let mut st_m = generate_scan_fixture("statue", 5, 0.005, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut st_m, 1e-4);
        fix_normals(&mut st_m);
        let svol = st_m.stats().signed_volume;
        rotate_euler(&mut st_m, 18.0, -12.0, 35.0);
        let rep_pca = align_principal(&mut st_m, "z", "pca");
        assert_eq!(rep_pca.method, "pca");
        assert!(rep_pca.rotation_deg > 10.0);
        assert!(st_m.stats().watertight);
        assert!((st_m.stats().signed_volume - svol).abs() < 1e-4);
    }

    #[test]
    fn scan_to_cad_flatten_base_makes_round_statue_flat_and_stable() {
        let mut m = generate_scan_fixture("statue", 5, 0.006, 2, 2, 0.1, 1.0).unwrap();
        weld(&mut m, 1e-4);
        prune_components(&mut m, Some(1), 0.01);
        fix_normals(&mut m);
        fill_holes(&mut m, 64);
        normalize(&mut m, Some(1.6), true, true);
        // Rounded noisy statue bottom starts statically unstable on a point contact!
        assert!(!compute_physics_report(&m, Some(2700.0), None).stable);

        let cap_tris = flatten_base(&mut m, 0.04, None);
        assert!(cap_tris >= 4, "expected flat base cap tris, got {cap_tris}");
        let st = m.stats();
        assert!(
            st.watertight,
            "flatten_base must stay watertight: B={} NM={} WC={}",
            st.boundary_edges, st.non_manifold_edges, st.winding_conflicts
        );
        assert!(
            st.grounded,
            "flatten_base must ground min.z == 0, got {}",
            st.bbox.min.z
        );
        let flat_verts = m.verts.iter().filter(|v| v.z.abs() < 1e-9).count();
        assert!(
            flat_verts >= 6,
            "expected >=6 dead-flat z=0 base vertices, got {flat_verts}"
        );
        let phys = compute_physics_report(&m, Some(2700.0), None);
        assert!(
            phys.stable,
            "flattened statue must be statically stable, margin={}",
            phys.support_margin
        );
        assert!(
            phys.support_margin > 0.05,
            "expected positive support margin, got {}",
            phys.support_margin
        );
    }

    #[test]
    fn scan_to_cad_simplify_planar_collapses_subdivided_box_to_12_exact_tris() {
        // 1) Heavily subdivided flat box -> exact 12 CAD triangles, 0.000% volume error!
        let mut bx = generate_scan_fixture("crate", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut bx, 1e-5);
        fix_normals(&mut bx);
        let orig_tris = bx.tris.len();
        let orig_vol = bx.stats().signed_volume;
        let orig_sz = bx.aabb().size();
        assert!(
            orig_tris >= 200,
            "expected >=200 subdivided box tris, got {orig_tris}"
        );

        let removed = simplify_planar(&mut bx, 2.0, 1e-4);
        assert!(removed > 180);
        let st = bx.stats();
        assert_eq!(
            st.tris, 12,
            "subdivided flat box should collapse to exact 12 CAD tris, got {}",
            st.tris
        );
        assert!(
            st.watertight,
            "simplify_planar must preserve watertightness"
        );
        assert!(
            (st.signed_volume - orig_vol).abs() < 1e-6,
            "volume drifted: {} vs {}",
            st.signed_volume,
            orig_vol
        );
        let sz = bx.aabb().size();
        assert!(
            (sz.x - orig_sz.x).abs() < 1e-6
                && (sz.y - orig_sz.y).abs() < 1e-6
                && (sz.z - orig_sz.z).abs() < 1e-6
        );

        // 2) Multi-material box preserves material seam cleanly without fusing materials!
        let mut mb = generate_scan_fixture("crate", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut mb, 1e-5);
        fix_normals(&mut mb);
        mb.materials = vec![
            PbrMaterial {
                name: "mat_a".into(),
                ..Default::default()
            },
            PbrMaterial {
                name: "mat_b".into(),
                ..Default::default()
            },
        ];
        let mid_z = mb.aabb().center().z;
        mb.tri_mat = mb
            .tris
            .iter()
            .map(|&t| {
                let cz = (mb.verts[t[0]].z + mb.verts[t[1]].z + mb.verts[t[2]].z) / 3.0;
                if cz < mid_z {
                    0u16
                } else {
                    1u16
                }
            })
            .collect();
        let mb_orig_tris = mb.tris.len();
        simplify_planar(&mut mb, 2.0, 1e-4);
        assert!(mb.stats().watertight);
        assert_eq!(mb.used_material_count(), 2);
        assert!(
            mb.tris.len() < mb_orig_tris / 3,
            "multi-material flat box should simplify strongly: {} -> {}",
            mb_orig_tris,
            mb.tris.len()
        );
    }

    #[test]
    fn detect_mesh_format_identifies_glb_stl_and_obj_streams() {
        let mut bx = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut bx, 1e-5);
        fix_normals(&mut bx);
        let asset = AssetState {
            mesh: bx,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let glb = export_glb(&asset, false);
        let stl = export_stl_binary(&asset.mesh);
        let obj = export_obj(&asset);
        assert_eq!(detect_mesh_format(&glb), Some("glb"));
        assert_eq!(detect_mesh_format(&stl), Some("stl"));
        assert_eq!(detect_mesh_format(obj.as_bytes()), Some("obj"));
        assert_eq!(
            detect_mesh_format(b"solid test\nfacet normal 0 0 1\nendsolid\n"),
            Some("stl")
        );
        assert_eq!(detect_mesh_format(b"random garbage"), None);
    }

    #[test]
    fn voxel_remesh_eliminates_self_intersections_and_internal_cavities() {
        // Construct a pathological GenAI soup: two overlapping intersecting solids + an inverted
        // internal trapped cavity + 2 PBR materials!
        let mut s1 = generate_scan_fixture("statue", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut s1, 1e-4);
        fix_normals(&mut s1);
        normalize(&mut s1, Some(1.0), true, true);

        let mut s2 = generate_scan_fixture("crate", 3, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut s2, 1e-4);
        fix_normals(&mut s2);
        for v in &mut s2.verts {
            v.x = v.x * 0.55 + 0.25;
            v.y = v.y * 0.55 + 0.05;
            v.z = (v.z + 0.5) * 0.55 + 0.20;
        }

        // Trapped internal inverted cavity inside s1!
        let mut inner = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut inner, 1e-4);
        for v in &mut inner.verts {
            v.x *= 0.15;
            v.y *= 0.15;
            v.z = v.z * 0.15 + 0.50;
        }
        for t in &mut inner.tris {
            t.swap(1, 2); // inverted normals!
        }

        let mut soup = Mesh::new("genai_soup");
        soup.materials = vec![
            PbrMaterial {
                name: "body_clay".into(),
                ..Default::default()
            },
            PbrMaterial {
                name: "box_metal".into(),
                ..Default::default()
            },
        ];
        for (mid, part) in [(0u16, &s1), (1u16, &s2), (0u16, &inner)] {
            let base = soup.verts.len();
            soup.verts.extend_from_slice(&part.verts);
            for &t in &part.tris {
                soup.tris.push([base + t[0], base + t[1], base + t[2]]);
                soup.tri_mat.push(mid);
            }
        }

        let si_before = TriBvh::build(&soup).count_self_intersections(&soup, 100);
        assert!(
            si_before >= 10,
            "overlapping soup must start with self-intersections, got {si_before}"
        );
        assert_eq!(soup.stats().components, 3);

        // Voxel remesh turns it into a single watertight, 0-self-intersection outer manifold solid!
        voxel_remesh(&mut soup, 48, 2, true);
        let st = soup.stats();
        assert!(
            st.watertight,
            "voxel_remesh must produce watertight mesh: B={} NM={} WC={}",
            st.boundary_edges, st.non_manifold_edges, st.winding_conflicts
        );
        assert_eq!(
            st.components, 1,
            "internal trapped cavity must be erased -> 1 component, got {}",
            st.components
        );
        let si_after = TriBvh::build(&soup).count_self_intersections(&soup, 20);
        assert_eq!(
            si_after, 0,
            "voxel_remesh must eliminate all self-intersections, got {si_after}"
        );
        assert_eq!(
            soup.used_material_count(),
            2,
            "voxel_remesh must preserve multi-material assignments via BVH transfer"
        );
    }

    #[test]
    fn quadrify_recovers_100pct_clean_quads_on_subdivided_crate_and_exports_obj_usda() {
        let mut m = generate_scan_fixture("crate", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.0), true, true);
        let orig_tris = m.tris.len();
        assert_eq!(orig_tris % 2, 0);

        let qr = quadrify_mesh(&m, QuadOptions::default());
        assert_eq!(
            qr.quads.len(),
            orig_tris / 2,
            "subdivided crate should pair 100% into quads"
        );
        assert_eq!(qr.residual_tris.len(), 0);
        assert!((qr.quad_tri_ratio - 1.0).abs() < 1e-9);
        assert!(
            qr.mean_angle_dev_deg < 0.5,
            "expected ~90° corners, got dev={:.2}°",
            qr.mean_angle_dev_deg
        );
        assert!(qr.angle_outliers_pct < 1e-6);
        assert!(qr.mean_dihedral_deg < 0.5);
        assert_eq!(qr.non_manifold_edges, 0);

        let asset = AssetState {
            mesh: m.clone(),
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: Some(Arc::new(qr)),
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };

        let obj = export_obj(&asset);
        let quad_lines = obj
            .lines()
            .filter(|l| l.starts_with("f ") && l.split_whitespace().count() == 5)
            .count();
        let tri_lines = obj
            .lines()
            .filter(|l| l.starts_with("f ") && l.split_whitespace().count() == 4)
            .count();
        assert_eq!(
            quad_lines,
            orig_tris / 2,
            "OBJ must emit native 4-vertex quad faces"
        );
        assert_eq!(tri_lines, 0);
        let rt = parse_obj(&obj, "quad_rt").unwrap();
        assert_eq!(
            rt.tris.len(),
            orig_tris,
            "OBJ quad roundtrip must preserve exact triangle count"
        );
        assert!(
            rt.stats().watertight,
            "re-triangulated quad OBJ must remain watertight"
        );

        let usda = export_usda(&asset, 1.0);
        assert!(
            usda.contains("uniform token subdivisionScheme = \"catmullClark\""),
            "quadrified USDA must enable Catmull-Clark OpenSubdiv"
        );
        assert!(
            usda.contains("int[] faceVertexCounts = [4, 4,"),
            "USDA must emit native quad faceVertexCounts"
        );
        assert!(
            !usda.contains("faceVertexCounts = [3"),
            "pure quad mesh should have no triangle counts in Visual"
        );
        // Subdivided sharp cube must chain its 90° edges into exact 12 OpenSubdiv crease chains (1 per cube edge)!
        let parse_usda_ints = |src: &str, prefix: &str| -> Vec<usize> {
            let ln = src
                .lines()
                .find(|l| l.trim_start().starts_with(prefix))
                .expect("expected USDA int[] attribute");
            ln.rsplit_once('[')
                .unwrap()
                .1
                .split(']')
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.trim().parse::<usize>().unwrap())
                .collect()
        };
        let parse_usda_floats = |src: &str, prefix: &str| -> Vec<f64> {
            let ln = src
                .lines()
                .find(|l| l.trim_start().starts_with(prefix))
                .expect("expected USDA float[] attribute");
            ln.rsplit_once('[')
                .unwrap()
                .1
                .split(']')
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.trim().parse::<f64>().unwrap())
                .collect()
        };
        let cl_vals = parse_usda_ints(&usda, "int[] creaseLengths = [");
        let ci_vals = parse_usda_ints(&usda, "int[] creaseIndices = [");
        let cs_vals = parse_usda_floats(&usda, "float[] creaseSharpnesses = [");
        assert_eq!(cl_vals.len(), 12, "cube must chain into 12 geometric edge creases");
        assert_eq!(cl_vals.iter().sum::<usize>(), ci_vals.len(), "sum(creaseLengths) must equal creaseIndices.len()");
        assert_eq!(cs_vals.len(), cl_vals.len(), "creaseSharpnesses.len() must equal creaseLengths.len()");
        assert!(cs_vals.iter().all(|&s| (s - 10.0).abs() < 1e-6));
    }

    #[test]
    fn quadrify_respects_uv_seams_materials_and_parts_and_handles_organic_meshes() {
        // Multi-part, multi-material, UV-packed assembly
        let mut c1 = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut c1, 1e-4);
        fix_normals(&mut c1);
        let mut c2 = c1.clone();
        for v in &mut c2.verts {
            v.x += 1.0; // touching face-to-face along x!
        }

        let mut asm = Mesh::new("asm");
        asm.materials = vec![
            PbrMaterial {
                name: "steel".into(),
                ..Default::default()
            },
            PbrMaterial {
                name: "brass".into(),
                ..Default::default()
            },
        ];
        asm.part_names = vec!["left_box".into(), "right_box".into()];
        for (pid, part) in [(0u16, &c1), (1u16, &c2)] {
            let base = asm.verts.len();
            asm.verts.extend_from_slice(&part.verts);
            for &t in &part.tris {
                asm.tris.push([base + t[0], base + t[1], base + t[2]]);
                asm.tri_mat.push(pid);
                asm.tri_part.push(pid);
            }
        }
        unwrap_and_pack_uvs(&mut asm, 45.0, 0.01);
        let qr = quadrify_mesh(&asm, QuadOptions::default());
        assert_eq!(qr.non_manifold_edges, 0);
        assert!(
            qr.quad_tri_ratio >= 0.99,
            "expected ~100% quad pairing on 2-part boxes, got {:.3}",
            qr.quad_tri_ratio
        );
        for q in &qr.quads {
            assert_eq!(asm.tri_part[q.src_tris[0]], asm.tri_part[q.src_tris[1]]);
            assert_eq!(asm.tri_mat[q.src_tris[0]], asm.tri_mat[q.src_tris[1]]);
        }

        let asset = AssetState {
            mesh: asm.clone(),
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: Some(Arc::new(qr)),
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };
        let obj = export_obj(&asset);
        assert!(obj.contains("o left_box") && obj.contains("o right_box"));
        assert!(obj.contains("usemtl steel") && obj.contains("usemtl brass"));
        let quad_uv_lines = obj
            .lines()
            .filter(|l| l.starts_with("f ") && l.contains('/') && l.split_whitespace().count() == 5)
            .count();
        assert_eq!(quad_uv_lines, asm.tris.len() / 2);
        let rt = parse_obj(&obj, "asm_rt").unwrap();
        assert_eq!(rt.tris.len(), asm.tris.len());
        assert!(rt.has_uvs());
        assert_eq!(rt.used_part_count(), 2);

        let usda = export_usda(&asset, 1.0);
        assert!(
            usda.contains("def Xform \"left_box\"") && usda.contains("def Xform \"right_box\"")
        );
        assert!(usda.contains("int[] faceVertexCounts = [4, 4,"));
        assert!(usda.contains("texCoord2f[] primvars:st = ["));

        // Organic / curved fixtures (statue + arch)
        for kind in ["statue", "arch"] {
            let mut m = generate_scan_fixture(kind, 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
            weld(&mut m, 1e-4);
            fix_normals(&mut m);
            normalize(&mut m, Some(1.8), true, true);
            let q = quadrify_mesh(&m, QuadOptions::default());
            assert_eq!(
                q.non_manifold_edges, 0,
                "{kind} must have 0 non-manifold edges"
            );
            assert!(
                q.quad_tri_ratio >= 0.70,
                "{kind} quad_ratio too low: {:.3}",
                q.quad_tri_ratio
            );
            assert!(
                q.angle_outliers_pct <= 5.0,
                "{kind} AngOut% too high: {:.2}%",
                q.angle_outliers_pct
            );
        }
    }

    #[test]
    fn quadrify_augmenting_path_recovers_full_matching_on_4_tri_strip() {
        // 4 planar triangles in a strip where middle pair (t1, t2) is slightly more square than
        // outer pairs, tempting naive greedy to pick (t1, t2) and leave t0 & t3 stranded.
        // Leaf peeling + augmenting path optimization must recover 2 quads (100% paired).
        let mut m = Mesh::new("strip");
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0), // 0
            Vec3::new(1.0, 0.0, 0.0), // 1
            Vec3::new(2.0, 0.0, 0.0), // 2
            Vec3::new(0.1, 1.0, 0.0), // 3
            Vec3::new(1.0, 1.0, 0.0), // 4
            Vec3::new(1.9, 1.0, 0.0), // 5
        ];
        // t0=(0,1,3), t1=(1,4,3), t2=(1,2,4), t3=(2,5,4)
        m.tris = vec![[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]];
        let qr = quadrify_mesh(&m, QuadOptions::default());
        assert_eq!(
            qr.quads.len(),
            2,
            "4-tri strip must match into 2 quads, got {}",
            qr.quads.len()
        );
        assert_eq!(qr.residual_tris.len(), 0);
        assert_eq!(qr.non_manifold_edges, 0);
    }

    #[test]
    fn local_remesh_sphere_locks_k_preserves_uvs_and_achieves_100pct_ic() {
        let mut m = generate_scan_fixture("statue", 6, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.8), true, true);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        m.colors = m
            .verts
            .iter()
            .map(|v| {
                [
                    (v.x + 0.5) as f32,
                    (v.y + 0.5) as f32,
                    (v.z / 1.8) as f32,
                    1.0,
                ]
            })
            .collect();

        // Snapshot faces & vertices far below z = 1.0 (guaranteed strictly inside K for sphere at z=1.55, r=0.28)
        let orig_verts = m.verts.clone();
        let orig_colors = m.colors.clone();
        let k_tris_snap: Vec<([usize; 3], [crate::math::Vec2; 3])> = m
            .tris
            .iter()
            .enumerate()
            .filter(|&(_, &t)| {
                m.verts[t[0]].z < 0.8 && m.verts[t[1]].z < 0.8 && m.verts[t[2]].z < 0.8
            })
            .map(|(ti, &t)| (t, m.uvs[ti]))
            .collect();
        assert!(k_tris_snap.len() > 80, "expected large protected K region");

        let rep = local_remesh(
            &mut m,
            &LocalRemeshOptions {
                selection: LocalSelection::Sphere {
                    center: Vec3::new(0.0, 0.0, 1.55),
                    radius: 0.28,
                },
                rings: 1,
                iters: 3,
                density: 1.8,
                ..Default::default()
            },
        );

        assert!(
            (rep.interface_completeness_pct - 100.0).abs() < 1e-6,
            "IC% must be 100%, got {:.2}%",
            rep.interface_completeness_pct
        );
        assert!(
            rep.interface_edges > 0,
            "expected non-empty seam between K and U"
        );
        assert!(rep.protected_faces >= k_tris_snap.len());
        assert!(
            rep.edited_faces_after > rep.band_faces + rep.interior_faces_before,
            "density=1.8 should locally refine U"
        );
        assert!(m.has_uvs(), "local_remesh must preserve UVs");
        assert!(m.has_colors(), "local_remesh must preserve vertex colors");
        let st = m.stats();
        assert!(
            st.watertight,
            "local_remesh must preserve watertightness: B={} NM={} WC={}",
            st.boundary_edges, st.non_manifold_edges, st.winding_conflicts
        );

        // Verify EVERY protected K triangle & vertex is bit-for-bit untouched (positions, UVs, colors)!
        for &(kt, kuv) in &k_tris_snap {
            let pos = m
                .tris
                .iter()
                .position(|&t| t == kt)
                .expect("protected K triangle must remain intact");
            for c in 0..3 {
                assert_eq!(m.verts[kt[c]].x, orig_verts[kt[c]].x);
                assert_eq!(m.verts[kt[c]].y, orig_verts[kt[c]].y);
                assert_eq!(m.verts[kt[c]].z, orig_verts[kt[c]].z);
                assert_eq!(m.colors[kt[c]], orig_colors[kt[c]]);
                assert_eq!(m.uvs[pos][c].x, kuv[c].x);
                assert_eq!(m.uvs[pos][c].y, kuv[c].y);
            }
        }
    }

    #[test]
    fn local_remesh_holes_and_self_intersection_repair_preserve_k() {
        // 1. Local hole cap + refinement without touching K
        let mut m = generate_scan_fixture("statue", 6, 0.004, 3, 2, 0.1, 1.0).unwrap();
        weld(&mut m, 1e-4);
        prune_components(&mut m, Some(1), 0.01);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.8), true, true);
        assert!(!m.stats().watertight, "fixture must start with open holes");

        let rep = local_remesh(
            &mut m,
            &LocalRemeshOptions {
                selection: LocalSelection::Holes,
                rings: 1,
                iters: 3,
                fill_open_holes: true,
                ..Default::default()
            },
        );
        assert!(
            rep.holes_filled >= 3,
            "expected >=3 holes filled, got {}",
            rep.holes_filled
        );
        assert!((rep.interface_completeness_pct - 100.0).abs() < 1e-6);
        assert!(
            rep.protected_faces > 150,
            "majority of statue must remain locked in K, got {}",
            rep.protected_faces
        );
        let st = m.stats();
        assert!(
            st.watertight,
            "hole-repaired mesh must be watertight: B={} NM={} WC={}",
            st.boundary_edges, st.non_manifold_edges, st.winding_conflicts
        );

        // 2. Localized self-intersection poke on a subdivided crate -> untangled locally while K stays locked!
        let mut box_m = generate_scan_fixture("crate", 6, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut box_m, 1e-4);
        fix_normals(&mut box_m);
        normalize(&mut box_m, Some(1.0), true, true);
        // Find vertex closest to center of top face (0, 0, 1.0) and poke it deep down through the bottom!
        let top_vi = box_m
            .verts
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (**a - Vec3::new(0.0, 0.0, 1.0)).len_sq();
                let db = (**b - Vec3::new(0.0, 0.0, 1.0)).len_sq();
                da.partial_cmp(&db).unwrap()
            })
            .unwrap()
            .0;
        box_m.verts[top_vi] = Vec3::new(0.08, 0.05, -0.35); // pierces strictly through bottom face triangles!
        let si_before = TriBvh::build(&box_m).count_self_intersections(&box_m, 100);
        assert!(si_before > 0, "poked spike must create self-intersections");

        let si_rep = local_remesh(
            &mut box_m,
            &LocalRemeshOptions {
                selection: LocalSelection::SelfIntersections,
                rings: 1,
                iters: 6,
                smooth: 0.6,
                project: true,
                ..Default::default()
            },
        );
        let si_after = TriBvh::build(&box_m).count_self_intersections(&box_m, 100);
        assert_eq!(si_after, 0, "localized self-intersection spike should untangle to 0, got {si_after} (was {si_before})");
        assert!((si_rep.interface_completeness_pct - 100.0).abs() < 1e-6);
        assert!(
            si_rep.protected_faces > 200,
            "untouched box faces must remain frozen in K"
        );
        let bst = box_m.stats();
        assert!(
            bst.watertight,
            "untangled box must be watertight: B={} NM={} WC={} degen={}",
            bst.boundary_edges, bst.non_manifold_edges, bst.winding_conflicts, bst.degenerate_tris
        );
    }

    #[test]
    fn subdivide_loop_shrinkage_compensation_preserves_volume_vertices_creases_and_uvs() {
        // 1. Compare classic Loop vs Deng & Ma shrinkage-compensated Loop on curved organic statue
        let mut base = generate_scan_fixture("statue", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut base, 1e-4);
        fix_normals(&mut base);
        normalize(&mut base, Some(1.8), true, true);
        unwrap_and_pack_uvs(&mut base, 45.0, 0.01);
        base.colors = vec![[0.8, 0.5, 0.2, 1.0]; base.verts.len()];
        base.materials = vec![PbrMaterial {
            name: "clay".into(),
            ..Default::default()
        }];
        base.tri_mat = vec![0u16; base.tris.len()];
        let orig_tris = base.tris.len();

        let mut classic = base.clone();
        let rep_classic = subdivide_loop(
            &mut classic,
            SubdivOptions {
                levels: 2,
                compensate: false,
                crease_angle_deg: None,
                wpi_iters: 12,
            },
        );

        let mut comp = base.clone();
        let rep_comp = subdivide_loop(
            &mut comp,
            SubdivOptions {
                levels: 2,
                compensate: true,
                crease_angle_deg: None,
                wpi_iters: 12,
            },
        );

        assert_eq!(comp.tris.len(), orig_tris * 16);
        assert!(
            comp.stats().watertight,
            "subdivided mesh must remain watertight"
        );
        assert!(comp.has_uvs(), "subdivide_loop must preserve UVs");
        assert!(
            comp.has_colors(),
            "subdivide_loop must preserve vertex colors"
        );
        assert!(
            comp.has_materials(),
            "subdivide_loop must preserve materials"
        );
        assert!(
            rep_comp.limit_residual < 1e-4,
            "WPI limit residual too large: {:.6}",
            rep_comp.limit_residual
        );
        assert!(
            rep_comp.mean_orig_disp < rep_classic.mean_orig_disp * 0.25,
            "compensated Loop must dramatically reduce vertex shrinkage: comp={:.5} vs classic={:.5}",
            rep_comp.mean_orig_disp, rep_classic.mean_orig_disp
        );
        // Bounding-box / silhouette height preservation (classic Loop contracts; compensated Loop preserves height)
        let classic_h_err = (classic.aabb().size().z - 1.8).abs();
        let comp_h_err = (comp.aabb().size().z - 1.8).abs();
        assert!(
            comp_h_err < classic_h_err * 0.35,
            "compensated Loop must preserve height/silhouette: comp_h_err={:.4}m vs classic_h_err={:.4}m",
            comp_h_err, classic_h_err
        );
        assert!(
            rep_classic.volume_after < rep_classic.volume_before * 0.92,
            "classic Loop should exhibit noticeable volume contraction"
        );
        assert!(
            rep_comp.volume_after >= rep_comp.volume_before * 0.98,
            "compensated Loop must eliminate volume contraction: before={:.4} after={:.4}",
            rep_comp.volume_before,
            rep_comp.volume_after
        );

        // 2. Sharp CAD crease preservation (`crease_angle_deg = Some(45.0)`) on a sharp cube!
        let mut cube = generate_scan_fixture("crate", 1, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut cube, 1e-4);
        fix_normals(&mut cube);
        normalize(&mut cube, Some(1.0), true, true);
        let cube_orig_tris = cube.tris.len();
        let c_rep = subdivide_loop(
            &mut cube,
            SubdivOptions {
                levels: 2,
                compensate: true,
                crease_angle_deg: Some(45.0),
                wpi_iters: 12,
            },
        );
        assert!(cube.stats().watertight);
        assert_eq!(cube.tris.len(), cube_orig_tris * 16);
        assert!(
            (c_rep.volume_after - c_rep.volume_before).abs() < 1e-4,
            "creased cube subdivision must preserve exact volume: before={:.5} after={:.5}",
            c_rep.volume_before,
            c_rep.volume_after
        );
    }

    #[test]
    fn kiln_appendix_a3_topology_metrics_valence_small_loops_and_zero_faces() {
        // 1. Clean subdivided icosphere-like / statue mesh -> small_loops == 0, zf == 0%, low val_irr
        let mut clean = generate_scan_fixture("statue", 6, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut clean, 1e-4);
        fix_normals(&mut clean);
        subdivide_loop(
            &mut clean,
            SubdivOptions {
                levels: 1,
                compensate: true,
                crease_angle_deg: None,
                wpi_iters: 8,
            },
        );
        let st_clean = clean.stats();
        assert_eq!(st_clean.small_loops, 0);
        assert_eq!(st_clean.small_loops_per_1k, 0.0);
        assert_eq!(st_clean.zero_area_tris, 0);
        assert_eq!(st_clean.zero_face_pct, 0.0);
        assert!(
            st_clean.valence_irregularity < 0.25,
            "subdivided mesh should have low valence irregularity: {:.3}",
            st_clean.valence_irregularity
        );

        // 2. Mesh with 3 small holes (3-edge / 4-edge open loops) + 2 injected zero-area degenerate triangles
        let mut bad = generate_scan_fixture("statue", 6, 0.0, 3, 0, 0.0, 1.0).unwrap();
        weld(&mut bad, 1e-4);
        fix_normals(&mut bad);
        // Inject 2 collinear zero-area triangles (area == 0 < 1e-12)
        let v0 = bad.verts.len();
        bad.verts.push(Vec3::new(0.0, 0.0, 0.0));
        bad.verts.push(Vec3::new(1.0, 0.0, 0.0));
        bad.verts.push(Vec3::new(2.0, 0.0, 0.0));
        bad.tris.push([v0, v0 + 1, v0 + 2]);
        bad.tris.push([v0, v0 + 2, v0 + 1]);

        let st_bad = bad.stats();
        assert!(
            st_bad.small_loops >= 3,
            "expected >=3 small boundary loops, got {}",
            st_bad.small_loops
        );
        assert!(
            st_bad.small_loops_per_1k > 5.0,
            "expected noticeable SL/1k, got {:.2}",
            st_bad.small_loops_per_1k
        );
        assert_eq!(st_bad.zero_area_tris, 2);
        assert!(st_bad.zero_face_pct > 0.1 && st_bad.zero_face_pct < 2.0);
    }

    #[test]
    fn formtaste_stabilize_repairs_overhanging_cantilever_preserving_volume_and_base() {
        // Build an unstable leaning pillar with a real flat resting foot: upper mass sheared +0.65m in X.
        let mut pillar = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut pillar, 1e-4);
        fix_normals(&mut pillar);
        normalize(&mut pillar, Some(1.6), true, true);
        flatten_base(&mut pillar, 0.08, None);
        let z_min_before = pillar.aabb().min.z;
        for v in &mut pillar.verts {
            let t = ((v.z - z_min_before) / 1.5).clamp(0.0, 1.0);
            if t > 0.06 {
                v.x += 1.20 * (t - 0.06).powf(1.2);
            }
        }
        let pr_before = compute_physics_report(&pillar, Some(1000.0), None);
        assert!(
            !pr_before.stable,
            "leaning pillar must start unstable, margin={}",
            pr_before.support_margin
        );
        assert!(
            pr_before.tip_angle_deg < -5.0,
            "expected negative tip angle, got {}",
            pr_before.tip_angle_deg
        );

        let sr = stabilize_mesh(&mut pillar, StabilizeOptions::default());
        assert!(
            sr.stable_after,
            "stabilize_mesh must make leaning pillar stable: margin={}",
            sr.margin_after
        );
        assert!(
            sr.margin_after > 0.02,
            "expected positive support margin, got {}",
            sr.margin_after
        );
        assert!(
            sr.tip_angle_after_deg > 2.0,
            "expected positive tip angle, got {}",
            sr.tip_angle_after_deg
        );
        assert!(
            sr.volume_rel_delta < 1e-3,
            "stabilize_mesh must preserve volume: rel_delta={}",
            sr.volume_rel_delta
        );
        assert!(
            pillar.stats().watertight,
            "stabilize_mesh must preserve watertightness"
        );
        assert!(
            (pillar.aabb().min.z - z_min_before).abs() < 1e-6,
            "base grounding z_min must stay invariant"
        );
    }

    #[test]
    fn formtaste_fair_smooths_ripples_preserves_volume_and_protects_cad_creases() {
        // 1. Subdivided curved statue with injected sinusoidal surface ripples -> fair() slashes panel RMS
        //    while preserving watertightness, UVs, grounding, and signed volume (< 0.5% drift)!
        let mut noisy = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut noisy, 1e-4);
        fix_normals(&mut noisy);
        normalize(&mut noisy, Some(1.8), true, true);
        subdivide_loop(
            &mut noisy,
            SubdivOptions {
                levels: 1,
                compensate: true,
                crease_angle_deg: None,
                wpi_iters: 8,
            },
        );
        unwrap_and_pack_uvs(&mut noisy, 45.0, 0.01);
        let z_min_before = noisy.aabb().min.z;
        let vn = crate::form::vertex_normals_area_weighted(&noisy.verts, &noisy.tris);
        for (i, v) in noisy.verts.iter_mut().enumerate() {
            if v.z > z_min_before + 0.15 {
                let rip = 0.012 * (v.x * 26.0 + v.y * 22.0 + v.z * 28.0).sin();
                *v = *v + vn[i] * rip;
            }
        }

        let fr = fair_mesh(&mut noisy, FairOptions::default());
        assert!(fr.iters_applied >= 1);
        assert!(
            fr.panel_rms_after_deg < fr.panel_rms_before_deg * 0.70,
            "fair_mesh must strongly reduce surface-ripple dihedral RMS: before={:.2}° after={:.2}°",
            fr.panel_rms_before_deg, fr.panel_rms_after_deg
        );
        assert!(
            fr.volume_rel_delta < 0.005,
            "volume drift must stay < 0.5%, got {:.4}%",
            fr.volume_rel_delta * 100.0
        );
        assert!(
            noisy.stats().watertight,
            "fair_mesh must preserve watertightness"
        );
        assert!(noisy.has_uvs(), "fair_mesh must preserve UVs");
        assert!(
            (noisy.aabb().min.z - z_min_before).abs() < 1e-5,
            "pin_base must keep mesh grounded"
        );

        // 2. Clean subdivided CAD crate: C0 crease protection keeps 90° edges & bbox razor-sharp!
        let mut cad = generate_scan_fixture("crate", 3, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut cad, 1e-4);
        fix_normals(&mut cad);
        normalize(&mut cad, Some(1.0), true, true);
        let bb_before = cad.aabb();
        let cfr = fair_mesh(
            &mut cad,
            FairOptions {
                crease_deg: Some(60.0),
                ..Default::default()
            },
        );
        let bb_after = cad.aabb();
        assert!(
            cfr.panel_rms_after_deg < 0.05,
            "flat CAD crate should remain dead-flat, got {:.3}°",
            cfr.panel_rms_after_deg
        );
        assert!(
            (bb_after.size() - bb_before.size()).len() < 1e-6,
            "creased CAD box bounds must stay exact"
        );
        assert!(
            cfr.volume_rel_delta < 1e-5,
            "creased CAD box volume must stay exact, got {:.6}",
            cfr.volume_rel_delta
        );
    }

    #[test]
    fn formtaste_tier0_audit_contact_graph_floating_parts_split_si_and_symmetry() {
        // 1. Clean touching 2-part assembly: 2 components -> 1 contact island, 0 floating parts, ~0 sym_err!
        let mut base = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut base, 1e-4);
        fix_normals(&mut base);
        normalize(&mut base, Some(1.0), true, true);

        let mut lid = base.clone();
        for v in &mut lid.verts {
            v.x *= 0.6;
            v.y *= 0.6;
            v.z = v.z * 0.2 + 1.0; // rests flush at z = 1.0
        }
        let mut asm = Mesh::new("touching_asm");
        for part in [&base, &lid] {
            let off = asm.verts.len();
            asm.verts.extend_from_slice(&part.verts);
            for &t in &part.tris {
                asm.tris.push([off + t[0], off + t[1], off + t[2]]);
            }
        }
        let ar_clean = audit_mesh(&asm, AuditOptions::default());
        assert_eq!(ar_clean.num_components, 2);
        assert_eq!(
            ar_clean.contact_islands, 1,
            "touching multi-part assembly must form 1 contact island"
        );
        assert_eq!(ar_clean.floating_parts, 0);
        assert_eq!(ar_clean.within_intersections, 0);
        assert!(
            ar_clean.panel_rms_deg < 0.1,
            "flat CAD assembly must have ~0° panel RMS, got {:.3}°",
            ar_clean.panel_rms_deg
        );
        assert!(
            ar_clean.sym_err < 0.005,
            "symmetric assembly must have ~0 sym_err, got {:.5}",
            ar_clean.sym_err
        );

        // 2. Add a 0.05%-volume micro-floater AND a macro detached pod (>3% vol) -> 3 islands, 1 micro + 1 macro!
        let mut with_floaters = asm.clone();
        let mut micro = generate_scan_fixture("crate", 1, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut micro, 1e-4);
        fix_normals(&mut micro);
        normalize(&mut micro, Some(0.08), true, true); // volume ~0.0005 vs ~1.07 total (<0.5%!)
        for v in &mut micro.verts {
            v.x += 1.2;
            v.z += 0.5;
        }
        let mut macro_pod = generate_scan_fixture("crate", 1, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut macro_pod, 1e-4);
        fix_normals(&mut macro_pod);
        normalize(&mut macro_pod, Some(0.45), true, true); // volume ~0.09 (>5%!)
        for v in &mut macro_pod.verts {
            v.x -= 1.4;
            v.y += 0.9;
            v.z += 0.3;
        }
        for part in [&micro, &macro_pod] {
            let off = with_floaters.verts.len();
            with_floaters.verts.extend_from_slice(&part.verts);
            for &t in &part.tris {
                with_floaters
                    .tris
                    .push([off + t[0], off + t[1], off + t[2]]);
            }
        }
        let ar_flt = audit_mesh(&with_floaters, AuditOptions::default());
        assert_eq!(ar_flt.num_components, 4);
        assert_eq!(ar_flt.contact_islands, 3);
        assert_eq!(ar_flt.floating_parts, 2);
        assert_eq!(ar_flt.macro_disconnected_count, 1);
        assert_eq!(ar_flt.micro_floating_count, 1);
        assert!(
            ar_flt.min_floating_gap > 0.2,
            "expected clear gap to main island, got {:.4}",
            ar_flt.min_floating_gap
        );
        assert!(
            ar_flt.sym_err > 0.02,
            "asymmetric floating pods should increase sym_err, got {:.4}",
            ar_flt.sym_err
        );

        // 3. Cross-component interpenetrating slab -> cross_intersections > 0, within_intersections == 0, 1 island!
        let mut cross_asm = base.clone();
        let mut slab = generate_scan_fixture("crate", 2, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut slab, 1e-4);
        fix_normals(&mut slab);
        normalize(&mut slab, Some(0.3), true, true);
        for v in &mut slab.verts {
            v.x *= 5.0; // pierces cleanly through `base`
            v.z += 0.35;
        }
        let off = cross_asm.verts.len();
        cross_asm.verts.extend_from_slice(&slab.verts);
        for &t in &slab.tris {
            cross_asm.tris.push([off + t[0], off + t[1], off + t[2]]);
        }
        let ar_cross = audit_mesh(&cross_asm, AuditOptions::default());
        assert_eq!(
            ar_cross.within_intersections, 0,
            "neither component self-intersects internally"
        );
        assert!(
            ar_cross.cross_intersections > 0,
            "piercing slab must trigger cross_intersections"
        );
        assert_eq!(
            ar_cross.contact_islands, 1,
            "interpenetrating parts link in contact graph"
        );

        // 4. Upgraded Warm Studio Clay PNG + Zebra Diagnostic PNG both decode with rich contrast!
        let asset = AssetState {
            mesh: asm,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: Some(Arc::new(ar_clean)),
            fair_report: None,
            stabilize_report: None,
        };
        let studio = export_studio_png(&asset, 320, 240);
        let zebra = export_zebra_png(&asset, 320, 240);
        let ds = decode_png(&studio).expect("studio PNG must decode");
        let dz = decode_png(&zebra).expect("zebra PNG must decode");
        assert_eq!((ds.width, ds.height), (320, 240));
        assert_eq!((dz.width, dz.height), (320, 240));
        let max_luma_z = dz
            .rgba
            .chunks_exact(4)
            .map(|p| p[0].max(p[1]).max(p[2]))
            .max()
            .unwrap_or(0);
        assert!(
            max_luma_z > 140,
            "zebra lens should produce bright contrast highlights, got max={max_luma_z}"
        );
    }

    #[test]
    fn simd_ao_policy_matches_scalar_bit_exact() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..256 {
            let mut xq = [0i8; 16];
            for slot in &mut xq {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *slot = ((seed >> 56) as i8).clamp(-127, 127);
            }
            let simd = crate::ao_policy::predict_sdf_ao_quantized(&xq);
            let scalar = crate::ao_policy::predict_sdf_ao_scalar(&xq);
            assert!(
                (simd - scalar).abs() < 1e-12,
                "SIMD AO mismatch vs scalar: simd={simd} scalar={scalar} xq={xq:?}"
            );
        }
    }

    #[test]
    fn bvh4_simd_ray_and_closest_point_match_bruteforce_including_far_origin() {
        let mut m = generate_scan_fixture("statue", 7, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        let shift = Vec3::new(50_000.0, -30_000.0, 12_000.0);
        for v in &mut m.verts {
            *v = *v + shift;
        }
        let bvh = TriBvh::build(&m);
        let bb = m.aabb();
        let center = (bb.min + bb.max) * 0.5;
        let sz = bb.size();

        // 1) Closest-point check vs brute force
        for i in 0..24 {
            let a = i as f64 * 0.43;
            let p = center
                + Vec3::new(
                    a.cos() * sz.x * 0.7,
                    a.sin() * sz.y * 0.7,
                    (a * 1.7).sin() * sz.z * 0.6,
                );
            let (_, _, _, _, bvh_d2) = bvh.closest_point_bary(p).expect("bvh4 closest point");
            let mut bf_d2 = f64::INFINITY;
            for &t in &m.tris {
                let (q, _, _, _) =
                    crate::bvh::closest_pt_on_tri(p, m.verts[t[0]], m.verts[t[1]], m.verts[t[2]]);
                bf_d2 = bf_d2.min((q - p).len_sq());
            }
            assert!(
                (bvh_d2 - bf_d2).abs() < 1e-7 * (1.0 + bf_d2),
                "BVH4 closest_point mismatch at far origin: bvh={bvh_d2} bf={bf_d2}"
            );
        }

        // 2) Raycast & any_hit consistency on rays piercing the shifted mesh
        let mut hits = 0usize;
        for i in 0..32 {
            let a = i as f64 * 0.37;
            let orig = center
                + Vec3::new(
                    a.cos() * sz.x * 1.5,
                    a.sin() * sz.y * 1.5,
                    (a * 0.9).sin() * sz.z * 0.3,
                );
            let dir = (center - orig).norm();
            let rh = bvh.ray_hit_bary(orig, dir, 1e-4, 100.0);
            let ah = bvh.any_hit(orig, dir, 1e-4, 100.0);
            assert_eq!(rh.is_some(), ah, "any_hit and ray_hit_bary must agree");
            if let Some((t, _, _, bary)) = rh {
                hits += 1;
                let bsum = bary[0] + bary[1] + bary[2];
                assert!((bsum - 1.0).abs() < 1e-5, "barycentrics sum={bsum}");
                assert!(t > 0.0 && t < 100.0);
            }
        }
        assert!(
            hits >= 20,
            "expected most center-aimed rays to hit shifted statue, got {hits}"
        );
    }

    #[test]
    fn usdz_64_byte_aligned_zip_and_pbr_textures_valid() {
        let mut m = generate_scan_fixture("arch", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.0), true, true);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        let br = bake_pbr_maps(&m, &m, 128, 16).expect("bake must succeed");
        let hr = decompose_convex_hulls(&m, 4, 0.08, 32);
        let asset = AssetState {
            mesh: m,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: Some(Arc::new(hr)),
            uv_report: None,
            bake_report: Some(Arc::new(br)),
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };

        let usdz = crate::io::export_usdz(&asset, 1.0);
        assert!(usdz.len() > 512, "USDZ bundle too small");
        assert_eq!(
            &usdz[0..4],
            &[0x50, 0x4B, 0x03, 0x04],
            "must start with ZIP local file header"
        );

        // Parse every local file header and verify 64-byte payload alignment & STORE method
        let mut off = 0usize;
        let mut names = Vec::new();
        while off + 30 <= usdz.len() && &usdz[off..off + 4] == &[0x50, 0x4B, 0x03, 0x04] {
            let method = u16::from_le_bytes([usdz[off + 8], usdz[off + 9]]);
            let comp_sz = u32::from_le_bytes([
                usdz[off + 18],
                usdz[off + 19],
                usdz[off + 20],
                usdz[off + 21],
            ]) as usize;
            let uncomp_sz = u32::from_le_bytes([
                usdz[off + 22],
                usdz[off + 23],
                usdz[off + 24],
                usdz[off + 25],
            ]) as usize;
            let name_len = u16::from_le_bytes([usdz[off + 26], usdz[off + 27]]) as usize;
            let extra_len = u16::from_le_bytes([usdz[off + 28], usdz[off + 29]]) as usize;
            assert_eq!(method, 0, "USDZ must use uncompressed STORE (method 0)");
            assert_eq!(comp_sz, uncomp_sz, "STORE sizes must match");
            let name = std::str::from_utf8(&usdz[off + 30..off + 30 + name_len])
                .unwrap()
                .to_string();
            let payload_off = off + 30 + name_len + extra_len;
            assert_eq!(
                payload_off % 64,
                0,
                "USDZ entry '{name}' payload offset {payload_off} must be 64-byte aligned"
            );
            let payload = &usdz[payload_off..payload_off + comp_sz];
            if name.ends_with(".png") {
                assert_eq!(
                    &payload[0..8],
                    &[137, 80, 78, 71, 13, 10, 26, 10],
                    "embedded PNG header invalid"
                );
                let dec = decode_png(payload).expect("embedded PNG must decode");
                assert_eq!((dec.width, dec.height), (128, 128));
            } else if name == "asset.usda" {
                let txt = std::str::from_utf8(payload).unwrap();
                assert!(txt.contains("UsdPreviewSurface"));
                assert!(txt.contains("UsdUVTexture"));
                assert!(txt.contains("@textures/normal.png@"));
                assert!(txt.contains("PhysicsMassAPI"));
                assert!(txt.contains("PhysicsMeshCollisionAPI"));
            }
            names.push(name);
            off = payload_off + comp_sz;
        }
        assert_eq!(
            names.first().map(|s| s.as_str()),
            Some("asset.usda"),
            "USDZ entry 0 must be asset.usda"
        );
        assert!(names.iter().any(|n| n == "textures/normal.png"));
        assert!(names
            .iter()
            .any(|n| n == "textures/orm.png" || n == "textures/ao.png"));
        // Central directory header follows local entries, ending with EOCD signature
        assert_eq!(
            &usdz[off..off + 4],
            &[0x50, 0x4B, 0x01, 0x02],
            "central directory signature expected"
        );
        assert_eq!(
            &usdz[usdz.len() - 22..usdz.len() - 18],
            &[0x50, 0x4B, 0x05, 0x06],
            "EOCD signature expected"
        );
    }

    #[test]
    fn glb_khr_mesh_quantization_shrinks_geometry_and_roundtrips() {
        let mut m = generate_scan_fixture("statue", 6, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.8), true, true);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        let orig_tris = m.tris.len();
        let orig_bb = m.aabb();

        let asset = AssetState {
            mesh: m,
            high_mesh: None,
            lods: Arc::new(Vec::new()),
            hull_report: None,
            uv_report: None,
            bake_report: None,
            physics_report: None,
            quad_report: None,
            local_report: None,
            audit_report: None,
            fair_report: None,
            stabilize_report: None,
        };

        let raw_glb = export_glb(&asset, false);
        let q_glb = crate::io::export_glb_quantized(&asset, false);
        let ratio = raw_glb.len() as f64 / q_glb.len() as f64;
        assert!(
            ratio >= 2.0,
            "KHR_mesh_quantization should shrink geometry GLB >=2.0x, got {ratio:.2}x (raw={}B vs q={}B)",
            raw_glb.len(),
            q_glb.len()
        );
        let q_txt = String::from_utf8_lossy(&q_glb);
        assert!(q_txt.contains("KHR_mesh_quantization"));
        assert!(q_txt.contains(r#""componentType":5122"#));
        assert!(q_txt.contains(r#""componentType":5120"#));

        // Round-trip quantized GLB back through parse_glb
        let mut reloaded =
            crate::io::parse_glb(&q_glb, "statue_q").expect("quantized GLB must reload");
        weld(&mut reloaded, 1e-4);
        assert_eq!(reloaded.tris.len(), orig_tris);
        let r_bb = reloaded.aabb();
        assert!(
            (r_bb.min - orig_bb.min).len() < 2e-3,
            "min bbox drift too large"
        );
        assert!(
            (r_bb.max - orig_bb.max).len() < 2e-3,
            "max bbox drift too large"
        );
        assert!(reloaded.has_uvs(), "quantized UVs must round-trip");
    }

    #[test]
    fn quadrify_field_aligned_retopo_and_all_quads_produce_clean_manifold_quads() {
        let mut m = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.6), true, true);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);

        // 1) Field-aligned retopo without midpoint split
        let mut m_retopo = m.clone();
        let qr_retopo = crate::quad::quadrify_retopo(
            &mut m_retopo,
            crate::quad::QuadOptions {
                retopo: true,
                all_quads: false,
                ..Default::default()
            },
        );
        assert!(
            qr_retopo.quad_tri_ratio >= 0.70,
            "expected >=70% quad pairing after retopo, got {:.2}",
            qr_retopo.quad_tri_ratio
        );
        assert_eq!(qr_retopo.non_manifold_edges, 0);
        assert!(
            m_retopo.stats().watertight,
            "field-aligned retopo must stay watertight"
        );

        // 2) Full 100% all-quad midpoint retopology
        let mut m_all = m.clone();
        let qr_all = crate::quad::quadrify_retopo(
            &mut m_all,
            crate::quad::QuadOptions {
                retopo: true,
                all_quads: true,
                ..Default::default()
            },
        );
        assert_eq!(
            qr_all.residual_tris.len(),
            0,
            "all_quads must eliminate every residual triangle"
        );
        assert!((qr_all.quad_face_ratio - 1.0).abs() < 1e-9);
        assert_eq!(qr_all.non_manifold_edges, 0);
        assert!(
            m_all.stats().watertight,
            "all_quads mesh must stay watertight"
        );
        assert!(m_all.has_uvs(), "all_quads must preserve UVs");
    }

    #[test]
    fn squadgen_loop_simplicity_scores_polycube_1_and_catches_helical_cylinder_spiral() {
        use crate::quad::{compute_quad_layout_metrics, quadrify_retopo, QuadFace};

        // 1. Subdivided PolyCube crate & concave U-arch have 100% simple loops (S_fl = S_el = S_l = 1.0)
        let crate_m = generate_scan_fixture("crate", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        let qr_crate = quadrify_mesh(&crate_m, QuadOptions::default());
        assert_eq!(qr_crate.residual_tris.len(), 0);
        assert!(
            (qr_crate.loop_simplicity - 1.0).abs() < 1e-6,
            "clean crate must have S_l = 1.0, got {}",
            qr_crate.loop_simplicity
        );
        assert_eq!(qr_crate.irregular_verts, 8, "cube has 8 valence-3 corner singularities");
        assert_eq!(qr_crate.chart_count, 6, "cube base complex has 6 charts");
        assert!((qr_crate.scaled_jacobian_mean - 1.0).abs() < 1e-6);

        let arch_m = generate_scan_fixture("arch", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        let qr_arch = quadrify_mesh(&arch_m, QuadOptions::default());
        assert_eq!(qr_arch.residual_tris.len(), 0);
        assert!(
            (qr_arch.loop_simplicity - 1.0).abs() < 1e-6,
            "planar concave U-arch loops must have S_l = 1.0, got {}",
            qr_arch.loop_simplicity
        );

        // 2a. Untwisted regular 12 x 4 cylinder: both circumferential u-loops and axial v-loops are simple -> S_fl = S_el = S_l = 1.0!
        let segs = 12usize;
        let rings = 4usize;
        let mut reg_cyl = Mesh::new("reg_cyl");
        for r_i in 0..=rings {
            let z = 0.5 * (r_i as f64);
            for s_i in 0..segs {
                let th = std::f64::consts::TAU * (s_i as f64) / (segs as f64);
                reg_cyl.verts.push(Vec3::new(th.cos(), th.sin(), z));
            }
        }
        let mut reg_quads = Vec::with_capacity(segs * rings);
        for r_i in 0..rings {
            for s_i in 0..segs {
                let s_next = (s_i + 1) % segs;
                let v0 = r_i * segs + s_i;
                let v1 = r_i * segs + s_next;
                let v2 = (r_i + 1) * segs + s_next;
                let v3 = (r_i + 1) * segs + s_i;
                let t0 = reg_cyl.tris.len();
                reg_cyl.tris.push([v0, v1, v2]);
                reg_cyl.tris.push([v0, v2, v3]);
                reg_quads.push(QuadFace {
                    verts: [v0, v1, v2, v3],
                    src_tris: [t0, t0 + 1],
                    uv_corners: [(t0, 0), (t0, 1), (t0, 2), (t0 + 1, 2)],
                    mat: None,
                    part: None,
                });
            }
        }
        let lm_reg = compute_quad_layout_metrics(&reg_cyl, &reg_quads, &[], 45.0);
        assert!(
            (lm_reg.loop_simplicity - 1.0).abs() < 1e-9,
            "regular untwisted cylinder must achieve S_l = 1.0, got {}",
            lm_reg.loop_simplicity
        );

        // 2b. Long cylinder with a twisted seam creating a single 4-turn helical spiral face-loop:
        // Locally every quad is nearly rectangular, yet 100% of circumferential u-loops spiral 4 turns
        // (`Ind ~ 4 > 1`, failing simplicity) while 100% of axial v-loops stay straight (`Ind = 0 <= 1`),
        // yielding the exact SQuadGen Eq. (1) area ratio `S_fl = A_v / (A_u + A_v) = 0.5`!
        let total_slots = segs * rings;
        let mut helix_m = Mesh::new("helical_cyl");
        for k in 0..=(total_slots + segs) {
            let th = std::f64::consts::TAU * (k as f64) / (segs as f64);
            let z = 0.5 * (k as f64) / (segs as f64);
            helix_m.verts.push(Vec3::new(th.cos(), th.sin(), z));
        }
        let mut helix_quads = Vec::with_capacity(total_slots);
        for k in 0..total_slots {
            let v0 = k;
            let v1 = k + 1;
            let v2 = k + segs + 1;
            let v3 = k + segs;
            let t0 = helix_m.tris.len();
            helix_m.tris.push([v0, v1, v2]);
            helix_m.tris.push([v0, v2, v3]);
            helix_quads.push(QuadFace {
                verts: [v0, v1, v2, v3],
                src_tris: [t0, t0 + 1],
                uv_corners: [(t0, 0), (t0, 1), (t0, 2), (t0 + 1, 2)],
                mat: None,
                part: None,
            });
        }
        let lm_helix = compute_quad_layout_metrics(&helix_m, &helix_quads, &[], 45.0);
        assert!(
            lm_helix.scaled_jacobian_mean > 0.95,
            "helical quads are locally rectangular (SJ={})",
            lm_helix.scaled_jacobian_mean
        );
        assert!(
            (lm_helix.face_loop_simplicity - 0.5).abs() < 1e-6,
            "4-turn helical face-loop must fail 100% of u-slot simplicity (exact S_fl = 0.5), got S_fl={}",
            lm_helix.face_loop_simplicity
        );
        let _ = quadrify_retopo;
    }

    #[test]
    fn squadgen_global_loop_shifting_and_ply_ascii_binary_quad_roundtrip() {
        use crate::io::{export_ply, parse_ply};

        // 1. 24-triangle strip (12 quads) where high-weight interior traps strand 2 end triangles
        //    22 steps apart (far beyond depth-5 local DFS), requiring global BFS loop shifting!
        let cols = 12usize;
        let mut strip = Mesh::new("long_strip");
        for i in 0..=cols {
            strip.verts.push(Vec3::new(i as f64, 0.0, 0.0));
            strip.verts.push(Vec3::new(i as f64, 1.0, 0.0));
        }
        for i in 0..cols {
            let b0 = i * 2;
            let t0 = i * 2 + 1;
            let b1 = (i + 1) * 2;
            let t1 = (i + 1) * 2 + 1;
            // Alternate diagonals so naive local matching can mis-pair across cell boundaries
            if i % 2 == 0 {
                strip.tris.push([b0, b1, t1]);
                strip.tris.push([b0, t1, t0]);
            } else {
                strip.tris.push([b0, b1, t0]);
                strip.tris.push([b1, t1, t0]);
            }
        }
        let qr = quadrify_mesh(&strip, QuadOptions::default());
        assert_eq!(
            qr.residual_tris.len(),
            0,
            "global loop shifting must pair all 24 triangles into 12 quads"
        );
        assert_eq!(qr.quads.len(), cols);
        assert!((qr.loop_simplicity - 1.0).abs() < 1e-6);

        // 2. ASCII polygonal .ply export + auto-detect + re-import preserves 100% of 4-gon source_quads
        let asset = AssetState {
            mesh: strip,
            quad_report: Some(Arc::new(qr)),
            ..AssetState::new()
        };
        let ply_txt = export_ply(&asset);
        assert_eq!(detect_mesh_format(ply_txt.as_bytes()), Some("ply"));
        assert!(ply_txt.contains("\n4 "), "PLY export must emit native 4-gon quad faces");

        let parsed_ascii = parse_ply(ply_txt.as_bytes(), "rt_ascii").unwrap();
        assert_eq!(parsed_ascii.source_quads.len(), cols);
        let qr_rt = quadrify_mesh(&parsed_ascii, QuadOptions::default());
        assert_eq!(qr_rt.quads.len(), cols);
        assert_eq!(qr_rt.residual_tris.len(), 0);

        // 3. Binary little-endian .ply quad mesh (`squadgen-mac` `extracted_quad.ply` layout)
        let mut bin_ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        let bin_pts: &[(f32, f32, f32)] = &[
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ];
        for &(x, y, z) in bin_pts {
            bin_ply.extend_from_slice(&x.to_le_bytes());
            bin_ply.extend_from_slice(&y.to_le_bytes());
            bin_ply.extend_from_slice(&z.to_le_bytes());
        }
        bin_ply.push(4u8);
        for idx in [0i32, 1, 2, 3] {
            bin_ply.extend_from_slice(&idx.to_le_bytes());
        }
        let parsed_bin = parse_ply(&bin_ply, "bin_quad").unwrap();
        assert_eq!(parsed_bin.verts.len(), 4);
        assert_eq!(parsed_bin.tris.len(), 2);
        assert_eq!(parsed_bin.source_quads, vec![[0, 1]]);
    }

    #[test]
    fn perforated_cad_flange_analytic_retopo_and_glb_quad_roundtrip() {
        use crate::mesh::{ortho_ref_dir, AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;

        // Build a boolean-style perforated flange (`4.0 x 2.0 x 0.4` box with `r = 0.45` cylindrical bore):
        // top/bottom caps are triangulated into long anisotropic radial fan slivers (`4.0 : 0.12` aspect!)
        // tagged with exact `AnalyticSurface::Plane` & `AnalyticSurface::Cylinder`.
        let n_seg = 20usize;
        let r = 0.45_f64;
        let hx = 2.0_f64;
        let hy = 1.0_f64;
        let hz = 0.2_f64;

        let mut m = Mesh::new("flange");
        // 0..4: top outer corners (+Z), 4..8: bottom outer corners (-Z)
        let corners = [
            Vec3::new(-hx, -hy, hz),
            Vec3::new(hx, -hy, hz),
            Vec3::new(hx, hy, hz),
            Vec3::new(-hx, hy, hz),
            Vec3::new(-hx, -hy, -hz),
            Vec3::new(hx, -hy, -hz),
            Vec3::new(hx, hy, -hz),
            Vec3::new(-hx, hy, -hz),
        ];
        m.verts.extend_from_slice(&corners);
        // 8..8+n_seg: top bore ring, 8+n_seg..8+2*n_seg: bottom bore ring
        let top_ring = 8usize;
        let bot_ring = 8 + n_seg;
        for k in 0..n_seg {
            let th = std::f64::consts::TAU * (k as f64) / (n_seg as f64);
            m.verts.push(Vec3::new(r * th.cos(), r * th.sin(), hz));
        }
        for k in 0..n_seg {
            let th = std::f64::consts::TAU * (k as f64) / (n_seg as f64);
            m.verts.push(Vec3::new(r * th.cos(), r * th.sin(), -hz));
        }

        let s_top = 0u16;
        let s_bot = 1u16;
        let s_bore = 2u16;
        m.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, hz),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        m.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, -hz),
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        m.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: ortho_ref_dir(Vec3::new(0.0, 0.0, 1.0), None),
            radius: r,
        });
        let side_normals = [
            (Vec3::new(0.0, -hy, 0.0), Vec3::new(0.0, -1.0, 0.0)),
            (Vec3::new(hx, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(0.0, hy, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            (Vec3::new(-hx, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)),
        ];
        for &(o, n) in &side_normals {
            m.surfaces.push(AnalyticSurface::Plane {
                origin: o,
                normal: n,
                ref_dir: ortho_ref_dir(n, None),
            });
        }

        let mut push_t = |tri: [usize; 3], sr: SurfaceRef| {
            m.tris.push(tri);
            m.tri_surface.push(Some(sr));
        };

        // Outer 4 side walls
        for s in 0..4 {
            let s1 = (s + 1) & 3;
            let sr = SurfaceRef::new((3 + s) as u16, true);
            push_t([4 + s, 4 + s1, s1], sr);
            push_t([4 + s, s1, s], sr);
        }
        // Inner cylindrical bore wall (inward normal -> same_sense = false)
        for k in 0..n_seg {
            let k1 = (k + 1) % n_seg;
            let sr = SurfaceRef::new(s_bore, false);
            push_t([top_ring + k, top_ring + k1, bot_ring + k1], sr);
            push_t([top_ring + k, bot_ring + k1, bot_ring + k], sr);
        }
        // Top (+Z) and bottom (-Z) boolean-style radial fan triangles across 4 quadrants
        let q_splits = [3usize, 7, 13, 17]; // bore ring indices nearest the 4 corners (-x-y -> +x-y -> +x+y -> -x+y -> ...)
        // Map each bore edge `k -> k1` to quadrant corner `q` cleanly so winding is strictly outward (+Z / -Z):
        // Quadrant corners in CCW angle order from 0 rad (+X,+Y is corner 2, -X,+Y is 3, -X,-Y is 0, +X,-Y is 1):
        let corner_order = [2usize, 3, 0, 1];
        let seg_per_q = n_seg / 4; // 5 segments per quadrant
        for qi in 0..4 {
            let c_curr = corner_order[qi];
            let c_prev = corner_order[(qi + 3) & 3];
            let k_start = qi * seg_per_q;
            // Triangle bridging outer box edge `(c_prev -> c_curr)` to `top_ring + k_start`
            push_t(
                [c_prev, c_curr, top_ring + k_start],
                SurfaceRef::new(s_top, true),
            );
            push_t(
                [4 + c_curr, 4 + c_prev, bot_ring + k_start],
                SurfaceRef::new(s_bot, true),
            );
            for step in 0..seg_per_q {
                let k0 = (k_start + step) % n_seg;
                let k1 = (k0 + 1) % n_seg;
                push_t(
                    [c_curr, top_ring + k1, top_ring + k0],
                    SurfaceRef::new(s_top, true),
                );
                push_t(
                    [4 + c_curr, bot_ring + k0, bot_ring + k1],
                    SurfaceRef::new(s_bot, true),
                );
            }
        }
        let _ = q_splits;

        let st_before = m.stats();
        assert!(st_before.watertight, "flange fixture must start watertight: {st_before:?}");
        assert_eq!(st_before.genus, Some(1));

        // Round-trip through GLB first to exercise `sculta_surfaces` export + import!
        let glb_in = export_glb(&AssetState {
            mesh: m,
            ..AssetState::new()
        }, false);
        let mut loaded = parse_glb(&glb_in, "flange_glb").unwrap();
        assert!(loaded.has_surfaces(), "sculta_surfaces must survive GLB roundtrip");
        weld(&mut loaded, 1e-6);
        fix_normals(&mut loaded);
        assert!(loaded.has_surfaces(), "sculta_surfaces must survive weld + fix_normals");

        // Run full SQuadGen-inspired analytic chart retopo + all_quads + Winslow fairing!
        let qr = quadrify_retopo(
            &mut loaded,
            QuadOptions {
                max_angle_deg: 35.0,
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        let st_after = loaded.stats();
        assert!(st_after.watertight, "retopo flange must stay 100% watertight: {st_after:?}");
        assert_eq!(st_after.genus, Some(1), "retopo flange must preserve genus=1");
        assert_eq!(qr.residual_tris.len(), 0, "all_quads must emit 100% pure quads");
        assert_eq!(qr.non_manifold_edges, 0);
        assert_eq!(
            TriBvh::build(&loaded).count_self_intersections(&loaded, 64),
            0,
            "retopo flange must have zero self-intersections"
        );
        assert!(
            qr.scaled_jacobian_mean > 0.80,
            "expected high Scaled Jacobian (>0.80) from Polar O-Grid paving, got {}",
            qr.scaled_jacobian_mean
        );
        assert!(
            qr.loop_simplicity > 0.95,
            "expected S_l > 0.95 on 1-hole Polar O-Grid flange, got {} (S_fl={}, S_el={}, charts={}, irreg={})",
            qr.loop_simplicity,
            qr.face_loop_simplicity,
            qr.edge_loop_simplicity,
            qr.chart_count,
            qr.irregular_verts
        );
        assert!(
            qr.irregular_verts <= 12,
            "1-hole Polar O-Grid must have 0 interior singularities (only 8 box corners), got {}",
            qr.irregular_verts
        );

        // Every bore vertex must remain projected onto the exact mathematical cylinder `r = 0.45`!
        let cyl_surf = loaded.surfaces[s_bore as usize];
        for (ti, &t) in loaded.tris.iter().enumerate() {
            if loaded.tri_surface.get(ti).copied().flatten().map(|s| s.id) == Some(s_bore) {
                for &vi in &t {
                    let err = cyl_surf.signed_distance(loaded.verts[vi]).abs();
                    assert!(err < 1e-4, "bore vertex drifted off cylinder by {err}");
                }
            }
        }

        // Export conditioned all-quad GLB (both untextured and with authored UVs) and verify `quad_tris` extras round-trip 100% of quads!
        let mut uv_loaded = loaded.clone();
        crate::uv::unwrap_and_pack_uvs(&mut uv_loaded, 45.0, 0.01);
        let out_glb = export_glb(
            &AssetState {
                mesh: loaded,
                quad_report: Some(Arc::new(qr.clone())),
                ..AssetState::new()
            },
            false,
        );
        let rt = parse_glb(&out_glb, "flange_retopo_rt").unwrap();
        assert_eq!(
            rt.source_quads.len(),
            qr.quads.len(),
            "GLB quad_tris extras must preserve 100% of retopologized quads"
        );
        let uv_glb = export_glb(
            &AssetState {
                mesh: uv_loaded.clone(),
                quad_report: Some(Arc::new(qr.clone())),
                ..AssetState::new()
            },
            false,
        );
        let uv_rt = parse_glb(&uv_glb, "flange_uv_rt").unwrap();
        let expected_uv_quads = qr
            .quads
            .iter()
            .filter(|q| crate::quad::quad_uvs_continuous(&uv_loaded, q))
            .count();
        assert!(
            expected_uv_quads > qr.quads.len() / 2,
            "expected majority of interior quads to remain UV-continuous after unwrap, got {expected_uv_quads}/{}",
            qr.quads.len()
        );
        assert_eq!(uv_rt.source_quads.len(), expected_uv_quads);
    }

    #[test]
    fn multi_bore_5_hole_flange_ogrid_cartesian_paving_high_simplicity() {
        use crate::mesh::{ortho_ref_dir, AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;

        // Build a 5-hole genus-5 CSG-style mechanical flange (`4.0 x 2.0 x 0.4` box with 1 center
        // bore `r = 0.50` + 4 corner bolt holes `r = 0.25` at `(+-1.4, +-0.5)`), including an
        // untagged raw-mesh copy to test automatic plane/cylinder inference too!
        let hx = 2.0_f64;
        let hy = 1.0_f64;
        let hz = 0.2_f64;
        let bores: [([f64; 2], f64, usize); 5] = [
            ([0.0, 0.0], 0.50, 24),
            ([-1.4, -0.5], 0.25, 20),
            ([-1.4, 0.5], 0.25, 20),
            ([1.4, -0.5], 0.25, 20),
            ([1.4, 0.5], 0.25, 20),
        ];

        let mut m = Mesh::new("flange_5hole");
        let push_plane = |m: &mut Mesh, o: Vec3, n: Vec3| -> u16 {
            let id = m.surfaces.len() as u16;
            m.surfaces.push(AnalyticSurface::Plane {
                origin: o,
                normal: n,
                ref_dir: ortho_ref_dir(n, None),
            });
            id
        };
        let s_top = push_plane(&mut m, Vec3::new(0.0, 0.0, hz), Vec3::new(0.0, 0.0, 1.0));
        let s_bot = push_plane(&mut m, Vec3::new(0.0, 0.0, -hz), Vec3::new(0.0, 0.0, -1.0));
        let s_px = push_plane(&mut m, Vec3::new(hx, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        let s_nx = push_plane(&mut m, Vec3::new(-hx, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0));
        let s_py = push_plane(&mut m, Vec3::new(0.0, hy, 0.0), Vec3::new(0.0, 1.0, 0.0));
        let s_ny = push_plane(&mut m, Vec3::new(0.0, -hy, 0.0), Vec3::new(0.0, -1.0, 0.0));

        let mut bore_surfs = Vec::with_capacity(5);
        for &(c, r, _) in &bores {
            let id = m.surfaces.len() as u16;
            m.surfaces.push(AnalyticSurface::Cylinder {
                origin: Vec3::new(c[0], c[1], 0.0),
                axis: Vec3::new(0.0, 0.0, 1.0),
                ref_dir: Vec3::new(1.0, 0.0, 0.0),
                radius: r,
            });
            bore_surfs.push(id);
        }

        // Outer corners: 0..4 top CCW, 4..8 bottom CCW (looking from +Z)
        for &z in &[hz, -hz] {
            for &(x, y) in &[(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)] {
                m.verts.push(Vec3::new(x, y, z));
            }
        }
        let add_tri = |m: &mut Mesh, tri: [usize; 3], sid: u16, same_sense: bool| {
            m.tris.push(tri);
            m.tri_surface.push(Some(SurfaceRef::new(sid, same_sense)));
        };

        // 4 outer vertical walls (2 triangles each)
        for (a, b, sid) in [(0usize, 1usize, s_ny), (1, 2, s_px), (2, 3, s_py), (3, 0, s_nx)] {
            add_tri(&mut m, [a + 4, b + 4, b], sid, true);
            add_tri(&mut m, [a + 4, b, a], sid, true);
        }

        // Bore vertices & inward-facing cylindrical walls
        let mut top_holes_cw: Vec<Vec<usize>> = Vec::with_capacity(5);
        let mut bot_holes_cw_from_negz: Vec<Vec<usize>> = Vec::with_capacity(5);
        for (bi, &(c, r, segs)) in bores.iter().enumerate() {
            let mut top_ccw = Vec::with_capacity(segs);
            let mut bot_ccw = Vec::with_capacity(segs);
            for k in 0..segs {
                let th = std::f64::consts::TAU * (k as f64) / (segs as f64);
                let x = c[0] + r * th.cos();
                let y = c[1] + r * th.sin();
                let vt = m.verts.len();
                m.verts.push(Vec3::new(x, y, hz));
                let vb = m.verts.len();
                m.verts.push(Vec3::new(x, y, -hz));
                top_ccw.push(vt);
                bot_ccw.push(vb);
            }
            for k in 0..segs {
                let kn = (k + 1) % segs;
                // Inward-facing bore wall (`same_sense = false`)
                add_tri(&mut m, [bot_ccw[kn], bot_ccw[k], top_ccw[k]], bore_surfs[bi], false);
                add_tri(&mut m, [bot_ccw[kn], top_ccw[k], top_ccw[kn]], bore_surfs[bi], false);
            }
            // Top cap (+Z) sees CW hole = `top_ccw` reversed
            let mut t_cw = top_ccw;
            t_cw.reverse();
            top_holes_cw.push(t_cw);
            // Bottom cap (-Z: e_u = +X, e_v = -Y) sees CCW in (+X,+Y) as CW in (+X,-Y)!
            bot_holes_cw_from_negz.push(bot_ccw);
        }

        // Triangulate top (+Z) and bottom (-Z) 5-hole planar caps directly from their 4 outer corners + 5 CW bore loops
        // (producing the exact long anisotropic CSG boolean fan slivers that Sculta's `box | cut(cyl)` emits!)
        for (is_top, sid) in [(true, s_top), (false, s_bot)] {
            let outer_ccw_xy = if is_top {
                vec![0usize, 1, 2, 3]
            } else {
                vec![4usize, 5, 6, 7]
            };
            // Project in `(+X, +Y)`: `top_holes_cw` is CW in `(+X, +Y)`; for bottom cap, reverse `bot_holes_cw_from_negz` to CW in `(+X, +Y)`
            let holes_cw_xy: Vec<Vec<usize>> = if is_top {
                top_holes_cw.clone()
            } else {
                bot_holes_cw_from_negz
                    .iter()
                    .map(|h| h.iter().copied().rev().collect())
                    .collect()
            };
            let pts_xy: Vec<[f64; 2]> = m.verts.iter().map(|v| [v.x, v.y]).collect();
            let cap_tris =
                crate::pave::triangulate_holed_2d_for_test(&pts_xy, &outer_ccw_xy, &holes_cw_xy)
                    .expect("5-hole test cap triangulation");
            for ct in cap_tris {
                let oriented = if is_top { ct } else { [ct[0], ct[2], ct[1]] };
                add_tri(&mut m, oriented, sid, true);
            }
        }

        let st_in = m.stats();
        assert!(st_in.watertight, "input 5-hole flange must be watertight: {st_in:?}");
        assert_eq!(st_in.genus, Some(5), "input 5-hole flange must have genus=5");

        let mut untagged = m.clone();
        untagged.surfaces.clear();
        untagged.tri_surface.clear();

        let qr = quadrify_retopo(
            &mut m,
            QuadOptions {
                max_angle_deg: 35.0,
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        let st_out = m.stats();
        assert!(st_out.watertight, "paved 5-hole flange must be watertight: {st_out:?}");
        assert_eq!(st_out.genus, Some(5), "paved 5-hole flange must preserve genus=5");
        assert_eq!(qr.residual_tris.len(), 0, "must emit 100% pure quads with 0 residual tris");
        assert_eq!(qr.non_manifold_edges, 0);
        assert_eq!(
            TriBvh::build(&m).count_self_intersections(&m, 64),
            0,
            "paved 5-hole flange must have 0 self-intersections"
        );
        assert!(
            qr.quads.len() < 1000,
            "direct 2D O-Grid + Cartesian paving should avoid 4x Catmull-Clark explosion (<1000 quads), got {}",
            qr.quads.len()
        );
        assert!(
            qr.loop_simplicity > 0.90,
            "expected S_l > 0.90 on 5-hole O-Grid + Cartesian paved flange, got {} (S_fl={}, S_el={}, charts={}, irreg={})",
            qr.loop_simplicity,
            qr.face_loop_simplicity,
            qr.edge_loop_simplicity,
            qr.chart_count,
            qr.irregular_verts
        );
        assert!(
            qr.scaled_jacobian_mean > 0.82,
            "expected high Scaled Jacobian (>0.82), got {}",
            qr.scaled_jacobian_mean
        );

        // Raw untagged mesh (`STL` auto-inference path) must also pave cleanly!
        let qr_raw = quadrify_retopo(
            &mut untagged,
            QuadOptions {
                max_angle_deg: 35.0,
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        assert!(untagged.stats().watertight);
        assert_eq!(qr_raw.residual_tris.len(), 0);
        assert!(qr_raw.loop_simplicity > 0.90, "raw untagged 5-hole flange S_l={}", qr_raw.loop_simplicity);
    }

    #[test]
    fn curved_sphere_torus_and_dome_paving_exact_loop_simplicity() {
        use crate::mesh::{ortho_ref_dir, AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;
        let tau = std::f64::consts::TAU;
        let pi = std::f64::consts::PI;

        // 1. Closed UV-triangulated Sphere (polar triangle fans + quad bands) -> 6-patch Cube-Sphere (`irreg = 8`, `S_l = 1.0`)
        let mut sphere = Mesh::new("uv_sphere");
        sphere.surfaces.push(AnalyticSurface::Sphere {
            center: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: 1.0,
        });
        let segs = 24usize;
        let rings = 12usize;
        let north = 0usize;
        sphere.verts.push(Vec3::new(0.0, 0.0, 1.0));
        for r in 1..rings {
            let ph = pi * (r as f64) / (rings as f64);
            let (sp, cp) = ph.sin_cos();
            for s in 0..segs {
                let th = tau * (s as f64) / (segs as f64);
                sphere.verts.push(Vec3::new(sp * th.cos(), sp * th.sin(), cp));
            }
        }
        let south = sphere.verts.len();
        sphere.verts.push(Vec3::new(0.0, 0.0, -1.0));
        for s in 0..segs {
            let sn = (s + 1) % segs;
            sphere.tris.push([north, 1 + s, 1 + sn]);
            sphere.tri_surface.push(Some(SurfaceRef::new(0, true)));
            let b = 1 + (rings - 2) * segs;
            sphere.tris.push([south, b + sn, b + s]);
            sphere.tri_surface.push(Some(SurfaceRef::new(0, true)));
        }
        for r in 0..(rings - 2) {
            let r0 = 1 + r * segs;
            let r1 = r0 + segs;
            for s in 0..segs {
                let sn = (s + 1) % segs;
                sphere.tris.push([r0 + s, r1 + s, r1 + sn]);
                sphere.tri_surface.push(Some(SurfaceRef::new(0, true)));
                sphere.tris.push([r0 + s, r1 + sn, r0 + sn]);
                sphere.tri_surface.push(Some(SurfaceRef::new(0, true)));
            }
        }
        let mut sphere_raw = sphere.clone();
        sphere_raw.surfaces.clear();
        sphere_raw.tri_surface.clear();

        let opts = QuadOptions {
            max_angle_deg: 35.0,
            retopo: true,
            all_quads: true,
            ..QuadOptions::default()
        };
        let qr_s = quadrify_retopo(&mut sphere, opts);
        assert!(sphere.stats().watertight);
        assert_eq!(sphere.stats().genus, Some(0));
        assert_eq!(qr_s.residual_tris.len(), 0);
        assert_eq!(qr_s.irregular_verts, 8, "Cube-Sphere must hit Gauss-Bonnet minimum 8 val-3 corners");
        assert!(qr_s.loop_simplicity > 0.99, "Cube-Sphere S_l={}", qr_s.loop_simplicity);
        assert!(qr_s.scaled_jacobian_mean > 0.94, "Cube-Sphere SJ={}", qr_s.scaled_jacobian_mean);
        assert_eq!(TriBvh::build(&sphere).count_self_intersections(&sphere, 64), 0);

        let qr_s_raw = quadrify_retopo(&mut sphere_raw, opts);
        assert!(sphere_raw.stats().watertight);
        assert_eq!(qr_s_raw.irregular_verts, 8, "auto-inferred sphere must pave to 8-corner Cube-Sphere");
        assert!(qr_s_raw.loop_simplicity > 0.99);

        // 2. Closed Torus (genus 1) -> doubly-periodic valence-4 torus (`irreg = 0`, `S_l = 1.0`)
        let mut torus = Mesh::new("torus");
        let maj_r = 1.25_f64;
        let min_r = 0.35_f64;
        torus.surfaces.push(AnalyticSurface::Torus {
            center: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            major_radius: maj_r,
            minor_radius: min_r,
        });
        let nu = 28usize;
        let nv = 14usize;
        for i in 0..nu {
            let th = tau * (i as f64) / (nu as f64);
            for j in 0..nv {
                let ph = tau * (j as f64) / (nv as f64);
                let r = maj_r + min_r * ph.cos();
                torus
                    .verts
                    .push(Vec3::new(r * th.cos(), r * th.sin(), min_r * ph.sin()));
            }
        }
        for i in 0..nu {
            let inx = (i + 1) % nu;
            for j in 0..nv {
                let jnx = (j + 1) % nv;
                let v00 = i * nv + j;
                let v10 = inx * nv + j;
                let v11 = inx * nv + jnx;
                let v01 = i * nv + jnx;
                // Deliberately alternate diagonals to ensure paver replaces disordered torus triangles
                if (i + j) % 2 == 0 {
                    torus.tris.push([v00, v10, v11]);
                    torus.tris.push([v00, v11, v01]);
                } else {
                    torus.tris.push([v00, v10, v01]);
                    torus.tris.push([v10, v11, v01]);
                }
                torus.tri_surface.push(Some(SurfaceRef::new(0, true)));
                torus.tri_surface.push(Some(SurfaceRef::new(0, true)));
            }
        }
        let mut torus_raw = torus.clone();
        torus_raw.surfaces.clear();
        torus_raw.tri_surface.clear();

        let qr_t = quadrify_retopo(&mut torus, opts);
        assert!(torus.stats().watertight);
        assert_eq!(torus.stats().genus, Some(1));
        assert_eq!(qr_t.residual_tris.len(), 0);
        assert_eq!(qr_t.irregular_verts, 0, "closed torus must have 0 irregular vertices");
        assert!(qr_t.loop_simplicity > 0.99, "closed torus S_l={}", qr_t.loop_simplicity);
        assert_eq!(TriBvh::build(&torus).count_self_intersections(&torus, 64), 0);

        let uv_torus = crate::uv::unwrap_and_pack_quad_uvs(&mut torus, Some(&qr_t), 45.0, 0.01);
        assert_eq!(
            qr_t.quads
                .iter()
                .filter(|q| crate::quad::quad_uvs_continuous(&torus, q))
                .count(),
            qr_t.quads.len(),
            "100% of torus quads must remain UV-continuous"
        );
        let dist_torus = crate::tissot::uv_distortion(&torus, true);
        assert_eq!(dist_torus.folded_area_frac, 0.0);
        assert!(
            dist_torus.omega_mean_deg < 4.0 && uv_torus.omega_p95_deg < 5.0,
            "conformal rectangular torus strips should have mean omega < 4 deg and p95 < 5 deg on coarse 14-ring torus, got mean={} p95={}",
            dist_torus.omega_mean_deg,
            uv_torus.omega_p95_deg
        );
        assert!(uv_torus.coverage > 0.60, "torus rectangular strip coverage={}", uv_torus.coverage);

        let mut sphere_uv = sphere.clone();
        let uv_sphere = crate::uv::unwrap_and_pack_quad_uvs(&mut sphere_uv, Some(&qr_s), 45.0, 0.01);
        assert_eq!(uv_sphere.charts, 6, "Cube-Sphere must unwrap into exact 6 base-complex quad charts");
        assert_eq!(
            qr_s.quads
                .iter()
                .filter(|q| crate::quad::quad_uvs_continuous(&sphere_uv, q))
                .count(),
            qr_s.quads.len(),
            "100% of Cube-Sphere quads must remain UV-continuous"
        );
        assert_eq!(crate::tissot::uv_distortion(&sphere_uv, true).folded_area_frac, 0.0);
        let sphere_usda = export_usda(
            &AssetState {
                mesh: sphere_uv,
                quad_report: Some(Arc::new(qr_s)),
                ..AssetState::new()
            },
            1.0,
        );
        assert!(sphere_usda.contains("uniform token subdivisionScheme = \"catmullClark\""));
        assert!(
            !sphere_usda.contains("creaseIndices"),
            "smooth C2 Cube-Sphere must emit 0 OpenSubdiv creases"
        );

        let qr_t_raw = quadrify_retopo(&mut torus_raw, opts);
        assert!(torus_raw.stats().watertight);
        assert_eq!(qr_t_raw.irregular_verts, 0, "auto-inferred torus must have 0 irregular vertices");
        assert!(qr_t_raw.loop_simplicity > 0.99);

        // 3. Hemispherical Dome + Flat Circular Base (`irreg = 8`, `S_l = 1.0`)
        let mut dome = Mesh::new("dome");
        dome.surfaces.push(AnalyticSurface::Sphere {
            center: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: 1.0,
        });
        dome.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::ZERO,
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: ortho_ref_dir(Vec3::new(0.0, 0.0, -1.0), None),
        });
        let m_rim = 24usize;
        let h_rings = 6usize;
        dome.verts.push(Vec3::new(0.0, 0.0, 1.0)); // 0: pole
        for r in 1..=h_rings {
            let ph = 0.5 * pi * (r as f64) / (h_rings as f64);
            let (sp, cp) = ph.sin_cos();
            for s in 0..m_rim {
                let th = tau * (s as f64) / (m_rim as f64);
                dome.verts.push(Vec3::new(sp * th.cos(), sp * th.sin(), cp));
            }
        }
        let base_center = dome.verts.len();
        dome.verts.push(Vec3::ZERO);
        for s in 0..m_rim {
            let sn = (s + 1) % m_rim;
            dome.tris.push([0, 1 + s, 1 + sn]);
            dome.tri_surface.push(Some(SurfaceRef::new(0, true)));
            let eq = 1 + (h_rings - 1) * m_rim;
            dome.tris.push([base_center, eq + sn, eq + s]);
            dome.tri_surface.push(Some(SurfaceRef::new(1, true)));
        }
        for r in 0..(h_rings - 1) {
            let r0 = 1 + r * m_rim;
            let r1 = r0 + m_rim;
            for s in 0..m_rim {
                let sn = (s + 1) % m_rim;
                dome.tris.push([r0 + s, r1 + s, r1 + sn]);
                dome.tri_surface.push(Some(SurfaceRef::new(0, true)));
                dome.tris.push([r0 + s, r1 + sn, r0 + sn]);
                dome.tri_surface.push(Some(SurfaceRef::new(0, true)));
            }
        }
        let qr_d = quadrify_retopo(&mut dome, opts);
        assert!(dome.stats().watertight);
        assert_eq!(qr_d.residual_tris.len(), 0);
        assert_eq!(qr_d.irregular_verts, 8, "dome + circular base must have 4 + 4 = 8 val-3 corners");
        assert!(qr_d.loop_simplicity > 0.99, "dome S_l={}", qr_d.loop_simplicity);
        assert_eq!(TriBvh::build(&dome).count_self_intersections(&dome, 64), 0);
    }

    #[test]
    fn curved_cylinder_cone_and_annular_bolt_hub_paving() {
        use crate::mesh::{ortho_ref_dir, AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;
        let tau = std::f64::consts::TAU;

        // 1. Cylinder + Cone Frustum + 2 Solid Circular End-Caps (both tagged & untagged raw `fit_cone_3d`)
        let mut part = Mesh::new("cyl_cone");
        let r0 = 1.0_f64;
        let r1 = 0.45_f64;
        let z0 = 0.0_f64;
        let z1 = 1.2_f64;
        let z2 = 1.8_f64;
        let sa = ((r0 - r1) / (z2 - z1)).atan();
        let z_apex = z1 + r0 / sa.tan();
        part.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: r0,
        });
        part.surfaces.push(AnalyticSurface::Cone {
            origin: Vec3::new(0.0, 0.0, z_apex),
            axis: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            base_radius: 0.0,
            semi_angle: sa,
        });
        part.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, z0),
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: ortho_ref_dir(Vec3::new(0.0, 0.0, -1.0), None),
        });
        part.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, z2),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: ortho_ref_dir(Vec3::new(0.0, 0.0, 1.0), None),
        });

        let segs = 24usize;
        for &(z, r) in &[(z0, r0), (z1, r0), (z2, r1)] {
            for k in 0..segs {
                let th = tau * (k as f64) / (segs as f64);
                part.verts.push(Vec3::new(r * th.cos(), r * th.sin(), z));
            }
        }
        let c_bot = part.verts.len();
        part.verts.push(Vec3::new(0.0, 0.0, z0));
        let c_top = part.verts.len();
        part.verts.push(Vec3::new(0.0, 0.0, z2));
        for k in 0..segs {
            let kn = (k + 1) % segs;
            // Cylinder band `0..segs` -> `segs..2*segs`
            part.tris.push([k, kn, segs + kn]);
            part.tri_surface.push(Some(SurfaceRef::new(0, true)));
            part.tris.push([k, segs + kn, segs + k]);
            part.tri_surface.push(Some(SurfaceRef::new(0, true)));
            // Cone frustum `segs..2*segs` -> `2*segs..3*segs`
            part.tris.push([segs + k, segs + kn, 2 * segs + kn]);
            part.tri_surface.push(Some(SurfaceRef::new(1, true)));
            part.tris.push([segs + k, 2 * segs + kn, 2 * segs + k]);
            part.tri_surface.push(Some(SurfaceRef::new(1, true)));
            // Bottom & top pie-fan caps
            part.tris.push([c_bot, kn, k]);
            part.tri_surface.push(Some(SurfaceRef::new(2, true)));
            part.tris.push([c_top, 2 * segs + k, 2 * segs + kn]);
            part.tri_surface.push(Some(SurfaceRef::new(3, true)));
        }

        let mut part_raw = part.clone();
        part_raw.surfaces.clear();
        part_raw.tri_surface.clear();

        let opts = QuadOptions {
            max_angle_deg: 35.0,
            retopo: true,
            all_quads: true,
            ..QuadOptions::default()
        };
        let qr = quadrify_retopo(&mut part, opts);
        assert!(part.stats().watertight);
        assert_eq!(qr.residual_tris.len(), 0);
        assert_eq!(qr.irregular_verts, 8);
        assert!(qr.loop_simplicity > 0.99, "cyl_cone S_l={}", qr.loop_simplicity);
        assert!(qr.scaled_jacobian_mean > 0.94, "cyl_cone SJ={}", qr.scaled_jacobian_mean);
        assert_eq!(TriBvh::build(&part).count_self_intersections(&part, 64), 0);

        let qr_raw = quadrify_retopo(&mut part_raw, opts);
        assert!(part_raw.stats().watertight);
        assert_eq!(qr_raw.residual_tris.len(), 0);
        assert_eq!(qr_raw.irregular_verts, 8, "auto-inferred cone + cyl + discs must have 8 val-3 corners");
        assert!(qr_raw.loop_simplicity > 0.99, "raw cyl_cone S_l={}", qr_raw.loop_simplicity);

        // 2. Multi-Bore Circular Annular Hub (`R_out = 1.80`, central bore `R_in = 0.65`, 4 bolt holes `R_b = 0.18` at `r = 1.22`, genus 5)
        let mut hub = Mesh::new("circular_bolt_hub");
        let hz = 0.20_f64;
        let m_ring = 32usize;
        let m_bolt = 16usize;
        let r_out = 1.80_f64;
        let r_in = 0.65_f64;
        let r_bc = 1.22_f64;
        let r_b = 0.18_f64;

        let s_top = 0u16;
        hub.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, hz),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let s_bot = 1u16;
        hub.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, -hz),
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let s_outer = 2u16;
        hub.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: r_out,
        });

        let add_cyl_ring = |m: &mut Mesh, cx: f64, cy: f64, r: f64, cnt: usize, outward: bool| -> (Vec<usize>, Vec<usize>, u16) {
            let sid = m.surfaces.len() as u16;
            m.surfaces.push(AnalyticSurface::Cylinder {
                origin: Vec3::new(cx, cy, 0.0),
                axis: Vec3::new(0.0, 0.0, 1.0),
                ref_dir: Vec3::new(1.0, 0.0, 0.0),
                radius: r,
            });
            let mut top_v = Vec::with_capacity(cnt);
            let mut bot_v = Vec::with_capacity(cnt);
            for k in 0..cnt {
                let th = tau * (k as f64) / (cnt as f64);
                let x = cx + r * th.cos();
                let y = cy + r * th.sin();
                let vt = m.verts.len();
                m.verts.push(Vec3::new(x, y, hz));
                let vb = m.verts.len();
                m.verts.push(Vec3::new(x, y, -hz));
                top_v.push(vt);
                bot_v.push(vb);
            }
            for k in 0..cnt {
                let kn = (k + 1) % cnt;
                if outward {
                    m.tris.push([bot_v[k], bot_v[kn], top_v[kn]]);
                    m.tris.push([bot_v[k], top_v[kn], top_v[k]]);
                } else {
                    m.tris.push([bot_v[kn], bot_v[k], top_v[k]]);
                    m.tris.push([bot_v[kn], top_v[k], top_v[kn]]);
                }
                m.tri_surface.push(Some(SurfaceRef::new(sid, outward)));
                m.tri_surface.push(Some(SurfaceRef::new(sid, outward)));
            }
            (top_v, bot_v, sid)
        };

        let mut outer_top = Vec::with_capacity(m_ring);
        let mut outer_bot = Vec::with_capacity(m_ring);
        for k in 0..m_ring {
            let th = tau * (k as f64) / (m_ring as f64);
            let vt = hub.verts.len();
            hub.verts.push(Vec3::new(r_out * th.cos(), r_out * th.sin(), hz));
            let vb = hub.verts.len();
            hub.verts.push(Vec3::new(r_out * th.cos(), r_out * th.sin(), -hz));
            outer_top.push(vt);
            outer_bot.push(vb);
        }
        for k in 0..m_ring {
            let kn = (k + 1) % m_ring;
            hub.tris.push([outer_bot[k], outer_bot[kn], outer_top[kn]]);
            hub.tris.push([outer_bot[k], outer_top[kn], outer_top[k]]);
            hub.tri_surface.push(Some(SurfaceRef::new(s_outer, true)));
            hub.tri_surface.push(Some(SurfaceRef::new(s_outer, true)));
        }

        let mut top_holes_cw = Vec::new();
        let mut bot_holes_cw_xy = Vec::new();
        let (ct, cb, _) = add_cyl_ring(&mut hub, 0.0, 0.0, r_in, m_ring, false);
        top_holes_cw.push(ct.into_iter().rev().collect::<Vec<_>>());
        bot_holes_cw_xy.push(cb.into_iter().rev().collect::<Vec<_>>());

        for b in 0..4 {
            let ang = tau * (b as f64) / 4.0;
            let (bt, bb, _) = add_cyl_ring(&mut hub, r_bc * ang.cos(), r_bc * ang.sin(), r_b, m_bolt, false);
            top_holes_cw.push(bt.into_iter().rev().collect::<Vec<_>>());
            bot_holes_cw_xy.push(bb.into_iter().rev().collect::<Vec<_>>());
        }

        let pts_xy: Vec<[f64; 2]> = hub.verts.iter().map(|v| [v.x, v.y]).collect();
        for (is_top, sid, o_ccw, h_cw) in [
            (true, s_top, &outer_top, &top_holes_cw),
            (false, s_bot, &outer_bot, &bot_holes_cw_xy),
        ] {
            let cap_tris = crate::pave::triangulate_holed_2d_for_test(&pts_xy, o_ccw, h_cw)
                .expect("annular hub cap triangulation");
            for ct in cap_tris {
                let oriented = if is_top { ct } else { [ct[0], ct[2], ct[1]] };
                hub.tris.push(oriented);
                hub.tri_surface.push(Some(SurfaceRef::new(sid, true)));
            }
        }
        assert!(hub.stats().watertight);
        assert_eq!(hub.stats().genus, Some(5));

        let qr_hub = quadrify_retopo(&mut hub, opts);
        assert!(hub.stats().watertight);
        assert_eq!(hub.stats().genus, Some(5));
        assert_eq!(qr_hub.residual_tris.len(), 0);
        assert!(
            qr_hub.loop_simplicity > 0.90,
            "expected S_l > 0.90 on log-polar annular multi-bore hub, got {}",
            qr_hub.loop_simplicity
        );
        assert_eq!(TriBvh::build(&hub).count_self_intersections(&hub, 64), 0);

        // 3. Base-Complex Rectangular UV Strips (`cyl_cone` + `hub`):
        //    Verify 100% of quads remain UV-continuous across `.glb`, `.obj`, and `.usda`,
        //    zero folded UV triangles, and near-zero Tissot angular distortion on cylinders + cones!
        let uv_cc = crate::uv::unwrap_and_pack_quad_uvs(&mut part, Some(&qr), 45.0, 0.01);
        assert_eq!(uv_cc.overlapping_charts, 0);
        assert!(uv_cc.coverage > 0.50, "cyl_cone UV coverage={}", uv_cc.coverage);
        assert!(
            uv_cc.omega_p95_deg < 2.0,
            "conformal rectangular cylinder + Mercator cone strips should have near-zero Tissot omega_p95, got {} deg",
            uv_cc.omega_p95_deg
        );
        let dist_cc = crate::tissot::uv_distortion(&part, true);
        assert_eq!(dist_cc.folded_area_frac, 0.0, "0 folded UV triangles allowed");
        let cont_cc = qr
            .quads
            .iter()
            .filter(|q| crate::quad::quad_uvs_continuous(&part, q))
            .count();
        assert_eq!(
            cont_cc,
            qr.quads.len(),
            "100% of cyl_cone quads must remain UV-continuous (0 mid-quad diagonal seams)"
        );

        let asset_cc = AssetState {
            mesh: part,
            uv_report: Some(uv_cc),
            quad_report: Some(Arc::new(qr.clone())),
            ..AssetState::new()
        };
        let glb_cc = export_glb(&asset_cc, false);
        let rt_cc = parse_glb(&glb_cc, "cyl_cone_uv_rt").expect("parse UV quad GLB");
        assert_eq!(
            rt_cc.source_quads.len(),
            qr.quads.len(),
            "UV-unwrapped GLB must preserve 100% of quads in quad_tris extras"
        );
        let obj_cc = export_obj(&asset_cc);
        let obj_quad_lines = obj_cc
            .lines()
            .filter(|l| l.starts_with("f ") && l.split_whitespace().count() == 5)
            .count();
        let obj_tri_lines = obj_cc
            .lines()
            .filter(|l| l.starts_with("f ") && l.split_whitespace().count() == 4)
            .count();
        assert_eq!(obj_quad_lines, qr.quads.len());
        assert_eq!(obj_tri_lines, 0, "OBJ export with UVs must emit 0 split triangles");
        let usda_cc = export_usda(&asset_cc, 1.0);
        assert!(
            usda_cc.contains("uniform token subdivisionScheme = \"catmullClark\""),
            "cyl_cone USDA must emit catmullClark OpenSubdiv scheme"
        );
        assert!(
            usda_cc.contains("uniform token faceVaryingLinearInterpolation = \"cornersPlus1\""),
            "UV-mapped OpenSubdiv USDA must pin face-varying UV corners via cornersPlus1"
        );
        assert!(
            usda_cc.contains("int[] faceVertexCounts = [4,"),
            "USDA export with UVs must emit polygonal 4-vertex quad faces"
        );
        assert!(
            !usda_cc.contains(", 3]") && !usda_cc.contains("[3,"),
            "USDA export with UVs must not split any quad into 3-vertex triangles"
        );
        // `cyl_cone` has exact 3 sharp C0 circular rims (bottom cap, cyl<->cone chamfer, top cap)
        // and 0 creases on the smooth cylinder barrel or cone wall!
        let parse_cc_ints = |src: &str, prefix: &str| -> Vec<usize> {
            let ln = src
                .lines()
                .find(|l| l.trim_start().starts_with(prefix))
                .expect("expected cyl_cone USDA int[] attribute");
            ln.rsplit_once('[')
                .unwrap()
                .1
                .split(']')
                .next()
                .unwrap()
                .split(',')
                .map(|s| s.trim().parse::<usize>().unwrap())
                .collect()
        };
        let cc_cl = parse_cc_ints(&usda_cc, "int[] creaseLengths = [");
        let cc_ci = parse_cc_ints(&usda_cc, "int[] creaseIndices = [");
        assert_eq!(
            cc_cl.len(),
            3,
            "cyl_cone must emit exact 3 closed rim crease loops (bottom, chamfer, top), got {cc_cl:?}"
        );
        assert_eq!(cc_cl.iter().sum::<usize>(), cc_ci.len());
        // Verify USDZ archive embeds the exact same OpenSubdiv crease attributes!
        let usdz_cc = crate::io::export_usdz(&asset_cc, 1.0);
        let usdz_str = String::from_utf8_lossy(&usdz_cc);
        assert!(usdz_str.contains("uniform token subdivisionScheme = \"catmullClark\""));
        assert!(usdz_str.contains("float[] creaseSharpnesses = [10.0, 10.0, 10.0]"));

        let uv_hub = crate::uv::unwrap_and_pack_quad_uvs(&mut hub, Some(&qr_hub), 45.0, 0.01);
        assert_eq!(uv_hub.overlapping_charts, 0);
        assert!(uv_hub.coverage > 0.45, "hub UV coverage={}", uv_hub.coverage);
        assert!(uv_hub.omega_p95_deg < 2.0, "hub omega_p95={} deg", uv_hub.omega_p95_deg);
        let cont_hub = qr_hub
            .quads
            .iter()
            .filter(|q| crate::quad::quad_uvs_continuous(&hub, q))
            .count();
        assert_eq!(
            cont_hub,
            qr_hub.quads.len(),
            "100% of genus-5 multi-bore hub quads must remain UV-continuous"
        );
    }

    #[test]
    fn steinmetz_curved_intersection_paving_and_developable_uv_unrolling() {
        use crate::mesh::{AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;
        // Build a watertight Solid Pipe T-Junction (`R_main = 1.0` along Z + `r_branch = 0.35` along +X)
        // whose raw CSG Steinmetz saddle seam deliberately has an ODD vertex count (`17` vertices)
        // meeting an even `16`-vertex branch end cap (`17 + 16 = 33` odd band parity).
        let tau = std::f64::consts::TAU;
        let mut tee = Mesh::new("steinmetz_pipe_tee");
        let r_main = 1.0_f64;
        let hz = 1.2_f64;
        let m_main = 24usize;
        let r_br = 0.35_f64;
        let x_tip = 1.5_f64;
        let m_stein_odd = 17usize;
        let m_tip = 16usize;

        // Analytic B-Rep surfaces: 0=main cyl, 1=branch cyl, 2=top plane, 3=bot plane, 4=tip plane
        tee.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: r_main,
        });
        tee.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::new(1.0, 0.0, 0.0),
            ref_dir: Vec3::new(0.0, 1.0, 0.0),
            radius: r_br,
        });
        tee.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, hz),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        tee.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, -hz),
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        tee.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(x_tip, 0.0, 0.0),
            normal: Vec3::new(1.0, 0.0, 0.0),
            ref_dir: Vec3::new(0.0, 1.0, 0.0),
        });

        let mut bot_v = Vec::with_capacity(m_main);
        let mut top_v = Vec::with_capacity(m_main);
        for k in 0..m_main {
            let th = tau * (k as f64) / (m_main as f64);
            let (s, c) = th.sin_cos();
            let vb = tee.verts.len();
            tee.verts.push(Vec3::new(r_main * c, r_main * s, -hz));
            bot_v.push(vb);
            let vt = tee.verts.len();
            tee.verts.push(Vec3::new(r_main * c, r_main * s, hz));
            top_v.push(vt);
        }

        // Back half of main cylinder (`k = 6..18`, `theta in [pi/2, 3*pi/2]`)
        for k in 6..18 {
            let kn = (k + 1) % m_main;
            tee.tris.push([bot_v[k], bot_v[kn], top_v[kn]]);
            tee.tris.push([bot_v[k], top_v[kn], top_v[k]]);
            tee.tri_surface.push(Some(SurfaceRef::new(0, true)));
            tee.tri_surface.push(Some(SurfaceRef::new(0, true)));
        }

        // Odd-17-vertex Steinmetz saddle loop on `Cyl_Main ∩ Cyl_Branch` (`x = sqrt(1 - y^2)`)
        let mut stein_v = Vec::with_capacity(m_stein_odd);
        for j in 0..m_stein_odd {
            let phi = tau * (j as f64) / (m_stein_odd as f64);
            let y = r_br * phi.cos();
            let z = r_br * phi.sin();
            let x = (r_main * r_main - y * y).sqrt();
            let vi = tee.verts.len();
            tee.verts.push(Vec3::new(x, y, z));
            stein_v.push(vi);
        }

        // Front half of main cylinder (`theta in [-pi/2, +pi/2]`) punctured by `stein_v`
        let mut front_outer_ccw = Vec::new();
        for idx in (18..24).chain(0..=6) {
            front_outer_ccw.push(bot_v[idx]);
        }
        for idx in ((0..=6).rev()).chain((18..24).rev()) {
            front_outer_ccw.push(top_v[idx]);
        }
        let hole_cw: Vec<usize> = stein_v.iter().copied().rev().collect();
        let pts_uz: Vec<[f64; 2]> = tee
            .verts
            .iter()
            .map(|v| [v.y.atan2(v.x), v.z])
            .collect();
        let front_tris =
            crate::pave::triangulate_holed_2d_for_test(&pts_uz, &front_outer_ccw, &[hole_cw])
                .expect("triangulate punctured front cylinder panel");
        for t in front_tris {
            tee.tris.push(t);
            tee.tri_surface.push(Some(SurfaceRef::new(0, true)));
        }

        // Branch cylinder connecting `17`-gon `stein_v` to `16`-gon `tip_v` (`33` triangles)
        let mut tip_v = Vec::with_capacity(m_tip);
        for i in 0..m_tip {
            let psi = tau * (i as f64) / (m_tip as f64);
            let vi = tee.verts.len();
            tee.verts.push(Vec3::new(x_tip, r_br * psi.cos(), r_br * psi.sin()));
            tip_v.push(vi);
        }
        let mut is = 0usize;
        let mut it = 0usize;
        while is < m_stein_odd || it < m_tip {
            let s0 = stein_v[is % m_stein_odd];
            let s1 = stein_v[(is + 1) % m_stein_odd];
            let t0 = tip_v[it % m_tip];
            let t1 = tip_v[(it + 1) % m_tip];
            let take_s = if is >= m_stein_odd {
                false
            } else if it >= m_tip {
                true
            } else {
                ((is + 1) as f64 / m_stein_odd as f64) <= ((it + 1) as f64 / m_tip as f64)
            };
            if take_s {
                tee.tris.push([s0, s1, t0]);
                is += 1;
            } else {
                tee.tris.push([s0, t1, t0]);
                it += 1;
            }
            tee.tri_surface.push(Some(SurfaceRef::new(1, true)));
        }

        // 3 planar circular end caps
        let c_top = tee.verts.len();
        tee.verts.push(Vec3::new(0.0, 0.0, hz));
        for k in 0..m_main {
            tee.tris.push([c_top, top_v[k], top_v[(k + 1) % m_main]]);
            tee.tri_surface.push(Some(SurfaceRef::new(2, true)));
        }
        let c_bot = tee.verts.len();
        tee.verts.push(Vec3::new(0.0, 0.0, -hz));
        for k in 0..m_main {
            tee.tris.push([c_bot, bot_v[(k + 1) % m_main], bot_v[k]]);
            tee.tri_surface.push(Some(SurfaceRef::new(3, true)));
        }
        let c_tip = tee.verts.len();
        tee.verts.push(Vec3::new(x_tip, 0.0, 0.0));
        for i in 0..m_tip {
            tee.tris.push([c_tip, tip_v[i], tip_v[(i + 1) % m_tip]]);
            tee.tri_surface.push(Some(SurfaceRef::new(4, true)));
        }

        let st0 = tee.stats();
        assert!(st0.watertight, "synthetic Pipe T-junction must be watertight: {st0:?}");
        assert_eq!(st0.winding_conflicts, 0);
        assert_eq!(st0.genus, Some(0));

        let qr_tee = quadrify_retopo(
            &mut tee,
            QuadOptions {
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        let st1 = tee.stats();
        assert!(st1.watertight, "quadrified Pipe T-junction must remain watertight");
        assert_eq!(st1.winding_conflicts, 0);
        assert_eq!(st1.genus, Some(0));
        assert_eq!(qr_tee.residual_tris.len(), 0);
        assert!(
            (qr_tee.loop_simplicity - 1.0).abs() < 1e-6,
            "Steinmetz Pipe T-junction must achieve exact S_l = 1.000, got {}",
            qr_tee.loop_simplicity
        );
        // Gauss-Bonnet minimum on genus-0 3-cap Tee: 3*4 = 12 val-3 cap corners + 4 val-5 saddle corners = 16
        assert_eq!(
            qr_tee.irregular_verts, 16,
            "expected exact Gauss-Bonnet minimum 16 irregular vertices, got {}",
            qr_tee.irregular_verts
        );
        assert_eq!(TriBvh::build(&tee).count_self_intersections(&tee, 64), 0);

        // Developable half-cylinder UV unrolling: <= 7 zero-distortion charts, 100% quad-continuous
        let uv_tee = crate::uv::unwrap_and_pack_quad_uvs(&mut tee, Some(&qr_tee), 45.0, 0.01);
        assert_eq!(uv_tee.overlapping_charts, 0);
        assert!(
            uv_tee.charts <= 7,
            "punctured developable unroller should keep Pipe Tee <= 7 charts, got {}",
            uv_tee.charts
        );
        assert!(
            uv_tee.omega_p95_deg < 1.5,
            "isometric cylinder + planar cap Tee should have omega_p95 < 1.5 deg, got {}",
            uv_tee.omega_p95_deg
        );
        assert_eq!(crate::tissot::uv_distortion(&tee, true).folded_area_frac, 0.0);
        assert!(qr_tee
            .quads
            .iter()
            .all(|q| crate::quad::quad_uvs_continuous(&tee, q)));

        // OpenSubdiv USDA: 4 closed C0 `10.0` crease loops (3 circular cap rims + 1 Steinmetz saddle loop)
        let asset_tee = AssetState {
            mesh: tee,
            uv_report: Some(uv_tee),
            quad_report: Some(Arc::new(qr_tee)),
            ..AssetState::new()
        };
        let usda_tee = export_usda(&asset_tee, 1.0);
        assert!(usda_tee.contains("uniform token subdivisionScheme = \"catmullClark\""));
        assert!(usda_tee.contains("float[] creaseSharpnesses = [10.0, 10.0, 10.0, 10.0]"));
    }

    #[test]
    fn pointed_cone_single_sector_uv_and_sphere_nozzle_paving() {
        use crate::mesh::{AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;
        let tau = std::f64::consts::TAU;

        // 1. Pointed Cone (`R = 1.0`, `H = 2.0`, `24`-gon base): verify `S_l = 1.000` + `33 -> 2` UV charts!
        let mut cone = Mesh::new("pointed_cone_uv");
        let r_base = 1.0_f64;
        let h_cone = 2.0_f64;
        let m_rim = 24usize;
        let semi_angle = (r_base / h_cone).atan();
        cone.surfaces.push(AnalyticSurface::Cone {
            origin: Vec3::new(0.0, 0.0, h_cone),
            axis: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            base_radius: 0.0,
            semi_angle,
        });
        cone.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::ZERO,
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let mut rim_v = Vec::with_capacity(m_rim);
        for k in 0..m_rim {
            let th = tau * (k as f64) / (m_rim as f64);
            let vi = cone.verts.len();
            cone.verts.push(Vec3::new(r_base * th.cos(), r_base * th.sin(), 0.0));
            rim_v.push(vi);
        }
        let v_apex = cone.verts.len();
        cone.verts.push(Vec3::new(0.0, 0.0, h_cone));
        let v_base_c = cone.verts.len();
        cone.verts.push(Vec3::ZERO);
        for k in 0..m_rim {
            let kn = (k + 1) % m_rim;
            cone.tris.push([rim_v[k], rim_v[kn], v_apex]);
            cone.tri_surface.push(Some(SurfaceRef::new(0, true)));
            cone.tris.push([v_base_c, rim_v[kn], rim_v[k]]);
            cone.tri_surface.push(Some(SurfaceRef::new(1, true)));
        }
        assert!(cone.stats().watertight);

        let qr_cone = quadrify_retopo(
            &mut cone,
            QuadOptions {
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        assert!(cone.stats().watertight);
        assert_eq!(qr_cone.residual_tris.len(), 0);
        assert!(
            (qr_cone.loop_simplicity - 1.0).abs() < 1e-6,
            "cone S_l={} irreg={} q={}",
            qr_cone.loop_simplicity,
            qr_cone.irregular_verts,
            qr_cone.quads.len()
        );

        let uv_cone = crate::uv::unwrap_and_pack_quad_uvs(&mut cone, Some(&qr_cone), 45.0, 0.01);
        assert!(
            uv_cone.charts <= 3,
            "pointed cone must unroll into <= 3 charts (down from 33), got {}",
            uv_cone.charts
        );
        assert!(
            uv_cone.omega_p95_deg < 4.5,
            "paper-cone polar sector + planar base must have omega_p95 < 4.5 deg, got {}",
            uv_cone.omega_p95_deg
        );
        assert_eq!(crate::tissot::uv_distortion(&cone, true).folded_area_frac, 0.0);
        assert!(qr_cone
            .quads
            .iter()
            .all(|q| crate::quad::quad_uvs_continuous(&cone, q)));

        // 2. Nozzle on Full Closed Sphere (`R_sph = 1.0`, `r_noz = 0.35` along +Z) with odd `17`-gon CSG seam
        //    meeting a `16`-gon flat nozzle tip cap -> resamples to `16`-gon, paves punctured Cube-Sphere
        //    with exact `S_l = 1.000` and Gauss-Bonnet minimum `16` irregular vertices (`8 + 4 + 4`)!
        let mut vessel = Mesh::new("sphere_nozzle_vessel");
        let r_sph = 1.0_f64;
        let r_noz = 0.35_f64;
        let z_noz_base = (r_sph * r_sph - r_noz * r_noz).sqrt();
        let z_noz_tip = 1.6_f64;
        let m_odd = 17usize;
        let m_cap = 16usize;

        vessel.surfaces.push(AnalyticSurface::Sphere {
            center: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: r_sph,
        });
        vessel.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::ZERO,
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: r_noz,
        });
        vessel.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, z_noz_tip),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });

        // Build sphere body from `z_noz_base` (`phi_0 = asin(r_noz / r_sph)`) down to south pole `-Z`
        let mut ring_prev = Vec::with_capacity(m_odd);
        for j in 0..m_odd {
            let th = tau * (j as f64) / (m_odd as f64);
            let vi = vessel.verts.len();
            vessel.verts.push(Vec3::new(r_noz * th.cos(), r_noz * th.sin(), z_noz_base));
            ring_prev.push(vi);
        }
        let saddle_ring = ring_prev.clone();
        let phi_0 = (r_noz / r_sph).asin();
        let n_lat = 8usize;
        for lat in 1..n_lat {
            let phi = phi_0 + (std::f64::consts::PI - phi_0) * (lat as f64) / (n_lat as f64);
            let (sp, cp) = phi.sin_cos();
            let mut ring_cur = Vec::with_capacity(m_odd);
            for j in 0..m_odd {
                let th = tau * (j as f64) / (m_odd as f64);
                let vi = vessel.verts.len();
                vessel
                    .verts
                    .push(Vec3::new(r_sph * sp * th.cos(), r_sph * sp * th.sin(), r_sph * cp));
                ring_cur.push(vi);
            }
            for j in 0..m_odd {
                let jn = (j + 1) % m_odd;
                vessel.tris.push([ring_prev[j], ring_cur[j], ring_cur[jn]]);
                vessel.tris.push([ring_prev[j], ring_cur[jn], ring_prev[jn]]);
                vessel.tri_surface.push(Some(SurfaceRef::new(0, true)));
                vessel.tri_surface.push(Some(SurfaceRef::new(0, true)));
            }
            ring_prev = ring_cur;
        }
        let v_south = vessel.verts.len();
        vessel.verts.push(Vec3::new(0.0, 0.0, -r_sph));
        for j in 0..m_odd {
            let jn = (j + 1) % m_odd;
            vessel.tris.push([ring_prev[j], v_south, ring_prev[jn]]);
            vessel.tri_surface.push(Some(SurfaceRef::new(0, true)));
        }

        // Nozzle cylinder connecting odd `17`-gon `saddle_ring` to even `16`-gon `tip_ring`
        let mut tip_ring = Vec::with_capacity(m_cap);
        for i in 0..m_cap {
            let th = tau * (i as f64) / (m_cap as f64);
            let vi = vessel.verts.len();
            vessel
                .verts
                .push(Vec3::new(r_noz * th.cos(), r_noz * th.sin(), z_noz_tip));
            tip_ring.push(vi);
        }
        let mut is = 0usize;
        let mut it = 0usize;
        while is < m_odd || it < m_cap {
            let s0 = saddle_ring[is % m_odd];
            let s1 = saddle_ring[(is + 1) % m_odd];
            let t0 = tip_ring[it % m_cap];
            let t1 = tip_ring[(it + 1) % m_cap];
            let take_s = if is >= m_odd {
                false
            } else if it >= m_cap {
                true
            } else {
                ((is + 1) as f64 / m_odd as f64) <= ((it + 1) as f64 / m_cap as f64)
            };
            if take_s {
                vessel.tris.push([s0, s1, t0]);
                is += 1;
            } else {
                vessel.tris.push([s0, t1, t0]);
                it += 1;
            }
            vessel.tri_surface.push(Some(SurfaceRef::new(1, true)));
        }
        let v_tip_c = vessel.verts.len();
        vessel.verts.push(Vec3::new(0.0, 0.0, z_noz_tip));
        for i in 0..m_cap {
            vessel.tris.push([v_tip_c, tip_ring[i], tip_ring[(i + 1) % m_cap]]);
            vessel.tri_surface.push(Some(SurfaceRef::new(2, true)));
        }
        assert!(vessel.stats().watertight);

        let qr_ves = quadrify_retopo(
            &mut vessel,
            QuadOptions {
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        assert!(vessel.stats().watertight);
        assert_eq!(vessel.stats().winding_conflicts, 0);
        assert_eq!(qr_ves.residual_tris.len(), 0);
        assert!(
            (qr_ves.loop_simplicity - 1.0).abs() < 1e-6,
            "sphere + nozzle vessel must achieve exact S_l = 1.000, got {}",
            qr_ves.loop_simplicity
        );
        assert_eq!(
            qr_ves.irregular_verts, 16,
            "expected Gauss-Bonnet minimum 16 irregular verts (8 Cube-Sphere + 4 cap + 4 saddle), got {}",
            qr_ves.irregular_verts
        );
        assert_eq!(TriBvh::build(&vessel).count_self_intersections(&vessel, 64), 0);

        // Item 1a: Punctured Cube-Sphere UV chart welding (`35 -> <= 8` charts!)
        let uv_ves = crate::uv::unwrap_and_pack_quad_uvs(&mut vessel, Some(&qr_ves), 45.0, 0.01);
        assert!(
            uv_ves.charts <= 8,
            "punctured Cube-Sphere vessel should weld to <= 8 UV charts (6 sphere faces + nozzle + cap), got {}",
            uv_ves.charts
        );
        assert_eq!(uv_ves.overlapping_charts, 0);
        assert!(uv_ves.coverage >= 0.40, "expected >= 40% UV coverage, got {}", uv_ves.coverage);
    }

    #[test]
    fn raw_stl_quadrics_c1_fillet_multipart_assembly_and_organic_motorcycle_retopo() {
        use crate::mesh::{ortho_ref_dir, AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;
        use crate::uv::unwrap_and_pack_quad_uvs;

        let tau = std::f64::consts::TAU;
        let opts = QuadOptions {
            retopo: true,
            all_quads: true,
            ..QuadOptions::default()
        };

        // 1. Raw binary STL Pointed Cone (`Cone` + `Plane`, surfaces stripped via binary STL round-trip)
        let mut cone_m = Mesh::new("raw_cone");
        let n_seg = 24usize;
        let r_base = 1.4_f64;
        let h_cone = 2.6_f64;
        let v_apex = 0usize;
        let v_bot_c = 1usize;
        cone_m.verts.push(Vec3::new(0.0, 0.0, h_cone));
        cone_m.verts.push(Vec3::new(0.0, 0.0, 0.0));
        for i in 0..n_seg {
            let th = tau * (i as f64) / (n_seg as f64);
            cone_m
                .verts
                .push(Vec3::new(r_base * th.cos(), r_base * th.sin(), 0.0));
        }
        for i in 0..n_seg {
            let a = 2 + i;
            let b = 2 + (i + 1) % n_seg;
            cone_m.tris.push([a, b, v_apex]);
            cone_m.tris.push([v_bot_c, b, a]);
        }
        let stl_cone = export_stl_binary(&cone_m);
        let mut raw_cone = parse_stl(&stl_cone, "raw_cone_stl").unwrap();
        weld(&mut raw_cone, 1e-5);
        assert!(!raw_cone.has_surfaces());
        let qr_cone = quadrify_retopo(&mut raw_cone, opts);
        assert!(raw_cone.stats().watertight);
        assert!(
            raw_cone
                .surfaces
                .iter()
                .any(|s| matches!(s, AnalyticSurface::Cone { .. })),
            "raw binary STL cone must auto-detect AnalyticSurface::Cone"
        );
        assert_eq!(qr_cone.residual_tris.len(), 0);
        assert!((qr_cone.loop_simplicity - 1.0).abs() < 1e-6);
        let uv_cone = unwrap_and_pack_quad_uvs(&mut raw_cone, Some(&qr_cone), 45.0, 0.01);
        assert!(
            uv_cone.charts <= 3,
            "raw STL pointed cone must unroll to <= 3 UV charts, got {}",
            uv_cone.charts
        );

        // 2. Raw binary STL Partial 90° Torus Pipe Elbow (`Plücker` normal-line axis recovery!)
        let mut elbow = Mesh::new("raw_elbow");
        let maj_r = 3.0_f64;
        let min_r = 0.75_f64;
        let n_u = 16usize;
        let n_v = 16usize;
        let mut rings = Vec::with_capacity(n_u + 1);
        for iu in 0..=n_u {
            let u = std::f64::consts::FRAC_PI_2 * (iu as f64 / n_u as f64);
            let c_ring = Vec3::new(maj_r * u.cos(), maj_r * u.sin(), 0.0);
            let e_rad = Vec3::new(u.cos(), u.sin(), 0.0);
            let mut ring = Vec::with_capacity(n_v);
            for iv in 0..n_v {
                let v = tau * (iv as f64 / n_v as f64);
                let pos = c_ring + e_rad * (min_r * v.cos()) + Vec3::new(0.0, 0.0, min_r * v.sin());
                let id = elbow.verts.len();
                elbow.verts.push(pos);
                ring.push(id);
            }
            rings.push(ring);
        }
        for iu in 0..n_u {
            for iv in 0..n_v {
                let ivn = (iv + 1) % n_v;
                let a = rings[iu][iv];
                let b = rings[iu + 1][iv];
                let c = rings[iu + 1][ivn];
                let d = rings[iu][ivn];
                elbow.tris.push([a, b, c]);
                elbow.tris.push([a, c, d]);
            }
        }
        // End caps at `u = 0` (`normal = -Y`) and `u = pi/2` (`normal = -X`)
        let c_start = elbow.verts.len();
        elbow.verts.push(Vec3::new(maj_r, 0.0, 0.0));
        let c_end = elbow.verts.len();
        elbow.verts.push(Vec3::new(0.0, maj_r, 0.0));
        for iv in 0..n_v {
            let ivn = (iv + 1) % n_v;
            elbow.tris.push([c_start, rings[0][iv], rings[0][ivn]]);
            elbow.tris.push([c_end, rings[n_u][ivn], rings[n_u][iv]]);
        }
        assert!(elbow.stats().watertight);
        let stl_elbow = export_stl_binary(&elbow);
        let mut raw_elbow = parse_stl(&stl_elbow, "raw_elbow_stl").unwrap();
        weld(&mut raw_elbow, 1e-5);
        let qr_elbow = quadrify_retopo(&mut raw_elbow, opts);
        assert!(raw_elbow.stats().watertight);
        assert!(
            raw_elbow
                .surfaces
                .iter()
                .any(|s| matches!(s, AnalyticSurface::Torus { .. })),
            "raw binary STL 90° elbow must auto-detect AnalyticSurface::Torus via Plücker axis fit"
        );
        assert_eq!(qr_elbow.residual_tris.len(), 0);
        assert!(
            (qr_elbow.loop_simplicity - 1.0).abs() < 1e-6,
            "raw STL 90° elbow expected S_l = 1.000, got {}",
            qr_elbow.loop_simplicity
        );

        // 3. Raw binary STL C^1 Vertical-Filleted Box (`4` flat walls tangent to `4` 90° cylinder fillets!)
        let mut fbox = Mesh::new("raw_fillet_box");
        let hx = 1.5_f64;
        let hy = 1.0_f64;
        let rf = 0.45_f64;
        let hz = 1.2_f64;
        let corners = [
            (hx, hy, 0.0_f64),
            (-hx, hy, std::f64::consts::FRAC_PI_2),
            (-hx, -hy, std::f64::consts::PI),
            (hx, -hy, 3.0 * std::f64::consts::FRAC_PI_2),
        ];
        let mut prof: Vec<[f64; 2]> = Vec::new();
        for &(cx, cy, a0) in &corners {
            for s in 0..=4 {
                let a = a0 + std::f64::consts::FRAC_PI_2 * (s as f64 / 4.0);
                prof.push([cx + rf * a.cos(), cy + rf * a.sin()]);
            }
        }
        let np = prof.len();
        for &z in &[0.0_f64, hz] {
            for &[x, y] in &prof {
                fbox.verts.push(Vec3::new(x, y, z));
            }
        }
        let vc_bot = fbox.verts.len();
        fbox.verts.push(Vec3::new(0.0, 0.0, 0.0));
        let vc_top = fbox.verts.len();
        fbox.verts.push(Vec3::new(0.0, 0.0, hz));
        for i in 0..np {
            let j = (i + 1) % np;
            let b0 = i;
            let b1 = j;
            let t0 = np + i;
            let t1 = np + j;
            fbox.tris.push([b0, b1, t1]);
            fbox.tris.push([b0, t1, t0]);
            fbox.tris.push([vc_bot, b1, b0]);
            fbox.tris.push([vc_top, t0, t1]);
        }
        let stl_fbox = export_stl_binary(&fbox);
        let mut raw_fbox = parse_stl(&stl_fbox, "raw_fbox_stl").unwrap();
        weld(&mut raw_fbox, 1e-5);
        let qr_fbox = quadrify_retopo(&mut raw_fbox, opts);
        assert!(raw_fbox.stats().watertight);
        let plane_cnt = raw_fbox
            .surfaces
            .iter()
            .filter(|s| matches!(s, AnalyticSurface::Plane { .. }))
            .count();
        let cyl_cnt = raw_fbox
            .surfaces
            .iter()
            .filter(|s| matches!(s, AnalyticSurface::Cylinder { .. }))
            .count();
        assert!(
            plane_cnt >= 6 && cyl_cnt == 4,
            "C^1 filleted box must peel 6 planes + 4 corner cylinders from raw STL, got planes={plane_cnt} cyls={cyl_cnt}"
        );
        assert_eq!(qr_fbox.residual_tris.len(), 0);
        assert!(
            (qr_fbox.loop_simplicity - 1.0).abs() < 1e-6,
            "raw STL C^1 filleted box expected S_l = 1.000, got {}",
            qr_fbox.loop_simplicity
        );

        // 4. Multi-part touching assembly (`base` + `pin`) preserves parts, quads, baked PBR, & hulls
        let mut assy = Mesh::new("assy");
        assy.part_names = vec!["base".to_string(), "pin".to_string()];
        assy.materials = vec![
            PbrMaterial {
                name: "slate".to_string(),
                base_color: [0.2, 0.3, 0.45, 1.0],
                metallic: 0.7,
                roughness: 0.3,
                ..PbrMaterial::default()
            },
            PbrMaterial {
                name: "copper".to_string(),
                base_color: [0.85, 0.45, 0.2, 1.0],
                metallic: 0.8,
                roughness: 0.25,
                ..PbrMaterial::default()
            },
        ];
        // Part 0 (`base`): box `[-1..1] x [-1..1] x [0..0.4]` with exact planar surfaces
        let b_pts = [
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
            Vec3::new(-1.0, -1.0, 0.4),
            Vec3::new(1.0, -1.0, 0.4),
            Vec3::new(1.0, 1.0, 0.4),
            Vec3::new(-1.0, 1.0, 0.4),
        ];
        assy.verts.extend_from_slice(&b_pts);
        let b_quads = [
            ([0, 3, 2, 1], Vec3::new(0.0, 0.0, -1.0), Vec3::ZERO),
            ([4, 5, 6, 7], Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.4)),
            ([0, 1, 5, 4], Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, -1.0, 0.0)),
            ([1, 2, 6, 5], Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            ([2, 3, 7, 6], Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            ([3, 0, 4, 7], Vec3::new(-1.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)),
        ];
        for (qv, n, o) in b_quads {
            let sid = assy.surfaces.len() as u16;
            assy.surfaces.push(AnalyticSurface::Plane {
                origin: o,
                normal: n,
                ref_dir: ortho_ref_dir(n, None),
            });
            assy.tris.push([qv[0], qv[1], qv[2]]);
            assy.tris.push([qv[0], qv[2], qv[3]]);
            assy.tri_part.extend_from_slice(&[0, 0]);
            assy.tri_mat.extend_from_slice(&[0, 0]);
            assy.tri_surface
                .extend_from_slice(&[Some(SurfaceRef::new(sid, true)); 2]);
        }
        // Part 1 (`pin`): cylinder sitting flush on `z = 0.4..1.4`
        let sid_cyl = assy.surfaces.len() as u16;
        assy.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::new(0.0, 0.0, 0.4),
            axis: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: 0.35,
        });
        let sid_pbot = assy.surfaces.len() as u16;
        assy.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, 0.4),
            normal: Vec3::new(0.0, 0.0, -1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let sid_ptop = assy.surfaces.len() as u16;
        assy.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, 1.4),
            normal: Vec3::new(0.0, 0.0, 1.0),
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let p_base = assy.verts.len();
        for &z in &[0.4_f64, 1.4_f64] {
            for i in 0..16 {
                let th = tau * (i as f64) / 16.0;
                assy.verts.push(Vec3::new(0.35 * th.cos(), 0.35 * th.sin(), z));
            }
        }
        let pc_bot = assy.verts.len();
        assy.verts.push(Vec3::new(0.0, 0.0, 0.4));
        let pc_top = assy.verts.len();
        assy.verts.push(Vec3::new(0.0, 0.0, 1.4));
        for i in 0..16 {
            let j = (i + 1) % 16;
            let b0 = p_base + i;
            let b1 = p_base + j;
            let t0 = p_base + 16 + i;
            let t1 = p_base + 16 + j;
            assy.tris.push([b0, b1, t1]);
            assy.tris.push([b0, t1, t0]);
            assy.tri_part.extend_from_slice(&[1, 1]);
            assy.tri_mat.extend_from_slice(&[1, 1]);
            assy.tri_surface
                .extend_from_slice(&[Some(SurfaceRef::new(sid_cyl, true)); 2]);
            assy.tris.push([pc_bot, b1, b0]);
            assy.tri_part.push(1);
            assy.tri_mat.push(1);
            assy.tri_surface.push(Some(SurfaceRef::new(sid_pbot, true)));
            assy.tris.push([pc_top, t0, t1]);
            assy.tri_part.push(1);
            assy.tri_mat.push(1);
            assy.tri_surface.push(Some(SurfaceRef::new(sid_ptop, true)));
        }

        let qr_assy = quadrify_retopo(&mut assy, opts);
        assert_eq!(assy.used_part_ids(), vec![0, 1]);
        assert_eq!(qr_assy.residual_tris.len(), 0);
        assert!((qr_assy.loop_simplicity - 1.0).abs() < 1e-6);
        let uv_assy = unwrap_and_pack_quad_uvs(&mut assy, Some(&qr_assy), 45.0, 0.01);
        assert_eq!(uv_assy.overlapping_charts, 0);
        let br_assy = bake_pbr_maps(&assy, &assy, 64, 8).unwrap();
        assert!(br_assy.albedo_png.is_some() && br_assy.orm_png.is_some());
        let hr_assy = decompose_convex_hulls_per_part(&assy, 4, 0.08, 32);
        assert!(hr_assy.hulls.iter().any(|h| h.name.starts_with("UCX_base")));
        assert!(hr_assy.hulls.iter().any(|h| h.name.starts_with("UCX_pin")));

        // 5. Organic Freeform 4-RoSy Motorcycle-Graph Retopology (`statue` without analytic surfaces)
        let mut statue = generate_scan_fixture("statue", 4, 0.004, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut statue, 1e-5);
        fix_normals(&mut statue);
        let orig_tris = statue.tris.len();
        assert!(statue.stats().watertight && !statue.has_surfaces());
        let qr_org = quadrify_retopo(&mut statue, opts);
        let st_org = statue.stats();
        assert!(
            st_org.watertight && st_org.non_manifold_edges == 0 && st_org.winding_conflicts == 0,
            "organic motorcycle retopo must stay strictly watertight: B={} NM={} WC={}",
            st_org.boundary_edges,
            st_org.non_manifold_edges,
            st_org.winding_conflicts
        );
        assert_eq!(qr_org.residual_tris.len(), 0);
        assert!(
            qr_org.quads.len() < orig_tris * 2,
            "motorcycle chart retopo should produce compact structured quads (< {} quads), got {}",
            orig_tris * 2,
            qr_org.quads.len()
        );
        let uv_org = unwrap_and_pack_quad_uvs(&mut statue, Some(&qr_org), 45.0, 0.01);
        assert_eq!(uv_org.overlapping_charts, 0);
    }

    #[test]
    fn target_quad_density_control_and_authored_sweep_preservation() {
        use crate::mesh::{AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;

        // 1. Closed analytic sphere: coarse OpenSubdiv cage (`quads=36` -> `6*2^2 = 24` quads)
        //    vs dense mid-poly (`quads=600` -> `6*10^2 = 600` quads), both `S_l = 1.000`!
        let make_tagged_sphere = || -> Mesh {
            let mut m = Mesh::new("sphere");
            let r = 1.0_f64;
            let n_lat = 12usize;
            let n_lon = 24usize;
            m.verts.push(Vec3::new(0.0, 0.0, -r)); // 0: south pole
            for i in 1..n_lat {
                let phi = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (i as f64) / (n_lat as f64);
                let (sp, cp) = phi.sin_cos();
                for j in 0..n_lon {
                    let th = std::f64::consts::TAU * (j as f64) / (n_lon as f64);
                    let (st, ct) = th.sin_cos();
                    m.verts.push(Vec3::new(r * cp * ct, r * cp * st, r * sp));
                }
            }
            let north = m.verts.len();
            m.verts.push(Vec3::new(0.0, 0.0, r));
            for j in 0..n_lon {
                let nj = (j + 1) % n_lon;
                m.tris.push([0, 1 + nj, 1 + j]);
            }
            for i in 0..(n_lat - 2) {
                let row0 = 1 + i * n_lon;
                let row1 = 1 + (i + 1) * n_lon;
                for j in 0..n_lon {
                    let nj = (j + 1) % n_lon;
                    m.tris.push([row0 + j, row0 + nj, row1 + nj]);
                    m.tris.push([row0 + j, row1 + nj, row1 + j]);
                }
            }
            let last_row = 1 + (n_lat - 2) * n_lon;
            for j in 0..n_lon {
                let nj = (j + 1) % n_lon;
                m.tris.push([last_row + j, last_row + nj, north]);
            }
            m.surfaces.push(AnalyticSurface::Sphere {
                center: Vec3::ZERO,
                axis: Vec3::new(0.0, 0.0, 1.0),
                ref_dir: Vec3::new(1.0, 0.0, 0.0),
                radius: r,
            });
            m.tri_surface = vec![Some(SurfaceRef::new(0, true)); m.tris.len()];
            m
        };
        let mut sph_coarse = make_tagged_sphere();
        let qr_sc = quadrify_retopo(
            &mut sph_coarse,
            QuadOptions {
                retopo: true,
                all_quads: true,
                target_quads: Some(30),
                ..QuadOptions::default()
            },
        );
        assert_eq!(qr_sc.residual_tris.len(), 0);
        assert!((qr_sc.loop_simplicity - 1.0).abs() < 1e-6);

        let mut sph_fine = make_tagged_sphere();
        let qr_sf = quadrify_retopo(
            &mut sph_fine,
            QuadOptions {
                retopo: true,
                all_quads: true,
                target_quads: Some(600),
                ..QuadOptions::default()
            },
        );
        assert_eq!(qr_sf.residual_tris.len(), 0);
        assert!((qr_sf.loop_simplicity - 1.0).abs() < 1e-6);
        assert!(
            qr_sf.quads.len() >= qr_sc.quads.len() * 6,
            "fine sphere target_quads should exceed coarse cage by >= 6x ({} vs {})",
            qr_sf.quads.len(),
            qr_sc.quads.len()
        );

        // 2. Plain polyhedral box (`size=0.5` on `4 x 2 x 1` box -> `8x4*2 + 8x2*2 + 4x2*2 = 112` quads, `S_l = 1.000`)
        let mut bx = Mesh::new("box");
        let pts = [
            Vec3::new(-2.0, -1.0, -0.5),
            Vec3::new(2.0, -1.0, -0.5),
            Vec3::new(2.0, 1.0, -0.5),
            Vec3::new(-2.0, 1.0, -0.5),
            Vec3::new(-2.0, -1.0, 0.5),
            Vec3::new(2.0, -1.0, 0.5),
            Vec3::new(2.0, 1.0, 0.5),
            Vec3::new(-2.0, 1.0, 0.5),
        ];
        bx.verts.extend_from_slice(&pts);
        bx.tris = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            [1, 2, 6], [1, 6, 5],
        ];
        let qr_bx = quadrify_retopo(
            &mut bx,
            QuadOptions {
                retopo: true,
                all_quads: true,
                quad_size: Some(0.5),
                ..QuadOptions::default()
            },
        );
        assert_eq!(qr_bx.residual_tris.len(), 0);
        assert_eq!(qr_bx.quads.len(), 112);
        assert!((qr_bx.loop_simplicity - 1.0).abs() < 1e-6);

        // 3. Organic `statue`: coarse `quads=70` vs fine `quads=500`
        let make_statue = || -> Mesh {
            let mut s = generate_scan_fixture("statue", 5, 0.002, 0, 0, 0.0, 1.0).unwrap();
            weld(&mut s, 1e-5);
            fix_normals(&mut s);
            s
        };
        let mut st_lo = make_statue();
        let qr_lo = quadrify_retopo(
            &mut st_lo,
            QuadOptions {
                retopo: true,
                all_quads: true,
                target_quads: Some(70),
                ..QuadOptions::default()
            },
        );
        let mut st_hi = make_statue();
        let qr_hi = quadrify_retopo(
            &mut st_hi,
            QuadOptions {
                retopo: true,
                all_quads: true,
                target_quads: Some(500),
                ..QuadOptions::default()
            },
        );
        assert_eq!(qr_lo.residual_tris.len(), 0);
        assert_eq!(qr_hi.residual_tris.len(), 0);
        assert!(st_lo.stats().watertight && st_hi.stats().watertight);
        assert!(
            qr_hi.quads.len() > qr_lo.quads.len() * 2,
            "fine organic quads={} must exceed coarse quads={} ({} vs {})",
            500,
            70,
            qr_hi.quads.len(),
            qr_lo.quads.len()
        );

        // 4. Curved freeform 3D swept tube (`M x N` authored quad mantle + 2 triangulated 16-gon planar caps)
        let mut sweep = Mesh::new("curved_sweep");
        let n_seg = 16usize;
        let n_rings = 9usize;
        let mut rings = Vec::with_capacity(n_rings);
        for ir in 0..n_rings {
            let u = ir as f64 / (n_rings - 1) as f64;
            let cx = 2.4 * u;
            let cz = 0.28 * (u * std::f64::consts::PI).sin();
            let rad = 0.35 * (1.0 - 0.25 * u);
            let mut ring = Vec::with_capacity(n_seg);
            for j in 0..n_seg {
                let a = std::f64::consts::TAU * (j as f64) / (n_seg as f64);
                let id = sweep.verts.len();
                sweep.verts.push(Vec3::new(cx, rad * a.cos(), cz + rad * a.sin()));
                ring.push(id);
            }
            rings.push(ring);
        }
        for ir in 0..(n_rings - 1) {
            for j in 0..n_seg {
                let nj = (j + 1) % n_seg;
                let q = [rings[ir][j], rings[ir + 1][j], rings[ir + 1][nj], rings[ir][nj]];
                let t0 = sweep.tris.len();
                sweep.tris.push([q[0], q[1], q[2]]);
                sweep.tris.push([q[0], q[2], q[3]]);
                sweep.source_quads.push([t0, t0 + 1]);
            }
        }
        // Triangulate start cap (`-X`) and end cap (`+X`) as triangle fans
        for j in 1..(n_seg - 1) {
            sweep.tris.push([rings[0][0], rings[0][j + 1], rings[0][j]]);
        }
        for j in 1..(n_seg - 1) {
            let last = n_rings - 1;
            sweep.tris.push([rings[last][0], rings[last][j], rings[last][j + 1]]);
        }
        fix_normals(&mut sweep);
        assert!(sweep.stats().watertight);
        let qr_sw = quadrify_retopo(
            &mut sweep,
            QuadOptions {
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        assert!(sweep.stats().watertight && sweep.stats().non_manifold_edges == 0);
        assert_eq!(qr_sw.residual_tris.len(), 0);
        assert!(
            (qr_sw.loop_simplicity - 1.0).abs() < 1e-6,
            "curved freeform sweep with O-grid end-caps must preserve S_l = 1.000, got {:.4}",
            qr_sw.loop_simplicity
        );
    }

    #[test]
    fn beveled_multi_hole_plate_paves_structured_cartesian_grid() {
        use crate::mesh::{ortho_ref_dir, AnalyticSurface, SurfaceRef};
        use crate::quad::quadrify_retopo;
        use std::f64::consts::{FRAC_PI_2, TAU};

        // Build a watertight 2-part assembly:
        // Part 0 ("plate"): 0.24 x 0.16 x 0.02 plate with `segs=3` vertical corner bevels (r=0.012)
        //                   and 2 circular through-bores (`16` segs each, r=0.014 at x = ±0.055, y = 0).
        // Part 1 ("pin"):   standalone cylinder so `quadrify_retopo_multipart` is also exercised.
        let mut m = Mesh::new("beveled_plate_assy");
        m.part_names = vec!["plate".to_string(), "pin".to_string()];

        let hx = 0.12_f64;
        let hy = 0.08_f64;
        let hz = 0.02_f64;
        let rb = 0.012_f64;
        let segs_c = 3usize;
        let z_ax = Vec3::new(0.0, 0.0, 1.0);

        // Surfaces:
        // 0: +Z top plane, 1: -Z bottom plane,
        // 2..6: +Y, -Y, +X, -X side planes,
        // 6..10: 4 corner bevel cylinders,
        // 10..12: 2 bore cylinders,
        // 12..15: part-1 pin cylinder + caps
        m.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, hz),
            normal: z_ax,
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        m.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::ZERO,
            normal: -z_ax,
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        for (o, n) in [
            (Vec3::new(0.0, hy, 0.0), Vec3::new(0.0, 1.0, 0.0)),
            (Vec3::new(0.0, -hy, 0.0), Vec3::new(0.0, -1.0, 0.0)),
            (Vec3::new(hx, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(-hx, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)),
        ] {
            m.surfaces.push(AnalyticSurface::Plane {
                origin: o,
                normal: n,
                ref_dir: ortho_ref_dir(n, None),
            });
        }
        let corners = [
            (hx - rb, -hy + rb, -FRAC_PI_2),
            (hx - rb, hy - rb, 0.0),
            (-hx + rb, hy - rb, FRAC_PI_2),
            (-hx + rb, -hy + rb, std::f64::consts::PI),
        ];
        for &(cx, cy, _) in &corners {
            m.surfaces.push(AnalyticSurface::Cylinder {
                origin: Vec3::new(cx, cy, 0.0),
                axis: z_ax,
                ref_dir: Vec3::new(1.0, 0.0, 0.0),
                radius: rb,
            });
        }
        let bores = [(-0.055_f64, 0.0_f64), (0.055_f64, 0.0_f64)];
        let r_bore = 0.014_f64;
        let m_bore = 16usize;
        for &(bx, by) in &bores {
            m.surfaces.push(AnalyticSurface::Cylinder {
                origin: Vec3::new(bx, by, 0.0),
                axis: z_ax,
                ref_dir: Vec3::new(1.0, 0.0, 0.0),
                radius: r_bore,
            });
        }

        // Outer CCW profile (`4 * (segs_c + 1) = 16` vertices: alternating 3 bevel arcs + 1 straight wall)
        let mut outer_xy: Vec<([f64; 2], u16)> = Vec::new();
        // Corner 0 (bottom-right: -pi/2 .. 0), wall +X (surf 4), Corner 1 (top-right: 0 .. pi/2), wall +Y (surf 2),
        // Corner 2 (top-left: pi/2 .. pi), wall -X (surf 5), Corner 3 (bottom-left: pi .. 3pi/2), wall -Y (surf 3)
        let wall_after_corner = [4u16, 2u16, 5u16, 3u16];
        for (ci, &(cx, cy, a0)) in corners.iter().enumerate() {
            let c_surf = (6 + ci) as u16;
            for s in 0..=segs_c {
                let ang = a0 + FRAC_PI_2 * (s as f64 / segs_c as f64);
                let next_surf = if s < segs_c { c_surf } else { wall_after_corner[ci] };
                outer_xy.push(([cx + rb * ang.cos(), cy + rb * ang.sin()], next_surf));
            }
        }
        let n_out = outer_xy.len();
        let mut bot_out = Vec::with_capacity(n_out);
        let mut top_out = Vec::with_capacity(n_out);
        for &([x, y], _) in &outer_xy {
            bot_out.push(m.verts.len());
            m.verts.push(Vec3::new(x, y, 0.0));
            top_out.push(m.verts.len());
            m.verts.push(Vec3::new(x, y, hz));
        }

        let push_t = |m_ref: &mut Mesh, tri: [usize; 3], surf_id: u16, same_sense: bool, part: u16| {
            m_ref.tris.push(tri);
            m_ref.tri_surface.push(Some(SurfaceRef::new(surf_id, same_sense)));
            m_ref.tri_part.push(part);
        };

        for i in 0..n_out {
            let j = (i + 1) % n_out;
            let sid = outer_xy[i].1;
            push_t(&mut m, [bot_out[i], bot_out[j], top_out[j]], sid, true, 0);
            push_t(&mut m, [bot_out[i], top_out[j], top_out[i]], sid, true, 0);
        }

        let mut bot_holes: Vec<Vec<usize>> = Vec::new();
        let mut top_holes: Vec<Vec<usize>> = Vec::new();
        for (bi, &(bx, by)) in bores.iter().enumerate() {
            let b_sid = (10 + bi) as u16;
            let mut bh = Vec::with_capacity(m_bore);
            let mut th = Vec::with_capacity(m_bore);
            for s in 0..m_bore {
                let ang = TAU * (s as f64 / m_bore as f64);
                let x = bx + r_bore * ang.cos();
                let y = by + r_bore * ang.sin();
                bh.push(m.verts.len());
                m.verts.push(Vec3::new(x, y, 0.0));
                th.push(m.verts.len());
                m.verts.push(Vec3::new(x, y, hz));
            }
            for s in 0..m_bore {
                let sn = (s + 1) % m_bore;
                // Inward normal -> `same_sense = false`
                push_t(&mut m, [bh[sn], bh[s], th[s]], b_sid, false, 0);
                push_t(&mut m, [bh[sn], th[s], th[sn]], b_sid, false, 0);
            }
            bot_holes.push(bh);
            top_holes.push(th);
        }

        // Triangulate top (`+Z`) and bottom (`-Z`) holed beveled caps using 2D bridge + ear-clip
        let mut cap_pts_2d: Vec<[f64; 2]> = outer_xy.iter().map(|&(p, _)| p).collect();
        let outer_loc: Vec<usize> = (0..n_out).collect();
        let mut holes_cw_loc: Vec<Vec<usize>> = Vec::new();
        for &(bx, by) in &bores {
            let base = cap_pts_2d.len();
            for s in 0..m_bore {
                let ang = TAU * (s as f64 / m_bore as f64);
                cap_pts_2d.push([bx + r_bore * ang.cos(), by + r_bore * ang.sin()]);
            }
            holes_cw_loc.push((0..m_bore).rev().map(|s| base + s).collect());
        }
        let map_top = |lid: usize| -> usize {
            if lid < n_out {
                top_out[lid]
            } else {
                let rem = lid - n_out;
                top_holes[rem / m_bore][rem % m_bore]
            }
        };
        let map_bot = |lid: usize| -> usize {
            if lid < n_out {
                bot_out[lid]
            } else {
                let rem = lid - n_out;
                bot_holes[rem / m_bore][rem % m_bore]
            }
        };
        let cap_quads = crate::pave::pave_2d_pocket_all_quads(&mut cap_pts_2d, &outer_loc, &holes_cw_loc, 0.08).unwrap();
        let extra_cnt = cap_pts_2d.len() - (n_out + bores.len() * m_bore);
        let top_extra_base = m.verts.len();
        for &[x, y] in &cap_pts_2d[(n_out + bores.len() * m_bore)..] {
            m.verts.push(Vec3::new(x, y, hz));
        }
        let bot_extra_base = m.verts.len();
        for &[x, y] in &cap_pts_2d[(n_out + bores.len() * m_bore)..] {
            m.verts.push(Vec3::new(x, y, 0.0));
        }
        let _ = extra_cnt;
        let map_top_all = |lid: usize| -> usize {
            let fixed = n_out + bores.len() * m_bore;
            if lid < fixed { map_top(lid) } else { top_extra_base + (lid - fixed) }
        };
        let map_bot_all = |lid: usize| -> usize {
            let fixed = n_out + bores.len() * m_bore;
            if lid < fixed { map_bot(lid) } else { bot_extra_base + (lid - fixed) }
        };
        for q in &cap_quads {
            push_t(&mut m, [map_top_all(q[0]), map_top_all(q[1]), map_top_all(q[2])], 0, true, 0);
            push_t(&mut m, [map_top_all(q[0]), map_top_all(q[2]), map_top_all(q[3])], 0, true, 0);
            push_t(&mut m, [map_bot_all(q[0]), map_bot_all(q[2]), map_bot_all(q[1])], 1, true, 0);
            push_t(&mut m, [map_bot_all(q[0]), map_bot_all(q[3]), map_bot_all(q[2])], 1, true, 0);
        }

        // Part 1 ("pin"): simple watertight 16-gon cylinder offset to z = [0.04, 0.08]
        let s_pin_cyl = m.surfaces.len() as u16;
        m.surfaces.push(AnalyticSurface::Cylinder {
            origin: Vec3::new(0.0, 0.0, 0.04),
            axis: z_ax,
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
            radius: 0.01,
        });
        let s_pin_top = m.surfaces.len() as u16;
        m.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, 0.08),
            normal: z_ax,
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let s_pin_bot = m.surfaces.len() as u16;
        m.surfaces.push(AnalyticSurface::Plane {
            origin: Vec3::new(0.0, 0.0, 0.04),
            normal: -z_ax,
            ref_dir: Vec3::new(1.0, 0.0, 0.0),
        });
        let vc_bot = m.verts.len();
        m.verts.push(Vec3::new(0.0, 0.0, 0.04));
        let vc_top = m.verts.len();
        m.verts.push(Vec3::new(0.0, 0.0, 0.08));
        let mut p_bot = Vec::with_capacity(16);
        let mut p_top = Vec::with_capacity(16);
        for s in 0..16 {
            let ang = TAU * (s as f64 / 16.0);
            p_bot.push(m.verts.len());
            m.verts.push(Vec3::new(0.01 * ang.cos(), 0.01 * ang.sin(), 0.04));
            p_top.push(m.verts.len());
            m.verts.push(Vec3::new(0.01 * ang.cos(), 0.01 * ang.sin(), 0.08));
        }
        for s in 0..16 {
            let sn = (s + 1) % 16;
            push_t(&mut m, [p_bot[s], p_bot[sn], p_top[sn]], s_pin_cyl, true, 1);
            push_t(&mut m, [p_bot[s], p_top[sn], p_top[s]], s_pin_cyl, true, 1);
            push_t(&mut m, [vc_top, p_top[s], p_top[sn]], s_pin_top, true, 1);
            push_t(&mut m, [vc_bot, p_bot[sn], p_bot[s]], s_pin_bot, true, 1);
        }
        m.source_quads.clear();
        assert!(m.stats().watertight);

        let qr = quadrify_retopo(
            &mut m,
            QuadOptions {
                retopo: true,
                all_quads: true,
                ..QuadOptions::default()
            },
        );
        assert!(m.stats().watertight && m.stats().non_manifold_edges == 0);
        assert_eq!(qr.residual_tris.len(), 0);
        assert_eq!(qr.non_manifold_edges, 0);
        assert_eq!(m.used_part_count(), 2);
        assert!(
            qr.quads.len() < 1200,
            "beveled 2-hole plate + pin must not suffer 4x global subdivision bloat, got {} quads",
            qr.quads.len()
        );

        // Verify top plate (`z ~= 0.02`, part 0) is dominated by axis-aligned Cartesian grid quads
        let mut top_quads = 0usize;
        let mut axis_aligned_top_quads = 0usize;
        for q in &qr.quads {
            if q.part == Some(0)
                && q.verts
                    .iter()
                    .all(|&vi| (m.verts[vi].z - hz).abs() < 1e-5)
            {
                top_quads += 1;
                let all_ortho = (0..4).all(|s| {
                    let d = (m.verts[q.verts[(s + 1) & 3]] - m.verts[q.verts[s]]).norm();
                    d.x.abs() > 0.94 || d.y.abs() > 0.94
                });
                if all_ortho {
                    axis_aligned_top_quads += 1;
                }
            }
        }
        assert!(
            top_quads >= 24 && axis_aligned_top_quads * 100 >= top_quads * 55,
            "expected >= 55% axis-aligned Cartesian quads on beveled holed top plate, got {}/{}",
            axis_aligned_top_quads,
            top_quads
        );
    }

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    #[test]
    fn metal_gpu_fast_sdf_and_raytrace_ao_match_cpu() {
        assert!(
            crate::gpu::gpu_available(),
            "Apple Metal GPU must be available on macOS with --features gpu"
        );
        let dev = crate::gpu::gpu_device_name().unwrap_or_default();
        assert!(!dev.is_empty(), "Metal device name should be non-empty");

        let mut m = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.6), true, true);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);

        let cpu_sdf = crate::bake::bake_pbr_maps_with_options(
            &m,
            &m,
            256,
            16,
            crate::bake::AoMode::FastSdf,
            false,
        )
        .unwrap();
        let gpu_sdf = crate::bake::bake_pbr_maps_with_options(
            &m,
            &m,
            256,
            16,
            crate::bake::AoMode::FastSdf,
            true,
        )
        .unwrap();
        assert!(
            (cpu_sdf.mean_ao - gpu_sdf.mean_ao).abs() < 0.015,
            "Metal FastSdf AO mismatch: cpu={:.4} vs gpu={:.4} on {dev}",
            cpu_sdf.mean_ao,
            gpu_sdf.mean_ao
        );

        let cpu_rt = crate::bake::bake_pbr_maps_with_options(
            &m,
            &m,
            256,
            32,
            crate::bake::AoMode::Raytrace,
            false,
        )
        .unwrap();
        let gpu_rt = crate::bake::bake_pbr_maps_with_options(
            &m,
            &m,
            256,
            32,
            crate::bake::AoMode::Raytrace,
            true,
        )
        .unwrap();
        assert!(
            (cpu_rt.mean_ao - gpu_rt.mean_ao).abs() < 0.015,
            "Metal Raytrace AO mismatch: cpu={:.4} vs gpu={:.4} on {dev}",
            cpu_rt.mean_ao,
            gpu_rt.mean_ao
        );
    }
}
