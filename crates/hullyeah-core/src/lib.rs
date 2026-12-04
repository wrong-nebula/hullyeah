pub mod parallel;
pub mod math;
pub mod mesh;
pub mod bvh;
pub mod qem_policy;
pub mod repair;
pub mod remesh;
pub mod local;
pub mod subdiv;
pub mod uv_policy;
pub mod uv;
pub mod ao_policy;
pub mod gpu;
pub mod bake;
pub mod hull_policy;
pub mod hull;
pub mod physics;
pub mod form;
pub mod quad;
pub mod cad;
pub mod voxel;
pub mod png;
pub mod io;

#[cfg(test)]
mod tests {
    use std::sync::Arc;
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
    use crate::subdiv::{subdivide_loop, SubdivOptions};
    use crate::repair::{
        decimate_qem, fill_holes, fix_normals, normalize, prune_components, reorient_up,
        repair_non_manifold, rotate_euler, weld, weld_ex,
    };
    use crate::uv::unwrap_and_pack_uvs;
    use crate::voxel::voxel_remesh;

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
        assert!(repaired.watertight, "repaired statue must be watertight: B={} NM={} WC={}", repaired.boundary_edges, repaired.non_manifold_edges, repaired.winding_conflicts);
        assert_eq!(repaired.components, 1);
        assert!(repaired.grounded);
        assert!((repaired.bbox.size().z - 1.8).abs() < 1e-3);

        // Garland-Heckbert QEM decimate down to 250 tris while keeping watertightness!
        decimate_qem(&mut m, 250);
        let dec = m.stats();
        assert!(dec.tris <= 260, "decimated tris should hit budget, got {}", dec.tris);
        assert!(dec.watertight, "QEM decimation must preserve watertightness: B={} NM={} WC={}", dec.boundary_edges, dec.non_manifold_edges, dec.winding_conflicts);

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
        assert!(String::from_utf8_lossy(&glb).contains("_LOD1"), "GLB must export LOD1 node");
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
        assert!(png.len() < 80_000, "compressed studio PNG should be compact, got {}B", png.len());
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

        assert!(single.concavity_ratio > 0.35, "single hull on U-arch must have large concavity: {}", single.concavity_ratio);
        assert!(multi.hulls.len() >= 3, "U-arch should split into >=3 hulls, got {}", multi.hulls.len());
        assert!(
            multi.concavity_ratio < single.concavity_ratio * 0.35,
            "multi-hull decomposition must slash concavity: single={:.3} vs multi={:.3}",
            single.concavity_ratio, multi.concavity_ratio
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
        assert!(rm.watertight, "remesh must remain watertight: B={} NM={} WC={}", rm.boundary_edges, rm.non_manifold_edges, rm.winding_conflicts);

        // Decimate + ARAP + OBB MaxRects UV pack
        decimate_qem(&mut m, 300);
        let uv = unwrap_and_pack_uvs(&mut m, 45.0, 0.01);
        assert!(uv.coverage >= 0.45, "OBB+MaxRects UV coverage expected >= 45%, got {:.1}%", uv.coverage * 100.0);
        assert_eq!(uv.overlapping_charts, 0);

        // Bake tangent-space normal + Fast-SDF-AO from high -> low
        let br = bake_pbr_maps(&m, &high, 128, 8).unwrap();
        assert!(br.baked_texels > 4000, "expected substantial baked texels, got {}", br.baked_texels);
        assert!(br.mean_ao > 0.15 && br.mean_ao <= 1.0, "unexpected mean_ao={}", br.mean_ao);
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
        assert!(glb_str.contains("\"normalTexture\""), "GLB must embed normalTexture");
        assert!(glb_str.contains("\"occlusionTexture\""), "GLB must embed occlusionTexture");
        assert!(glb_str.contains("\"TANGENT\""), "GLB must emit VEC4 TANGENT attribute");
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
        assert_eq!(m.verts.len(), 4, "vertices 0.001 apart across cell boundary must weld");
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
        assert!(st.watertight, "repaired mesh must be watertight: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);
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
            single.concavity_ratio, multi.concavity_ratio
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
        assert!(encoded.len() < raw_sz / 3, "expected strong DEFLATE compression: {} vs raw {}", encoded.len(), raw_sz);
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
        high.albedo_tex = Some(Arc::new(Texture2D { width: tw, height: th, rgba: tex_rgba }));

        // Decimate, repack UVs, and bake Normal + AO + Albedo transfer
        let mut low = high.clone();
        decimate_qem(&mut low, 180);
        let uv = unwrap_and_pack_uvs(&mut low, 45.0, 0.01);
        let br = bake_pbr_maps(&low, &high, 64, 8).unwrap();
        assert!(br.albedo_png.is_some(), "bake_pbr_maps must transfer albedo texture");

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
        assert!(String::from_utf8_lossy(&glb).contains("\"baseColorTexture\""), "GLB must embed baked baseColorTexture");

        // Reloading exported GLB must preserve UVs and decode the embedded baseColorTexture PNG!
        let reloaded = parse_glb(&glb, "reloaded").unwrap();
        assert!(reloaded.has_uvs(), "reloaded GLB must keep TEXCOORD_0");
        assert!(reloaded.albedo_tex.is_some(), "reloaded GLB must decode embedded baseColorTexture PNG");
        let rt = reloaded.albedo_tex.as_ref().unwrap();
        assert_eq!((rt.width, rt.height), (64, 64));

        // Verify reorient_up works cleanly
        let mut y_up = reloaded.clone();
        let before_z = y_up.aabb().size().z;
        reorient_up(&mut y_up, "y").unwrap();
        assert!((y_up.aabb().size().y - before_z).abs() < 1e-3);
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
        while jb.len() % 4 != 0 { jb.push(b' '); }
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
        assert!((bb.min.z - 5.0).abs() < 1e-4, "expected min.z=5.0, got {}", bb.min.z);
        assert!((bb.max.z - 7.0).abs() < 1e-4, "expected max.z=7.0, got {}", bb.max.z);
        assert!((bb.max.x - 2.0).abs() < 1e-4, "expected max.x=2.0, got {}", bb.max.x);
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
            if c.z > 0.99 && ((c.x > -0.25 && c.x < 0.25 && c.y > -0.25 && c.y < 0.0) || (c.x > -0.25 && c.x < 0.0 && c.y >= 0.0 && c.y < 0.25)) {
                drop_set.insert(ti);
            }
        }
        assert!(drop_set.len() >= 4, "expected concave L-shaped hole of >=4 tris");
        m.tris = m.tris.into_iter().enumerate().filter(|(i, _)| !drop_set.contains(i)).map(|(_, t)| t).collect();
        let verts_before = m.verts.len();
        assert!(!m.stats().watertight);

        let filled = fill_holes(&mut m, 64);
        assert_eq!(filled, 1);
        let st = m.stats();
        assert!(st.watertight, "ear-clipped concave hole must be watertight: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);
        assert_eq!(m.verts.len(), verts_before, "ear-clipping should close concave hole without adding a centroid vertex");
    }

    #[test]
    fn malformed_inputs_never_panic() {
        for bad in [&[][..], b"glTF", b"glTF\x02\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xffJSON{}", b"not a file"] {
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
                if cz < 0.8 { 0u16 } else { 1u16 }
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
        assert_eq!(reloaded.used_material_count(), 2, "reloaded GLB must preserve both PBR materials");
        let teal = reloaded.materials.iter().find(|m| m.name == "anodized_teal").expect("anodized_teal missing");
        let rubber = reloaded.materials.iter().find(|m| m.name == "rubber_grip").expect("rubber_grip missing");
        assert!((teal.metallic - 0.85).abs() < 1e-3 && (teal.roughness - 0.25).abs() < 1e-3);
        assert!((teal.base_color[1] - 0.56).abs() < 1e-3);
        assert!((rubber.metallic - 0.05).abs() < 1e-3 && (rubber.roughness - 0.90).abs() < 1e-3);

        // 2) Geometry ops (remesh + QEM decimate + UV pack) preserve both materials and watertightness!
        let mut low = reloaded.clone();
        weld(&mut low, 1e-4);
        remesh_isotropic(&mut low, 420, 2);
        assert!(low.stats().watertight);
        assert_eq!(low.used_material_count(), 2, "remesh must preserve multi-material assignments");
        decimate_qem(&mut low, 220);
        assert!(low.stats().watertight);
        assert_eq!(low.used_material_count(), 2, "QEM decimate must preserve multi-material assignments");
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
        assert!(br.albedo_png.is_some(), "multi-material bake must generate albedo_png");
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
            if px[2] > 180 && px[1] < 90 { saw_metal = true; }
            if px[2] < 40 && px[1] > 200 { saw_matte = true; }
        }
        assert!(saw_metal && saw_matte, "ORM texture must contain both metallic and matte regions");

        let baked_glb = export_glb(&baked_asset, false);
        let glb_str = String::from_utf8_lossy(&baked_glb);
        assert!(glb_str.contains("\"baseColorTexture\""), "baked multi-material GLB must embed baseColorTexture");
        assert!(glb_str.contains("\"metallicRoughnessTexture\""), "baked multi-material GLB must embed metallicRoughnessTexture (ORM)");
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
            PbrMaterial { name: "anodized_teal".into(), base_color: [0.18, 0.56, 0.60, 1.0], metallic: 0.75, roughness: 0.30, ..Default::default() },
            PbrMaterial { name: "brushed_steel".into(), base_color: [0.76, 0.80, 0.86, 1.0], metallic: 0.92, roughness: 0.22, ..Default::default() },
            PbrMaterial { name: "rubber_grip".into(), base_color: [0.08, 0.08, 0.09, 1.0], metallic: 0.05, roughness: 0.90, ..Default::default() },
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
        assert_eq!(reloaded.used_part_count(), 3, "parse_glb must preserve all 3 named sub-parts");
        assert_eq!(reloaded.part_names, vec!["housing", "lid", "knob"]);

        // Part-isolated weld keeps touching parts strictly separate (3 watertight components!)
        weld_ex(&mut reloaded, 1e-4, true);
        fix_normals(&mut reloaded);
        let st = reloaded.stats();
        assert!(st.watertight, "multi-part welded assembly must remain watertight: B={} NM={}", st.boundary_edges, st.non_manifold_edges);
        assert_eq!(st.components, 3, "preserve_parts=true weld must not fuse touching parts");
        assert_eq!(reloaded.used_part_count(), 3);

        // Decimate + UV pack + per-part convex hull decomposition
        decimate_qem(&mut reloaded, 220);
        assert_eq!(reloaded.used_part_count(), 3);
        let uv = unwrap_and_pack_uvs(&mut reloaded, 45.0, 0.01);
        let hr = decompose_convex_hulls_per_part(&reloaded, 7, 0.08, 32);
        assert!(hr.hulls.len() >= 3 && hr.hulls.len() <= 7);
        assert!(hr.hulls.iter().any(|h| h.name.starts_with("UCX_housing_") && h.part_name.as_deref() == Some("housing")));
        assert!(hr.hulls.iter().any(|h| h.name.starts_with("UCX_lid_") && h.part_name.as_deref() == Some("lid")));
        assert!(hr.hulls.iter().any(|h| h.name.starts_with("UCX_knob_") && h.part_name.as_deref() == Some("knob")));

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
        assert!(glb_s.contains("\"housing\"") && glb_s.contains("\"lid\"") && glb_s.contains("\"knob\""));
        assert!(glb_s.contains("\"UCX_housing_01\"") && glb_s.contains("\"UCX_lid_01\"") && glb_s.contains("\"UCX_knob_01\""));

        let usda = export_usda(&final_asset, 1.0);
        assert!(usda.contains("def Xform \"housing\"") && usda.contains("def Xform \"lid\"") && usda.contains("def Xform \"knob\""));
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
        assert!((t.com.x - 4.0).abs() < 1e-5 && (t.com.y + 1.5).abs() < 1e-5 && (t.com.z - 0.25).abs() < 1e-5, "com={:?}", t.com);
        assert!((t.inertia[0] - 281.25).abs() < 1e-2, "Ixx={}", t.inertia[0]);
        assert!((t.inertia[1] - 956.25).abs() < 1e-2, "Iyy={}", t.inertia[1]);
        assert!((t.inertia[2] - 1125.0).abs() < 1e-2, "Izz={}", t.inertia[2]);
        assert!(t.inertia[3].abs() < 1e-3 && t.inertia[4].abs() < 1e-3 && t.inertia[5].abs() < 1e-3, "off-diag={:?}", &t.inertia[3..]);
        assert!(phys.stable, "centered box must be stable");
        assert!((phys.support_margin - 0.5).abs() < 1e-4, "expected support_margin=0.5, got {}", phys.support_margin);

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
            cant.tris.push([base + tri[0], base + tri[1], base + tri[2]]);
        }
        let cant_phys = compute_physics_report(&cant, Some(1000.0), None);
        assert!(!cant_phys.stable, "heavily cantilevered mesh must report unstable (margin={})", cant_phys.support_margin);
        assert!(cant_phys.support_margin < -0.2, "expected negative support margin, got {}", cant_phys.support_margin);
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
            PbrMaterial { name: "anodized_aluminum".into(), base_color: [0.3, 0.5, 0.7, 1.0], metallic: 0.8, roughness: 0.3, ..Default::default() },
            PbrMaterial { name: "brushed_steel".into(), base_color: [0.7, 0.7, 0.75, 1.0], metallic: 0.9, roughness: 0.2, ..Default::default() },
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
        assert!((phys.parts[0].mass - 86.4).abs() < 0.05, "chassis mass={}", phys.parts[0].mass);
        assert!((phys.parts[1].mass - 62.8).abs() < 0.05, "turret mass={}", phys.parts[1].mass);
        assert!((phys.total.mass - 149.2).abs() < 0.1, "total mass={}", phys.total.mass);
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
        assert!(mjcf.contains("mesh=\"UCX_chassis_01\"") && mjcf.contains("mesh=\"UCX_turret_01\""));

        let urdf = export_urdf(&asset, "robot_base");
        assert!(urdf.contains("<robot name=\"robot_base\">"));
        assert!(urdf.contains("<link name=\"chassis\">") && urdf.contains("<link name=\"turret\">"));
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
        assert!(rep.axis_aligned_area_ratio > 0.999, "aligned ratio={}", rep.axis_aligned_area_ratio);
        let sz1 = bx.aabb().size();
        assert!((sz1.x - 2.0).abs() < 1e-3 && (sz1.y - 1.0).abs() < 1e-3 && (sz1.z - 0.5).abs() < 1e-3, "aligned size={:?}", sz1);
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
        assert!(st.watertight, "flatten_base must stay watertight: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);
        assert!(st.grounded, "flatten_base must ground min.z == 0, got {}", st.bbox.min.z);
        let flat_verts = m.verts.iter().filter(|v| v.z.abs() < 1e-9).count();
        assert!(flat_verts >= 6, "expected >=6 dead-flat z=0 base vertices, got {flat_verts}");
        let phys = compute_physics_report(&m, Some(2700.0), None);
        assert!(phys.stable, "flattened statue must be statically stable, margin={}", phys.support_margin);
        assert!(phys.support_margin > 0.05, "expected positive support margin, got {}", phys.support_margin);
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
        assert!(orig_tris >= 200, "expected >=200 subdivided box tris, got {orig_tris}");

        let removed = simplify_planar(&mut bx, 2.0, 1e-4);
        assert!(removed > 180);
        let st = bx.stats();
        assert_eq!(st.tris, 12, "subdivided flat box should collapse to exact 12 CAD tris, got {}", st.tris);
        assert!(st.watertight, "simplify_planar must preserve watertightness");
        assert!((st.signed_volume - orig_vol).abs() < 1e-6, "volume drifted: {} vs {}", st.signed_volume, orig_vol);
        let sz = bx.aabb().size();
        assert!((sz.x - orig_sz.x).abs() < 1e-6 && (sz.y - orig_sz.y).abs() < 1e-6 && (sz.z - orig_sz.z).abs() < 1e-6);

        // 2) Multi-material box preserves material seam cleanly without fusing materials!
        let mut mb = generate_scan_fixture("crate", 4, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut mb, 1e-5);
        fix_normals(&mut mb);
        mb.materials = vec![
            PbrMaterial { name: "mat_a".into(), ..Default::default() },
            PbrMaterial { name: "mat_b".into(), ..Default::default() },
        ];
        let mid_z = mb.aabb().center().z;
        mb.tri_mat = mb
            .tris
            .iter()
            .map(|&t| {
                let cz = (mb.verts[t[0]].z + mb.verts[t[1]].z + mb.verts[t[2]].z) / 3.0;
                if cz < mid_z { 0u16 } else { 1u16 }
            })
            .collect();
        let mb_orig_tris = mb.tris.len();
        simplify_planar(&mut mb, 2.0, 1e-4);
        assert!(mb.stats().watertight);
        assert_eq!(mb.used_material_count(), 2);
        assert!(mb.tris.len() < mb_orig_tris / 3, "multi-material flat box should simplify strongly: {} -> {}", mb_orig_tris, mb.tris.len());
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
        assert_eq!(detect_mesh_format(b"solid test\nfacet normal 0 0 1\nendsolid\n"), Some("stl"));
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
            PbrMaterial { name: "body_clay".into(), ..Default::default() },
            PbrMaterial { name: "box_metal".into(), ..Default::default() },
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
        assert!(si_before >= 10, "overlapping soup must start with self-intersections, got {si_before}");
        assert_eq!(soup.stats().components, 3);

        // Voxel remesh turns it into a single watertight, 0-self-intersection outer manifold solid!
        voxel_remesh(&mut soup, 48, 2, true);
        let st = soup.stats();
        assert!(st.watertight, "voxel_remesh must produce watertight mesh: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);
        assert_eq!(st.components, 1, "internal trapped cavity must be erased -> 1 component, got {}", st.components);
        let si_after = TriBvh::build(&soup).count_self_intersections(&soup, 20);
        assert_eq!(si_after, 0, "voxel_remesh must eliminate all self-intersections, got {si_after}");
        assert_eq!(soup.used_material_count(), 2, "voxel_remesh must preserve multi-material assignments via BVH transfer");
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
        assert_eq!(qr.quads.len(), orig_tris / 2, "subdivided crate should pair 100% into quads");
        assert_eq!(qr.residual_tris.len(), 0);
        assert!((qr.quad_tri_ratio - 1.0).abs() < 1e-9);
        assert!(qr.mean_angle_dev_deg < 0.5, "expected ~90° corners, got dev={:.2}°", qr.mean_angle_dev_deg);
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
        let quad_lines = obj.lines().filter(|l| l.starts_with("f ") && l.split_whitespace().count() == 5).count();
        let tri_lines = obj.lines().filter(|l| l.starts_with("f ") && l.split_whitespace().count() == 4).count();
        assert_eq!(quad_lines, orig_tris / 2, "OBJ must emit native 4-vertex quad faces");
        assert_eq!(tri_lines, 0);
        let rt = parse_obj(&obj, "quad_rt").unwrap();
        assert_eq!(rt.tris.len(), orig_tris, "OBJ quad roundtrip must preserve exact triangle count");
        assert!(rt.stats().watertight, "re-triangulated quad OBJ must remain watertight");

        let usda = export_usda(&asset, 1.0);
        assert!(usda.contains("int[] faceVertexCounts = [4, 4,"), "USDA must emit native quad faceVertexCounts");
        assert!(!usda.contains("faceVertexCounts = [3"), "pure quad mesh should have no triangle counts in Visual");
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
            PbrMaterial { name: "steel".into(), ..Default::default() },
            PbrMaterial { name: "brass".into(), ..Default::default() },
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
        assert!(qr.quad_tri_ratio >= 0.99, "expected ~100% quad pairing on 2-part boxes, got {:.3}", qr.quad_tri_ratio);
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
        let quad_uv_lines = obj.lines().filter(|l| l.starts_with("f ") && l.contains('/') && l.split_whitespace().count() == 5).count();
        assert_eq!(quad_uv_lines, asm.tris.len() / 2);
        let rt = parse_obj(&obj, "asm_rt").unwrap();
        assert_eq!(rt.tris.len(), asm.tris.len());
        assert!(rt.has_uvs());
        assert_eq!(rt.used_part_count(), 2);

        let usda = export_usda(&asset, 1.0);
        assert!(usda.contains("def Xform \"left_box\"") && usda.contains("def Xform \"right_box\""));
        assert!(usda.contains("int[] faceVertexCounts = [4, 4,"));
        assert!(usda.contains("texCoord2f[] primvars:st = ["));

        // Organic / curved fixtures (statue + arch)
        for kind in ["statue", "arch"] {
            let mut m = generate_scan_fixture(kind, 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
            weld(&mut m, 1e-4);
            fix_normals(&mut m);
            normalize(&mut m, Some(1.8), true, true);
            let q = quadrify_mesh(&m, QuadOptions::default());
            assert_eq!(q.non_manifold_edges, 0, "{kind} must have 0 non-manifold edges");
            assert!(q.quad_tri_ratio >= 0.70, "{kind} quad_ratio too low: {:.3}", q.quad_tri_ratio);
            assert!(q.angle_outliers_pct <= 5.0, "{kind} AngOut% too high: {:.2}%", q.angle_outliers_pct);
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
        assert_eq!(qr.quads.len(), 2, "4-tri strip must match into 2 quads, got {}", qr.quads.len());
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
            .map(|v| [(v.x + 0.5) as f32, (v.y + 0.5) as f32, (v.z / 1.8) as f32, 1.0])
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

        assert!((rep.interface_completeness_pct - 100.0).abs() < 1e-6, "IC% must be 100%, got {:.2}%", rep.interface_completeness_pct);
        assert!(rep.interface_edges > 0, "expected non-empty seam between K and U");
        assert!(rep.protected_faces >= k_tris_snap.len());
        assert!(rep.edited_faces_after > rep.band_faces + rep.interior_faces_before, "density=1.8 should locally refine U");
        assert!(m.has_uvs(), "local_remesh must preserve UVs");
        assert!(m.has_colors(), "local_remesh must preserve vertex colors");
        let st = m.stats();
        assert!(st.watertight, "local_remesh must preserve watertightness: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);

        // Verify EVERY protected K triangle & vertex is bit-for-bit untouched (positions, UVs, colors)!
        for &(kt, kuv) in &k_tris_snap {
            let pos = m.tris.iter().position(|&t| t == kt).expect("protected K triangle must remain intact");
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
        assert!(rep.holes_filled >= 3, "expected >=3 holes filled, got {}", rep.holes_filled);
        assert!((rep.interface_completeness_pct - 100.0).abs() < 1e-6);
        assert!(rep.protected_faces > 150, "majority of statue must remain locked in K, got {}", rep.protected_faces);
        let st = m.stats();
        assert!(st.watertight, "hole-repaired mesh must be watertight: B={} NM={} WC={}", st.boundary_edges, st.non_manifold_edges, st.winding_conflicts);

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
        assert!(si_rep.protected_faces > 200, "untouched box faces must remain frozen in K");
        let bst = box_m.stats();
        assert!(bst.watertight, "untangled box must be watertight: B={} NM={} WC={} degen={}", bst.boundary_edges, bst.non_manifold_edges, bst.winding_conflicts, bst.degenerate_tris);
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
        base.materials = vec![PbrMaterial { name: "clay".into(), ..Default::default() }];
        base.tri_mat = vec![0u16; base.tris.len()];
        let orig_tris = base.tris.len();

        let mut classic = base.clone();
        let rep_classic = subdivide_loop(
            &mut classic,
            SubdivOptions { levels: 2, compensate: false, crease_angle_deg: None, wpi_iters: 12 },
        );

        let mut comp = base.clone();
        let rep_comp = subdivide_loop(
            &mut comp,
            SubdivOptions { levels: 2, compensate: true, crease_angle_deg: None, wpi_iters: 12 },
        );

        assert_eq!(comp.tris.len(), orig_tris * 16);
        assert!(comp.stats().watertight, "subdivided mesh must remain watertight");
        assert!(comp.has_uvs(), "subdivide_loop must preserve UVs");
        assert!(comp.has_colors(), "subdivide_loop must preserve vertex colors");
        assert!(comp.has_materials(), "subdivide_loop must preserve materials");
        assert!(rep_comp.limit_residual < 1e-4, "WPI limit residual too large: {:.6}", rep_comp.limit_residual);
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
            rep_comp.volume_before, rep_comp.volume_after
        );

        // 2. Sharp CAD crease preservation (`crease_angle_deg = Some(45.0)`) on a sharp cube!
        let mut cube = generate_scan_fixture("crate", 1, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut cube, 1e-4);
        fix_normals(&mut cube);
        normalize(&mut cube, Some(1.0), true, true);
        let cube_orig_tris = cube.tris.len();
        let c_rep = subdivide_loop(
            &mut cube,
            SubdivOptions { levels: 2, compensate: true, crease_angle_deg: Some(45.0), wpi_iters: 12 },
        );
        assert!(cube.stats().watertight);
        assert_eq!(cube.tris.len(), cube_orig_tris * 16);
        assert!(
            (c_rep.volume_after - c_rep.volume_before).abs() < 1e-4,
            "creased cube subdivision must preserve exact volume: before={:.5} after={:.5}",
            c_rep.volume_before, c_rep.volume_after
        );
    }

    #[test]
    fn kiln_appendix_a3_topology_metrics_valence_small_loops_and_zero_faces() {
        // 1. Clean subdivided icosphere-like / statue mesh -> small_loops == 0, zf == 0%, low val_irr
        let mut clean = generate_scan_fixture("statue", 6, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut clean, 1e-4);
        fix_normals(&mut clean);
        subdivide_loop(&mut clean, SubdivOptions { levels: 1, compensate: true, crease_angle_deg: None, wpi_iters: 8 });
        let st_clean = clean.stats();
        assert_eq!(st_clean.small_loops, 0);
        assert_eq!(st_clean.small_loops_per_1k, 0.0);
        assert_eq!(st_clean.zero_area_tris, 0);
        assert_eq!(st_clean.zero_face_pct, 0.0);
        assert!(st_clean.valence_irregularity < 0.25, "subdivided mesh should have low valence irregularity: {:.3}", st_clean.valence_irregularity);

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
        assert!(st_bad.small_loops >= 3, "expected >=3 small boundary loops, got {}", st_bad.small_loops);
        assert!(st_bad.small_loops_per_1k > 5.0, "expected noticeable SL/1k, got {:.2}", st_bad.small_loops_per_1k);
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
        assert!(!pr_before.stable, "leaning pillar must start unstable, margin={}", pr_before.support_margin);
        assert!(pr_before.tip_angle_deg < -5.0, "expected negative tip angle, got {}", pr_before.tip_angle_deg);

        let sr = stabilize_mesh(&mut pillar, StabilizeOptions::default());
        assert!(sr.stable_after, "stabilize_mesh must make leaning pillar stable: margin={}", sr.margin_after);
        assert!(sr.margin_after > 0.02, "expected positive support margin, got {}", sr.margin_after);
        assert!(sr.tip_angle_after_deg > 2.0, "expected positive tip angle, got {}", sr.tip_angle_after_deg);
        assert!(sr.volume_rel_delta < 1e-3, "stabilize_mesh must preserve volume: rel_delta={}", sr.volume_rel_delta);
        assert!(pillar.stats().watertight, "stabilize_mesh must preserve watertightness");
        assert!((pillar.aabb().min.z - z_min_before).abs() < 1e-6, "base grounding z_min must stay invariant");
    }

    #[test]
    fn formtaste_fair_smooths_ripples_preserves_volume_and_protects_cad_creases() {
        // 1. Subdivided curved statue with injected sinusoidal surface ripples -> fair() slashes panel RMS
        //    while preserving watertightness, UVs, grounding, and signed volume (< 0.5% drift)!
        let mut noisy = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut noisy, 1e-4);
        fix_normals(&mut noisy);
        normalize(&mut noisy, Some(1.8), true, true);
        subdivide_loop(&mut noisy, SubdivOptions { levels: 1, compensate: true, crease_angle_deg: None, wpi_iters: 8 });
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
        assert!(fr.volume_rel_delta < 0.005, "volume drift must stay < 0.5%, got {:.4}%", fr.volume_rel_delta * 100.0);
        assert!(noisy.stats().watertight, "fair_mesh must preserve watertightness");
        assert!(noisy.has_uvs(), "fair_mesh must preserve UVs");
        assert!((noisy.aabb().min.z - z_min_before).abs() < 1e-5, "pin_base must keep mesh grounded");

        // 2. Clean subdivided CAD crate: C0 crease protection keeps 90° edges & bbox razor-sharp!
        let mut cad = generate_scan_fixture("crate", 3, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut cad, 1e-4);
        fix_normals(&mut cad);
        normalize(&mut cad, Some(1.0), true, true);
        let bb_before = cad.aabb();
        let cfr = fair_mesh(&mut cad, FairOptions { crease_deg: Some(60.0), ..Default::default() });
        let bb_after = cad.aabb();
        assert!(cfr.panel_rms_after_deg < 0.05, "flat CAD crate should remain dead-flat, got {:.3}°", cfr.panel_rms_after_deg);
        assert!((bb_after.size() - bb_before.size()).len() < 1e-6, "creased CAD box bounds must stay exact");
        assert!(cfr.volume_rel_delta < 1e-5, "creased CAD box volume must stay exact, got {:.6}", cfr.volume_rel_delta);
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
        assert_eq!(ar_clean.contact_islands, 1, "touching multi-part assembly must form 1 contact island");
        assert_eq!(ar_clean.floating_parts, 0);
        assert_eq!(ar_clean.within_intersections, 0);
        assert!(ar_clean.panel_rms_deg < 0.1, "flat CAD assembly must have ~0° panel RMS, got {:.3}°", ar_clean.panel_rms_deg);
        assert!(ar_clean.sym_err < 0.005, "symmetric assembly must have ~0 sym_err, got {:.5}", ar_clean.sym_err);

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
                with_floaters.tris.push([off + t[0], off + t[1], off + t[2]]);
            }
        }
        let ar_flt = audit_mesh(&with_floaters, AuditOptions::default());
        assert_eq!(ar_flt.num_components, 4);
        assert_eq!(ar_flt.contact_islands, 3);
        assert_eq!(ar_flt.floating_parts, 2);
        assert_eq!(ar_flt.macro_disconnected_count, 1);
        assert_eq!(ar_flt.micro_floating_count, 1);
        assert!(ar_flt.min_floating_gap > 0.2, "expected clear gap to main island, got {:.4}", ar_flt.min_floating_gap);
        assert!(ar_flt.sym_err > 0.02, "asymmetric floating pods should increase sym_err, got {:.4}", ar_flt.sym_err);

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
        assert_eq!(ar_cross.within_intersections, 0, "neither component self-intersects internally");
        assert!(ar_cross.cross_intersections > 0, "piercing slab must trigger cross_intersections");
        assert_eq!(ar_cross.contact_islands, 1, "interpenetrating parts link in contact graph");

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
        let max_luma_z = dz.rgba.chunks_exact(4).map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
        assert!(max_luma_z > 140, "zebra lens should produce bright contrast highlights, got max={max_luma_z}");
    }

    #[test]
    fn simd_ao_policy_matches_scalar_bit_exact() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..256 {
            let mut xq = [0i8; 16];
            for slot in &mut xq {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
            let p = center + Vec3::new(a.cos() * sz.x * 0.7, a.sin() * sz.y * 0.7, (a * 1.7).sin() * sz.z * 0.6);
            let (_, _, _, _, bvh_d2) = bvh.closest_point_bary(p).expect("bvh4 closest point");
            let mut bf_d2 = f64::INFINITY;
            for &t in &m.tris {
                let (q, _, _, _) = crate::bvh::closest_pt_on_tri(p, m.verts[t[0]], m.verts[t[1]], m.verts[t[2]]);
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
            let orig = center + Vec3::new(a.cos() * sz.x * 1.5, a.sin() * sz.y * 1.5, (a * 0.9).sin() * sz.z * 0.3);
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
        assert!(hits >= 20, "expected most center-aimed rays to hit shifted statue, got {hits}");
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
        assert_eq!(&usdz[0..4], &[0x50, 0x4B, 0x03, 0x04], "must start with ZIP local file header");

        // Parse every local file header and verify 64-byte payload alignment & STORE method
        let mut off = 0usize;
        let mut names = Vec::new();
        while off + 30 <= usdz.len() && &usdz[off..off + 4] == &[0x50, 0x4B, 0x03, 0x04] {
            let method = u16::from_le_bytes([usdz[off + 8], usdz[off + 9]]);
            let comp_sz = u32::from_le_bytes([usdz[off + 18], usdz[off + 19], usdz[off + 20], usdz[off + 21]]) as usize;
            let uncomp_sz = u32::from_le_bytes([usdz[off + 22], usdz[off + 23], usdz[off + 24], usdz[off + 25]]) as usize;
            let name_len = u16::from_le_bytes([usdz[off + 26], usdz[off + 27]]) as usize;
            let extra_len = u16::from_le_bytes([usdz[off + 28], usdz[off + 29]]) as usize;
            assert_eq!(method, 0, "USDZ must use uncompressed STORE (method 0)");
            assert_eq!(comp_sz, uncomp_sz, "STORE sizes must match");
            let name = std::str::from_utf8(&usdz[off + 30..off + 30 + name_len]).unwrap().to_string();
            let payload_off = off + 30 + name_len + extra_len;
            assert_eq!(payload_off % 64, 0, "USDZ entry '{name}' payload offset {payload_off} must be 64-byte aligned");
            let payload = &usdz[payload_off..payload_off + comp_sz];
            if name.ends_with(".png") {
                assert_eq!(&payload[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "embedded PNG header invalid");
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
        assert_eq!(names.first().map(|s| s.as_str()), Some("asset.usda"), "USDZ entry 0 must be asset.usda");
        assert!(names.iter().any(|n| n == "textures/normal.png"));
        assert!(names.iter().any(|n| n == "textures/orm.png" || n == "textures/ao.png"));
        // Central directory header follows local entries, ending with EOCD signature
        assert_eq!(&usdz[off..off + 4], &[0x50, 0x4B, 0x01, 0x02], "central directory signature expected");
        assert_eq!(&usdz[usdz.len() - 22..usdz.len() - 18], &[0x50, 0x4B, 0x05, 0x06], "EOCD signature expected");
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
        let mut reloaded = crate::io::parse_glb(&q_glb, "statue_q").expect("quantized GLB must reload");
        weld(&mut reloaded, 1e-4);
        assert_eq!(reloaded.tris.len(), orig_tris);
        let r_bb = reloaded.aabb();
        assert!((r_bb.min - orig_bb.min).len() < 2e-3, "min bbox drift too large");
        assert!((r_bb.max - orig_bb.max).len() < 2e-3, "max bbox drift too large");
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
        assert!(qr_retopo.quad_tri_ratio >= 0.70, "expected >=70% quad pairing after retopo, got {:.2}", qr_retopo.quad_tri_ratio);
        assert_eq!(qr_retopo.non_manifold_edges, 0);
        assert!(m_retopo.stats().watertight, "field-aligned retopo must stay watertight");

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
        assert_eq!(qr_all.residual_tris.len(), 0, "all_quads must eliminate every residual triangle");
        assert!((qr_all.quad_face_ratio - 1.0).abs() < 1e-9);
        assert_eq!(qr_all.non_manifold_edges, 0);
        assert!(m_all.stats().watertight, "all_quads mesh must stay watertight");
        assert!(m_all.has_uvs(), "all_quads must preserve UVs");
    }

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    #[test]
    fn metal_gpu_fast_sdf_and_raytrace_ao_match_cpu() {
        assert!(crate::gpu::gpu_available(), "Apple Metal GPU must be available on macOS with --features gpu");
        let dev = crate::gpu::gpu_device_name().unwrap_or_default();
        assert!(!dev.is_empty(), "Metal device name should be non-empty");

        let mut m = generate_scan_fixture("statue", 5, 0.0, 0, 0, 0.0, 1.0).unwrap();
        weld(&mut m, 1e-4);
        fix_normals(&mut m);
        normalize(&mut m, Some(1.6), true, true);
        unwrap_and_pack_uvs(&mut m, 45.0, 0.01);

        let cpu_sdf = crate::bake::bake_pbr_maps_with_options(&m, &m, 256, 16, crate::bake::AoMode::FastSdf, false).unwrap();
        let gpu_sdf = crate::bake::bake_pbr_maps_with_options(&m, &m, 256, 16, crate::bake::AoMode::FastSdf, true).unwrap();
        assert!(
            (cpu_sdf.mean_ao - gpu_sdf.mean_ao).abs() < 0.015,
            "Metal FastSdf AO mismatch: cpu={:.4} vs gpu={:.4} on {dev}",
            cpu_sdf.mean_ao, gpu_sdf.mean_ao
        );

        let cpu_rt = crate::bake::bake_pbr_maps_with_options(&m, &m, 256, 32, crate::bake::AoMode::Raytrace, false).unwrap();
        let gpu_rt = crate::bake::bake_pbr_maps_with_options(&m, &m, 256, 32, crate::bake::AoMode::Raytrace, true).unwrap();
        assert!(
            (cpu_rt.mean_ao - gpu_rt.mean_ao).abs() < 0.015,
            "Metal Raytrace AO mismatch: cpu={:.4} vs gpu={:.4} on {dev}",
            cpu_rt.mean_ao, gpu_rt.mean_ao
        );
    }
}
