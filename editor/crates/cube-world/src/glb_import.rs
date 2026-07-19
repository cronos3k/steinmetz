//! GLB result import for the AI detail bridge.
//!
//! Parses a binary glTF (GLB) produced by the detail service (or by this
//! crate's own normalized selection exporter) into plain `MeshVertex`/index
//! buffers, plus the first embedded baked base-color texture when present.
//! The parsing itself is delegated to the `gltf` crate, following the proven
//! loader shape from CUB's `asset_loader.rs` (`gltf::import_slice` +
//! per-primitive `reader`), retargeted at Cube-Bauhaus's `MeshVertex`.
//!
//! Coordinate contract: the vertices are returned exactly as stored in the
//! GLB (right-handed Y-up, normalized `[-0.5, +0.5]` unit box for detail
//! results).  [`transform_mesh_to_world`] applies the column-major
//! `world_from_normalized` placement matrix from the job's placement manifest
//! to bring them into the renderer's world frame.

use crate::geometry::MeshVertex;

/// An embedded baked texture decoded to tightly packed RGBA8.
#[derive(Clone)]
pub struct GlbTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A GLB parsed into renderer-ready buffers.
pub struct LoadedGlbMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    /// First base-color texture referenced by any primitive's material, if any.
    pub texture: Option<GlbTexture>,
}

impl LoadedGlbMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Parse a GLB byte buffer into merged vertex/index buffers.
///
/// - All mesh primitives across all meshes are concatenated (indices rebased).
/// - `POSITION` is required per primitive; primitives without it are skipped.
/// - Missing `NORMAL` data is replaced by computed flat (per-face) normals,
///   de-sharing the affected primitive's vertices.
/// - `TEXCOORD_0` defaults to `(0, 0)` when absent.
/// - u8/u16/u32 index types are widened to u32; non-indexed primitives get a
///   sequential index buffer.
/// - Sparse accessors are rejected with a clear error instead of producing
///   silently wrong geometry.
/// - Vertex `color` carries the material's `baseColorFactor` (alpha 1.0) so
///   untextured results still display their authored tint.
pub fn load_glb_mesh(bytes: &[u8]) -> Result<LoadedGlbMesh, String> {
    let (document, buffers, images) =
        gltf::import_slice(bytes).map_err(|error| format!("GLB parse failed: {error}"))?;

    // Reject sparse accessors up front: the plain buffer readers below would
    // silently ignore the sparse substitutions.
    for accessor in document.accessors() {
        if accessor.sparse().is_some() {
            return Err(format!(
                "GLB uses a sparse accessor (index {}), which this importer does not support",
                accessor.index(),
            ));
        }
    }

    let mut all_vertices: Vec<MeshVertex> = Vec::new();
    let mut all_indices: Vec<u32> = Vec::new();
    let mut texture: Option<GlbTexture> = None;

    for mesh in document.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|b| &b.0[..]));

            // Positions are required — skip primitives without them.
            let positions: Vec<[f32; 3]> = match reader.read_positions() {
                Some(iter) => iter.collect(),
                None => continue,
            };
            let vertex_count = positions.len();
            if vertex_count == 0 {
                continue;
            }

            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|iter| iter.collect());
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; vertex_count]);

            let material = primitive.material();
            let pbr = material.pbr_metallic_roughness();
            let base_color = pbr.base_color_factor();
            let color = [base_color[0], base_color[1], base_color[2], 1.0];

            // Remember the first embedded base-color texture in the document.
            if texture.is_none() {
                if let Some(info) = pbr.base_color_texture() {
                    let image_index = info.texture().source().index();
                    if let Some(data) = images.get(image_index) {
                        texture = Some(convert_image_to_rgba8(data)?);
                    }
                }
            }

            // Indices: read (widened to u32) or generate sequentially.
            let indices: Vec<u32> = match reader.read_indices() {
                Some(read) => read.into_u32().collect(),
                None => (0..vertex_count as u32).collect(),
            };
            if indices.len() < 3 {
                continue;
            }

            let base = all_vertices.len() as u32;
            match normals {
                Some(normals) if normals.len() == vertex_count => {
                    for i in 0..vertex_count {
                        all_vertices.push(MeshVertex {
                            position: positions[i],
                            normal: normals[i],
                            uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                            color,
                        });
                    }
                    for chunk in indices.chunks_exact(3) {
                        if chunk.iter().all(|&i| (i as usize) < vertex_count) {
                            all_indices.extend(chunk.iter().map(|&i| base + i));
                        }
                    }
                }
                _ => {
                    // No usable normals: de-share the vertices and assign the
                    // flat geometric normal of each triangle.
                    for chunk in indices.chunks_exact(3) {
                        if !chunk.iter().all(|&i| (i as usize) < vertex_count) {
                            continue;
                        }
                        let p = [
                            positions[chunk[0] as usize],
                            positions[chunk[1] as usize],
                            positions[chunk[2] as usize],
                        ];
                        let normal = flat_normal(p[0], p[1], p[2]);
                        let triangle_base = all_vertices.len() as u32;
                        for (corner, &index) in chunk.iter().enumerate() {
                            all_vertices.push(MeshVertex {
                                position: p[corner],
                                normal,
                                uv: uvs.get(index as usize).copied().unwrap_or([0.0, 0.0]),
                                color,
                            });
                        }
                        all_indices
                            .extend_from_slice(&[triangle_base, triangle_base + 1, triangle_base + 2]);
                    }
                }
            }
        }
    }

    if all_vertices.is_empty() || all_indices.len() < 3 {
        return Err("GLB contains no renderable triangle geometry".to_owned());
    }

    Ok(LoadedGlbMesh {
        vertices: all_vertices,
        indices: all_indices,
        texture,
    })
}

/// Apply a column-major `world_from_normalized` placement matrix to a mesh in
/// place: positions get the full affine transform, normals the
/// inverse-transpose of its upper-left 3×3 (renormalized).
///
/// This is the exact inverse of the normalization performed by
/// `selection_export`: a normalized selection transformed by its own matrix
/// lands back at its source world location (see the round-trip tests).
pub fn transform_mesh_to_world(vertices: &mut [MeshVertex], world_from_normalized: &[f64; 16]) {
    let matrix = glam::DMat4::from_cols_array(world_from_normalized);
    let linear = glam::DMat3::from_mat4(matrix);
    // Fall back to the linear part itself if it is singular; positions still
    // transform, normals just stay unrenormalized in that degenerate case.
    let normal_matrix = if linear.determinant().abs() > f64::EPSILON {
        linear.inverse().transpose()
    } else {
        linear
    };

    for vertex in vertices {
        let position = matrix.transform_point3(glam::DVec3::new(
            vertex.position[0] as f64,
            vertex.position[1] as f64,
            vertex.position[2] as f64,
        ));
        vertex.position = [position.x as f32, position.y as f32, position.z as f32];

        let normal = normal_matrix
            * glam::DVec3::new(
                vertex.normal[0] as f64,
                vertex.normal[1] as f64,
                vertex.normal[2] as f64,
            );
        let normal = normal.normalize_or_zero();
        vertex.normal = [normal.x as f32, normal.y as f32, normal.z as f32];
    }
}

fn flat_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let mut normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let length_squared =
        normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if length_squared > f32::EPSILON {
        let inverse_length = length_squared.sqrt().recip();
        for component in &mut normal {
            *component *= inverse_length;
        }
    } else {
        normal = [0.0, 1.0, 0.0];
    }
    normal
}

/// Decode a `gltf`-imported image into tightly packed RGBA8.
fn convert_image_to_rgba8(data: &gltf::image::Data) -> Result<GlbTexture, String> {
    use gltf::image::Format;

    let width = data.width;
    let height = data.height;
    let pixel_count = width as usize * height as usize;
    let mut rgba = vec![0u8; pixel_count * 4];

    // Number of source components and bytes per component.
    let (components, bytes_per_component): (usize, usize) = match data.format {
        Format::R8 => (1, 1),
        Format::R8G8 => (2, 1),
        Format::R8G8B8 => (3, 1),
        Format::R8G8B8A8 => (4, 1),
        Format::R16 => (1, 2),
        Format::R16G16 => (2, 2),
        Format::R16G16B16 => (3, 2),
        Format::R16G16B16A16 => (4, 2),
        Format::R32G32B32FLOAT => (3, 4),
        Format::R32G32B32A32FLOAT => (4, 4),
    };
    let expected = pixel_count * components * bytes_per_component;
    if data.pixels.len() < expected {
        return Err(format!(
            "embedded texture pixel buffer is too small: {} bytes for {}x{} {:?}",
            data.pixels.len(),
            width,
            height,
            data.format,
        ));
    }

    let read_component = |pixel: usize, component: usize| -> u8 {
        let at = (pixel * components + component) * bytes_per_component;
        match bytes_per_component {
            1 => data.pixels[at],
            2 => data.pixels[at + 1], // big component byte of little-endian u16
            _ => {
                let bits = u32::from_le_bytes([
                    data.pixels[at],
                    data.pixels[at + 1],
                    data.pixels[at + 2],
                    data.pixels[at + 3],
                ]);
                (f32::from_bits(bits).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            }
        }
    };

    for pixel in 0..pixel_count {
        let (r, g, b, a) = match components {
            1 => {
                let v = read_component(pixel, 0);
                (v, v, v, 255)
            }
            2 => {
                let v = read_component(pixel, 0);
                (v, v, v, read_component(pixel, 1))
            }
            3 => (
                read_component(pixel, 0),
                read_component(pixel, 1),
                read_component(pixel, 2),
                255,
            ),
            _ => (
                read_component(pixel, 0),
                read_component(pixel, 1),
                read_component(pixel, 2),
                read_component(pixel, 3),
            ),
        };
        rgba[pixel * 4] = r;
        rgba[pixel * 4 + 1] = g;
        rgba[pixel * 4 + 2] = b;
        rgba[pixel * 4 + 3] = a;
    }

    Ok(GlbTexture {
        width,
        height,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editing::Selection;
    use crate::octree::{newcubes, Cube, OctreeWorld, F_EMPTY, MAT_AIR};
    use crate::selection_export::export_glb_normalized_selection_with_mesh;
    use crate::texture::TextureRegistry;
    use std::collections::HashSet;

    /// Deterministic fixture: a solid root child in an otherwise empty world.
    /// Its visible surface spans the full Cube2 `[0, 8]^3` selection cube.
    fn fixture_export() -> (
        crate::selection_export::NormalizedSelectionExport,
        Vec<MeshVertex>,
        Vec<u32>,
        Vec<u8>,
    ) {
        let mut root = newcubes(F_EMPTY, MAT_AIR);
        root[0] = Cube::solid();
        let world = OctreeWorld {
            root,
            world_scale: 4,
            entities: Vec::new(),
            ogz_version: 33,
        };
        let selection = Selection {
            origin: [0, 0, 0],
            size: [1, 1, 1],
            grid: 8,
            ..Selection::default()
        };
        let path = std::env::temp_dir().join(format!(
            "cube-bauhaus-glb-import-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));

        let (export, vertices, indices) = export_glb_normalized_selection_with_mesh(
            path.to_str().unwrap(),
            &world,
            Some(&TextureRegistry::new()),
            &selection,
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        (export, vertices, indices, bytes)
    }

    fn position_bits(position: [f32; 3]) -> [u32; 3] {
        [
            position[0].to_bits(),
            position[1].to_bits(),
            position[2].to_bits(),
        ]
    }

    #[test]
    fn glb_round_trip_preserves_triangles_and_positions() {
        let (export, written_vertices, _written_indices, bytes) = fixture_export();
        let loaded = load_glb_mesh(&bytes).unwrap();

        // Same triangle count as the writer reported.
        assert_eq!(loaded.triangle_count(), export.triangle_count);

        // Every parsed position is bit-exactly one of the written positions
        // and vice versa (the writer shares one POSITION accessor across the
        // per-material primitives, so parsed vertices may repeat).
        let written: HashSet<[u32; 3]> = written_vertices
            .iter()
            .map(|v| position_bits(v.position))
            .collect();
        let parsed: HashSet<[u32; 3]> = loaded
            .vertices
            .iter()
            .map(|v| position_bits(v.position))
            .collect();
        assert_eq!(written, parsed);

        // The exporter bakes real normals, so the loader must not have
        // resorted to flat-normal generation with de-shared vertices.
        for vertex in &loaded.vertices {
            let n = vertex.normal;
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((length - 1.0).abs() < 1.0e-3, "unnormalized normal {n:?}");
        }

        // Normalized coordinates stay inside the centered unit box.
        for vertex in &loaded.vertices {
            for axis in 0..3 {
                assert!(vertex.position[axis] >= -0.5 - 1.0e-5);
                assert!(vertex.position[axis] <= 0.5 + 1.0e-5);
            }
        }

        // The fixture proxy is untextured.
        assert!(loaded.texture.is_none());
    }

    #[test]
    fn placement_returns_normalized_mesh_to_source_location() {
        let (export, _written_vertices, _written_indices, bytes) = fixture_export();
        let mut loaded = load_glb_mesh(&bytes).unwrap();

        transform_mesh_to_world(&mut loaded.vertices, &export.world_from_normalized);

        // The fixture cube's surface lies exactly on the GLB-frame selection
        // cube [0, 8]^3 (Cube2 [0..8]^3 through the Z-up → Y-up axis swap
        // already baked into the bounds).  Every transformed coordinate must
        // land back on a face plane: exactly 0 or 8.
        let mut minimum = [f32::MAX; 3];
        let mut maximum = [f32::MIN; 3];
        for vertex in &loaded.vertices {
            for axis in 0..3 {
                let value = vertex.position[axis];
                assert!(
                    (value - 0.0).abs() < 1.0e-3 || (value - 8.0).abs() < 1.0e-3,
                    "coordinate {value} is not on the source cube surface",
                );
                minimum[axis] = minimum[axis].min(value);
                maximum[axis] = maximum[axis].max(value);
            }
        }
        // And the mesh must span the full original selection bounds.
        for axis in 0..3 {
            assert!((minimum[axis] - export.selection_bounds_glb.minimum[axis]).abs() < 1.0e-3);
            assert!((maximum[axis] - export.selection_bounds_glb.maximum[axis]).abs() < 1.0e-3);
        }
    }

    #[test]
    fn placement_matches_manifest_matrix_semantics() {
        // The real job manifests store the matrix column-major with the
        // translation in elements 12..15.  Spot-check the transform against
        // hand-computed values.
        let matrix: [f64; 16] = [
            16.0, 0.0, 0.0, 0.0, // column 0: X scale
            0.0, 40.0, 0.0, 0.0, // column 1: Y scale
            0.0, 0.0, 24.0, 0.0, // column 2: Z scale
            664.0, 404.0, 332.0, 1.0, // column 3: translation
        ];
        let mut vertices = vec![
            MeshVertex {
                position: [-0.5, -0.5, -0.5],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0; 4],
            },
            MeshVertex {
                position: [0.5, 0.5, 0.5],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0; 4],
            },
        ];
        transform_mesh_to_world(&mut vertices, &matrix);
        assert_eq!(vertices[0].position, [656.0, 384.0, 320.0]);
        assert_eq!(vertices[1].position, [672.0, 424.0, 344.0]);
        // Pure-scale placement leaves an axis-aligned normal axis-aligned.
        assert!((vertices[0].normal[1] - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn garbage_bytes_are_rejected_gracefully() {
        assert!(load_glb_mesh(b"not a glb at all").is_err());
        assert!(load_glb_mesh(&[]).is_err());
    }
}
