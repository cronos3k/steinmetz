//! Selection-aware GLB export for the AI detail service.
//!
//! Cube2 selections live in a Z-up coordinate system, while the renderer and
//! GLB exporter use right-handed Y-up coordinates (`x, z, y`).  This module
//! makes that conversion once, clips the renderable surface to the selected
//! volume, and bakes the resulting mesh into the canonical centered unit box
//! required by the detail-service contract.
//!
//! The source mesh is a *surface intersection*: triangles are clipped exactly
//! to the selection AABB, but no new cut-cap faces are synthesized inside solid
//! world volume.  This is intentional: it never invents collision geometry or
//! silently exports adjacent world geometry.  A fully enclosed selection with
//! no renderable surface reports a clear error instead of producing a fake mesh.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use crate::editing::Selection;
use crate::export::optimize_mesh;
use crate::geometry::{build_mesh_with_textures, MeshVertex};
use crate::octree::OctreeWorld;
use crate::texture::TextureRegistry;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const CLIP_EPSILON: f32 = 1.0e-5;

/// The selected volume in GLB/right-handed-Y-up world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionBounds {
    pub minimum: [f32; 3],
    pub maximum: [f32; 3],
}

impl SelectionBounds {
    /// Build bounds from Cube2 `Selection` coordinates.
    ///
    /// `Selection.origin`, `size`, and `grid` are Cube2 Z-up values.  The
    /// returned values follow the GLB coordinate order emitted by
    /// `build_mesh_with_textures`: X, Z, Y.
    pub fn from_cube2_selection(selection: &Selection, world_size: i32) -> Result<Self, String> {
        if !selection.is_valid() {
            return Err("AI Detail requires a non-empty active selection.".to_owned());
        }

        let mut cube2_maximum = [0i32; 3];
        for axis in 0..3 {
            let extent = selection.size[axis]
                .checked_mul(selection.grid)
                .ok_or_else(|| {
                    "selection extent overflowed the Cube2 coordinate range".to_owned()
                })?;
            cube2_maximum[axis] = selection.origin[axis]
                .checked_add(extent)
                .ok_or_else(|| "selection end overflowed the Cube2 coordinate range".to_owned())?;
            if selection.origin[axis] < 0 || cube2_maximum[axis] > world_size {
                return Err(format!(
                    "selection [{:?} .. {:?}] lies outside the {}-unit world.",
                    selection.origin, cube2_maximum, world_size
                ));
            }
        }

        Ok(Self {
            minimum: [
                selection.origin[0] as f32,
                selection.origin[2] as f32,
                selection.origin[1] as f32,
            ],
            maximum: [
                cube2_maximum[0] as f32,
                cube2_maximum[2] as f32,
                cube2_maximum[1] as f32,
            ],
        })
    }

    pub fn extent(self) -> [f32; 3] {
        [
            self.maximum[0] - self.minimum[0],
            self.maximum[1] - self.minimum[1],
            self.maximum[2] - self.minimum[2],
        ]
    }

    pub fn center(self) -> [f32; 3] {
        [
            (self.minimum[0] + self.maximum[0]) * 0.5,
            (self.minimum[1] + self.maximum[1]) * 0.5,
            (self.minimum[2] + self.maximum[2]) * 0.5,
        ]
    }

    /// Column-major affine matrix mapping centered normalized coordinates
    /// (`[-0.5, +0.5]` per axis) back into the original GLB world frame.
    pub fn world_from_normalized(self) -> [f64; 16] {
        let extent = self.extent();
        let center = self.center();
        [
            extent[0] as f64,
            0.0,
            0.0,
            0.0,
            0.0,
            extent[1] as f64,
            0.0,
            0.0,
            0.0,
            0.0,
            extent[2] as f64,
            0.0,
            center[0] as f64,
            center[1] as f64,
            center[2] as f64,
            1.0,
        ]
    }
}

/// Metadata required by an editor to submit the canonical proxy mesh and later
/// place a normalized generated result back in the source world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedSelectionExport {
    pub selection_bounds_glb: SelectionBounds,
    pub world_from_normalized: [f64; 16],
    pub triangle_count: usize,
}

/// Export the selected renderable surface as a centered, unit-box GLB.
///
/// The GLB has fully baked POSITION data and no node transform, so the service
/// can safely validate it and validate any returned result against the same
/// `[-0.5, +0.5]` selection envelope.
pub fn export_glb_normalized_selection(
    path: &str,
    world: &OctreeWorld,
    registry: Option<&TextureRegistry>,
    selection: &Selection,
) -> Result<NormalizedSelectionExport, String> {
    let (export, _vertices, _indices) =
        export_glb_normalized_selection_with_mesh(path, world, registry, selection)?;
    Ok(export)
}

/// Like [`export_glb_normalized_selection`], but also returns the normalized
/// vertex/index buffers baked into the GLB, so callers can derive additional
/// artifacts (e.g. CPU-rendered condition views) without re-parsing the file.
pub fn export_glb_normalized_selection_with_mesh(
    path: &str,
    world: &OctreeWorld,
    registry: Option<&TextureRegistry>,
    selection: &Selection,
) -> Result<(NormalizedSelectionExport, Vec<MeshVertex>, Vec<u32>), String> {
    let selection_bounds = SelectionBounds::from_cube2_selection(selection, world.world_size())?;
    let (raw_vertices, raw_indices) = build_mesh_with_textures(world, registry);
    if raw_vertices.is_empty() || raw_indices.is_empty() {
        return Err(
            "world produces an empty renderable mesh; nothing can be submitted.".to_owned(),
        );
    }

    let (mut clipped_vertices, clipped_indices) =
        clip_mesh_to_aabb(&raw_vertices, &raw_indices, selection_bounds);
    if clipped_vertices.is_empty() || clipped_indices.is_empty() {
        return Err(
            "the selection does not intersect the current renderable surface. Select visible geometry; enclosed solid-volume cut caps are not synthesized."
                .to_owned(),
        );
    }

    normalize_positions_and_normals(&mut clipped_vertices, selection_bounds)?;
    let (vertices, indices) = optimize_mesh(&clipped_vertices, &clipped_indices);
    if vertices.is_empty() || indices.is_empty() {
        return Err(
            "the selected surface became degenerate after clipping and normalization.".to_owned(),
        );
    }

    write_normalized_glb(path, &vertices, &indices)?;
    let export = NormalizedSelectionExport {
        selection_bounds_glb: selection_bounds,
        world_from_normalized: selection_bounds.world_from_normalized(),
        triangle_count: indices.len() / 3,
    };
    Ok((export, vertices, indices))
}

fn clip_mesh_to_aabb(
    source_vertices: &[MeshVertex],
    source_indices: &[u32],
    bounds: SelectionBounds,
) -> (Vec<MeshVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for triangle in source_indices.chunks_exact(3) {
        let Some(&a) = source_vertices.get(triangle[0] as usize) else {
            continue;
        };
        let Some(&b) = source_vertices.get(triangle[1] as usize) else {
            continue;
        };
        let Some(&c) = source_vertices.get(triangle[2] as usize) else {
            continue;
        };

        // Keep the normal exporter convention: layer 0 is the sky slot and
        // must not become part of a detail proxy.  Negative alpha values are
        // special material/debug codes and remain valid selection geometry.
        if a.color[3] >= 0.0 && a.color[3].round() as i32 == 0 {
            continue;
        }

        let mut polygon = vec![a, b, c];
        for axis in 0..3 {
            polygon = clip_polygon_to_plane(&polygon, axis, bounds.minimum[axis], true);
            if polygon.len() < 3 {
                break;
            }
            polygon = clip_polygon_to_plane(&polygon, axis, bounds.maximum[axis], false);
            if polygon.len() < 3 {
                break;
            }
        }
        if polygon.len() < 3 {
            continue;
        }

        let base = vertices.len() as u32;
        vertices.extend_from_slice(&polygon);
        for i in 1..polygon.len() - 1 {
            let i0 = base;
            let i1 = base + i as u32;
            let i2 = base + i as u32 + 1;
            if triangle_area_squared(
                &vertices[i0 as usize],
                &vertices[i1 as usize],
                &vertices[i2 as usize],
            ) > CLIP_EPSILON * CLIP_EPSILON
            {
                indices.extend_from_slice(&[i0, i1, i2]);
            }
        }
    }

    (vertices, indices)
}

fn clip_polygon_to_plane(
    input: &[MeshVertex],
    axis: usize,
    plane: f32,
    keep_greater: bool,
) -> Vec<MeshVertex> {
    if input.is_empty() {
        return Vec::new();
    }

    let mut output = Vec::with_capacity(input.len() + 1);
    let mut previous = input[input.len() - 1];
    let mut previous_inside = is_inside(previous.position[axis], plane, keep_greater);

    for &current in input {
        let current_inside = is_inside(current.position[axis], plane, keep_greater);
        if current_inside != previous_inside {
            output.push(intersect_plane(previous, current, axis, plane));
        }
        if current_inside {
            output.push(current);
        }
        previous = current;
        previous_inside = current_inside;
    }

    output
}

fn is_inside(value: f32, plane: f32, keep_greater: bool) -> bool {
    if keep_greater {
        value >= plane - CLIP_EPSILON
    } else {
        value <= plane + CLIP_EPSILON
    }
}

fn intersect_plane(a: MeshVertex, b: MeshVertex, axis: usize, plane: f32) -> MeshVertex {
    let denominator = b.position[axis] - a.position[axis];
    let t = if denominator.abs() <= f32::EPSILON {
        0.0
    } else {
        ((plane - a.position[axis]) / denominator).clamp(0.0, 1.0)
    };
    interpolate_vertex(a, b, t)
}

fn interpolate_vertex(a: MeshVertex, b: MeshVertex, t: f32) -> MeshVertex {
    let lerp = |left: f32, right: f32| left + (right - left) * t;
    let mut normal = [
        lerp(a.normal[0], b.normal[0]),
        lerp(a.normal[1], b.normal[1]),
        lerp(a.normal[2], b.normal[2]),
    ];
    normalize_vector(&mut normal);
    MeshVertex {
        position: [
            lerp(a.position[0], b.position[0]),
            lerp(a.position[1], b.position[1]),
            lerp(a.position[2], b.position[2]),
        ],
        normal,
        uv: [lerp(a.uv[0], b.uv[0]), lerp(a.uv[1], b.uv[1])],
        color: [
            lerp(a.color[0], b.color[0]),
            lerp(a.color[1], b.color[1]),
            lerp(a.color[2], b.color[2]),
            lerp(a.color[3], b.color[3]),
        ],
    }
}

fn normalize_positions_and_normals(
    vertices: &mut [MeshVertex],
    bounds: SelectionBounds,
) -> Result<(), String> {
    let extent = bounds.extent();
    if extent
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err("selection has a non-positive or non-finite extent.".to_owned());
    }
    let center = bounds.center();

    for vertex in vertices {
        for axis in 0..3 {
            vertex.position[axis] =
                ((vertex.position[axis] - center[axis]) / extent[axis]).clamp(-0.5, 0.5);
            // The inverse scale maps the position into unit-box coordinates;
            // normals therefore receive the inverse-transpose (the original
            // world extents) before normalization.
            vertex.normal[axis] *= extent[axis];
        }
        normalize_vector(&mut vertex.normal);
    }

    Ok(())
}

fn normalize_vector(vector: &mut [f32; 3]) {
    let length_squared = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
    if length_squared > f32::EPSILON {
        let inverse_length = length_squared.sqrt().recip();
        vector[0] *= inverse_length;
        vector[1] *= inverse_length;
        vector[2] *= inverse_length;
    }
}

fn triangle_area_squared(a: &MeshVertex, b: &MeshVertex, c: &MeshVertex) -> f32 {
    let ab = [
        b.position[0] - a.position[0],
        b.position[1] - a.position[1],
        b.position[2] - a.position[2],
    ];
    let ac = [
        c.position[0] - a.position[0],
        c.position[1] - a.position[1],
        c.position[2] - a.position[2],
    ];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct MaterialKey([i16; 3]);

impl MaterialKey {
    fn from_vertex(vertex: &MeshVertex) -> Self {
        Self(std::array::from_fn(|axis| {
            (vertex.color[axis].clamp(0.0, 1.0) * 1_000.0).round() as i16
        }))
    }

    fn color(self) -> [f32; 3] {
        [
            self.0[0] as f32 / 1_000.0,
            self.0[1] as f32 / 1_000.0,
            self.0[2] as f32 / 1_000.0,
        ]
    }
}

struct PrimitiveGroup {
    material: MaterialKey,
    indices: Vec<u32>,
}

fn write_normalized_glb(
    path: &str,
    vertices: &[MeshVertex],
    indices: &[u32],
) -> Result<(), String> {
    let mut group_lookup = HashMap::<MaterialKey, usize>::new();
    let mut groups = Vec::<PrimitiveGroup>::new();
    for triangle in indices.chunks_exact(3) {
        let Some(vertex) = vertices.get(triangle[0] as usize) else {
            continue;
        };
        let material = MaterialKey::from_vertex(vertex);
        let group_index = *group_lookup.entry(material).or_insert_with(|| {
            let index = groups.len();
            groups.push(PrimitiveGroup {
                material,
                indices: Vec::new(),
            });
            index
        });
        groups[group_index].indices.extend_from_slice(triangle);
    }
    if groups.is_empty() {
        return Err(
            "the selection contains no renderable triangles after material grouping.".to_owned(),
        );
    }

    let position_bytes = vertices.len() * 12;
    let normal_bytes = vertices.len() * 12;
    let uv_bytes = vertices.len() * 8;
    let index_bytes = indices.len() * 4;
    let position_offset = 0usize;
    let normal_offset = position_offset + position_bytes;
    let uv_offset = normal_offset + normal_bytes;
    let index_offset = uv_offset + uv_bytes;
    let buffer_length = align4(index_offset + index_bytes);
    let mut buffer = vec![0u8; buffer_length];

    let mut position_min = [f32::MAX; 3];
    let mut position_max = [f32::MIN; 3];
    for (index, vertex) in vertices.iter().enumerate() {
        let position_at = position_offset + index * 12;
        let normal_at = normal_offset + index * 12;
        let uv_at = uv_offset + index * 8;
        for axis in 0..3 {
            buffer[position_at + axis * 4..position_at + axis * 4 + 4]
                .copy_from_slice(&vertex.position[axis].to_le_bytes());
            buffer[normal_at + axis * 4..normal_at + axis * 4 + 4]
                .copy_from_slice(&vertex.normal[axis].to_le_bytes());
            position_min[axis] = position_min[axis].min(vertex.position[axis]);
            position_max[axis] = position_max[axis].max(vertex.position[axis]);
        }
        for axis in 0..2 {
            buffer[uv_at + axis * 4..uv_at + axis * 4 + 4]
                .copy_from_slice(&vertex.uv[axis].to_le_bytes());
        }
    }

    let mut index_write_offset = index_offset;
    let mut index_accessor_json = Vec::with_capacity(groups.len());
    let mut running_indices = 0usize;
    for group in &groups {
        let mut index_min = u32::MAX;
        let mut index_max = 0u32;
        for &index in &group.indices {
            buffer[index_write_offset..index_write_offset + 4]
                .copy_from_slice(&index.to_le_bytes());
            index_write_offset += 4;
            index_min = index_min.min(index);
            index_max = index_max.max(index);
        }
        index_accessor_json.push(format!(
            r#"{{"bufferView":3,"byteOffset":{},"componentType":5125,"count":{},"type":"SCALAR","min":[{}],"max":[{}]}}"#,
            running_indices * 4,
            group.indices.len(),
            index_min,
            index_max,
        ));
        running_indices += group.indices.len();
    }

    let accessors = [
        format!(
            r#"{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
            vertices.len(),
            format_f32(position_min[0]),
            format_f32(position_min[1]),
            format_f32(position_min[2]),
            format_f32(position_max[0]),
            format_f32(position_max[1]),
            format_f32(position_max[2]),
        ),
        format!(
            r#"{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}}"#,
            vertices.len(),
        ),
        format!(
            r#"{{"bufferView":2,"componentType":5126,"count":{},"type":"VEC2"}}"#,
            vertices.len(),
        ),
    ];
    let mut all_accessors = accessors.into_iter().collect::<Vec<_>>();
    all_accessors.extend(index_accessor_json);

    let primitives = groups.iter().enumerate().map(|(index, _)| {
        format!(
            r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":{},"material":{}}}"#,
            index + 3,
            index,
        )
    }).collect::<Vec<_>>();
    let materials = groups.iter().map(|group| {
        let color = group.material.color();
        format!(
            r#"{{"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},1.0],"metallicFactor":0.0,"roughnessFactor":0.8}}}}"#,
            format_f32(color[0]), format_f32(color[1]), format_f32(color[2]),
        )
    }).collect::<Vec<_>>();
    let buffer_views = [
        format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
            position_offset, position_bytes
        ),
        format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
            normal_offset, normal_bytes
        ),
        format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
            uv_offset, uv_bytes
        ),
        format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}"#,
            index_offset, index_bytes
        ),
    ];

    let json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"Cube Bauhaus selection detail bridge"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{}]}}],"accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}],"materials":[{}]}}"#,
        primitives.join(","),
        all_accessors.join(","),
        buffer_views.join(","),
        buffer_length,
        materials.join(","),
    );

    write_glb(path, json.as_bytes(), &buffer)
}

fn write_glb(path: &str, json: &[u8], buffer: &[u8]) -> Result<(), String> {
    let json_length = align4(json.len());
    let buffer_length = align4(buffer.len());
    let total_length = 12usize + 8 + json_length + 8 + buffer_length;
    let output = Path::new(path);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|error| {
            format!(
                "could not create GLB output directory {}: {error}",
                parent.display()
            )
        })?;
    }
    let file = std::fs::File::create(output)
        .map_err(|error| format!("could not create GLB {}: {error}", output.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    writer
        .write_all(&GLB_MAGIC.to_le_bytes())
        .map_err(io_error)?;
    writer.write_all(&2u32.to_le_bytes()).map_err(io_error)?;
    writer
        .write_all(&(total_length as u32).to_le_bytes())
        .map_err(io_error)?;
    writer
        .write_all(&(json_length as u32).to_le_bytes())
        .map_err(io_error)?;
    writer
        .write_all(&CHUNK_JSON.to_le_bytes())
        .map_err(io_error)?;
    writer.write_all(json).map_err(io_error)?;
    if json_length > json.len() {
        writer
            .write_all(&vec![b' '; json_length - json.len()])
            .map_err(io_error)?;
    }
    writer
        .write_all(&(buffer_length as u32).to_le_bytes())
        .map_err(io_error)?;
    writer
        .write_all(&CHUNK_BIN.to_le_bytes())
        .map_err(io_error)?;
    writer.write_all(buffer).map_err(io_error)?;
    if buffer_length > buffer.len() {
        writer
            .write_all(&vec![0u8; buffer_length - buffer.len()])
            .map_err(io_error)?;
    }
    writer.flush().map_err(io_error)
}

fn align4(value: usize) -> usize {
    (value + 3) & !3
}

fn format_f32(value: f32) -> String {
    if value == value.floor() && value.abs() < 1.0e15 {
        format!("{value:.1}")
    } else {
        value.to_string()
    }
}

fn io_error(error: std::io::Error) -> String {
    format!("I/O error writing normalized GLB: {error}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(position: [f32; 3]) -> MeshVertex {
        MeshVertex {
            position,
            normal: [0.0, 1.0, 0.0],
            uv: [position[0], position[1]],
            color: [0.5, 0.5, 0.5, -1.0],
        }
    }

    #[test]
    fn cube2_selection_is_converted_to_glb_y_up_axes() {
        let selection = Selection {
            origin: [10, 20, 30],
            size: [2, 3, 4],
            grid: 8,
            ..Selection::default()
        };
        let bounds = SelectionBounds::from_cube2_selection(&selection, 128).unwrap();
        assert_eq!(bounds.minimum, [10.0, 30.0, 20.0]);
        assert_eq!(bounds.maximum, [26.0, 62.0, 44.0]);
    }

    #[test]
    fn placement_matrix_restores_selection_center_and_extents() {
        let bounds = SelectionBounds {
            minimum: [10.0, 30.0, 20.0],
            maximum: [26.0, 62.0, 44.0],
        };
        assert_eq!(
            bounds.world_from_normalized(),
            [
                16.0, 0.0, 0.0, 0.0, 0.0, 32.0, 0.0, 0.0, 0.0, 0.0, 24.0, 0.0, 18.0, 46.0, 32.0,
                1.0,
            ]
        );
    }

    #[test]
    fn clipping_keeps_only_selected_triangle_area() {
        let source = vec![
            vertex([-1.0, 0.0, 0.0]),
            vertex([1.0, 0.0, 0.0]),
            vertex([0.0, 1.0, 0.0]),
        ];
        let bounds = SelectionBounds {
            minimum: [0.0, 0.0, -1.0],
            maximum: [0.5, 0.5, 1.0],
        };
        let (vertices, indices) = clip_mesh_to_aabb(&source, &[0, 1, 2], bounds);
        assert!(!indices.is_empty());
        for index in indices {
            let position = vertices[index as usize].position;
            assert!(
                (bounds.minimum[0] - CLIP_EPSILON..=bounds.maximum[0] + CLIP_EPSILON)
                    .contains(&position[0])
            );
            assert!(
                (bounds.minimum[1] - CLIP_EPSILON..=bounds.maximum[1] + CLIP_EPSILON)
                    .contains(&position[1])
            );
            assert!(
                (bounds.minimum[2] - CLIP_EPSILON..=bounds.maximum[2] + CLIP_EPSILON)
                    .contains(&position[2])
            );
        }
    }

    #[test]
    fn normalization_reaches_centered_unit_box() {
        let bounds = SelectionBounds {
            minimum: [10.0, 20.0, 30.0],
            maximum: [30.0, 60.0, 50.0],
        };
        let mut vertices = vec![vertex([10.0, 20.0, 30.0]), vertex([30.0, 60.0, 50.0])];
        normalize_positions_and_normals(&mut vertices, bounds).unwrap();
        assert_eq!(vertices[0].position, [-0.5, -0.5, -0.5]);
        assert_eq!(vertices[1].position, [0.5, 0.5, 0.5]);
    }

    #[test]
    fn normalized_selection_export_writes_a_self_contained_glb() {
        use crate::octree::{newcubes, Cube, F_EMPTY, MAT_AIR};

        let mut root = newcubes(F_EMPTY, MAT_AIR);
        // A solid root child surrounded by empty children has visible faces
        // inside the world, making a small deterministic proxy fixture.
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
            "cube-bauhaus-selection-export-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));

        let export = export_glb_normalized_selection(
            path.to_str().unwrap(),
            &world,
            Some(&TextureRegistry::new()),
            &selection,
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(export.triangle_count > 0);
        assert!(bytes.len() >= 20);
        assert_eq!(&bytes[..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        let json_length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            CHUNK_JSON
        );
        let json = std::str::from_utf8(&bytes[20..20 + json_length]).unwrap();
        assert!(json.contains("\"POSITION\""));
        assert!(json.contains("\"NORMAL\""));
        assert!(!json.contains("\"matrix\""));
    }
}
