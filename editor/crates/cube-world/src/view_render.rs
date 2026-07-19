//! Deterministic CPU renders of the normalized selection proxy.
//!
//! The AI detail conditioner consumes small orthographic "condition views" of
//! the submitted unit-box mesh.  Rendering them here — with a pure software
//! rasterizer over the exact `MeshVertex`/index buffers baked into the GLB —
//! keeps the images byte-reproducible across machines and completely
//! independent from the Vulkan renderer.  Plain f32 math, fixed iteration
//! order, no threads, no external dependencies.

use crate::geometry::MeshVertex;

/// Orthographic window half-extent: the `[-0.5, +0.5]` unit box plus the same
/// 1.25 framing margin the Blender conditioner applies.
const ORTHO_HALF_EXTENT: f32 = 0.625;
/// Opaque light-grey background behind the mesh.
const BACKGROUND: [u8; 4] = [230, 230, 230, 255];
/// Neutral blue-grey base material, matching the conditioner's neutral blue.
const BASE_COLOR: [f32; 3] = [0.45, 0.52, 0.75];
/// Headlight (light direction = view direction) weight.
const HEADLIGHT_WEIGHT: f32 = 0.75;
/// Top fill light from +Y weight.
const FILL_WEIGHT: f32 = 0.35;
/// Constant ambient term.
const AMBIENT: f32 = 0.25;

/// Which fixed orthographic condition view to render.
///
/// Axis semantics match the Blender conditioner after glTF axis conversion
/// (right-handed Y-up, the same frame the normalized selection GLB uses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionView {
    /// Camera on +Z looking toward -Z, up +Y.
    Front,
    /// Camera on +X looking toward -X, up +Y.
    Right,
    /// Camera on -Z looking toward +Z, up +Y.
    Rear,
    /// Camera on -X looking toward +X, up +Y.
    Left,
}

impl ConditionView {
    /// Unit vector from the surface toward the camera.
    fn toward_camera(self) -> [f32; 3] {
        match self {
            ConditionView::Front => [0.0, 0.0, 1.0],
            ConditionView::Right => [1.0, 0.0, 0.0],
            ConditionView::Rear => [0.0, 0.0, -1.0],
            ConditionView::Left => [-1.0, 0.0, 0.0],
        }
    }
}

/// Render one orthographic condition view of a normalized selection mesh.
///
/// Returns a tightly packed RGBA8 buffer of `resolution * resolution` pixels
/// (row 0 at the top).  Triangles are treated as double-sided — cube surface
/// geometry may face either way — and shaded flat with the geometric normal.
/// Degenerate triangles are skipped and off-screen pixels are clipped.
pub fn render_condition_view(
    vertices: &[MeshVertex],
    indices: &[u32],
    view: ConditionView,
    resolution: u32,
) -> Vec<u8> {
    let size = resolution as usize;
    let mut pixels = Vec::with_capacity(size * size * 4);
    for _ in 0..size * size {
        pixels.extend_from_slice(&BACKGROUND);
    }
    if size == 0 {
        return pixels;
    }
    let mut depth = vec![f32::INFINITY; size * size];

    for triangle in indices.chunks_exact(3) {
        let Some(&a) = vertices.get(triangle[0] as usize) else {
            continue;
        };
        let Some(&b) = vertices.get(triangle[1] as usize) else {
            continue;
        };
        let Some(&c) = vertices.get(triangle[2] as usize) else {
            continue;
        };

        // Zero-area triangles have no usable geometric normal.
        let Some(color) = shade_triangle(a.position, b.position, c.position, view) else {
            continue;
        };

        let p0 = project(a.position, view, resolution);
        let p1 = project(b.position, view, resolution);
        let p2 = project(c.position, view, resolution);
        let area = edge_function(p0, p1, [p2[0], p2[1]]);
        if !area.is_finite() || area.abs() <= f32::EPSILON {
            // Degenerate or edge-on in this projection: nothing to fill.
            continue;
        }

        // Pixel-space bounding box, clipped to the image.  The comparisons
        // also reject NaN coordinates.
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor();
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil();
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor();
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil();
        if !(min_x <= max_x && min_y <= max_y)
            || max_x < 0.0
            || max_y < 0.0
            || min_x >= size as f32
            || min_y >= size as f32
        {
            continue;
        }
        let x_begin = min_x.max(0.0) as usize;
        let x_end = max_x.min((size - 1) as f32) as usize;
        let y_begin = min_y.max(0.0) as usize;
        let y_end = max_y.min((size - 1) as f32) as usize;

        for pixel_y in y_begin..=y_end {
            for pixel_x in x_begin..=x_end {
                let sample = [pixel_x as f32 + 0.5, pixel_y as f32 + 0.5];
                // Dividing each edge function by the signed area yields
                // barycentric weights whose sign test accepts both windings,
                // keeping the rasterizer double-sided.
                let w0 = edge_function(p1, p2, sample) / area;
                let w1 = edge_function(p2, p0, sample) / area;
                let w2 = edge_function(p0, p1, sample) / area;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let sample_depth = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let index = pixel_y * size + pixel_x;
                if sample_depth < depth[index] {
                    depth[index] = sample_depth;
                    pixels[index * 4..index * 4 + 4].copy_from_slice(&color);
                }
            }
        }
    }

    pixels
}

/// Project a normalized-mesh position into pixel space.
///
/// Returns `[pixel_x, pixel_y, depth]`: the orthographic window spans
/// `[-ORTHO_HALF_EXTENT, +ORTHO_HALF_EXTENT]` on both screen axes, image rows
/// grow downward, and depth grows away from the camera so a plain less-than
/// z-test keeps the surface nearest the camera.
fn project(position: [f32; 3], view: ConditionView, resolution: u32) -> [f32; 3] {
    let (screen_x, screen_y, depth) = match view {
        // Camera on +Z: screen right is world +X, nearer surfaces have larger Z.
        ConditionView::Front => (position[0], position[1], -position[2]),
        // Camera on +X: screen right is world -Z, nearer surfaces have larger X.
        ConditionView::Right => (-position[2], position[1], -position[0]),
        // Camera on -Z: screen right is world -X, nearer surfaces have smaller Z.
        ConditionView::Rear => (-position[0], position[1], position[2]),
        // Camera on -X: screen right is world +Z, nearer surfaces have smaller X.
        ConditionView::Left => (position[2], position[1], position[0]),
    };
    let pixels_per_unit = resolution as f32 / (2.0 * ORTHO_HALF_EXTENT);
    [
        (screen_x + ORTHO_HALF_EXTENT) * pixels_per_unit,
        (ORTHO_HALF_EXTENT - screen_y) * pixels_per_unit,
        depth,
    ]
}

/// Signed twice-area of the pixel-space triangle `(a, b, sample)`.
fn edge_function(a: [f32; 3], b: [f32; 3], sample: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (sample[1] - a[1]) - (b[1] - a[1]) * (sample[0] - a[0])
}

/// Flat Lambert shading from the geometric normal, or `None` for degenerate
/// triangles.  The normal is flipped toward the camera first (double-sided
/// surfaces), then lit by the headlight, the +Y fill light, and ambient.
fn shade_triangle(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    view: ConditionView,
) -> Option<[u8; 4]> {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let mut normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let length_squared =
        normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if !(length_squared > f32::EPSILON) {
        return None;
    }
    let inverse_length = length_squared.sqrt().recip();
    for component in &mut normal {
        *component *= inverse_length;
    }

    let toward_camera = view.toward_camera();
    let mut headlight = normal[0] * toward_camera[0]
        + normal[1] * toward_camera[1]
        + normal[2] * toward_camera[2];
    if headlight < 0.0 {
        for component in &mut normal {
            *component = -*component;
        }
        headlight = -headlight;
    }
    let fill = normal[1].max(0.0);
    let intensity = (AMBIENT + HEADLIGHT_WEIGHT * headlight + FILL_WEIGHT * fill).min(1.0);

    Some([
        quantize(BASE_COLOR[0] * intensity),
        quantize(BASE_COLOR[1] * intensity),
        quantize(BASE_COLOR[2] * intensity),
        255,
    ])
}

fn quantize(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editing::Selection;
    use crate::octree::{newcubes, OctreeWorld, F_EMPTY, MAT_AIR};
    use crate::selection_export::export_glb_normalized_selection_with_mesh;
    use crate::texture::TextureRegistry;
    use std::collections::HashSet;

    /// Normalized mesh of the same deterministic fixture used by
    /// `normalized_selection_export_writes_a_self_contained_glb`, with one
    /// front-top corner pushed down so a sloped face is visible from the
    /// front camera (a purely axis-aligned box shows a single shade).
    fn fixture_mesh() -> (Vec<MeshVertex>, Vec<u32>) {
        use crate::octree::Cube;

        let mut root = newcubes(F_EMPTY, MAT_AIR);
        root[0] = Cube::solid();
        // Corner 6 = (x=0, y=1, z=1) sits on the Cube2 y=8 face (GLB +Z,
        // the front camera side); lowering it exposes a slanted top face.
        root[0].set_corner(6, [0, 8, 4]);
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
            "cube-bauhaus-view-render-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));

        let (_, vertices, indices) = export_glb_normalized_selection_with_mesh(
            path.to_str().unwrap(),
            &world,
            Some(&TextureRegistry::new()),
            &selection,
        )
        .unwrap();
        let _ = std::fs::remove_file(&path);
        (vertices, indices)
    }

    fn vertex(position: [f32; 3]) -> MeshVertex {
        MeshVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            color: [0.5, 0.5, 0.5, -1.0],
        }
    }

    #[test]
    fn front_view_of_fixture_is_shaded_geometry_on_background() {
        let (vertices, indices) = fixture_mesh();
        let resolution = 128u32;
        let pixels = render_condition_view(&vertices, &indices, ConditionView::Front, resolution);
        assert_eq!(pixels.len(), (resolution * resolution * 4) as usize);

        let mut foreground = 0usize;
        let mut colors = HashSet::new();
        for pixel in pixels.chunks_exact(4) {
            if pixel != BACKGROUND {
                foreground += 1;
                colors.insert([pixel[0], pixel[1], pixel[2], pixel[3]]);
            }
        }
        // The unit box fills 80% of the 1.25-margin window, so its projection
        // must cover a substantial share of the image.
        assert!(
            foreground > (resolution * resolution) as usize / 4,
            "only {foreground} non-background pixels",
        );
        // The slanted face must shade differently from the axis-aligned front
        // face: at least two distinct non-background colors.
        assert!(colors.len() >= 2, "expected shading variety, got {colors:?}");
    }

    #[test]
    fn rendering_is_deterministic() {
        let (vertices, indices) = fixture_mesh();
        let first = render_condition_view(&vertices, &indices, ConditionView::Front, 128);
        let second = render_condition_view(&vertices, &indices, ConditionView::Front, 128);
        assert_eq!(first, second);
        let first_right = render_condition_view(&vertices, &indices, ConditionView::Right, 128);
        let second_right = render_condition_view(&vertices, &indices, ConditionView::Right, 128);
        assert_eq!(first_right, second_right);
    }

    #[test]
    fn front_and_right_views_differ_for_asymmetric_geometry() {
        // A large +Z-facing triangle (front-on for Front, edge-on for Right)
        // plus a small +X-facing triangle (the reverse), so the two views
        // cannot coincide.
        let vertices = vec![
            vertex([-0.4, -0.4, 0.1]),
            vertex([0.4, -0.4, 0.1]),
            vertex([0.0, 0.4, 0.1]),
            vertex([0.2, -0.3, -0.3]),
            vertex([0.2, -0.3, 0.3]),
            vertex([0.2, 0.4, 0.0]),
        ];
        let indices = vec![0, 1, 2, 3, 4, 5];
        let front = render_condition_view(&vertices, &indices, ConditionView::Front, 128);
        let right = render_condition_view(&vertices, &indices, ConditionView::Right, 128);
        assert_ne!(front, right);
        assert!(front.chunks_exact(4).any(|pixel| pixel != BACKGROUND));
        assert!(right.chunks_exact(4).any(|pixel| pixel != BACKGROUND));
    }

    /// Asymmetric fixture visible from all four turntable views: four small
    /// triangles at distinct offsets facing +Z, +X, -Z, and -X, each shifted
    /// off-center differently so no two projections can coincide.
    fn four_view_asymmetric_mesh() -> (Vec<MeshVertex>, Vec<u32>) {
        let vertices = vec![
            // Facing +Z (front), upper-left of the front view.
            vertex([-0.45, 0.1, 0.2]),
            vertex([-0.15, 0.1, 0.2]),
            vertex([-0.3, 0.45, 0.2]),
            // Facing +X (right), lower area.
            vertex([0.3, -0.45, -0.1]),
            vertex([0.3, -0.45, 0.3]),
            vertex([0.3, -0.1, 0.1]),
            // Facing -Z (rear), small and near the top.
            vertex([0.05, 0.3, -0.35]),
            vertex([0.35, 0.3, -0.35]),
            vertex([0.2, 0.48, -0.35]),
            // Facing -X (left), wide and near the bottom.
            vertex([-0.4, -0.48, -0.4]),
            vertex([-0.4, -0.48, 0.45]),
            vertex([-0.4, -0.2, 0.0]),
        ];
        let indices = (0..12u32).collect();
        (vertices, indices)
    }

    #[test]
    fn rear_and_left_views_are_distinct_and_deterministic() {
        let (vertices, indices) = four_view_asymmetric_mesh();
        let views = [
            ConditionView::Front,
            ConditionView::Right,
            ConditionView::Rear,
            ConditionView::Left,
        ];
        let mut renders = Vec::new();
        for view in views {
            let first = render_condition_view(&vertices, &indices, view, 128);
            let second = render_condition_view(&vertices, &indices, view, 128);
            assert_eq!(first, second, "{view:?} render is not deterministic");
            assert!(
                first.chunks_exact(4).any(|pixel| pixel != BACKGROUND),
                "{view:?} render is empty",
            );
            renders.push(first);
        }
        // All four views must differ pairwise on this asymmetric mesh.
        for i in 0..renders.len() {
            for j in i + 1..renders.len() {
                assert_ne!(
                    renders[i], renders[j],
                    "{:?} and {:?} rendered identically",
                    views[i], views[j],
                );
            }
        }
    }

    #[test]
    fn rear_view_mirrors_front_screen_x_for_flat_geometry() {
        // A single +Z-facing triangle seen from the rear appears mirrored in
        // screen X (and lit from behind, so only compare coverage): the pixel
        // at (x, y) in the front view corresponds to (width-1-x, y) rear.
        let vertices = vec![
            vertex([-0.4, -0.2, 0.0]),
            vertex([0.1, -0.2, 0.0]),
            vertex([-0.15, 0.3, 0.0]),
        ];
        let indices = vec![0, 1, 2];
        let resolution = 64u32;
        let front = render_condition_view(&vertices, &indices, ConditionView::Front, resolution);
        let rear = render_condition_view(&vertices, &indices, ConditionView::Rear, resolution);
        let size = resolution as usize;
        for y in 0..size {
            for x in 0..size {
                let front_covered = front[(y * size + x) * 4..][..4] != BACKGROUND;
                let rear_covered =
                    rear[(y * size + (size - 1 - x)) * 4..][..4] != BACKGROUND;
                assert_eq!(front_covered, rear_covered, "mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn degenerate_triangles_and_bad_indices_are_skipped() {
        let vertices = vec![
            vertex([-0.1, -0.1, 0.0]),
            vertex([0.1, -0.1, 0.0]),
            vertex([0.0, 0.1, 0.0]),
        ];
        // Zero-area triangle plus an index past the vertex buffer: both must
        // be ignored without panicking, leaving only the background.
        let indices = vec![0, 0, 1, 0, 1, 99];
        let pixels = render_condition_view(&vertices, &indices, ConditionView::Front, 64);
        assert!(pixels.chunks_exact(4).all(|pixel| pixel == BACKGROUND));
    }
}
