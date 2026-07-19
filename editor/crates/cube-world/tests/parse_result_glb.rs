//! Smoke test: parse a real AI-detail result GLB from the workspace's job
//! archive.  The fixture directory is read-only reference data; when it is
//! absent (fresh checkout without job history) the test passes trivially.

use std::path::PathBuf;

#[test]
fn real_detail_result_glb_parses() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ai-detail-jobs/selection-1784429452984-000/detailed-selection.glb");
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!("skipping: fixture not present at {}", path.display());
        return;
    };

    let loaded = cube_world::load_glb_mesh(&bytes).expect("real result GLB must parse");
    assert!(loaded.triangle_count() > 0, "result has no triangles");
    assert!(!loaded.vertices.is_empty());

    // Detail results are normalized to the centered unit box (with a small
    // service-side envelope padding tolerance).
    for vertex in &loaded.vertices {
        for axis in 0..3 {
            assert!(
                vertex.position[axis].abs() <= 0.75,
                "vertex far outside the unit box: {:?}",
                vertex.position,
            );
        }
    }

    if let Some(texture) = &loaded.texture {
        assert!(texture.width > 0 && texture.height > 0);
        assert_eq!(
            texture.rgba.len(),
            texture.width as usize * texture.height as usize * 4,
        );
        eprintln!(
            "parsed result: {} triangles, baked texture {}x{}",
            loaded.triangle_count(),
            texture.width,
            texture.height,
        );
    } else {
        eprintln!(
            "parsed result: {} triangles, no baked texture",
            loaded.triangle_count(),
        );
    }
}
