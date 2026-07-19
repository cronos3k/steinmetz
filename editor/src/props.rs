//! Per-map accepted AI-detail props sidecar.
//!
//! Accepted props persist in a self-contained, schema-versioned TOML file
//! next to the map: `<mapname>.props.toml` (the pattern is vendored from
//! CUB's `cub-level` TOML level format — serde + toml only, round-trip
//! tested).  A missing file simply means "no props"; a corrupt file is
//! reported as an error so the caller can warn without crashing or
//! clobbering the file.
//!
//! Each prop references its result GLB (absolute path, or relative to the
//! map's directory) and stores the full column-major 4x4 f64
//! `world_from_normalized` placement matrix — lossless and identical to the
//! job's placement manifest.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Current sidecar schema version.
pub const PROPS_SCHEMA_VERSION: u32 = 1;

/// The source blockout selection a detail job was generated from, in Cube2
/// Z-up coordinates.  Written into each job's `local-job.json` (under
/// `selection_cube2_z_up`) at submit time and, on accept, into the prop's
/// sidecar entry — both round-trip losslessly so a later "Load result..." can
/// carve the blockout the result replaces.
///
/// `orient` defaults to 0 when absent so job manifests written before it was
/// recorded still deserialize (the carve itself covers the same cells for
/// every orient; orient only fixes the iteration order/direction).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelectionRecord {
    /// Grid-aligned origin of the selection.
    pub origin: [i32; 3],
    /// Size in grid cells per axis.
    pub size: [i32; 3],
    /// Grid cell size (power of two).
    pub grid: i32,
    /// Active face of the selection (O_LEFT..O_TOP).
    #[serde(default)]
    pub orient: usize,
}

impl SelectionRecord {
    /// Capture the carve-relevant fields of an editor selection.
    pub fn from_selection(selection: &cube_world::Selection) -> Self {
        Self {
            origin: selection.origin,
            size: selection.size,
            grid: selection.grid,
            orient: selection.orient,
        }
    }

    /// Rebuild a full-face editor selection for carve/undo operations.
    pub fn to_selection(&self) -> cube_world::Selection {
        cube_world::Selection {
            origin: self.origin,
            size: self.size,
            grid: self.grid,
            orient: self.orient,
            ..cube_world::Selection::default()
        }
    }
}

/// One accepted AI-detail prop.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PropEntry {
    /// Human-readable name shown in the Props list (defaults to the job id).
    pub display_name: String,
    /// Result GLB path: absolute, or relative to the map's directory.
    pub glb_path: String,
    /// The `ai-detail-jobs` directory name this result came from.
    pub source_job_id: String,
    /// Column-major 4x4 `world_from_normalized` placement matrix.
    pub world_from_normalized: [f64; 16],
    /// When the prop was accepted (unix seconds, informational only).
    pub accepted_at: String,
    /// The blockout selection carved when this prop was previewed, if any.
    ///
    /// Informational + recovery aid: prop loading NEVER re-carves the octree.
    /// If the map file was not saved after accepting (so its blockout is
    /// still solid), the loader uses this to warn that the prop overlaps
    /// unsaved blockout geometry.  Kept last so the TOML entry serializes its
    /// scalar fields before this nested table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carved_selection: Option<SelectionRecord>,
}

impl PropEntry {
    /// Resolve `glb_path` against the map's directory when it is relative.
    pub fn resolve_glb_path(&self, map_path: &Path) -> PathBuf {
        let glb = Path::new(&self.glb_path);
        if glb.is_absolute() {
            glb.to_path_buf()
        } else {
            map_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(glb)
        }
    }
}

/// On-disk shape of the sidecar.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct PropsFile {
    schema_version: u32,
    #[serde(default)]
    props: Vec<PropEntry>,
}

/// Sidecar path for a map: `<mapdir>/<mapstem>.props.toml`.
pub fn props_path_for_map(map_path: &Path) -> PathBuf {
    let stem = map_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("untitled");
    map_path.with_file_name(format!("{stem}.props.toml"))
}

/// Load the accepted props for a map.
///
/// Missing sidecar → `Ok(empty)`.  Unreadable or corrupt sidecar → `Err`
/// with a message suitable for the status line; the caller must not treat
/// this as fatal (and must not overwrite the file until the user accepts a
/// new prop deliberately).
pub fn load_props_for_map(map_path: &Path) -> Result<Vec<PropEntry>, String> {
    let path = props_path_for_map(map_path);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(format!("could not read props sidecar {}: {error}", path.display()));
        }
    };

    let file: PropsFile = toml::from_str(&text)
        .map_err(|error| format!("props sidecar {} is corrupt: {error}", path.display()))?;
    if file.schema_version > PROPS_SCHEMA_VERSION {
        return Err(format!(
            "props sidecar {} uses schema version {} (this editor understands up to {})",
            path.display(),
            file.schema_version,
            PROPS_SCHEMA_VERSION,
        ));
    }
    Ok(file.props)
}

/// Save the accepted props for a map, atomically (write + rename).
pub fn save_props_for_map(map_path: &Path, props: &[PropEntry]) -> Result<(), String> {
    let path = props_path_for_map(map_path);
    let file = PropsFile {
        schema_version: PROPS_SCHEMA_VERSION,
        props: props.to_vec(),
    };
    let text = toml::to_string_pretty(&file)
        .map_err(|error| format!("could not serialize props sidecar: {error}"))?;

    let temporary = path.with_extension("toml.partial");
    std::fs::write(&temporary, text.as_bytes())
        .map_err(|error| format!("could not write {}: {error}", temporary.display()))?;
    if let Err(error) = std::fs::rename(&temporary, &path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(format!("could not finalize {}: {error}", path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_map_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cube-bauhaus-props-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("testmap.ogz")
    }

    fn sample_entry() -> PropEntry {
        PropEntry {
            display_name: "selection-1784429452984-000".to_owned(),
            glb_path: "C:/DEV/Cube-Bauhaus/ai-detail-jobs/selection-1784429452984-000/detailed-selection.glb".to_owned(),
            source_job_id: "selection-1784429452984-000".to_owned(),
            world_from_normalized: [
                16.0, 0.0, 0.0, 0.0,
                0.0, 40.0, 0.0, 0.0,
                0.0, 0.0, 24.0, 0.0,
                664.0, 404.0, 332.0, 1.0,
            ],
            accepted_at: "1789000000".to_owned(),
            carved_selection: None,
        }
    }

    #[test]
    fn sidecar_path_is_next_to_the_map() {
        let path = props_path_for_map(Path::new("C:/maps/base/two_towers.ogz"));
        assert_eq!(
            path,
            Path::new("C:/maps/base/two_towers.props.toml"),
        );
    }

    #[test]
    fn round_trip_preserves_entries_exactly() {
        let map = temp_map_path("roundtrip");
        let entries = vec![sample_entry(), {
            let mut second = sample_entry();
            second.display_name = "second prop".to_owned();
            second.glb_path = "relative/detailed-selection.glb".to_owned();
            second.world_from_normalized[12] = -12.5;
            second
        }];

        save_props_for_map(&map, &entries).unwrap();
        let loaded = load_props_for_map(&map).unwrap();
        assert_eq!(loaded, entries);

        let _ = std::fs::remove_dir_all(map.parent().unwrap());
    }

    #[test]
    fn missing_sidecar_means_no_props() {
        let map = temp_map_path("missing");
        assert_eq!(load_props_for_map(&map).unwrap(), Vec::new());
        let _ = std::fs::remove_dir_all(map.parent().unwrap());
    }

    #[test]
    fn corrupt_sidecar_is_an_error_not_a_panic() {
        let map = temp_map_path("corrupt");
        std::fs::write(props_path_for_map(&map), b"this is [not] valid = toml =").unwrap();
        let error = load_props_for_map(&map).unwrap_err();
        assert!(error.contains("corrupt"), "unexpected error: {error}");
        let _ = std::fs::remove_dir_all(map.parent().unwrap());
    }

    #[test]
    fn future_schema_versions_are_refused() {
        let map = temp_map_path("future");
        std::fs::write(
            props_path_for_map(&map),
            format!("schema_version = {}\n", PROPS_SCHEMA_VERSION + 1),
        )
        .unwrap();
        let error = load_props_for_map(&map).unwrap_err();
        assert!(error.contains("schema version"), "unexpected error: {error}");
        let _ = std::fs::remove_dir_all(map.parent().unwrap());
    }

    #[test]
    fn selection_record_round_trips_through_local_job_json() {
        // The shape written into local-job.json's `selection_cube2_z_up` at
        // submit time must deserialize back identically for "Load result...".
        let record = SelectionRecord {
            origin: [664, 404, 332],
            size: [2, 5, 3],
            grid: 8,
            orient: 5,
        };
        let manifest = serde_json::json!({
            "bridge": "cube-bauhaus-ai-detail",
            "selection_cube2_z_up": record,
        });
        let text = serde_json::to_string_pretty(&manifest).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let loaded: SelectionRecord =
            serde_json::from_value(value["selection_cube2_z_up"].clone()).unwrap();
        assert_eq!(loaded, record);

        // And it must rebuild a valid, carve-equivalent editor selection.
        let selection = loaded.to_selection();
        assert!(selection.is_valid());
        assert_eq!(SelectionRecord::from_selection(&selection), record);
    }

    #[test]
    fn legacy_local_job_selection_without_orient_still_parses() {
        // Manifests written before `orient` was recorded carry only
        // origin/size/grid; orient defaults to 0.
        let legacy = serde_json::json!({
            "origin": [0, 8, 16],
            "size": [1, 2, 3],
            "grid": 4,
        });
        let loaded: SelectionRecord = serde_json::from_value(legacy).unwrap();
        assert_eq!(loaded.origin, [0, 8, 16]);
        assert_eq!(loaded.size, [1, 2, 3]);
        assert_eq!(loaded.grid, 4);
        assert_eq!(loaded.orient, 0);
    }

    #[test]
    fn sidecar_round_trips_the_carved_selection() {
        let map = temp_map_path("carved");
        let mut entry = sample_entry();
        entry.carved_selection = Some(SelectionRecord {
            origin: [640, 384, 320],
            size: [2, 5, 3],
            grid: 8,
            orient: 5,
        });
        // Mix one entry WITH and one WITHOUT a carved selection so both TOML
        // shapes coexist in one file.
        let entries = vec![entry, sample_entry()];

        save_props_for_map(&map, &entries).unwrap();
        let loaded = load_props_for_map(&map).unwrap();
        assert_eq!(loaded, entries);

        let _ = std::fs::remove_dir_all(map.parent().unwrap());
    }

    #[test]
    fn relative_glb_paths_resolve_against_the_map_directory() {
        let entry = PropEntry {
            glb_path: "props/detail.glb".to_owned(),
            ..sample_entry()
        };
        let resolved = entry.resolve_glb_path(Path::new("C:/maps/base/two_towers.ogz"));
        assert_eq!(resolved, Path::new("C:/maps/base/props/detail.glb"));
    }
}
