//! Runtime map picker: scans `packages/base` for installed `.ogz` maps and
//! lets the user switch the loaded world from a "Map" menu in the menu bar.
//!
//! Scanning happens when the menu is opened (plus an explicit Refresh button),
//! so maps installed while the editor is running appear automatically.

use std::path::{Path, PathBuf};

/// One installed map: bare display name (file stem, no extension) plus the
/// full path used to load it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapEntry {
    pub name: String,
    pub path: PathBuf,
}

/// UI state for the "Map" menu.
#[derive(Default)]
pub struct MapPickerState {
    /// Cached directory scan, refreshed when the menu opens.
    pub maps: Vec<MapEntry>,
    /// True while the menu was open last frame (used to rescan on open).
    pub menu_was_open: bool,
    /// Map the user picked this frame; the main loop consumes it.
    pub pending: Option<PathBuf>,
    /// Last load error, shown inside the menu until the next successful load.
    pub last_error: Option<String>,
}

impl MapPickerState {
    pub fn rescan(&mut self, dir: &Path) {
        self.maps = scan_map_directory(dir);
    }
}

/// The directory scanned for installed maps: `<app root>/packages/base`
/// (exe-relative for portable builds; crate dir for dev — see `crate::app_root`).
pub fn default_map_directory() -> PathBuf {
    crate::app_root().join("packages/base")
}

/// True when `path` names an `.ogz` map file (case-insensitive extension).
pub fn is_ogz_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("ogz"))
        .unwrap_or(false)
}

/// Bare display name of a map file: the file stem without the extension.
pub fn map_display_name(path: &Path) -> Option<String> {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .map(str::to_owned)
}

/// Scan `dir` for `.ogz` maps, sorted alphabetically (case-insensitive) by
/// display name. A missing or unreadable directory yields an empty list.
pub fn scan_map_directory(dir: &Path) -> Vec<MapEntry> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };

    let mut maps: Vec<MapEntry> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && is_ogz_file(path))
        .filter_map(|path| {
            map_display_name(&path).map(|name| MapEntry { name, path })
        })
        .collect();

    sort_map_entries(&mut maps);
    maps
}

/// Alphabetical, case-insensitive order by display name; ties broken by the
/// case-sensitive name so the order is total and deterministic.
pub fn sort_map_entries(maps: &mut [MapEntry]) {
    maps.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.name.cmp(&b.name))
    });
}

/// True when `entry` is the currently loaded map. Compared by file stem
/// (case-insensitive, matching Windows path semantics) — all picker entries
/// come from one directory, where stems are unique.
pub fn is_current_map(entry: &MapEntry, current_map_path: Option<&str>) -> bool {
    let Some(current) = current_map_path else {
        return false;
    };
    map_display_name(Path::new(current))
        .map(|current_name| current_name.eq_ignore_ascii_case(&entry.name))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_scan_dir(files: &[&str], subdirs: &[&str]) -> PathBuf {
        let unique = format!(
            "bbc-map-picker-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id(),
        );
        let dir = std::env::temp_dir().join(unique);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for file in files {
            std::fs::write(dir.join(file), b"stub").unwrap();
        }
        for sub in subdirs {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        dir
    }

    #[test]
    fn scan_filters_to_ogz_and_sorts_alphabetically() {
        let dir = make_scan_dir(
            &[
                "two_towers.ogz",
                "Thor2009.ogz",
                "cave.ogz",
                "cave.cfg",
                "notes.txt",
                "preview.jpg",
            ],
            &["subdir.ogz"], // a directory named like a map must be ignored
        );

        let maps = scan_map_directory(&dir);
        let names: Vec<&str> = maps.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["cave", "Thor2009", "two_towers"]);
        assert!(maps.iter().all(|m| is_ogz_file(&m.path)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_matches_extension_case_insensitively() {
        let dir = make_scan_dir(&["upper.OGZ", "mixed.Ogz"], &[]);
        let maps = scan_map_directory(&dir);
        let names: Vec<&str> = maps.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["mixed", "upper"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_of_missing_directory_is_empty() {
        let dir = std::env::temp_dir().join("bbc-map-picker-test-does-not-exist");
        assert!(scan_map_directory(&dir).is_empty());
    }

    #[test]
    fn display_name_strips_directory_and_extension() {
        assert_eq!(
            map_display_name(Path::new(r"C:\maps\packages\base\two_towers.ogz")),
            Some("two_towers".to_owned()),
        );
        assert_eq!(map_display_name(Path::new("cave.OGZ")), Some("cave".to_owned()));
    }

    #[test]
    fn current_map_is_matched_by_stem_case_insensitively() {
        let entry = MapEntry {
            name: "Thor2009".to_owned(),
            path: PathBuf::from(r"packages\base\Thor2009.ogz"),
        };
        assert!(is_current_map(&entry, Some(r"C:\somewhere\thor2009.ogz")));
        assert!(!is_current_map(&entry, Some(r"C:\somewhere\cave.ogz")));
        assert!(!is_current_map(&entry, None));
    }

    #[test]
    fn sort_is_case_insensitive_and_deterministic() {
        let mut maps = vec![
            MapEntry { name: "beta".into(), path: "beta.ogz".into() },
            MapEntry { name: "Alpha".into(), path: "Alpha.ogz".into() },
            MapEntry { name: "alpha".into(), path: "alpha.ogz".into() },
        ];
        sort_map_entries(&mut maps);
        let names: Vec<&str> = maps.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["Alpha", "alpha", "beta"]);
    }
}
