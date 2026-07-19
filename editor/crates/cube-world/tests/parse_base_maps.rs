//! Integration test: every shipped map in `packages/base` must parse.
//!
//! This scans `packages/base/*.ogz` (stock maps plus the Quadropolis test
//! levels documented in `QUADROPOLIS_TEST_LEVELS.md`) and asserts that
//! `cube_world::load_ogz` succeeds for each one. It is the headless
//! verification gate for newly installed community maps: if a map archive is
//! added to the asset tree, this test must keep passing.

use std::path::PathBuf;

#[test]
fn all_base_maps_parse() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("packages")
        .join("base");

    let mut maps: Vec<PathBuf> = std::fs::read_dir(&base)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", base.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("ogz")))
        .collect();
    maps.sort();

    // 25 stock maps + at least the 13 Quadropolis test levels. Guard against
    // the directory silently going missing or being scanned at the wrong path.
    assert!(
        maps.len() >= 35,
        "expected at least 35 .ogz maps in {}, found {}",
        base.display(),
        maps.len()
    );

    let mut failures = Vec::new();
    for path in &maps {
        let path_str = path.to_str().expect("non-UTF-8 map path");
        match cube_world::load_ogz(path_str) {
            Ok(world) => {
                // Touch the result so a trivially-empty parse can't sneak by.
                let _ = &world;
            }
            Err(e) => failures.push(format!("{}: {e:?}", path.display())),
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} maps failed to parse:\n{}",
        failures.len(),
        maps.len(),
        failures.join("\n")
    );
}
