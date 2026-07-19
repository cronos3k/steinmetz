//! Cube Bauhaus — BananaBread / Cube2 octree geometry viewer + editor.
//!
//! Controls (fly mode):
//!   WASD=move, Q/E or Space/Ctrl=up/down, Shift=sprint
//!   Mouse=look (click to grab, Esc to release), Right Alt=UI mode
//!   Scroll=speed, F=wireframe, Esc=exit edit / release mouse / quit
//!
//! Editor mode (press Shift+E to toggle; plain E stays fly-up, as in CUB):
//!   LMB=select, Space=cancel, Delete=delete cubes
//!   Scroll=fill/empty, F+Scroll=push/pull face, .+Scroll=push corner
//!   G+Scroll=grid, 1=tex slot, 2=tex rotate, 3=tex scale, 4=tex offset, 5=material, R+Scroll=rotate
//!   X=flip, C=copy, V=paste, Z/U=undo, I=redo

mod input;
mod editor;
mod map_picker;
mod screenshot;
mod detail_client;
mod props;

use std::{
    fs,
    path::{Path, PathBuf},
    sync::mpsc::{self, Sender},
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use winit::{
    event_loop::{ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::WindowBuilder,
};

use bbc_renderer::{FlyCamera, GpuMesh, Renderer, Vertex};
use cube_world::{
    build_mesh_with_textures,
    build_wireframe,
    load_ogz,
    octree::{Cube, OctreeWorld},
    texture::TextureRegistry,
    Selection,
};

const DETAIL_JOB_DIRECTORY_NAME: &str = "ai-detail-jobs";

/// Application root. For a portable/zip build this is the directory containing
/// the executable when it holds `packages/base`; otherwise (dev `cargo run`) it
/// falls back to the compile-time crate directory. All map, package, and job
/// paths resolve against this so the build runs from anywhere.
pub(crate) fn app_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join("packages/base").is_dir() {
                return dir.to_path_buf();
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Pipeline ids currently published by the local detail service. "default"
/// keeps the service-configured pipeline; the render-conditioned pipelines
/// additionally consume the editor's pre-rendered condition views.
const DETAIL_PIPELINE_IDS: [&str; 3] = ["default", "comfyui_local", "tripo"];

/// Pipeline ids whose jobs accept the editor's rendered condition views.
const RENDER_CONDITIONED_PIPELINE_IDS: [&str; 2] = ["comfyui_local", "tripo"];

/// The cloud pipeline id. Submitting to it requires the editor to opt in to
/// remote egress via the job payload's `routing` field.
const TRIPO_PIPELINE_ID: &str = "tripo";

/// Whether jobs for this pipeline id consume the editor's rendered condition
/// views (uploaded and attached as `condition_images`).
fn pipeline_uses_condition_views(pipeline: &str) -> bool {
    RENDER_CONDITIONED_PIPELINE_IDS.contains(&pipeline)
}

/// Egui-owned state for the selection-aware editor/API bridge.
///
/// This has no provider, model, or checkpoint controls. The detail service
/// owns those choices, while this editor owns only the user's prompt, the
/// selected service-published pipeline id (which for the cloud pipeline
/// implies a remote-egress routing opt-in), and a durable local copy of the
/// selected proxy it submitted.
struct AiDetailUiState {
    show_dialog: bool,
    prompt: String,
    pipeline: String,
    status: String,
    in_flight: bool,
    job_directory: Option<PathBuf>,

    // ── Result preview / accepted props (full loop) ──────────────────────
    /// Show the loaded result preview in the 3D scene (on by default; a
    /// completed job auto-loads its result while this is on).
    show_result: bool,
    /// Set by `DetailUiEvent::Completed`; consumed by the main loop to
    /// auto-load the result preview.
    completed_job: Option<PathBuf>,
    /// UI request: load the result of this job directory as the preview.
    request_load_result: Option<PathBuf>,
    /// UI request: accept the current preview into the map's props sidecar.
    request_accept: bool,
    /// UI request: drop the (un-accepted) preview.
    request_clear_preview: bool,
    /// UI request: remove accepted prop at this index from the current map.
    request_remove_prop: Option<usize>,
    /// Completed job directories offered by "Load result..." (newest first).
    recent_jobs: Vec<(String, PathBuf)>,
    /// Rescan `recent_jobs` once per dialog opening.
    dialog_was_open: bool,
    /// Name of the currently loaded (un-accepted) preview, if any.
    preview_name: Option<String>,
    /// Display names of the accepted props of the current map (main-loop
    /// mirror of the scene state, for the Props list UI).
    accepted_names: Vec<String>,
}

impl Default for AiDetailUiState {
    fn default() -> Self {
        Self {
            show_dialog: false,
            prompt: String::new(),
            pipeline: DETAIL_PIPELINE_IDS[0].to_owned(),
            status: "Ready. Enter Edit mode and select visible geometry to prepare a unit-box proxy."
                .to_owned(),
            in_flight: false,
            job_directory: None,
            show_result: true,
            completed_job: None,
            request_load_result: None,
            request_accept: false,
            request_clear_preview: false,
            request_remove_prop: None,
            recent_jobs: Vec::new(),
            dialog_was_open: false,
            preview_name: None,
            accepted_names: Vec::new(),
        }
    }
}

/// One factual line describing what a pipeline consumes, shown under the
/// pipeline selector.
fn detail_pipeline_hint(pipeline: &str) -> &'static str {
    match pipeline {
        "default" => "Uses your text prompt + selection shape (local TRELLIS)",
        "comfyui_local" => {
            "Shape from selection views only — text prompt is not used (local Hunyuan3D)"
        }
        "tripo" => {
            "Shape from selection views only — text prompt is not used (cloud, ~40 credits, only view images leave this machine)"
        }
        _ => "",
    }
}

/// Neutral display label for a pipeline id: the id itself, with a short
/// functional annotation for the render-conditioned pipelines.
fn detail_pipeline_label(pipeline: &str) -> String {
    if pipeline == TRIPO_PIPELINE_ID {
        format!("{pipeline} (cloud, render-conditioned)")
    } else if pipeline_uses_condition_views(pipeline) {
        format!("{pipeline} (render-conditioned)")
    } else {
        pipeline.to_owned()
    }
}

enum DetailUiEvent {
    Status(String),
    Completed {
        job_directory: PathBuf,
        result_path: PathBuf,
        placement_path: PathBuf,
    },
    Failed(String),
}

impl AiDetailUiState {
    fn apply_event(&mut self, event: DetailUiEvent) {
        match event {
            DetailUiEvent::Status(status) => self.status = status,
            DetailUiEvent::Completed {
                job_directory,
                result_path,
                placement_path,
            } => {
                self.in_flight = false;
                self.job_directory = Some(job_directory.clone());
                self.completed_job = Some(job_directory);
                self.status = format!(
                    "Completed normalized selection detail job. Saved {} (placement {}).",
                    result_path.display(),
                    placement_path.display(),
                );
            }
            DetailUiEvent::Failed(message) => {
                self.in_flight = false;
                self.status = format!("AI Detail failed: {message}");
            }
        }
    }
}

// ── AI-detail scene props (result preview + accepted props) ──────────────────

/// GPU resources of one displayed AI-detail result (preview or accepted).
struct ScenePropGpu {
    mesh: GpuMesh,
    texture: bbc_renderer::PropTexture,
    triangle_count: usize,
    /// World-space bounds of the transformed mesh (diagnostics + debug cam).
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

/// `BBC_PROP_DEBUG=1` enables stderr diagnostics for the AI-detail prop
/// display path (kept cheap and off by default).
fn prop_debug_enabled() -> bool {
    std::env::var("BBC_PROP_DEBUG").is_ok()
}

impl ScenePropGpu {
    /// Destroy the GPU resources.  The caller must have called
    /// `device_wait_idle` first (the standard mesh-replace lifecycle).
    fn destroy(mut self, renderer: &Renderer) {
        self.mesh.destroy(&renderer.device, &renderer.memory);
        self.texture.destroy(&renderer.device, &renderer.memory);
    }
}

/// The blockout carve performed for the current preview: the selection that
/// was emptied plus a snapshot of the region taken immediately before the
/// carve, so "Clear preview" (or replacing the preview with another result)
/// can restore exactly that region — regardless of what has landed on the
/// undo stack since.
struct CarvedBlockout {
    selection: Selection,
    restore: cube_world::UndoBlock,
}

/// Placement + provenance of the currently previewed (un-accepted) result.
struct PreviewMeta {
    display_name: String,
    glb_path: PathBuf,
    world_from_normalized: [f64; 16],
    /// `Some` when previewing this result carved its source blockout out of
    /// the octree (jobs with a recorded selection).  Dropped on Accept (the
    /// carve is kept); restored on Clear preview / preview replacement.
    carved: Option<CarvedBlockout>,
}

/// Read the source-selection record a job wrote into its `local-job.json`
/// at submit time.  `None` for jobs predating the record (or unreadable
/// manifests): those preview without carving.
fn load_job_selection_record(job_directory: &Path) -> Option<props::SelectionRecord> {
    let text = fs::read_to_string(job_directory.join("local-job.json")).ok()?;
    let manifest: serde_json::Value = serde_json::from_str(&text).ok()?;
    serde_json::from_value(manifest.get("selection_cube2_z_up")?.clone()).ok()
}

/// Whether a recorded selection is a sane carve target inside this world:
/// positive power-of-two grid and fully inside the world bounds.  Guards the
/// carve against job records made on a different (e.g. smaller) map — octree
/// lookups clamp out-of-range coordinates, which would silently carve the
/// wrong cubes at the world edge.
fn selection_within_world(world: &cube_world::octree::OctreeWorld, sel: &Selection) -> bool {
    if !sel.is_valid() || sel.grid.count_ones() != 1 {
        return false;
    }
    let ws = world.world_size();
    (0..3).all(|axis| {
        let origin = sel.origin[axis];
        let extent = sel.size[axis].checked_mul(sel.grid);
        origin >= 0 && extent.and_then(|e| origin.checked_add(e)).is_some_and(|end| end <= ws)
    })
}

/// Whether any cube in the selection region still holds geometry (non-empty
/// leaf or a subdivided subtree).  Read-only.
fn selection_has_solid_cubes(edit_world: &cube_world::EditWorld, sel: &Selection) -> bool {
    edit_world
        .blockcopy(sel)
        .cubes
        .iter()
        .any(|cube| !cube.is_empty() || cube.children.is_some())
}

/// Load a result GLB, transform it into world space CPU-side with the
/// column-major `world_from_normalized` placement matrix, and upload it
/// (mesh + its baked texture, or a neutral white fallback).
fn load_prop_gpu(
    renderer: &Renderer,
    glb_path: &Path,
    world_from_normalized: &[f64; 16],
) -> Result<ScenePropGpu, String> {
    let bytes = fs::read(glb_path)
        .map_err(|error| format!("could not read {}: {error}", glb_path.display()))?;
    let mut loaded = cube_world::load_glb_mesh(&bytes)
        .map_err(|error| format!("{}: {error}", glb_path.display()))?;
    cube_world::transform_mesh_to_world(&mut loaded.vertices, world_from_normalized);

    let mut aabb_min = [f32::MAX; 3];
    let mut aabb_max = [f32::MIN; 3];
    for vertex in &loaded.vertices {
        for axis in 0..3 {
            aabb_min[axis] = aabb_min[axis].min(vertex.position[axis]);
            aabb_max[axis] = aabb_max[axis].max(vertex.position[axis]);
        }
    }

    let gpu_verts: &[Vertex] = bytemuck::cast_slice(&loaded.vertices);
    let mesh = renderer.upload_mesh(gpu_verts, &loaded.indices);
    let texture = match &loaded.texture {
        Some(texture) => renderer.create_prop_texture(texture.width, texture.height, &texture.rgba),
        // Untextured results: 1x1 white so the shader's vertex-color
        // modulation yields neutral flat shading.
        None => renderer.create_prop_texture(1, 1, &[230, 230, 230, 255]),
    };
    if prop_debug_enabled() {
        eprintln!(
            "[prop-debug] loaded {}: {} vertices, {} triangles, textured={}, world AABB {:?} .. {:?}",
            glb_path.display(),
            loaded.vertices.len(),
            loaded.triangle_count(),
            loaded.texture.is_some(),
            aabb_min,
            aabb_max,
        );
    }
    Ok(ScenePropGpu {
        mesh,
        texture,
        triangle_count: loaded.triangle_count(),
        aabb_min,
        aabb_max,
    })
}

/// Load a completed job directory's result as the scene preview.
fn load_preview_from_job(
    renderer: &Renderer,
    job_directory: &Path,
) -> Result<(PreviewMeta, ScenePropGpu), String> {
    let placement_path = job_directory.join("result-placement.json");
    let placement_text = fs::read_to_string(&placement_path)
        .map_err(|error| format!("could not read {}: {error}", placement_path.display()))?;
    let placement: detail_client::PlacementManifest = serde_json::from_str(&placement_text)
        .map_err(|error| format!("{} is not a valid placement manifest: {error}", placement_path.display()))?;

    let glb_path = job_directory.join("detailed-selection.glb");
    let gpu = load_prop_gpu(renderer, &glb_path, &placement.world_from_normalized)?;
    let display_name = job_directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("result")
        .to_owned();
    Ok((
        PreviewMeta {
            display_name,
            glb_path,
            world_from_normalized: placement.world_from_normalized,
            carved: None,
        },
        gpu,
    ))
}

/// List completed job directories under `ai-detail-jobs` (both the result GLB
/// and the placement manifest present), newest first, capped for the menu.
fn scan_recent_result_jobs() -> Vec<(String, PathBuf)> {
    let root = app_root().join(DETAIL_JOB_DIRECTORY_NAME);
    let Ok(entries) = fs::read_dir(&root) else {
        return Vec::new();
    };

    let mut jobs: Vec<(std::time::SystemTime, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
            continue;
        };
        if !name.starts_with("selection-") || !path.is_dir() {
            continue;
        }
        let result = path.join("detailed-selection.glb");
        if !result.is_file() || !path.join("result-placement.json").is_file() {
            continue;
        }
        let modified = fs::metadata(&result)
            .and_then(|meta| meta.modified())
            .unwrap_or(UNIX_EPOCH);
        jobs.push((modified, name, path));
    }
    jobs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    jobs.truncate(15);
    jobs.into_iter().map(|(_, name, path)| (name, path)).collect()
}

/// Destroy the preview and all accepted prop GPU resources (waits for the
/// device to go idle first, matching the world-mesh rebuild lifecycle).
fn clear_scene_props(
    renderer: &Renderer,
    preview: &mut Option<(PreviewMeta, ScenePropGpu)>,
    accepted: &mut Vec<(props::PropEntry, ScenePropGpu)>,
) {
    if preview.is_none() && accepted.is_empty() {
        return;
    }
    unsafe { renderer.device.device_wait_idle().unwrap() };
    if let Some((_, gpu)) = preview.take() {
        gpu.destroy(renderer);
    }
    for (_, gpu) in accepted.drain(..) {
        gpu.destroy(renderer);
    }
}

/// Reload the scene props for the editor's current map: clears the preview
/// and any displayed props, then loads the new map's accepted-props sidecar.
/// Missing sidecar = no props; a corrupt sidecar or missing GLB warns in the
/// status line without crashing.
fn reload_props_for_current_map(
    renderer: &Renderer,
    editor: &editor::EditorState,
    preview: &mut Option<(PreviewMeta, ScenePropGpu)>,
    accepted: &mut Vec<(props::PropEntry, ScenePropGpu)>,
    detail_ui: &mut AiDetailUiState,
) {
    clear_scene_props(renderer, preview, accepted);
    detail_ui.preview_name = None;
    detail_ui.accepted_names.clear();

    let Some(map_path) = editor.current_map_path.as_deref() else {
        return;
    };
    let map_path = Path::new(map_path);
    let entries = match props::load_props_for_map(map_path) {
        Ok(entries) => entries,
        Err(error) => {
            eprintln!("Props sidecar warning: {error}");
            detail_ui.status = format!("Props sidecar warning: {error}");
            return;
        }
    };

    let mut failures = 0usize;
    let mut unsaved_blockouts: Vec<String> = Vec::new();
    for entry in entries {
        let glb_path = entry.resolve_glb_path(map_path);
        // Non-destructive overlap check: if the prop records the blockout it
        // replaced AND the octree still has solid cubes exactly there, the
        // map geometry was not saved after accepting.  We only warn — prop
        // loading never carves the world.
        if let Some(record) = &entry.carved_selection {
            let selection = record.to_selection();
            if selection_within_world(&editor.edit_world.world, &selection)
                && selection_has_solid_cubes(&editor.edit_world, &selection)
            {
                eprintln!(
                    "Prop '{}' overlaps unsaved blockout at origin {:?}, size {:?}, grid {} — select it and press Del, then Ctrl+S.",
                    entry.display_name, record.origin, record.size, record.grid,
                );
                unsaved_blockouts.push(entry.display_name.clone());
            }
        }
        match load_prop_gpu(renderer, &glb_path, &entry.world_from_normalized) {
            Ok(gpu) => {
                detail_ui.accepted_names.push(entry.display_name.clone());
                accepted.push((entry, gpu));
            }
            Err(error) => {
                failures += 1;
                eprintln!("Could not load accepted prop '{}': {error}", entry.display_name);
            }
        }
    }
    if !accepted.is_empty() || failures > 0 {
        detail_ui.status = format!(
            "Loaded {} accepted prop(s) for {}{}{}.",
            accepted.len(),
            map_path.file_name().and_then(|n| n.to_str()).unwrap_or("map"),
            if failures > 0 {
                format!(" ({failures} failed to load; see console)")
            } else {
                String::new()
            },
            match unsaved_blockouts.first() {
                Some(name) if unsaved_blockouts.len() == 1 => format!(
                    " — prop '{name}' overlaps unsaved blockout: delete it manually (Del) and save"
                ),
                Some(_) => format!(
                    " — {} props overlap unsaved blockouts: delete them manually (Del) and save",
                    unsaved_blockouts.len(),
                ),
                None => String::new(),
            },
        );
    }
}

fn unix_seconds_now() -> String {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs().to_string())
        .unwrap_or_else(|_| "0".to_owned())
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("bbc=info".parse().unwrap())
                .add_directive("bbc_renderer=info".parse().unwrap())
                .add_directive("cube_world=info".parse().unwrap()),
        )
        .init();

    let map_path = std::env::args().nth(1).or_else(|| {
        // Default map: two_towers by cronos (Gregor Koch)
        let default = app_root().join("packages/base/two_towers.ogz");
        if default.exists() {
            Some(default.display().to_string())
        } else {
            None
        }
    });

    // ── Window ────────────────────────────────────────────────────────────────
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let window = WindowBuilder::new()
        .with_title("Cube Bauhaus")
        .with_inner_size(winit::dpi::LogicalSize::new(1600u32, 900u32))
        .build(&event_loop)
        .unwrap();

    // ── Renderer ──────────────────────────────────────────────────────────────
    let mut renderer = Renderer::new(&window);

    // ── World + Editor ────────────────────────────────────────────────────────
    let world = match &map_path {
        Some(path) => {
            println!("Loading OGZ: {path}");
            match load_ogz(path) {
                Ok(w) => {
                    println!(
                        "Loaded: world_scale={} ({} units), {} entities, ogz_version={}",
                        w.world_scale, w.world_size(), w.entities.len(), w.ogz_version,
                    );
                    w
                }
                Err(e) => {
                    eprintln!("Failed to load OGZ: {e} — falling back to test world");
                    make_test_world()
                }
            }
        }
        None => {
            println!("No map found — generating test world.  Pass a .ogz path to load one.");
            make_test_world()
        }
    };

    let mut editor = editor::EditorState::new(world);

    // ── Load map textures ────────────────────────────────────────────────────
    if let Some(ref path) = map_path {
        editor.current_map_path = Some(path.clone());
        load_map_textures(path, &mut editor, &mut renderer);
    }

    // ── Build initial meshes ──────────────────────────────────────────────────
    let (verts, idxs) = build_mesh_with_textures(&editor.edit_world.world, Some(&editor.tex_registry));
    println!("Mesh: {} vertices, {} triangles", verts.len(), idxs.len() / 3);
    let gpu_verts: &[Vertex] = bytemuck::cast_slice(&verts);
    let mut solid_mesh = renderer.upload_mesh(gpu_verts, &idxs);

    let (wverts, widxs) = build_wireframe(&editor.edit_world.world);
    let gpu_wverts: &[Vertex] = bytemuck::cast_slice(&wverts);
    let mut wire_mesh = renderer.upload_mesh(gpu_wverts, &widxs);

    // Editor overlay mesh (rebuilt each frame when in edit mode)
    let mut overlay_mesh: Option<GpuMesh> = None;
    let mut crosshair_mesh: Option<GpuMesh> = None;

    // Frame-delayed deletion queue: with 2 frames in flight, we must keep
    // meshes alive for at least 2 frames before destroying them.
    let mut delete_queue: [Vec<GpuMesh>; 3] = [vec![], vec![], vec![]];
    let mut delete_frame: usize = 0;

    // ── Camera ────────────────────────────────────────────────────────────────
    let ws = editor.edit_world.world.world_size() as f32;
    // Try to spawn at a playerstart entity (etype 1 in Cube2), else center of map
    let spawn_pos = editor.edit_world.world.entities.iter()
        .find(|e| e.etype == 1)  // ET_PLAYERSTART
        .map(|e| glam::Vec3::new(e.pos[0], e.pos[1], e.pos[2]))
        .unwrap_or(glam::Vec3::new(ws * 0.5, ws * 0.5, ws * 0.5));
    let mut camera = FlyCamera {
        pos:   spawn_pos,
        yaw:   0.0,
        pitch: 0.0,
        speed: (ws * 0.25).max(80.0).min(4096.0),
        ..FlyCamera::default()
    };

    // ── egui integration ──────────────────────────────────────────────────────
    let egui_ctx = egui::Context::default();
    egui_ctx.set_visuals(egui::Visuals::dark());
    let mut egui_winit_state = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        &window,
        Some(window.scale_factor() as f32),
        None, // max texture size
    );
    let mut egui_renderer = bbc_renderer::EguiRenderer::new(
        &renderer.device,
        renderer.swapchain.format.format,
    );
    let mut ui_mode = false; // false = camera mode, true = menu/UI mode

    // ── FPS counter ──────────────────────────────────────────────────────────
    let mut frame_count = 0u32;
    let mut fps_timer = std::time::Instant::now();
    let mut current_fps = 0.0f32;

    // ── Mesh stats ───────────────────────────────────────────────────────────
    let mut vert_count = verts.len();
    let mut tri_count = idxs.len() / 3;

    // Window title
    let map_stem = map_path.as_deref()
        .and_then(|p| std::path::Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("test-world");
    window.set_title(&window_title(map_stem));
    println!("Controls: H=edit mode (or Shift+E) | WASD move, E/Space up, Q down | mouse look (click grab, Esc release) | RAlt=UI mode | Scroll=speed | Shift=sprint | F=wireframe | Esc=exit edit/release mouse/quit");
    println!("Editor:   LMB=select face | RMB=select vertices | Scroll=fill/push | F+Scroll=edge push | G+Scroll=grid | Space=cancel | Del=delete | X=flip | R+Scroll=rotate | C=copy V=paste | Z=undo I=redo");
    println!("Texture:  1+Scroll=slot | 2+Scroll=rotate | 3+Scroll=scale | 4+Scroll=offset (Shift=2nd axis) | 5+Scroll=material");
    println!("Entity:   P=place/move playerstart | N=select nearest entity | Shift+P=delete entity");
    println!("File:     Ctrl+S=save | Ctrl+O=open | Ctrl+N=new map | Ctrl+E=export GLB | Ctrl+Shift+E=export FBX");

    // ── Input + state ─────────────────────────────────────────────────────────
    let sz = window.inner_size();
    let mut inp  = input::InputState::new(sz.width, sz.height);
    let mut show_wire       = false;
    let mut mouse_captured  = false;
    let mut resize_pending: Option<(u32, u32)> = None;
    let mut last_frame      = Instant::now();
    let mut screenshot_requested = false;
    let mut screenshot_counter = 0u32;
    // Worker threads report short progress updates here. The winit/egui thread
    // only drains the receiver during a frame; it never waits on network I/O.
    let (detail_status_tx, detail_status_rx) = mpsc::channel::<DetailUiEvent>();
    let mut detail_ui = AiDetailUiState::default();
    let mut map_picker_ui = map_picker::MapPickerState::default();

    // ── AI-detail scene props ────────────────────────────────────────────────
    // The un-accepted result preview and the current map's accepted props.
    let mut preview_prop: Option<(PreviewMeta, ScenePropGpu)> = None;
    let mut accepted_props: Vec<(props::PropEntry, ScenePropGpu)> = Vec::new();
    reload_props_for_current_map(
        &renderer, &editor, &mut preview_prop, &mut accepted_props, &mut detail_ui,
    );

    // BBC_PROP_DEBUG harness: auto-load a job's result preview at startup
    // (BBC_PROP_DEBUG_JOB=<job dir>), aim the camera at its AABB, take a
    // screenshot, and exit — a hands-off repro of the preview display path.
    let prop_debug = prop_debug_enabled();
    let mut prop_debug_frames: u32 = 0;
    let mut prop_debug_reported = false;
    if let Ok(job) = std::env::var("BBC_PROP_DEBUG_JOB") {
        detail_ui.request_load_result = Some(PathBuf::from(job));
        detail_ui.show_result = true;
    }
    let prop_debug_auto = std::env::var("BBC_PROP_DEBUG_JOB").is_ok();

    // Grab the mouse immediately on start
    mouse_captured = true;
    camera.mouse_look = true;
    window.set_cursor_visible(false);
    let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Confined);
    let _ = window.set_cursor_position(winit::dpi::LogicalPosition::new(
        sz.width as f64 / 2.0, sz.height as f64 / 2.0,
    ));

    // ── Event loop ────────────────────────────────────────────────────────────
    event_loop.run(move |event, elwt| {
        use winit::event::*;

        match event {
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => {
                unsafe { renderer.device.device_wait_idle().unwrap() };
                for slot in delete_queue.iter_mut() {
                    for mut m in slot.drain(..) {
                        m.destroy(&renderer.device, &renderer.memory);
                    }
                }
                if let Some(mut m) = overlay_mesh.take() {
                    m.destroy(&renderer.device, &renderer.memory);
                }
                if let Some(mut m) = crosshair_mesh.take() {
                    m.destroy(&renderer.device, &renderer.memory);
                }
                if let Some((_, gpu)) = preview_prop.take() {
                    gpu.destroy(&renderer);
                }
                for (_, gpu) in accepted_props.drain(..) {
                    gpu.destroy(&renderer);
                }
                solid_mesh.destroy(&renderer.device, &renderer.memory);
                wire_mesh.destroy(&renderer.device, &renderer.memory);
                std::process::exit(0);
            }

            // ── Route ALL window events to egui first ─────────────────────────
            Event::WindowEvent { ref event, .. }
                if !matches!(event, WindowEvent::RedrawRequested
                    | WindowEvent::CloseRequested
                    | WindowEvent::Resized(_)
                    | WindowEvent::Focused(_))
            => {
                // Toggle ui_mode on Right Alt press
                if let WindowEvent::KeyboardInput { event: ref key_event, .. } = event {
                    if let PhysicalKey::Code(KeyCode::AltRight) = key_event.physical_key {
                        if key_event.state == winit::event::ElementState::Pressed
                            && !key_event.repeat
                        {
                            ui_mode = !ui_mode;
                            if ui_mode {
                                // Enter UI mode — release mouse. Drop any look
                                // delta accumulated this frame so it cannot be
                                // applied after re-capture, and re-center the
                                // cursor so it reappears in a predictable spot.
                                mouse_captured = false;
                                camera.mouse_look = false;
                                inp.clear_look_deltas();
                                window.set_cursor_visible(true);
                                let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
                                let sz = window.inner_size();
                                let _ = window.set_cursor_position(winit::dpi::LogicalPosition::new(
                                    sz.width as f64 / 2.0, sz.height as f64 / 2.0,
                                ));
                            } else {
                                // Leave UI mode — re-capture mouse without a jump:
                                // discard any stale accumulated look delta.
                                mouse_captured = true;
                                camera.mouse_look = true;
                                inp.clear_look_deltas();
                                window.set_cursor_visible(false);
                                let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Confined);
                                let sz = window.inner_size();
                                let _ = window.set_cursor_position(winit::dpi::LogicalPosition::new(
                                    sz.width as f64 / 2.0, sz.height as f64 / 2.0,
                                ));
                            }
                        }
                    }
                }

                // Pass event to egui FIRST (CUB's egui-first routing).
                let egui_response = egui_winit_state.on_window_event(&window, event);

                // Routing discipline (ported from CUB main.rs ~1049-1119):
                //  - Keyboard: presses reach the editor only when egui did NOT
                //    consume them and UI mode is off; releases ALWAYS reach the
                //    editor so keys/modifiers can never get stuck held after
                //    focus moves into the UI mid-press.
                //  - Mouse: respects egui consumption, EXCEPT in edit mode
                //    while the mouse is captured — the cursor is hidden and
                //    centered, so egui must never steal LMB/RMB/scroll from
                //    the editor (CUB's edit-mode mouse override).
                let editor_owns_mouse = editor.edit_mode && mouse_captured && !ui_mode;
                match event {
                    WindowEvent::KeyboardInput { event: key_event, .. } => {
                        if let PhysicalKey::Code(code) = key_event.physical_key {
                            let ui_swallowed = egui_response.consumed || ui_mode;
                            inp.handle_key_gated(code, key_event.state, ui_swallowed);
                        }
                    }
                    WindowEvent::MouseInput { button, state, .. } => {
                        if editor_owns_mouse || (!egui_response.consumed && !ui_mode) {
                            inp.handle_mouse_button(*button, *state);
                        }
                    }
                    WindowEvent::CursorMoved { position, .. } => {
                        // Absolute cursor position only — NEVER a source of
                        // camera-look deltas. Look comes exclusively from
                        // DeviceEvent::MouseMotion (raw relative input), so
                        // synthetic warps, coalesced WM_MOUSEMOVE, and
                        // absolute-position injectors (tablet drivers)
                        // cannot become view jumps.
                        if editor_owns_mouse || (!egui_response.consumed && !ui_mode) {
                            inp.handle_cursor_moved(position.x, position.y);
                        }
                    }
                    WindowEvent::MouseWheel { delta, .. } => {
                        if editor_owns_mouse || (!egui_response.consumed && !ui_mode) {
                            let scroll = match delta {
                                MouseScrollDelta::LineDelta(_, y) => *y,
                                MouseScrollDelta::PixelDelta(p)   => p.y as f32 * 0.1,
                            };
                            inp.handle_scroll(scroll);
                        }
                    }
                    _ => {}
                }
            }

            // ── Camera look: raw relative mouse deltas only ───────────────────
            // Raw input (WM_INPUT) is independent of the OS cursor: it is never
            // affected by set_cursor_position warps, egui event consumption, or
            // absolute-position pointer injection. Implausibly large single
            // events are dropped (signature of absolute-input injection).
            Event::DeviceEvent {
                event: DeviceEvent::MouseMotion { delta: (dx, dy) }, ..
            } => {
                if mouse_captured && !ui_mode {
                    if let Some((dx, dy)) = input::filter_look_delta(dx, dy) {
                        inp.handle_raw_mouse_motion(dx, dy);
                    }
                }
            }

            Event::WindowEvent {
                event: WindowEvent::Resized(sz), ..
            } => {
                if sz.width > 0 && sz.height > 0 {
                    resize_pending = Some((sz.width, sz.height));
                }
            }

            // ── Focus lost → release mouse capture ───────────────────────────
            Event::WindowEvent {
                event: WindowEvent::Focused(false), ..
            } => {
                if mouse_captured {
                    mouse_captured = false;
                    camera.mouse_look = false;
                    inp.clear_look_deltas();
                    window.set_cursor_visible(true);
                    let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
                }
            }

            // ── Main frame ────────────────────────────────────────────────────
            Event::WindowEvent {
                event: WindowEvent::RedrawRequested, ..
            } => {
                if let Some((w, h)) = resize_pending.take() {
                    renderer.resize(w, h);
                }

                let now = Instant::now();
                let dt  = (now - last_frame).as_secs_f32().min(0.1);
                last_frame = now;

                // Detail workers own file export and local HTTP I/O. This
                // event-loop thread only consumes already-available updates.
                while let Ok(event) = detail_status_rx.try_recv() {
                    detail_ui.apply_event(event);
                }

                // ── FPS counter ───────────────────────────────────────────────
                frame_count += 1;
                let elapsed = fps_timer.elapsed().as_secs_f32();
                if elapsed >= 0.5 {
                    current_fps = frame_count as f32 / elapsed;
                    frame_count = 0;
                    fps_timer = std::time::Instant::now();
                }

                // ── Process global input ──────────────────────────────────────
                //
                // ── KEY LAYOUT (one key = one action per mode; CUB scheme) ──
                // Global (any mode, gated while typing in a UI text field):
                //   F         toggle wireframe (outside edit mode only)
                //   F12       screenshot
                //   Esc       mode-aware: exit edit mode → release mouse → quit
                //   Right Alt toggle UI mode (release/capture mouse) — handled
                //             at event intake, before egui
                //   Ctrl+N/O/S            new / open / save map
                //   Ctrl+E / Ctrl+Shift+E export GLB / FBX
                //   Ctrl+P                package map
                // Fly (movement is held-key; everything else edge-triggered):
                //   W/A/S/D   move          E/Space  up        Q/Ctrl  down
                //   Shift     sprint        Scroll   speed (outside edit mode)
                //   LMB/RMB   re-grab mouse when released (not over UI)
                // Edit mode (Shift+E toggles; keys active only in edit mode):
                //   LMB/RMB   select face / corners      Space  cancel selection
                //   Scroll    fill/empty                 F+Scroll  push/pull face
                //   .+Scroll  push corner                G+Scroll  grid size
                //   R+Scroll  rotate     1..5+Scroll  tex slot/rot/scale/offset/mat
                //   X flip    Del delete    C copy    V paste    Z/U undo   I redo
                //   P place/move playerstart   Shift+P delete entity   N nearest
                // AI Detail dialog & map picker: mouse/UI only, no hotkeys.
                //
                // Gating discipline (from CUB): while egui wants keyboard input
                // (typing), NO editor/game action fires; egui-consumed events
                // never reach the editor; key releases always do (anti-stick).

                // Typing gate: egui has keyboard focus (e.g. AI Detail prompt).
                let typing = egui_ctx.wants_keyboard_input();

                // Toggle wireframe (F is the face-edit modifier in edit mode)
                if inp.just_pressed(KeyCode::KeyF) && !editor.edit_mode && !typing {
                    show_wire = !show_wire;
                    renderer.wireframe = show_wire;
                }

                // F12: request screenshot
                if inp.just_pressed(KeyCode::F12) && !typing {
                    screenshot_requested = true;
                }

                // Escape — mode-aware, CUB style:
                //   in edit mode        → leave edit mode
                //   mouse captured      → release the mouse (as documented)
                //   otherwise           → clean up ALL GPU resources and quit
                if inp.just_pressed(KeyCode::Escape) && !typing && editor.edit_mode {
                    editor.set_edit_mode(false);
                } else if inp.just_pressed(KeyCode::Escape) && !typing && mouse_captured {
                    mouse_captured = false;
                    camera.mouse_look = false;
                    inp.clear_look_deltas();
                    window.set_cursor_visible(true);
                    let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
                } else if inp.just_pressed(KeyCode::Escape) && !typing {
                    unsafe { renderer.device.device_wait_idle().unwrap() };
                    // Flush all pending GPU mesh deletions
                    for slot in delete_queue.iter_mut() {
                        for mut m in slot.drain(..) {
                            m.destroy(&renderer.device, &renderer.memory);
                        }
                    }
                    if let Some(mut m) = overlay_mesh.take() {
                        m.destroy(&renderer.device, &renderer.memory);
                    }
                    if let Some(mut m) = crosshair_mesh.take() {
                        m.destroy(&renderer.device, &renderer.memory);
                    }
                    if let Some((_, gpu)) = preview_prop.take() {
                        gpu.destroy(&renderer);
                    }
                    for (_, gpu) in accepted_props.drain(..) {
                        gpu.destroy(&renderer);
                    }
                    // Destroy main world meshes
                    solid_mesh.destroy(&renderer.device, &renderer.memory);
                    wire_mesh.destroy(&renderer.device, &renderer.memory);
                    // Force exit to avoid gpu-allocator Drop panic on leaked internal state
                    std::process::exit(0);
                }

                // Left or right click to re-grab — but never steal a click that
                // egui wants (e.g. clicking into the AI Detail dialog).
                if (inp.lmb_just_pressed || inp.rmb_just_pressed)
                    && !mouse_captured
                    && !ui_mode
                    && !egui_ctx.wants_pointer_input()
                {
                    mouse_captured = true;
                    camera.mouse_look = true;
                    inp.clear_look_deltas();
                    window.set_cursor_visible(false);
                    let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Confined);
                    let sz = window.inner_size();
                    let _ = window.set_cursor_position(winit::dpi::LogicalPosition::new(
                        sz.width as f64 / 2.0, sz.height as f64 / 2.0,
                    ));
                }

                // Mouse look
                if mouse_captured {
                    let dx = inp.raw_mouse_dx as f32;
                    let dy = inp.raw_mouse_dy as f32;
                    if dx != 0.0 || dy != 0.0 {
                        camera.apply_mouse(dx, dy);
                    }
                }

                // Speed scroll (only when not in edit mode — edit mode uses scroll for editing)
                if !editor.edit_mode && !typing && inp.scroll_y != 0.0 {
                    camera.speed = (camera.speed * (1.0 + inp.scroll_y * 0.15)).clamp(5.0, 16384.0);
                }

                // WASD movement — with Shift=sprint (never while typing)
                if !typing {
                    let dir = inp.wasd_dir();
                    if dir[0] != 0.0 || dir[1] != 0.0 || dir[2] != 0.0 {
                        let sprint = inp.shift;
                        camera.update_from_wasd(dir, dt, sprint);
                    }
                }

                // ── Editor update ─────────────────────────────────────────────
                let mut mesh_needs_rebuild = editor.update(&inp, &camera, typing);

                // ── File operations ──────────────────────────────────────────
                if editor.request_save {
                    editor.request_save = false;
                    handle_save(&editor);
                }
                if editor.request_load {
                    editor.request_load = false;
                    if let Some(rebuild) = handle_load(&mut editor, &mut renderer) {
                        mesh_needs_rebuild = rebuild;
                        update_window_title_for_map(&window, &editor);
                        reload_props_for_current_map(
                            &renderer, &editor,
                            &mut preview_prop, &mut accepted_props, &mut detail_ui,
                        );
                    }
                }
                // Map picker: switch to the map chosen from the "Map" menu.
                // Load into a temporary world first — on failure the current
                // world, textures, and camera stay untouched.
                if let Some(path) = map_picker_ui.pending.take() {
                    if detail_ui.in_flight {
                        // The picker UI is disabled in flight; this is a
                        // belt-and-braces guard against a stale request.
                        map_picker_ui.last_error =
                            Some("Cannot switch maps while an AI Detail job is running.".to_owned());
                    } else {
                        match load_map_from_path(&path, &mut editor, &mut renderer) {
                            Ok(()) => {
                                map_picker_ui.last_error = None;
                                mesh_needs_rebuild = true;
                                reset_camera_for_world(&mut camera, &editor.edit_world.world);
                                update_window_title_for_map(&window, &editor);
                                reload_props_for_current_map(
                                    &renderer, &editor,
                                    &mut preview_prop, &mut accepted_props, &mut detail_ui,
                                );
                            }
                            Err(e) => {
                                eprintln!("Map switch failed: {e}");
                                map_picker_ui.last_error = Some(e);
                            }
                        }
                    }
                }
                if editor.request_newmap {
                    editor.request_newmap = false;
                    handle_newmap(&mut editor);
                    mesh_needs_rebuild = true;
                    // New map: no sidecar, so this clears preview + props.
                    reload_props_for_current_map(
                        &renderer, &editor,
                        &mut preview_prop, &mut accepted_props, &mut detail_ui,
                    );
                }
                if editor.request_export_glb {
                    editor.request_export_glb = false;
                    handle_export_glb(&editor);
                }
                if editor.request_export_fbx {
                    editor.request_export_fbx = false;
                    handle_export_fbx(&editor);
                }
                if editor.request_package_map {
                    editor.request_package_map = false;
                    handle_package_map(&editor);
                }

                // ── AI-detail preview / accept requests ──────────────────────
                // A freshly completed job auto-loads its result while the
                // "Show result" toggle is on.
                if let Some(job_directory) = detail_ui.completed_job.take() {
                    if detail_ui.show_result {
                        detail_ui.request_load_result = Some(job_directory);
                    }
                }
                if let Some(job_directory) = detail_ui.request_load_result.take() {
                    match load_preview_from_job(&renderer, &job_directory) {
                        Ok((mut meta, gpu)) => {
                            if let Some((old_meta, old)) = preview_prop.take() {
                                unsafe { renderer.device.device_wait_idle().unwrap() };
                                old.destroy(&renderer);
                                // Loading a different result over a carving
                                // preview: put the old blockout back first.
                                if let Some(carved) = old_meta.carved {
                                    editor.edit_world.restore_block(&carved.restore);
                                    mesh_needs_rebuild = true;
                                }
                            }
                            // Carve the source blockout so the result stands
                            // free where the blockout was — same ops as the
                            // Del key (make_undo + delete), so Z restores it.
                            let mut carve_note: &str = "";
                            match load_job_selection_record(&job_directory) {
                                Some(record) => {
                                    let selection = record.to_selection();
                                    if selection_within_world(&editor.edit_world.world, &selection) {
                                        let restore = editor
                                            .edit_world
                                            .make_undo_block(&selection, editor.timestamp);
                                        editor.edit_world.make_undo(&selection, editor.timestamp);
                                        editor.edit_world.delete(&selection);
                                        mesh_needs_rebuild = true;
                                        meta.carved = Some(CarvedBlockout { selection, restore });
                                    } else {
                                        carve_note = " Its recorded selection does not fit this map — blockout not carved.";
                                    }
                                }
                                None => {
                                    carve_note = " No selection recorded — blockout not carved.";
                                }
                            }
                            detail_ui.preview_name = Some(meta.display_name.clone());
                            detail_ui.show_result = true;
                            // Report WHERE the result is relative to the camera:
                            // it appears at its source selection location, which
                            // may be far from (or behind) the current view.
                            let center = glam::Vec3::new(
                                (gpu.aabb_min[0] + gpu.aabb_max[0]) * 0.5,
                                (gpu.aabb_min[1] + gpu.aabb_max[1]) * 0.5,
                                (gpu.aabb_min[2] + gpu.aabb_max[2]) * 0.5,
                            );
                            let distance = (center - camera.pos).length();
                            detail_ui.status = if meta.carved.is_some() {
                                format!(
                                    "Placed {} ({} triangles) at world ({:.0}, {:.0}, {:.0}), {:.0} units from the camera, and carved its blockout (undo restores) — Accept to keep.",
                                    meta.display_name, gpu.triangle_count,
                                    center.x, center.y, center.z, distance,
                                )
                            } else {
                                format!(
                                    "Previewing {} ({} triangles) at its source selection location, world ({:.0}, {:.0}, {:.0}) — {:.0} units from the camera. Accept to keep it.{}",
                                    meta.display_name, gpu.triangle_count,
                                    center.x, center.y, center.z, distance, carve_note,
                                )
                            };
                            preview_prop = Some((meta, gpu));
                        }
                        Err(error) => {
                            detail_ui.status = format!("Could not load result preview: {error}");
                        }
                    }
                }
                if detail_ui.request_clear_preview {
                    detail_ui.request_clear_preview = false;
                    if let Some((meta, gpu)) = preview_prop.take() {
                        unsafe { renderer.device.device_wait_idle().unwrap() };
                        gpu.destroy(&renderer);
                        detail_ui.preview_name = None;
                        // Un-carve: paste the pre-carve snapshot back. This is
                        // a targeted restore, not a stack undo, so it puts the
                        // blockout back even if the user edited elsewhere in
                        // the meantime. (One carve entry stays on the undo
                        // stack; pressing Z on it is a harmless re-restore.)
                        if let Some(carved) = meta.carved {
                            editor.edit_world.restore_block(&carved.restore);
                            mesh_needs_rebuild = true;
                            detail_ui.status = format!(
                                "Cleared the {} preview and restored its blockout.",
                                meta.display_name,
                            );
                        } else {
                            detail_ui.status = format!("Cleared the {} preview.", meta.display_name);
                        }
                    }
                }
                if detail_ui.request_accept {
                    detail_ui.request_accept = false;
                    match (&preview_prop, editor.current_map_path.clone()) {
                        (Some((meta, _)), Some(map_path)) => {
                            let entry = props::PropEntry {
                                display_name: meta.display_name.clone(),
                                glb_path: meta.glb_path.display().to_string(),
                                source_job_id: meta.display_name.clone(),
                                world_from_normalized: meta.world_from_normalized,
                                accepted_at: unix_seconds_now(),
                                // Record which blockout this prop replaced so a
                                // later load can detect an unsaved (still solid)
                                // blockout.  Loading NEVER re-carves.
                                carved_selection: meta
                                    .carved
                                    .as_ref()
                                    .map(|c| props::SelectionRecord::from_selection(&c.selection)),
                            };
                            let carved_kept = entry.carved_selection.is_some();
                            let mut entries: Vec<props::PropEntry> =
                                accepted_props.iter().map(|(e, _)| e.clone()).collect();
                            entries.push(entry.clone());
                            match props::save_props_for_map(Path::new(&map_path), &entries) {
                                Ok(()) => {
                                    // Accept keeps the carve: drop the preview
                                    // (and its restore snapshot) — the emptied
                                    // blockout stays in the octree; Ctrl+S
                                    // persists it with the map.
                                    let (_, gpu) = preview_prop.take().unwrap();
                                    detail_ui.accepted_names.push(entry.display_name.clone());
                                    detail_ui.preview_name = None;
                                    detail_ui.status = format!(
                                        "Accepted {} into {}.{}",
                                        entry.display_name,
                                        props::props_path_for_map(Path::new(&map_path)).display(),
                                        if carved_kept {
                                            " Its blockout stays carved — Ctrl+S to save the map geometry."
                                        } else {
                                            ""
                                        },
                                    );
                                    accepted_props.push((entry, gpu));
                                }
                                Err(error) => {
                                    detail_ui.status =
                                        format!("Could not save the props sidecar: {error}");
                                }
                            }
                        }
                        (None, _) => {
                            detail_ui.status =
                                "Nothing to accept: load a result preview first.".to_owned();
                        }
                        (_, None) => {
                            detail_ui.status =
                                "Cannot accept: open (or save) a map first so the prop has a sidecar to live in."
                                    .to_owned();
                        }
                    }
                }
                // ── BBC_PROP_DEBUG per-frame diagnostics / auto-run ──────────
                if prop_debug {
                    prop_debug_frames = prop_debug_frames.saturating_add(1);
                    if let Some((meta, gpu)) = &preview_prop {
                        if !prop_debug_reported {
                            prop_debug_reported = true;
                            eprintln!(
                                "[prop-debug] preview '{}' active: {} triangles, world AABB {:?} .. {:?}, camera pos {:?}, show_result={}",
                                meta.display_name, gpu.triangle_count,
                                gpu.aabb_min, gpu.aabb_max, camera.pos, detail_ui.show_result,
                            );
                        }
                        if prop_debug_auto {
                            if prop_debug_frames == 10 {
                                // Aim the camera at the prop from outside its AABB.
                                let center = glam::Vec3::new(
                                    (gpu.aabb_min[0] + gpu.aabb_max[0]) * 0.5,
                                    (gpu.aabb_min[1] + gpu.aabb_max[1]) * 0.5,
                                    (gpu.aabb_min[2] + gpu.aabb_max[2]) * 0.5,
                                );
                                let extent = glam::Vec3::new(
                                    gpu.aabb_max[0] - gpu.aabb_min[0],
                                    gpu.aabb_max[1] - gpu.aabb_min[1],
                                    gpu.aabb_max[2] - gpu.aabb_min[2],
                                );
                                let distance = extent.length().max(8.0) * 1.2;
                                camera.pos = center
                                    + glam::Vec3::new(1.0, 0.45, 1.0).normalize() * distance;
                                let dir = (center - camera.pos).normalize();
                                camera.pitch = dir.y.asin();
                                camera.yaw = dir.x.atan2(dir.z);
                                eprintln!(
                                    "[prop-debug] camera aimed: pos {:?}, yaw {:.3}, pitch {:.3}, target {:?}",
                                    camera.pos, camera.yaw, camera.pitch, center,
                                );
                            }
                            if prop_debug_frames == 30 {
                                screenshot_requested = true;
                                eprintln!("[prop-debug] requesting screenshot");
                            }
                            if prop_debug_frames == 60 {
                                eprintln!("[prop-debug] auto-exit");
                                unsafe { renderer.device.device_wait_idle().unwrap() };
                                std::process::exit(0);
                            }
                        }
                    } else if prop_debug_auto && prop_debug_frames == 120 {
                        eprintln!("[prop-debug] preview never loaded; auto-exit");
                        unsafe { renderer.device.device_wait_idle().unwrap() };
                        std::process::exit(0);
                    }
                }

                if let Some(index) = detail_ui.request_remove_prop.take() {
                    if index < accepted_props.len() {
                        unsafe { renderer.device.device_wait_idle().unwrap() };
                        let (entry, gpu) = accepted_props.remove(index);
                        gpu.destroy(&renderer);
                        if index < detail_ui.accepted_names.len() {
                            detail_ui.accepted_names.remove(index);
                        }
                        if let Some(map_path) = editor.current_map_path.as_deref() {
                            let entries: Vec<props::PropEntry> =
                                accepted_props.iter().map(|(e, _)| e.clone()).collect();
                            match props::save_props_for_map(Path::new(map_path), &entries) {
                                Ok(()) => {
                                    detail_ui.status =
                                        format!("Removed prop {}.", entry.display_name);
                                }
                                Err(error) => {
                                    detail_ui.status = format!(
                                        "Removed prop {} from the scene, but could not update the sidecar: {error}",
                                        entry.display_name,
                                    );
                                }
                            }
                        }
                    }
                }

                inp.flush();

                // ── Rebuild world mesh if edited ──────────────────────────────
                if mesh_needs_rebuild {
                    // Wait for all GPU work to finish before destroying in-use meshes
                    unsafe { renderer.device.device_wait_idle().unwrap() };

                    // Destroy old meshes
                    solid_mesh.destroy(&renderer.device, &renderer.memory);
                    wire_mesh.destroy(&renderer.device, &renderer.memory);

                    // Rebuild
                    let (verts, idxs) = build_mesh_with_textures(&editor.edit_world.world, Some(&editor.tex_registry));
                    let gpu_verts: &[Vertex] = bytemuck::cast_slice(&verts);
                    solid_mesh = renderer.upload_mesh(gpu_verts, &idxs);

                    let (wverts, widxs) = build_wireframe(&editor.edit_world.world);
                    let gpu_wverts: &[Vertex] = bytemuck::cast_slice(&wverts);
                    wire_mesh = renderer.upload_mesh(gpu_wverts, &widxs);

                    vert_count = verts.len();
                    tri_count = idxs.len() / 3;
                    println!("Mesh rebuilt: {} verts, {} tris", vert_count, tri_count);
                }

                // ── Flush old GPU meshes (delayed by 3 frames for safety) ──
                {
                    let slot = delete_frame % 3;
                    for mut m in delete_queue[slot].drain(..) {
                        m.destroy(&renderer.device, &renderer.memory);
                    }
                    delete_frame = delete_frame.wrapping_add(1);
                }

                // ── Rebuild editor overlay ────────────────────────────────────
                if let Some(old) = overlay_mesh.take() {
                    delete_queue[delete_frame % 3].push(old);
                }

                if editor.edit_mode {
                    let (ov_verts, ov_idxs) = editor.build_overlay();
                    if !ov_verts.is_empty() {
                        overlay_mesh = Some(renderer.upload_mesh(&ov_verts, &ov_idxs));
                    }
                } else {
                    // Edit mode off: also queue crosshair for deletion
                    if let Some(old_ch) = crosshair_mesh.take() {
                        delete_queue[delete_frame % 3].push(old_ch);
                    }
                }

                // ── Build egui frame ──────────────────────────────────────────
                let egui_input = egui_winit_state.take_egui_input(&window);
                let egui_output = egui_ctx.run(egui_input, |ctx| {
                    build_editor_ui(
                        ctx, &mut editor, &camera, ui_mode, show_wire,
                        vert_count, tri_count, current_fps,
                        &mut detail_ui, &detail_status_tx,
                        &mut map_picker_ui,
                    );
                });
                let egui_primitives = egui_ctx.tessellate(
                    egui_output.shapes,
                    egui_output.pixels_per_point,
                );

                // Handle platform output (cursor changes etc.)
                egui_winit_state.handle_platform_output(&window, egui_output.platform_output);

                // ── Render ────────────────────────────────────────────────────
                let sz = window.inner_size();
                let cam_uniform = camera.build_uniform(sz.width, sz.height);

                let Some((cmd, frame, img_idx)) = renderer.begin_frame() else {
                    resize_pending = Some((sz.width, sz.height));
                    return;
                };

                renderer.upload_camera(frame, &cam_uniform);
                renderer.begin_rendering(cmd, img_idx);

                // Draw solid geometry
                renderer.bind_pipeline(cmd, frame);
                renderer.draw_mesh(cmd, &solid_mesh, &glam::Mat4::IDENTITY);

                // Draw AI-detail props: the current map's accepted props plus
                // the un-accepted result preview (vertices are already in
                // world space; each prop binds its own baked texture).
                for (_, gpu) in &accepted_props {
                    renderer.bind_prop_pipeline(cmd, frame, &gpu.texture);
                    renderer.draw_mesh(cmd, &gpu.mesh, &glam::Mat4::IDENTITY);
                }
                if detail_ui.show_result {
                    if let Some((_, gpu)) = &preview_prop {
                        renderer.bind_prop_pipeline(cmd, frame, &gpu.texture);
                        renderer.draw_mesh(cmd, &gpu.mesh, &glam::Mat4::IDENTITY);
                    }
                }

                // Draw wireframe overlay (map edges)
                if show_wire {
                    renderer.bind_line_pipeline(cmd, frame);
                    renderer.draw_mesh(cmd, &wire_mesh, &glam::Mat4::IDENTITY);
                }

                // Draw editor overlay (cursor, selection, grid)
                if let Some(ref ov) = overlay_mesh {
                    renderer.bind_line_pipeline(cmd, frame);
                    renderer.draw_mesh(cmd, ov, &glam::Mat4::IDENTITY);
                }

                // Draw crosshair in edit mode — rendered as a 3D cross
                // positioned in front of the camera
                if editor.edit_mode {
                    if let Some(old_ch) = crosshair_mesh.take() {
                        delete_queue[delete_frame % 3].push(old_ch);
                    }
                    let cross = build_crosshair_mesh(&camera, sz.width, sz.height);
                    if !cross.0.is_empty() {
                        let ch = renderer.upload_mesh(&cross.0, &cross.1);
                        renderer.bind_line_pipeline(cmd, frame);
                        renderer.draw_mesh(cmd, &ch, &glam::Mat4::IDENTITY);
                        crosshair_mesh = Some(ch);
                    }
                }

                // Handle egui texture updates (font atlas etc.)
                if !egui_output.textures_delta.set.is_empty()
                    || !egui_output.textures_delta.free.is_empty()
                {
                    egui_renderer.update_texture(
                        &renderer.device, &renderer.memory,
                        renderer.commands.pool, renderer.graphics_queue,
                        &egui_output.textures_delta,
                    );
                }

                // Draw egui UI overlay
                let screen_size = [sz.width as f32, sz.height as f32];
                egui_renderer.render(&renderer.device, &renderer.memory, cmd, frame, &egui_primitives, screen_size);

                renderer.end_rendering(cmd, img_idx);
                if !renderer.end_frame(frame, img_idx) {
                    resize_pending = Some((sz.width, sz.height));
                }

                // ── F12 screenshot capture ───────────────────────────────
                if screenshot_requested {
                    screenshot_requested = false;
                    screenshot_counter += 1;

                    let (w, h, mut rgba) = renderer.capture_screenshot(img_idx);

                    // Burn camera info text onto the image
                    let cam_info = format!(
                        "pos=({:.1}, {:.1}, {:.1})  yaw={:.1}  pitch={:.1}  fwd=({:.3}, {:.3}, {:.3})",
                        camera.pos.x, camera.pos.y, camera.pos.z,
                        camera.yaw.to_degrees(), camera.pitch.to_degrees(),
                        camera.forward().x, camera.forward().y, camera.forward().z,
                    );
                    screenshot::burn_text(&mut rgba, w, h, 4, 4, &cam_info, [255, 255, 0, 255]);

                    // Save as PNG
                    let filename = format!(
                        "screenshot_{:04}_x{:.0}_y{:.0}_z{:.0}.png",
                        screenshot_counter, camera.pos.x, camera.pos.y, camera.pos.z,
                    );
                    match image::save_buffer(
                        &filename, &rgba, w, h, image::ColorType::Rgba8,
                    ) {
                        Ok(()) => println!("Screenshot saved: {filename}"),
                        Err(e) => eprintln!("Screenshot failed: {e}"),
                    }
                    println!("  Camera: {cam_info}");
                }

                window.request_redraw();
            }

            _ => {}
        }
    }).unwrap();
}

// ── egui UI builder ──────────────────────────────────────────────────────────

fn build_editor_ui(
    ctx: &egui::Context,
    editor: &mut editor::EditorState,
    _camera: &bbc_renderer::FlyCamera,
    ui_mode: bool,
    _show_wire: bool,
    vert_count: usize,
    tri_count: usize,
    fps: f32,
    detail_ui: &mut AiDetailUiState,
    detail_status_tx: &Sender<DetailUiEvent>,
    map_picker_ui: &mut map_picker::MapPickerState,
) {
    // Semi-transparent dark frame for panels
    let panel_frame = egui::Frame::none()
        .fill(egui::Color32::from_rgba_unmultiplied(20, 20, 20, 200))
        .inner_margin(egui::Margin::same(4.0));

    // ── Top menu bar ─────────────────────────────────────────────────────────
    egui::TopBottomPanel::top("menu_bar")
        .frame(panel_frame)
        .show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.add(egui::Button::new("New          Ctrl+N")).clicked() {
                        editor.request_newmap = true;
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Open         Ctrl+O")).clicked() {
                        editor.request_load = true;
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Save         Ctrl+S")).clicked() {
                        editor.request_save = true;
                        ui.close_menu();
                    }
                    if ui.button("Save As...").clicked() {
                        editor.request_save = true;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.add(egui::Button::new("Export GLB    Ctrl+E")).clicked() {
                        editor.request_export_glb = true;
                        ui.close_menu();
                    }
                    if ui.button("AI Detail...").clicked() {
                        detail_ui.show_dialog = true;
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Export FBX    Ctrl+Shift+E")).clicked() {
                        editor.request_export_fbx = true;
                        ui.close_menu();
                    }
                    ui.checkbox(&mut editor.export_unreal_collision,
                        "Unreal Engine collision (UBX)");
                    ui.separator();
                    if ui.add(egui::Button::new("Package Map   Ctrl+P")).clicked() {
                        editor.request_package_map = true;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Quit").clicked() {
                        println!("Quit requested via menu");
                        std::process::exit(0);
                    }
                });

                let map_menu = ui.menu_button("Map", |ui| {
                    // Rescan when the menu opens so maps installed while the
                    // editor is running show up without a restart.
                    if !map_picker_ui.menu_was_open {
                        map_picker_ui.rescan(&map_picker::default_map_directory());
                        map_picker_ui.menu_was_open = true;
                    }

                    if detail_ui.in_flight {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 190, 90),
                            "Switching disabled while an AI Detail job is running.",
                        );
                    }
                    if let Some(error) = &map_picker_ui.last_error {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 120, 120),
                            error.as_str(),
                        );
                    }

                    if map_picker_ui.maps.is_empty() {
                        ui.label("No .ogz maps found in packages/base");
                    }

                    let mut clicked_path: Option<std::path::PathBuf> = None;
                    egui::ScrollArea::vertical()
                        .max_height(400.0)
                        .show(ui, |ui| {
                            ui.add_enabled_ui(!detail_ui.in_flight, |ui| {
                                for entry in &map_picker_ui.maps {
                                    let is_current = map_picker::is_current_map(
                                        entry,
                                        editor.current_map_path.as_deref(),
                                    );
                                    if ui.selectable_label(is_current, &entry.name).clicked() {
                                        if !is_current {
                                            clicked_path = Some(entry.path.clone());
                                        }
                                        ui.close_menu();
                                    }
                                }
                            });
                        });
                    if clicked_path.is_some() {
                        map_picker_ui.pending = clicked_path;
                    }

                    ui.separator();
                    if ui.button("Refresh").clicked() {
                        map_picker_ui.rescan(&map_picker::default_map_directory());
                    }
                });
                if map_menu.inner.is_none() {
                    // Menu is closed this frame — arm the rescan for next open.
                    map_picker_ui.menu_was_open = false;
                }

                ui.menu_button("AI", |ui| {
                    ui.label("Uses the local mesh-detail service only.");
                    if ui.button("AI Detail...").clicked() {
                        detail_ui.show_dialog = true;
                        ui.close_menu();
                    }
                });

                ui.menu_button("Edit", |ui| {
                    if ui.add(egui::Button::new("Undo         Z")).clicked() {
                        println!("[menu] Undo");
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Redo         I")).clicked() {
                        println!("[menu] Redo");
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.add(egui::Button::new("Copy         C")).clicked() {
                        println!("[menu] Copy");
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Paste        V")).clicked() {
                        println!("[menu] Paste");
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Delete       Del")).clicked() {
                        println!("[menu] Delete");
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.add(egui::Button::new("Flip         X")).clicked() {
                        println!("[menu] Flip");
                        ui.close_menu();
                    }
                });

                ui.menu_button("View", |ui| {
                    if ui.add(egui::Button::new("Wireframe    F")).clicked() {
                        println!("[menu] Toggle wireframe");
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Edit Mode    H")).clicked() {
                        println!("[menu] Toggle edit mode");
                        ui.close_menu();
                    }
                    ui.separator();
                    ui.label(format!("Grid Size: {} (2^{})", editor.grid_size, editor.grid_power));
                });

                ui.menu_button("Entity", |ui| {
                    if ui.add(egui::Button::new("Place Playerstart   P")).clicked() {
                        println!("[menu] Place playerstart — press P in edit mode");
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Select Nearest      N")).clicked() {
                        println!("[menu] Select nearest — press N in edit mode");
                        ui.close_menu();
                    }
                    if ui.add(egui::Button::new("Delete Selected  Shift+P")).clicked() {
                        println!("[menu] Delete entity — press Shift+P in edit mode");
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Deselect Entity").clicked() {
                        editor.selected_entity = None;
                        ui.close_menu();
                    }
                    ui.separator();
                    let ps_count = editor.edit_world.world.entities.iter()
                        .filter(|e| e.etype == 1).count();
                    ui.label(format!("Playerstarts: {}", ps_count));
                    ui.label(format!("Total entities: {}", editor.edit_world.world.entities.len()));
                });

                ui.menu_button("Texture", |ui| {
                    ui.label("1+Scroll = Slot");
                    ui.label("2+Scroll = Rotate");
                    ui.label("3+Scroll = Scale");
                    ui.label("4+Scroll = Offset");
                    ui.label("5+Scroll = Material");
                });
            });
        });

    // ── Bottom status bar ────────────────────────────────────────────────────
    let status_frame = egui::Frame::none()
        .fill(egui::Color32::from_rgba_unmultiplied(20, 20, 20, 220))
        .inner_margin(egui::Margin::same(4.0));

    egui::TopBottomPanel::bottom("status_bar")
        .frame(status_frame)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                // Edit mode indicator
                let edit_text = if editor.edit_mode { "Edit: ON" } else { "Edit: OFF" };
                let edit_color = if editor.edit_mode {
                    egui::Color32::from_rgb(100, 255, 100)
                } else {
                    egui::Color32::from_rgb(180, 180, 180)
                };
                ui.colored_label(edit_color, edit_text);
                ui.separator();

                // UI mode indicator
                if ui_mode {
                    ui.colored_label(egui::Color32::from_rgb(255, 200, 50), "UI Mode (RAlt)");
                    ui.separator();
                }

                // Grid
                ui.label(format!("Grid: {} (2^{})", editor.grid_size, editor.grid_power));
                ui.separator();

                // Selection info
                if editor.have_sel {
                    let sel = &editor.selection;
                    ui.label(format!(
                        "Sel: [{},{},{}] {}x{}x{}",
                        sel.origin[0], sel.origin[1], sel.origin[2],
                        sel.size[0], sel.size[1], sel.size[2],
                    ));
                    ui.separator();
                }

                // Texture slot info
                let num_slots = editor.tex_registry.num_slots();
                ui.label(format!("Slots: {}", num_slots));
                ui.separator();

                // Entity info
                let ent_count = editor.edit_world.world.entities.len();
                let ps_count = editor.edit_world.world.entities.iter()
                    .filter(|e| e.etype == 1).count();
                ui.label(format!("Ents: {} ({}ps)", ent_count, ps_count));
                if let Some(idx) = editor.selected_entity {
                    if idx < editor.edit_world.world.entities.len() {
                        let e = &editor.edit_world.world.entities[idx];
                        let name = match e.etype { 1=>"ps", 2=>"light", 3=>"model", _=>"?" };
                        ui.colored_label(
                            egui::Color32::from_rgb(100, 255, 100),
                            format!("[{}#{}]", name, idx),
                        );
                    }
                }
                ui.separator();

                // Mesh stats
                ui.label(format!("{} verts, {} tris", vert_count, tri_count));
                ui.separator();

                // Keep the active coordinate contract visible even while the
                // dialog itself is closed.
                let detail_label = if detail_ui.in_flight {
                    "AI Detail: normalized selection job running"
                } else if editor.edit_mode && editor.selection.is_valid() {
                    "AI Detail: active selection -> centered unit-box"
                } else {
                    "AI Detail: enter Edit mode and make a selection"
                };
                ui.colored_label(
                    egui::Color32::from_rgb(120, 190, 255),
                    detail_label,
                );
                ui.separator();

                // Map name
                let map_name = editor.current_map_path.as_deref()
                    .and_then(|p| std::path::Path::new(p).file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("untitled");
                ui.label(map_name);

                // FPS (right-aligned)
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("FPS: {:.0}", fps));
                });
            });
        });

    build_ai_detail_dialog(ctx, editor, detail_ui, detail_status_tx);
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn build_ai_detail_dialog(
    ctx: &egui::Context,
    editor: &editor::EditorState,
    detail_ui: &mut AiDetailUiState,
    detail_status_tx: &Sender<DetailUiEvent>,
) {
    if !detail_ui.show_dialog {
        detail_ui.dialog_was_open = false;
        return;
    }
    if !detail_ui.dialog_was_open {
        // Rescan the completed jobs once per dialog opening so new results
        // show up without a restart.
        detail_ui.recent_jobs = scan_recent_result_jobs();
        detail_ui.dialog_was_open = true;
    }

    let mut close_requested = false;
    egui::Window::new("AI Detail")
        .id(egui::Id::new("ai_detail_dialog"))
        .open(&mut detail_ui.show_dialog)
        .default_width(520.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new("Active selection / centered unit-box")
                    .strong()
                    .color(egui::Color32::from_rgb(120, 190, 255)),
            );
            ui.label(
                "The current Cube-Bauhaus selection is clipped from the visible surface, baked into centered [-0.5, +0.5] coordinates, and submitted only to the local detail API.",
            );
            ui.label(
                "The exporter clips triangles at the selection boundary but does not synthesize cut caps through enclosed solid volume. Model, checkpoint, provider, and routing decisions stay in the local service.",
            );
            let selection_ready = editor.edit_mode && editor.selection.is_valid();
            if selection_ready {
                let selection = &editor.selection;
                ui.monospace(format!(
                    "Selection (Cube2 Z-up): origin {:?}, size {:?}, grid {}",
                    selection.origin, selection.size, selection.grid,
                ));
            } else {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 190, 90),
                    "Enter Edit mode, point at visible geometry, then make or retain a selection before submitting.",
                );
            }
            ui.separator();

            ui.label("Detail prompt");
            ui.add_enabled(
                !detail_ui.in_flight,
                egui::TextEdit::multiline(&mut detail_ui.prompt)
                    .desired_rows(4)
                    .hint_text("Describe the detail to add to this selection..."),
            );

            ui.horizontal(|ui| {
                ui.label("Pipeline");
                ui.add_enabled_ui(!detail_ui.in_flight, |ui| {
                    egui::ComboBox::from_id_source("ai_detail_pipeline")
                        .selected_text(detail_pipeline_label(&detail_ui.pipeline))
                        .show_ui(ui, |ui| {
                            for pipeline in DETAIL_PIPELINE_IDS {
                                ui.selectable_value(
                                    &mut detail_ui.pipeline,
                                    pipeline.to_owned(),
                                    detail_pipeline_label(pipeline),
                                );
                            }
                        });
                });
            });
            let hint = detail_pipeline_hint(&detail_ui.pipeline);
            if !hint.is_empty() {
                ui.label(
                    egui::RichText::new(hint)
                        .small()
                        .color(egui::Color32::from_rgb(170, 170, 170)),
                );
            }

            ui.horizontal(|ui| {
                let submit = ui.add_enabled(
                    !detail_ui.in_flight && selection_ready,
                    egui::Button::new("Submit"),
                );
                if submit.clicked() {
                    match start_detail_job(
                        editor,
                        detail_ui.prompt.clone(),
                        detail_ui.pipeline.clone(),
                        detail_status_tx.clone(),
                    ) {
                        Ok(job_directory) => {
                            detail_ui.in_flight = true;
                            detail_ui.job_directory = Some(job_directory.clone());
                            detail_ui.status = format!(
                                "Queued normalized selection export in {}.",
                                job_directory.display(),
                            );
                        }
                        Err(error) => {
                            detail_ui.status = format!("AI Detail could not start: {error}");
                        }
                    }
                }
                if ui.button("Close").clicked() {
                    close_requested = true;
                }
            });

            // ── Result preview ───────────────────────────────────────────────
            ui.separator();
            ui.label(egui::RichText::new("Result preview").strong());
            ui.checkbox(&mut detail_ui.show_result, "Show result in scene");
            match &detail_ui.preview_name {
                Some(name) => {
                    ui.label(format!("Previewing: {name} (not yet accepted)"));
                }
                None => {
                    ui.label("No result preview loaded.");
                }
            }

            let mut load_clicked: Option<PathBuf> = None;
            let mut refresh_clicked = false;
            let recent_jobs = detail_ui.recent_jobs.clone();
            ui.horizontal(|ui| {
                ui.menu_button("Load result...", |ui| {
                    if recent_jobs.is_empty() {
                        ui.label("No completed jobs in ai-detail-jobs.");
                    }
                    egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                        for (name, directory) in &recent_jobs {
                            if ui.button(name).clicked() {
                                load_clicked = Some(directory.clone());
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    if ui.button("Refresh").clicked() {
                        refresh_clicked = true;
                    }
                });

                let preview_loaded = detail_ui.preview_name.is_some();
                let has_map = editor.current_map_path.is_some();
                let accept = ui.add_enabled(
                    preview_loaded && has_map,
                    egui::Button::new("Accept"),
                );
                if accept
                    .on_hover_text("Keep this result: writes it into the map's props sidecar so it reloads with the map.")
                    .clicked()
                {
                    detail_ui.request_accept = true;
                }
                if ui
                    .add_enabled(preview_loaded, egui::Button::new("Clear preview"))
                    .clicked()
                {
                    detail_ui.request_clear_preview = true;
                }
            });
            if let Some(directory) = load_clicked {
                detail_ui.request_load_result = Some(directory);
            }
            if refresh_clicked {
                detail_ui.recent_jobs = scan_recent_result_jobs();
            }
            if detail_ui.preview_name.is_some() && editor.current_map_path.is_none() {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 190, 90),
                    "Open or save a map to accept results into its props sidecar.",
                );
            }

            // ── Accepted props of the current map ────────────────────────────
            ui.separator();
            ui.label(
                egui::RichText::new(format!(
                    "Props for this map ({})",
                    detail_ui.accepted_names.len(),
                ))
                .strong(),
            );
            if detail_ui.accepted_names.is_empty() {
                ui.label("No accepted props.");
            } else {
                let names = detail_ui.accepted_names.clone();
                egui::ScrollArea::vertical()
                    .id_source("ai_detail_props_list")
                    .max_height(140.0)
                    .show(ui, |ui| {
                        for (index, name) in names.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(name);
                                if ui.small_button("Remove").clicked() {
                                    detail_ui.request_remove_prop = Some(index);
                                }
                            });
                        }
                    });
            }

            ui.separator();
            ui.label(egui::RichText::new("Status").strong());
            ui.label(&detail_ui.status);
            if let Some(job_directory) = &detail_ui.job_directory {
                ui.monospace(format!("Local job directory: {}", job_directory.display()));
            }
        });

    if close_requested {
        detail_ui.show_dialog = false;
    }
}

fn start_detail_job(
    editor: &editor::EditorState,
    prompt: String,
    pipeline: String,
    status_tx: Sender<DetailUiEvent>,
) -> Result<PathBuf, String> {
    if !editor.edit_mode || !editor.selection.is_valid() {
        return Err("enter Edit mode and make a non-empty selection of visible geometry first".to_owned());
    }
    let prompt = prompt.trim().to_owned();
    if prompt.is_empty() {
        return Err("enter a detail prompt before submitting".to_owned());
    }
    if !DETAIL_PIPELINE_IDS.contains(&pipeline.as_str()) {
        return Err(format!("unknown detail pipeline id '{pipeline}'"));
    }

    let job_directory = create_detail_job_directory()?;
    let (world, texture_registry, selection) = snapshot_editor_world(editor);
    let worker_directory = job_directory.clone();

    thread::Builder::new()
        .name("cube-bauhaus-ai-detail".to_owned())
        .spawn(move || {
            if let Err(error) = run_detail_job(
                worker_directory,
                world,
                texture_registry,
                selection,
                prompt,
                pipeline,
                &status_tx,
            ) {
                let _ = status_tx.send(DetailUiEvent::Failed(error));
            }
        })
        .map_err(|error| format!("could not start the AI Detail worker: {error}"))?;

    Ok(job_directory)
}

/// Snapshot the current editor world and selection before a worker starts.
/// Cube-world's mutable editor data remains on the winit thread; the worker
/// gets an owned immutable copy, including the selection that scoped the job.
fn snapshot_editor_world(
    editor: &editor::EditorState,
) -> (OctreeWorld, TextureRegistry, Selection) {
    let source_world = &editor.edit_world.world;
    let world = OctreeWorld {
        root: source_world.root.clone(),
        world_scale: source_world.world_scale,
        entities: source_world.entities.clone(),
        ogz_version: source_world.ogz_version,
    };
    let texture_registry = TextureRegistry {
        slots: editor.tex_registry.slots.clone(),
        vslots: editor.tex_registry.vslots.clone(),
    };

    (world, texture_registry, editor.selection.clone())
}

fn create_detail_job_directory() -> Result<PathBuf, String> {
    let root = app_root().join(DETAIL_JOB_DIRECTORY_NAME);
    fs::create_dir_all(&root)
        .map_err(|error| format!("could not create AI Detail job root {}: {error}", root.display()))?;

    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    for sequence in 0..1_000u32 {
        let candidate = root.join(format!("selection-{millis}-{sequence:03}"));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "could not create AI Detail job directory {}: {error}",
                    candidate.display(),
                ));
            }
        }
    }

    Err("could not allocate a unique AI Detail job directory".to_owned())
}

fn run_detail_job(
    job_directory: PathBuf,
    world: OctreeWorld,
    texture_registry: TextureRegistry,
    selection: Selection,
    prompt: String,
    pipeline: String,
    status_tx: &Sender<DetailUiEvent>,
) -> Result<(), String> {
    let source_path = job_directory.join("source-selection.glb");
    let source_partial_path = job_directory.join("source-selection.glb.partial");
    let result_path = job_directory.join("detailed-selection.glb");
    let placement_path = job_directory.join("result-placement.json");

    report_detail_status(
        status_tx,
        format!(
            "Clipping the active selection and baking its centered unit-box proxy to {}...",
            source_path.display(),
        ),
    );
    let source_partial_text = source_partial_path
        .to_str()
        .ok_or_else(|| format!("AI Detail source path is not valid UTF-8: {}", source_partial_path.display()))?;
    let (export, view_vertices, view_indices) = cube_world::export_glb_normalized_selection_with_mesh(
        source_partial_text,
        &world,
        Some(&texture_registry),
        &selection,
    )
    .map_err(|error| format!("could not export the active selection as a normalized GLB: {error}"))?;
    fs::rename(&source_partial_path, &source_path).map_err(|error| {
        format!(
            "could not finalize exported selection GLB {}: {error}",
            source_path.display(),
        )
    })?;

    // Deterministic CPU condition views of the exported proxy.  These are
    // optional conditioning extras: report a failure, but never fail the job.
    let condition_views = match render_condition_views(&job_directory, &view_vertices, &view_indices)
    {
        Ok(filenames) => {
            report_detail_status(status_tx, "Rendered condition views.".to_owned());
            filenames
        }
        Err(error) => {
            report_detail_status(
                status_tx,
                format!("Could not render condition views (continuing without them): {error}"),
            );
            Vec::new()
        }
    };

    // The cloud pipeline is the only one that needs remote egress; every other
    // pipeline stays local and omits the `routing` field from the payload so
    // the service default (local-only) applies.
    let allow_remote = pipeline == TRIPO_PIPELINE_ID;
    let routing_mode = if allow_remote { "allow_remote" } else { "local_only" };

    let local_manifest = serde_json::json!({
        "bridge": "cube-bauhaus-ai-detail",
        "scope": "active_selection_visible_surface",
        "coordinate_space": "unit_box",
        "coordinate_system": "right_handed_y_up",
        "world_from_normalized_layout": "column_major",
        "surface_semantics": "triangles are clipped to the selection AABB; no interior cut caps are synthesized",
        "detail_service": detail_client::DEFAULT_DETAIL_SERVICE_URL,
        "source_file": "source-selection.glb",
        "result_file": "detailed-selection.glb",
        "prompt": prompt.clone(),
        "pipeline": pipeline.clone(),
        "routing": {"mode": routing_mode},
        // The full carve-relevant selection record (origin/size/grid/orient).
        // "Load result..." reads this back to carve the source blockout when
        // previewing the result — it must round-trip losslessly.
        "selection_cube2_z_up": props::SelectionRecord::from_selection(&selection),
        "selection_bounds_glb_y_up": {
            "minimum": export.selection_bounds_glb.minimum,
            "maximum": export.selection_bounds_glb.maximum,
        },
        "world_from_normalized": export.world_from_normalized,
        "source_triangle_count": export.triangle_count,
        "condition_views": condition_views,
    });
    write_json_atomic(&job_directory.join("local-job.json"), &local_manifest)?;
    let source_glb = fs::read(&source_path)
        .map_err(|error| format!("could not read exported GLB {}: {error}", source_path.display()))?;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("could not create the AI Detail Tokio runtime: {error}"))?;

    let (detailed_glb, returned_placement) = runtime.block_on(async {
        let client = detail_client::DetailServiceClient::new(detail_client::DEFAULT_DETAIL_SERVICE_URL)
            .map_err(|error| error.to_string())?;

        report_detail_status(status_tx, "Uploading normalized selection GLB to the local detail service...".to_owned());
        let uploaded = client
            .upload_glb("source-selection.glb", &source_glb)
            .await
            .map_err(|error| error.to_string())?;

        // Condition images are only meaningful (and only accepted) for the
        // render-conditioned pipelines.  An upload failure degrades gracefully:
        // the service renders its own fallback views for a job without them.
        let mut condition_images = None;
        if pipeline_uses_condition_views(&pipeline) {
            if condition_views.len() == CONDITION_VIEW_FILES.len() {
                report_detail_status(
                    status_tx,
                    "Uploading the four condition views (front, right, rear, left) to the local detail service...".to_owned(),
                );
                match upload_condition_views(&client, &job_directory).await {
                    Ok(images) => {
                        report_detail_status(status_tx, "Uploaded all four condition views.".to_owned());
                        condition_images = Some(images);
                    }
                    Err(error) => {
                        report_detail_status(
                            status_tx,
                            format!(
                                "Could not upload condition views (submitting without them; the service renders its own fallback views): {error}"
                            ),
                        );
                    }
                }
            } else {
                report_detail_status(
                    status_tx,
                    "Condition views were not rendered; submitting without them (the service renders its own fallback views).".to_owned(),
                );
            }
        }

        let mut request = detail_client::DetailJobCreate::new(uploaded.asset.id.clone(), prompt);
        request.pipeline = Some(pipeline.clone());
        request.condition_images = condition_images;
        request.routing = allow_remote.then(|| detail_client::DetailJobRouting {
            mode: detail_client::RoutingMode::AllowRemote,
        });
        request.constraints = Some(detail_client::DetailConstraints {
            coordinate_space: detail_client::CoordinateSpace::UnitBox,
            envelope_padding: 0.05,
            // Generous budget so large architectural selections (towers, walls)
            // aren't rejected — Hunyuan/Tripo results routinely exceed 500k.
            max_triangles: 2_000_000,
            preserve_proxy_mesh: true,
        });
        request.placement = Some(detail_client::PlacementManifest {
            coordinate_system: "right_handed_y_up".to_owned(),
            world_from_normalized: export.world_from_normalized,
            source_proxy_asset_id: Some(uploaded.asset.id.clone()),
        });
        write_json_atomic(&job_directory.join("detail-request.json"), &request)?;

        report_detail_status(status_tx, "Submitting the unit-box detail job to the local service...".to_owned());
        let submitted = client
            .submit_job(&request)
            .await
            .map_err(|error| error.to_string())?;
        write_json_atomic(&job_directory.join("submitted-job.json"), &submitted)?;

        report_detail_status(
            status_tx,
            format!("Local detail job {} submitted; polling without blocking the editor...", submitted.id),
        );
        let terminal = client
            .poll_until_terminal_with_progress(&submitted.id, |observed| {
                report_detail_status(
                    status_tx,
                    format!(
                        "Local detail job {} is {:?}; waiting in the background...",
                        observed.id, observed.status,
                    ),
                );
            })
            .await
            .map_err(|error| error.to_string())?;
        write_json_atomic(&job_directory.join("terminal-job.json"), &terminal)?;

        if terminal.status != detail_client::JobStatus::Succeeded {
            let reason = terminal
                .error
                .as_ref()
                .map(serde_json::Value::to_string)
                .unwrap_or_else(|| "no service error detail was supplied".to_owned());
            return Err(format!(
                "local detail job {} ended as {:?}: {reason}",
                terminal.id, terminal.status,
            ));
        }

        let returned_placement = terminal
            .result
            .as_ref()
            .and_then(|bundle| bundle.placement.clone())
            .ok_or_else(|| {
                format!(
                    "local detail job {} succeeded but did not return the required placement manifest",
                    terminal.id
                )
            })?;

        report_detail_status(
            status_tx,
            "Downloading the completed canonical unit-box GLB and returned placement manifest...".to_owned(),
        );
        let bytes = client
            .download_visual_mesh(&terminal)
            .await
            .map_err(|error| error.to_string())?;
        validate_downloaded_glb(&bytes)?;
        Ok::<(Vec<u8>, detail_client::PlacementManifest), String>((bytes, returned_placement))
    })?;

    write_bytes_atomic(&result_path, &detailed_glb)?;
    write_json_atomic(&placement_path, &returned_placement)?;
    let _ = status_tx.send(DetailUiEvent::Completed {
        job_directory,
        result_path,
        placement_path,
    });
    Ok(())
}

fn report_detail_status(status_tx: &Sender<DetailUiEvent>, message: impl Into<String>) {
    let _ = status_tx.send(DetailUiEvent::Status(message.into()));
}

/// Resolution of the deterministic orthographic condition views rendered
/// alongside the exported selection proxy.
const CONDITION_VIEW_RESOLUTION: u32 = 512;

/// Canonical condition views as (wire name, job-directory filename, view).
/// The wire names are the keys of the job payload's `condition_images` map;
/// the server accepts the six canonical view names (Tripo maps its
/// front/left/back/right slots, MeshDetail forwards any canonical subset).
const CONDITION_VIEW_FILES: [(&str, &str, cube_world::ConditionView); 4] = [
    ("front", "view-front.png", cube_world::ConditionView::Front),
    ("right", "view-right.png", cube_world::ConditionView::Right),
    ("rear", "view-rear.png", cube_world::ConditionView::Rear),
    ("left", "view-left.png", cube_world::ConditionView::Left),
];

/// Render the four orthographic condition views (front, right, rear, left)
/// of the normalized selection mesh into the job directory, atomically, and
/// return the list of filenames written for the local job manifest.
fn render_condition_views(
    job_directory: &Path,
    vertices: &[cube_world::MeshVertex],
    indices: &[u32],
) -> Result<Vec<String>, String> {
    use image::ImageEncoder;

    let mut filenames = Vec::with_capacity(CONDITION_VIEW_FILES.len());
    for (_, filename, view) in CONDITION_VIEW_FILES {
        let rgba =
            cube_world::render_condition_view(vertices, indices, view, CONDITION_VIEW_RESOLUTION);
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(
                &rgba,
                CONDITION_VIEW_RESOLUTION,
                CONDITION_VIEW_RESOLUTION,
                image::ColorType::Rgba8,
            )
            .map_err(|error| format!("could not encode condition view {filename}: {error}"))?;
        write_bytes_atomic(&job_directory.join(filename), &png)?;
        filenames.push(filename.to_owned());
    }
    Ok(filenames)
}

/// Upload the rendered condition views from the job directory and return the
/// canonical-name → artifact-id map for the job payload's `condition_images`.
async fn upload_condition_views(
    client: &detail_client::DetailServiceClient,
    job_directory: &Path,
) -> Result<std::collections::BTreeMap<String, String>, String> {
    let mut images = std::collections::BTreeMap::new();
    for (name, filename, _) in CONDITION_VIEW_FILES {
        let path = job_directory.join(filename);
        let png = fs::read(&path).map_err(|error| {
            format!("could not read condition view {}: {error}", path.display())
        })?;
        let asset_id = client
            .upload_condition_image(filename, &png)
            .await
            .map_err(|error| error.to_string())?;
        images.insert(name.to_owned(), asset_id);
    }
    Ok(images)
}

fn validate_downloaded_glb(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 12 || &bytes[..4] != b"glTF" {
        return Err("the local detail service returned a file without a GLB header".to_owned());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("the local detail service returned unsupported GLB version {version}"));
    }
    let declared_length = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if declared_length != bytes.len() {
        return Err(format!(
            "the local detail service returned a GLB with declared length {declared_length}, but received {} bytes",
            bytes.len(),
        ));
    }
    Ok(())
}

fn write_json_atomic<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| format!("could not serialize {}: {error}", path.display()))?;
    write_bytes_atomic(path, &bytes)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("output path has no valid filename: {}", path.display()))?;
    let temporary_path = path.with_file_name(format!(".{filename}.partial"));
    fs::write(&temporary_path, bytes)
        .map_err(|error| format!("could not write {}: {error}", temporary_path.display()))?;
    if let Err(error) = fs::rename(&temporary_path, path) {
        let _ = fs::remove_file(&temporary_path);
        return Err(format!("could not finalize {}: {error}", path.display()));
    }
    Ok(())
}

/// Build a small 3D crosshair positioned just in front of the camera.
/// This avoids needing a screen-space pipeline — we place a tiny cross
/// at (camera.pos + 0.5 * forward) in world space.
fn build_crosshair_mesh(camera: &FlyCamera, width: u32, height: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut idxs = Vec::new();

    let fwd = camera.forward();
    let right = fwd.cross(glam::Vec3::Y).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();

    // Place crosshair just past the near plane (0.5) so it's always visible
    let dist = 0.6f32;
    let center = camera.pos + fwd * dist;

    // Size: ~15px at 900 height → in world units at dist=0.5, roughly:
    // size_world = dist * tan(fov/2) * (15/height*2) ≈ 0.5 * 0.577 * 0.033 ≈ 0.01
    let aspect = width as f32 / height as f32;
    let half_fov = (60.0f32 / 2.0).to_radians(); // 30° half-fov (60° total, matches camera)
    let pixel_size = dist * half_fov.tan() * 2.0 / height as f32;
    let cross_size = pixel_size * 12.0; // 12 pixels

    let color = [1.0f32, 1.0, 1.0, 0.9];

    // Horizontal line
    let h0 = center - right * cross_size;
    let h1 = center + right * cross_size;
    let base = verts.len() as u32;
    verts.push(Vertex::new(h0.to_array(), [0.0; 3], [0.0; 2], color));
    verts.push(Vertex::new(h1.to_array(), [0.0; 3], [0.0; 2], color));
    idxs.push(base); idxs.push(base + 1);

    // Vertical line
    let v0 = center - up * cross_size;
    let v1 = center + up * cross_size;
    let base = verts.len() as u32;
    verts.push(Vertex::new(v0.to_array(), [0.0; 3], [0.0; 2], color));
    verts.push(Vertex::new(v1.to_array(), [0.0; 3], [0.0; 2], color));
    idxs.push(base); idxs.push(base + 1);

    (verts, idxs)
}

// ── File operation handlers ───────────────────────────────────────────────────

/// Window title for a loaded map, matching the startup format.
fn window_title(map_stem: &str) -> String {
    format!("Cube Bauhaus — {map_stem}  [H=edit | WASD=move | RAlt=UI | Scroll=speed | F=wire]")
}

/// Refresh the window title from the editor's current map path.
fn update_window_title_for_map(window: &winit::window::Window, editor: &editor::EditorState) {
    let map_stem = editor.current_map_path.as_deref()
        .and_then(|p| std::path::Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("untitled");
    window.set_title(&window_title(map_stem));
}

/// Place the camera at the world's playerstart (or its center when it has
/// none) with a level view and a speed scaled to the world size — the same
/// placement the app uses at startup.
fn reset_camera_for_world(camera: &mut FlyCamera, world: &OctreeWorld) {
    let ws = world.world_size() as f32;
    camera.pos = world.entities.iter()
        .find(|e| e.etype == 1)  // ET_PLAYERSTART
        .map(|e| glam::Vec3::new(e.pos[0], e.pos[1], e.pos[2]))
        .unwrap_or(glam::Vec3::new(ws * 0.5, ws * 0.5, ws * 0.5));
    camera.yaw = 0.0;
    camera.pitch = 0.0;
    camera.speed = (ws * 0.25).max(80.0).min(4096.0);
}

/// Load the `.ogz` at `path` and swap it into the editor. The file is parsed
/// into a temporary world first; on any error the editor state is untouched.
/// On success the caller must rebuild the render mesh (`mesh_needs_rebuild`).
fn load_map_from_path(
    path: &Path,
    editor: &mut editor::EditorState,
    renderer: &mut Renderer,
) -> Result<(), String> {
    let path_str = path.display().to_string();
    let world = cube_world::load_ogz(&path_str)
        .map_err(|e| format!("Could not load {}: {e}", path.display()))?;
    println!(
        "Loaded: {} ({} units), {} entities",
        path.display(), world.world_size(), world.entities.len(),
    );

    // Swap only after a successful parse. Replacing the EditWorld also
    // resets the undo/redo history.
    editor.edit_world = cube_world::EditWorld::new(world);
    editor.current_map_path = Some(path_str.clone());
    editor.have_sel = false;
    editor.clipboard = None;
    editor.selected_entity = None;

    // Load textures (uploads a fresh GPU texture array like at startup).
    load_map_textures(&path_str, editor, renderer);
    Ok(())
}

fn handle_save(editor: &editor::EditorState) {
    use cube_world::save_ogz;

    let default_path = editor.current_map_path.as_deref().unwrap_or("untitled.ogz");
    let dialog = rfd::FileDialog::new()
        .set_title("Save OGZ Map")
        .set_file_name(
            std::path::Path::new(default_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("untitled.ogz"),
        )
        .add_filter("Cube2 Map", &["ogz"]);

    if let Some(path) = dialog.save_file() {
        let path_str = path.display().to_string();
        match save_ogz(&path_str, &editor.edit_world.world) {
            Ok(()) => println!("Saved: {}", path_str),
            Err(e) => eprintln!("Save failed: {}", e),
        }
    }
}

fn handle_load(
    editor: &mut editor::EditorState,
    renderer: &mut Renderer,
) -> Option<bool> {
    let dialog = rfd::FileDialog::new()
        .set_title("Open OGZ Map")
        .add_filter("Cube2 Map", &["ogz"]);

    if let Some(path) = dialog.pick_file() {
        match load_map_from_path(&path, editor, renderer) {
            Ok(()) => Some(true), // needs rebuild
            Err(e) => {
                eprintln!("Load failed: {}", e);
                None
            }
        }
    } else {
        None
    }
}

fn handle_newmap(editor: &mut editor::EditorState) {
    use cube_world::octree::{Cube, OctreeWorld};

    let world_scale = 10u32; // 1024 units, good default
    let mut root: [Cube; 8] = Default::default();
    for i in 0..8usize {
        let z_high = (i >> 2) & 1 == 1;
        root[i] = if z_high { Cube::empty() } else { Cube::solid() };
    }
    let world = OctreeWorld {
        root: Box::new(root),
        world_scale,
        entities: vec![],
        ogz_version: 33,
    };

    editor.edit_world = cube_world::EditWorld::new(world);
    editor.current_map_path = None;
    editor.packages_dir = None;
    editor.have_sel = false;
    editor.clipboard = None;
    editor.tex_registry = editor::EditorState::make_default_registry_static();
    println!("New map: {}×{} units", 1 << world_scale, 1 << world_scale);
}

fn handle_export_glb(editor: &editor::EditorState) {
    let default_name = editor.current_map_path.as_deref()
        .and_then(|p| std::path::Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("untitled");

    let dialog = rfd::FileDialog::new()
        .set_title("Export GLB")
        .set_file_name(&format!("{}.glb", default_name))
        .add_filter("glTF Binary", &["glb"]);

    if let Some(path) = dialog.save_file() {
        let path_str = path.display().to_string();
        let tex_base = editor.packages_dir.as_deref();
        match cube_world::export_glb(
            &path_str,
            &editor.edit_world.world,
            Some(&editor.tex_registry),
            tex_base,
        ) {
            Ok(()) => println!("Exported GLB: {}", path_str),
            Err(e) => eprintln!("Export failed: {}", e),
        }
    }
}

fn handle_export_fbx(editor: &editor::EditorState) {
    let default_name = editor.current_map_path.as_deref()
        .and_then(|p| std::path::Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("untitled");

    let title = if editor.export_unreal_collision {
        "Export FBX (Unreal Engine + Collision)"
    } else {
        "Export FBX"
    };

    let dialog = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(&format!("{}.fbx", default_name))
        .add_filter("Autodesk FBX", &["fbx"]);

    if let Some(path) = dialog.save_file() {
        let path_str = path.display().to_string();
        let tex_base = editor.packages_dir.as_deref();

        let result = if editor.export_unreal_collision {
            cube_world::export_fbx_unreal(
                &path_str,
                &editor.edit_world.world,
                Some(&editor.tex_registry),
                tex_base,
            )
        } else {
            cube_world::export_fbx(
                &path_str,
                &editor.edit_world.world,
                Some(&editor.tex_registry),
                tex_base,
            )
        };

        match result {
            Ok(()) => {
                if editor.export_unreal_collision {
                    println!("Exported FBX with Unreal collision: {}", path_str);
                } else {
                    println!("Exported FBX: {}", path_str);
                }
            }
            Err(e) => eprintln!("FBX export failed: {}", e),
        }
    }
}

/// Package a map into a self-contained .zip with all textures.
/// Structure inside zip:
///   mapname/mapname.ogz
///   mapname/mapname.cfg        (rewritten with local paths)
///   mapname/textures/...       (all referenced texture files)
fn handle_package_map(editor: &editor::EditorState) {
    let map_path = match &editor.current_map_path {
        Some(p) => p.clone(),
        None => {
            eprintln!("Package: no map loaded");
            return;
        }
    };

    let ogz = std::path::Path::new(&map_path);
    let map_name = ogz.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("untitled")
        .to_string();

    let cfg_path = ogz.with_extension("cfg");
    let packages_dir = ogz.parent()
        .and_then(|p| p.parent())
        .unwrap_or_else(|| std::path::Path::new("."));

    // Collect all texture paths from the registry
    let mut tex_files: Vec<String> = Vec::new();
    for slot in &editor.tex_registry.slots {
        for tex in &slot.textures {
            if !tex.path.is_empty() {
                tex_files.push(tex.path.clone());
            }
        }
    }
    tex_files.sort();
    tex_files.dedup();

    // Ask where to save the zip
    let dialog = rfd::FileDialog::new()
        .set_title("Package Map")
        .set_file_name(&format!("{}.zip", map_name))
        .add_filter("ZIP Archive", &["zip"]);

    let zip_path = match dialog.save_file() {
        Some(p) => p,
        None => return,
    };

    // Build the zip
    let file = match std::fs::File::create(&zip_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Failed to create zip: {}", e);
            return;
        }
    };
    let mut zip = zip::ZipWriter::new(file);
    let options = zip::write::FileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);

    // Add the .ogz
    let ogz_data = match std::fs::read(ogz) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Failed to read map file: {}", e);
            return;
        }
    };
    let _ = zip.start_file(format!("{}/{}.ogz", map_name, map_name), options);
    let _ = std::io::Write::write_all(&mut zip, &ogz_data);

    // Build a new .cfg with portable paths and add textures
    let mut new_cfg = String::new();
    let mut copied = 0u32;
    let mut missing = 0u32;

    // Read original cfg to preserve shader/texrotate/texscale etc.
    if cfg_path.exists() {
        let cfg_text = parse_cfg_with_exec(&cfg_path, packages_dir);
        for line in cfg_text.lines() {
            let trimmed = line.trim();
            let parts: Vec<&str> = trimmed.split_whitespace().collect();

            if parts.first() == Some(&"texture") && parts.len() >= 3 {
                // Rewrite texture path to be relative inside the zip
                let tex_type = parts[1];
                let orig_path = parts[2].trim_matches('"');

                // Copy the texture file into the zip
                let full_path = packages_dir.join(orig_path);
                // Use just the filename for the portable path
                let file_name = std::path::Path::new(orig_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(orig_path);
                let zip_tex_path = format!("{}/textures/{}", map_name, file_name);

                if full_path.exists() {
                    if let Ok(data) = std::fs::read(&full_path) {
                        let _ = zip.start_file(&zip_tex_path, options);
                        let _ = std::io::Write::write_all(&mut zip, &data);
                        copied += 1;
                    }
                } else {
                    // Try common extensions
                    let found = try_find_texture(&full_path, packages_dir);
                    if let Some(found_path) = found {
                        if let Ok(data) = std::fs::read(&found_path) {
                            let actual_name = found_path.file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(file_name);
                            let zip_tex_path = format!("{}/textures/{}", map_name, actual_name);
                            let _ = zip.start_file(&zip_tex_path, options);
                            let _ = std::io::Write::write_all(&mut zip, &data);
                            copied += 1;
                        }
                    } else {
                        eprintln!("  texture not found: {}", full_path.display());
                        missing += 1;
                    }
                }

                // Write rewritten texture line with portable path
                new_cfg.push_str(&format!("texture {} \"textures/{}\"\n", tex_type, file_name));
            } else {
                // Pass through all other lines (shader, texrotate, etc.)
                new_cfg.push_str(line);
                new_cfg.push('\n');
            }
        }
    }

    // Add the rewritten .cfg
    let _ = zip.start_file(format!("{}/{}.cfg", map_name, map_name), options);
    let _ = std::io::Write::write_all(&mut zip, new_cfg.as_bytes());

    // Finalize
    match zip.finish() {
        Ok(_) => {
            println!("Packaged map: {} ({} textures copied, {} missing) → {}",
                map_name, copied, missing, zip_path.display());
        }
        Err(e) => eprintln!("Failed to finalize zip: {}", e),
    }
}

/// Try to find a texture file by trying common extensions.
fn try_find_texture(path: &std::path::Path, _packages_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    // Try the path as-is first
    if path.exists() { return Some(path.to_path_buf()); }

    // Try with common image extensions
    let stem = path.with_extension("");
    for ext in &["jpg", "jpeg", "png", "tga", "bmp", "dds"] {
        let p = stem.with_extension(ext);
        if p.exists() { return Some(p); }
    }

    None
}

/// Load map textures from the .cfg file alongside the .ogz.
/// Parses the config, loads JPEG/PNG images, uploads to a GPU texture array.
fn load_map_textures(
    ogz_path: &str,
    editor: &mut editor::EditorState,
    renderer: &mut Renderer,
) {
    use cube_world::load_texture_config;

    let ogz = std::path::Path::new(ogz_path);

    // Find the .cfg file (same name as .ogz)
    let cfg_path = ogz.with_extension("cfg");
    if !cfg_path.exists() {
        println!("No .cfg found at {} — skipping texture load", cfg_path.display());
        return;
    }

    // Find the packages root directory (parent of "base" typically)
    // Sauerbraten layout: .../packages/base/mapname.ogz
    // Textures are at:    .../packages/dg/texture.jpg
    let packages_dir = ogz.parent()
        .and_then(|p| p.parent())
        .unwrap_or_else(|| std::path::Path::new("."));

    println!("Loading textures from: {}", packages_dir.display());
    editor.packages_dir = Some(packages_dir.display().to_string());

    // Read and parse the .cfg — handle `exec` includes
    let cfg_text = parse_cfg_with_exec(&cfg_path, packages_dir);

    // Reset registry and parse
    editor.tex_registry = cube_world::TextureRegistry::new();
    load_texture_config(&mut editor.tex_registry, &cfg_text);

    let num_slots = editor.tex_registry.num_slots();
    println!("Parsed {} texture slots from {}", num_slots, cfg_path.display());

    if num_slots <= 2 { return; } // only sky + default, nothing to load

    // Load images and build texture array layers
    const TEX_SIZE: u32 = 256;
    let mut layers: Vec<Vec<u8>> = Vec::new();
    let mut loaded_count = 0u32;
    let mut failed_count = 0u32;

    for slot_idx in 0..num_slots {
        let slot = &editor.tex_registry.slots[slot_idx];
        let diffuse_path = slot.textures.first().map(|t| t.path.clone()).unwrap_or_default();

        if diffuse_path.is_empty() {
            // No texture path — sky slot gets special pattern, others get fallback
            if slot_idx == 0 {
                layers.push(generate_sky_layer(TEX_SIZE));
            } else {
                layers.push(generate_fallback_layer(TEX_SIZE, slot_idx));
            }
            continue;
        }

        // Resolve the texture path relative to packages dir
        let full_path = packages_dir.join(&diffuse_path);

        match load_and_resize_image(&full_path, TEX_SIZE) {
            Some(rgba) => {
                let layer_idx = layers.len() as u32;
                layers.push(rgba);
                // Update the slot's layer index and mark as loaded
                editor.tex_registry.slots[slot_idx].textures[0].layer = layer_idx;
                editor.tex_registry.slots[slot_idx].textures[0].width = TEX_SIZE;
                editor.tex_registry.slots[slot_idx].textures[0].height = TEX_SIZE;
                editor.tex_registry.slots[slot_idx].loaded = true;
                loaded_count += 1;
            }
            None => {
                // Failed to load — use fallback
                let layer_idx = layers.len() as u32;
                layers.push(generate_fallback_layer(TEX_SIZE, slot_idx));
                editor.tex_registry.slots[slot_idx].textures[0].layer = layer_idx;
                editor.tex_registry.slots[slot_idx].loaded = true; // still mark loaded so it renders
                failed_count += 1;
            }
        }
    }

    println!("Textures loaded: {} ok, {} fallback, {} total layers",
        loaded_count, failed_count, layers.len());

    if !layers.is_empty() {
        renderer.upload_texture_array(TEX_SIZE, &layers);
    }
}

/// Parse a Cube2 .cfg file, recursively processing `exec` directives.
fn parse_cfg_with_exec(cfg_path: &std::path::Path, packages_dir: &std::path::Path) -> String {
    let text = match std::fs::read_to_string(cfg_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to read {}: {}", cfg_path.display(), e);
            return String::new();
        }
    };

    let mut result = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("exec ") || trimmed.starts_with("exec\t") {
            // exec "packages/dg/package.cfg"
            let path_str = trimmed[5..].trim().trim_matches('"');
            // Resolve relative to the sauerbraten root (parent of packages)
            let exec_path = if path_str.starts_with("packages/") {
                packages_dir.join(&path_str["packages/".len()..])
            } else {
                packages_dir.join(path_str)
            };
            if exec_path.exists() {
                let sub = parse_cfg_with_exec(&exec_path, packages_dir);
                result.push_str(&sub);
                result.push('\n');
            } else {
                eprintln!("  exec not found: {}", exec_path.display());
            }
        } else if trimmed == "texturereset" {
            // Skip texturereset — our registry handles slot numbering
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }
    result
}

/// Load an image file and resize to tex_size × tex_size RGBA.
fn load_and_resize_image(path: &std::path::Path, tex_size: u32) -> Option<Vec<u8>> {
    let img = image::open(path).ok()?;
    let resized = img.resize_exact(tex_size, tex_size, image::imageops::FilterType::Triangle);
    let rgba = resized.to_rgba8();
    Some(rgba.into_raw())
}

/// Generate a solid-color fallback texture layer for a missing texture.
/// Generate a distinctive magenta/black diagonal stripe pattern for sky faces.
/// These faces will be removed on export — this makes them visually obvious.
fn generate_sky_layer(tex_size: u32) -> Vec<u8> {
    let npixels = (tex_size * tex_size) as usize;
    let mut data = vec![0u8; npixels * 4];

    for y in 0..tex_size {
        for x in 0..tex_size {
            // Diagonal stripes with "SKY" feel
            let stripe = ((x + y) / 16) % 2 == 0;
            let idx = ((y * tex_size + x) * 4) as usize;
            if stripe {
                data[idx]     = 200; // magenta
                data[idx + 1] = 0;
                data[idx + 2] = 200;
            } else {
                data[idx]     = 30;  // dark
                data[idx + 1] = 0;
                data[idx + 2] = 30;
            }
            data[idx + 3] = 255;
        }
    }
    data
}

fn generate_fallback_layer(tex_size: u32, slot_idx: usize) -> Vec<u8> {
    let npixels = (tex_size * tex_size) as usize;
    let mut data = vec![0u8; npixels * 4];

    // Use golden-ratio hue for distinct colors
    let hue = (slot_idx as f32 * 0.618033988749895) % 1.0;
    let h = hue * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let (r, g, b) = match i % 6 {
        0 => (0.7f32, 0.7 * f, 0.2),
        1 => (0.7 * (1.0 - f), 0.7, 0.2),
        2 => (0.2, 0.7, 0.7 * f),
        3 => (0.2, 0.7 * (1.0 - f), 0.7),
        4 => (0.7 * f, 0.2, 0.7),
        _ => (0.7, 0.2, 0.7 * (1.0 - f)),
    };

    // Checkerboard pattern
    for y in 0..tex_size {
        for x in 0..tex_size {
            let checker = ((x / 32) + (y / 32)) % 2 == 0;
            let scale = if checker { 1.0f32 } else { 0.7 };
            let idx = ((y * tex_size + x) * 4) as usize;
            data[idx]     = (r * scale * 255.0) as u8;
            data[idx + 1] = (g * scale * 255.0) as u8;
            data[idx + 2] = (b * scale * 255.0) as u8;
            data[idx + 3] = 255;
        }
    }
    data
}

fn make_test_world() -> OctreeWorld {
    let world_scale = 6u32;
    let mut root: [Cube; 8] = Default::default();
    for i in 0..8usize {
        let z_high = (i >> 2) & 1 == 1;
        root[i] = if z_high { Cube::empty() } else { Cube::solid() };
    }
    OctreeWorld { root: Box::new(root), world_scale, entities: vec![], ogz_version: 0 }
}
