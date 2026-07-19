//! Input Manager — centralized input handling for all devices.
//!
//! Separates raw input events from game/editor logic.
//! Designed for extensibility: keyboard, mouse, gamepad, flight stick, 3D space mouse.
//!
//! Architecture:
//!   winit events → InputManager::handle_*() → InputState updated
//!   Per-frame:    InputManager::flush() → produces InputFrame
//!   Consumers:    FlyCamera, Editor, Game read InputFrame
//!
//! The InputManager does NOT know about cameras, editors, or game logic.
//! It only tracks what buttons are pressed and what the mouse did.

use std::collections::HashSet;
use winit::keyboard::KeyCode;
use winit::event::{ElementState, MouseButton};

/// Maximum plausible magnitude (px) of a single raw mouse-motion event.
///
/// Real relative deltas from a mouse are at most a few tens of pixels per
/// event even during violent flicks. A single event of hundreds of pixels is
/// the signature of absolute-position input being injected into the relative
/// stream (tablet/pen drivers, synthetic cursor warps) and must not become a
/// camera-look jump.
pub const MAX_LOOK_DELTA: f64 = 300.0;

/// Validate a single raw mouse-motion event for camera look.
///
/// Returns `Some((dx, dy))` for plausible relative deltas, `None` for events
/// that must be discarded entirely: non-finite values or any axis exceeding
/// [`MAX_LOOK_DELTA`]. Dropping (rather than clamping) is deliberate — an
/// absolute-position injection carries no usable direction information.
pub fn filter_look_delta(dx: f64, dy: f64) -> Option<(f64, f64)> {
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    if dx.abs() > MAX_LOOK_DELTA || dy.abs() > MAX_LOOK_DELTA {
        return None;
    }
    Some((dx, dy))
}

/// Raw input state — updated by events, read by consumers.
pub struct InputState {
    // Keyboard
    pub keys_held: HashSet<KeyCode>,
    pub keys_pressed: HashSet<KeyCode>,   // just pressed THIS frame (cleared each flush)
    pub keys_released: HashSet<KeyCode>,  // just released THIS frame

    // Modifiers (always tracked, even across focus changes)
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,

    // Mouse buttons
    pub lmb: bool,
    pub rmb: bool,
    pub mmb: bool,
    pub lmb_just_pressed: bool,
    pub lmb_just_released: bool,
    pub rmb_just_pressed: bool,
    pub rmb_just_released: bool,
    pub mmb_just_pressed: bool,
    pub mmb_just_released: bool,

    // Cursor position (physical pixels)
    pub cursor_x: f32,
    pub cursor_y: f32,
    pub cursor_dx: f32,  // delta since last flush
    pub cursor_dy: f32,

    // Raw mouse motion (hardware mickeys, for camera look)
    pub raw_mouse_dx: f64,
    pub raw_mouse_dy: f64,

    // Scroll
    pub scroll_y: f32,  // accumulated since last flush

    // Window
    pub window_w: u32,
    pub window_h: u32,
}

impl InputState {
    pub fn new(w: u32, h: u32) -> Self {
        Self {
            keys_held: HashSet::new(),
            keys_pressed: HashSet::new(),
            keys_released: HashSet::new(),
            shift: false, ctrl: false, alt: false,
            lmb: false, rmb: false, mmb: false,
            lmb_just_pressed: false, lmb_just_released: false,
            rmb_just_pressed: false, rmb_just_released: false,
            mmb_just_pressed: false, mmb_just_released: false,
            cursor_x: 0.0, cursor_y: 0.0,
            cursor_dx: 0.0, cursor_dy: 0.0,
            raw_mouse_dx: 0.0, raw_mouse_dy: 0.0,
            scroll_y: 0.0,
            window_w: w, window_h: h,
        }
    }

    /// Call once per frame AFTER all consumers have read the state.
    /// Clears per-frame deltas and "just pressed/released" flags.
    pub fn flush(&mut self) {
        self.keys_pressed.clear();
        self.keys_released.clear();
        self.lmb_just_pressed = false;
        self.lmb_just_released = false;
        self.rmb_just_pressed = false;
        self.rmb_just_released = false;
        self.mmb_just_pressed = false;
        self.mmb_just_released = false;
        self.cursor_dx = 0.0;
        self.cursor_dy = 0.0;
        self.raw_mouse_dx = 0.0;
        self.raw_mouse_dy = 0.0;
        self.scroll_y = 0.0;
    }

    // ── Event handlers (called from winit event loop) ──

    pub fn handle_key(&mut self, code: KeyCode, state: ElementState) {
        match state {
            ElementState::Pressed => {
                if self.keys_held.insert(code) {
                    self.keys_pressed.insert(code);  // only on first press, not repeat
                }
            }
            ElementState::Released => {
                self.keys_held.remove(&code);
                self.keys_released.insert(code);
            }
        }
        // Track modifiers
        match code {
            KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                self.shift = state == ElementState::Pressed;
            }
            KeyCode::ControlLeft | KeyCode::ControlRight => {
                self.ctrl = state == ElementState::Pressed;
            }
            KeyCode::AltLeft | KeyCode::AltRight => {
                self.alt = state == ElementState::Pressed;
            }
            _ => {}
        }
    }

    /// Route a keyboard event honoring UI (egui) consumption — CUB's
    /// egui-first discipline in one pure helper.
    ///
    /// Presses that the UI swallowed (egui consumed the event, or UI mode is
    /// active) are dropped so typing in a text field can never trigger
    /// editor/game actions. Releases are ALWAYS applied: if a key was pressed
    /// in game mode and released after focus moved into the UI, dropping the
    /// release would leave the key (or a modifier) stuck held forever — the
    /// classic "camera keeps drifting after closing a dialog" bug.
    pub fn handle_key_gated(&mut self, code: KeyCode, state: ElementState, ui_swallowed: bool) {
        if ui_swallowed && state == ElementState::Pressed {
            return;
        }
        self.handle_key(code, state);
    }

    pub fn handle_mouse_button(&mut self, button: MouseButton, state: ElementState) {
        let pressed = state == ElementState::Pressed;
        match button {
            MouseButton::Left => {
                if pressed && !self.lmb { self.lmb_just_pressed = true; }
                if !pressed && self.lmb { self.lmb_just_released = true; }
                self.lmb = pressed;
            }
            MouseButton::Right => {
                if pressed && !self.rmb { self.rmb_just_pressed = true; }
                if !pressed && self.rmb { self.rmb_just_released = true; }
                self.rmb = pressed;
            }
            MouseButton::Middle => {
                if pressed && !self.mmb { self.mmb_just_pressed = true; }
                if !pressed && self.mmb { self.mmb_just_released = true; }
                self.mmb = pressed;
            }
            _ => {}
        }
    }

    pub fn handle_cursor_moved(&mut self, x: f64, y: f64) {
        let new_x = x as f32;
        let new_y = y as f32;
        self.cursor_dx += new_x - self.cursor_x;
        self.cursor_dy += new_y - self.cursor_y;
        self.cursor_x = new_x;
        self.cursor_y = new_y;
    }

    pub fn handle_raw_mouse_motion(&mut self, dx: f64, dy: f64) {
        self.raw_mouse_dx += dx;
        self.raw_mouse_dy += dy;
    }

    pub fn handle_scroll(&mut self, delta_y: f32) {
        self.scroll_y += delta_y;
    }

    /// Discard any accumulated camera-look delta.
    ///
    /// Called on every mouse capture/release transition (Right Alt, focus
    /// loss, click-to-recapture) so motion accumulated before the transition
    /// can never be applied afterwards as a one-shot view jump.
    pub fn clear_look_deltas(&mut self) {
        self.raw_mouse_dx = 0.0;
        self.raw_mouse_dy = 0.0;
    }

    // ── Query helpers ──

    /// Was this key just pressed this frame?
    pub fn just_pressed(&self, code: KeyCode) -> bool {
        self.keys_pressed.contains(&code)
    }

    /// Is this key currently held down?
    pub fn held(&self, code: KeyCode) -> bool {
        self.keys_held.contains(&code)
    }

    /// Was this key just released this frame?
    pub fn just_released(&self, code: KeyCode) -> bool {
        self.keys_released.contains(&code)
    }

    /// Check for a key combo like Ctrl+Z.
    pub fn ctrl_pressed(&self, code: KeyCode) -> bool {
        self.ctrl && self.just_pressed(code)
    }

    /// Check for Alt+key combo.
    pub fn alt_pressed(&self, code: KeyCode) -> bool {
        self.alt && self.just_pressed(code)
    }

    /// WASD movement vector (unit or zero). Only meaningful when consumed for movement.
    pub fn wasd_dir(&self) -> [f32; 3] {
        let mut dir = [0.0f32; 3];
        if self.held(KeyCode::KeyW) { dir[2] -= 1.0; } // forward = -Z
        if self.held(KeyCode::KeyS) { dir[2] += 1.0; } // backward = +Z
        if self.held(KeyCode::KeyA) { dir[0] -= 1.0; } // left = -X
        if self.held(KeyCode::KeyD) { dir[0] += 1.0; } // right = +X
        if self.held(KeyCode::KeyE) || self.held(KeyCode::Space) { dir[1] += 1.0; } // up
        // Q only — Ctrl stays a pure modifier so Ctrl+C/Ctrl+V (Strg on German
        // keyboards) never move the camera.
        if self.held(KeyCode::KeyQ) { dir[1] -= 1.0; } // down
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_passes_ordinary_deltas() {
        assert_eq!(filter_look_delta(3.0, -2.0), Some((3.0, -2.0)));
        assert_eq!(filter_look_delta(0.0, 0.0), Some((0.0, 0.0)));
        assert_eq!(filter_look_delta(-120.5, 87.25), Some((-120.5, 87.25)));
    }

    #[test]
    fn filter_passes_boundary_delta() {
        assert_eq!(
            filter_look_delta(MAX_LOOK_DELTA, -MAX_LOOK_DELTA),
            Some((MAX_LOOK_DELTA, -MAX_LOOK_DELTA))
        );
    }

    #[test]
    fn filter_drops_absolute_injection_spikes() {
        // A single event of hundreds/thousands of px = absolute-position
        // injection (tablet driver, cursor warp). Must be dropped, not clamped.
        assert_eq!(filter_look_delta(MAX_LOOK_DELTA + 1.0, 0.0), None);
        assert_eq!(filter_look_delta(0.0, -(MAX_LOOK_DELTA + 1.0)), None);
        assert_eq!(filter_look_delta(1920.0, 1080.0), None);
        assert_eq!(filter_look_delta(-5000.0, 3.0), None);
    }

    #[test]
    fn filter_drops_non_finite_deltas() {
        assert_eq!(filter_look_delta(f64::NAN, 0.0), None);
        assert_eq!(filter_look_delta(0.0, f64::INFINITY), None);
        assert_eq!(filter_look_delta(f64::NEG_INFINITY, f64::NAN), None);
    }

    #[test]
    fn raw_motion_accumulates_and_flush_resets() {
        let mut inp = InputState::new(800, 600);
        inp.handle_raw_mouse_motion(4.0, -1.0);
        inp.handle_raw_mouse_motion(-1.5, 2.0);
        assert_eq!(inp.raw_mouse_dx, 2.5);
        assert_eq!(inp.raw_mouse_dy, 1.0);
        inp.flush();
        assert_eq!(inp.raw_mouse_dx, 0.0);
        assert_eq!(inp.raw_mouse_dy, 0.0);
    }

    #[test]
    fn key_edges_are_press_triggered_not_held_triggered() {
        let mut inp = InputState::new(800, 600);
        inp.handle_key(KeyCode::KeyF, ElementState::Pressed);
        assert!(inp.just_pressed(KeyCode::KeyF));
        assert!(inp.held(KeyCode::KeyF));
        inp.flush();
        // Still held, but the edge flag must not re-fire on later frames…
        assert!(!inp.just_pressed(KeyCode::KeyF));
        assert!(inp.held(KeyCode::KeyF));
        // …and OS key-repeat Pressed events must not re-arm the edge.
        inp.handle_key(KeyCode::KeyF, ElementState::Pressed);
        assert!(!inp.just_pressed(KeyCode::KeyF));
        inp.handle_key(KeyCode::KeyF, ElementState::Released);
        assert!(inp.just_released(KeyCode::KeyF));
        assert!(!inp.held(KeyCode::KeyF));
    }

    #[test]
    fn gated_press_is_dropped_while_ui_owns_keyboard() {
        let mut inp = InputState::new(800, 600);
        inp.handle_key_gated(KeyCode::KeyW, ElementState::Pressed, true);
        assert!(!inp.held(KeyCode::KeyW));
        assert!(!inp.just_pressed(KeyCode::KeyW));
        // Ungated press still works.
        inp.handle_key_gated(KeyCode::KeyW, ElementState::Pressed, false);
        assert!(inp.held(KeyCode::KeyW));
        assert!(inp.just_pressed(KeyCode::KeyW));
    }

    #[test]
    fn gated_release_always_applies_so_keys_cannot_stick() {
        // Press W in game mode, then move focus into the UI and release:
        // the release must clear the held state even though the UI
        // swallowed the event.
        let mut inp = InputState::new(800, 600);
        inp.handle_key_gated(KeyCode::KeyW, ElementState::Pressed, false);
        inp.flush();
        inp.handle_key_gated(KeyCode::KeyW, ElementState::Released, true);
        assert!(!inp.held(KeyCode::KeyW));
    }

    #[test]
    fn gated_release_clears_stuck_modifiers() {
        let mut inp = InputState::new(800, 600);
        inp.handle_key_gated(KeyCode::ShiftLeft, ElementState::Pressed, false);
        assert!(inp.shift);
        inp.handle_key_gated(KeyCode::ShiftLeft, ElementState::Released, true);
        assert!(!inp.shift);
    }

    #[test]
    fn clear_look_deltas_discards_pending_motion() {
        // Capture/release transition: motion accumulated beforehand must not
        // survive into the next captured frame as a one-shot view jump.
        let mut inp = InputState::new(800, 600);
        inp.handle_raw_mouse_motion(250.0, 180.0);
        inp.clear_look_deltas();
        assert_eq!(inp.raw_mouse_dx, 0.0);
        assert_eq!(inp.raw_mouse_dy, 0.0);
        // Other per-frame state is untouched.
        inp.handle_scroll(1.0);
        inp.clear_look_deltas();
        assert_eq!(inp.scroll_y, 1.0);
    }
}
