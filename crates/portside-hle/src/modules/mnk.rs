use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};
use std::cell::Cell;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use portside_core::raw_mouse;
use portside_loader::mnk_bindings::{MnkBindings, pad_bits};
use windows_sys::Win32::{
    Foundation::{HWND, POINT, RECT},
    UI::WindowsAndMessaging as wm,
};

// Compile-time guarantee that `portside_core::mnk_bindings::pad_bits` matches
// `gameinput.rs`'s button bitmask layout exactly.
const _: () = {
    assert!(pad_bits::MENU == MENU);
    assert!(pad_bits::VIEW == VIEW);
    assert!(pad_bits::A == A);
    assert!(pad_bits::B == B);
    assert!(pad_bits::X == X);
    assert!(pad_bits::Y == Y);
    assert!(pad_bits::UP == UP);
    assert!(pad_bits::DOWN == DOWN);
    assert!(pad_bits::LEFT == LEFT);
    assert!(pad_bits::RIGHT == RIGHT);
    assert!(pad_bits::LEFT_SHOULDER == LEFT_SHOULDER);
    assert!(pad_bits::RIGHT_SHOULDER == RIGHT_SHOULDER);
    assert!(pad_bits::LEFT_STICK == LEFT_STICK);
    assert!(pad_bits::RIGHT_STICK == RIGHT_STICK);
};

type Bindings = MnkBindings;

#[cfg(test)]
fn parse(file: &str) -> Result<Bindings, String> {
    MnkBindings::parse(file)
}

fn load() -> Result<Option<Bindings>, String> {
    MnkBindings::load_from_env()
}

/// Cached version and enabled flag so `enabled()` and disabled `config()` skip the mutex.
static MNK_VER: AtomicU64 = AtomicU64::new(u64::MAX);
static MNK_ENABLED: AtomicBool = AtomicBool::new(false);

/// The bindings, read again each time F1's KEY BINDINGS wrote the file or toggled
/// MOUSE AND KEYBOARD (`portside_gpu::MNK_BINDINGS_CHANGED`); a file that temporarily
/// fails to read keeps the previous valid bindings.
fn config() -> Option<Arc<Bindings>> {
    static CONFIG: Mutex<(u32, Option<Option<Arc<Bindings>>>)> = Mutex::new((0, None));
    let changed = portside_gpu::MNK_BINDINGS_CHANGED.load(Relaxed);
    let ver = u64::from(changed);
    if MNK_VER.load(Acquire) == ver && !MNK_ENABLED.load(Relaxed) {
        return None;
    }
    let mut c = CONFIG.lock().unwrap_or_else(|e| e.into_inner());
    match &c.1 {
        None => {
            let loaded = match load() {
                Ok(b) => {
                    if let Some(ref b) = b {
                        raw_mouse::set_sensitivity(b.sensitivity);
                    }
                    b.map(Arc::new)
                }
                Err(e) => {
                    eprintln!("Mouse and keyboard disabled: {e}");
                    None
                }
            };
            *c = (changed, Some(loaded));
        }
        Some(prev) if c.0 != changed => {
            let had_prev = prev.is_some();
            c.0 = changed;
            match load() {
                Ok(None) => c.1 = Some(None),
                Ok(Some(b)) => {
                    raw_mouse::set_sensitivity(b.sensitivity);
                    c.1 = Some(Some(Arc::new(b)));
                }
                Err(e) => {
                    if had_prev {
                        eprintln!("Mouse and keyboard reload failed (keeping previous): {e}");
                    } else {
                        eprintln!("Mouse and keyboard disabled: {e}");
                    }
                }
            }
        }
        _ => {}
    }
    let active = c.1.as_ref().is_some_and(Option::is_some);
    MNK_ENABLED.store(active, Release);
    MNK_VER.store(ver, Release);
    c.1.clone().flatten()
}

pub(crate) fn enabled() -> bool {
    let changed = portside_gpu::MNK_BINDINGS_CHANGED.load(Relaxed);
    if MNK_VER.load(Acquire) == u64::from(changed) {
        return MNK_ENABLED.load(Relaxed);
    }
    config().is_some()
}

/// Release decay cutoff: eliminates the old 40 ms drift tail while bridging a
/// single 125 Hz HID interval and keeping Weapon Wheel radial selection steady.
const STOP_CUTOFF: Duration = Duration::from_millis(8);

static CURSOR_CONFINED: AtomicBool = AtomicBool::new(false);
static CURSOR_HIDDEN: AtomicBool = AtomicBool::new(false);

std::thread_local! {
    static THREAD_CURSOR_HIDES: Cell<u32> = const { Cell::new(0) };
}

fn hide_cursor_if_needed() {
    // Only adjust `ShowCursor` once `RawInputPump` is active on the dedicated
    // poll thread so decrements/increments remain balanced on one thread queue.
    if !raw_mouse::raw_input_ready() {
        return;
    }
    if !CURSOR_HIDDEN.swap(true, AcqRel) {
        THREAD_CURSOR_HIDES.with(|c| {
            // SAFETY: balanced 1:1 with `restore_cursor_if_hidden()` on this thread.
            let _ = unsafe { wm::ShowCursor(0) };
            c.set(c.get().saturating_add(1));
        });
    }
}

fn restore_cursor_if_hidden() {
    if CURSOR_HIDDEN.swap(false, AcqRel) {
        THREAD_CURSOR_HIDES.with(|c| {
            let n = c.replace(0);
            for _ in 0..n {
                // SAFETY: restores the exact `ShowCursor(0)` decrements made on this thread.
                let _ = unsafe { wm::ShowCursor(1) };
            }
        });
    }
}

/// Confines the OS cursor to the 1×1 center pixel of `hwnd`'s client rect.
///
/// Because `WM_INPUT` relative HID counts (`lLastX`/`lLastY`) arrive directly
/// from the mouse driver before cursor clipping, raw look stays 100% uncapped
/// while mouse clicks always land cleanly inside the game window.
fn confine_cursor_to_center(hwnd: HWND) -> bool {
    let mut rect = RECT::default();
    // SAFETY: `rect` is a valid stack out-parameter; `hwnd` is our foreground window.
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 || rect.right <= 0 || rect.bottom <= 0 {
            return false;
        }
        let mut center = POINT {
            x: rect.right / 2,
            y: rect.bottom / 2,
        };
        if windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut center) == 0
            || wm::GetForegroundWindow() != hwnd
        {
            return false;
        }
        let clip = RECT {
            left: center.x,
            top: center.y,
            right: center.x + 1,
            bottom: center.y + 1,
        };
        if wm::ClipCursor(&clip) == 0 {
            return false;
        }
        CURSOR_CONFINED.store(true, Release);
        true
    }
}

fn release_cursor_confinement() {
    CURSOR_CONFINED.store(false, Release);
    // SAFETY: passing null releases any process cursor confinement.
    unsafe {
        let _ = wm::ClipCursor(std::ptr::null());
    }
}

#[derive(Default)]
struct Mouse {
    window: usize,
    velocity: [f32; 2],
    stick: [f32; 2],
    last: Option<Instant>,
    last_motion: Option<Instant>,
    last_clip_refresh: Option<Instant>,
    centered: bool,
    confined: bool,
    was_active: bool,
}

impl Drop for Mouse {
    fn drop(&mut self) {
        if self.confined {
            release_cursor_confinement();
            restore_cursor_if_hidden();
            self.confined = false;
        }
        if self.was_active {
            raw_mouse::set_active(false);
            raw_mouse::clear_deltas();
            self.was_active = false;
        }
    }
}

fn mouse() -> std::sync::MutexGuard<'static, Mouse> {
    static STATE: OnceLock<Mutex<Mouse>> = OnceLock::new();
    STATE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// Fallback cursor displacement sampler used only when `WM_INPUT` raw mouse is unavailable.
fn recenter(hwnd: HWND) -> Option<[i32; 2]> {
    let mut rect = RECT::default();
    let mut cursor = POINT::default();
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 || rect.right <= 0 || rect.bottom <= 0 {
            return None;
        }
        let mut center = POINT {
            x: rect.right / 2,
            y: rect.bottom / 2,
        };
        if windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut center) == 0
            || wm::GetCursorPos(&mut cursor) == 0
            || wm::GetForegroundWindow() != hwnd
        {
            return None;
        }
        let delta = [cursor.x - center.x, cursor.y - center.y];
        if delta != [0, 0] && wm::SetCursorPos(center.x, center.y) == 0 {
            return None;
        }
        Some(delta)
    }
}

impl Mouse {
    /// Transitions mouse capture off (F1 opened, Alt-Tab, or M&K disabled),
    /// releasing `ClipCursor`, restoring cursor visibility, and clearing deltas.
    fn deactivate(&mut self) {
        if self.was_active || raw_mouse::is_active() {
            raw_mouse::set_active(false);
            raw_mouse::clear_deltas();
        }
        if self.confined || CURSOR_CONFINED.load(Acquire) {
            release_cursor_confinement();
        }
        restore_cursor_if_hidden();
        self.window = 0;
        self.velocity = [0.0; 2];
        self.stick = [0.0; 2];
        self.last = None;
        self.last_motion = None;
        self.last_clip_refresh = None;
        self.centered = false;
        self.confined = false;
        self.was_active = false;
    }

    #[cfg(test)]
    fn update_look(&mut self, delta: [i32; 2], now: Instant, elapsed: Duration, sensitivity: f32) {
        self.update_look_with(delta, now, elapsed, sensitivity, false, false);
    }

    fn update_look_with(
        &mut self,
        delta: [i32; 2],
        now: Instant,
        elapsed: Duration,
        sensitivity: f32,
        hook_installed: bool,
        invert_y: bool,
    ) {
        let seconds = elapsed.as_secs_f32().max(1e-4);
        if delta != [0, 0] {
            self.last_motion = Some(now);
            let y_sign = if invert_y { 1.0 } else { -1.0 };
            // Direct zero-smoothing velocity response (no 20 ms ramp-up lag):
            // `sensitivity` is defined per count over an 8 ms reference interval, so
            // dividing by `seconds` stays rate-independent at 125–1000 Hz.
            self.velocity = [
                delta[0] as f32 * sensitivity * 0.008 / seconds,
                delta[1] as f32 * y_sign * sensitivity * 0.008 / seconds,
            ];
        } else {
            // Instant hard stop past `STOP_CUTOFF` (<= 8 ms vs the old 40 ms drift tail).
            if self
                .last_motion
                .is_none_or(|t| now.duration_since(t) > STOP_CUTOFF)
            {
                self.velocity = [0.0; 2];
                self.stick = [0.0; 2];
                return;
            }
            // Brief decay only during the <= 8 ms window: ~7 ms when the direct camera
            // hook drives primary look (smooth Weapon Wheel selection) and ~4 ms in
            // fallback stick-camera mode for crisp stops.
            let decay_tau = if hook_installed { 0.007 } else { 0.004 };
            let decay = (-seconds / decay_tau).exp();
            self.velocity = self.velocity.map(|v| v * decay);
        }

        let length = self.velocity[0].hypot(self.velocity[1]);
        if length <= 0.001 {
            self.velocity = [0.0; 2];
            self.stick = [0.0; 2];
        } else {
            // Map small movements beyond the controller dead zone, retaining direction.
            let gain = (0.24 + 0.76 * length.min(1.0)) / length;
            self.stick = self.velocity.map(|v| v * gain);
        }
    }
}

pub(super) fn sample() -> Option<PadState> {
    let Some(b) = config() else {
        if raw_mouse::is_active() || CURSOR_CONFINED.load(Acquire) || CURSOR_HIDDEN.load(Acquire) {
            let mut m = mouse();
            m.deactivate();
        }
        return None;
    };
    let mut m = mouse();
    // F1 open: release confinement, restore cursor, clear deltas, and pass no input to the game.
    if portside_gpu::SETTINGS_MENU_OPEN.load(Relaxed) {
        m.deactivate();
        return Some(PadState::default());
    }
    // SAFETY: plain Win32 foreground window query.
    let hwnd = unsafe { wm::GetForegroundWindow() };
    let mut pid = 0;
    // SAFETY: `pid` is a valid stack out-parameter.
    unsafe { wm::GetWindowThreadProcessId(hwnd, &mut pid) };
    // Scripted keys (a benchmark driver, `PORTSIDE_KEYS_FILE`) press their bound buttons and
    // move the sticks they are bound to with or without focus (the window may even be off
    // the screen); a real key still needs the game's window in front.
    let scripted = super::scripted_keys();
    if hwnd.is_null() || pid != std::process::id() {
        m.deactivate();
        let held = |vk: u8| scripted.contains(&vk);
        let axes = b
            .axes
            .each_ref()
            .map(|keys| u8::from(keys.iter().copied().any(held)) as f32);
        return Some(PadState {
            buttons: b
                .buttons
                .iter()
                .filter(|(vk, _)| held(*vk))
                .fold(0, |v, (_, bit)| v | bit),
            left_trigger: axes[0],
            right_trigger: axes[1],
            left_x: axes[3] - axes[2],
            left_y: axes[5] - axes[4],
            ..PadState::default()
        });
    }
    if m.window != hwnd as usize {
        m.window = hwnd as usize;
        m.velocity = [0.0; 2];
        m.stick = [0.0; 2];
        m.last = None;
        m.last_motion = None;
        m.last_clip_refresh = None;
        m.centered = false;
        raw_mouse::clear_deltas();
    }
    if !m.was_active {
        // Clear stale deltas BEFORE activating accumulation so focus/menu return never jumps.
        raw_mouse::clear_deltas();
        raw_mouse::set_active(true);
        m.was_active = true;
    }

    let now = Instant::now();
    let raw_ready = raw_mouse::raw_input_ready();
    if raw_ready {
        let need_clip = !m.confined
            || m.last_clip_refresh
                .is_none_or(|t| now.duration_since(t) >= Duration::from_millis(250));
        if need_clip && confine_cursor_to_center(hwnd) {
            m.confined = true;
            m.last_clip_refresh = Some(now);
            hide_cursor_if_needed();
        }
    } else if m.confined {
        release_cursor_confinement();
        restore_cursor_if_hidden();
        m.confined = false;
        m.last_clip_refresh = None;
    }

    // 500 Hz (2 ms) sampling avoids stair-stepping at high frame rates while
    // keeping `update_look_with` rate-independent across HID polling rates.
    let elapsed = m
        .last
        .map_or(Duration::from_millis(2), |last| now.duration_since(last));
    if elapsed >= Duration::from_millis(2) {
        let delta = if raw_ready {
            let (dx, dy) = raw_mouse::take_stick_delta();
            [dx, dy]
        } else {
            if elapsed > Duration::from_millis(250) {
                m.centered = false;
            }
            let displacement = recenter(hwnd);
            let d = if m.centered {
                displacement.unwrap_or_default()
            } else {
                [0, 0]
            };
            m.centered = displacement.is_some();
            d
        };
        // Just after the F1 menu closed, what the mouse did there is not the game's.
        let delta = if crate::modules::lifecycle::mouse_quiet() { [0, 0] } else { delta };
        m.update_look_with(
            delta,
            now,
            elapsed,
            b.sensitivity,
            raw_mouse::hook_installed(),
            raw_mouse::invert_y(),
        );
        m.last = Some(now);
    }
    // Just after the F1 menu closed, its mouse buttons are not the game's (a click that closed it).
    let quiet = crate::modules::lifecycle::mouse_quiet();
    let held = |vk: u8| {
        let mouse_button = matches!(vk, 0x01 | 0x02 | 0x04 | 0x05 | 0x06);
        (!(quiet && mouse_button) && super::is_key_down(vk)) || scripted.contains(&vk)
    };
    let axes = b
        .axes
        .each_ref()
        .map(|keys| u8::from(keys.iter().copied().any(held)) as f32);
    Some(PadState {
        buttons: b
            .buttons
            .iter()
            .filter(|(vk, _)| held(*vk))
            .fold(0, |v, (_, bit)| v | bit),
        left_trigger: axes[0],
        right_trigger: axes[1],
        left_x: axes[3] - axes[2],
        left_y: axes[5] - axes[4],
        right_x: m.stick[0],
        right_y: m.stick[1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuous_motion_and_release() {
        let mut m = Mouse::default();
        let start = Instant::now();
        let dt = Duration::from_millis(8);
        m.update_look([1, 0], start, dt, 0.135);
        assert!(m.stick[0] > 0.24);
        for i in 1..12 {
            m.update_look([20, -20], start + dt * i, dt, 0.135);
        }
        assert!((m.stick[0] - m.stick[1]).abs() < 0.001);
        assert!((m.stick[0].hypot(m.stick[1]) - 1.0).abs() < 0.001);
        m.update_look([0, 0], start + dt * 12, dt, 0.135);
        assert!(m.stick[0] > 0.0);
        m.update_look([0, 0], start + dt * 17, dt, 0.135);
        assert_eq!(m.stick, [0.0; 2]);
    }

    #[test]
    fn rate_independent_sensitivity_matches_at_2ms_and_8ms() {
        let start = Instant::now();
        // Constant 500 px/s motion: 4 px every 8 ms vs 1 px every 2 ms.
        let mut m8 = Mouse::default();
        let dt8 = Duration::from_millis(8);
        for i in 0..10 {
            m8.update_look([4, 0], start + dt8 * i, dt8, 0.135);
        }
        let mut m2 = Mouse::default();
        let dt2 = Duration::from_millis(2);
        for i in 0..40 {
            m2.update_look([1, 0], start + dt2 * i, dt2, 0.135);
        }
        assert!(
            (m8.velocity[0] - m2.velocity[0]).abs() < 1e-4,
            "8ms={} vs 2ms={}",
            m8.velocity[0],
            m2.velocity[0]
        );
        assert!(
            (m8.stick[0] - m2.stick[0]).abs() < 1e-4,
            "8ms stick={} vs 2ms stick={}",
            m8.stick[0],
            m2.stick[0]
        );
        // Zero elapsed duration must never produce NaN or infinity.
        let mut m0 = Mouse::default();
        m0.update_look([1, 0], start, Duration::ZERO, 0.135);
        assert!(m0.stick[0].is_finite() && m0.stick[1].is_finite());
    }

    #[test]
    fn zero_smoothing_and_no_40ms_drift_tail() {
        let start = Instant::now();
        let dt = Duration::from_millis(2);
        for hook_installed in [false, true] {
            let mut m = Mouse::default();
            // Instant first-tick response (no 20 ms low-pass ramp-up):
            // 1 count over 2 ms at sens 0.135 => velocity = 0.54 immediately.
            m.update_look_with([1, 0], start, dt, 0.135, hook_installed, false);
            assert!(
                (m.velocity[0] - 0.54).abs() < 1e-4,
                "hook={hook_installed} v0={}",
                m.velocity[0]
            );
            // At 10 ms after last motion (> 8 ms cutoff), stick must be completely
            // zeroed instead of drifting for 40 ms.
            m.update_look_with(
                [0, 0],
                start + Duration::from_millis(10),
                dt,
                0.135,
                hook_installed,
                false,
            );
            assert_eq!(m.velocity, [0.0; 2], "hook={hook_installed}");
            assert_eq!(m.stick, [0.0; 2], "hook={hook_installed}");
        }

        // Y-inversion flips vertical stick direction cleanly.
        let mut normal = Mouse::default();
        normal.update_look_with([0, -4], start, Duration::from_millis(8), 0.135, false, false);
        let mut inverted = Mouse::default();
        inverted.update_look_with([0, -4], start, Duration::from_millis(8), 0.135, false, true);
        assert!(normal.stick[1] > 0.0);
        assert!((normal.stick[1] + inverted.stick[1]).abs() < 1e-5);
    }

    #[test]
    fn raw_mouse_stick_delta_drain_and_clear() {
        raw_mouse::clear_deltas();
        raw_mouse::push_delta(6, -3);
        raw_mouse::push_delta(4, -2);
        let (dx, dy) = raw_mouse::take_stick_delta();
        assert_eq!((dx, dy), (10, -5));
        assert_eq!(raw_mouse::take_stick_delta(), (0, 0));

        let mut m = Mouse::default();
        let start = Instant::now();
        m.update_look_with([dx, dy], start, Duration::from_millis(8), 0.135, true, false);
        assert!(m.stick[0] > 0.0 && m.stick[1] > 0.0);

        // Clearing deltas drops any queued counts before resume (zero jump).
        raw_mouse::push_delta(25, 25);
        raw_mouse::clear_deltas();
        assert_eq!(raw_mouse::take_stick_delta(), (0, 0));
        assert_eq!(raw_mouse::take_cam_delta(), (0, 0));
    }

    #[test]
    fn shipped_profile_maps_triggers_and_vehicle() {
        let b = parse(include_str!("../../../../bindings.ini")).unwrap();
        assert_eq!(b.axes[1], [1]);
        assert_eq!(b.axes[0], [2]);
        assert!(b.buttons.contains(&(b'F', Y)));
        assert!(b.buttons.contains(&(b'E', RIGHT)));
        assert!(b.buttons.contains(&(39, RIGHT)));
        assert!(b.buttons.contains(&(b'C', RIGHT_STICK)));
        assert!(b.buttons.contains(&(4, RIGHT_STICK)));
        assert!(b.buttons.contains(&(18, DOWN)));
        assert!(b.buttons.contains(&(40, DOWN)));
        assert!(b.buttons.contains(&(16, A)));
        assert!(b.buttons.contains(&(13, A)));
        assert!(b.buttons.contains(&(b'R', B)));
        assert!(b.buttons.contains(&(8, B)));
        assert!(b.buttons.contains(&(32, X)));
        assert!(b.buttons.contains(&(9, LEFT_SHOULDER)));
        assert!(b.buttons.contains(&(b'Q', RIGHT_SHOULDER)));
        assert!(b.buttons.contains(&(17, LEFT_STICK)));
        assert!(b.buttons.contains(&(27, MENU)));
        assert!(b.buttons.contains(&(b'V', VIEW)));
        assert!(b.buttons.contains(&(38, UP)));
        assert!(b.buttons.contains(&(37, LEFT)));
        assert!(parse("RT=NotAKey").is_err());
    }
}
