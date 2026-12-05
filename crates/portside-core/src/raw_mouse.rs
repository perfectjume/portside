//! Lock-free raw mouse bridge shared between `portside-hle` (Win32 `WM_INPUT`
//! HID mouse capture & virtual stick fallback) and `portside-loader` (direct
//! 1:1 raw-mouse camera hook).
//!
//! All state is stored in wait-free atomics so the `gameinput` poll thread,
//! `WM_INPUT` message pump, and title camera threads never contend on a lock.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, Ordering};

/// Default mouse look sensitivity matching `bindings.ini` (`0.135`).
pub const DEFAULT_SENSITIVITY: f32 = 0.135;

/// Accumulated raw HID mouse counts for the direct camera hook (`portside-loader`).
static CAM_DX: AtomicI32 = AtomicI32::new(0);
static CAM_DY: AtomicI32 = AtomicI32::new(0);

/// Accumulated raw HID mouse counts for virtual right-stick emulation (`mnk.rs`),
/// used for Weapon Wheel, Map Pan, Minigames, and fallback camera mode.
static STICK_DX: AtomicI32 = AtomicI32::new(0);
static STICK_DY: AtomicI32 = AtomicI32::new(0);

/// Stored as `f32::to_bits()`.
static SENSITIVITY_BITS: AtomicU32 = AtomicU32::new(DEFAULT_SENSITIVITY.to_bits());

const INVERT_UNSET: u8 = 0;
const INVERT_FALSE: u8 = 1;
const INVERT_TRUE: u8 = 2;

/// Tri-state Y-inversion flag so `PORTSIDE_MOUSE_INVERT_Y=1` is read once on
/// first access unless explicitly overridden via [`set_invert_y`].
static INVERT_Y: AtomicU8 = AtomicU8::new(INVERT_UNSET);

/// True when `mnk::enabled() && focused && !SETTINGS_MENU_OPEN`.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// True when a physical Xbox/PlayStation controller right stick is deflected
/// (`hypot > 0.05`), so the raw-mouse camera hook yields cleanly to hardware sticks.
static HW_PAD_LOOK_ACTIVE: AtomicBool = AtomicBool::new(false);

/// True once `portside-loader`'s direct raw-mouse camera hook is installed.
static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);

/// True once `gameinput::RawInputPump` successfully registered HID raw mouse input.
static RAW_INPUT_READY: AtomicBool = AtomicBool::new(false);

/// Accumulates relative HID mouse counts `(dx, dy)` into both the camera and
/// virtual-stick channels.
#[inline]
pub fn push_delta(dx: i32, dy: i32) {
    if dx != 0 {
        CAM_DX.fetch_add(dx, Ordering::Release);
        STICK_DX.fetch_add(dx, Ordering::Release);
    }
    if dy != 0 {
        CAM_DY.fetch_add(dy, Ordering::Release);
        STICK_DY.fetch_add(dy, Ordering::Release);
    }
}

/// Atomically drains accumulated raw mouse counts for the direct camera hook.
#[inline]
pub fn take_cam_delta() -> (i32, i32) {
    (
        CAM_DX.swap(0, Ordering::AcqRel),
        CAM_DY.swap(0, Ordering::AcqRel),
    )
}

/// Atomically drains accumulated raw mouse counts for virtual right-stick emulation.
#[inline]
pub fn take_stick_delta() -> (i32, i32) {
    (
        STICK_DX.swap(0, Ordering::AcqRel),
        STICK_DY.swap(0, Ordering::AcqRel),
    )
}

/// Atomically discards any queued mouse counts in both channels (used on focus
/// loss, F1 menu open/close, and M&K toggle transitions so no stale jump occurs).
#[inline]
pub fn clear_deltas() {
    let _ = CAM_DX.swap(0, Ordering::AcqRel);
    let _ = CAM_DY.swap(0, Ordering::AcqRel);
    let _ = STICK_DX.swap(0, Ordering::AcqRel);
    let _ = STICK_DY.swap(0, Ordering::AcqRel);
}

/// Updates the shared mouse look sensitivity (non-finite or non-positive values
/// fall back to [`DEFAULT_SENSITIVITY`]).
#[inline]
pub fn set_sensitivity(sens: f32) {
    let valid = if sens.is_finite() && sens > 0.0 {
        sens
    } else {
        DEFAULT_SENSITIVITY
    };
    SENSITIVITY_BITS.store(valid.to_bits(), Ordering::Relaxed);
}

/// Reads the shared mouse look sensitivity, defaulting to `0.135`.
#[inline]
pub fn sensitivity() -> f32 {
    let s = f32::from_bits(SENSITIVITY_BITS.load(Ordering::Relaxed));
    if s.is_finite() && s > 0.0 {
        s
    } else {
        DEFAULT_SENSITIVITY
    }
}

/// Explicitly sets whether vertical mouse look is inverted.
#[inline]
pub fn set_invert_y(invert: bool) {
    INVERT_Y.store(
        if invert { INVERT_TRUE } else { INVERT_FALSE },
        Ordering::Relaxed,
    );
}

/// Returns whether vertical mouse look is inverted. Defaults to `false`, or
/// `true` if `PORTSIDE_MOUSE_INVERT_Y=1` is set in the environment when first
/// queried before any [`set_invert_y`] call.
#[inline]
pub fn invert_y() -> bool {
    match INVERT_Y.load(Ordering::Relaxed) {
        INVERT_TRUE => true,
        INVERT_FALSE => false,
        _ => {
            let env_val = std::env::var_os("PORTSIDE_MOUSE_INVERT_Y").is_some_and(|v| v == "1");
            let encoded = if env_val { INVERT_TRUE } else { INVERT_FALSE };
            match INVERT_Y.compare_exchange(
                INVERT_UNSET,
                encoded,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => env_val,
                Err(actual) => actual == INVERT_TRUE,
            }
        }
    }
}

/// Sets whether mouse look capture is currently active (`mnk::enabled() &&
/// focused && !SETTINGS_MENU_OPEN`).
#[inline]
pub fn set_active(active: bool) {
    ACTIVE.store(active, Ordering::Release);
}

/// Returns whether mouse look capture is currently active.
#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Records whether any physical controller's right stick is actively deflected
/// (`hypot > 0.05`).
#[inline]
pub fn set_hw_pad_look_active(active: bool) {
    HW_PAD_LOOK_ACTIVE.store(active, Ordering::Release);
}

/// Returns whether any physical controller's right stick is currently active.
#[inline]
pub fn hw_pad_look_active() -> bool {
    HW_PAD_LOOK_ACTIVE.load(Ordering::Acquire)
}

/// Records whether `portside-loader`'s direct raw-mouse camera hook is active.
#[inline]
pub fn set_hook_installed(installed: bool) {
    HOOK_INSTALLED.store(installed, Ordering::Release);
}

/// Returns whether `portside-loader`'s direct raw-mouse camera hook is installed.
#[inline]
pub fn hook_installed() -> bool {
    HOOK_INSTALLED.load(Ordering::Acquire)
}

/// Records whether `WM_INPUT` raw mouse registration succeeded.
#[inline]
pub fn set_raw_input_ready(ready: bool) {
    RAW_INPUT_READY.store(ready, Ordering::Release);
}

/// Returns whether `WM_INPUT` raw mouse registration succeeded.
#[inline]
pub fn raw_input_ready() -> bool {
    RAW_INPUT_READY.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes tests mutating process-wide atomics so parallel test threads
    /// cannot observe each other's intermediate state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn push_and_independent_channel_drain_accumulate() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_deltas();

        push_delta(10, -4);
        push_delta(-3, 9);
        push_delta(0, 0);

        // Camera channel drains independently of the virtual-stick channel.
        assert_eq!(take_cam_delta(), (7, 5));
        assert_eq!(take_cam_delta(), (0, 0));

        // Stick channel still holds the accumulated counts plus any new delta.
        push_delta(2, -1);
        assert_eq!(take_stick_delta(), (9, 4));
        assert_eq!(take_stick_delta(), (0, 0));
        assert_eq!(take_cam_delta(), (2, -1));
    }

    #[test]
    fn clear_deltas_resets_both_channels() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_deltas();

        push_delta(42, -17);
        clear_deltas();

        assert_eq!(take_cam_delta(), (0, 0));
        assert_eq!(take_stick_delta(), (0, 0));
    }

    #[test]
    fn sensitivity_round_trips_and_rejects_invalid_values() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = sensitivity();

        set_sensitivity(0.275);
        assert!((sensitivity() - 0.275).abs() < 1e-6);

        for invalid in [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            set_sensitivity(invalid);
            assert!((sensitivity() - DEFAULT_SENSITIVITY).abs() < 1e-6);
        }

        set_sensitivity(saved);
    }

    #[test]
    fn boolean_flags_and_invert_y_round_trip() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        set_active(true);
        assert!(is_active());
        set_active(false);
        assert!(!is_active());

        set_hw_pad_look_active(true);
        assert!(hw_pad_look_active());
        set_hw_pad_look_active(false);
        assert!(!hw_pad_look_active());

        set_hook_installed(true);
        assert!(hook_installed());
        set_hook_installed(false);
        assert!(!hook_installed());

        set_raw_input_ready(true);
        assert!(raw_input_ready());
        set_raw_input_ready(false);
        assert!(!raw_input_ready());

        set_invert_y(true);
        assert!(invert_y());
        set_invert_y(false);
        assert!(!invert_y());
    }
}
