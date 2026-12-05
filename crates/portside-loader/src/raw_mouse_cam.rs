//! Direct 1:1 raw-mouse camera injection for `game_scarlett_master.exe`
//! (Series X retail build `1.0.2.1`).
//!
//! Instead of feeding mouse motion through a virtual right-stick emulation
//! (which inherits analog deadzones, ramp-up curves, and deceleration drift),
//! this module hooks the title's camera look evaluators directly at load time:
//!
//! 1. **Primary (`LookAroundCalc::Update` at `+0x0e4e_680`)**:
//!    - Redirects the direct 5-byte `call rel32` in `LookAroundObj::Update`
//!      (`+0x0e4e_4fa`, verified via 32-byte BLAKE3 window at `+0x0e4e_4ea`)
//!      through a nearby (`±1.5 GiB`) 12-byte `mov rax, imm64; jmp rax` relay.
//!    - Redirects two verified `.rdata` vtable slots (`+0x065b_65a0`,
//!      `+0x065c_0cd0`) directly to the Rust hook after confirming each slot
//!      currently holds `base + 0x0e4e_680`.
//!    - Always executes the original `LookAroundCalc::Update` first, then
//!      replaces the `[yaw, pitch]` radian output at `*(calc + 0x40)` with
//!      exact 1:1 frame-rate-independent raw mouse radians while zeroing the
//!      controller velocity tail (`calc + 0x84..=0x8C`) and updating `raw_mag`
//!      (`calc + 0x80`) so auto-centering pauses during mouse look.
//!    - Leaves cutscenes/menus/scripts (`*(calc + 0x0C) == 0`), unfocused
//!      windows (`!raw_mouse::is_active()`), and hardware gamepad look
//!      (`raw_mouse::hw_pad_look_active()`) 100% untouched.
//! 2. **Secondary (`+0x04a2_0480`, mounted/cinematic/alternate cameras)**:
//!    - Redirects three verified 5-byte `call rel32` sites (`+0x04a2_0451`,
//!      `+0x04a2_0826`, `+0x04a2_08b9`) through a second 12-byte relay in the
//!      same sealed RX relay page.
//!    - If secondary verification fails on another build, logs a warning and
//!      keeps the primary hook active.
//!
//! Every patched site is verified before any memory write by retail build
//! BLAKE3 hash, 32-byte `.text` BLAKE3 window/prologue hashes, `E8 rel32`
//! target decoding, and exact vtable slot pointer equality. Zero proprietary
//! game bytes are embedded in this module.

use std::fmt;
#[cfg(any(windows, test))]
use std::ffi::c_void;
#[cfg(any(windows, test))]
use std::sync::Mutex;

/// Supported retail build BLAKE3 hash (`game_scarlett_master.exe` 1.0.2.1).
pub use crate::mnk_ui::RETAIL_BUILD;

/// Default radians-per-mouse-count multiplier applied to
/// `portside_core::raw_mouse::sensitivity()`.
pub const DEFAULT_RAD_PER_COUNT_SCALE: f32 = 0.005;

/// Verified `LookAroundCalc` field offsets (retail build `1.0.2.1`).
pub const LOOK_AROUND_CONFIG_COUNT_OFFSET: usize = 0x0C;
pub const LOOK_AROUND_OUT_PTR_OFFSET: usize = 0x40;
pub const LOOK_AROUND_RAW_MAG_OFFSET: usize = 0x80;
pub const LOOK_AROUND_VEL_OFFSETS: [usize; 3] = [0x84, 0x88, 0x8C];

/// Verified primary call site (`LookAroundObj::Update` -> `LookAroundCalc::Update`).
pub const PRIMARY_CALL_WINDOW_RVA: usize = 0x0e4e_4ea;
pub const PRIMARY_CALL_WINDOW_LEN: usize = 32;
pub const PRIMARY_CALL_WINDOW_HASH: &str =
    "9b9d2c77d0ddb924fe4c491af378374449fcd99981b4d3ac48198d806dc6ff8f";
pub const PRIMARY_CALL_OFFSET: usize = 0x10;
pub const PRIMARY_CALL_RVA: usize = PRIMARY_CALL_WINDOW_RVA + PRIMARY_CALL_OFFSET;

/// Verified primary target (`LookAroundCalc::Update`) prologue.
pub const PRIMARY_TARGET_RVA: usize = 0x0e4e_680;
pub const PRIMARY_TARGET_PROLOGUE_LEN: usize = 32;
pub const PRIMARY_TARGET_PROLOGUE_HASH: &str =
    "46e07fc32edbc9a735729a3c921b3992c67e989487712e321bd61d67fe9f3be3";

/// Verified `.rdata` vtable slots pointing to `base + PRIMARY_TARGET_RVA`.
pub const PRIMARY_VTABLE_SLOTS: [usize; 2] = [0x065b_65a0, 0x065c_0cd0];

/// Verified secondary look target (mounted/cinematic/alternate cameras).
pub const SECONDARY_TARGET_RVA: usize = 0x04a2_0480;
pub const SECONDARY_TARGET_PROLOGUE_LEN: usize = 32;
pub const SECONDARY_TARGET_PROLOGUE_HASH: &str =
    "e34b0baf8d08d67954fae87195337b3fa22ba9aebe7932acaa3d29d6ee215ef5";

/// Describes a 5-byte `E8 rel32` call site verified by a surrounding BLAKE3 window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallSiteSpec {
    pub window_rva: usize,
    pub window_len: usize,
    pub window_hash: &'static str,
    pub call_offset: usize,
}

impl CallSiteSpec {
    /// Image RVA of the 5-byte `call rel32` instruction.
    pub const fn call_rva(&self) -> usize {
        self.window_rva + self.call_offset
    }
}

/// Primary `LookAroundObj::Update` -> `LookAroundCalc::Update` call site spec.
pub const PRIMARY_CALL_SITE: CallSiteSpec = CallSiteSpec {
    window_rva: PRIMARY_CALL_WINDOW_RVA,
    window_len: PRIMARY_CALL_WINDOW_LEN,
    window_hash: PRIMARY_CALL_WINDOW_HASH,
    call_offset: PRIMARY_CALL_OFFSET,
};

/// Three verified call sites targeting `SECONDARY_TARGET_RVA` (`0x04a2_0480`).
pub const SECONDARY_CALL_SITES: [CallSiteSpec; 3] = [
    CallSiteSpec {
        window_rva: 0x04a2_0446,
        window_len: 32,
        window_hash: "60d69eb28d29b9796f0effe4014905a33b900e84e4ef292c02e3a3556277e96e",
        call_offset: 0x0b, // call at 0x04a2_0451
    },
    CallSiteSpec {
        window_rva: 0x04a2_081c,
        window_len: 32,
        window_hash: "247bde7105d9c17c78f0ef6af1697ea782cd46464ab4d9b7a9451a4bebce729c",
        call_offset: 0x0a, // call at 0x04a2_0826
    },
    CallSiteSpec {
        window_rva: 0x04a2_08b0,
        window_len: 32,
        window_hash: "e9989e143c6978f349d01d51fbe9ffa256a9327ebe14b0bc8a1031ee154d5361",
        call_offset: 0x09, // call at 0x04a2_08b9
    },
];

/// Outcome of attempting to install the direct raw-mouse camera hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallStatus {
    /// Primary `LookAroundCalc::Update` hook was verified and installed.
    Installed {
        vtable_slots: usize,
        secondary_sites: usize,
    },
    /// Build hash did not match the verified retail executable.
    UnsupportedBuild,
    /// One or more required `.text` sites failed BLAKE3 or decode verification.
    SiteMismatch(&'static str),
    /// Nearby relay allocation or memory protection failed.
    ProtectFailed(&'static str),
    /// Non-Windows target (no-op).
    UnsupportedPlatform,
}

impl fmt::Display for InstallStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Installed {
                vtable_slots,
                secondary_sites,
            } => write!(
                f,
                "on (1:1 raw mouse; primary + {vtable_slots} vtable slot(s) + {secondary_sites} secondary site(s))"
            ),
            Self::UnsupportedBuild => write!(f, "skipped (unsupported build)"),
            Self::SiteMismatch(why) => write!(f, "skipped ({why})"),
            Self::ProtectFailed(why) => write!(f, "not installed ({why})"),
            Self::UnsupportedPlatform => write!(f, "skipped (non-Windows)"),
        }
    }
}

/// Decides whether direct raw-mouse camera hooks should be installed based on
/// environment variables:
/// - `PORTSIDE_RAW_MOUSE_CAM` = `"0"` / `"off"` / `"false"` -> `false`
/// - `PORTSIDE_RAW_MOUSE_CAM` = `"1"` / `"on"` / `"true"` -> `true`
/// - unset / empty -> auto-enabled whenever `PORTSIDE_MNK=1` or
///   `PORTSIDE_MNK_BINDINGS` is non-empty, and disabled when `PORTSIDE_MNK=0`.
pub fn should_enable() -> bool {
    let raw_mouse_cam = std::env::var("PORTSIDE_RAW_MOUSE_CAM").ok();
    let mnk = std::env::var("PORTSIDE_MNK").ok();
    let bindings = std::env::var("PORTSIDE_MNK_BINDINGS").ok();
    should_enable_with(
        raw_mouse_cam.as_deref(),
        mnk.as_deref(),
        bindings.as_deref(),
    )
}

/// Pure helper backing [`should_enable`] for deterministic unit testing.
pub fn should_enable_with(
    raw_mouse_cam: Option<&str>,
    mnk: Option<&str>,
    bindings: Option<&str>,
) -> bool {
    if let Some(val) = raw_mouse_cam.map(str::trim).filter(|s| !s.is_empty()) {
        if val.eq_ignore_ascii_case("0")
            || val.eq_ignore_ascii_case("off")
            || val.eq_ignore_ascii_case("false")
        {
            return false;
        }
        if val.eq_ignore_ascii_case("1")
            || val.eq_ignore_ascii_case("on")
            || val.eq_ignore_ascii_case("true")
        {
            return true;
        }
    }

    let mnk_trimmed = mnk.map(str::trim);
    if mnk_trimmed == Some("0") {
        return false;
    }
    mnk_trimmed == Some("1") || bindings.is_some_and(|b| !b.trim().is_empty())
}

/// Verifies the retail image and installs the direct raw-mouse camera hooks.
///
/// # Safety
/// `base..base + size` must be the mapped title PE image, and no title threads
/// may be executing yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize, original_hash: &str) -> InstallStatus {
    // SAFETY: Caller guarantees `base..base + size` is the mapped title PE
    // image and no title threads are executing yet.
    unsafe { win::install_impl(base, size, original_hash) }
}

/// Non-Windows stub.
///
/// # Safety
/// No-op on non-Windows targets.
#[cfg(not(windows))]
pub unsafe fn install(_base: usize, _size: usize, _original_hash: &str) -> InstallStatus {
    InstallStatus::UnsupportedPlatform
}

/// Parses an optional `PORTSIDE_MOUSE_RAD_PER_COUNT` float override.
#[cfg(any(windows, test))]
fn parse_rad_per_count(spec: Option<&str>) -> Option<f32> {
    let s = spec?.trim();
    if s.is_empty() {
        return None;
    }
    s.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// Parses an optional `+1.0` / `-1.0` debug axis sign override.
#[cfg(any(windows, test))]
fn parse_sign_override(spec: Option<&str>, default: f32) -> f32 {
    let Some(s) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return default;
    };
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() && v > 0.0 => 1.0,
        Ok(v) if v.is_finite() && v < 0.0 => -1.0,
        _ => default,
    }
}

/// Multi-camera blend-safe per-frame mouse delta latch.
///
/// When two cameras blend during the same simulation frame (each with a
/// distinct object pointer), the first evaluator drains fresh mouse counts and
/// the blending partner reuses the exact same `(dx, dy)` rather than draining
/// `(0, 0)`. Once any previously seen key repeats (or 8 unique keys are seen),
/// a new frame begins and fresh counts are drained.
#[cfg(any(windows, test))]
struct FrameLatch {
    seen: [usize; 8],
    seen_len: usize,
    latched: (i32, i32),
}

#[cfg(any(windows, test))]
impl FrameLatch {
    const fn new() -> Self {
        Self {
            seen: [0; 8],
            seen_len: 0,
            latched: (0, 0),
        }
    }

    fn sample(&mut self, key: usize, drain: impl FnOnce() -> (i32, i32)) -> (i32, i32) {
        let already_seen = self.seen[..self.seen_len].contains(&key);
        if already_seen || self.seen_len == 0 || self.seen_len >= self.seen.len() {
            self.latched = drain();
            self.seen[0] = key;
            self.seen_len = 1;
        } else {
            self.seen[self.seen_len] = key;
            self.seen_len += 1;
        }
        self.latched
    }
}

/// Snapshot of runtime mouse input parameters passed into camera evaluators.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy)]
struct MouseInputConfig {
    active: bool,
    hw_pad_look_active: bool,
    rad_per_count: f32,
    sign_x: f32,
    sign_y: f32,
    invert_y: bool,
}

/// Converts raw integer mouse counts into clamped, finite 1:1 camera radians.
#[cfg(any(windows, test))]
#[inline]
fn compute_radians(dx: i32, dy: i32, cfg: MouseInputConfig) -> (f32, f32) {
    let rad_per_count = if cfg.rad_per_count.is_finite() && cfg.rad_per_count > 0.0 {
        cfg.rad_per_count
    } else {
        0.0
    };
    let yaw_rad = if dx == 0 {
        0.0
    } else {
        let raw = cfg.sign_x * (dx as f32) * rad_per_count;
        if raw.is_finite() {
            raw.clamp(-std::f32::consts::PI, std::f32::consts::PI)
        } else {
            0.0
        }
    };
    let pitch_sign = if cfg.invert_y { -cfg.sign_y } else { cfg.sign_y };
    let pitch_rad = if dy == 0 {
        0.0
    } else {
        let raw = pitch_sign * (dy as f32) * rad_per_count;
        if raw.is_finite() {
            raw.clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2)
        } else {
            0.0
        }
    };
    (yaw_rad, pitch_rad)
}

/// Applies direct 1:1 raw-mouse radians to a `LookAroundCalc` instance after
/// the original `LookAroundCalc::Update` completes.
///
/// # Safety
/// When non-null, `calc` must point to a valid, writable `LookAroundCalc`
/// object of at least `0x90` bytes, and if the pointer stored at `calc + 0x40`
/// is non-null, it must point to a valid, writable `[f32; 2]`.
#[cfg(any(windows, test))]
unsafe fn apply_raw_mouse_to_calc(
    calc: *mut c_void,
    cfg: MouseInputConfig,
    latch: &Mutex<FrameLatch>,
    drain_delta: impl FnOnce() -> (i32, i32),
) {
    if calc.is_null() || !cfg.active || cfg.hw_pad_look_active {
        return;
    }

    // SAFETY: Caller guarantees `calc` has at least `0x90` readable/writable bytes.
    let config_count =
        unsafe { (calc.byte_add(LOOK_AROUND_CONFIG_COUNT_OFFSET) as *const u32).read_unaligned() };
    if config_count == 0 {
        return;
    }

    // SAFETY: `calc + 0x40` holds the pointer to the `[yaw, pitch]` radian output.
    let p_out = unsafe {
        (calc.byte_add(LOOK_AROUND_OUT_PTR_OFFSET) as *const *mut [f32; 2]).read_unaligned()
    };
    if p_out.is_null() {
        return;
    }

    let (dx, dy) = {
        let mut guard = latch.lock().unwrap_or_else(|p| p.into_inner());
        guard.sample(calc as usize, drain_delta)
    };
    let (yaw_rad, pitch_rad) = compute_radians(dx, dy, cfg);

    // SAFETY: `p_out` is verified non-null; writing `[0.0, 0.0]` when idle
    // suppresses controller deceleration drift completely.
    unsafe {
        p_out.write_unaligned([yaw_rad, pitch_rad]);
    }

    // SAFETY: `calc + 0x80` (`raw_mag`) and `calc + 0x84..=0x8C` (velocity
    // state) lie within the caller-guaranteed `0x90`-byte `LookAroundCalc`.
    unsafe {
        let raw_mag = yaw_rad.abs().max(pitch_rad.abs());
        (calc.byte_add(LOOK_AROUND_RAW_MAG_OFFSET) as *mut f32).write_unaligned(raw_mag);
        for offset in LOOK_AROUND_VEL_OFFSETS {
            (calc.byte_add(offset) as *mut f32).write_unaligned(0.0_f32);
        }
    }
}

/// Output pointers for the secondary/mounted camera look evaluator.
#[cfg(any(windows, test))]
struct AltLookOutputs {
    out_dx: *mut f32,
    out_dy: *mut f32,
    out_raw_x: *mut f32,
    out_raw_y: *mut f32,
}

/// Applies direct 1:1 raw-mouse radians to the secondary camera look outputs
/// after the original helper completes.
///
/// # Safety
/// Every non-null pointer in `out` must point to valid, writable `f32` storage.
#[cfg(any(windows, test))]
unsafe fn apply_raw_mouse_to_alt(
    accel_state: *mut c_void,
    orig_ret: u8,
    out: AltLookOutputs,
    cfg: MouseInputConfig,
    latch: &Mutex<FrameLatch>,
    drain_delta: impl FnOnce() -> (i32, i32),
) -> u8 {
    if !cfg.active || cfg.hw_pad_look_active {
        return orig_ret;
    }

    // Distinct odd key so a secondary camera sharing a frame with a primary
    // `LookAroundCalc` (aligned even address) shares the latched delta.
    let key = (accel_state as usize) | 1;
    let (dx, dy) = {
        let mut guard = latch.lock().unwrap_or_else(|p| p.into_inner());
        guard.sample(key, drain_delta)
    };
    let (yaw_rad, pitch_rad) = compute_radians(dx, dy, cfg);
    let raw_x = (yaw_rad * 10.0).clamp(-1.0, 1.0);
    let raw_y = (pitch_rad * 10.0).clamp(-1.0, 1.0);

    // SAFETY: Each output pointer is checked non-null before writing.
    unsafe {
        if !out.out_dx.is_null() {
            out.out_dx.write_unaligned(yaw_rad);
        }
        if !out.out_dy.is_null() {
            out.out_dy.write_unaligned(pitch_rad);
        }
        if !out.out_raw_x.is_null() {
            out.out_raw_x.write_unaligned(raw_x);
        }
        if !out.out_raw_y.is_null() {
            out.out_raw_y.write_unaligned(raw_y);
        }
    }

    u8::from(dx != 0 || dy != 0)
}

/// Encodes a 12-byte x86-64 absolute jump relay stub:
/// `mov rax, imm64; jmp rax` (`48 B8 <addr_le8> FF E0`).
#[cfg(any(windows, test))]
fn encode_relay_stub(target: usize) -> [u8; 12] {
    let mut stub = [0u8; 12];
    stub[0] = 0x48;
    stub[1] = 0xB8;
    stub[2..10].copy_from_slice(&(target as u64).to_le_bytes());
    stub[10] = 0xFF;
    stub[11] = 0xE0;
    stub
}

/// Encodes a 5-byte x86-64 `call rel32` (`E8 <rel32_le4>`) if `target` is
/// within `i32` displacement of `call_site + 5`.
#[cfg(any(windows, test))]
fn encode_call_rel32(call_site: usize, target: usize) -> Option<[u8; 5]> {
    let next_rip = call_site.checked_add(5)?;
    let delta = (target as i128) - (next_rip as i128);
    let rel32 = i32::try_from(delta).ok()?;
    let mut insn = [0u8; 5];
    insn[0] = 0xE8;
    insn[1..5].copy_from_slice(&rel32.to_le_bytes());
    Some(insn)
}

/// Decodes a 5-byte x86-64 `call rel32` (`E8 <rel32_le4>`) at `call_site` and
/// returns its resolved target address.
#[cfg(any(windows, test))]
fn decode_call_rel32(call_site: usize, bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 5 || bytes[0] != 0xE8 {
        return None;
    }
    let rel32 = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    let next_rip = call_site.checked_add(5)?;
    next_rip.checked_add_signed(rel32 as isize)
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use portside_core::raw_mouse;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::{
        AltLookOutputs, CallSiteSpec, DEFAULT_RAD_PER_COUNT_SCALE, FrameLatch, InstallStatus,
        MouseInputConfig, PRIMARY_CALL_RVA, PRIMARY_CALL_SITE, PRIMARY_TARGET_PROLOGUE_HASH,
        PRIMARY_TARGET_PROLOGUE_LEN, PRIMARY_TARGET_RVA, PRIMARY_VTABLE_SLOTS, RETAIL_BUILD,
        SECONDARY_CALL_SITES, SECONDARY_TARGET_PROLOGUE_HASH, SECONDARY_TARGET_PROLOGUE_LEN,
        SECONDARY_TARGET_RVA, apply_raw_mouse_to_alt, apply_raw_mouse_to_calc, decode_call_rel32,
        encode_call_rel32, encode_relay_stub, parse_rad_per_count, parse_sign_override,
    };

    const ALLOC_GRANULARITY: usize = 0x1_0000; // 64 KiB
    const RELAY_PAGE_SIZE: usize = 4096;
    const MAX_RELAY_DISTANCE: usize = 0x6000_0000; // ±1.5 GiB
    const MIN_USER_ADDR: usize = 0x1_0000;
    const PRIMARY_RELAY_OFFSET: usize = 0x00;
    const SECONDARY_RELAY_OFFSET: usize = 0x10;

    type LookAroundCalcUpdateFn = unsafe extern "C" fn(calc: *mut c_void, arg2: u32);
    type AltCamLookFn = unsafe extern "C" fn(
        accel_state: *mut c_void,
        use_alt_axes: u8,
        p1: f32,
        p2: f32,
        scale_dt: f32,
        out_dx: *mut f32,
        out_dy: *mut f32,
        out_raw_x: *mut f32,
        out_raw_y: *mut f32,
    ) -> u8;

    static ORIG_LOOK_AROUND_CALC: AtomicUsize = AtomicUsize::new(0);
    static ORIG_ALT_CAM_LOOK: AtomicUsize = AtomicUsize::new(0);
    static FRAME_LATCH: Mutex<FrameLatch> = Mutex::new(FrameLatch::new());

    fn override_rad_per_count() -> Option<f32> {
        static OVERRIDE: OnceLock<Option<f32>> = OnceLock::new();
        *OVERRIDE.get_or_init(|| {
            let raw = std::env::var("PORTSIDE_MOUSE_RAD_PER_COUNT").ok();
            let parsed = parse_rad_per_count(raw.as_deref());
            if let Some(val) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty())
                && parsed.is_none()
            {
                tracing::warn!(
                    value = val,
                    "raw_mouse_cam: invalid PORTSIDE_MOUSE_RAD_PER_COUNT (expected positive finite f32)"
                );
            }
            parsed
        })
    }

    fn sign_x() -> f32 {
        static SIGN: OnceLock<f32> = OnceLock::new();
        *SIGN.get_or_init(|| {
            let raw = std::env::var("PORTSIDE_MOUSE_SIGN_X").ok();
            parse_sign_override(raw.as_deref(), -1.0)
        })
    }

    fn sign_y() -> f32 {
        static SIGN: OnceLock<f32> = OnceLock::new();
        *SIGN.get_or_init(|| {
            let raw = std::env::var("PORTSIDE_MOUSE_SIGN_Y").ok();
            parse_sign_override(raw.as_deref(), -1.0)
        })
    }

    #[inline]
    fn live_mouse_config() -> MouseInputConfig {
        let active = raw_mouse::is_active();
        let hw_pad_look_active = raw_mouse::hw_pad_look_active();
        if !active || hw_pad_look_active {
            return MouseInputConfig {
                active,
                hw_pad_look_active,
                rad_per_count: 0.0,
                sign_x: -1.0,
                sign_y: -1.0,
                invert_y: false,
            };
        }
        let rad_per_count = override_rad_per_count()
            .unwrap_or_else(|| raw_mouse::sensitivity() * DEFAULT_RAD_PER_COUNT_SCALE);
        MouseInputConfig {
            active,
            hw_pad_look_active,
            rad_per_count,
            sign_x: sign_x(),
            sign_y: sign_y(),
            invert_y: raw_mouse::invert_y(),
        }
    }

    /// Primary hook for `LookAroundCalc::Update(calc, arg2)`.
    unsafe extern "C" fn hook_look_around_calc(calc: *mut c_void, arg2: u32) {
        let orig = ORIG_LOOK_AROUND_CALC.load(Ordering::Acquire);
        if orig != 0 {
            // SAFETY: `ORIG_LOOK_AROUND_CALC` holds the verified title function
            // address stored before any call site or vtable slot was patched.
            let orig_fn: LookAroundCalcUpdateFn = unsafe {
                std::mem::transmute::<*const (), LookAroundCalcUpdateFn>(orig as *const ())
            };
            // SAFETY: Forwarding original arguments verbatim to the title code.
            unsafe { orig_fn(calc, arg2) };
        }

        let _ = catch_unwind(AssertUnwindSafe(|| {
            let cfg = live_mouse_config();
            // SAFETY: `calc` comes from the title's verified call/vtable site
            // and was just updated by `orig_fn`.
            unsafe {
                apply_raw_mouse_to_calc(calc, cfg, &FRAME_LATCH, raw_mouse::take_cam_delta);
            }
        }));
    }

    /// Secondary hook for mounted/cinematic/alternate camera look (`0x04a2_0480`).
    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn hook_alt_cam_look(
        accel_state: *mut c_void,
        use_alt_axes: u8,
        p1: f32,
        p2: f32,
        scale_dt: f32,
        out_dx: *mut f32,
        out_dy: *mut f32,
        out_raw_x: *mut f32,
        out_raw_y: *mut f32,
    ) -> u8 {
        let orig = ORIG_ALT_CAM_LOOK.load(Ordering::Acquire);
        let orig_ret = if orig != 0 {
            // SAFETY: `ORIG_ALT_CAM_LOOK` holds the verified secondary target
            // function address stored before any secondary call site was patched.
            let orig_fn: AltCamLookFn =
                unsafe { std::mem::transmute::<*const (), AltCamLookFn>(orig as *const ()) };
            // SAFETY: Forwarding all 9 Win64 ABI arguments verbatim to title code.
            unsafe {
                orig_fn(
                    accel_state,
                    use_alt_axes,
                    p1,
                    p2,
                    scale_dt,
                    out_dx,
                    out_dy,
                    out_raw_x,
                    out_raw_y,
                )
            }
        } else {
            0
        };

        catch_unwind(AssertUnwindSafe(|| {
            let cfg = live_mouse_config();
            // SAFETY: Output pointers were passed by a verified title call site.
            unsafe {
                apply_raw_mouse_to_alt(
                    accel_state,
                    orig_ret,
                    AltLookOutputs {
                        out_dx,
                        out_dy,
                        out_raw_x,
                        out_raw_y,
                    },
                    cfg,
                    &FRAME_LATCH,
                    raw_mouse::take_cam_delta,
                )
            }
        }))
        .unwrap_or(orig_ret)
    }

    /// Verifies that `base + rva .. base + rva + len` lies inside `base..base + size`
    /// and matches `expected_hash`.
    ///
    /// # Safety
    /// `base..base + size` must be readable mapped memory.
    pub(super) unsafe fn verify_blake3(
        base: usize,
        size: usize,
        rva: usize,
        len: usize,
        expected_hash: &str,
    ) -> bool {
        if rva.checked_add(len).is_none_or(|end| end > size) {
            return false;
        }
        let Some(addr) = base.checked_add(rva) else {
            return false;
        };
        // SAFETY: Bounds verified within `base..base + size`.
        let slice = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
        blake3::hash(slice).to_hex().as_str() == expected_hash
    }

    /// Verifies a 32-byte call-site window's BLAKE3 hash AND checks that the
    /// 5 bytes at `call_offset` decode as `E8 rel32` targeting `expected_target_rva`.
    ///
    /// # Safety
    /// `base..base + size` must be readable mapped memory.
    pub(super) unsafe fn verify_call_site(
        base: usize,
        size: usize,
        site: &CallSiteSpec,
        expected_target_rva: usize,
    ) -> Option<usize> {
        if site
            .call_offset
            .checked_add(5)
            .is_none_or(|end| end > site.window_len)
        {
            return None;
        }
        // SAFETY: Bounds checked inside `verify_blake3`.
        if !unsafe { verify_blake3(base, size, site.window_rva, site.window_len, site.window_hash) }
        {
            return None;
        }
        let call_rva = site.window_rva.checked_add(site.call_offset)?;
        let call_addr = base.checked_add(call_rva)?;
        let expected_target = base.checked_add(expected_target_rva)?;
        // SAFETY: `call_rva..call_rva+5` lies within the verified window inside `base..base+size`.
        let call_bytes = unsafe { std::slice::from_raw_parts(call_addr as *const u8, 5) };
        let decoded = decode_call_rel32(call_addr, call_bytes)?;
        (decoded == expected_target).then_some(call_addr)
    }

    /// Scans outward from `base - 64 KiB` downward and
    /// `next_multiple_of(base + image_size, 64 KiB)` upward within `±1.5 GiB`
    /// in `64 KiB` steps using `VirtualQuery` (`MEM_FREE`) + `VirtualAlloc`
    /// (`PAGE_READWRITE`), ensuring `primary_call_addr` can reach the page via
    /// a 5-byte `call rel32`.
    pub(super) fn alloc_nearby_relay_page(
        base: usize,
        image_size: usize,
        primary_call_addr: usize,
    ) -> Option<*mut u8> {
        let down_start = (base & !(ALLOC_GRANULARITY - 1)).checked_sub(ALLOC_GRANULARITY);
        let down_floor = base.saturating_sub(MAX_RELAY_DISTANCE).max(MIN_USER_ADDR);
        let up_start = base
            .checked_add(image_size)
            .and_then(|end| end.checked_add(ALLOC_GRANULARITY - 1))
            .map(|rounded| rounded & !(ALLOC_GRANULARITY - 1));
        let up_ceiling = base
            .saturating_add(image_size)
            .saturating_add(MAX_RELAY_DISTANCE);

        let try_slot = |addr: usize| -> Option<*mut u8> {
            if addr < MIN_USER_ADDR || (addr & (ALLOC_GRANULARITY - 1)) != 0 {
                return None;
            }
            // Ensure primary call site can reach the relay stub at offset 0.
            encode_call_rel32(primary_call_addr, addr + PRIMARY_RELAY_OFFSET)?;

            // SAFETY: Plain POD struct populated by `VirtualQuery`.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: Querying virtual address state in the current process.
            let queried = unsafe {
                VirtualQuery(
                    addr as *const c_void,
                    &mut mbi,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if queried == 0 || mbi.State != MEM_FREE {
                return None;
            }
            let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
            if region_end < addr.saturating_add(RELAY_PAGE_SIZE) {
                return None;
            }
            // SAFETY: `addr` is verified `MEM_FREE` and 64 KiB aligned; commits
            // a fresh private RW page without disturbing any existing mapping.
            let ptr = unsafe {
                VirtualAlloc(
                    addr as *const c_void,
                    RELAY_PAGE_SIZE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            } as *mut u8;
            (!ptr.is_null()).then_some(ptr)
        };

        let mut step = 0usize;
        while step <= MAX_RELAY_DISTANCE {
            if let Some(start) = down_start
                && let Some(cand) = start.checked_sub(step)
                && cand >= down_floor
                && let Some(ptr) = try_slot(cand)
            {
                return Some(ptr);
            }
            if let Some(start) = up_start
                && let Some(cand) = start.checked_add(step)
                && cand <= up_ceiling
                && let Some(ptr) = try_slot(cand)
            {
                return Some(ptr);
            }
            let Some(next) = step.checked_add(ALLOC_GRANULARITY) else {
                break;
            };
            step = next;
        }
        None
    }

    /// Seals a 4096-byte relay page to `PAGE_EXECUTE_READ` and flushes icache.
    ///
    /// # Safety
    /// `relay_page` must point to a 4096-byte page allocated via `VirtualAlloc`.
    pub(super) unsafe fn seal_relay_page(relay_page: *mut u8) -> Result<(), &'static str> {
        let mut old_protect = 0u32;
        // SAFETY: Sealing our freshly allocated 4096-byte relay page to RX.
        let ok = unsafe {
            VirtualProtect(
                relay_page.cast(),
                RELAY_PAGE_SIZE,
                PAGE_EXECUTE_READ,
                &mut old_protect,
            )
        };
        if ok == 0 {
            return Err("VirtualProtect PAGE_EXECUTE_READ failed on relay page");
        }
        // SAFETY: Flushing instruction cache for our own process's relay page.
        unsafe {
            let _ = FlushInstructionCache(GetCurrentProcess(), relay_page.cast(), RELAY_PAGE_SIZE);
        }
        Ok(())
    }

    /// Overwrites a verified 5-byte `call rel32` instruction to target `relay_addr`.
    ///
    /// # Safety
    /// `call_addr..call_addr + 5` must lie within mapped executable code and no
    /// title threads may be executing it yet.
    pub(super) unsafe fn patch_call_site(
        call_addr: usize,
        relay_addr: usize,
    ) -> Result<(), &'static str> {
        let insn = encode_call_rel32(call_addr, relay_addr)
            .ok_or("relay address out of rel32 range for call site")?;
        let ptr = call_addr as *mut u8;
        let mut old_protect = 0u32;
        // SAFETY: Temporarily making the 5-byte call instruction writable.
        let ok = unsafe {
            VirtualProtect(
                ptr.cast(),
                insn.len(),
                PAGE_EXECUTE_READWRITE,
                &mut old_protect,
            )
        };
        if ok == 0 {
            return Err("VirtualProtect PAGE_EXECUTE_READWRITE failed on call site");
        }
        // SAFETY: Memory is writable right now and verified in-bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(insn.as_ptr(), ptr, insn.len());
        }
        let mut ignored = 0u32;
        // SAFETY: Restoring original `.text` page protection and flushing icache.
        unsafe {
            let _ = VirtualProtect(ptr.cast(), insn.len(), old_protect, &mut ignored);
            let _ = FlushInstructionCache(GetCurrentProcess(), ptr.cast(), insn.len());
        }
        Ok(())
    }

    /// Patches a single `.rdata` vtable slot if and only if its current value
    /// equals `expected_target`. Returns `Ok(true)` if patched, `Ok(false)` if
    /// skipped due to mismatch.
    ///
    /// # Safety
    /// `slot_addr..slot_addr + size_of::<usize>()` must lie within mapped `.rdata`
    /// and no title threads may be executing yet.
    pub(super) unsafe fn patch_vtable_slot_if_matching(
        slot_addr: usize,
        expected_target: usize,
        new_fn: usize,
    ) -> Result<bool, &'static str> {
        let slot = slot_addr as *mut usize;
        // SAFETY: Caller verified `slot_addr` lies inside mapped `.rdata`.
        let cur = unsafe { slot.read_unaligned() };
        if cur != expected_target {
            return Ok(false);
        }
        let mut old_protect = 0u32;
        // SAFETY: Temporarily making the 8-byte `.rdata` vtable slot writable.
        let ok = unsafe {
            VirtualProtect(
                slot.cast(),
                std::mem::size_of::<usize>(),
                PAGE_READWRITE,
                &mut old_protect,
            )
        };
        if ok == 0 {
            return Err("VirtualProtect PAGE_READWRITE failed on vtable slot");
        }
        // SAFETY: Memory is writable and no title threads run yet.
        unsafe {
            slot.write_unaligned(new_fn);
        }
        let mut ignored = 0u32;
        // SAFETY: Restoring original `.rdata` protection.
        let _ = unsafe {
            VirtualProtect(
                slot.cast(),
                std::mem::size_of::<usize>(),
                old_protect,
                &mut ignored,
            )
        };
        Ok(true)
    }

    /// Verifies primary target prologue and primary call site without mutating
    /// any memory.
    ///
    /// # Safety
    /// `base..base + size` must be readable mapped memory.
    pub(super) unsafe fn verify_primary_sites(
        base: usize,
        size: usize,
        call_site: &CallSiteSpec,
        target_rva: usize,
        target_len: usize,
        target_hash: &str,
    ) -> Result<(usize, usize), InstallStatus> {
        if target_rva.checked_add(target_len).is_none_or(|end| end > size)
            || call_site
                .window_rva
                .checked_add(call_site.window_len)
                .is_none_or(|end| end > size)
        {
            return Err(InstallStatus::SiteMismatch("primary RVA outside mapped image"));
        }
        // SAFETY: Bounds checked above.
        if !unsafe { verify_blake3(base, size, target_rva, target_len, target_hash) } {
            tracing::warn!(
                target = format_args!("{target_rva:#x}"),
                "raw_mouse_cam: LookAroundCalc::Update prologue hash mismatch"
            );
            return Err(InstallStatus::SiteMismatch(
                "LookAroundCalc::Update prologue mismatch",
            ));
        }
        // SAFETY: Bounds checked above.
        let Some(call_addr) =
            (unsafe { verify_call_site(base, size, call_site, target_rva) })
        else {
            tracing::warn!(
                site = format_args!("{:#x}", call_site.window_rva),
                "raw_mouse_cam: LookAroundObj::Update call-site hash/decode mismatch"
            );
            return Err(InstallStatus::SiteMismatch(
                "LookAroundObj::Update call site mismatch",
            ));
        };
        let Some(target_addr) = base.checked_add(target_rva) else {
            return Err(InstallStatus::SiteMismatch("primary target address overflow"));
        };
        Ok((call_addr, target_addr))
    }

    /// Verifies all sites, allocates & seals the nearby 12-byte relay page,
    /// stores original target addresses, patches primary + vtable + secondary
    /// sites, and activates raw-mouse camera mode.
    ///
    /// # Safety
    /// `base..base + size` must be the mapped title PE image with no title
    /// threads executing yet.
    pub(super) unsafe fn install_impl(
        base: usize,
        size: usize,
        original_hash: &str,
    ) -> InstallStatus {
        if original_hash != RETAIL_BUILD {
            tracing::warn!(
                build = original_hash,
                "raw_mouse_cam: unsupported build; skipping direct camera hooks"
            );
            return InstallStatus::UnsupportedBuild;
        }

        // 1. Verify primary prologue + direct call site before touching memory.
        // SAFETY: `base..base + size` is the mapped retail PE image.
        let (primary_call_addr, primary_target_addr) = match unsafe {
            verify_primary_sites(
                base,
                size,
                &PRIMARY_CALL_SITE,
                PRIMARY_TARGET_RVA,
                PRIMARY_TARGET_PROLOGUE_LEN,
                PRIMARY_TARGET_PROLOGUE_HASH,
            )
        } {
            Ok(pair) => pair,
            Err(status) => return status,
        };

        // 2. Verify optional secondary look prologue + 3 call sites.
        let mut verified_secondary_calls: Vec<usize> = Vec::with_capacity(SECONDARY_CALL_SITES.len());
        let secondary_target_addr = base.checked_add(SECONDARY_TARGET_RVA);
        // SAFETY: Bounds verified inside `verify_blake3`.
        let secondary_prologue_ok = secondary_target_addr.is_some()
            && unsafe {
                verify_blake3(
                    base,
                    size,
                    SECONDARY_TARGET_RVA,
                    SECONDARY_TARGET_PROLOGUE_LEN,
                    SECONDARY_TARGET_PROLOGUE_HASH,
                )
            };
        if secondary_prologue_ok {
            for site in &SECONDARY_CALL_SITES {
                // SAFETY: Bounds verified inside `verify_call_site`.
                if let Some(call_addr) =
                    unsafe { verify_call_site(base, size, site, SECONDARY_TARGET_RVA) }
                {
                    verified_secondary_calls.push(call_addr);
                } else {
                    tracing::warn!(
                        site = format_args!("{:#x}", site.call_rva()),
                        "raw_mouse_cam: secondary call-site verification mismatch; skipping site"
                    );
                }
            }
        } else {
            tracing::warn!(
                target = format_args!("{SECONDARY_TARGET_RVA:#x}"),
                "raw_mouse_cam: secondary look prologue mismatch; keeping primary hook only"
            );
        }

        // 3. Allocate a nearby ±1.5 GiB relay page for 12-byte x64 trampolines.
        let Some(relay_page) = alloc_nearby_relay_page(base, size, primary_call_addr) else {
            tracing::warn!("raw_mouse_cam: failed to allocate nearby ±1.5 GiB relay page");
            return InstallStatus::ProtectFailed("nearby relay page allocation failed");
        };
        let primary_relay_addr = (relay_page as usize) + PRIMARY_RELAY_OFFSET;
        let secondary_relay_addr = (relay_page as usize) + SECONDARY_RELAY_OFFSET;

        // Filter secondary calls to those reachable via rel32 from the relay page.
        let patchable_secondary: Vec<usize> = verified_secondary_calls
            .into_iter()
            .filter(|&call_addr| {
                let ok = encode_call_rel32(call_addr, secondary_relay_addr).is_some();
                if !ok {
                    tracing::warn!(
                        site = format_args!("{call_addr:#x}"),
                        "raw_mouse_cam: secondary call site out of rel32 range for relay"
                    );
                }
                ok
            })
            .collect();

        // 4. Populate relay stubs (padded with 0xCC int3) and seal page to RX.
        let primary_stub = encode_relay_stub(hook_look_around_calc as *const () as usize);
        // SAFETY: `relay_page` is a freshly allocated writable 4096-byte page.
        unsafe {
            std::ptr::write_bytes(relay_page, 0xCC, RELAY_PAGE_SIZE);
            std::ptr::copy_nonoverlapping(
                primary_stub.as_ptr(),
                relay_page.add(PRIMARY_RELAY_OFFSET),
                primary_stub.len(),
            );
            if !patchable_secondary.is_empty() {
                let secondary_stub = encode_relay_stub(hook_alt_cam_look as *const () as usize);
                std::ptr::copy_nonoverlapping(
                    secondary_stub.as_ptr(),
                    relay_page.add(SECONDARY_RELAY_OFFSET),
                    secondary_stub.len(),
                );
            }
        }
        // SAFETY: `relay_page` was allocated via `VirtualAlloc` above.
        if let Err(why) = unsafe { seal_relay_page(relay_page) } {
            // SAFETY: No call sites have been patched yet; safe to release page.
            unsafe {
                let _ = VirtualFree(relay_page.cast(), 0, MEM_RELEASE);
            }
            tracing::warn!(why, "raw_mouse_cam: failed to seal relay page");
            return InstallStatus::ProtectFailed(why);
        }

        // 5. Publish original target function addresses BEFORE patching any sites.
        ORIG_LOOK_AROUND_CALC.store(primary_target_addr, Ordering::Release);
        if !patchable_secondary.is_empty()
            && let Some(sec_target) = secondary_target_addr
        {
            ORIG_ALT_CAM_LOOK.store(sec_target, Ordering::Release);
        }

        // 6. Patch primary 5-byte `call rel32` site.
        // SAFETY: Verified in-bounds `.text` call site; no title threads run yet.
        if let Err(why) = unsafe { patch_call_site(primary_call_addr, primary_relay_addr) } {
            ORIG_LOOK_AROUND_CALC.store(0, Ordering::Release);
            ORIG_ALT_CAM_LOOK.store(0, Ordering::Release);
            // SAFETY: Primary patch failed; nothing references `relay_page`.
            unsafe {
                let _ = VirtualFree(relay_page.cast(), 0, MEM_RELEASE);
            }
            tracing::warn!(why, "raw_mouse_cam: failed to patch primary call site");
            return InstallStatus::ProtectFailed(why);
        }

        // 7. Patch verified `.rdata` vtable slots pointing to `LookAroundCalc::Update`.
        let mut vtable_slots = 0usize;
        for slot_rva in PRIMARY_VTABLE_SLOTS {
            if slot_rva
                .checked_add(std::mem::size_of::<usize>())
                .is_none_or(|end| end > size)
            {
                tracing::warn!(
                    slot = format_args!("{slot_rva:#x}"),
                    "raw_mouse_cam: vtable slot outside mapped image; skipping"
                );
                continue;
            }
            let Some(slot_addr) = base.checked_add(slot_rva) else {
                continue;
            };
            // SAFETY: Slot bounds verified inside mapped `.rdata`; no title threads run yet.
            match unsafe {
                patch_vtable_slot_if_matching(
                    slot_addr,
                    primary_target_addr,
                    hook_look_around_calc as *const () as usize,
                )
            } {
                Ok(true) => vtable_slots += 1,
                Ok(false) => tracing::warn!(
                    slot = format_args!("{slot_rva:#x}"),
                    "raw_mouse_cam: vtable slot pointer did not match LookAroundCalc::Update; skipping"
                ),
                Err(why) => tracing::warn!(
                    slot = format_args!("{slot_rva:#x}"),
                    why,
                    "raw_mouse_cam: failed to patch vtable slot"
                ),
            }
        }

        // 8. Patch verified secondary camera look call sites (best-effort).
        let mut secondary_sites = 0usize;
        for call_addr in patchable_secondary {
            // SAFETY: Verified in-bounds `.text` call site; no title threads run yet.
            match unsafe { patch_call_site(call_addr, secondary_relay_addr) } {
                Ok(()) => secondary_sites += 1,
                Err(why) => tracing::warn!(
                    site = format_args!("{call_addr:#x}"),
                    why,
                    "raw_mouse_cam: failed to patch secondary call site"
                ),
            }
        }

        // 9. Notify `portside_core::raw_mouse` so the virtual right-stick mouse
        //    emulation hands camera control over to our 1:1 hook.
        raw_mouse::set_hook_installed(true);
        tracing::info!(
            primary_call = format_args!("{PRIMARY_CALL_RVA:#x}"),
            primary_target = format_args!("{PRIMARY_TARGET_RVA:#x}"),
            relay = format_args!("{:#x}", relay_page as usize),
            vtable_slots,
            secondary_sites,
            "raw_mouse_cam: direct 1:1 raw-mouse camera hooks installed"
        );

        InstallStatus::Installed {
            vtable_slots,
            secondary_sites,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_valid_64_char_blake3_hex() {
        let hashes = [
            RETAIL_BUILD,
            PRIMARY_CALL_WINDOW_HASH,
            PRIMARY_TARGET_PROLOGUE_HASH,
            SECONDARY_TARGET_PROLOGUE_HASH,
            SECONDARY_CALL_SITES[0].window_hash,
            SECONDARY_CALL_SITES[1].window_hash,
            SECONDARY_CALL_SITES[2].window_hash,
        ];
        for hash in hashes {
            assert_eq!(hash.len(), 64, "invalid BLAKE3 hex length: {hash}");
            assert!(
                hash.bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "expected lowercase hex BLAKE3 digest: {hash}"
            );
        }

        let sites_and_expected_rvas = [
            (PRIMARY_CALL_SITE, 0x0e4e_4fa),
            (SECONDARY_CALL_SITES[0], 0x04a2_0451),
            (SECONDARY_CALL_SITES[1], 0x04a2_0826),
            (SECONDARY_CALL_SITES[2], 0x04a2_08b9),
        ];
        for (site, expected_call_rva) in sites_and_expected_rvas {
            assert_eq!(site.call_rva(), expected_call_rva);
            assert!(site.call_offset + 5 <= site.window_len);
        }
    }

    #[test]
    fn should_enable_follows_env_and_mnk_rules() {
        // Off by default when MNK is not active.
        assert!(!should_enable_with(None, None, None));
        assert!(!should_enable_with(Some(""), Some("0"), None));

        // Auto-on when PORTSIDE_MNK=1 or PORTSIDE_MNK_BINDINGS is non-empty.
        assert!(should_enable_with(None, Some("1"), None));
        assert!(should_enable_with(Some(""), Some("1"), None));
        assert!(should_enable_with(None, None, Some("C:\\bindings.ini")));

        // Explicit PORTSIDE_MNK=0 disables auto-enable even if bindings path is set.
        assert!(!should_enable_with(
            None,
            Some("0"),
            Some("C:\\bindings.ini")
        ));

        // Explicit PORTSIDE_RAW_MOUSE_CAM=0/off/false overrides PORTSIDE_MNK=1.
        for off in ["0", "off", "OFF", "false", " False "] {
            assert!(
                !should_enable_with(Some(off), Some("1"), Some("bindings.ini")),
                "expected {off:?} to disable raw_mouse_cam"
            );
        }

        // Explicit PORTSIDE_RAW_MOUSE_CAM=1/on/true overrides PORTSIDE_MNK=0/unset.
        for on in ["1", "on", "ON", "true", " True "] {
            assert!(
                should_enable_with(Some(on), Some("0"), None),
                "expected {on:?} to enable raw_mouse_cam"
            );
            assert!(
                should_enable_with(Some(on), None, None),
                "expected {on:?} to enable raw_mouse_cam"
            );
        }

        // Debug override parsers.
        assert_eq!(parse_rad_per_count(None), None);
        assert_eq!(parse_rad_per_count(Some("")), None);
        assert_eq!(parse_rad_per_count(Some("0")), None);
        assert_eq!(parse_rad_per_count(Some("-0.005")), None);
        assert_eq!(parse_rad_per_count(Some("NaN")), None);
        assert_eq!(parse_rad_per_count(Some("0.0025")), Some(0.0025));

        assert_eq!(parse_sign_override(None, -1.0), -1.0);
        assert_eq!(parse_sign_override(Some("+1.0"), -1.0), 1.0);
        assert_eq!(parse_sign_override(Some("1"), -1.0), 1.0);
        assert_eq!(parse_sign_override(Some("-1"), 1.0), -1.0);
        assert_eq!(parse_sign_override(Some("bogus"), -1.0), -1.0);

        let display = InstallStatus::Installed {
            vtable_slots: 2,
            secondary_sites: 3,
        }
        .to_string();
        assert!(display.contains("1:1 raw mouse"));
    }

    #[test]
    fn frame_latch_shares_delta_across_blending_cameras_and_drains_on_new_frame() {
        let mut latch = FrameLatch::new();
        let deltas = [(14, -6), (5, 9), (0, 0), (-3, 2)];
        let idx = std::cell::Cell::new(0usize);
        let mut drain = || {
            let cur = idx.get();
            idx.set(cur + 1);
            deltas[cur]
        };

        let calc_a = 0x1000_0100usize;
        let calc_b = 0x1000_0200usize;
        let alt_key = 0x2000_0300usize | 1;

        // Frame 1: calc_a drains; blending calc_b and secondary camera reuse exact delta.
        assert_eq!(latch.sample(calc_a, &mut drain), (14, -6));
        assert_eq!(idx.get(), 1);
        assert_eq!(latch.sample(calc_b, &mut drain), (14, -6));
        assert_eq!(idx.get(), 1);
        assert_eq!(latch.sample(alt_key, &mut drain), (14, -6));
        assert_eq!(idx.get(), 1);

        // Frame 2: repeating calc_a begins a new frame and drains fresh deltas.
        assert_eq!(latch.sample(calc_a, &mut drain), (5, 9));
        assert_eq!(idx.get(), 2);
        assert_eq!(latch.sample(calc_b, &mut drain), (5, 9));
        assert_eq!(idx.get(), 2);

        // Frame 3: calc_b repeating without calc_a still begins a new frame.
        assert_eq!(latch.sample(calc_b, &mut drain), (0, 0));
        assert_eq!(idx.get(), 3);

        // Frame 4: repeating calc_b again drains the next delta.
        assert_eq!(latch.sample(calc_b, &mut drain), (-3, 2));
        assert_eq!(idx.get(), 4);
    }

    #[test]
    fn synthetic_hook_injects_exact_1to1_radians_and_respects_locks_and_gamepad() {
        use std::cell::UnsafeCell;

        #[allow(dead_code)]
        #[repr(align(16))]
        struct SyntheticCalc([u8; 0x100]);

        let calc = UnsafeCell::new(SyntheticCalc([0u8; 0x100]));
        let calc_bytes = calc.get().cast::<u8>();
        let calc_ptr = calc_bytes.cast::<c_void>();
        let out = UnsafeCell::new([0.0_f32; 2]);
        let out_ptr = out.get();
        let latch = Mutex::new(FrameLatch::new());

        // SAFETY: `calc_bytes` points to our owned 0x100-byte `UnsafeCell<SyntheticCalc>`,
        // and no concurrent thread accesses it during this test.
        let set_u32 = |off: usize, v: u32| unsafe {
            (calc_bytes.add(off) as *mut u32).write_unaligned(v);
        };
        let set_f32 = |off: usize, v: f32| unsafe {
            (calc_bytes.add(off) as *mut f32).write_unaligned(v);
        };
        let get_f32 = |off: usize| -> f32 {
            // SAFETY: In-bounds read inside our 0x100-byte `SyntheticCalc`.
            unsafe { (calc_bytes.add(off) as *const f32).read_unaligned() }
        };
        let set_out = |v: [f32; 2]| unsafe { out_ptr.write(v) };
        let get_out = || unsafe { out_ptr.read() };

        // Store `out_ptr` at `calc + 0x40`.
        // SAFETY: `LOOK_AROUND_OUT_PTR_OFFSET` is aligned inside our 0x100-byte `SyntheticCalc`.
        unsafe {
            (calc_bytes.add(LOOK_AROUND_OUT_PTR_OFFSET) as *mut *mut [f32; 2])
                .write_unaligned(out_ptr);
        }

        let sens = 1.5_f32;
        let base_cfg = MouseInputConfig {
            active: true,
            hw_pad_look_active: false,
            rad_per_count: sens * DEFAULT_RAD_PER_COUNT_SCALE,
            sign_x: -1.0,
            sign_y: -1.0,
            invert_y: false,
        };

        // 1. `config_count == 0` (cutscene / menu / script camera lock):
        //    output stays 0.0 and mouse delta is NOT drained.
        set_u32(LOOK_AROUND_CONFIG_COUNT_OFFSET, 0);
        set_out([0.0, 0.0]);
        let mut drained = false;
        // SAFETY: `calc_ptr` is 0x100 bytes with valid `p_out` pointing to `out`.
        unsafe {
            apply_raw_mouse_to_calc(calc_ptr, base_cfg, &latch, || {
                drained = true;
                (100, -50)
            });
        }
        assert!(!drained, "locked camera must not drain mouse deltas");
        assert_eq!(get_out(), [0.0, 0.0]);

        // 2. `hw_pad_look_active == true`: preserves original controller output.
        set_u32(LOOK_AROUND_CONFIG_COUNT_OFFSET, 1);
        set_out([0.25, -0.15]);
        set_f32(LOOK_AROUND_VEL_OFFSETS[0], 0.5);
        set_f32(LOOK_AROUND_VEL_OFFSETS[1], 0.4);
        set_f32(LOOK_AROUND_VEL_OFFSETS[2], 0.3);
        let pad_cfg = MouseInputConfig {
            hw_pad_look_active: true,
            ..base_cfg
        };
        // SAFETY: `calc_ptr` is 0x100 bytes with valid `p_out`.
        unsafe {
            apply_raw_mouse_to_calc(calc_ptr, pad_cfg, &latch, || (100, -50));
        }
        assert_eq!(get_out(), [0.25, -0.15]);
        assert!((get_f32(LOOK_AROUND_VEL_OFFSETS[0]) - 0.5).abs() < 1e-6);

        // 3. Active mouse `(dx=100, dy=-50)` writes exact 1:1 radians, updates
        //    `raw_mag` at +0x80, and zeroes velocity state [+0x84..+0x8C].
        set_out([0.42, -0.33]);
        set_f32(LOOK_AROUND_RAW_MAG_OFFSET, 0.0);
        // SAFETY: `calc_ptr` is 0x100 bytes with valid `p_out`.
        unsafe {
            apply_raw_mouse_to_calc(calc_ptr, base_cfg, &latch, || (100, -50));
        }
        let expected_yaw = -100.0 * sens * 0.005;
        let expected_pitch = 50.0 * sens * 0.005;
        let cur_out = get_out();
        assert!((cur_out[0] - expected_yaw).abs() < 1e-6, "yaw={}", cur_out[0]);
        assert!((cur_out[1] - expected_pitch).abs() < 1e-6, "pitch={}", cur_out[1]);
        assert!(
            (get_f32(LOOK_AROUND_RAW_MAG_OFFSET)
                - expected_yaw.abs().max(expected_pitch.abs()))
            .abs()
                < 1e-6
        );
        for off in LOOK_AROUND_VEL_OFFSETS {
            assert_eq!(get_f32(off).to_bits(), 0);
        }

        // Verify `invert_y = true` flips pitch sign cleanly.
        let invert_cfg = MouseInputConfig {
            invert_y: true,
            ..base_cfg
        };
        // SAFETY: `calc_ptr` is 0x100 bytes with valid `p_out`.
        unsafe {
            apply_raw_mouse_to_calc(calc_ptr, invert_cfg, &latch, || (100, -50));
        }
        assert!((get_out()[1] - (-expected_pitch)).abs() < 1e-6);

        // 4. `(dx=0, dy=0)` overwrites controller deceleration tail with exact `[0.0, 0.0]`.
        set_out([0.18, -0.09]);
        set_f32(LOOK_AROUND_RAW_MAG_OFFSET, 0.5);
        set_f32(LOOK_AROUND_VEL_OFFSETS[0], 0.9);
        set_f32(LOOK_AROUND_VEL_OFFSETS[1], -0.7);
        set_f32(LOOK_AROUND_VEL_OFFSETS[2], 0.5);
        // SAFETY: `calc_ptr` is 0x100 bytes with valid `p_out`.
        unsafe {
            apply_raw_mouse_to_calc(calc_ptr, base_cfg, &latch, || (0, 0));
        }
        let zero_out = get_out();
        assert_eq!(zero_out[0].to_bits(), 0);
        assert_eq!(zero_out[1].to_bits(), 0);
        assert_eq!(get_f32(LOOK_AROUND_RAW_MAG_OFFSET).to_bits(), 0);
        for off in LOOK_AROUND_VEL_OFFSETS {
            assert_eq!(get_f32(off).to_bits(), 0);
        }

        // Secondary camera look helper check (fresh frame latch).
        let alt_latch = Mutex::new(FrameLatch::new());
        let mut alt_dx = 0.5_f32;
        let mut alt_dy = -0.5_f32;
        let mut alt_raw_x = 0.0_f32;
        let mut alt_raw_y = 0.0_f32;
        let alt_state = std::ptr::without_provenance_mut::<c_void>(0x3000_0000);
        // SAFETY: All 4 output pointers point to valid local `f32`s.
        let ret = unsafe {
            apply_raw_mouse_to_alt(
                alt_state,
                0,
                AltLookOutputs {
                    out_dx: &mut alt_dx,
                    out_dy: &mut alt_dy,
                    out_raw_x: &mut alt_raw_x,
                    out_raw_y: &mut alt_raw_y,
                },
                base_cfg,
                &alt_latch,
                || (100, -50),
            )
        };
        assert_eq!(ret, 1);
        assert!((alt_dx - expected_yaw).abs() < 1e-6);
        assert!((alt_dy - expected_pitch).abs() < 1e-6);
        assert!((-1.0..0.0).contains(&alt_raw_x));
        assert!(alt_raw_y > 0.0);
        assert!(alt_raw_y <= 1.0);

        // Portable x64 relay stub & `E8 rel32` encode/decode verification.
        let stub = encode_relay_stub(0x0123_4567_89AB_CDEF_u64 as usize);
        assert_eq!(stub[0..2], [0x48, 0xB8]);
        assert_eq!(stub[2..10], 0x0123_4567_89AB_CDEF_u64.to_le_bytes());
        assert_eq!(stub[10..12], [0xFF, 0xE0]);
        let call_site = 0x1_40e4_e4fa_u64 as usize;
        let call_target = 0x1_40e4_e680_u64 as usize;
        let call_bytes = encode_call_rel32(call_site, call_target).expect("in-range rel32");
        assert_eq!(call_bytes[0], 0xE8);
        assert_eq!(decode_call_rel32(call_site, &call_bytes), Some(call_target));
        assert_eq!(
            encode_call_rel32(0x1_0000_0000_u64 as usize, 0x2_0000_0000_u64 as usize),
            None
        );

        // 5. Windows x64 end-to-end relay + `E8` call-site redirect + vtable + BLAKE3 mismatch test.
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
                PAGE_READONLY, VirtualAlloc, VirtualFree, VirtualProtect,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;

            static TEST_ORIG: AtomicUsize = AtomicUsize::new(0);
            static TEST_LATCH: Mutex<FrameLatch> = Mutex::new(FrameLatch::new());

            unsafe extern "C" fn synthetic_hook(calc: *mut c_void, arg2: u32) {
                let orig = TEST_ORIG.load(Ordering::Acquire);
                if orig != 0 {
                    // SAFETY: Points to our synthetic x86-64 target leaf function.
                    let orig_fn = unsafe {
                        std::mem::transmute::<*const (), unsafe extern "C" fn(*mut c_void, u32)>(
                            orig as *const (),
                        )
                    };
                    // SAFETY: Calling our synthetic target function.
                    unsafe { orig_fn(calc, arg2) };
                }
                let cfg = MouseInputConfig {
                    active: true,
                    hw_pad_look_active: false,
                    rad_per_count: 1.5 * DEFAULT_RAD_PER_COUNT_SCALE,
                    sign_x: -1.0,
                    sign_y: -1.0,
                    invert_y: false,
                };
                // SAFETY: `calc` is our synthetic 0x100-byte `LookAroundCalc`.
                unsafe {
                    apply_raw_mouse_to_calc(calc, cfg, &TEST_LATCH, || (100, -50));
                }
            }

            // SAFETY: Allocates a fresh private 64 KiB synthetic image for testing.
            let place = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    0x1_0000,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                ) as *mut u8
            };
            assert!(!place.is_null());
            let base = place as usize;
            let caller_rva = 0x100usize;
            let call_off = 0x10usize;
            let target_rva = 0x200usize;
            let vtbl_match_rva = 0x1000usize;
            let vtbl_other_rva = 0x1008usize;

            // Synthetic 32-byte Win64 caller thunk:
            //   sub rsp, 0x28 ; nop*12 ; call target ; add rsp, 0x28 ; ret ; nop*6
            let mut caller_code = [0x90_u8; 32];
            caller_code[0..4].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            let orig_call =
                encode_call_rel32(base + caller_rva + call_off, base + target_rva).unwrap();
            caller_code[call_off..call_off + 5].copy_from_slice(&orig_call);
            caller_code[call_off + 5..call_off + 9].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
            caller_code[call_off + 9] = 0xC3;

            // Synthetic 32-byte Win64 target leaf function:
            //   mov dword ptr [rcx + 8], edx ; ret ; nop*28
            let mut target_code = [0x90_u8; 32];
            target_code[0..4].copy_from_slice(&[0x89, 0x51, 0x08, 0xC3]);

            let caller_hash: &'static str =
                Box::leak(blake3::hash(&caller_code).to_hex().to_string().into_boxed_str());
            let target_hash: &'static str =
                Box::leak(blake3::hash(&target_code).to_hex().to_string().into_boxed_str());
            let wrong_hash = "0000000000000000000000000000000000000000000000000000000000000000";

            // SAFETY: Writing our synthetic `.text` and `.rdata` pages and sealing them.
            unsafe {
                std::ptr::copy_nonoverlapping(caller_code.as_ptr(), place.add(caller_rva), 32);
                std::ptr::copy_nonoverlapping(target_code.as_ptr(), place.add(target_rva), 32);
                (place.add(vtbl_match_rva) as *mut usize).write(base + target_rva);
                (place.add(vtbl_other_rva) as *mut usize).write(0xDEAD_BEEF);

                let mut old = 0u32;
                assert_ne!(
                    VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old),
                    0
                );
                assert_ne!(
                    VirtualProtect(place.add(0x1000).cast(), 0x1000, PAGE_READONLY, &mut old),
                    0
                );
                let _ = FlushInstructionCache(GetCurrentProcess(), place.cast(), 0x1000);
            }

            // Unsupported build hash returns UnsupportedBuild with zero mutation.
            // SAFETY: `place..place + 0x10000` is mapped readable memory.
            assert_eq!(
                unsafe { install(base, 0x1_0000, wrong_hash) },
                InstallStatus::UnsupportedBuild
            );

            // BLAKE3 mismatch returns SiteMismatch with zero memory mutation.
            let bad_site = CallSiteSpec {
                window_rva: caller_rva,
                window_len: 32,
                window_hash: wrong_hash,
                call_offset: call_off,
            };
            // SAFETY: `place..place + 0x10000` is mapped readable memory.
            let mismatch = unsafe {
                win::verify_primary_sites(base, 0x1_0000, &bad_site, target_rva, 32, target_hash)
            };
            assert!(matches!(mismatch, Err(InstallStatus::SiteMismatch(_))));
            // SAFETY: Comparing synthetic caller bytes to verify zero mutation.
            let after_mismatch =
                unsafe { std::slice::from_raw_parts(place.add(caller_rva), 32) };
            assert_eq!(after_mismatch, &caller_code[..]);

            // Valid BLAKE3 passes verification and returns exact call/target addresses.
            let good_site = CallSiteSpec {
                window_rva: caller_rva,
                window_len: 32,
                window_hash: caller_hash,
                call_offset: call_off,
            };
            // SAFETY: `place..place + 0x10000` is mapped readable memory.
            let (verified_call, verified_target) = unsafe {
                win::verify_primary_sites(base, 0x1_0000, &good_site, target_rva, 32, target_hash)
            }
            .expect("synthetic site verification must succeed");
            assert_eq!(verified_call, base + caller_rva + call_off);
            assert_eq!(verified_target, base + target_rva);

            // Allocate nearby relay page, write 12-byte relay, seal RX, patch `E8` call site.
            let relay_page = win::alloc_nearby_relay_page(base, 0x1_0000, verified_call)
                .expect("nearby relay allocation must succeed");
            let relay_stub = encode_relay_stub(synthetic_hook as *const () as usize);
            // SAFETY: Writing 12-byte relay stub to freshly allocated RW relay page.
            unsafe {
                std::ptr::write_bytes(relay_page, 0xCC, 4096);
                std::ptr::copy_nonoverlapping(relay_stub.as_ptr(), relay_page, relay_stub.len());
                win::seal_relay_page(relay_page).expect("sealing relay page must succeed");
            }
            TEST_ORIG.store(verified_target, Ordering::Release);
            // SAFETY: Patching our synthetic RX call site and synthetic read-only vtable slots.
            unsafe {
                win::patch_call_site(verified_call, relay_page as usize)
                    .expect("patching synthetic E8 call site must succeed");
                assert_eq!(
                    win::patch_vtable_slot_if_matching(
                        base + vtbl_match_rva,
                        verified_target,
                        synthetic_hook as *const () as usize,
                    ),
                    Ok(true)
                );
                assert_eq!(
                    win::patch_vtable_slot_if_matching(
                        base + vtbl_other_rva,
                        verified_target,
                        synthetic_hook as *const () as usize,
                    ),
                    Ok(false)
                );
                assert_eq!(
                    (place.add(vtbl_match_rva) as *const usize).read(),
                    synthetic_hook as *const () as usize
                );
                assert_eq!(
                    (place.add(vtbl_other_rva) as *const usize).read(),
                    0xDEAD_BEEF
                );
            }

            // Execute the patched synthetic caller: E8 -> 12-byte RX relay -> synthetic_hook
            // -> original synthetic target (writes 0xCAFE_BABE to calc + 8) + 1:1 mouse radians!
            set_u32(0x08, 0);
            set_u32(LOOK_AROUND_CONFIG_COUNT_OFFSET, 1);
            set_out([0.33, -0.22]);
            // SAFETY: Calling our ABI-compliant synthetic Win64 caller thunk.
            unsafe {
                let caller_fn = std::mem::transmute::<
                    *const (),
                    unsafe extern "C" fn(*mut c_void, u32),
                >((base + caller_rva) as *const ());
                caller_fn(calc_ptr, 0xCAFE_BABE);
            }
            // SAFETY: In-bounds read of sentinel written by our synthetic target.
            let sentinel = unsafe { (calc_bytes.add(0x08) as *const u32).read_unaligned() };
            assert_eq!(sentinel, 0xCAFE_BABE, "original target must have executed");
            let hooked_out = get_out();
            assert!((hooked_out[0] - expected_yaw).abs() < 1e-6);
            assert!((hooked_out[1] - expected_pitch).abs() < 1e-6);

            // Clean up synthetic test allocations.
            // SAFETY: Releasing our own test allocations after execution finished.
            unsafe {
                let _ = VirtualFree(relay_page.cast(), 0, MEM_RELEASE);
                let _ = VirtualFree(place.cast(), 0, MEM_RELEASE);
            }
        }
    }
}
