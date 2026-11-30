//! Native Scaleform GFx in-game Keyboard & Mouse button prompt replacement
//! (**Style 1 — Classic RAGE PC White**).
//!
//! Hooks two verified `.rdata` vtable slots in `game_scarlett_master.exe`
//! (Series X retail build `1.0.2.1`):
//! 1. `sfURLBuilder::BuildURL` (`+0x062f_3388` -> `+0x01a3_0040`) to observe
//!    logical movie names (`gamepad_icons*`) and their resolved URLs.
//! 2. `sfFileOpener::OpenFile` (`+0x0658_fc98` -> `+0x0403_8e10`) to intercept
//!    loaded `.gfx`/`.swf` icon movies, rewrite `Main_Button_<N>` symbols in
//!    memory with procedural Style 1 KBM keycaps/mouse glyphs matching
//!    `bindings.ini`, and hand Scaleform a pinned `"memory:$<ptr>,<len>"`
//!    stream.
//!
//! Every hook site is verified before patching by retail build hash, 32-byte
//! `.text` prologue BLAKE3 hash, and exact relocated vtable slot equality. Any
//! mismatch, parse failure, or `"memory:$"` refusal cleanly falls back to the
//! original unpatched `Scaleform::File`.

pub mod render;
pub mod swf;

use std::fmt;
use std::path::Path;

use victory_core::mnk_bindings::PadAction;

/// Supported retail build BLAKE3 hash (`game_scarlett_master.exe` 1.0.2.1).
pub const RETAIL_BUILD: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Verified `.rdata` vtable slot and `.text` RVA for `sfURLBuilder::BuildURL`.
pub const URL_BUILDER_VTABLE_SLOT: usize = 0x062f_3388;
pub const URL_BUILDER_ORIG_FN: usize = 0x01a3_0040;
/// BLAKE3 hash of the 32-byte prologue at `URL_BUILDER_ORIG_FN`.
pub const URL_BUILDER_PROLOGUE_HASH: &str =
    "7635572f9073b6f624b060918c732b249c53abdecca6c55cf1cc41a217c37da0";

/// Verified `.rdata` vtable slot and `.text` RVA for `sfFileOpener::OpenFile`.
pub const FILE_OPENER_VTABLE_SLOT: usize = 0x0658_fc98;
pub const FILE_OPENER_ORIG_FN: usize = 0x0403_8e10;
/// BLAKE3 hash of the 32-byte prologue at `FILE_OPENER_ORIG_FN`.
pub const FILE_OPENER_PROLOGUE_HASH: &str =
    "10e474e41f23bbdcdbb1d0a57a9dfbc475d91c12f54496faebfb425c6679dcf8";

/// Additional verified Scaleform helper RVAs (recorded for reference/checks).
pub const CREATE_MOVIE_BYTES_FN: usize = 0x045c_cb40;
pub const CREATE_MOVIE_BYTES_HASH: &str =
    "4c9589ebf58c16310a3020e07a7ff0a182c3132bdda2758f7e57c215636f9ac8";
pub const INPUT_ICON_CREATE_FN: usize = 0x02a5_2d80;
pub const INPUT_ICON_CREATE_HASH: &str =
    "cb7a8cf7564d3f6b2d38f730ddd24085b2d4ca0f658391a0adda1d341876f874";

/// `Scaleform::RefCountImpl::Release(File*)` RVA.
pub const FILE_RELEASE_FN: usize = 0x0503_e5c0;
/// `Scaleform::MemoryFile` vtable RVA.
pub const MEMORY_FILE_VTABLE_RVA: usize = 0x0663_8c00;

/// Visually verified `platform_xbsx.input_icons.Main_Button_<N>` -> [`PadAction`]
/// mapping from `input_icons.gfx` (Series X retail build `1.0.2.1`, all 38 symbols).
///
/// Each [`PadAction`] resolves dynamically from the user's live `bindings.ini`
/// via `MnkBindings::load_or_default().glyph_for(...)` (defaulting to Style 1
/// GTA PC glyphs: `E` interact / D-Pad Right, `ALT` char wheel / D-Pad Down,
/// `C` look behind / RS, `F` enter vehicle / Y, `SHIFT` sprint / A, `R` reload / B,
/// `SPACE` jump / X, `TAB` weapon wheel / LB, `Q` cover / RB, `CTRL` crouch / LS).
/// Can still be overridden per-ID at runtime via `VICTORY_MNK_UI_MAP="30=A,31=B,..."`.
pub const DEFAULT_BUTTON_ID_MAP: &[(u32, PadAction)] = &[
    // D-Pad (#4..#11)
    (4, PadAction::DpadUp),
    (5, PadAction::DpadDown),
    (6, PadAction::DpadLeft),
    (7, PadAction::DpadRight),
    (8, PadAction::DpadAll),
    (9, PadAction::DpadAll),
    (10, PadAction::DpadVertical),
    (11, PadAction::DpadHorizontal),
    // Left stick (#12..#20, #58)
    (12, PadAction::LsUp),
    (13, PadAction::LsDown),
    (14, PadAction::LsLeft),
    (15, PadAction::LsRight),
    (16, PadAction::LsClick),
    (17, PadAction::LsMove),
    (18, PadAction::LsVertical),
    (19, PadAction::LsHorizontal),
    (20, PadAction::LsMove),
    // Right stick (#21..#29, #59)
    (21, PadAction::RsUp),
    (22, PadAction::RsDown),
    (23, PadAction::RsLeft),
    (24, PadAction::RsRight),
    (25, PadAction::RsClick),
    (26, PadAction::RsLook),
    (27, PadAction::RsVertical),
    (28, PadAction::RsHorizontal),
    (29, PadAction::RsLook),
    // Face buttons, bumpers, triggers & system buttons (#30..#39)
    (30, PadAction::A),
    (31, PadAction::B),
    (32, PadAction::X),
    (33, PadAction::Y),
    (34, PadAction::Lb),
    (35, PadAction::Lt),
    (36, PadAction::Rb),
    (37, PadAction::Rt),
    (38, PadAction::Menu),
    (39, PadAction::View),
    // Stick rotation arrows (#58 = LS rotate CCW, #59 = RS rotate CCW)
    (58, PadAction::LsMove),
    (59, PadAction::RsLook),
];

/// Outcome of attempting to install the Scaleform KBM UI hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallStatus {
    /// Both vtable hooks were verified and installed.
    Installed { trace: bool },
    /// Build hash did not match the verified retail executable.
    UnsupportedBuild,
    /// One or more `.text` prologues or `.rdata` vtable slots did not match.
    SiteMismatch(&'static str),
    /// Memory protection call failed.
    ProtectFailed(&'static str),
    /// Non-Windows target (no-op).
    UnsupportedPlatform,
}

impl fmt::Display for InstallStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Installed { trace: true } => {
                write!(f, "on (Style 1 Classic RAGE PC White; Stage 0 trace active)")
            }
            Self::Installed { trace: false } => {
                write!(f, "on (Style 1 Classic RAGE PC White)")
            }
            Self::UnsupportedBuild => write!(f, "skipped (unsupported build)"),
            Self::SiteMismatch(why) => write!(f, "skipped ({why})"),
            Self::ProtectFailed(why) => write!(f, "not installed ({why})"),
            Self::UnsupportedPlatform => write!(f, "skipped (non-Windows)"),
        }
    }
}

/// Decides whether in-game KBM UI prompt replacement should be installed for
/// this run based on environment variables:
/// - `VICTORY_MNK_UI_TRACE=1`: always enabled (Stage 0 probe).
/// - `VICTORY_MNK_UI=0`: explicitly disabled.
/// - `VICTORY_MNK_UI=1`: explicitly enabled.
/// - unset / `""` (AUTO): enabled whenever `VICTORY_MNK=1` or
///   `VICTORY_MNK_BINDINGS` is non-empty.
pub fn should_enable() -> bool {
    let mnk_ui = std::env::var("VICTORY_MNK_UI").ok();
    let trace = std::env::var("VICTORY_MNK_UI_TRACE").ok();
    let mnk = std::env::var("VICTORY_MNK").ok();
    let bindings = std::env::var("VICTORY_MNK_BINDINGS").ok();
    should_enable_with(
        mnk_ui.as_deref(),
        trace.as_deref(),
        mnk.as_deref(),
        bindings.as_deref(),
    )
}

pub fn should_enable_with(
    mnk_ui: Option<&str>,
    trace: Option<&str>,
    mnk: Option<&str>,
    bindings: Option<&str>,
) -> bool {
    if trace.map(str::trim) == Some("1") {
        return true;
    }
    match mnk_ui.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => {
            let mnk_trimmed = mnk.map(str::trim);
            if mnk_trimmed == Some("0") {
                return false;
            }
            mnk_trimmed == Some("1") || bindings.is_some_and(|b| !b.trim().is_empty())
        }
    }
}

/// Parses optional `VICTORY_MNK_UI_MAP` overrides (`"30=A,31=B,34=LB"`),
/// merging them over [`DEFAULT_BUTTON_ID_MAP`].
pub fn parse_button_map_override(spec: Option<&str>) -> Vec<(u32, PadAction)> {
    let mut map: Vec<(u32, PadAction)> = DEFAULT_BUTTON_ID_MAP.to_vec();
    let Some(spec) = spec else {
        return map;
    };
    for entry in spec.split(',') {
        let Some((id_str, act_str)) = entry.split_once('=') else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<u32>() else {
            continue;
        };
        let Some(action) = PadAction::from_name(act_str) else {
            continue;
        };
        if let Some(slot) = map.iter_mut().find(|(k, _)| *k == id) {
            slot.1 = action;
        } else {
            map.push((id, action));
        }
    }
    map
}

#[cfg(any(windows, test))]
fn sanitize_stem(url: &str) -> String {
    let tail = url
        .rsplit(['/', '\\', ':'])
        .next()
        .unwrap_or(url);
    let stem = tail
        .strip_suffix(".gfx")
        .or_else(|| tail.strip_suffix(".swf"))
        .or_else(|| tail.strip_suffix(".GFX"))
        .or_else(|| tail.strip_suffix(".SWF"))
        .unwrap_or(tail);
    let clean: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if clean.is_empty() {
        "movie".to_owned()
    } else {
        clean
    }
}

/// Verifies the retail image and installs the Scaleform vtable hooks.
///
/// # Safety
/// `base..base + size` must be the mapped title PE image, and no title code may
/// be executing yet.
#[cfg(windows)]
pub unsafe fn install(
    base: usize,
    size: usize,
    original_hash: &str,
    cache_dir: &Path,
) -> InstallStatus {
    // SAFETY: Caller guarantees `base..base + size` is the mapped title image
    // and no title threads are executing yet.
    unsafe { win::install_impl(base, size, original_hash, cache_dir) }
}

/// Non-Windows stub.
///
/// # Safety
/// No-op on non-Windows targets.
#[cfg(not(windows))]
pub unsafe fn install(
    _base: usize,
    _size: usize,
    _original_hash: &str,
    _cache_dir: &Path,
) -> InstallStatus {
    InstallStatus::UnsupportedPlatform
}

#[cfg(windows)]
mod win {
    use std::collections::HashSet;
    use std::ffi::{c_char, c_void};
    use std::io::Write as _;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    use victory_core::mnk_bindings::MnkBindings;
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    use super::{
        FILE_OPENER_ORIG_FN, FILE_OPENER_PROLOGUE_HASH, FILE_OPENER_VTABLE_SLOT, FILE_RELEASE_FN,
        InstallStatus, MEMORY_FILE_VTABLE_RVA, RETAIL_BUILD, URL_BUILDER_ORIG_FN,
        URL_BUILDER_PROLOGUE_HASH, URL_BUILDER_VTABLE_SLOT, parse_button_map_override,
        render, sanitize_stem, swf,
    };

    type BuildUrlFn =
        unsafe extern "system" fn(this: *const c_void, ppath: *mut c_void, loc: *const c_void);
    type OpenFileFn = unsafe extern "system" fn(
        this: *const c_void,
        url: *const c_char,
        flags: i32,
        mode: i32,
    ) -> *mut c_void;
    type FileReleaseFn = unsafe extern "system" fn(file: *mut c_void);

    // Verified Scaleform::File vtable slot offsets (bytes -> usize indices).
    const FILE_VTBL_IS_VALID: usize = 0x10 / std::mem::size_of::<usize>();
    const FILE_VTBL_GET_LENGTH: usize = 0x30 / std::mem::size_of::<usize>();
    const FILE_VTBL_READ: usize = 0x50 / std::mem::size_of::<usize>();
    const FILE_VTBL_SEEK: usize = 0x70 / std::mem::size_of::<usize>();

    const MAX_GFX_READ_BYTES: usize = 64 * 1024 * 1024;

    struct HookState {
        orig_build_url: BuildUrlFn,
        orig_open_file: OpenFileFn,
        file_release: FileReleaseFn,
        trace: bool,
        dry_run: bool,
        probe_dir: Option<PathBuf>,
        /// Pinned patched `.gfx` byte buffers kept alive for `Scaleform::MemoryFile`.
        pinned_buffers: Mutex<Vec<Box<[u8]>>>,
        /// Lowercased resolved URLs seen via `BuildURL` matching `gamepad_icons*`.
        tracked_urls: Mutex<HashSet<String>>,
        /// Lowercased URLs already dumped in Stage 0 trace mode.
        dumped_movies: Mutex<HashSet<String>>,
        /// Ensures `kbm_preview_sheet.png` is written at most once per run.
        preview_written: Mutex<bool>,
    }

    // SAFETY: Function pointers and synchronized mutex-guarded buffers are
    // safely shared across Scaleform loading threads.
    unsafe impl Send for HookState {}
    // SAFETY: All interior state is either immutable or guarded by `Mutex`.
    unsafe impl Sync for HookState {}

    static HOOK_STATE: OnceLock<HookState> = OnceLock::new();

    /// Verifies build hash, `.text` prologues, and `.rdata` vtable slots, then
    /// swaps both vtable entries cleanly.
    ///
    /// # Safety
    /// `base..base + size` must be the mapped title PE image with no title
    /// threads running yet.
    pub(super) unsafe fn install_impl(
        base: usize,
        size: usize,
        original_hash: &str,
        cache_dir: &Path,
    ) -> InstallStatus {
        if original_hash != RETAIL_BUILD {
            tracing::warn!(
                build = original_hash,
                "mnk_ui: unsupported build; skipping Scaleform prompt hooks"
            );
            return InstallStatus::UnsupportedBuild;
        }

        let in_bounds = |rva: usize, len: usize| -> bool {
            rva.checked_add(len).is_some_and(|end| end <= size)
        };
        if !in_bounds(URL_BUILDER_VTABLE_SLOT, 8)
            || !in_bounds(URL_BUILDER_ORIG_FN, 32)
            || !in_bounds(FILE_OPENER_VTABLE_SLOT, 8)
            || !in_bounds(FILE_OPENER_ORIG_FN, 32)
            || !in_bounds(FILE_RELEASE_FN, 1)
            || !in_bounds(MEMORY_FILE_VTABLE_RVA, 8)
        {
            return InstallStatus::SiteMismatch("RVA outside mapped image");
        }

        // Verify 32-byte `.text` prologue hashes.
        let check_prologue = |rva: usize, expected_hash: &str| -> bool {
            // SAFETY: Bounds verified above inside mapped title image.
            let slice = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, 32) };
            blake3::hash(slice).to_hex().as_str() == expected_hash
        };
        if !check_prologue(URL_BUILDER_ORIG_FN, URL_BUILDER_PROLOGUE_HASH) {
            tracing::warn!("mnk_ui: sfURLBuilder::BuildURL prologue hash mismatch");
            return InstallStatus::SiteMismatch("sfURLBuilder::BuildURL prologue mismatch");
        }
        if !check_prologue(FILE_OPENER_ORIG_FN, FILE_OPENER_PROLOGUE_HASH) {
            tracing::warn!("mnk_ui: sfFileOpener::OpenFile prologue hash mismatch");
            return InstallStatus::SiteMismatch("sfFileOpener::OpenFile prologue mismatch");
        }

        // Verify relocated vtable slots currently point at the expected originals.
        let url_slot_ptr = (base + URL_BUILDER_VTABLE_SLOT) as *mut usize;
        let open_slot_ptr = (base + FILE_OPENER_VTABLE_SLOT) as *mut usize;
        // SAFETY: Both slots are 8-byte aligned pointers inside mapped `.rdata`.
        let cur_url_fn = unsafe { url_slot_ptr.read() };
        // SAFETY: Checked inside mapped `.rdata`.
        let cur_open_fn = unsafe { open_slot_ptr.read() };

        let expected_url_fn = base + URL_BUILDER_ORIG_FN;
        let expected_open_fn = base + FILE_OPENER_ORIG_FN;
        if cur_url_fn != expected_url_fn {
            tracing::warn!(
                found = format_args!("{cur_url_fn:#x}"),
                expected = format_args!("{expected_url_fn:#x}"),
                "mnk_ui: sfURLBuilder vtable slot mismatch"
            );
            return InstallStatus::SiteMismatch("sfURLBuilder vtable slot mismatch");
        }
        if cur_open_fn != expected_open_fn {
            tracing::warn!(
                found = format_args!("{cur_open_fn:#x}"),
                expected = format_args!("{expected_open_fn:#x}"),
                "mnk_ui: sfFileOpener vtable slot mismatch"
            );
            return InstallStatus::SiteMismatch("sfFileOpener vtable slot mismatch");
        }

        let trace = std::env::var("VICTORY_MNK_UI_TRACE").as_deref() == Ok("1");
        let dry_run = std::env::var("VICTORY_MNK_UI_DRY_RUN").as_deref() == Ok("1");

        // Stage 0 probe output directory: strictly validated outside the repo.
        let probe_dir = if trace {
            let dir = cache_dir.join("mnk_ui_probe");
            match victory_core::ensure_outside_repo(&dir) {
                Ok(()) => {
                    let _ = std::fs::create_dir_all(&dir);
                    tracing::info!(dir = %dir.display(), "mnk_ui: Stage 0 probe directory ready");
                    Some(dir)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "mnk_ui: refusing probe directory inside repository");
                    None
                }
            }
        } else {
            None
        };

        // SAFETY: Verified function addresses inside the mapped retail PE image.
        let orig_build_url: BuildUrlFn =
            unsafe { std::mem::transmute::<*const (), BuildUrlFn>(expected_url_fn as *const ()) };
        // SAFETY: Verified function address inside the mapped retail PE image.
        let orig_open_file: OpenFileFn =
            unsafe { std::mem::transmute::<*const (), OpenFileFn>(expected_open_fn as *const ()) };
        // SAFETY: Verified `Scaleform::RefCountImpl::Release` address in retail PE.
        let file_release: FileReleaseFn = unsafe {
            std::mem::transmute::<*const (), FileReleaseFn>((base + FILE_RELEASE_FN) as *const ())
        };

        let _ = HOOK_STATE.set(HookState {
            orig_build_url,
            orig_open_file,
            file_release,
            trace,
            dry_run,
            probe_dir,
            pinned_buffers: Mutex::new(Vec::new()),
            tracked_urls: Mutex::new(HashSet::new()),
            dumped_movies: Mutex::new(HashSet::new()),
            preview_written: Mutex::new(false),
        });

        // Patch `.rdata` vtable slots (temporarily PAGE_READWRITE, then restore).
        // SAFETY: Valid vtable slots inside mapped `.rdata`; no title threads run yet.
        if let Err(why) = unsafe { patch_vtable_slot(url_slot_ptr, hook_build_url as *const () as usize) } {
            return InstallStatus::ProtectFailed(why);
        }
        // SAFETY: Valid vtable slot inside mapped `.rdata`; if second fails, restore first.
        if let Err(why) = unsafe { patch_vtable_slot(open_slot_ptr, hook_open_file as *const () as usize) } {
            // SAFETY: Restoring first vtable slot to original function pointer.
            let _ = unsafe { patch_vtable_slot(url_slot_ptr, expected_url_fn) };
            return InstallStatus::ProtectFailed(why);
        }

        tracing::info!(
            trace,
            dry_run,
            url_slot = format_args!("{:#x}", URL_BUILDER_VTABLE_SLOT),
            open_slot = format_args!("{:#x}", FILE_OPENER_VTABLE_SLOT),
            "mnk_ui: Scaleform KBM UI prompt hooks installed"
        );
        InstallStatus::Installed { trace }
    }

    unsafe fn patch_vtable_slot(slot: *mut usize, new_fn: usize) -> Result<(), &'static str> {
        let mut old_protect = 0u32;
        // SAFETY: `slot` points to an 8-byte vtable slot in mapped `.rdata`.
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
        // SAFETY: Memory is writable right now and no title threads execute yet.
        unsafe { slot.write(new_fn) };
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
        Ok(())
    }

    /// Reads a bounded NUL-terminated C string safely without unbounded scans.
    unsafe fn read_bounded_cstr(ptr: *const c_char, max_len: usize) -> Option<String> {
        if (ptr as usize) < 0x10000 {
            return None;
        }
        let mut bytes = Vec::new();
        for i in 0..max_len {
            // SAFETY: Caller passes a valid C-string pointer from Scaleform.
            let b = unsafe { *(ptr.add(i) as *const u8) };
            if b == 0 {
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            bytes.push(b);
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Reads a `Scaleform::String` (`(*(s as *const usize) & !3) + 0x0c`).
    unsafe fn read_scaleform_string(s: *const c_void) -> Option<String> {
        if (s as usize) < 0x10000 {
            return None;
        }
        // SAFETY: `s` points to a `Scaleform::String` (1 pointer-sized `pData` field).
        let raw = unsafe { *(s as *const usize) };
        let desc = raw & !3usize;
        if desc < 0x10000 {
            return None;
        }
        let cstr = (desc + 0x0c) as *const c_char;
        // SAFETY: Scaleform `String::DataDesc` stores NUL-terminated UTF-8 at `+0x0c`.
        unsafe { read_bounded_cstr(cstr, 1024) }
    }

    unsafe fn file_vtable(file: *mut c_void) -> Option<*const usize> {
        if (file as usize) < 0x10000 {
            return None;
        }
        // SAFETY: First pointer of a C++ polymorphic `Scaleform::File` is its vtable.
        let vtbl = unsafe { *(file as *const *const usize) };
        if (vtbl as usize) < 0x10000 {
            return None;
        }
        Some(vtbl)
    }

    unsafe fn file_is_valid(file: *mut c_void) -> bool {
        // SAFETY: Delegated to validated `Scaleform::File` vtable check.
        let Some(vtbl) = (unsafe { file_vtable(file) }) else {
            return false;
        };
        // SAFETY: Slot `+0x10` is `Scaleform::File::IsValid()`.
        let f = unsafe {
            std::mem::transmute::<*const (), unsafe extern "system" fn(*mut c_void) -> u8>(
                *vtbl.add(FILE_VTBL_IS_VALID) as *const (),
            )
        };
        // SAFETY: Calling `IsValid()` on valid `Scaleform::File`.
        unsafe { f(file) != 0 }
    }

    unsafe fn file_get_length(file: *mut c_void) -> i32 {
        // SAFETY: Delegated to validated `Scaleform::File` vtable check.
        let Some(vtbl) = (unsafe { file_vtable(file) }) else {
            return -1;
        };
        // SAFETY: Slot `+0x30` is `Scaleform::File::GetLength()`.
        let f = unsafe {
            std::mem::transmute::<*const (), unsafe extern "system" fn(*mut c_void) -> i32>(
                *vtbl.add(FILE_VTBL_GET_LENGTH) as *const (),
            )
        };
        // SAFETY: Calling `GetLength()` on valid `Scaleform::File`.
        unsafe { f(file) }
    }

    unsafe fn file_seek(file: *mut c_void, offset: i32, origin: i32) -> i32 {
        // SAFETY: Delegated to validated `Scaleform::File` vtable check.
        let Some(vtbl) = (unsafe { file_vtable(file) }) else {
            return -1;
        };
        // SAFETY: Slot `+0x70` is `Scaleform::File::Seek(offset, origin)`.
        let f = unsafe {
            std::mem::transmute::<*const (), unsafe extern "system" fn(*mut c_void, i32, i32) -> i32>(
                *vtbl.add(FILE_VTBL_SEEK) as *const (),
            )
        };
        // SAFETY: Calling `Seek()` on valid `Scaleform::File`.
        unsafe { f(file, offset, origin) }
    }

    unsafe fn file_read_all(file: *mut c_void) -> Option<Vec<u8>> {
        // SAFETY: Validated `Scaleform::File` pointer.
        if !unsafe { file_is_valid(file) } {
            return None;
        }
        // SAFETY: Validated `Scaleform::File` pointer.
        let len = unsafe { file_get_length(file) };
        if len < 12 || (len as usize) > MAX_GFX_READ_BYTES {
            return None;
        }
        // SAFETY: Validated `Scaleform::File` pointer.
        let vtbl = unsafe { file_vtable(file) }?;
        // SAFETY: Slot `+0x50` is `Scaleform::File::Read(buf, num_bytes)`.
        let read_fn = unsafe {
            std::mem::transmute::<
                *const (),
                unsafe extern "system" fn(*mut c_void, *mut u8, i32) -> i32,
            >(*vtbl.add(FILE_VTBL_READ) as *const ())
        };
        // SAFETY: Seeking to beginning before reading full stream.
        if unsafe { file_seek(file, 0, 0) } < 0 {
            return None;
        }
        let total = len as usize;
        let mut buf = vec![0u8; total];
        let mut pos = 0usize;
        while pos < total {
            let chunk = (total - pos).min(i32::MAX as usize) as i32;
            // SAFETY: `buf.as_mut_ptr().add(pos)` has at least `chunk` writable bytes.
            let got = unsafe { read_fn(file, buf.as_mut_ptr().add(pos), chunk) };
            if got <= 0 {
                // SAFETY: Restore stream offset before returning `None`.
                let _ = unsafe { file_seek(file, 0, 0) };
                return None;
            }
            pos += got as usize;
        }
        Some(buf)
    }

    fn append_probe_log(state: &HookState, line: &str) {
        let Some(dir) = &state.probe_dir else {
            return;
        };
        let path = dir.join("trace.log");
        if victory_core::ensure_outside_repo(&path).is_err() {
            return;
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(f, "{line}");
        }
    }

    fn write_probe_artifacts(
        state: &HookState,
        url: &str,
        raw: &[u8],
        bindings: &MnkBindings,
    ) {
        let Some(dir) = &state.probe_dir else {
            return;
        };
        let key = url.to_ascii_lowercase();
        {
            let mut dumped = state.dumped_movies.lock().unwrap_or_else(|e| e.into_inner());
            if !dumped.insert(key) {
                return;
            }
        }
        if victory_core::ensure_outside_repo(dir).is_err() {
            return;
        }

        let stem = sanitize_stem(url);
        // The movie itself, to read its ActionScript offline (in the cache, never the repository).
        let movie_path = dir.join(format!("{stem}.gfx"));
        if victory_core::ensure_outside_repo(&movie_path).is_ok() {
            let _ = std::fs::write(&movie_path, raw);
        }
        if let Some(dump) = swf::build_probe_dump(url, raw) {
            let summary_path = dir.join(format!("{stem}_summary.txt"));
            if victory_core::ensure_outside_repo(&summary_path).is_ok() {
                let _ = std::fs::write(&summary_path, dump.summary_text);
            }
            if let Some(png) = dump.original_sheet_png {
                let sheet_path = dir.join(format!("{stem}_sheet.png"));
                if victory_core::ensure_outside_repo(&sheet_path).is_ok() {
                    let _ = std::fs::write(&sheet_path, png);
                    tracing::info!(
                        path = %sheet_path.display(),
                        "mnk_ui: Stage 0 wrote original Main_Button contact sheet"
                    );
                }
            }
        }

        // Write Style 1 KBM preview sheet once per run for visual QA.
        let write_preview = {
            let mut done = state.preview_written.lock().unwrap_or_else(|e| e.into_inner());
            if *done {
                false
            } else {
                *done = true;
                true
            }
        };
        if write_preview
            && let Some(png) = swf::render_kbm_preview_sheet(bindings)
        {
            let path = dir.join("kbm_preview_sheet.png");
            if victory_core::ensure_outside_repo(&path).is_ok() {
                let _ = std::fs::write(&path, png);
            }
        }
    }

    /// Attempts to open a pinned byte slice through `sfFileOpener::OpenFile`
    /// using Scaleform/RAGE `"memory:$<ptr>,<len>"` URL conventions.
    unsafe fn try_open_memory_file(
        state: &HookState,
        this: *const c_void,
        ptr: usize,
        len: usize,
        flags: i32,
        mode: i32,
    ) -> Option<(*mut c_void, &'static str)> {
        let candidates: [(&'static str, String); 5] = [
            ("memory:$%016X,%u,0", format!("memory:${ptr:016X},{len},0\0")),
            ("memory:$%016X,%u", format!("memory:${ptr:016X},{len}\0")),
            ("memory:$0x%x,%u", format!("memory:$0x{ptr:x},{len}\0")),
            ("memory:$%x,%u", format!("memory:${ptr:x},{len}\0")),
            ("memory:%016X,%u", format!("memory:{ptr:016X},{len}\0")),
        ];
        for (label, url) in candidates {
            // SAFETY: `url` is NUL-terminated ASCII; `this` is the live `sfFileOpener`.
            let file = unsafe {
                (state.orig_open_file)(this, url.as_ptr() as *const c_char, flags, mode)
            };
            if file.is_null() {
                continue;
            }
            // SAFETY: Non-null `Scaleform::File*` returned by `orig_open_file`.
            let valid = unsafe { file_is_valid(file) };
            // SAFETY: Non-null `Scaleform::File*` returned by `orig_open_file`.
            let got_len = unsafe { file_get_length(file) };
            if valid && got_len == len as i32 {
                return Some((file, label));
            }
            // SAFETY: Releasing invalid `Scaleform::File*` returned by failed probe format.
            unsafe { (state.file_release)(file) };
        }
        None
    }

    /// Hooked `sfURLBuilder::BuildURL`.
    unsafe extern "system" fn hook_build_url(
        this: *const c_void,
        ppath: *mut c_void,
        loc: *const c_void,
    ) {
        let Some(state) = HOOK_STATE.get() else {
            return;
        };
        // SAFETY: Always invoke the original `sfURLBuilder::BuildURL` first.
        unsafe { (state.orig_build_url)(this, ppath, loc) };

        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `[loc + 0x08]` is `Scaleform::String Filename`; `ppath` is output `Scaleform::String*`.
            let req = if (loc as usize) >= 0x10000 {
                unsafe { read_scaleform_string(loc.byte_add(0x08)) }.unwrap_or_default()
            } else {
                String::new()
            };
            // SAFETY: `ppath` is the output `Scaleform::String*` just populated by `orig_build_url`.
            let res = unsafe { read_scaleform_string(ppath as *const c_void) }.unwrap_or_default();

            if state.trace {
                tracing::info!(requested = %req, resolved = %res, "mnk_ui: BuildURL");
                append_probe_log(state, &format!("BuildURL: {req} -> {res}"));
            }

            let req_low = req.to_ascii_lowercase();
            let res_low = res.to_ascii_lowercase();
            if !res_low.is_empty()
                && (req_low.contains("gamepad_icons")
                    || res_low.contains("gamepad_icons")
                    || req_low.contains("input_icons")
                    || res_low.contains("input_icons")
                    || req_low.contains("control")
                    || req_low.contains("button"))
            {
                let mut tracked = state.tracked_urls.lock().unwrap_or_else(|e| e.into_inner());
                tracked.insert(res_low);
            }
        }));
    }

    thread_local! {
        static IN_OPEN_HOOK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    struct ReentryGuard;
    impl Drop for ReentryGuard {
        fn drop(&mut self) {
            IN_OPEN_HOOK.with(|f| f.set(false));
        }
    }

    /// Hooked `sfFileOpener::OpenFile`.
    unsafe extern "system" fn hook_open_file(
        this: *const c_void,
        url: *const c_char,
        flags: i32,
        mode: i32,
    ) -> *mut c_void {
        let Some(state) = HOOK_STATE.get() else {
            return std::ptr::null_mut();
        };

        // Re-entrancy guard for our own `try_open_memory_file` calls.
        let already_in = IN_OPEN_HOOK.with(|f| {
            let prev = f.get();
            if !prev {
                f.set(true);
            }
            prev
        });
        if already_in {
            // SAFETY: Forwarding directly to original `sfFileOpener::OpenFile`.
            return unsafe { (state.orig_open_file)(this, url, flags, mode) };
        }
        let _guard = ReentryGuard;

        // SAFETY: Reading bounded C-string URL passed by Scaleform.
        let url_str = unsafe { read_bounded_cstr(url, 1024) }.unwrap_or_default();

        // SAFETY: Open the original movie/asset stream first.
        let orig = unsafe { (state.orig_open_file)(this, url, flags, mode) };
        if orig.is_null() {
            return orig;
        }

        let result = catch_unwind(AssertUnwindSafe(|| -> *mut c_void {
            let url_low = url_str.to_ascii_lowercase();
            // Never read raw textures or audio/video streams.
            if url_low.ends_with(".dds")
                || url_low.ends_with(".bik")
                || url_low.ends_with(".bk2")
                || url_low.ends_with(".png")
                || url_low.ends_with(".jpg")
            {
                return orig;
            }

            let is_tracked = {
                let tracked = state.tracked_urls.lock().unwrap_or_else(|e| e.into_inner());
                tracked.contains(&url_low)
            };
            let is_icon_url = is_tracked
                || url_low.contains("gamepad_icons")
                || url_low.contains("input_icons");
            let is_swf_url = url_low.ends_with(".gfx")
                || url_low.ends_with(".swf")
                || url_low.starts_with("memory:$")
                || is_icon_url
                || url_low.contains("control")
                || url_low.contains("button");

            if !state.trace && !is_swf_url {
                return orig;
            }

            // SAFETY: `orig` is a live `Scaleform::File*` just returned by `orig_open_file`.
            let Some(raw) = (unsafe { file_read_all(orig) }) else {
                // SAFETY: Rewind before returning original stream.
                let _ = unsafe { file_seek(orig, 0, 0) };
                return orig;
            };

            let Some(quick) = swf::quick_inspect(&raw) else {
                if state.trace {
                    let magic_preview: String = raw
                        .iter()
                        .take(4)
                        .map(|&b| if b.is_ascii_graphic() { b as char } else { '.' })
                        .collect();
                    tracing::info!(
                        url = %url_str,
                        len = raw.len(),
                        magic = %magic_preview,
                        "mnk_ui: OpenFile (non-SWF)"
                    );
                    append_probe_log(
                        state,
                        &format!("OpenFile: {url_str} len={} magic={magic_preview} (non-SWF)", raw.len()),
                    );
                }
                // SAFETY: Rewind before returning original stream.
                let _ = unsafe { file_seek(orig, 0, 0) };
                return orig;
            };

            if state.trace {
                tracing::info!(
                    url = %url_str,
                    len = raw.len(),
                    magic = quick.magic.as_str(),
                    version = quick.version,
                    tags = quick.tag_count,
                    symbols = quick.symbol_count,
                    main_buttons = quick.main_button_count,
                    "mnk_ui: OpenFile (SWF/GFx)"
                );
                append_probe_log(
                    state,
                    &format!(
                        "OpenFile: {url_str} len={} magic={} v{} tags={} symbols={} main_buttons={}",
                        raw.len(),
                        quick.magic.as_str(),
                        quick.version,
                        quick.tag_count,
                        quick.symbol_count,
                        quick.main_button_count
                    ),
                );
            }

            let bindings = MnkBindings::load_or_default();
            let interesting_for_dump = quick.symbol_count > 0
                || is_icon_url
                || url_low.contains("control")
                || url_low.contains("pause")
                || url_low.contains("settings");
            if state.trace && interesting_for_dump {
                write_probe_artifacts(state, &url_str, &raw, &bindings);
            }

            // Stage 0 dry-run: test `memory:$...` round-trip non-destructively, then return `orig`.
            if state.dry_run {
                if state.trace && (quick.symbol_count > 0 && raw.len() < 100_000 || is_icon_url) {
                    let test_buf = raw.clone().into_boxed_slice();
                    let ptr = test_buf.as_ptr() as usize;
                    let len = test_buf.len();
                    // SAFETY: `test_buf` remains alive for the duration of the probe call.
                    if let Some((probe_file, fmt_name)) =
                        unsafe { try_open_memory_file(state, this, ptr, len, flags, mode) }
                    {
                        tracing::info!(
                            url = %url_str,
                            format = fmt_name,
                            len,
                            "mnk_ui: Stage 0 memory:$ round-trip SUCCEEDED"
                        );
                        append_probe_log(
                            state,
                            &format!("MemoryRoundTrip OK: {url_str} format={fmt_name} len={len}"),
                        );
                        // SAFETY: Releasing probe-only `Scaleform::File*`.
                        unsafe { (state.file_release)(probe_file) };
                    } else {
                        tracing::warn!(
                            url = %url_str,
                            "mnk_ui: Stage 0 memory:$ round-trip FAILED for all candidate formats"
                        );
                        append_probe_log(state, &format!("MemoryRoundTrip FAILED: {url_str}"));
                    }
                }
                // SAFETY: Rewind before returning original stream.
                let _ = unsafe { file_seek(orig, 0, 0) };
                return orig;
            }

            // Only patch movies that actually define `Main_Button_<N>` symbols.
            if quick.main_button_count == 0 {
                // SAFETY: Rewind before returning original stream.
                let _ = unsafe { file_seek(orig, 0, 0) };
                return orig;
            }

            let override_env = std::env::var("VICTORY_MNK_UI_MAP").ok();
            let button_map = parse_button_map_override(override_env.as_deref());
            let Some(report) =
                swf::patch_icon_movie(&raw, &bindings, &button_map, render::DEFAULT_ICON_HEIGHT)
            else {
                // SAFETY: Rewind before returning original stream.
                let _ = unsafe { file_seek(orig, 0, 0) };
                return orig;
            };

            let boxed = report.bytes.into_boxed_slice();
            let ptr = boxed.as_ptr() as usize;
            let len = boxed.len();

            // Pin the buffer BEFORE handing its address to Scaleform::MemoryFile.
            {
                let mut pinned = state.pinned_buffers.lock().unwrap_or_else(|e| e.into_inner());
                pinned.push(boxed);
            }

            // SAFETY: Pinned buffer lives for process lifetime; `this` is live `sfFileOpener`.
            if let Some((mem_file, fmt_name)) =
                unsafe { try_open_memory_file(state, this, ptr, len, flags, mode) }
            {
                tracing::info!(
                    url = %url_str,
                    replaced = report.replaced.len(),
                    unmatched = ?report.unmatched_button_ids,
                    patched_bytes = len,
                    memory_fmt = fmt_name,
                    "mnk_ui: served patched Style 1 KBM icon movie"
                );
                if state.trace {
                    append_probe_log(
                        state,
                        &format!(
                            "Patched OK: {url_str} replaced={} unmatched={:?} bytes={len} fmt={fmt_name}",
                            report.replaced.len(),
                            report.unmatched_button_ids
                        ),
                    );
                }
                // SAFETY: Original file is replaced by `mem_file`; release our ref to `orig`.
                unsafe { (state.file_release)(orig) };
                return mem_file;
            }

            tracing::warn!(
                url = %url_str,
                "mnk_ui: memory:$ open failed for all candidate formats; falling back to original file"
            );
            if state.trace {
                append_probe_log(state, &format!("Patched FALLBACK (memory:$ failed): {url_str}"));
            }
            // SAFETY: Rewind before falling back to original stream.
            let _ = unsafe { file_seek(orig, 0, 0) };
            orig
        }));

        match result {
            Ok(file) => file,
            Err(_) => {
                // SAFETY: Rewind before returning `orig` if any panic was caught.
                let _ = unsafe { file_seek(orig, 0, 0) };
                orig
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_valid_64_char_blake3_hex() {
        for hash in [
            RETAIL_BUILD,
            URL_BUILDER_PROLOGUE_HASH,
            FILE_OPENER_PROLOGUE_HASH,
            CREATE_MOVIE_BYTES_HASH,
            INPUT_ICON_CREATE_HASH,
        ] {
            assert_eq!(hash.len(), 64, "invalid hash len: {hash}");
            assert!(
                hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "non-hex hash: {hash}"
            );
        }
    }

    #[test]
    fn should_enable_follows_auto_on_off_and_trace_rules() {
        // Off by default when MNK is off.
        assert!(!should_enable_with(None, None, None, None));
        assert!(!should_enable_with(Some(""), None, Some("0"), None));

        // Auto-on when VICTORY_MNK=1 or VICTORY_MNK_BINDINGS is set.
        assert!(should_enable_with(None, None, Some("1"), None));
        assert!(should_enable_with(Some(""), None, Some("1"), None));
        assert!(should_enable_with(None, None, None, Some("C:\\bindings.ini")));

        // Explicit VICTORY_MNK=0 disables AUTO prompts even if a stale bindings path is set.
        assert!(!should_enable_with(None, None, Some("0"), Some("C:\\bindings.ini")));

        // Explicit VICTORY_MNK_UI=0 disables even with VICTORY_MNK=1.
        assert!(!should_enable_with(Some("0"), None, Some("1"), Some("bindings.ini")));

        // Explicit VICTORY_MNK_UI=1 enables even without VICTORY_MNK.
        assert!(should_enable_with(Some("1"), None, None, None));

        // Stage 0 trace always enables hooks.
        assert!(should_enable_with(Some("0"), Some("1"), None, None));
    }

    #[test]
    fn default_button_map_resolves_gta_pc_prompts_and_respects_rebinds() {
        use victory_core::mnk_bindings::{Direction, KeyGlyph, MnkBindings, MouseHighlight};

        let glyph_for_id = |b: &MnkBindings, id: u32| -> KeyGlyph {
            let action = DEFAULT_BUTTON_ID_MAP
                .iter()
                .find_map(|&(bid, act)| (bid == id).then_some(act))
                .expect("button id mapped");
            b.glyph_for(action)
        };

        let defaults = MnkBindings::shipped_defaults();
        assert_eq!(glyph_for_id(&defaults, 7), KeyGlyph::KeyCap("E".into()));
        assert_eq!(glyph_for_id(&defaults, 5), KeyGlyph::KeyCap("ALT".into()));
        assert_eq!(glyph_for_id(&defaults, 25), KeyGlyph::KeyCap("C".into()));
        assert_eq!(glyph_for_id(&defaults, 33), KeyGlyph::KeyCap("F".into()));
        assert_eq!(glyph_for_id(&defaults, 30), KeyGlyph::KeyCap("SHIFT".into()));
        assert_eq!(glyph_for_id(&defaults, 31), KeyGlyph::KeyCap("R".into()));
        assert_eq!(glyph_for_id(&defaults, 32), KeyGlyph::KeyCap("SPACE".into()));
        assert_eq!(glyph_for_id(&defaults, 34), KeyGlyph::KeyCap("TAB".into()));
        assert_eq!(glyph_for_id(&defaults, 36), KeyGlyph::KeyCap("Q".into()));
        assert_eq!(glyph_for_id(&defaults, 16), KeyGlyph::KeyCap("CTRL".into()));
        assert_eq!(glyph_for_id(&defaults, 35), KeyGlyph::Mouse(MouseHighlight::Right));
        assert_eq!(glyph_for_id(&defaults, 37), KeyGlyph::Mouse(MouseHighlight::Left));
        assert_eq!(glyph_for_id(&defaults, 38), KeyGlyph::KeyCap("ESC".into()));
        assert_eq!(glyph_for_id(&defaults, 39), KeyGlyph::KeyCap("V".into()));
        assert_eq!(
            glyph_for_id(&defaults, 8),
            KeyGlyph::DpadCluster {
                keys: [
                    "\u{2191}".into(),
                    "\u{2190}".into(),
                    "\u{2193}".into(),
                    "\u{2192}".into(),
                ],
                highlight: Some(Direction::All),
            }
        );

        // User rebinds in bindings.ini dynamically drive the Scaleform prompt glyphs.
        let custom = MnkBindings::parse("DpadRight = G\nRS = Mouse4\nY = E\n").unwrap();
        assert_eq!(glyph_for_id(&custom, 7), KeyGlyph::KeyCap("G".into()));
        assert_eq!(glyph_for_id(&custom, 25), KeyGlyph::Mouse(MouseHighlight::Side4));
        assert_eq!(glyph_for_id(&custom, 33), KeyGlyph::KeyCap("E".into()));
    }

    #[test]
    fn button_map_override_replaces_and_appends_entries() {
        let map = parse_button_map_override(Some("30=B, 99=Y, bad=entry, 31=BOGUS"));
        assert!(map.contains(&(30, PadAction::B)));
        assert!(!map.contains(&(30, PadAction::A)));
        assert!(map.contains(&(99, PadAction::Y)));
        assert!(map.contains(&(31, PadAction::B)));
    }

    #[test]
    fn sanitize_stem_strips_paths_and_unsafe_chars() {
        assert_eq!(
            sanitize_stem("platform:/scaleform/gamepad_icons_xboxseriesx.gfx"),
            "gamepad_icons_xboxseriesx"
        );
        assert_eq!(sanitize_stem("a/b/c:d?e.swf"), "d_e");
    }

    #[test]
    fn install_status_display_is_readable() {
        let s = InstallStatus::Installed { trace: false }.to_string();
        assert!(s.contains("Style 1"));
        let t = InstallStatus::Installed { trace: true }.to_string();
        assert!(t.contains("trace"));
    }
}
