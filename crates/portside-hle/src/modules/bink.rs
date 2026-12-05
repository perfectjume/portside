//! Skipping the title's Bink movies (`PORTSIDE_SKIP_BINK`). The title's own
//! Bink DLL stays loaded and opens every movie as before, but a movie that is
//! skipped is put on its last frame before its first one is shown and no
//! frame of it is decoded, so the title's own end-of-movie check ends it at
//! once. Off unless asked for: `1` skips the movies that do not loop (logos,
//! intros), `all` those that loop too (menu backgrounds, which then stay
//! dark).
//!
//! Only the exports a player loop calls on an open movie are wrapped; they
//! all take the movie first and at most three integer or pointer arguments,
//! so a wrapper passes all four argument registers on unchanged. Opening,
//! frame buffers, sound and the decoding threads go straight to the DLL.
//! Each movie is looked at once, on the first of these calls for it, when
//! its looping flag is final (`BinkSetWillLoop` may change it after opening).
//!
//! Imports bound by the loader are wrapped ([`SkipMovies`]): those of the
//! executable and its DLLs at startup (beneath the FidelityFX interposer,
//! which only looks at its own DLL), and those of DLLs the title loads
//! later; a Bink export looked up with `GetProcAddress` is not.
//!
//! Written by C-GDev (fork PR 613, 75fe122c; the idea from XCL PR #1053,
//! code written anew for Portside's loader), as carried in
//! CuteBooty/portside-8gb; moved under `modules` for this tree.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use portside_loader::{ImportResolver, Provenance, Resolution};
use portside_pe::ImportSymbol;

/// Which movies are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off,
    /// Movies that play once.
    NotLooping,
    All,
}

fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(value) = value.and_then(OsStr::to_str) else {
        return Mode::Off;
    };
    match value.trim() {
        "" | "0" => Mode::Off,
        "1" => Mode::NotLooping,
        v if v.eq_ignore_ascii_case("all") => Mode::All,
        v => {
            tracing::warn!(
                value = v,
                "PORTSIDE_SKIP_BINK: expected 1 or all; not skipping"
            );
            Mode::Off
        }
    }
}

/// The start of the player's movie structure (`HBINK` points at it).
#[repr(C)]
#[allow(dead_code)] // the layout; not every field is read
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame shown now, from 1.
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);

/// `open_flags`: the movie starts over after its last frame.
const WILL_LOOP: u32 = 0x80;

/// The wrapped exports, in the order of [`WRAPPERS`].
const NAMES: [&str; 9] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
];
const CLOSE: usize = 0;

type Export = extern "system" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 9] = [
    close,
    wait,
    should_skip,
    do_frame,
    do_frame_async,
    do_frame_async_multi,
    do_frame_async_wait,
    next_frame,
    goto,
];

/// The DLL's own address of each wrapped export (0 until bound).
static ORIGINALS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
/// The [`Mode`] the wrappers were bound with.
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);

/// How a tracked movie is handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Action {
    /// Forward all calls to the title's Bink DLL.
    PassThrough = 0,
    /// Startup intro/logo: jump straight to the last frame so boot stays fast.
    FastSkip = 1,
    /// Post-startup in-world clip (TVs, billboards): skip all CPU decoding while
    /// pacing `frame_num` at the movie's native frame rate so playlists do not
    /// thrash open/close/texture-creation every ~0.5 s.
    PacedSkip = 2,
}

impl Action {
    #[inline]
    fn from_meta(meta: u64) -> Self {
        match meta & 0x3 {
            1 => Self::FastSkip,
            2 => Self::PacedSkip,
            _ => Self::PassThrough,
        }
    }
}

#[derive(Clone, Copy)]
struct MovieState {
    action: Action,
    looping: bool,
    frame_us: u64,
    started_us: i64,
    last_tick_us: u64,
}

/// Lock-free inline slot for up to [`INLINE_CAP`] simultaneously open Bink movies.
struct InlineSlot {
    /// Movie pointer (`0` = free, [`CLAIMING`] = being initialized).
    addr: AtomicUsize,
    /// Packed `(frame_us << 3) | (u64::from(looping) << 2) | (action as u64)`.
    meta: AtomicU64,
    started_us: AtomicI64,
    last_tick_us: AtomicU64,
}

impl InlineSlot {
    const fn empty() -> Self {
        Self {
            addr: AtomicUsize::new(0),
            meta: AtomicU64::new(0),
            started_us: AtomicI64::new(0),
            last_tick_us: AtomicU64::new(0),
        }
    }

    #[inline]
    fn pack(action: Action, looping: bool, frame_us: u64) -> u64 {
        (frame_us << 3) | (u64::from(looping) << 2) | (action as u64)
    }
}

const INLINE_CAP: usize = 32;
/// Sentinel value (`align_of::<Movie>() == 4`, so `1` never aliases a real handle).
const CLAIMING: usize = 1;
/// Startup fast-skip window (seconds after first Bink movie seen). Boot logos and
/// intros finish immediately; later in-world playlists pace cleanly without decoding.
const DEFAULT_FAST_SKIP_SECS: u64 = 25;

static INLINE_MOVIES: [InlineSlot; INLINE_CAP] = [const { InlineSlot::empty() }; INLINE_CAP];
static OVERFLOW_LEN: AtomicUsize = AtomicUsize::new(0);
static OVERFLOW_MOVIES: RwLock<Option<HashMap<usize, MovieState>>> = RwLock::new(None);
static FIRST_MOVIE_AT: OnceLock<Instant> = OnceLock::new();
static FIRST_LOGGED: AtomicBool = AtomicBool::new(false);

fn fast_skip_window_us() -> u64 {
    static WINDOW_US: OnceLock<u64> = OnceLock::new();
    *WINDOW_US.get_or_init(|| {
        let secs = std::env::var("PORTSIDE_SKIP_BINK_FAST_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_FAST_SKIP_SECS);
        Duration::from_secs(secs).as_micros().min(u64::MAX as u128) as u64
    })
}

#[inline]
fn elapsed_us() -> u64 {
    FIRST_MOVIE_AT
        .get_or_init(Instant::now)
        .elapsed()
        .as_micros()
        .min(u64::MAX as u128) as u64
}

fn movie_frame_us(frame_rate: u32, frame_rate_div: u32) -> u64 {
    if frame_rate == 0 || frame_rate_div == 0 {
        return 33_333; // 30 fps fallback
    }
    let us = u64::from(frame_rate_div).saturating_mul(1_000_000) / u64::from(frame_rate);
    us.clamp(8_333, 1_000_000)
}

#[inline]
fn inline_start(addr: usize) -> usize {
    ((addr >> 4) ^ (addr >> 12)) & (INLINE_CAP - 1)
}

#[inline]
fn lookup_inline(addr: usize) -> Option<usize> {
    if addr & 1 != 0 {
        return None;
    }
    let start = inline_start(addr);
    for offset in 0..INLINE_CAP {
        let idx = (start + offset) & (INLINE_CAP - 1);
        if INLINE_MOVIES[idx].addr.load(Ordering::Acquire) == addr {
            return Some(idx);
        }
    }
    None
}

enum Entry {
    Inline(usize),
    Overflow(usize),
}

#[inline]
fn resolve(movie: *mut Movie) -> Entry {
    let addr = movie as usize;
    if let Some(idx) = lookup_inline(addr) {
        return Entry::Inline(idx);
    }
    resolve_slow(movie)
}

#[cold]
fn resolve_slow(movie: *mut Movie) -> Entry {
    let addr = movie as usize;
    if OVERFLOW_LEN.load(Ordering::Acquire) > 0 {
        let overflow = OVERFLOW_MOVIES.read().unwrap_or_else(|e| e.into_inner());
        if overflow.as_ref().is_some_and(|m| m.contains_key(&addr)) {
            return Entry::Overflow(addr);
        }
    }
    let mut overflow = OVERFLOW_MOVIES.write().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = lookup_inline(addr) {
        return Entry::Inline(idx);
    }
    if overflow.as_ref().is_some_and(|m| m.contains_key(&addr)) {
        return Entry::Overflow(addr);
    }
    let now_us = elapsed_us();
    // SAFETY: the title passes the handle the DLL opened; it points at
    // the movie structure, which starts with `Movie`.
    let m = unsafe { &*movie };
    let looping = m.open_flags & WILL_LOOP != 0;
    let skip = m.frames > 0 && (!looping || MODE.load(Ordering::Relaxed) == Mode::All as u8);
    let action = if !skip {
        Action::PassThrough
    } else if now_us < fast_skip_window_us() {
        Action::FastSkip
    } else {
        Action::PacedSkip
    };
    let frame_us = movie_frame_us(m.frame_rate, m.frame_rate_div);
    if !FIRST_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            width = m.width,
            height = m.height,
            frames = m.frames,
            looping,
            skip,
            ?action,
            "Bink movie (subsequent movies logged at debug)"
        );
    } else {
        tracing::debug!(
            width = m.width,
            height = m.height,
            frames = m.frames,
            looping,
            skip,
            ?action,
            "Bink movie"
        );
    }
    if addr & 1 == 0 {
        let start = inline_start(addr);
        for offset in 0..INLINE_CAP {
            let idx = (start + offset) & (INLINE_CAP - 1);
            let slot = &INLINE_MOVIES[idx];
            if slot.addr.load(Ordering::Acquire) == 0
                && slot
                    .addr
                    .compare_exchange(0, CLAIMING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                slot.meta
                    .store(InlineSlot::pack(action, looping, frame_us), Ordering::Relaxed);
                slot.started_us
                    .store(now_us.min(i64::MAX as u64) as i64, Ordering::Relaxed);
                slot.last_tick_us.store(now_us, Ordering::Relaxed);
                slot.addr.store(addr, Ordering::Release);
                return Entry::Inline(idx);
            }
        }
    }
    let map = overflow.get_or_insert_with(HashMap::new);
    if map
        .insert(
            addr,
            MovieState {
                action,
                looping,
                frame_us,
                started_us: now_us.min(i64::MAX as u64) as i64,
                last_tick_us: now_us,
            },
        )
        .is_none()
    {
        OVERFLOW_LEN.fetch_add(1, Ordering::Release);
    }
    Entry::Overflow(addr)
}

#[inline]
fn pin_to_last_frame(movie: *mut Movie) {
    // SAFETY: the title reads these fields; the DLL does not run for a
    // fast-skipped movie any more (except to close it).
    unsafe {
        let frames = (*movie).frames;
        if (*movie).frame_num != frames {
            (*movie).frame_num = frames;
        }
        if (*movie).last_frame_num != frames {
            (*movie).last_frame_num = frames;
        }
    }
}

#[inline]
fn entry_action(entry: &Entry) -> Action {
    match *entry {
        Entry::Inline(idx) => Action::from_meta(INLINE_MOVIES[idx].meta.load(Ordering::Relaxed)),
        Entry::Overflow(addr) => OVERFLOW_MOVIES
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&addr))
            .map_or(Action::PassThrough, |s| s.action),
    }
}

/// The address an import of `dll!name` found at `address` is bound to:
/// a wrapper when movies are skipped and it is a wrapped Bink export.
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    static FROM_ENV: OnceLock<Mode> = OnceLock::new();
    let mode = *FROM_ENV.get_or_init(|| {
        let mode = parse_mode(std::env::var_os("PORTSIDE_SKIP_BINK").as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Bink movies are skipped");
        }
        mode
    });
    wrap_with(mode, dll, name, address)
}

fn wrap_with(mode: Mode, dll: &str, name: &str, address: usize) -> usize {
    let is_bink = dll
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case("bink"));
    if mode == Mode::Off || !is_bink || address == 0 {
        return address;
    }
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    // One Bink DLL: the wrappers call the first one's exports.
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    MODE.store(mode as u8, Ordering::Relaxed);
    WRAPPERS[i] as usize
}

/// Calls the DLL's own export `i`.
fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

extern "system" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if !movie.is_null() {
        let addr = movie as usize;
        let mut removed = false;
        if addr & 1 == 0 {
            let start = inline_start(addr);
            for offset in 0..INLINE_CAP {
                let slot = &INLINE_MOVIES[(start + offset) & (INLINE_CAP - 1)];
                if slot.addr.load(Ordering::Acquire) == addr
                    && slot
                        .addr
                        .compare_exchange(addr, 0, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    removed = true;
                    break;
                }
            }
        }
        if !removed && OVERFLOW_LEN.load(Ordering::Acquire) > 0 {
            let mut overflow = OVERFLOW_MOVIES.write().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = overflow.as_mut()
                && map.remove(&addr).is_some()
            {
                OVERFLOW_LEN.fetch_sub(1, Ordering::Release);
            }
        }
    }
    forward(CLOSE, movie, a, b, c)
}

extern "system" fn wait(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if movie.is_null() {
        return forward(1, movie, a, b, c);
    }
    let entry = resolve(movie);
    match entry_action(&entry) {
        Action::PassThrough => forward(1, movie, a, b, c),
        Action::FastSkip => {
            pin_to_last_frame(movie);
            0
        }
        Action::PacedSkip => {
            let now_us = elapsed_us();
            let ready = match entry {
                Entry::Inline(idx) => {
                    let slot = &INLINE_MOVIES[idx];
                    let frame_us = slot.meta.load(Ordering::Relaxed) >> 3;
                    let last = slot.last_tick_us.load(Ordering::Relaxed);
                    if now_us.saturating_sub(last) >= frame_us {
                        slot.last_tick_us.store(now_us, Ordering::Relaxed);
                        true
                    } else {
                        false
                    }
                }
                Entry::Overflow(addr) => {
                    let mut overflow = OVERFLOW_MOVIES.write().unwrap_or_else(|e| e.into_inner());
                    overflow
                        .as_mut()
                        .and_then(|m| m.get_mut(&addr))
                        .is_some_and(|s| {
                            if now_us.saturating_sub(s.last_tick_us) >= s.frame_us {
                                s.last_tick_us = now_us;
                                true
                            } else {
                                false
                            }
                        })
                }
            };
            // `0` = ready for next frame; `1` = wait (still displaying current frame).
            usize::from(!ready)
        }
    }
}

/// Generates a wrapper for decode/skip exports (`$skipped` returned without
/// calling the DLL for both `FastSkip` and `PacedSkip`).
macro_rules! decode_wrapper {
    ($name:ident, $i:literal, $skipped:expr) => {
        extern "system" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
            if movie.is_null() {
                return forward($i, movie, a, b, c);
            }
            let entry = resolve(movie);
            match entry_action(&entry) {
                Action::PassThrough => forward($i, movie, a, b, c),
                Action::FastSkip => {
                    pin_to_last_frame(movie);
                    $skipped
                }
                Action::PacedSkip => {
                    // SAFETY: the title passes an open movie handle; no DLL decoding runs.
                    unsafe {
                        (*movie).last_frame_num = (*movie).frame_num;
                    }
                    $skipped
                }
            }
        }
    };
}

decode_wrapper!(should_skip, 2, 0);
decode_wrapper!(do_frame, 3, 0);
decode_wrapper!(do_frame_async, 4, 1);
decode_wrapper!(do_frame_async_multi, 5, 1);
decode_wrapper!(do_frame_async_wait, 6, 1);

#[inline]
fn paced_next_frame_num(
    now_us: i64,
    started_us: i64,
    frame_us: u64,
    frames: u32,
    looping: bool,
) -> u32 {
    if frames == 0 {
        return 0;
    }
    let elapsed_us = now_us.saturating_sub(started_us).max(0) as u64;
    let elapsed_frames = elapsed_us / frame_us.max(1);
    let next = if looping {
        (elapsed_frames % u64::from(frames)) as u32 + 1
    } else {
        (elapsed_frames + 1).min(u64::from(frames)) as u32
    };
    next.max(1)
}

extern "system" fn next_frame(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if movie.is_null() {
        return forward(7, movie, a, b, c);
    }
    let entry = resolve(movie);
    match entry_action(&entry) {
        Action::PassThrough => forward(7, movie, a, b, c),
        Action::FastSkip => {
            pin_to_last_frame(movie);
            0
        }
        Action::PacedSkip => {
            let now_us = elapsed_us().min(i64::MAX as u64) as i64;
            let (frame_us, started_us, looping) = match entry {
                Entry::Inline(idx) => {
                    let slot = &INLINE_MOVIES[idx];
                    let meta = slot.meta.load(Ordering::Relaxed);
                    (
                        (meta >> 3).max(1),
                        slot.started_us.load(Ordering::Relaxed),
                        (meta & 0x4) != 0,
                    )
                }
                Entry::Overflow(addr) => OVERFLOW_MOVIES
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .and_then(|m| m.get(&addr))
                    .map_or((33_333, now_us, false), |s| {
                        (s.frame_us.max(1), s.started_us, s.looping)
                    }),
            };
            // SAFETY: open movie handle; paced advance without invoking Bink decoder.
            unsafe {
                let frames = (*movie).frames;
                if frames > 0 {
                    let next = paced_next_frame_num(now_us, started_us, frame_us, frames, looping);
                    (*movie).frame_num = next;
                    (*movie).last_frame_num = next;
                }
            }
            0
        }
    }
}

extern "system" fn goto(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if movie.is_null() {
        return forward(8, movie, a, b, c);
    }
    let entry = resolve(movie);
    match entry_action(&entry) {
        Action::PassThrough => forward(8, movie, a, b, c),
        Action::FastSkip => {
            pin_to_last_frame(movie);
            0
        }
        Action::PacedSkip => {
            let now_us = elapsed_us();
            let now_i64 = now_us.min(i64::MAX as u64) as i64;
            // SAFETY: open movie handle; update frame position and sync pacing epoch.
            let target = unsafe {
                let frames = (*movie).frames.max(1);
                let target = (a as u32).clamp(1, frames);
                (*movie).frame_num = target;
                (*movie).last_frame_num = target;
                target
            };
            match entry {
                Entry::Inline(idx) => {
                    let slot = &INLINE_MOVIES[idx];
                    let frame_us = (slot.meta.load(Ordering::Relaxed) >> 3).max(1);
                    let offset = i64::from(target - 1).saturating_mul(frame_us.min(i64::MAX as u64) as i64);
                    slot.started_us
                        .store(now_i64.saturating_sub(offset), Ordering::Relaxed);
                    slot.last_tick_us.store(now_us, Ordering::Relaxed);
                }
                Entry::Overflow(addr) => {
                    let mut overflow = OVERFLOW_MOVIES.write().unwrap_or_else(|e| e.into_inner());
                    if let Some(s) = overflow.as_mut().and_then(|m| m.get_mut(&addr)) {
                        let offset = i64::from(target - 1)
                            .saturating_mul(s.frame_us.max(1).min(i64::MAX as u64) as i64);
                        s.started_us = now_i64.saturating_sub(offset);
                        s.last_tick_us = now_us;
                    }
                }
            }
            0
        }
    }
}

#[cfg(test)]
fn tracked_movie_count() -> usize {
    let inline = INLINE_MOVIES
        .iter()
        .filter(|slot| slot.addr.load(Ordering::Acquire) > CLAIMING)
        .count();
    let overflow = OVERFLOW_MOVIES
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, HashMap::len);
    inline + overflow
}

/// Resolves through `inner`, binding the title's Bink exports to the
/// wrappers above when `PORTSIDE_SKIP_BINK` asks for it.
pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_values() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(mode(""), Mode::Off);
        assert_eq!(mode("0"), Mode::Off);
        assert_eq!(mode("1"), Mode::NotLooping);
        assert_eq!(mode("all"), Mode::All);
        assert_eq!(mode(" ALL "), Mode::All);
        assert_eq!(mode("yes"), Mode::Off);
    }

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static CLOSED: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn dll_wait(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        7
    }
    extern "system" fn dll_next(movie: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the test's own movie.
        unsafe { (*movie).frame_num += 1 };
        0
    }
    extern "system" fn dll_close(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
        CLOSED.fetch_add(1, Ordering::Relaxed);
        0
    }

    fn movie(frames: u32, open_flags: u32) -> Box<Movie> {
        Box::new(Movie {
            width: 1920,
            height: 1080,
            frames,
            frame_num: 1,
            last_frame_num: 0,
            frame_rate: 30,
            frame_rate_div: 1,
            read_error: 0,
            open_flags,
        })
    }

    // The wrappers' state is global, so all of it in one test.
    #[test]
    fn skips_movies_and_passes_the_rest_through() {
        let bind = |mode, dll: &str, name: &str, f: Export| -> Export {
            let address = wrap_with(mode, dll, name, f as usize);
            // SAFETY: either `f` or a wrapper of the same type.
            unsafe { std::mem::transmute::<usize, Export>(address) }
        };
        let dll = "Bink2Scarlett.dll";
        // Off, other DLLs and exports that are not wrapped stay as they are.
        assert_eq!(wrap_with(Mode::Off, dll, "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Mode::All, "game.dll", "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_with(Mode::All, dll, "BinkGetRects", 0x1000), 0x1000);

        let wait = bind(Mode::NotLooping, dll, "BinkWait", dll_wait);
        let next = bind(Mode::NotLooping, dll, "BinkNextFrame", dll_next);
        let close = bind(Mode::NotLooping, dll, "BinkClose", dll_close);
        let do_async = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncMulti", dll_wait);
        assert_ne!(wait as usize, dll_wait as *const () as usize);
        // A second Bink DLL keeps its own exports.
        assert_eq!(
            wrap_with(Mode::NotLooping, "bink2other.dll", "BinkWait", 0x2000),
            0x2000
        );

        // A movie that plays once is on its last frame at its first wait,
        // and stays there; the DLL is not called until it is closed.
        let mut intro = movie(300, 0);
        let intro_ptr: *mut Movie = &mut *intro;
        assert_eq!(wait(intro_ptr, 0, 0, 0), 0);
        assert_eq!((intro.frame_num, intro.last_frame_num), (300, 300));
        assert_eq!(do_async(intro_ptr, 0, 0, 0), 1);
        assert_eq!(next(intro_ptr, 0, 0, 0), 0);
        assert_eq!(intro.frame_num, 300);
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);

        // A looping one plays.
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 7);
        next(menu_ptr, 0, 0, 0);
        assert_eq!(menu.frame_num, 2);
        assert_eq!(CALLS.load(Ordering::Relaxed), 2);

        close(intro_ptr, 0, 0, 0);
        close(menu_ptr, 0, 0, 0);
        assert_eq!(CLOSED.load(Ordering::Relaxed), 2);
        assert_eq!(tracked_movie_count(), 0);

        // With `all`, looping movies are skipped too (decided per movie,
        // when it is first seen).
        bind(Mode::All, dll, "BinkWait", dll_wait);
        let mut menu = movie(120, WILL_LOOP);
        let menu_ptr: *mut Movie = &mut *menu;
        assert_eq!(wait(menu_ptr, 0, 0, 0), 0);
        assert_eq!(menu.frame_num, 120);
        close(menu_ptr, 0, 0, 0);
        // A null handle (a failed open) goes to the DLL.
        assert_eq!(wait(std::ptr::null_mut(), 0, 0, 0), 7);

        // Native frame-time calculation handles NTSC, 60 fps, and zero-division guards.
        assert_eq!(movie_frame_us(30, 1), 33_333);
        assert_eq!(movie_frame_us(30_000, 1001), 33_366);
        assert_eq!(movie_frame_us(60, 1), 16_666);
        assert_eq!(movie_frame_us(0, 0), 33_333);

        // Exceeding INLINE_CAP (32) spills cleanly into OVERFLOW_MOVIES and cleans up on close.
        let mut many: Vec<Box<Movie>> = (0..40).map(|_| movie(90, 0)).collect();
        for m in &mut many {
            let ptr: *mut Movie = &mut **m;
            assert_eq!(wait(ptr, 0, 0, 0), 0);
            assert_eq!(m.frame_num, 90);
        }
        assert_eq!(tracked_movie_count(), 40);
        assert_eq!(OVERFLOW_LEN.load(Ordering::Acquire), 40 - INLINE_CAP);
        for m in &mut many {
            let ptr: *mut Movie = &mut **m;
            close(ptr, 0, 0, 0);
        }
        assert_eq!(tracked_movie_count(), 0);
        assert_eq!(OVERFLOW_LEN.load(Ordering::Acquire), 0);

        // Deterministic pacing math (non-looping clamps at last frame, looping wraps).
        assert_eq!(paced_next_frame_num(0, 0, 33_333, 900, false), 1);
        assert_eq!(paced_next_frame_num(100_000, 0, 33_333, 900, false), 4);
        assert_eq!(paced_next_frame_num(30_000_000, 0, 33_333, 900, false), 900);
        assert_eq!(paced_next_frame_num(30_000_000, 0, 33_333, 900, true), 1);
        // Far `BinkGoto` seeks produce negative `started_us` relative to session start and stay accurate.
        assert_eq!(paced_next_frame_num(10_000, -1_623_317, 33_333, 900, false), 50);

        // Post-startup in-world clips (`Action::PacedSkip`) do not slam `frame_num = frames`,
        // avoiding open/close/texture-creation thrashing every 0.5 s while still skipping decode.
        let mut tv = movie(900, 0);
        let tv_ptr: *mut Movie = &mut *tv;
        let tv_addr = tv_ptr as usize;
        let now_us = elapsed_us();
        let slot = &INLINE_MOVIES[inline_start(tv_addr)];
        // Use a 2 ms frame interval so real wall-clock sleep tests `wait()` + `next()` reliably.
        slot.meta
            .store(InlineSlot::pack(Action::PacedSkip, false, 2_000), Ordering::Relaxed);
        slot.started_us
            .store(now_us.min(i64::MAX as u64) as i64, Ordering::Relaxed);
        slot.last_tick_us.store(now_us, Ordering::Relaxed);
        slot.addr.store(tv_addr, Ordering::Release);

        let calls_before = CALLS.load(Ordering::Relaxed);
        // Immediately after open: BinkWait asks the title to wait (returns 1), frame stays at 1.
        assert_eq!(wait(tv_ptr, 0, 0, 0), 1);
        assert_eq!(tv.frame_num, 1);
        // Decode calls return done without invoking the Bink DLL.
        assert_eq!(do_async(tv_ptr, 0, 0, 0), 1);
        assert_eq!(CALLS.load(Ordering::Relaxed), calls_before);
        // After >= 10 ms (~5+ frames at 2 ms/frame): BinkWait returns 0 and BinkNextFrame advances.
        std::thread::sleep(Duration::from_millis(10));
        assert_eq!(wait(tv_ptr, 0, 0, 0), 0);
        assert_eq!(next(tv_ptr, 0, 0, 0), 0);
        assert!(
            tv.frame_num >= 3 && tv.frame_num < tv.frames,
            "paced frame_num={}",
            tv.frame_num
        );
        // Goto seeks cleanly without calling the DLL and preserves far frame position on next().
        let goto_fn = bind(Mode::NotLooping, dll, "BinkGoto", dll_wait);
        assert_eq!(goto_fn(tv_ptr, 50, 0, 0), 0);
        assert_eq!(tv.frame_num, 50);
        assert_eq!(next(tv_ptr, 0, 0, 0), 0);
        assert!(tv.frame_num >= 50 && tv.frame_num < tv.frames);
        assert_eq!(CALLS.load(Ordering::Relaxed), calls_before);
        close(tv_ptr, 0, 0, 0);
        assert_eq!(tracked_movie_count(), 0);
    }
}
