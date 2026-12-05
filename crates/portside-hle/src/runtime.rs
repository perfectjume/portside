//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
    crate::image_watch::start(base);
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: RwLock<Vec<(usize, PathBuf)>> = RwLock::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.write().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.write().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.read().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.read().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

static TITLE_ARGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// The arguments the title's `main` gets (those after `--`). Set once, before
/// the title starts; later calls are ignored.
pub fn set_title_args(args: Vec<String>) {
    let _ = TITLE_ARGS.set(args);
}

pub fn title_args() -> &'static [String] {
    TITLE_ARGS.get().map_or(&[], Vec::as_slice)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
}

impl Title {
    /// Id, store id and storage quota from the manifest (zero or empty
    /// where it has none); the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        let elements = elements(text);
        let get = |path: &str| {
            elements
                .iter()
                .find(|(p, _)| p == path)
                .map(|(_, text)| text.as_str())
        };
        let id = get("Game/TitleId").and_then(|v| u32::from_str_radix(v, 16).ok());
        let storage_mb = get("Game/PersistentLocalStorage/SizeMB").and_then(|v| v.parse().ok());
        Title {
            id: id.unwrap_or(0),
            store_id: get("Game/StoreId").unwrap_or_default().to_owned(),
            storage: PathBuf::new(),
            storage_bytes: storage_mb.unwrap_or(0) << 20,
        }
    }

    /// Where game saves live: next to persistent local storage, under the
    /// data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }
}

/// The trimmed text of one element: comments inside it are skipped, not
/// treated as the end of its value. A manifest generator can write
/// `<TitleId><!-- generated -->639AA8DD</TitleId>`, which must still give
/// the title's id rather than an empty field.
fn field_text(rest: &str) -> String {
    let mut out = String::new();
    let mut rest = rest;
    loop {
        let Some(open) = rest.find('<') else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open]);
        if rest[open..].starts_with("<!--") {
            let Some(end) = rest[open..].find("-->") else {
                break;
            };
            rest = &rest[open + end + 3..];
        } else {
            // A child element, a closing tag or anything else ends the text.
            break;
        }
    }
    out.trim().to_owned()
}

/// Each element of an XML text as its path from the root (`Game/TitleId`)
/// and its trimmed text up to the first child, the predefined entities
/// decoded; comments, CDATA sections, declarations and attributes are
/// skipped.
fn elements(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut path: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open..];
        let end = if rest.starts_with("<!--") {
            rest.find("-->").map(|e| e + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|e| e + 3)
        } else {
            tag_end(rest)
        };
        let Some(end) = end else { break };
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            if let Some(at) = path.iter().rposition(|n| *n == name.trim()) {
                path.truncate(at);
            }
            continue;
        }
        let closed = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        path.push(name);
        let body = field_text(rest);
        let body = [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")]
            .iter()
            .fold(body, |b, (entity, c)| b.replace(entity, c));
        out.push((path.join("/"), body));
        if closed {
            path.pop();
        }
    }
    out
}

/// Where the tag that starts `text` ends, past its `>`; a `>` in a quoted
/// attribute value is part of the value (XML allows it there unescaped).
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    for (at, c) in text.char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(open), _) if c == open => quote = None,
            (None, '>') => return Some(at + 1),
            _ => {}
        }
    }
    None
}

static TITLE: RwLock<Option<Title>> = RwLock::new(None);

pub fn set_title(title: Title) {
    *TITLE.write().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

/// Gives the process the console's millisecond timers. Titles pace
/// themselves with short waits (the title's audio mixer sleeps
/// about 4 ms per 5.3 ms block) and cannot tune the timer on the console;
/// a desktop process waits in 15.6 ms ticks unless it asks for finer ones,
/// and Windows 11 drops that request while the window is hidden unless the
/// process opts out. Process-wide, for the whole run.
#[cfg(windows)]
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };
    // Also: the system does not run this process at reduced speed (its
    // "efficiency mode": lower clock, the slow cores of a hybrid processor)
    // when its window is not the one in front, as while its owner works in
    // another window or streams. The console has eight cores alike and no
    // such mode. `PORTSIDE_EFFICIENCY_MODE=1` leaves the system its choice.
    let execution = if std::env::var_os("PORTSIDE_EFFICIENCY_MODE").is_some_and(|v| v == "1") {
        0
    } else {
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    };
    let keep = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION | execution,
        StateMask: 0,
    };
    // SAFETY: plain process settings; `keep` outlives the call.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const keep).cast(),
            size_of_val(&keep) as u32,
        );
        timeBeginPeriod(1);
    }
    request_half_ms_timer();
    ahead_of_other_programs();
}

/// Tightens the process timer resolution from 1.0 ms (`timeBeginPeriod(1)`) to
/// 0.5 ms (5,000 × 100 ns) via `ntdll!NtSetTimerResolution`, halving sleep and
/// audio-wait overshoot. `PORTSIDE_TIMER_RES_1MS=1` keeps the 1 ms resolution.
#[cfg(windows)]
fn request_half_ms_timer() {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    if std::env::var_os("PORTSIDE_TIMER_RES_1MS").is_some_and(|v| v == "1") {
        return;
    }
    type FarProc = unsafe extern "system" fn() -> isize;
    type NtQueryTimerResolution = unsafe extern "system" fn(*mut u32, *mut u32, *mut u32) -> i32;
    type NtSetTimerResolution = unsafe extern "system" fn(u32, u8, *mut u32) -> i32;
    // SAFETY: `ntdll.dll` is mapped for the lifetime of the process and the
    // prototypes match NT's exported timer-resolution routines.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        if ntdll.is_null() {
            return;
        }
        let Some(query) = GetProcAddress(ntdll, c"NtQueryTimerResolution".as_ptr().cast()) else {
            return;
        };
        let Some(set) = GetProcAddress(ntdll, c"NtSetTimerResolution".as_ptr().cast()) else {
            return;
        };
        let query = std::mem::transmute::<FarProc, NtQueryTimerResolution>(query);
        let set = std::mem::transmute::<FarProc, NtSetTimerResolution>(set);
        let (mut min_res, mut max_res, mut cur_res) = (0u32, 0u32, 0u32);
        if query(&mut min_res, &mut max_res, &mut cur_res) < 0 {
            return;
        }
        let desired = max_res.max(5000);
        let mut actual = 0u32;
        let status = set(desired, 1, &mut actual);
        tracing::info!(
            status,
            min_100ns = min_res,
            max_100ns = max_res,
            desired_100ns = desired,
            actual_100ns = actual,
            "requested 0.5 ms system timer resolution (PORTSIDE_TIMER_RES_1MS=1: keep 1 ms)"
        );
    }
}

/// The title's streaming thread runs below normal priority (on the console
/// nobody else wants its core) and does all of the title's loading: a
/// program that keeps the processors busy at normal priority (a build, a
/// virus scan) starved it, loading took 40 to 60 s instead of 28 to 33, and
/// the opening ran without the models that were to be there (runs cpu-1,
/// play-1125-0203). The process runs above normal, as long as it runs.
/// `PORTSIDE_PROCESS_PRIORITY=normal`: as it was started.
#[cfg(windows)]
fn ahead_of_other_programs() {
    use windows_sys::Win32::System::Threading::{ABOVE_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass};
    if std::env::var_os("PORTSIDE_PROCESS_PRIORITY").is_some_and(|v| v == "normal" || v == "0") {
        return;
    }
    // SAFETY: a plain process setting.
    let set = unsafe { SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS) } != 0;
    tracing::info!(set, "the process runs above normal priority (PORTSIDE_PROCESS_PRIORITY=normal: not)");
}

/// High-precision hybrid wait backed by a thread-local Windows high-resolution
/// waitable timer (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`) plus a short
/// sub-millisecond `spin_loop` tail.
pub fn sleep_precise(dur: std::time::Duration) {
    portside_loader::frame_rate::sleep_precise(dur);
}

#[cfg(windows)]
fn precise_sleep_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("PORTSIDE_PRECISE_SLEEP").is_none_or(|v| v != "0")
    })
}

/// Maximum millisecond sleep duration routed through the zero-spin
/// high-resolution waitable timer (covers 1 ms polling, 2–3 ms high-FPS polls,
/// 4 ms audio mixer ticks, 8 ms 120 FPS, and 16 ms 60 FPS without affecting
/// long idle waits).
#[cfg(windows)]
const PRECISE_SLEEP_MAX_MS: u32 = 16;

/// Zero-spin high-resolution wait for `ms` milliseconds (`ms >= 1`), backed by
/// a thread-local `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` waitable timer.
///
/// Title worker threads (DirectStorage completion pollers, streaming workers,
/// and the ~4 ms audio mixer) call `Sleep(1..=16)` in tight loops. Routing them
/// through [`sleep_precise`]'s 400 µs `spin_loop` tail burns ~40% of a P-core
/// per `Sleep(1)` thread; Windows' high-resolution waitable timer alone already
/// achieves ~0.5 ms OS wake resolution with 0% CPU busy-spin (dedicated frame
/// pacing lives in `portside-gpu::frame`).
///
/// Returns `true` when the waitable timer completed the wait, or `false` if
/// unavailable (e.g. during TLS teardown or on pre-1803 Windows) so the caller
/// can fall back to Win32 `Sleep` / `SleepEx`.
#[cfg(windows)]
fn sleep_high_res_ms(ms: u32) -> bool {
    use std::cell::Cell;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE,
        SetWaitableTimerEx, TIMER_ALL_ACCESS, WaitForSingleObject,
    };

    struct TimerHandle(HANDLE);
    impl Drop for TimerHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: handle created by `CreateWaitableTimerExW` for this thread.
                let _ = unsafe { CloseHandle(self.0) };
            }
        }
    }

    enum TimerSlot {
        Uninit,
        Unavailable,
        Ready(TimerHandle),
    }

    thread_local! {
        static HIGH_RES_TIMER: Cell<TimerSlot> = const { Cell::new(TimerSlot::Uninit) };
    }

    if ms == 0 {
        return false;
    }

    // Relative due time in negative 100 ns intervals (1 ms = 10,000 × 100 ns).
    // Full duration with zero busy-spin tail subtracted.
    let due = -(i64::from(ms) * 10_000);
    HIGH_RES_TIMER
        .try_with(|slot| {
            let mut state = slot.replace(TimerSlot::Unavailable);
            if matches!(state, TimerSlot::Uninit) {
                // SAFETY: unnamed auto-reset high-resolution waitable timer with
                // default security attributes; cached per thread to avoid
                // per-sleep Create/CloseHandle syscall overhead.
                let raw = unsafe {
                    CreateWaitableTimerExW(
                        std::ptr::null(),
                        std::ptr::null(),
                        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                        TIMER_ALL_ACCESS,
                    )
                };
                state = if raw.is_null() {
                    TimerSlot::Unavailable
                } else {
                    TimerSlot::Ready(TimerHandle(raw))
                };
            }
            let waited = if let TimerSlot::Ready(h) = &state {
                // SAFETY: `h.0` is a valid waitable timer owned by this thread
                // and `&due` points to a live stack `i64`.
                let set = unsafe {
                    SetWaitableTimerEx(
                        h.0,
                        &due,
                        0,
                        None,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                    )
                };
                if set != 0 {
                    // SAFETY: `h.0` was just armed with a finite relative due
                    // time (`1..=16 ms`); waiting with `INFINITE` avoids arming
                    // a redundant second kernel timeout timer.
                    unsafe { WaitForSingleObject(h.0, INFINITE) == WAIT_OBJECT_0 }
                } else {
                    false
                }
            } else {
                false
            };
            slot.set(state);
            waited
        })
        .unwrap_or(false)
}

#[cfg(windows)]
extern "system" fn precise_sleep(ms: u32) {
    if ms == 0 {
        // SAFETY: cheap thread-slice yield without touching any timer syscall.
        let _ = unsafe { windows_sys::Win32::System::Threading::SwitchToThread() };
        return;
    }
    if ms <= PRECISE_SLEEP_MAX_MS && precise_sleep_enabled() && sleep_high_res_ms(ms) {
        return;
    }
    // SAFETY: forwards long sleeps (> 16 ms), timer fallback, or opt-out directly to Win32 Sleep.
    unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
}

#[cfg(windows)]
extern "system" fn precise_sleep_ex(ms: u32, alertable: i32) -> u32 {
    if alertable == 0 {
        if ms == 0 {
            // SAFETY: non-alertable 0 ms yield without touching any timer syscall.
            let _ = unsafe { windows_sys::Win32::System::Threading::SwitchToThread() };
            return 0;
        }
        if ms <= PRECISE_SLEEP_MAX_MS && precise_sleep_enabled() && sleep_high_res_ms(ms) {
            return 0;
        }
    }
    // SAFETY: forwards alertable waits, long sleeps (> 16 ms), timer fallback, or opt-out directly to Win32 SleepEx.
    unsafe { windows_sys::Win32::System::Threading::SleepEx(ms, alertable) }
}

/// Wraps host pass-through `Sleep` / `SleepEx` imports with a zero-spin
/// high-resolution waitable timer for short sleeps (`1..=16 ms`) and
/// `SwitchToThread` for `0 ms` yields, avoiding Windows' coarse 15.6 ms timer
/// without burning P-cores in a busy-spin tail.
/// Opt out via `PORTSIDE_PRECISE_SLEEP=0`.
#[cfg(windows)]
pub(crate) fn wrap_sleep(name: &str, address: usize) -> usize {
    match name {
        "Sleep" => precise_sleep as *const () as usize,
        "SleepEx" => precise_sleep_ex as *const () as usize,
        _ => address,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quoted_angle_bracket_does_not_end_its_tag() {
        let text = "<Game><ShellVisuals DefaultDisplayName=\"A > B\" Description='x>y'/>\
                    <TitleId>639AA8DD</TitleId>\
                    <PersistentLocalStorage><SizeMB>64</SizeMB></PersistentLocalStorage></Game>";
        let t = Title::from_manifest(text);
        assert_eq!((t.id, t.storage_bytes), (0x639A_A8DD, 64 << 20));
    }

    #[test]
    fn reads_title_id_store_id_and_storage_quota() {
        let text = "\u{feff}<?xml version=\"1.0\"?>\n<Game configVersion=\"1\">\
                    <!-- <TitleId>00000000</TitleId> -->\
                    <Identity Name=\"x\"/>\n  <TitleId>639AA8DD</TitleId>\n\
                    <![CDATA[ <TitleId>1</TitleId> ]]>                    <StoreId>9&amp;C</StoreId><Other><SizeMB>7</SizeMB></Other>\
                    <PersistentLocalStorage>\n  <SizeMB>1024</SizeMB> <!-- c -->\n\
                    </PersistentLocalStorage></Game>";
        let t = Title::from_manifest(text);
        assert_eq!((t.id, t.storage_bytes), (0x639A_A8DD, 1024 << 20));
        assert_eq!(t.store_id, "9&C");
        assert_eq!(Title::from_manifest("").storage_bytes, 0);
    }

    #[test]
    fn inline_comments_do_not_truncate_a_field() {
        let text = "<Game>\
            <TitleId><!-- generated -->639AA8DD</TitleId>\
            <StoreId>9&amp;<!-- keep -->C</StoreId>\
            <PersistentLocalStorage><SizeMB><!-- n -->1024</SizeMB></PersistentLocalStorage>\
            </Game>";
        let t = Title::from_manifest(text);
        assert_eq!(t.id, 0x639A_A8DD);
        assert_eq!(t.store_id, "9&C");
        assert_eq!(t.storage_bytes, 1024 << 20);
    }

    #[cfg(windows)]
    #[test]
    fn wrap_sleep_intercepts_sleep_and_sleep_ex() {
        assert_eq!(wrap_sleep("Sleep", 0x1234), precise_sleep as *const () as usize);
        assert_eq!(wrap_sleep("SleepEx", 0x1234), precise_sleep_ex as *const () as usize);
        assert_eq!(wrap_sleep("GetTickCount", 0x1234), 0x1234);

        // 0 ms yields via SwitchToThread without touching a waitable timer.
        precise_sleep(0);
        assert_eq!(precise_sleep_ex(0, 0), 0);
        assert_eq!(precise_sleep_ex(0, 1), 0);
        assert!(!sleep_high_res_ms(0));

        let start = std::time::Instant::now();
        precise_sleep(2);
        assert!(start.elapsed() >= std::time::Duration::from_millis(2));
    }

    #[cfg(windows)]
    #[test]
    fn sleep_1ms_uses_high_res_timer_without_regression() {
        let start = std::time::Instant::now();
        let used_high_res = sleep_high_res_ms(1);
        let direct = start.elapsed();
        if used_high_res {
            assert!(
                direct >= std::time::Duration::from_millis(1),
                "high-res Sleep(1) woke early: {direct:?}"
            );
        }

        let start = std::time::Instant::now();
        precise_sleep(1);
        let single = start.elapsed();
        assert!(
            single >= std::time::Duration::from_millis(1),
            "precise_sleep(1) woke early: {single:?}"
        );

        let start = std::time::Instant::now();
        assert_eq!(precise_sleep_ex(1, 0), 0);
        let single_ex = start.elapsed();
        assert!(
            single_ex >= std::time::Duration::from_millis(1),
            "precise_sleep_ex(1, 0) woke early: {single_ex:?}"
        );

        // Repeated 1 ms waits reuse the cached thread-local waitable timer
        // handle and avoid Windows' coarse 15.6 ms default OS tick.
        let start = std::time::Instant::now();
        for _ in 0..8 {
            precise_sleep(1);
        }
        let batch = start.elapsed();
        assert!(
            batch >= std::time::Duration::from_millis(8),
            "8x precise_sleep(1) woke early: {batch:?}"
        );
        if used_high_res && precise_sleep_enabled() {
            // 8 coarse 15.6 ms OS sleeps would take ~125 ms; zero-spin high-res
            // waitable timers complete in ~10-13 ms (allow slack for test load).
            assert!(
                batch < std::time::Duration::from_millis(100),
                "8x precise_sleep(1) took too long (coarse timer?): {batch:?}"
            );
        }
    }
}
