//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first constrains it (its
//! constrained-change routines run), then suspends it (its suspend routines
//! run, and it has a second to save) and then ends the process. Closing the
//! title's window does the same here; a new launch then starts `portside`
//! again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

mod icon;
mod window;

/// A suspend routine (`quiesced`) or a constrained-change routine
/// (`constrained`): both take a flag and the title's context.
type Routine = extern "system" fn(flag: u8, context: *mut c_void);

/// Registration id, routine and context.
type Registration = (usize, Routine, usize);

/// Each suspend routine.
static ROUTINES: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

/// Each constrained-change routine.
static CONSTRAINED: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<Registration>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

fn constrained() -> MutexGuard<'static, Vec<Registration>> {
    CONSTRAINED.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

/// Adds `routine` to `list` and writes its registration id.
fn register(
    mut list: MutexGuard<'static, Vec<Registration>>,
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    list.push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(routines(), routine, context, registration)
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The host's own version never calls the routine (a desktop app is never
/// constrained), so a title waiting for it would never suspend.
pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(constrained(), routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    constrained().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours. `portside_gpu`'s
/// `title_window` looks for this property by its name too, to know the
/// title's window from the others of the process.
const TITLE_PROC: PCWSTR = w!("portside.wndproc");

/// Fullscreen, the English keyboard and the mouse capture are asked for
/// (`=1`, or the F1 menu): left unset, the window and input stay as before.
/// These settings are `live: false`, so caching them in `OnceLock` avoids
/// taking the process environment lock on every input poll.
pub(super) fn enabled(name: &str) -> bool {
    use std::sync::OnceLock;
    let read = |k: &str| std::env::var_os(k).is_some_and(|v| v == "1");
    match name {
        "PORTSIDE_MOUSE_CAPTURE" => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| read("PORTSIDE_MOUSE_CAPTURE"))
        }
        "PORTSIDE_MOUSE_WARP" => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| read("PORTSIDE_MOUSE_WARP"))
        }
        "PORTSIDE_IME_ENGLISH" => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| read("PORTSIDE_IME_ENGLISH"))
        }
        "PORTSIDE_FULLSCREEN" => {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| read("PORTSIDE_FULLSCREEN"))
        }
        _ => read(name),
    }
}

fn fullscreen(hwnd: HWND) {
    if !enabled("PORTSIDE_FULLSCREEN") {
        return;
    }
    // SAFETY: this thread owns the newly created top-level window.
    unsafe {
        let (width, height) = std::env::var("PORTSIDE_FULLSCREEN_RES")
            .ok().as_deref().and_then(parse_window_limit)
            .unwrap_or_else(|| (wm::GetSystemMetrics(wm::SM_CXSCREEN), wm::GetSystemMetrics(wm::SM_CYSCREEN)));
        let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
        let ex = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
        wm::SetWindowLongW(hwnd, wm::GWL_STYLE, ((style & !wm::WS_OVERLAPPEDWINDOW) | wm::WS_POPUP) as i32);
        wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, (ex & !(wm::WS_EX_CLIENTEDGE | wm::WS_EX_WINDOWEDGE | wm::WS_EX_DLGMODALFRAME | wm::WS_EX_STATICEDGE)) as i32);
        wm::SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, width, height,
            wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOACTIVATE);
    }
}

fn english_input() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse as kb;
    if !enabled("PORTSIDE_IME_ENGLISH") {
        return;
    }
    // SAFETY: enumerate loaded layouts; activate only on the window's thread.
    unsafe {
        static ENGLISH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let layout = *ENGLISH.get_or_init(|| {
            let mut layouts = vec![std::ptr::null_mut(); kb::GetKeyboardLayoutList(0, std::ptr::null_mut()).max(0) as usize];
            let count = kb::GetKeyboardLayoutList(layouts.len() as i32, layouts.as_mut_ptr()).max(0) as usize;
            let found = layouts.iter().take(count).find(|&&h| h as usize & 0xffff_ffff == 0x0409_0409).copied();
            if found.is_none() { tracing::warn!("en-US keyboard layout unavailable; keeping current input language"); }
            found.unwrap_or(std::ptr::null_mut()) as usize
        });
        if layout != 0 { kb::ActivateKeyboardLayout(layout as kb::HKL, 0); }
    }
}

#[derive(Default)]
struct MouseCapture {
    window: usize,
    center: (i32, i32),
    reference: Option<(i32, i32)>,
    hidden: i32,
}
static MOUSE_CAPTURE: std::sync::LazyLock<Mutex<MouseCapture>> =
    std::sync::LazyLock::new(|| Mutex::new(MouseCapture::default()));

/// The F1 settings menu is open: the mouse is the menu's, free and shown.
fn menu_open() -> bool {
    portside_gpu::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
}

/// Captures the mouse for `hwnd` (`active`), or lets it go. While the F1 menu is open it is let
/// go (the clip released, the cursor's hides undone, the very count); closed, it is captured
/// again as it was.
fn capture_mouse(hwnd: HWND, active: bool) {
    if !enabled("PORTSIDE_MOUSE_CAPTURE") { return; }
    let mut state = MOUSE_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: runs on the window thread; local geometry, balanced cursor count.
    unsafe {
        if active && !wm::GetParent(hwnd).is_null() { return; }
        let active = active && !menu_open() && wm::GetForegroundWindow() == hwnd && wm::IsIconic(hwnd) == 0;
        if !active {
            if state.window == hwnd as usize {
                wm::ClipCursor(std::ptr::null());
                for _ in 0..state.hidden { wm::ShowCursor(1); }
                *state = MouseCapture::default();
            }
            return;
        }
        if state.window != 0 && state.window != hwnd as usize { return; }
        let (mut area, mut origin) = (RECT::default(), POINT::default());
        if wm::GetClientRect(hwnd, &mut area) == 0 || ClientToScreen(hwnd, &mut origin) == 0
            || area.right <= 0 || area.bottom <= 0 { return; }
        let center = (origin.x + area.right / 2, origin.y + area.bottom / 2);
        area.left += origin.x; area.right += origin.x;
        area.top += origin.y; area.bottom += origin.y;
        if wm::ClipCursor(&area) == 0 { return; }
        if state.window == 0 {
            state.hidden = 1 + (wm::ShowCursor(0) + 1).max(0);
            for _ in 1..state.hidden { wm::ShowCursor(0); }
        }
        if state.center != center { state.reference = None; }
        state.window = hwnd as usize;
        state.center = center;
    }
}

pub(super) fn captured_mouse_delta() -> Option<(i64, i64)> {
    if !enabled("PORTSIDE_MOUSE_CAPTURE") { return None; }
    let mut state = MOUSE_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    // The F1 menu has the mouse (open, or just closed): no motion, and no warping it to the
    // middle.
    if mouse_quiet() {
        state.reference = None;
        return Some((0, 0));
    }
    // SAFETY: sampling and warping serialize with capture/focus messages.
    unsafe {
        if state.window == 0 || wm::GetForegroundWindow() as usize != state.window { return None; }
        let mut point = POINT::default();
        if wm::GetCursorPos(&mut point) == 0 { state.reference = None; return None; }
        let point = (point.x, point.y);
        let warp = enabled("PORTSIDE_MOUSE_WARP");
        let warped = (warp && wm::SetCursorPos(state.center.0, state.center.1) != 0)
            .then_some(state.center);
        Some(mouse_motion(&mut state.reference, point, warped))
    }
}

fn mouse_motion(reference: &mut Option<(i32, i32)>, point: (i32, i32), warped: Option<(i32, i32)>) -> (i64, i64) {
    let delta = reference.map_or((0, 0), |(x, y)|
        (i64::from(point.0) - i64::from(x), i64::from(point.1) - i64::from(y)));
    *reference = Some(warped.unwrap_or(point));
    delta
}

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    let (ex_style, x, y) = offscreen(parent, style, ex_style, x, y, width);
    // A top-level window has the product's name in place of the title's own text.
    let title: Vec<u16>;
    let name = if top_level(parent, style) {
        title = portside_gpu::brand::window_title().encode_utf16().chain(Some(0)).collect();
        title.as_ptr()
    } else {
        name
    };
    // SAFETY: the title's own arguments, forwarded (the size fitted, the name ours or theirs).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// A window of the title's own, not a child or an owned one: the one it shows.
fn top_level(parent: HWND, style: u32) -> bool {
    parent.is_null() && style & wm::WS_CHILD == 0
}

/// `PORTSIDE_WINDOW_OFFSCREEN=1` (for unattended test runs): the title's top-level window is
/// made left of every monitor, never activated and without a taskbar button, so it neither
/// shows nor takes the keyboard from whoever works at the PC; it still renders and presents
/// (scripted keys, `PORTSIDE_KEYS_FILE`, drive it without focus).
fn offscreen(parent: HWND, style: u32, ex_style: u32, x: i32, y: i32, width: i32) -> (u32, i32, i32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("PORTSIDE_WINDOW_OFFSCREEN").is_some_and(|v| v == "1"));
    if !on || !parent.is_null() || style & wm::WS_CHILD != 0 {
        return (ex_style, x, y);
    }
    // SAFETY: a plain metrics query.
    let left = unsafe { wm::GetSystemMetrics(wm::SM_XVIRTUALSCREEN) };
    (ex_style | wm::WS_EX_NOACTIVATE | wm::WS_EX_TOOLWINDOW, left - width.max(640) - 400, 0)
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    let (ex_style, x, y) = offscreen(parent, style, ex_style, x, y, width);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    // The product's name is put in by `hook` (it is not ANSI).
    hook(hwnd);
    hwnd
}

/// Puts the product's name in the window's own text, whatever the title's procedure does with
/// `WM_NCCREATE` and `WM_SETTEXT` (the default procedure is called straight). The frame-rate line
/// (`portside_gpu`'s host) reads that text once and adds its part after it.
fn retitle(hwnd: HWND) {
    let title: Vec<u16> = portside_gpu::brand::window_title().encode_utf16().chain(Some(0)).collect();
    // SAFETY: a window this thread just created and a terminated text.
    unsafe { wm::DefWindowProcW(hwnd, wm::WM_SETTEXT, 0, title.as_ptr() as LPARAM) };
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches). `PORTSIDE_WINDOW_MAX=WIDTHxHEIGHT` applies a smaller
/// limit without changing the title's render targets.
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let limit = window_limit();
    let fitted = fit_with_limit(&area, width, height, limit);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::info!(width, height, to = ?fitted, ?limit, "title window fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

fn parse_window_limit(value: &str) -> Option<(i32, i32)> {
    let (width, height) = value.trim().split_once(['x', 'X'])?;
    let (width, height) = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

fn window_limit() -> Option<(i32, i32)> {
    static LIMIT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let value = std::env::var_os("PORTSIDE_WINDOW_MAX")?;
        let parsed = value.to_str().and_then(parse_window_limit);
        if parsed.is_none() {
            tracing::warn!(
                ?value,
                "ignoring invalid PORTSIDE_WINDOW_MAX; expected positive WIDTHxHEIGHT"
            );
        }
        parsed
    })
}

fn fit_with_limit(
    area: &RECT,
    width: i32,
    height: i32,
    limit: Option<(i32, i32)>,
) -> (i32, i32) {
    let Some((max_width, max_height)) = limit else {
        return fit_into(area, width, height);
    };
    let bounded = RECT {
        left: 0,
        top: 0,
        right: (area.right - area.left).min(max_width),
        bottom: (area.bottom - area.top).min(max_height),
    };
    fit_into(&bounded, width, height)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
        if wm::GetParent(hwnd).is_null() {
            fullscreen(hwnd);
            english_input();
            capture_mouse(hwnd, true);
            retitle(hwnd);
            TITLE_WINDOW.store(hwnd as usize, Ordering::Relaxed);
            portside_gpu::pointer::on_menu(menu_shown);
            // The icons are made on a thread of their own (the splash takes a while to read);
            // the window is told when they are there.
            let window = hwnd as usize;
            let _ = std::thread::Builder::new().name("portside window icon".into()).spawn(move || {
                if icon::made() {
                    // SAFETY (the block around): a message of ours to a window of this process
                    // (gone: refused).
                    wm::PostMessageW(window as HWND, WM_PORTSIDE, ICONS_MADE, 0);
                }
            });
            tracing::info!(
                hwnd = hwnd as usize,
                title = portside_gpu::brand::window_title(),
                "the title's window: the product's name (and, once made, the game's icon)"
            );
        }
    }
}

/// Our own message to the title's window: `wparam` says what (the procedure answers it, the
/// title's never sees it).
const WM_PORTSIDE: u32 = wm::WM_APP + 0x0A1;
/// The game's icons are made: they are set on the window.
const ICONS_MADE: usize = 1;
/// The F1 menu opened or closed: the mouse is captured again, or let go.
const MENU_SHOWN: usize = 2;

/// The title's top-level window (the last one made).
static TITLE_WINDOW: AtomicUsize = AtomicUsize::new(0);

/// The F1 menu opened or closed (on the presenting thread): the title's window, on its own
/// thread, lets the mouse go or takes it again. Closed, the game is kept from the mouse a moment
/// longer ([`mouse_quiet`]).
fn menu_shown(open: bool) {
    if !open {
        QUIET_UNTIL_MS.store(now_ms() + QUIET_AFTER_MENU_MS, Ordering::Release);
    }
    let window = TITLE_WINDOW.load(Ordering::Relaxed);
    if window != 0 {
        // SAFETY: a message of ours to a window of this process (gone: refused).
        unsafe { wm::PostMessageW(window as HWND, WM_PORTSIDE, MENU_SHOWN, 0) };
    }
}

/// After the F1 menu closes, the game is kept from the mouse this long (a frame or two: what was
/// done to close it, a click, a move, is not the game's).
const QUIET_AFTER_MENU_MS: u64 = 150;
static QUIET_UNTIL_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// The mouse is the F1 menu's: it is open, or it closed a moment ago. The game gets no mouse
/// motion, button or wheel meanwhile (`gameinput`: the mouse device, the mouse and keyboard pad,
/// the raw camera; and its own window messages, [`PeekMessageA`]).
pub(super) fn mouse_quiet() -> bool {
    menu_open() || window::dragging() || now_ms() < QUIET_UNTIL_MS.load(Ordering::Acquire)
}

/// A mouse report from raw input (`gameinput`'s pump, on its thread; `flags` its button flags,
/// `wheel` its wheel's turn): while the F1 menu is open and our window is in front, its clicks
/// (when the button comes up, having gone down in the menu) and its wheel are the menu's.
pub(super) fn menu_raw_mouse(flags: u32, wheel: i16) {
    use portside_gpu::pointer::{Pointer, Press, push};
    use wm::{RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP, RI_MOUSE_RIGHT_BUTTON_DOWN, RI_MOUSE_RIGHT_BUTTON_UP, RI_MOUSE_WHEEL};
    static IN_MENU: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    let buttons = RI_MOUSE_LEFT_BUTTON_DOWN | RI_MOUSE_LEFT_BUTTON_UP | RI_MOUSE_RIGHT_BUTTON_DOWN | RI_MOUSE_RIGHT_BUTTON_UP;
    if flags & (buttons | RI_MOUSE_WHEEL) == 0 {
        return;
    }
    let open = menu_open();
    let log = portside_gpu::pointer::log_on();
    if !open && !log && !IN_MENU.iter().any(|b| b.load(Ordering::Relaxed)) {
        return;
    }
    let (place, front) = cursor_place();
    // Raw input reports the buttons as they are made; the player may have swapped them.
    // SAFETY: a plain query.
    let swapped = unsafe { wm::GetSystemMetrics(wm::SM_SWAPBUTTON) } != 0;
    let made = [(RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP), (RI_MOUSE_RIGHT_BUTTON_DOWN, RI_MOUSE_RIGHT_BUTTON_UP)];
    for (i, press) in [Press::Left, Press::Right].into_iter().enumerate() {
        let (down, up) = made[if swapped { 1 - i } else { i }];
        if flags & down != 0 {
            IN_MENU[i].store(open && front, Ordering::Relaxed);
            if log && open {
                tracing::info!(press = ?press, front, "settings menu: raw mouse button down");
            }
        }
        if flags & up != 0 {
            let in_menu = IN_MENU[i].swap(false, Ordering::Relaxed);
            let taken = in_menu && open && front;
            if taken {
                push(Pointer { press, x: place.0, y: place.1 });
            }
            if log && (open || in_menu) {
                let why = if taken { "taken" } else if !open { "not taken: the menu closed" } else if !front { "not taken: another window in front" } else { "not taken: it went down outside the menu" };
                tracing::info!(press = ?press, x = place.0, y = place.1, why, "settings menu: raw mouse click");
            }
        }
    }
    if flags & RI_MOUSE_WHEEL != 0 && open {
        let taken = front;
        if taken {
            push(Pointer { press: Press::Wheel(i32::from(wheel)), x: place.0, y: place.1 });
        }
        if log {
            tracing::info!(wheel, why = if taken { "taken" } else { "not taken: another window in front" }, "settings menu: raw mouse wheel");
        }
    }
}

/// Where the cursor is in our window in front (parts of its client area), and whether one of
/// ours is in front.
fn cursor_place() -> ((f32, f32), bool) {
    // SAFETY: plain queries; room for the answers.
    unsafe {
        let front = wm::GetForegroundWindow();
        let mut process = 0;
        wm::GetWindowThreadProcessId(front, &mut process);
        if front.is_null() || process != std::process::id() {
            return ((-1.0, -1.0), false);
        }
        let (mut point, mut area) = (POINT::default(), RECT::default());
        if wm::GetCursorPos(&mut point) == 0
            || windows_sys::Win32::Graphics::Gdi::ScreenToClient(front, &mut point) == 0
            || wm::GetClientRect(front, &mut area) == 0
            || area.right <= 0
            || area.bottom <= 0
        {
            return ((-1.0, -1.0), true);
        }
        (((point.x as f32 + 0.5) / area.right as f32, (point.y as f32 + 0.5) / area.bottom as f32), true)
    }
}

/// The title's message loop: while the F1 menu has the mouse ([`mouse_quiet`]), its mouse
/// messages are taken out of the queue and not given (the title read them in its loop, behind
/// the open menu); every other message as the host's gives it.
pub extern "system" fn PeekMessageA(msg: *mut wm::MSG, hwnd: HWND, min: u32, max: u32, remove: u32) -> windows_sys::core::BOOL {
    loop {
        // SAFETY: the title's own arguments, forwarded.
        let got = unsafe { wm::PeekMessageA(msg, hwnd, min, max, remove) };
        if got == 0 || msg.is_null() || !mouse_quiet() {
            return got;
        }
        // SAFETY: a message was written there.
        let message = unsafe { (*msg).message };
        if !(wm::WM_MOUSEFIRST..=wm::WM_MOUSELAST).contains(&message) {
            return got;
        }
        if remove & wm::PM_REMOVE == 0 {
            // Looked at, not taken: taken out, so the next look finds what comes after it.
            let mut gone = wm::MSG::default();
            // SAFETY: room for the message; the same window and kind.
            unsafe { wm::PeekMessageA(&mut gone, hwnd, message, message, wm::PM_REMOVE) };
        }
        // A drag of the window (`window`) follows the mouse by these messages: they are its,
        // not the title's.
        if window::dragging() {
            // SAFETY: a message was written there.
            let m = unsafe { *msg };
            window::message(m.hwnd, m.message, m.wParam, m.lParam);
            continue;
        }
        if message == wm::WM_MOUSEWHEEL && menu_open() && !portside_core::raw_mouse::raw_input_ready() {
            // SAFETY: as above.
            let wparam = unsafe { (*msg).wParam };
            menu_mouse(message, wparam);
        }
        if portside_gpu::pointer::log_on() && message != wm::WM_MOUSEMOVE {
            tracing::info!(message = format_args!("{message:#06x}"), "settings menu: a mouse message kept from the title");
        }
    }
}

/// While the F1 menu is open, the mouse's messages to the window are kept from the title (`None`:
/// not a mouse message). The menu reads the cursor and the buttons itself (`portside_gpu`'s menu
/// key thread: the title's own loop takes the messages to the window, and only the first ever
/// reached the menu), and the wheel from raw input (`gameinput`); from here only the wheel, and
/// only where raw input could not be had.
fn menu_mouse(message: u32, wparam: WPARAM) -> Option<LRESULT> {
    match message {
        wm::WM_MOUSEWHEEL => {
            if !portside_core::raw_mouse::raw_input_ready() {
                portside_gpu::pointer::push(portside_gpu::pointer::Pointer {
                    press: portside_gpu::pointer::Press::Wheel(i32::from((wparam >> 16) as u16 as i16)),
                    x: -1.0,
                    y: -1.0,
                });
            }
            Some(0)
        }
        wm::WM_MOUSEMOVE | wm::WM_LBUTTONDOWN | wm::WM_LBUTTONUP | wm::WM_LBUTTONDBLCLK | wm::WM_RBUTTONDOWN
        | wm::WM_RBUTTONUP | wm::WM_RBUTTONDBLCLK | wm::WM_MBUTTONDOWN | wm::WM_MBUTTONUP | wm::WM_MBUTTONDBLCLK
        | wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP | wm::WM_XBUTTONDBLCLK | wm::WM_MOUSEHWHEEL => Some(0),
        _ => None,
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // The window's own move, resize and full screen (no modal loops: `window`).
    if message != WM_PORTSIDE
        && let Some(answer) = window::message(hwnd, message, wparam, lparam)
    {
        return answer;
    }
    if message == WM_PORTSIDE {
        match wparam {
            ICONS_MADE => {
                icon::set(hwnd);
            }
            MENU_SHOWN => {
                capture_mouse(hwnd, true);
                // The cursor as the menu wants it now, not at the next move.
                if menu_open() || super::gameinput::mnk::enabled() {
                    // SAFETY: on the window's thread.
                    unsafe { wm::SetCursor(if menu_open() { wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW) } else { std::ptr::null_mut() }) };
                }
            }
            _ => {}
        }
        return 0;
    }
    if message == wm::WM_SETCURSOR
        && (lparam as u16) == wm::HTCLIENT as u16
        && (menu_open() || super::gameinput::mnk::enabled())
        && unsafe { wm::GetForegroundWindow() } == hwnd
    {
        // F1 open: the arrow, for the mouse is free then (with mouse and keyboard play, none
        // while it is closed).
        unsafe {
            wm::SetCursor(if menu_open() { wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW) } else { std::ptr::null_mut() })
        };
        return 1;
    }
    // F1 open: the mouse is the menu's.
    if menu_open()
        && unsafe { wm::GetParent(hwnd) }.is_null()
        && let Some(answer) = menu_mouse(message, wparam)
    {
        return answer;
    }
    if message == wm::WM_SETFOCUS {
        english_input();
    }
    // The game's icon, whatever the title's procedure answers (another process asks this way).
    if message == wm::WM_GETICON
        && unsafe { wm::GetParent(hwnd) }.is_null()
        && let Some(icon) = icon::asked(wparam)
    {
        return icon as LRESULT;
    }
    // The window's text is set by the default procedure, whatever the title's does with it
    // (then the title's sees it as before).
    if message == wm::WM_SETTEXT && unsafe { wm::GetParent(hwnd) }.is_null() {
        // SAFETY: the message as sent, to the default procedure.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) };
    }
    match message {
        wm::WM_KILLFOCUS | wm::WM_NCDESTROY => {
            super::gameinput::clear_held_keys();
            capture_mouse(hwnd, false);
        }
        wm::WM_ACTIVATE => {
            let active = wparam & 0xffff != wm::WA_INACTIVE as usize;
            if !active {
                super::gameinput::clear_held_keys();
            }
            capture_mouse(hwnd, active);
        }
        wm::WM_SETFOCUS | wm::WM_MOVE | wm::WM_SIZE => capture_mouse(hwnd, true),
        _ => {}
    }
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let constrain = constrained().clone();
    let suspend = routines().clone();
    tracing::info!(
        constrained = constrain.len(),
        routines = suspend.len(),
        "{why}: suspending the title"
    );
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        constrain_then_suspend(&constrain, &suspend);
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Runs the constrained-change routines (constrained), then the suspend
/// routines (quiesced), as the console does when it suspends a title.
/// Grand Theft Auto VI's suspend routine waits for a state that only its
/// constrained routine brings about; called alone it never returns.
fn constrain_then_suspend(constrain: &[Registration], suspend: &[Registration]) {
    for &(_, routine, context) in constrain.iter().chain(suspend) {
        routine(1, context as *mut c_void);
    }
}

/// Set in the environment of a relaunched `portside`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "PORTSIDE_RELAUNCHED_FROM";

/// Starts `portside` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `portside`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // A pad left rumbling would run on until it is switched off.
    crate::modules::gameinput::stop_rumble();
    // Compiled host pipelines kept for the next run.
    #[cfg(windows)]
    portside_gpu::pipeline::save_pipeline_cache();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
            // Only `PeekMessageA` (the F1 menu's mouse); the rest is the host's.
            "ext-ms-win-rtcore-ntuser-message-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
            hle_export!(PeekMessageA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_reference_handles_focus_reset_and_warp() {
        if !enabled("PORTSIDE_MOUSE_CAPTURE") { assert_eq!(captured_mouse_delta(), None); }
        let mut reference = None;
        assert_eq!(mouse_motion(&mut reference, (480, 390), None), (0, 0));
        assert_eq!(mouse_motion(&mut reference, (500, 400), None), (20, 10));
        reference = None; // Refocus never reports motion from another application.
        assert_eq!(mouse_motion(&mut reference, (500, 400), Some((960, 540))), (0, 0));
        assert_eq!(mouse_motion(&mut reference, (970, 535), Some((960, 540))), (10, -5));
        assert_eq!(mouse_motion(&mut reference, (960, 540), None), (0, 0));
        assert_eq!(reference, Some((960, 540))); // Failed/disabled warp uses the sample.
    }

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn constrained_registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(None, std::ptr::null_mut(), &mut a),
            ERROR_INVALID_PARAMETER
        );
        UnregisterAppConstrainedChangeNotification(a);
        let left: Vec<_> = constrained().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    /// What `recording_routine` saw: (context, flag) per call, in order.
    static CALLS: Mutex<Vec<(usize, u8)>> = Mutex::new(Vec::new());

    extern "system" fn recording_routine(flag: u8, context: *mut c_void) {
        CALLS.lock().unwrap().push((context as usize, flag));
    }

    #[test]
    fn constrained_routines_run_before_suspend_routines() {
        let r: Routine = recording_routine;
        constrain_then_suspend(&[(1, r, 10), (2, r, 11)], &[(3, r, 20), (4, r, 21)]);
        assert_eq!(*CALLS.lock().unwrap(), [(10, 1), (11, 1), (20, 1), (21, 1)]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_fits_4k_into_1080p() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1490,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((1920, 1080))), (1920, 1080));
        assert_eq!(fit_with_limit(&area, 640, 480, Some((1920, 1080))), (640, 480));
        assert_eq!(fit_with_limit(&area, 3840, 2160, None), (2560, 1440));
    }

    #[test]
    fn configured_window_limit_still_respects_the_work_area() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((2560, 1440))), (1848, 1040));
        assert_eq!(
            fit_with_limit(&area, wm::CW_USEDEFAULT, 0, Some((1920, 1080))),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_preserves_non_widescreen_proportions() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        assert_eq!(fit_with_limit(&area, 1600, 1200, Some((1920, 1080))), (1440, 1080));
    }

    #[test]
    fn window_limit_requires_two_positive_dimensions() {
        assert_eq!(parse_window_limit("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_window_limit(" 1920 X 1080 "), Some((1920, 1080)));
        for bad in [
            "",
            "1920",
            "0x1080",
            "1920x0",
            "-1x1080",
            "1920x-1",
            "1920x1080x2",
            "2147483648x1080",
        ] {
            assert_eq!(parse_window_limit(bad), None, "{bad}");
        }
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            assert_eq!(wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32 & wm::WS_POPUP != 0, enabled("PORTSIDE_FULLSCREEN"));
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    #[test]
    fn the_window_has_the_products_name_in_place_of_the_titles() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(0, w!("STATIC"), w!("Americas"), 0, 0, 0, 10, 10, null, null, null, std::ptr::null());
        let child = CreateWindowExW(0, w!("STATIC"), w!("child"), wm::WS_CHILD, 0, 0, 5, 5, hwnd, null, null, std::ptr::null());
        assert!(!hwnd.is_null() && !child.is_null());
        let text = |hwnd: HWND| {
            let mut text = [0u16; 64];
            // SAFETY: our windows; the buffer holds 64 characters.
            let n = unsafe { wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 64) };
            String::from_utf16_lossy(&text[..n as usize])
        };
        assert_eq!(text(hwnd), portside_gpu::brand::window_title());
        assert_eq!(text(child), "child");
        // SAFETY: our windows.
        unsafe { wm::DestroyWindow(hwnd) };
    }

    /// While the menu has the mouse (here: it closed a moment ago), the title's message loop gets
    /// every message but the mouse's; after that, the mouse's too.
    #[test]
    fn the_titles_mouse_messages_are_kept_while_the_menu_has_the_mouse() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(0, w!("STATIC"), w!("loop"), 0, 0, 0, 10, 10, null, null, null, std::ptr::null());
        assert!(!hwnd.is_null());
        let mut msg = wm::MSG::default();
        // SAFETY: our window, on this thread; room for the messages.
        unsafe {
            while wm::PeekMessageW(&mut msg, hwnd, 0, 0, wm::PM_REMOVE) != 0 {}
            wm::PostMessageW(hwnd, wm::WM_LBUTTONDOWN, 1, 0);
            wm::PostMessageW(hwnd, wm::WM_MOUSEWHEEL, 120 << 16, 0);
            wm::PostMessageW(hwnd, wm::WM_USER + 7, 0, 0);
            menu_shown(false);
            assert!(mouse_quiet());
            // Looked at without taking: the mouse's are taken out all the same.
            assert_ne!(PeekMessageA(&mut msg, hwnd, 0, 0, 0), 0);
            assert_eq!(msg.message, wm::WM_USER + 7);
            assert_ne!(PeekMessageA(&mut msg, hwnd, 0, 0, wm::PM_REMOVE), 0);
            assert_eq!(msg.message, wm::WM_USER + 7);
            while wm::PeekMessageW(&mut msg, hwnd, 0, 0, wm::PM_REMOVE) != 0 {}
            QUIET_UNTIL_MS.store(0, Ordering::Release);
            assert!(!mouse_quiet());
            wm::PostMessageW(hwnd, wm::WM_LBUTTONDOWN, 1, 0);
            assert_ne!(PeekMessageA(&mut msg, hwnd, 0, 0, wm::PM_REMOVE), 0);
            assert_eq!(msg.message, wm::WM_LBUTTONDOWN);
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }
}
