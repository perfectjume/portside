//! The game window's move, resize and full screen, without the system's modal loops.
//!
//! Windows moves and sizes a window by its title bar and borders in a modal loop on the thread
//! that owns the window, which is the title's: the title stops (no frames, no input) for as long
//! as the mouse is held, and aborts itself after about half a minute. The same goes for the system
//! menu (the icon, a right click on the title bar). Here a drag is done with the window's own
//! messages instead (the mouse captured, the window placed as the cursor moves), so the game runs
//! on; the window keeps its shape while it is sized (the picture is stretched to it, so another
//! shape would distort it), and is never made smaller than 640 x 360. The system menu is not
//! opened. F11 or Alt+Enter switch between the window and borderless full screen on the monitor
//! the window is on. `PORTSIDE_WINDOW_DRAG=0`: the system's own loops, as before (F11 and
//! Alt+Enter still switch).

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture, VK_F11, VK_RETURN};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// A drag under way: the window, the part held (`wm::HTCAPTION` or a border), the cursor and the
/// window's place when it began, and the client area's shape then (width / height).
#[derive(Clone, Copy)]
struct Drag {
    hwnd: usize,
    edge: u32,
    cursor: (i32, i32),
    rect: RECT,
    frame: (i32, i32),
    shape: f64,
}

static DRAG: Mutex<Option<Drag>> = Mutex::new(None);
static DRAGGING: AtomicBool = AtomicBool::new(false);

/// The window before full screen: its style, extended style and place.
static WINDOWED: Mutex<Option<(usize, u32, u32, RECT)>> = Mutex::new(None);

/// The smallest client area a drag leaves.
const SMALLEST: (i32, i32) = (640, 360);

/// A drag of the window is under way: the game gets no mouse meanwhile.
pub(super) fn dragging() -> bool {
    DRAGGING.load(Ordering::Relaxed)
}

fn drag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_WINDOW_DRAG").is_none_or(|v| v != "0"))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The answer to `message` for the title's top-level window `hwnd` when it is ours (a drag, the
/// switch to or from full screen, a modal loop not entered); `None`: the title's procedure has it.
pub(super) fn message(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> Option<LRESULT> {
    // SAFETY: a plain query of a window of this thread.
    if !unsafe { wm::GetParent(hwnd) }.is_null() {
        return None;
    }
    match message {
        wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN => {
            let alt = message == wm::WM_SYSKEYDOWN && (lparam >> 29) & 1 == 1;
            let repeat = (lparam >> 30) & 1 == 1;
            if !repeat && (wparam == usize::from(VK_F11) || (alt && wparam == usize::from(VK_RETURN))) {
                toggle_full_screen(hwnd);
                return Some(0);
            }
            None
        }
        wm::WM_NCLBUTTONDOWN if drag_on() => match wparam as u32 {
            wm::HTCAPTION | wm::HTLEFT..=wm::HTBOTTOMRIGHT => {
                // Full screen or maximized: nothing to drag (a double click on the title bar
                // restores a maximized window, F11 leaves full screen).
                // SAFETY: plain queries of the window.
                if full_screen(hwnd) || unsafe { wm::IsZoomed(hwnd) } != 0 {
                    return Some(0);
                }
                begin(hwnd, wparam as u32);
                Some(0)
            }
            wm::HTSYSMENU => Some(0),
            _ => None,
        },
        // The system menu by a right click on the title bar.
        wm::WM_NCRBUTTONDOWN | wm::WM_NCRBUTTONUP if drag_on() && wparam as u32 == wm::HTCAPTION => Some(0),
        wm::WM_CONTEXTMENU if drag_on() => Some(0),
        // The modal loops asked for otherwise (the keyboard, another program).
        wm::WM_SYSCOMMAND if drag_on() => {
            let command = (wparam & 0xFFF0) as u32;
            (command == wm::SC_MOVE || command == wm::SC_SIZE || command == wm::SC_MOUSEMENU).then_some(0)
        }
        wm::WM_MOUSEMOVE if dragging() => {
            follow(hwnd);
            Some(0)
        }
        wm::WM_LBUTTONUP if dragging() => {
            follow(hwnd);
            end(true);
            Some(0)
        }
        wm::WM_CAPTURECHANGED if dragging() => {
            end(false);
            None
        }
        _ => None,
    }
}

fn begin(hwnd: HWND, edge: u32) {
    let Some(cursor) = cursor() else { return };
    let (mut rect, mut client) = (RECT::default(), RECT::default());
    // SAFETY: plain queries and the mouse taken by a window of this thread.
    unsafe {
        if wm::GetWindowRect(hwnd, &mut rect) == 0 || wm::GetClientRect(hwnd, &mut client) == 0 {
            return;
        }
        SetCapture(hwnd);
    }
    let (cw, ch) = (client.right - client.left, client.bottom - client.top);
    let frame = ((rect.right - rect.left) - cw, (rect.bottom - rect.top) - ch);
    let shape = if cw > 0 && ch > 0 { f64::from(cw) / f64::from(ch) } else { 16.0 / 9.0 };
    *lock(&DRAG) = Some(Drag { hwnd: hwnd as usize, edge, cursor: (cursor.x, cursor.y), rect, frame, shape });
    DRAGGING.store(true, Ordering::Relaxed);
}

/// Where the cursor is (tests: where they put it).
fn cursor() -> Option<POINT> {
    #[cfg(test)]
    if let Some((x, y)) = tests::CURSOR.with(std::cell::Cell::get) {
        return Some(POINT { x, y });
    }
    let mut point = POINT::default();
    // SAFETY: a plain query.
    (unsafe { wm::GetCursorPos(&mut point) } != 0).then_some(point)
}

fn end(release: bool) {
    *lock(&DRAG) = None;
    DRAGGING.store(false, Ordering::Relaxed);
    if release {
        // SAFETY: gives back the mouse this thread's window took.
        unsafe { ReleaseCapture() };
    }
}

fn follow(hwnd: HWND) {
    let Some(drag) = *lock(&DRAG) else { return };
    if drag.hwnd != hwnd as usize {
        return;
    }
    let Some(cursor) = cursor() else { return };
    let r = dragged(&drag, (cursor.x - drag.cursor.0, cursor.y - drag.cursor.1));
    let flags = wm::SWP_NOZORDER | wm::SWP_NOACTIVATE | if drag.edge == wm::HTCAPTION { wm::SWP_NOSIZE } else { 0 };
    // SAFETY: places a window of this thread.
    unsafe { wm::SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, flags) };
}

/// The window's place for `drag` with the cursor moved by `(dx, dy)`: moved whole by the title
/// bar; by a border, that border (or corner) moved, the client area kept to its shape and to
/// [`SMALLEST`] at least, the opposite borders where they were.
fn dragged(drag: &Drag, (dx, dy): (i32, i32)) -> RECT {
    let mut r = drag.rect;
    if drag.edge == wm::HTCAPTION {
        r.left += dx;
        r.right += dx;
        r.top += dy;
        r.bottom += dy;
        return r;
    }
    let e = drag.edge;
    let left = matches!(e, wm::HTLEFT | wm::HTTOPLEFT | wm::HTBOTTOMLEFT);
    let right = matches!(e, wm::HTRIGHT | wm::HTTOPRIGHT | wm::HTBOTTOMRIGHT);
    let top = matches!(e, wm::HTTOP | wm::HTTOPLEFT | wm::HTTOPRIGHT);
    let bottom = matches!(e, wm::HTBOTTOM | wm::HTBOTTOMLEFT | wm::HTBOTTOMRIGHT);
    // The client area asked for.
    let (w0, h0) = ((r.right - r.left) - drag.frame.0, (r.bottom - r.top) - drag.frame.1);
    let w = w0 + if left { -dx } else if right { dx } else { 0 };
    let h = h0 + if top { -dy } else if bottom { dy } else { 0 };
    // Kept to the shape: a side border sets the width, the top or bottom the height, a corner
    // whichever moved more.
    let by_width = (left || right) && (!(top || bottom) || (dx.abs() as f64) * 1.0 >= (dy.abs() as f64) * drag.shape);
    let (mut w, mut h) = if by_width {
        (w, (f64::from(w) / drag.shape).round() as i32)
    } else {
        ((f64::from(h) * drag.shape).round() as i32, h)
    };
    if w < SMALLEST.0 || h < SMALLEST.1 {
        // The smallest of this shape that holds both.
        if drag.shape >= f64::from(SMALLEST.0) / f64::from(SMALLEST.1) {
            (w, h) = ((f64::from(SMALLEST.1) * drag.shape).round() as i32, SMALLEST.1);
        } else {
            (w, h) = (SMALLEST.0, (f64::from(SMALLEST.0) / drag.shape).round() as i32);
        }
    }
    let (ww, wh) = (w + drag.frame.0, h + drag.frame.1);
    // The fixed borders stay; a side border alone grows the height downwards, the top or bottom
    // alone the width to the right.
    if left {
        r.left = r.right - ww;
    } else {
        r.right = r.left + ww;
    }
    if top {
        r.top = r.bottom - wh;
    } else {
        r.bottom = r.top + wh;
    }
    r
}

/// The window has no frame (full screen, here or by `PORTSIDE_FULLSCREEN`).
fn full_screen(hwnd: HWND) -> bool {
    // SAFETY: a plain query.
    let style = unsafe { wm::GetWindowLongW(hwnd, wm::GWL_STYLE) } as u32;
    style & wm::WS_POPUP != 0 && style & wm::WS_CAPTION != wm::WS_CAPTION
}

/// Between the window and borderless full screen on its monitor.
fn toggle_full_screen(hwnd: HWND) {
    let mut saved = lock(&WINDOWED);
    // SAFETY: style and place of a window of this thread.
    unsafe {
        let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
        let ex = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..std::mem::zeroed() };
        if GetMonitorInfoW(monitor, &mut info) == 0 {
            return;
        }
        if full_screen(hwnd) {
            // Back to the window it was, or (full screen from the start) one of 1280 x 720
            // in the middle of the monitor's work area.
            let (style, ex, rect) = match saved.take().filter(|s| s.0 == hwnd as usize) {
                Some((_, style, ex, rect)) => (style, ex, rect),
                None => {
                    let style = (style & !wm::WS_POPUP) | wm::WS_OVERLAPPEDWINDOW;
                    let mut rect = RECT { left: 0, top: 0, right: 1280, bottom: 720 };
                    wm::AdjustWindowRect(&mut rect, style, 0);
                    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
                    let work = info.rcWork;
                    let (x, y) = (work.left + ((work.right - work.left) - w) / 2, work.top + ((work.bottom - work.top) - h) / 2);
                    (style, ex, RECT { left: x, top: y, right: x + w, bottom: y + h })
                }
            };
            wm::SetWindowLongW(hwnd, wm::GWL_STYLE, style as i32);
            wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, ex as i32);
            wm::SetWindowPos(hwnd, std::ptr::null_mut(), rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top,
                wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOACTIVATE);
            tracing::info!("the window: back from full screen");
        } else {
            if wm::IsZoomed(hwnd) != 0 {
                wm::ShowWindow(hwnd, wm::SW_RESTORE);
            }
            let mut rect = RECT::default();
            wm::GetWindowRect(hwnd, &mut rect);
            *saved = Some((hwnd as usize, style, ex, rect));
            wm::SetWindowLongW(hwnd, wm::GWL_STYLE, ((style & !wm::WS_OVERLAPPEDWINDOW) | wm::WS_POPUP) as i32);
            wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE,
                (ex & !(wm::WS_EX_CLIENTEDGE | wm::WS_EX_WINDOWEDGE | wm::WS_EX_DLGMODALFRAME | wm::WS_EX_STATICEDGE)) as i32);
            let m = info.rcMonitor;
            wm::SetWindowPos(hwnd, std::ptr::null_mut(), m.left, m.top, m.right - m.left, m.bottom - m.top,
                wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOACTIVATE);
            tracing::info!(width = m.right - m.left, height = m.bottom - m.top, "the window: borderless full screen");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The cursor as a test puts it (`None`: the real one).
        pub(super) static CURSOR: std::cell::Cell<Option<(i32, i32)>> = const { std::cell::Cell::new(None) };
    }

    fn rect_of(hwnd: HWND) -> (i32, i32, i32, i32) {
        let mut r = RECT::default();
        // SAFETY: a plain query of the test's window.
        unsafe { wm::GetWindowRect(hwnd, &mut r) };
        (r.left, r.top, r.right, r.bottom)
    }

    fn client_of(hwnd: HWND) -> (i32, i32) {
        let mut r = RECT::default();
        // SAFETY: a plain query of the test's window.
        unsafe { wm::GetClientRect(hwnd, &mut r) };
        (r.right - r.left, r.bottom - r.top)
    }

    /// A real (hidden) top-level window through the messages a title-bar drag, a border drag,
    /// the system's move command and F11 bring: the window moves and sizes as the cursor goes,
    /// no modal loop is entered, and full screen comes back to the same place.
    #[test]
    fn a_real_window_is_dragged_sized_and_switched() {
        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        // SAFETY: a plain window of this thread, destroyed at the end.
        let hwnd = unsafe {
            wm::CreateWindowExW(0, class.as_ptr(), std::ptr::null(), wm::WS_OVERLAPPEDWINDOW, 100, 100, 1296, 759,
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null())
        };
        assert!(!hwnd.is_null());
        let (cw, ch) = client_of(hwnd);
        let start = rect_of(hwnd);
        let put = |x: i32, y: i32| CURSOR.with(|c| c.set(Some((x, y))));

        // The title bar: the window follows the cursor whole, its size kept.
        put(500, 110);
        assert_eq!(message(hwnd, wm::WM_NCLBUTTONDOWN, wm::HTCAPTION as usize, 0), Some(0));
        assert!(dragging());
        put(550, 90);
        assert_eq!(message(hwnd, wm::WM_MOUSEMOVE, 0, 0), Some(0));
        assert_eq!(rect_of(hwnd), (start.0 + 50, start.1 - 20, start.2 + 50, start.3 - 20));
        assert_eq!(message(hwnd, wm::WM_LBUTTONUP, 0, 0), Some(0));
        assert!(!dragging());
        assert_eq!(client_of(hwnd), (cw, ch));

        // The right border: wider, the shape kept, the left and top borders where they were.
        let before = rect_of(hwnd);
        put(before.2, 400);
        message(hwnd, wm::WM_NCLBUTTONDOWN, wm::HTRIGHT as usize, 0);
        put(before.2 + 320, 400);
        message(hwnd, wm::WM_MOUSEMOVE, 0, 0);
        message(hwnd, wm::WM_LBUTTONUP, 0, 0);
        let (w, h) = client_of(hwnd);
        assert_eq!(w, cw + 320);
        assert!((f64::from(w) / f64::from(h) - f64::from(cw) / f64::from(ch)).abs() < 0.01, "{w}x{h} from {cw}x{ch}");
        assert_eq!((rect_of(hwnd).0, rect_of(hwnd).1), (before.0, before.1));

        // The system's move and size commands and its menu: not entered.
        for command in [wm::SC_MOVE, wm::SC_SIZE, wm::SC_MOUSEMENU] {
            assert_eq!(message(hwnd, wm::WM_SYSCOMMAND, command as usize, 0), Some(0));
        }
        assert_eq!(message(hwnd, wm::WM_SYSCOMMAND, wm::SC_MINIMIZE as usize, 0), None);

        // F11: borderless over the whole monitor; again: back where it was.
        let windowed = rect_of(hwnd);
        assert_eq!(message(hwnd, wm::WM_KEYDOWN, usize::from(VK_F11), 0), Some(0));
        assert!(full_screen(hwnd));
        // SAFETY: plain queries.
        let monitor = unsafe {
            let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..std::mem::zeroed() };
            GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut info);
            info.rcMonitor
        };
        assert_eq!(rect_of(hwnd), (monitor.left, monitor.top, monitor.right, monitor.bottom));
        // A drag in full screen does nothing.
        assert_eq!(message(hwnd, wm::WM_NCLBUTTONDOWN, wm::HTCAPTION as usize, 0), Some(0));
        assert!(!dragging());
        // Alt+Enter (bit 29: Alt held) back.
        assert_eq!(message(hwnd, wm::WM_SYSKEYDOWN, usize::from(VK_RETURN), 1 << 29), Some(0));
        assert!(!full_screen(hwnd));
        assert_eq!(rect_of(hwnd), windowed);
        // A held key's repeats don't switch again.
        assert_eq!(message(hwnd, wm::WM_KEYDOWN, usize::from(VK_F11), 1 << 30), None);

        CURSOR.with(|c| c.set(None));
        // SAFETY: the test's own window.
        unsafe { wm::DestroyWindow(hwnd) };
    }

    fn drag(edge: u32) -> Drag {
        // A 1280 x 720 client area with a frame of 16 x 39 at (100, 100).
        Drag {
            hwnd: 1,
            edge,
            cursor: (0, 0),
            rect: RECT { left: 100, top: 100, right: 100 + 1296, bottom: 100 + 759 },
            frame: (16, 39),
            shape: 1280.0 / 720.0,
        }
    }

    fn client(r: RECT) -> (i32, i32) {
        (r.right - r.left - 16, r.bottom - r.top - 39)
    }

    #[test]
    fn the_title_bar_moves_the_window_whole() {
        let r = dragged(&drag(wm::HTCAPTION), (50, -20));
        assert_eq!((r.left, r.top, r.right, r.bottom), (150, 80, 150 + 1296, 80 + 759));
    }

    #[test]
    fn a_border_keeps_the_shape_and_the_opposite_borders() {
        // The right border 320 to the right: 1600 x 900, the left and top where they were.
        let r = dragged(&drag(wm::HTRIGHT), (320, 0));
        assert_eq!(client(r), (1600, 900));
        assert_eq!((r.left, r.top), (100, 100));
        // The top left corner up and left: the bottom right stays.
        let r = dragged(&drag(wm::HTTOPLEFT), (-160, -10));
        assert_eq!(client(r), (1440, 810));
        assert_eq!((r.right, r.bottom), (100 + 1296, 100 + 759));
        // The bottom border: the height leads.
        let r = dragged(&drag(wm::HTBOTTOM), (0, 180));
        assert_eq!(client(r), (1600, 900));
    }

    #[test]
    fn never_smaller_than_640_by_360() {
        let r = dragged(&drag(wm::HTBOTTOMRIGHT), (-1000, -600));
        assert_eq!(client(r), (640, 360));
    }
}
