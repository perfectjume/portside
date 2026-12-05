//! The mouse over the title's window while the F1 settings menu is open (`host/menu.rs`): what
//! it does is gathered here and the menu takes it each frame. The cursor's moves and the
//! buttons' clicks come from the menu's key thread (it reads them every 10 ms), the wheel from
//! `portside-hle`'s raw input (or the window's `WM_MOUSEWHEEL` where raw input could not be had);
//! the window's procedure keeps the mouse's messages from the title meanwhile. And the menu's
//! opening and closing, told to whoever asked (the title's window lets the mouse go while the
//! menu is open, and takes it back after).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// What the mouse did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Press {
    /// Moved.
    Move,
    /// The left button was clicked (it came up).
    Left,
    /// The right button was clicked (it came up).
    Right,
    /// The wheel turned (positive: away from the player; 120 a notch).
    Wheel(i32),
}

/// What the mouse did, and where: parts of the window's client area (0 at the left or top, 1
/// at the right or bottom).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pointer {
    pub press: Press,
    pub x: f32,
    pub y: f32,
}

static EVENTS: Mutex<Vec<Pointer>> = Mutex::new(Vec::new());

/// From the title window's procedure: kept for the menu's next frame (of moves in a row, the
/// last).
pub fn push(pointer: Pointer) {
    let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if pointer.press == Press::Move
        && let Some(last) = events.last_mut()
        && last.press == Press::Move
    {
        *last = pointer;
        return;
    }
    if events.len() < 64 {
        events.push(pointer);
    }
}

/// What the mouse did since the last frame.
pub(crate) fn take() -> Vec<Pointer> {
    std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()))
}

static RAW_BUTTONS: AtomicBool = AtomicBool::new(false);

/// The buttons' clicks and the wheel come from raw input (`portside-hle` has the mouse's raw
/// input): the menu's key thread does not read the buttons itself then.
pub fn set_raw_buttons(on: bool) {
    RAW_BUTTONS.store(on, Ordering::Release);
}

pub(crate) fn raw_buttons() -> bool {
    RAW_BUTTONS.load(Ordering::Acquire)
}

/// `PORTSIDE_MENU_MOUSE_LOG=1`: what the mouse does while the menu is open (and what of it is
/// taken, by the menu or kept from the game) is logged, a line each.
pub fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_MENU_MOUSE_LOG").is_some_and(|v| v == "1"))
}

static TOLD: OnceLock<fn(bool)> = OnceLock::new();
static SHOWN: AtomicBool = AtomicBool::new(false);

/// `tell` is called (on the presenting thread) whenever the menu opens (`true`) or closes.
pub fn on_menu(tell: fn(bool)) {
    let _ = TOLD.set(tell);
}

/// The menu is open (`open`) at the end of a frame: told on, if that changed.
pub(crate) fn shown(open: bool) {
    if SHOWN.swap(open, Ordering::AcqRel) != open
        && let Some(tell) = TOLD.get()
    {
        tell(open);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves_in_a_row_are_one_and_presses_are_kept() {
        let _ = take();
        let at = |press, x| Pointer { press, x, y: 0.5 };
        push(at(Press::Move, 0.1));
        push(at(Press::Move, 0.2));
        push(at(Press::Left, 0.2));
        push(at(Press::Move, 0.3));
        push(at(Press::Wheel(-120), 0.3));
        assert_eq!(take(), [at(Press::Move, 0.2), at(Press::Left, 0.2), at(Press::Move, 0.3), at(Press::Wheel(-120), 0.3)]);
        assert!(take().is_empty());
    }
}
