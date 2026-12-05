//! The F1 settings menu. F1 shows and hides it while our window has the
//! focus; Up/Down pick a setting, Left/Right change it, Enter runs the line
//! picked (save, save and restart, preload shaders, reset, close), Esc
//! closes. Preloading saves, ends this run and has the launcher make every
//! shader before the title starts again (`PORTSIDE_PRELOAD=1`, `portside
//! preload`); it asks for a second Enter first. While it is
//! shown the title sees no keyboard (`crate::SETTINGS_MENU_OPEN`, read by the
//! input module); a pad still works.
//!
//! The mouse works it too (`Menu::pointed`): the title's window lets the mouse go and shows
//! the cursor while the menu is open, and sends it what the mouse does (`crate::pointer`)
//! instead of the title. Over a line it picks it, a click on a value changes it (‹ or › by the
//! half clicked), on a switch turns it, on an action runs it; the wheel scrolls; the right
//! button is Esc.
//!
//! The settings are read once at start, so a change is saved at once (as well as by the save
//! lines) to the file
//! `PORTSIDE_MENU_FILE` names (`scripts\play-foxhound.ps1` sets it to
//! `portside-settings.txt` in the repository's folder and applies it at every
//! start) and takes effect at the next start; "SAVE AND RESTART" starts the
//! launcher again (`PORTSIDE_MENU_PLAY`, with `PORTSIDE_MENU_ARGS`) and ends
//! this run. The `PORTSIDE_MENU_...` settings are the launcher's own choices
//! (DLSS mode, frame generation, frame rate, console, picture size), which it
//! turns into the layer's switches; the others are the switches themselves.
//!
//! In every build, as the stats panel is. Drawn in the middle of the picture
//! with the look of `menu/look.rs` (a dark, see-through panel, Segoe UI,
//! blended over the swap chain's buffer); where that cannot be drawn, as the
//! stats panel is: dot letters on a black box, copied onto the buffer. The
//! frame-rate line, while the menu is closed, is a pill in the top right
//! corner (or the dot line in the top left).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_BACK, VK_DELETE, VK_DOWN, VK_ESCAPE, VK_F1, VK_LEFT, VK_RETURN, VK_RIGHT,
    VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{colours, glyph};
use super::{Host, HostList, transition};

mod look;
use crate::pointer::Press;
use look::{Hit, Key, Line, Look, Rate, View};

const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
const COLUMNS: u32 = 60;
/// Lines of the box: a title, a help line, a blank, the settings shown, a
/// blank, what the line picked does (`ABOUT`, else blank), a note and the
/// repository's link.
const ROWS: usize = 20;
const LINES: u32 = ROWS as u32 + 9;
/// The action that preloads shaders, and what is said of it while it is picked.
const PRELOAD: usize = 2;
const ABOUT_PRELOAD: [&str; 3] = [
    "MAKES EVERY SHADER AHEAD, THEN STARTS THE GAME AGAIN.",
    "TAKES A WHILE: MAYBE A LONG TIME, DEPENDING ON HARDWARE.",
    "A LATER UPDATE OF THIS BUILD MAY NEED A NEW PRELOAD.",
];
/// The actions that export and import the game's save (`crate::save_share`), and what is said
/// of them while they are picked.
const EXPORT: usize = 4;
const IMPORT: usize = 5;
const ABOUT_EXPORT: [&str; 3] = [
    "MAKES A ZIP OF YOUR SAVE IN SAVES, IN THE FOLDER OF",
    "GAME_SCARLETT_MASTER.EXE. SEND THAT ZIP TO SHARE IT.",
    "YOUR SAVE STAYS AS IT IS. GAME SETTINGS ARE LEFT OUT.",
];
const ABOUT_IMPORT: [&str; 3] = [
    "PUT A SAVE ZIP INTO SAVES, IN THE FOLDER OF",
    "GAME_SCARLETT_MASTER.EXE, THEN PRESS ENTER HERE AND",
    "PICK IT FROM THE LIST. YOUR GAME SETTINGS ARE KEPT.",
];
/// The list IMPORT SAVE opens: the saves in `Saves`, then a line back to the settings.
const PICK_TITLE: &str = "IMPORT SAVE                       ESC GOES BACK";
const PICK_HELP: &str = "UP/DOWN PICK  ENTER TWICE IMPORTS IT";
const PICK_NONE: &str = "  NONE YET: PUT A SAVE ZIP INTO SAVES IN THE GAME FOLDER";
const PICK_BACK: &str = "BACK TO THE SETTINGS";
const ABOUT_PICK: [&str; 3] = [
    "THE SAVE ZIPS IN SAVES, IN THE GAME FOLDER, NEWEST FIRST.",
    "ENTER TWICE: THE GAME RESTARTS WITH THE SAVE PICKED.",
    "YOUR OLD SAVE IS ZIPPED INTO SAVES FIRST, SO IT IS KEPT.",
];
/// The note after the first Enter on a save in the list: the second one imports it.
const CONFIRM_IMPORT: &str = "ENTER AGAIN: IMPORT IT AND RESTART THE GAME";
/// The longest save name shown in the list.
const IMPORT_NAME: usize = 56;

/// A save's file name as the menu's letters can show it.
fn shown_name(name: &str) -> String {
    name.chars()
        .map(|c| c.to_ascii_uppercase())
        .map(|c| if c.is_ascii() && glyph(c as u8) != glyph(b'#') { c } else { '-' })
        .take(IMPORT_NAME)
        .collect()
}

/// A binding value sanitized to letters the menu font can draw.
fn shown_binding(value: &str) -> String {
    value
        .chars()
        .map(|c| c.to_ascii_uppercase())
        .map(|c| if c.is_ascii() && glyph(c as u8) != glyph(b'#') { c } else { '-' })
        .collect()
}

/// The setting that turns MFG Unlocker on, and what is said of it while it is picked.
const MFG: &str = "PORTSIDE_MFG_UNLOCKER";
/// The character glitch fix (`PORTSIDE_LINE_CARD_SYNC`, `crate::queue::behind`).
const GLITCH_FIX: &str = "PORTSIDE_LINE_CARD_SYNC";
const ABOUT_GLITCH_FIX: [&str; 3] = [
    "A FRAME GOES TO THE CARD ONCE IT HAS FINISHED THE LAST:",
    "NO ONE-FRAME DARK BLOCKS ON PEOPLE WHEN THE FPS DROPS.",
    "ABOUT 10 PERCENT SLOWER. APPLIES AT THE NEXT START.",
];
const ABOUT_MFG: [&str; 3] = [
    "A MOD, NOT OURS: DLSS FRAME GEN ON RTX 20 AND 30 CARDS.",
    "ON: DOWNLOADED FROM ITS GITHUB AT THE NEXT START, THEN RUN.",
    "NVIDIA DOES NOT SUPPORT IT. IF THE GAME FAILS, TURN IT OFF.",
];
/// The DLSS setting, and what is said while it is picked on in a start without NVIDIA's files.
const DLSS: &str = "PORTSIDE_MENU_DLSS";
const ABOUT_NO_DLSS: [&str; 3] = [
    "THE NVIDIA DLSS FILES ARE NOT ON THIS PC YET: THEY ARE",
    "DOWNLOADED FROM NVIDIA ON GITHUB AT THE NEXT START",
    "(ABOUT 70 MB, ONCE). SAVE AND RESTART NOW DOES IT.",
];
/// Frame generation that this run did not start with: it is made ready only at a start with it
/// on (a start with it ready but off held some PCs at 14 fps, #515, #574), so turning it on takes
/// a restart; a run started with it on changes it, or turns it off, live.
const ABOUT_FRAMEGEN_RESTART: [&str; 3] = [
    "RESTART REQUIRED TO ENABLE FRAME GENERATION: THIS RUN",
    "STARTED WITHOUT IT. SAVE AND RESTART NOW TURNS IT ON.",
    "AFTER THAT IT CHANGES, OR TURNS OFF, LIVE.",
];
const FRAMEGEN: &str = "PORTSIDE_MENU_FRAMEGEN";
/// The console, and the picture row of each: only the one of the console picked is shown.
const CONSOLE: &str = "PORTSIDE_MENU_CONSOLE";
const X_RES: &str = "PORTSIDE_MENU_RES";
const S_RES: &str = "PORTSIDE_MENU_S_RES";
/// The Series S scene sizes and the DLSS mode of each (the picture is 1920x1080). Only DLSS
/// changes it: the title's own FidelityFX path from 540 stopped it at the start (0xc0000094,
/// a division by zero in the title, 2026-11-28), so with DLSS off the scene stays at 720.
const S_MODES: [(&str, &str); 4] = [("1080", "dlaa"), ("720", "quality"), ("626", "balanced"), ("540", "performance")];
const ABOUT_S_RES: [&str; 3] = [
    "THE SIZE THE GAME RENDERS AT. THE PICTURE IS 1920X1080.",
    "OTHER THAN 720 NEEDS DLSS: THIS SETS ITS MODE (1080 IS",
    "DLAA, 720 QUALITY, 626 BALANCED, 540 PERFORMANCE).",
];
/// The note after the first Enter on it: the second one does it.
const CONFIRM_PRELOAD: &str = "ENTER AGAIN: SAVE, CLOSE THE GAME AND PRELOAD";
/// The last line of the box: where this build comes from.
const REPO: &str = "GITHUB.COM/PERFECTJUME/PORTSIDE";
/// The note while there is no news.
const NOTE_LEGEND: &str = "* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE";
/// The headings over the settings in the look of `look.rs`: the setting each comes before.
const SECTIONS: [(&str, &str); 6] = [
    ("PORTSIDE_MENU_DLSS", "UPSCALING AND FRAME RATE"),
    ("PORTSIDE_FPS_LINE", "ON SCREEN"),
    ("PORTSIDE_FULLSCREEN", "WINDOW AND INPUT"),
    ("PORTSIDE_MENU_CONSOLE", "CONSOLE AND PICTURE"),
    ("PORTSIDE_DLSS_PRESET", "GRAPHICS"),
    ("PORTSIDE_EARLY_DEPTH", "PERFORMANCE (ADVANCED)"),
];
/// The heading over the actions.
const ACTIONS_HEADING: &str = "ACTIONS";
/// The keys each list answers to, under it (what its help line says).
const KEYS_SETTINGS: [Key; 4] = [
    Key { symbol: "↑ ↓", plain: "UP/DOWN", does: "PICK" },
    Key { symbol: "← →", plain: "LEFT/RIGHT", does: "CHANGE" },
    Key { symbol: "ENTER", plain: "ENTER", does: "DOES IT" },
    Key { symbol: "F1 / ESC", plain: "F1 / ESC", does: "CLOSES" },
];
const KEYS_BINDS: [Key; 5] = [
    Key { symbol: "↑ ↓", plain: "UP/DOWN", does: "PICK" },
    Key { symbol: "ENTER", plain: "ENTER", does: "REBIND" },
    Key { symbol: "→", plain: "RIGHT", does: "+ALT" },
    Key { symbol: "← / DEL", plain: "LEFT/DEL", does: "RESET" },
    Key { symbol: "ESC", plain: "ESC", does: "GOES BACK" },
];
const KEYS_PICK: [Key; 3] = [
    Key { symbol: "↑ ↓", plain: "UP/DOWN", does: "PICK" },
    Key { symbol: "ENTER TWICE", plain: "ENTER TWICE", does: "IMPORTS IT" },
    Key { symbol: "ESC", plain: "ESC", does: "GOES BACK" },
];

/// The heading shown over row `row` (a setting, or the first action), if any.
fn heading(row: usize) -> Option<&'static str> {
    if row == ITEMS.len() {
        return Some(ACTIONS_HEADING);
    }
    let var = ITEMS.get(row)?.var;
    SECTIONS.iter().find(|(v, _)| *v == var).map(|(_, h)| *h)
}
const RIM: u32 = 4;
const UPLOADS: usize = 4;

/// A setting: the variable, its name in the menu, the values it takes
/// (`""`: not set, the build's own default), and whether a change applies at once.
struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

const ON_UNSET: &[(&str, &str)] = &[("1", "ON"), ("", "OFF")];
const UNSET_ON: &[(&str, &str)] = &[("", "OFF"), ("1", "ON")];
const STAGES: &[(&str, &str)] = &[("2", "2"), ("1", "1"), ("0", "0 OFF")];

/// The first value of each is what the launcher starts with.
#[rustfmt::skip]
const ITEMS: &[Item] = &[
    // The launcher's own choices.
    Item { var: "PORTSIDE_MENU_DLSS", label: "DLSS", values: &[("quality", "QUALITY"), ("balanced", "BALANCED"), ("performance", "PERFORMANCE"), ("dlaa", "DLAA (NATIVE)"), ("off", "OFF")], live: false },
    Item { var: "PORTSIDE_MENU_FRAMEGEN", label: "FRAME GENERATION", values: &[("0", "OFF"), ("2", "2X"), ("3", "3X"), ("4", "4X"), ("5", "5X"), ("6", "6X (MOST)")], live: false },
    // DLSS Frame Generation where it runs (RTX 40 and later), else AMD's FSR 3 (2X only).
    Item { var: "PORTSIDE_MENU_FG_TYPE", label: "FRAME GEN TYPE", values: &[("auto", "AUTO"), ("dlss", "DLSS"), ("fsr", "FSR 3 (OLDER CARDS)")], live: false },
    // Someone else's mod (apps\portside\src\play.rs): downloaded at the next start, then loaded.
    Item { var: MFG, label: "MFG UNLOCKER (MOD, RTX 20/30)", values: UNSET_ON, live: false },
    Item { var: "PORTSIDE_MENU_FPS", label: "FRAME RATE CAP", values: &[("1000", "NONE"), ("120", "120"), ("60", "60"), ("30", "30 (THE GAME)")], live: false },
    Item { var: "PORTSIDE_FPS_LINE", label: "FPS AT THE TOP", values: &[("1", "ON"), ("0", "OFF")], live: true },
    Item { var: "PORTSIDE_PANEL", label: "STATS PANEL (F3)", values: &[("0", "OFF"), ("1", "ON")], live: true },
    Item { var: "PORTSIDE_FULLSCREEN", label: "FULLSCREEN (NO BORDER)", values: UNSET_ON, live: false },
    Item { var: "PORTSIDE_MOUSE_CAPTURE", label: "MOUSE CAPTURE", values: UNSET_ON, live: false },
    // Keys and sensitivity in bindings.ini in %LOCALAPPDATA%\portside (apps\portside\src\play.rs).
    Item { var: "PORTSIDE_MNK", label: "MOUSE AND KEYBOARD", values: UNSET_ON, live: true },
    // Native Scaleform in-game KBM prompts (Style 1 Classic RAGE PC White): AUTO follows PORTSIDE_MNK.
    Item { var: "PORTSIDE_MNK_UI", label: "KBM IN-GAME PROMPTS", values: &[("", "AUTO"), ("1", "ON"), ("0", "OFF")], live: false },
    Item { var: "PORTSIDE_IME_ENGLISH", label: "ENGLISH KEYBOARD", values: UNSET_ON, live: false },
    Item { var: "PORTSIDE_MENU_CONSOLE", label: "CONSOLE", values: &[("series-x", "SERIES X"), ("series-s", "SERIES S (FASTER)")], live: false },
    Item { var: X_RES, label: "SERIES X PICTURE", values: &[("1440", "2560X1440"), ("1080", "1920X1080"), ("1080to1440", "1080P TO 1440P"), ("4k", "3840X2160")], live: false },
    // In place of SERIES X PICTURE when CONSOLE is Series S.
    Item { var: S_RES, label: "SERIES S PICTURE", values: &[("1080", "1920X1080 (DLAA)"), ("720", "1280X720 (THE GAME)"), ("626", "1113X626"), ("540", "960X540 (FASTEST)")], live: false },
    // The layer's switches.
    Item { var: "PORTSIDE_DLSS_PRESET", label: "DLSS MODEL", values: &[("", "DEFAULT"), ("k", "K"), ("j", "J"), ("m", "M"), ("l", "L")], live: false },
    Item { var: "PORTSIDE_AMBIENT", label: "LIGHT ESTIMATE", values: &[("0.8", "0.8"), ("1", "1"), ("0.5", "0.5"), ("", "OFF")], live: false },
    Item { var: "PORTSIDE_AMBIENT_SPECULAR", label: "REFLECTION ESTIMATE", values: ON_UNSET, live: false },
    Item { var: "PORTSIDE_AMBIENT_AIR", label: "FOG CAP", values: &[("1.5", "1.5"), ("1", "1"), ("2", "2"), ("", "NONE")], live: false },
    // The launcher adds what it needs (apps\portside\src\play.rs, `settings`). About 15 fps at 1440p on an
    // RTX 4080, now and then far less for a while (1-2 Dec).
    Item { var: "PORTSIDE_BVH_BUILDER", label: "RAY TRACING (SLOW, EXPERIMENTAL)", values: UNSET_ON, live: false },
    // On unless "0": a file saved by an earlier version holds an empty value (its OFF) or "1",
    // and both start it on, so nobody keeps it off from before by accident (2026-11-27).
    Item { var: "PORTSIDE_WATER_LIGHT", label: "WATER LIGHT", values: &[("", "ON"), ("0", "OFF")], live: false },
    Item { var: "PORTSIDE_LEAVE_OUT", label: "HEAT HAZE AND DECAL DEFRAG", values: &[("02384a60fda6f2d0,731a39171b568298", "LEFT OUT"), ("", "RUN (SLOWER, SMEARS)")], live: false },
    // A frame goes to the card once it has run the last: no characters' one-frame dark blocks, ~10% slower.
    Item { var: GLITCH_FIX, label: "CHARACTER GLITCH FIX", values: UNSET_ON, live: false },
    Item { var: "PORTSIDE_EARLY_DEPTH", label: "EARLY DEPTH TEST", values: ON_UNSET, live: false },
    Item { var: "PORTSIDE_WC_NO_BACK", label: "SKIP BIG COPY-BACKS", values: ON_UNSET, live: false },
    Item { var: "PORTSIDE_SOFT_VIEWS", label: "SOFT VIEWS (NO CUT FREEZES)", values: &[("copies", "ON"), ("", "OFF")], live: false },
    Item { var: "PORTSIDE_TEXTURE_NO_WAIT", label: "TEXTURE NO WAIT", values: ON_UNSET, live: false },
    Item { var: "PORTSIDE_RELAY", label: "RELAY (SPEED, TRIANGLES)", values: STAGES, live: false },
    Item { var: "PORTSIDE_CARD_STEPS", label: "CARD STEPS", values: STAGES, live: false },
    Item { var: "PORTSIDE_INDIRECT_BATCH", label: "INDIRECT BATCH", values: STAGES, live: false },
    Item { var: "PORTSIDE_CARD_BUFFERS_MIN_KB", label: "CARD COMPARES FROM (KB)", values: &[("64", "64"), ("1024", "1024")], live: false },
    Item { var: "PORTSIDE_PORT_CONSTANTS", label: "CONSTANTS HEAP IN PLACE", values: UNSET_ON, live: false },
    // THIN records the title's list calls on our threads. On an RTX 5080 with a 6-core CPU heads did not
    // draw with it and frames were slower (14 a second with it, 21 to 28 without): switches for it and for
    // what goes with it. Frame generation needs the line of submissions: without THIN, ASYNC SUBMIT gives it.
    Item { var: "PORTSIDE_THIN", label: "THIN LISTS (HEADS MAY BE MISSING)", values: ON_UNSET, live: false },
    Item { var: "PORTSIDE_JOIN_PARTS", label: "JOIN PARTS", values: &[("8", "8"), ("", "1 (OFF)")], live: false },
    Item { var: "PORTSIDE_ASYNC_SUBMIT", label: "ASYNC SUBMIT (FRAME GEN WITHOUT THIN)", values: UNSET_ON, live: false },
];
/// The lines after the settings.
const ACTIONS: [&str; 8] = [
    "SAVE AND RESTART NOW",
    "SAVE FOR NEXT START",
    "PRELOAD SHADERS (RESTARTS THE GAME)",
    "RESET ALL TO PLAY DEFAULTS",
    "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)",
    "IMPORT SAVE (PICK FROM SAVES)",
    "KEY BINDINGS (MOUSE AND KEYBOARD)",
    "CLOSE",
];
/// The action that opens the list of key bindings ([`binds`]).
const BINDS: usize = 6;
const BINDS_TITLE: &str = "KEY BINDINGS                      ESC GOES BACK";
const BINDS_HELP: &str = "UP/DOWN PICK  ENTER REBIND  RIGHT +ALT  LEFT/DEL RESET";
const BINDS_RESET: &str = "RESET KEY BINDINGS TO DEFAULTS";
const CONFIRM_BINDS_RESET: &str = "ENTER AGAIN: RESET ALL KEY BINDINGS TO DEFAULTS";
const BINDS_BACK: &str = "BACK TO THE SETTINGS";
const BINDS_OFF: &str = "NO FOLDER FOR BINDINGS.INI";
const BINDS_SAVED_LIVE: &str = "CHANGES SAVE TO BINDINGS.INI AND APPLY IMMEDIATELY";
const BINDS_MNK_HINT: &str = "NOTE: TURN ON MOUSE AND KEYBOARD IN SETTINGS TO USE KEYS";
const ABOUT_BINDS: [&str; 3] = [
    "ENTER: SET PRIMARY KEY. RIGHT: ADD A SECOND KEY.",
    "LEFT OR BACKSPACE: REMOVE 2ND KEY OR RESET LINE.",
    "ESC CANCELS. SENSITIVITY: LEFT/RIGHT. SAVED LIVE.",
];

fn get(var: &str) -> String {
    std::env::var(var).unwrap_or_default()
}

/// Where the menu saves: the file `PORTSIDE_MENU_FILE` names (`portside play` sets it); else,
/// however the game was started (a script, another launcher), the one `portside play` reads at
/// every start, `portside-settings.txt` in `PORTSIDE_HOME` or `%LOCALAPPDATA%\portside`.
fn settings_file() -> Option<std::path::PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    set("PORTSIDE_MENU_FILE")
        .or_else(|| set("PORTSIDE_HOME").map(|home| home.join("portside-settings.txt")))
        .or_else(|| set("LOCALAPPDATA").map(|base| base.join("portside").join("portside-settings.txt")))
}

/// The first start of a new portside-runtime.exe: the seconds it plays before it starts
/// again by itself (`PORTSIDE_WARMUP_RESTART`, set by the launcher while the exe
/// has no mark under `%LOCALAPPDATA%\portside\warmed`). On the RTX 5070, every
/// new build's first run stayed at a flat 14 fps (Present ~40 ms) for as long as
/// it ran, and every later run was normal (27-29 fps), even after a first run of
/// 45 seconds; a copy of an exe already run was fast at once (2026-11-27). Likely
/// the driver's cache of the program; not ours to fix, so it is run through once.
/// Draws in a frame from which the warm-up's time counts: the game's scenes
/// (loading into the world: about 300, in the world: thousands), not its
/// title screen and menus (about 10).
const SCENE_DRAWS: u64 = 100;

pub(crate) fn warmup_seconds() -> Option<u64> {
    get("PORTSIDE_WARMUP_RESTART").parse().ok().filter(|s| *s > 0)
}

/// Marks this portside-runtime.exe as warmed up, whether it went down. Only a
/// written mark can end the warm-up: the launcher arms a new one whenever
/// none exists (`apps/portside/src/play.rs`, `warmup_mark`), so the write's
/// result is what decides whether the restart is safe to do.
fn mark_written(mark: &std::path::Path) -> bool {
    if let Some(dir) = mark.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(mark, "this portside-runtime.exe was warmed up (its first start, then a restart)\r\n").is_ok()
}

/// The start's notice lines for the warm-up start ([`warmup_seconds`]).
pub(crate) fn warmup_notice(seconds: u64) -> Vec<String> {
    vec![
        "FIRST START OF THIS VERSION: A ONE-TIME WARM-UP".to_owned(),
        format!("THE GAME RESTARTS BY ITSELF {seconds} SECONDS AFTER IT"),
        "LOADS INTO THE GAME (PRESS A AT THE TITLE SCREEN)".to_owned(),
        "THIS HAPPENS ONCE PER NEW VERSION, AND IS NEEDED:".to_owned(),
        "WITHOUT IT THE FIRST RUN STAYS AT ABOUT 14 FPS".to_owned(),
        String::new(),
    ]
}

/// Starts `command_line` in a console window of its own, with that console's input and output.
/// (`std::process::Command` always hands its child this process's standard handles: the restarted
/// launcher then wrote into the old launcher's pipe and log, not its own window, and kept the old
/// launcher waiting on that pipe.)
fn new_console(command_line: &str) -> std::io::Result<()> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CREATE_NEW_CONSOLE, CreateProcessW, PROCESS_INFORMATION, STARTUPINFOW};
    let mut line: Vec<u16> = command_line.encode_utf16().chain(Some(0)).collect();
    // SAFETY: plain structs, zero is their empty value.
    let mut startup: STARTUPINFOW = unsafe { std::mem::zeroed() };
    startup.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    let mut process: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `line` is a writable, terminated UTF-16 string; no handles inherited; this
    // process's environment and folder.
    let made = unsafe {
        CreateProcessW(
            std::ptr::null(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_NEW_CONSOLE,
            std::ptr::null(),
            std::ptr::null(),
            &startup,
            &mut process,
        )
    };
    if made == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the two handles CreateProcessW gave, closed once.
    unsafe {
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
    }
    Ok(())
}

/// Whether a change of `item` shows at once. Frame generation does when this run started with
/// it ready (the launcher asks for that whenever Streamline is there).
fn live(item: &Item) -> bool {
    item.live || (item.var == "PORTSIDE_MENU_FRAMEGEN" && crate::streamline::framegen_live())
}

/// Whether F1 opens this menu (`PORTSIDE_F1_MENU=1`). Off by default: the
/// settings moved to the launcher (3 Dec, the user: "make it so those are in
/// launcher and not in f1 anymore"); they are read from the same file.
fn f1_menu_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_F1_MENU").is_some_and(|v| v == "1"))
}

/// Whether the frame-rate line is shown at the top while the menu is closed
/// (`PORTSIDE_FPS_LINE=0`: not; the menu changes it).
fn fps_line_on() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| AtomicBool::new(std::env::var_os("PORTSIDE_FPS_LINE").is_none_or(|v| v != "0")))
}

/// The rate that line shows: the frames rendered a second and the frames shown for each.
fn fps_rate() -> Option<Rate> {
    if !fps_line_on().load(Ordering::Relaxed) {
        return None;
    }
    // The stats panel (F3) says the same.
    if super::panel::shown().load(Ordering::Relaxed) {
        return None;
    }
    let tenths = super::METER_FPS_TENTHS.load(Ordering::Relaxed);
    (tenths > 0).then(|| Rate { tenths, per: crate::streamline::shown_per_frame() })
}

/// That line in dot letters: the frames rendered a second and, while frame generation shows
/// more, those shown.
fn fps_line() -> Option<String> {
    let rate = fps_rate()?;
    let fps = f64::from(rate.tenths) / 10.0;
    Some(match rate.per {
        1 => format!("FPS: {fps:.1}"),
        per => format!("FPS: {fps:.1}  FG: {:.1}", fps * f64::from(per)),
    })
}

/// The index of `value` among the item's values (an unknown value: shown as
/// itself, at the end).
fn index_of(item: &Item, value: &str) -> Option<usize> {
    item.values.iter().position(|(v, _)| *v == value)
}

/// The setting as a switch, on or off, where its two values are ON and OFF and `value` is one
/// of them (else its text).
fn switched(item: &Item, value: &str) -> Option<bool> {
    let [(_, a), (_, b)] = item.values else { return None };
    if !matches!((*a, *b), ("ON", "OFF") | ("OFF", "ON")) {
        return None;
    }
    index_of(item, value).map(|i| item.values[i].1 == "ON")
}

/// What the menu shows for `value`: its label, an unknown value as itself,
/// and a value the launcher did not set (a start without play.ps1) as
/// "NOT SET" rather than a blank.
fn shown_value(item: &Item, value: &str) -> String {
    match index_of(item, value) {
        Some(i) => item.values[i].1.to_owned(),
        None if value.is_empty() => "NOT SET".to_owned(),
        None => value.to_ascii_uppercase(),
    }
}

/// `PORTSIDE_MENU_MOUSE_LOG=1`: the log has a line for each thing the mouse does to the menu (where,
/// over what, and what came of it).
fn mouse_log() -> bool {
    crate::pointer::log_on()
}

/// Marks a key in [`keys`] the mouse pressed (a click on a value, a switch, an action; the right
/// button's Esc): handled as the key is, but it does not end the wheel's scroll.
const MOUSE_KEY: u16 = 0x8000;

/// Keys pressed, gathered on a thread of their own every 10 ms: a frame
/// lasts 50 ms and more, and a short press would fall between two frames.
fn keys() -> &'static Mutex<Vec<u16>> {
    static KEYS: OnceLock<Mutex<Vec<u16>>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let _ = std::thread::Builder::new().name("settings menu keys".into()).spawn(|| {
            const WATCHED: [u16; 9] = [VK_F1, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_ESCAPE, VK_BACK, VK_DELETE];
            let mut was = [false; WATCHED.len()];
            let mut mouse = MousePoll::default();
            let mut scripted = scripted_menu_keys();
            let began = std::time::Instant::now();
            loop {
                std::thread::sleep(Duration::from_millis(10));
                // `PORTSIDE_MENU_KEYS` (tests): keys pressed at given seconds, without focus.
                while scripted.first().is_some_and(|&(at, _)| began.elapsed().as_secs_f64() >= at) {
                    let (_, vk) = scripted.remove(0);
                    keys().lock().unwrap_or_else(|e| e.into_inner()).push(vk);
                }
                let mut process = 0;
                // SAFETY: plain queries; room for the answer.
                let foreground = unsafe { GetForegroundWindow() };
                // SAFETY: as above.
                unsafe { GetWindowThreadProcessId(foreground, &mut process) };
                let ours = process == std::process::id();
                for (i, &vk) in WATCHED.iter().enumerate() {
                    // SAFETY: a plain query.
                    let down = ours && unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
                    if down && !was[i] {
                        keys().lock().unwrap_or_else(|e| e.into_inner()).push(vk);
                    }
                    was[i] = down;
                }
                mouse.poll(ours.then_some(foreground));
            }
        });
        Mutex::new(Vec::new())
    })
}

/// The mouse as the key thread reads it every 10 ms while the menu is open and our window is in
/// front: where the cursor is, and the buttons (the title's window does not pass on every mouse
/// message: its own loop takes them, and only the first ever reached the menu; the cursor and
/// the buttons' state are always there). What it finds goes to [`crate::pointer`] as the
/// window's procedure would have sent it; the wheel comes from raw input (`portside-hle`).
#[derive(Default)]
struct MousePoll {
    /// The cursor's place in the window's client area when last seen.
    at: Option<(i32, i32)>,
    /// The buttons (left, right, as the player has them) when last read, and whether each went
    /// down while the menu was open (a click counts when it comes up again).
    down: [bool; 2],
    in_menu: [bool; 2],
}

impl MousePoll {
    fn poll(&mut self, window: Option<windows_sys::Win32::Foundation::HWND>) {
        use crate::pointer::{Pointer, push};
        use windows::Win32::Foundation::{HWND, POINT, RECT};
        use windows::Win32::Graphics::Gdi::ScreenToClient;
        use windows::Win32::UI::WindowsAndMessaging::{GetClientRect, GetCursorPos, GetSystemMetrics, SM_SWAPBUTTON};
        let open = Self::menu_open();
        // GetAsyncKeyState reads the buttons as they are made, not as the player swapped them.
        // SAFETY: a plain query.
        let swapped = unsafe { GetSystemMetrics(SM_SWAPBUTTON) } != 0;
        let (left, right) = if swapped { (0x02, 0x01) } else { (0x01, 0x02) };
        // With the mouse's raw input the clicks come from there (`portside-hle`), not from here.
        let raw = crate::pointer::raw_buttons();
        // SAFETY: plain queries.
        let down = [left, right].map(|vk| !raw && window.is_some() && unsafe { GetAsyncKeyState(vk) } < 0);
        let place = window.filter(|_| open).and_then(|w| {
            let w = HWND(w);
            let (mut point, mut area) = (POINT::default(), RECT::default());
            // SAFETY: plain queries about a window of ours; room for the answers.
            unsafe {
                GetCursorPos(&mut point).ok()?;
                ScreenToClient(w, &mut point).ok().ok()?;
                GetClientRect(w, &mut area).ok()?;
            }
            (area.right > 0 && area.bottom > 0).then(|| {
                ((point.x, point.y), (point.x as f32 + 0.5) / area.right as f32, (point.y as f32 + 0.5) / area.bottom as f32)
            })
        });
        match place {
            Some((point, x, y)) => {
                if self.at != Some(point) {
                    self.at = Some(point);
                    push(Pointer { press: crate::pointer::Press::Move, x, y });
                }
                for (i, press) in [crate::pointer::Press::Left, crate::pointer::Press::Right].into_iter().enumerate() {
                    if self.down[i] && !down[i] && self.in_menu[i] {
                        push(Pointer { press, x, y });
                    }
                }
            }
            None => self.at = None,
        }
        for i in 0..2 {
            if down[i] && !self.down[i] {
                self.in_menu[i] = open && place.is_some();
            }
        }
        self.down = down;
    }

    fn menu_open() -> bool {
        crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
    }
}

/// `PORTSIDE_MENU_KEYS=<seconds>:<key>,...` (tests; unset: none): menu keys pressed that many seconds after
/// the menu's key thread starts (about when the first frame is shown), focus or not. Keys: F1, Up, Down,
/// Left, Right, Enter, Esc. In time order.
fn scripted_menu_keys() -> Vec<(f64, u16)> {
    let list = std::env::var("PORTSIDE_MENU_KEYS").unwrap_or_default();
    let mut keys: Vec<(f64, u16)> = list
        .split(',')
        .filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            let vk = match key.trim() {
                "F1" => VK_F1,
                "Up" => VK_UP,
                "Down" => VK_DOWN,
                "Left" => VK_LEFT,
                "Right" => VK_RIGHT,
                "Enter" => VK_RETURN,
                "Esc" => VK_ESCAPE,
                _ => return None,
            };
            Some((at.trim().parse().ok()?, vk))
        })
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    keys
}

/// The box's size in pixels.
const fn size(scale: u32) -> (u32, u32) {
    ((COLUMNS * CELL.0 + 2 * RIM) * scale, (LINES * CELL.1 + 2 * RIM) * scale)
}

fn lit(lines: &[String], x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= COLUMNS {
        return false;
    }
    let Some(&c) = lines.get((y / CELL.1) as usize).and_then(|l| l.as_bytes().get((x / CELL.0) as usize)) else {
        return false;
    };
    (glyph(c.to_ascii_uppercase())[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

fn painted(lines: &[String], scale: u32, colours: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let (width, height) = size(scale);
    let bytes = colours[0].len();
    let mut out = vec![0; pitch * height as usize];
    for y in 0..height / scale {
        let top = pitch * (y * scale) as usize;
        for x in 0..width / scale {
            let colour = colours[usize::from(lit(lines, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bytes;
                out[at..at + bytes].copy_from_slice(colour);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
    out
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    /// The card's buffer was copied into before (it is in the copy-source state;
    /// at first it is in the common state, promoted by the first copy).
    used: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(scale);
        let pitch = (width * colours(format)?[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { format, scale, pitch, uploads, card: card?, turn: 0, fresh: false, used: false })
    }

    fn write(&mut self, lines: &[String]) {
        let Some(colours) = colours(self.format) else { return };
        let picture = painted(lines, self.scale, colours, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read frames ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }
}

/// The menu of a presenter.
pub(super) struct Menu {
    /// The values chosen, by item (as at start until changed).
    values: Vec<String>,
    /// The values at start.
    started: Vec<String>,
    /// The line picked: an item, or an action after them.
    at: usize,
    note: String,
    changed: bool,
    /// What the buffer holds: the frame-rate line, or (none) the menu's lines.
    painted: Option<String>,
    buffers: Option<Buffers>,
    /// The panel and pill of `look.rs`; the dot letters of `buffers` where it cannot draw.
    look: Look,
    failed: bool,
    /// The saves in `Saves` that can be imported (read when the menu opens), and the line
    /// picked in their list (`imports.len()`: the line back), shown while `picking`.
    imports: Vec<String>,
    import_at: usize,
    picking: bool,
    /// The key bindings list, while it is shown.
    binds: Option<binds::Binds>,
}

impl Menu {
    pub(super) fn new() -> Menu {
        // Start the key thread now: F1 must be seen while the menu is closed.
        let _ = keys();
        look::warm();
        // `PORTSIDE_MENU_OPEN=1`: shown from the start (to look at it in a run nobody presses keys in).
        if std::env::var_os("PORTSIDE_MENU_OPEN").is_some_and(|v| v == "1") {
            crate::SETTINGS_MENU_OPEN.store(true, Ordering::Relaxed);
        }
        let values: Vec<String> = ITEMS.iter().map(|i| get(i.var)).collect();
        Menu { started: values.clone(), values, at: 0, note: String::new(), changed: true, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None }
    }

    fn open() -> bool {
        crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
    }

    /// The value of the setting `var` as the menu holds it now.
    fn value(&self, var: &str) -> &str {
        ITEMS.iter().position(|i| i.var == var).map_or("", |i| self.values[i].as_str())
    }

    /// Row `row` is left out: the picture row of the console not picked.
    fn hidden(&self, row: usize) -> bool {
        let series_s = self.value(CONSOLE) == "series-s";
        ITEMS.get(row).is_some_and(|i| if series_s { i.var == X_RES } else { i.var == S_RES })
    }

    /// The rows shown, settings then actions.
    fn rows(&self) -> Vec<usize> {
        (0..ITEMS.len() + ACTIONS.len()).filter(|r| !self.hidden(*r)).collect()
    }

    /// The row shown `step` (+1 / -1) from the one picked, round the ends.
    fn step(&self, step: isize) -> usize {
        let rows = self.rows();
        let n = rows.len() as isize;
        match rows.iter().position(|r| *r == self.at) {
            Some(p) => rows[(p as isize + step).rem_euclid(n) as usize],
            None => rows.iter().copied().find(|r| *r > self.at).unwrap_or(rows[0]),
        }
    }

    fn lines(&self) -> Vec<String> {
        if self.picking {
            return self.pick_lines();
        }
        if let Some(b) = &self.binds {
            return self.bind_lines(b);
        }
        let rows = self.rows();
        let total = rows.len();
        let at = rows.iter().position(|r| *r == self.at).unwrap_or(0);
        let first = at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        let mut out = vec![
            "SETTINGS                       F1 OR ESC CLOSES".to_owned(),
            "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER DOES IT".to_owned(),
            String::new(),
        ];
        for &row in &rows[first..(first + ROWS).min(total)] {
            let cursor = if row == self.at { '>' } else { ' ' };
            let line = if let Some(item) = ITEMS.get(row) {
                let value = &self.values[row];
                let shown = shown_value(item, value);
                let mark = if *value != self.started[row] { if live(item) { " *LIVE" } else { " *" } } else if live(item) { " LIVE" } else { "" };
                format!("{cursor} {:<27} < {shown} >{mark}", item.label)
            } else {
                format!("{cursor} {}", ACTIONS[row - ITEMS.len()])
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        out.extend(self.about().iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { NOTE_LEGEND.to_owned() } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// What the line picked does, where that needs saying (else blank lines).
    fn about(&self) -> [&'static str; 3] {
        if self.at == ITEMS.len() + PRELOAD {
            ABOUT_PRELOAD
        } else if self.at == ITEMS.len() + EXPORT {
            ABOUT_EXPORT
        } else if self.at == ITEMS.len() + IMPORT {
            ABOUT_IMPORT
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == MFG) {
            ABOUT_MFG
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == GLITCH_FIX) {
            ABOUT_GLITCH_FIX
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == S_RES) {
            ABOUT_S_RES
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == DLSS)
            && !matches!(self.values[self.at].as_str(), "" | "off")
            && std::env::var_os("PORTSIDE_STREAMLINE_DIR").is_none()
        {
            ABOUT_NO_DLSS
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FRAMEGEN && !live(i))
            && !matches!(self.values[self.at].as_str(), "" | "0")
        {
            ABOUT_FRAMEGEN_RESTART
        } else {
            [""; 3]
        }
    }

    /// What the menu shows, for its look (`look.rs`): the lines of [`Menu::lines`], with
    /// headings over the groups of settings.
    fn view(&self) -> View {
        if self.picking {
            return self.pick_view();
        }
        if let Some(b) = &self.binds {
            return self.bind_view(b);
        }
        let (mut lines, mut picked, mut targets) = (Vec::new(), 0, Vec::new());
        for row in self.rows() {
            if let Some(name) = heading(row) {
                lines.push(Line::Heading(name));
                targets.push(None);
            }
            let is = row == self.at;
            if is {
                picked = lines.len();
            }
            targets.push(Some(row));
            lines.push(match ITEMS.get(row) {
                Some(item) => {
                    let value = &self.values[row];
                    Line::Setting {
                        label: item.label,
                        value: shown_value(item, value),
                        changed: *value != self.started[row],
                        live: live(item),
                        switch: switched(item, value),
                    }
                }
                None => Line::Action { text: ACTIONS[row - ITEMS.len()] },
            });
        }
        View {
            place: "SETTINGS",
            keys: &KEYS_SETTINGS,
            lines,
            picked,
            about: self.about(),
            note: if self.note.is_empty() { NOTE_LEGEND.to_owned() } else { self.note.clone() },
            status: !self.note.is_empty(),
            link: REPO,
            targets,
            first: self.look.first(),
        }
    }

    /// The key bindings, as [`Menu::bind_lines`] has them.
    fn bind_view(&self, b: &binds::Binds) -> View {
        let (mut lines, mut picked, mut targets) = (vec![Line::Heading("CONTROLS")], 0, vec![None]);
        for row in 0..binds::ROWS.len() + 2 {
            if row == binds::ROWS.len() {
                lines.push(Line::Heading("OPTIONS"));
                targets.push(None);
            }
            let is = row == b.at;
            if is {
                picked = lines.len();
            }
            targets.push(Some(row));
            lines.push(match binds::ROWS.get(row) {
                Some(&(name, label)) => {
                    let value = b.value(name);
                    let shown = if value.is_empty() { "NONE".to_owned() } else { shown_binding(&value) };
                    // The sensitivity is changed with Left/Right, as a setting is.
                    if name == binds::SENSITIVITY {
                        Line::Setting { label, value: shown, changed: false, live: false, switch: None }
                    } else {
                        Line::Keys { label, keys: shown }
                    }
                }
                None if row == binds::ROWS.len() => Line::Action { text: BINDS_RESET },
                None => Line::Action { text: BINDS_BACK },
            });
        }
        View {
            place: "KEY BINDINGS",
            keys: &KEYS_BINDS,
            lines,
            picked,
            about: ABOUT_BINDS,
            note: if self.note.is_empty() { BINDS_SAVED_LIVE.to_owned() } else { self.note.clone() },
            status: !self.note.is_empty(),
            link: REPO,
            targets,
            first: self.look.first(),
        }
    }

    /// The saves IMPORT SAVE lists, as [`Menu::pick_lines`] has them.
    fn pick_view(&self) -> View {
        let (mut lines, mut targets) = (Vec::new(), Vec::new());
        if self.imports.is_empty() {
            lines.push(Line::Info(PICK_NONE.trim_start()));
            targets.push(None);
        }
        let mut picked = 0;
        for row in 0..=self.imports.len() {
            let is = row == self.import_at;
            if is {
                picked = lines.len();
            }
            targets.push(Some(row));
            lines.push(match self.imports.get(row) {
                Some(name) => Line::Save { name: shown_name(name) },
                None => Line::Action { text: PICK_BACK },
            });
        }
        View {
            place: "IMPORT SAVE",
            keys: &KEYS_PICK,
            lines,
            picked,
            about: ABOUT_PICK,
            note: if self.note.is_empty() { format!("{} IN SAVES", self.imports.len()) } else { self.note.clone() },
            status: !self.note.is_empty(),
            link: REPO,
            targets,
            first: self.look.first(),
        }
    }

    /// The list KEY BINDINGS opens, in the box's lines.
    fn bind_lines(&self, b: &binds::Binds) -> Vec<String> {
        let mut out = vec![BINDS_TITLE.to_owned(), BINDS_HELP.to_owned(), String::new()];
        let total = binds::ROWS.len() + 2;
        let first = b.at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        for row in first..(first + ROWS).min(total) {
            let cursor = if row == b.at { '>' } else { ' ' };
            let line = if let Some((name, label)) = binds::ROWS.get(row) {
                let value = b.value(name);
                let shown = if value.is_empty() { "NONE".to_owned() } else { shown_binding(&value) };
                format!("{cursor} {label:<27} {shown}")
            } else if row == binds::ROWS.len() {
                format!("{cursor} {BINDS_RESET}")
            } else {
                format!("{cursor} {BINDS_BACK}")
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        out.extend(ABOUT_BINDS.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { BINDS_SAVED_LIVE.to_owned() } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// Applies a captured virtual-key code (`1..=254`) to the selected binding row.
    fn apply_heard(&mut self, vk: u8) {
        let Some(b) = self.binds.as_mut() else { return };
        let Some(&(name, label)) = binds::ROWS.get(b.at) else { return };
        let key = binds::name(vk);
        let key_upper = key.to_ascii_uppercase();
        let note = match b.mode {
            binds::ListenMode::Replace => {
                if b.set(name, &key) {
                    if let Some(other) = b.conflict(name, &key) {
                        format!("{key_upper} SET (ALSO ON {other})")
                    } else {
                        format!("{label}: {key_upper}")
                    }
                } else {
                    "COULD NOT SAVE BINDINGS.INI".to_owned()
                }
            }
            binds::ListenMode::Add => match b.add(name, &key) {
                binds::AddOutcome::Added(all) => {
                    if let Some(other) = b.conflict(name, &key) {
                        format!("{key_upper} ADDED (ALSO ON {other})")
                    } else {
                        format!("{label}: {}", shown_binding(&all))
                    }
                }
                binds::AddOutcome::AlreadyPresent => format!("{label}: ALREADY HAS {key_upper}"),
                binds::AddOutcome::Full => "MAX 3 KEYS PER ACTION (ENTER TO REPLACE)".to_owned(),
                binds::AddOutcome::SaveFailed => "COULD NOT SAVE BINDINGS.INI".to_owned(),
            },
        };
        self.note = note.chars().take(COLUMNS as usize).collect();
        self.changed = true;
    }

    /// While a binding waits for its key: the key or button pressed is written.
    fn hear_binding(&mut self) {
        let vk = self.binds.as_mut().and_then(binds::Binds::heard);
        if let Some(vk) = vk {
            self.apply_heard(vk);
        }
    }

    /// The list IMPORT SAVE opens, in the box's lines.
    fn pick_lines(&self) -> Vec<String> {
        let mut out = vec![PICK_TITLE.to_owned(), PICK_HELP.to_owned(), String::new()];
        if self.imports.is_empty() {
            out.push(PICK_NONE.to_owned());
        }
        let rows = ROWS - (out.len() - 3);
        let total = self.imports.len() + 1;
        let first = self.import_at.saturating_sub(rows / 2).min(total.saturating_sub(rows));
        for row in first..(first + rows).min(total) {
            let cursor = if row == self.import_at { '>' } else { ' ' };
            let name = self.imports.get(row).map_or_else(|| PICK_BACK.to_owned(), |n| shown_name(n));
            out.push(format!("{cursor} {name}").chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        out.extend(ABOUT_PICK.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { format!("{} IN SAVES", self.imports.len()) } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// Changes item `i` by `step` (+1 / -1) through its values.
    fn change(&mut self, i: usize, step: isize) {
        let item = &ITEMS[i];
        let n = item.values.len() as isize;
        let now = index_of(item, &self.values[i]).map_or(-1, |x| x as isize);
        let next = if now < 0 { if step > 0 { 0 } else { n - 1 } } else { (now + step).rem_euclid(n) };
        self.values[i] = item.values[next as usize].0.to_owned();
        if live(item) {
            self.apply_live(i);
        }
        self.note.clear();
        if item.var == FRAMEGEN && !live(item) && !matches!(self.values[i].as_str(), "" | "0") {
            "RESTART REQUIRED TO ENABLE FRAME GENERATION".clone_into(&mut self.note);
        }
        self.match_series_s(item.var);
    }

    /// On Series S the scene's size and DLSS's mode are one choice: a change of either
    /// (`changed`) sets the other. DLSS off is the game's 720, and 720 picked leaves it off.
    fn match_series_s(&mut self, changed: &str) {
        let (Some(dlss), Some(res)) = (ITEMS.iter().position(|i| i.var == DLSS), ITEMS.iter().position(|i| i.var == S_RES)) else {
            return;
        };
        if self.value(CONSOLE) != "series-s" {
            return;
        }
        let off = matches!(self.values[dlss].as_str(), "" | "off");
        if changed == DLSS {
            let size = S_MODES.iter().find(|(_, m)| *m == self.values[dlss]).map_or("720", |(s, _)| *s);
            size.clone_into(&mut self.values[res]);
        } else if changed == S_RES
            && !(off && self.values[res] == "720")
            && let Some((_, mode)) = S_MODES.iter().find(|(s, _)| *s == self.values[res])
        {
            (*mode).clone_into(&mut self.values[dlss]);
        }
    }

    /// A setting the build reads at each use: changed in this run's environment at once.
    fn apply_live(&self, i: usize) {
        let (var, value) = (ITEMS[i].var, &self.values[i]);
        // SAFETY: the variables changed here are read by this build with
        // std::env::var at each use; Windows' environment block is locked by
        // the process heap's routines, and std holds its own lock.
        unsafe {
            if value.is_empty() {
                std::env::remove_var(var);
            } else {
                std::env::set_var(var, value);
            }
        }
        match var {
            // Off (0) or the frames shown for each one rendered, from the next present on.
            "PORTSIDE_MENU_FRAMEGEN" => crate::streamline::set_framegen(value.parse().unwrap_or(0)),
            "PORTSIDE_FPS_LINE" => fps_line_on().store(value != "0", Ordering::Relaxed),
            "PORTSIDE_PANEL" => super::panel::shown().store(value == "1", Ordering::Relaxed),
            "PORTSIDE_MNK" => {
                if value.is_empty() {
                    // Explicit "0" overrides any PORTSIDE_MNK_BINDINGS inherited from launch so
                    // toggling Mouse & Keyboard OFF restores controller input live immediately.
                    // SAFETY: same process environment lock invariant as above.
                    unsafe { std::env::set_var("PORTSIDE_MNK", "0") };
                }
                crate::MNK_BINDINGS_CHANGED.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// Writes the changed values over those in the settings file.
    fn save(&mut self) -> bool {
        let Some(path) = settings_file() else {
            self.note = "NO FOLDER FOR THE SETTINGS FILE".to_owned();
            return false;
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut kept: Vec<(String, String)> = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())))
            .filter(|(k, _)| k.starts_with("PORTSIDE_"))
            .collect();
        for (i, item) in ITEMS.iter().enumerate() {
            if self.values[i] == self.started[i] {
                continue;
            }
            kept.retain(|(k, _)| k != item.var);
            kept.push((item.var.to_owned(), self.values[i].clone()));
        }
        let mut text = String::from("# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).\r\n");
        for (k, v) in &kept {
            text.push_str(&format!("{k}={v}\r\n"));
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                tracing::info!(path = %path.display(), "settings menu: saved");
                self.started = self.values.clone();
                self.note = if std::env::var_os("PORTSIDE_MENU_FILE").is_some() {
                    "SAVED. APPLIES AT THE NEXT START"
                } else {
                    // Started some other way (a script, another launcher): the file `portside play`
                    // reads at every start, which this start did not.
                    "SAVED. APPLIES WHEN THE LAUNCHER STARTS THE GAME"
                }
                .to_owned();
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: not saved");
                self.note = "COULD NOT SAVE THE SETTINGS FILE".to_owned();
                false
            }
        }
    }

    /// Starts the launcher again in a new console, a few seconds on, and ends this run.
    /// `preload`: the launcher makes every shader first (`PORTSIDE_PRELOAD=1`, for that start alone).
    fn restart(&mut self, preload: bool) {
        let Some(play) = std::env::var_os("PORTSIDE_MENU_PLAY") else {
            self.note = "SAVED. START THE LAUNCHER AGAIN YOURSELF".to_owned();
            return;
        };
        let play = play.to_string_lossy().replace('\'', "''");
        let args = get("PORTSIDE_MENU_ARGS");
        // The preload is asked by PORTSIDE_PRELOAD=1, which both launchers read (portside-runtime.exe's is
        // `--preload`, the script's `-Preload`: the script's flag given to portside-runtime.exe was refused,
        // and the window closed before it could be read, 2026-11-27). A launcher that fails keeps
        // its window until Enter.
        let command = format!(
            "Start-Sleep 3; {}& '{play}' {args}; if ($LASTEXITCODE) {{ Read-Host 'The start failed (see above). Press Enter to close this window' }}",
            if preload { "$env:PORTSIDE_PRELOAD='1'; " } else { "" }
        );
        match new_console(&format!("powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"{}\"", command.replace('"', "\\\""))) {
            Ok(()) => {
                tracing::info!(command, preload, "settings menu: restarting");
                // Ended at once: std::process::exit runs the DLLs' unloading, which with
                // Streamline loaded did not come back (a windowless leftover process).
                // SAFETY: this process, with nothing of its own left to save.
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
                    TerminateProcess(GetCurrentProcess(), 0);
                }
                std::process::exit(0);
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: restart failed");
                self.note = "SAVED, BUT THE RESTART FAILED".to_owned();
            }
        }
    }

    /// The warm-up start ([`warmup_seconds`]): once the game has drawn whole
    /// scenes for that long, this exe is marked as warmed up
    /// (`PORTSIDE_WARMUP_MARK`) and the game starts again. The time counts
    /// from the first frame of [`SCENE_DRAWS`] draws or more, not from the
    /// start: a player who waited on the title screen ("press A", about ten
    /// draws a frame) was restarted after 20 seconds and still had the 14 fps
    /// first run after it (2026-11-27).
    fn warmup(&mut self) {
        static BEGAN: OnceLock<std::time::Instant> = OnceLock::new();
        static DONE: AtomicBool = AtomicBool::new(false);
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(seconds) = warmup_seconds() else { return };
        if DONE.load(Ordering::Relaxed) {
            return;
        }
        let ever = crate::list::draws_ever();
        let this_frame = ever.saturating_sub(LAST.swap(ever, Ordering::Relaxed));
        if BEGAN.get().is_none() && this_frame < SCENE_DRAWS {
            return;
        }
        if BEGAN.get_or_init(std::time::Instant::now).elapsed() < Duration::from_secs(seconds) {
            return;
        }
        DONE.store(true, Ordering::Relaxed);
        let mark = std::path::PathBuf::from(get("PORTSIDE_WARMUP_MARK"));
        let marked = mark.as_os_str().is_empty() || mark_written(&mark);
        if marked {
            tracing::info!(seconds, mark = %mark.display(), "first start of this portside-runtime.exe: warmed up; the game starts again");
            self.restart(false);
        } else {
            // The launcher arms a warm-up whenever no mark exists: one the
            // host could not write would have the game come back here for
            // ever, so this start goes on at its slow pace instead.
            tracing::warn!(mark = %mark.display(), "first start: the warmed mark could not be written; the game goes on, no restart");
            self.note = "WARMED UP, BUT THE MARK WOULD NOT WRITE: THIS RUN GOES ON".to_owned();
        }
    }

    /// Reads which saves `Saves` holds, keeping the one picked if it is still there.
    fn read_imports(&mut self) {
        let picked = self.imports.get(self.import_at).cloned();
        self.imports = crate::save_share::share().map(|s| crate::save_share::exports(&s)).unwrap_or_default();
        self.import_at = picked.and_then(|p| self.imports.iter().position(|n| *n == p)).unwrap_or(0);
    }

    /// Writes the game's save into a new zip in `Saves`.
    fn export_save(&mut self) {
        let (Some(data), Some(share)) = (crate::save_share::data(), crate::save_share::share()) else {
            self.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
            return;
        };
        let name = format!("save {}", crate::save_share::stamp());
        match crate::save_share::export(&data, &share, &name) {
            Ok(to) => {
                tracing::info!(to = %to.display(), "settings menu: save exported");
                self.note = format!("EXPORTED TO SAVES: {}.ZIP", shown_name(&name));
                self.read_imports();
            }
            Err(e) => {
                tracing::warn!(error = %e, share = %share.display(), "settings menu: save not exported");
                self.note = if e.kind() == std::io::ErrorKind::NotFound {
                    "NOTHING TO EXPORT: THE GAME HAS NOT SAVED YET"
                } else {
                    "EXPORT FAILED: THE GAME FOLDER CANNOT BE WRITTEN"
                }
                .to_owned();
            }
        }
    }

    /// Stages the save picked to be put in place at the next start, and starts the game again.
    fn import_save(&mut self) {
        let (Some(data), Some(share)) = (crate::save_share::data(), crate::save_share::share()) else {
            self.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
            return;
        };
        let Some(name) = self.imports.get(self.import_at).cloned() else {
            self.note = "NO SAVE TO IMPORT: PUT ONE IN SAVES FIRST".to_owned();
            return;
        };
        if let Err(e) = crate::save_share::stage(&data, &share, &name) {
            tracing::warn!(error = %e, name, "settings menu: save import not staged");
            self.note = if e.kind() == std::io::ErrorKind::NotFound {
                "IMPORT FAILED: NO SAVE IN THAT ZIP"
            } else {
                "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE"
            }
            .to_owned();
            return;
        }
        tracing::info!(name, "settings menu: save import staged; put in place at the next start");
        if std::env::var_os("PORTSIDE_MENU_PLAY").is_some() {
            self.restart(false);
        } else {
            self.note = "IMPORTED: CLOSE THE GAME AND START IT AGAIN".to_owned();
        }
    }

    /// Removes the settings file: the launcher's own settings at the next start.
    fn reset(&mut self) {
        if let Some(path) = settings_file() {
            let _ = std::fs::remove_file(path);
        }
        self.note = "RESET. PLAY DEFAULTS AT THE NEXT START".to_owned();
    }

    /// Changes a setting and saves it at once: many players changed settings and closed the
    /// menu without the save lines, and lost them. The save lines stay (and restart, preload).
    fn change_and_save(&mut self, i: usize, step: isize) {
        let before = shown_value(&ITEMS[i], &self.values[i]);
        self.change(i, step);
        // The new value slides in from the side it was changed to.
        self.look.moved(ITEMS[i].label, before, step);
        if self.save() && live(&ITEMS[i]) {
            self.note = "SAVED. ON NOW".to_owned();
        }
    }

    /// A frame was presented: the keys pressed since the last one, and the mouse; then whoever
    /// asked is told whether the menu is open (the title's window lets the mouse go while it is).
    pub(super) fn frame(&mut self) {
        self.keyed();
        self.pointed();
        crate::pointer::shown(Self::open());
    }

    /// The mouse since the last frame (while the menu is open): over a line it picks it (the
    /// highlight glides there), a click on a setting's value changes it the way of its half (‹ or
    /// ›), on a switch turns it, on an action, a key binding or a save runs it as Enter would;
    /// the wheel scrolls the list; the right button is Esc. Off the panel the mouse does nothing.
    /// What it does goes through the keys' own handling (`MOUSE_KEY`), so it does just what the
    /// keys do. A key binding waiting for its key takes the mouse's buttons as keys instead.
    fn pointed(&mut self) {
        let events = crate::pointer::take();
        if events.is_empty() {
            return;
        }
        let waiting = self.binds.as_ref().is_some_and(|b| b.waiting.is_some());
        if !Self::open() || waiting {
            if mouse_log() {
                for event in &events {
                    tracing::info!(press = ?event.press, x = event.x, y = event.y, open = Self::open(), waiting, "settings menu: the mouse (not taken)");
                }
            }
            return;
        }
        let press = |vk: u16| keys().lock().unwrap_or_else(|e| e.into_inner()).push(vk | MOUSE_KEY);
        for event in events {
            let hit = self.look.hit(event.x, event.y);
            let did = match event.press {
                Press::Wheel(delta) => {
                    let view = self.view();
                    if self.look.wheel(delta, &view) {
                        self.changed = true;
                        "scrolled"
                    } else {
                        "scrolled no further"
                    }
                }
                Press::Right => {
                    press(VK_ESCAPE);
                    "Esc"
                }
                Press::Move => match hit.line() {
                    Some(line) if self.look.hovered(line) => {
                        if self.point(line) { "picked the line" } else { "over a heading" }
                    }
                    Some(_) => "the same line",
                    None => {
                        self.look.off_lines();
                        "off the lines"
                    }
                },
                Press::Left => match hit {
                    Hit::Value(line, step) => {
                        if self.point(line) {
                            press(if step < 0 { VK_LEFT } else { VK_RIGHT });
                            if step < 0 { "Left" } else { "Right" }
                        } else {
                            "nothing"
                        }
                    }
                    Hit::Switch(line) => {
                        if self.point(line) {
                            press(VK_RIGHT);
                            "Right (the switch)"
                        } else {
                            "nothing"
                        }
                    }
                    Hit::Line(line) => {
                        let runs = matches!(self.view().lines.get(line), Some(Line::Action { .. } | Line::Keys { .. } | Line::Save { .. }));
                        match (self.point(line), runs) {
                            (true, true) => {
                                press(VK_RETURN);
                                "picked the line, Enter"
                            }
                            (true, false) => "picked the line",
                            _ => "nothing",
                        }
                    }
                    Hit::Panel | Hit::Away => "nothing",
                },
            };
            if mouse_log() {
                tracing::info!(press = ?event.press, x = event.x, y = event.y, hit = ?hit, did, "settings menu: the mouse");
            }
        }
    }

    /// Picks what line `line` of the view shows, as Up/Down would have: whether it is one to pick.
    fn point(&mut self, line: usize) -> bool {
        let Some(&Some(target)) = self.view().targets.get(line) else { return false };
        let before = (self.at, self.import_at, self.binds.as_ref().map(|b| b.at));
        if self.picking {
            self.import_at = target;
        } else if let Some(b) = self.binds.as_mut() {
            b.at = target;
        } else {
            self.at = target;
        }
        if before != (self.at, self.import_at, self.binds.as_ref().map(|b| b.at)) {
            // As a key moving off it would: a second Enter asked for is not given.
            if [CONFIRM_PRELOAD, CONFIRM_IMPORT, CONFIRM_BINDS_RESET].contains(&self.note.as_str()) {
                self.note.clear();
            }
            self.changed = true;
        }
        true
    }

    /// The keys pressed since the last frame.
    fn keyed(&mut self) {
        self.warmup();
        let pressed = std::mem::take(&mut *keys().lock().unwrap_or_else(|e| e.into_inner()));
        if pressed.is_empty() {
            self.hear_binding();
            return;
        }
        // A key of the keyboard moves the list to the line picked again (the wheel's scroll ends).
        if pressed.iter().any(|vk| vk & MOUSE_KEY == 0) {
            self.look.follow();
        }
        let mut started_listen = false;
        for vk in pressed.into_iter().map(|vk| vk & !MOUSE_KEY) {
            let open = Self::open();
            // Esc in the key bindings: a wait for a key ends, else back to the settings.
            if open && vk == VK_ESCAPE && let Some(b) = self.binds.as_mut() {
                if b.waiting.take().is_none() {
                    self.binds = None;
                }
                self.note.clear();
                self.changed = true;
                continue;
            }
            // Esc in the list of saves goes back to the settings.
            if open && self.picking && vk == VK_ESCAPE {
                self.picking = false;
                self.note.clear();
                self.changed = true;
                continue;
            }
            // The settings are in the launcher (Portside); F1 opens nothing
            // unless `PORTSIDE_F1_MENU=1`.
            if vk == VK_F1 && !open && !f1_menu_on() {
                continue;
            }
            if vk == VK_F1 || (open && vk == VK_ESCAPE) {
                crate::SETTINGS_MENU_OPEN.store(!open && vk == VK_F1, Ordering::Relaxed);
                self.note.clear();
                self.picking = false;
                self.binds = None;
                if !open {
                    self.read_imports();
                }
                self.changed = true;
                continue;
            }
            if !open {
                continue;
            }
            // Only an Enter right after the first one starts a preload, import, or bindings reset.
            let confirmed = self.note == CONFIRM_PRELOAD
                || self.note == CONFIRM_IMPORT
                || self.note == CONFIRM_BINDS_RESET;
            if confirmed {
                self.note.clear();
            }
            if self.picking {
                let (n, back) = (self.imports.len() + 1, self.import_at >= self.imports.len());
                match vk {
                    VK_UP => self.import_at = (self.import_at + n - 1) % n,
                    VK_DOWN => self.import_at = (self.import_at + 1) % n,
                    VK_RETURN if back => self.picking = false,
                    VK_RETURN if !confirmed => self.note = CONFIRM_IMPORT.to_owned(),
                    VK_RETURN => self.import_save(),
                    _ => {}
                }
                self.changed = true;
                continue;
            }
            if self.binds.is_some() {
                let is_waiting = self.binds.as_ref().is_some_and(|b| b.waiting.is_some());
                if is_waiting {
                    // Capture fast taps of watched keys (arrows, Enter, Backspace, Delete)
                    // directly without missing presses shorter than a frame, while ignoring
                    // the key press that just opened listening on this frame.
                    if !started_listen && vk > 0 && vk < 255 {
                        if let Some(b) = self.binds.as_mut() {
                            b.waiting = None;
                        }
                        self.apply_heard(vk as u8);
                    }
                    self.changed = true;
                    continue;
                }
                let n = binds::ROWS.len() + 2;
                let reset_row = binds::ROWS.len();
                let back_row = binds::ROWS.len() + 1;
                let at = self.binds.as_ref().map_or(0, |b| b.at);
                let sensitivity = binds::ROWS.get(at).is_some_and(|(name, _)| *name == binds::SENSITIVITY);
                match vk {
                    VK_UP => {
                        if let Some(b) = self.binds.as_mut() {
                            b.at = (b.at + n - 1) % n;
                        }
                    }
                    VK_DOWN => {
                        if let Some(b) = self.binds.as_mut() {
                            b.at = (b.at + 1) % n;
                        }
                    }
                    VK_RETURN if at == back_row => {
                        self.binds = None;
                        self.note.clear();
                    }
                    VK_RETURN if at == reset_row && !confirmed => {
                        self.note = CONFIRM_BINDS_RESET.to_owned();
                    }
                    VK_RETURN if at == reset_row => {
                        let ok = self.binds.as_mut().is_some_and(binds::Binds::reset_defaults);
                        self.note = if ok {
                            "KEY BINDINGS RESET TO GTA PC DEFAULTS".to_owned()
                        } else {
                            "COULD NOT SAVE BINDINGS.INI".to_owned()
                        };
                    }
                    VK_LEFT | VK_RIGHT if sensitivity => {
                        let step = if vk == VK_LEFT { -1 } else { 1 };
                        self.note = match self.binds.as_mut().and_then(|b| b.sensitivity(step)) {
                            Some(v) => format!("MOUSE SENSITIVITY: {v}"),
                            None => "COULD NOT SAVE BINDINGS.INI".to_owned(),
                        };
                    }
                    VK_BACK | VK_DELETE if sensitivity => {
                        self.note = match self.binds.as_mut().and_then(binds::Binds::reset_sensitivity) {
                            Some(v) => format!("MOUSE SENSITIVITY: {v} (DEFAULT)"),
                            None => "COULD NOT SAVE BINDINGS.INI".to_owned(),
                        };
                    }
                    VK_RETURN if at < binds::ROWS.len() && !sensitivity => {
                        let label = binds::ROWS[at].1;
                        if let Some(b) = self.binds.as_mut() {
                            b.listen(binds::ListenMode::Replace, vk);
                        }
                        started_listen = true;
                        self.note = format!("PRESS A KEY OR MOUSE BUTTON: {label}")
                            .chars()
                            .take(COLUMNS as usize)
                            .collect();
                    }
                    VK_RIGHT if at < binds::ROWS.len() && !sensitivity => {
                        let label = binds::ROWS[at].1;
                        if let Some(b) = self.binds.as_mut() {
                            b.listen(binds::ListenMode::Add, vk);
                        }
                        started_listen = true;
                        self.note = format!("PRESS ALT KEY / MOUSE BUTTON: {label}")
                            .chars()
                            .take(COLUMNS as usize)
                            .collect();
                    }
                    VK_LEFT | VK_BACK | VK_DELETE if at < binds::ROWS.len() && !sensitivity => {
                        let (name, label) = binds::ROWS[at];
                        self.note = match self.binds.as_mut().and_then(|b| b.pop_or_default(name)) {
                            Some((true, v)) => format!("{label}: DEFAULT ({})", shown_binding(&v)),
                            Some((false, v)) => format!("{label}: {}", shown_binding(&v)),
                            None => "COULD NOT SAVE BINDINGS.INI".to_owned(),
                        }
                        .chars()
                        .take(COLUMNS as usize)
                        .collect();
                    }
                    _ => {}
                }
                self.changed = true;
                continue;
            }
            match vk {
                VK_UP => self.at = self.step(-1),
                VK_DOWN => self.at = self.step(1),
                VK_LEFT if self.at < ITEMS.len() => self.change_and_save(self.at, -1),
                VK_RIGHT if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
                VK_RETURN if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
                VK_RETURN => match self.at - ITEMS.len() {
                    0 => {
                        if self.save() {
                            self.restart(false);
                        }
                    }
                    1 => {
                        self.save();
                    }
                    PRELOAD if !confirmed => self.note = CONFIRM_PRELOAD.to_owned(),
                    PRELOAD => {
                        if self.save() {
                            self.restart(true);
                        }
                    }
                    3 => self.reset(),
                    EXPORT => self.export_save(),
                    IMPORT => {
                        self.read_imports();
                        self.import_at = 0;
                        self.picking = true;
                    }
                    BINDS => match binds::Binds::open() {
                        Some(b) => {
                            self.binds = Some(b);
                            if self.value("PORTSIDE_MNK") != "1"
                                && std::env::var_os("PORTSIDE_MNK_BINDINGS").is_none_or(|v| v.is_empty())
                            {
                                BINDS_MNK_HINT.clone_into(&mut self.note);
                            } else {
                                self.note.clear();
                            }
                        }
                        None => BINDS_OFF.clone_into(&mut self.note),
                    },
                    _ => crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed),
                },
                _ => {}
            }
            self.changed = true;
        }
        if !started_listen {
            self.hear_binding();
        }
    }

    /// Whether [`Menu::draw`] will record a copy onto the backbuffer (the menu or the pill, or
    /// one of them still fading out).
    pub(super) fn will_draw(&self) -> bool {
        let (open, rate) = (Self::open(), fps_rate().is_some());
        !self.failed && (open || rate || self.look.busy(open, rate))
    }

    /// Records the copy of the box onto `back` (in the copy-destination state).
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        if self.failed {
            return;
        }
        // Closed: the frame rate in a corner, if it is wanted and there is a rate.
        let open = Self::open();
        let rate = if open { None } else { fps_rate() };
        if !open && rate.is_none() && !self.look.busy(open, false) {
            return;
        }
        // Our own copies are not part of a recorded frame (the recorder is in diagnostics builds).
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        // The panel and pill of `look.rs`; else, for the rest of the run, the dot letters below.
        if !self.look.broken() {
            let mut look = std::mem::take(&mut self.look);
            let view = || self.view();
            let frame = look::Frame { open, rate, changed: self.changed, view: &view };
            let drawn = look.draw(host, list, back, (width, height), frame);
            self.look = look;
            match drawn {
                Ok(()) => {
                    if open {
                        self.changed = false;
                    }
                    return;
                }
                Err(why) => {
                    tracing::warn!(why, format = format.0, width, height, "settings menu: its look cannot be drawn here; dot letters instead");
                    self.changed = true;
                }
            }
        }
        // Closed: the frame-rate line in the top left corner.
        let line = if open { None } else { fps_line() };
        if !open && line.is_none() {
            return;
        }
        let scale = (height / 540).max(1);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        if self.painted != line {
            self.painted = line.clone();
            self.changed = true;
        }
        let lines = if self.changed { Some(line.as_ref().map_or_else(|| self.lines(), |l| vec![l.clone()])) } else { None };
        let Some(buffers) = &mut self.buffers else { return };
        if let Some(lines) = lines {
            self.changed = false;
            buffers.write(&lines);
        }
        // The whole box in the middle, or of it the first line's part in the corner.
        let (w, h) = match &line {
            Some(l) => ((l.len() as u32 * CELL.0 + 2 * RIM) * scale, (CELL.1 + 2 * RIM) * scale),
            None => size(scale),
        };
        let (w, h) = (w.min(width), h.min(height));
        let (x, y) = if line.is_some() { (0, 0) } else { ((width - w) / 2, (height - h) / 2) };
        let list = &list.list;
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                if std::mem::replace(&mut buffers.used, true) {
                    list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: size(scale).0, Height: size(scale).1, Depth: 1, RowPitch: buffers.pitch },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 };
            list.CopyTextureRegion(&to, x, y, 0, &from, Some(&part));
        }
    }
}

/// The mouse and keyboard bindings (`bindings.ini`, F1's MOUSE AND KEYBOARD) as KEY BINDINGS
/// edits them: primary/secondary keys, row/full reset, sensitivity, and conflict warnings, saved live.
mod binds {
    use std::path::PathBuf;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

    pub(super) const DEFAULT_INI: &str = include_str!("../../../../bindings.ini");
    pub(super) const SENSITIVITY: &str = "Sensitivity";
    const DEFAULT_SENSITIVITY: &str = "0.135";

    /// The name in `bindings.ini` and the clear GTA PC action label shown in the F1 menu.
    pub(super) const ROWS: [(&str, &str); 21] = [
        ("MoveUp", "MOVE FORWARD"),
        ("MoveDown", "MOVE BACK"),
        ("MoveLeft", "MOVE LEFT"),
        ("MoveRight", "MOVE RIGHT"),
        ("RT", "SHOOT / ACCELERATE (RT)"),
        ("LT", "AIM / BRAKE (LT)"),
        ("A", "SPRINT / CONFIRM (A)"),
        ("B", "RELOAD / CANCEL (B)"),
        ("X", "JUMP / CLIMB (X)"),
        ("Y", "ENTER VEHICLE (Y)"),
        ("LB", "WEAPON WHEEL (LB)"),
        ("RB", "COVER / HANDBRAKE (RB)"),
        ("LS", "CROUCH / HORN (LS)"),
        ("RS", "LOOK BEHIND / ZOOM (RS)"),
        ("Menu", "PAUSE MENU (MENU)"),
        ("View", "CHANGE CAMERA (VIEW)"),
        ("DpadUp", "PHONE / UP (D-UP)"),
        ("DpadDown", "CHAR WHEEL / DOWN (D-DN)"),
        ("DpadLeft", "SPECIAL / LEFT (D-LT)"),
        ("DpadRight", "INTERACT / RIGHT (D-RT)"),
        (SENSITIVITY, "MOUSE SENSITIVITY"),
    ];

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum ListenMode {
        /// Replace the row's binding with the pressed key.
        Replace,
        /// Append the pressed key as a secondary binding on the row.
        Add,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) enum AddOutcome {
        Added(String),
        AlreadyPresent,
        Full,
        SaveFailed,
    }

    /// Resolves `bindings.ini`: `PORTSIDE_MNK_BINDINGS` if set, else `PORTSIDE_HOME/bindings.ini`,
    /// else `%LOCALAPPDATA%\portside\bindings.ini`.
    pub(super) fn bindings_file() -> Option<PathBuf> {
        let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        set("PORTSIDE_MNK_BINDINGS")
            .or_else(|| set("PORTSIDE_HOME").map(|home| home.join("bindings.ini")))
            .or_else(|| set("LOCALAPPDATA").map(|base| base.join("portside").join("bindings.ini")))
    }

    pub(super) struct Binds {
        file: PathBuf,
        text: String,
        pub(super) at: usize,
        /// Waiting for a key: what was held when the wait began (it must be let go first).
        pub(super) waiting: Option<[bool; 256]>,
        pub(super) mode: ListenMode,
    }

    impl Binds {
        /// Opens the active `bindings.ini` (auto-creating it with shipped GTA PC defaults if
        /// it does not exist yet so KEY BINDINGS is always editable in-game).
        pub(super) fn open() -> Option<Binds> {
            Self::open_from(bindings_file()?)
        }

        pub(super) fn open_from(file: PathBuf) -> Option<Binds> {
            let text = match std::fs::read_to_string(&file) {
                Ok(t) => t,
                Err(_) => {
                    if let Some(dir) = file.parent()
                        && !dir.as_os_str().is_empty()
                    {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    let _ = std::fs::write(&file, DEFAULT_INI);
                    std::fs::read_to_string(&file).unwrap_or_else(|_| DEFAULT_INI.to_owned())
                }
            };
            Some(Binds { file, text, at: 0, waiting: None, mode: ListenMode::Replace })
        }

        #[cfg(test)]
        pub(super) fn of(text: &str) -> Binds {
            Binds { file: PathBuf::new(), text: text.to_owned(), at: 0, waiting: None, mode: ListenMode::Replace }
        }

        fn raw_value(&self, name: &str) -> String {
            self.text.lines().find_map(|l| setting(l, name)).map(|v| v.trim().to_owned()).unwrap_or_default()
        }

        /// What the file sets `name` to, upper case ("" if nothing).
        pub(super) fn value(&self, name: &str) -> String {
            self.raw_value(name).to_ascii_uppercase()
        }

        /// `name` set to `value` (its first line replaced, others of it dropped), written.
        pub(super) fn set(&mut self, name: &str, value: &str) -> bool {
            if let Some(dir) = self.file.parent()
                && !dir.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(dir);
            }
            self.text = with(&self.text, name, value);
            let written = std::fs::write(&self.file, &self.text).is_ok();
            if written {
                crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
            }
            written
        }

        /// Appends `key` as an alternate binding on `name` (up to 3 keys per action).
        pub(super) fn add(&mut self, name: &str, key: &str) -> AddOutcome {
            let raw = self.raw_value(name);
            let mut keys: Vec<String> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if keys.iter().any(|k| k.eq_ignore_ascii_case(key)) {
                return AddOutcome::AlreadyPresent;
            }
            if keys.len() >= 3 {
                return AddOutcome::Full;
            }
            keys.push(key.to_owned());
            let joined = keys.join(", ");
            if self.set(name, &joined) {
                AddOutcome::Added(joined)
            } else {
                AddOutcome::SaveFailed
            }
        }

        /// Removes the last alternate key if multiple keys are bound; otherwise restores
        /// the row to its shipped GTA PC default. Returns `Some((restored_default, new_value))`.
        pub(super) fn pop_or_default(&mut self, name: &str) -> Option<(bool, String)> {
            let raw = self.raw_value(name);
            let mut keys: Vec<String> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if keys.len() > 1 {
                keys.pop();
                let joined = keys.join(", ");
                return self.set(name, &joined).then_some((false, joined));
            }
            let def = default_value(name)?;
            self.set(name, &def).then_some((true, def))
        }

        /// Restores the entire `bindings.ini` to the shipped GTA PC defaults and reloads live.
        pub(super) fn reset_defaults(&mut self) -> bool {
            if let Some(dir) = self.file.parent()
                && !dir.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(dir);
            }
            self.text = DEFAULT_INI.to_owned();
            let written = std::fs::write(&self.file, &self.text).is_ok();
            if written {
                crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
            }
            written
        }

        /// Returns the label of another action that already binds `key`, if any.
        pub(super) fn conflict(&self, name: &str, key: &str) -> Option<&'static str> {
            let target = canonical_key(key);
            for &(other_name, other_label) in &ROWS {
                if other_name.eq_ignore_ascii_case(name) || other_name == SENSITIVITY {
                    continue;
                }
                let raw = self.raw_value(other_name);
                if raw.split(',').any(|tok| canonical_key(tok) == target) {
                    return Some(other_label);
                }
            }
            None
        }

        /// The sensitivity a step up or down (0.015 each), written; the new value.
        pub(super) fn sensitivity(&mut self, step: isize) -> Option<String> {
            let now = self.value(SENSITIVITY).parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.135);
            let next = format!("{:.3}", (now + 0.015 * step as f32).clamp(0.015, 1.5));
            self.set(SENSITIVITY, &next).then_some(next)
        }

        /// Resets mouse sensitivity to the shipped default (`0.135`).
        pub(super) fn reset_sensitivity(&mut self) -> Option<String> {
            self.set(SENSITIVITY, DEFAULT_SENSITIVITY)
                .then(|| DEFAULT_SENSITIVITY.to_owned())
        }

        pub(super) fn listen(&mut self, mode: ListenMode, trigger_vk: u16) {
            let mut snap = held();
            if usize::from(trigger_vk) < snap.len() {
                snap[usize::from(trigger_vk)] = true;
            }
            self.mode = mode;
            self.waiting = Some(snap);
        }

        /// While waiting: a key or mouse button pressed since (not Esc, which cancels, nor F1).
        pub(super) fn heard(&mut self) -> Option<u8> {
            let was = self.waiting.as_mut()?;
            let now = held();
            let key = (1..255).find(|&vk| now[vk] && !was[vk] && !matches!(vk, 0x1B | 0x70)).map(|vk| vk as u8);
            *was = now;
            if key.is_some() {
                self.waiting = None;
            }
            key
        }
    }

    fn default_value(name: &str) -> Option<String> {
        DEFAULT_INI
            .lines()
            .find_map(|l| setting(l, name))
            .map(|v| v.trim().to_owned())
    }

    fn canonical_key(tok: &str) -> String {
        let u = tok.trim().to_ascii_uppercase();
        match u.as_str() {
            "LSHIFT" | "RSHIFT" | "LEFTSHIFT" | "RIGHTSHIFT" => "SHIFT".to_owned(),
            "LCTRL" | "RCTRL" | "LEFTCTRL" | "RIGHTCTRL" | "CONTROL" | "LCONTROL" | "RCONTROL" => "CTRL".to_owned(),
            "LALT" | "RALT" | "LEFTALT" | "RIGHTALT" => "ALT".to_owned(),
            "ESCAPE" => "ESC".to_owned(),
            "RETURN" => "ENTER".to_owned(),
            "DEL" => "DELETE".to_owned(),
            "INS" => "INSERT".to_owned(),
            "PGUP" => "PAGEUP".to_owned(),
            "PGDN" => "PAGEDOWN".to_owned(),
            "BACK" | "BKSP" => "BACKSPACE".to_owned(),
            "CAPS" => "CAPSLOCK".to_owned(),
            _ => u,
        }
    }

    fn held() -> [bool; 256] {
        let mut down = [false; 256];
        for (vk, d) in down.iter_mut().enumerate().skip(1).take(254) {
            // SAFETY: a plain query.
            *d = unsafe { GetAsyncKeyState(vk as i32) } < 0;
        }
        down
    }

    /// The value of a `name = value` line (case aside), comments cut.
    fn setting<'a>(line: &'a str, name: &str) -> Option<&'a str> {
        let (k, v) = line.split('#').next()?.split_once('=')?;
        k.trim().eq_ignore_ascii_case(name).then_some(v)
    }

    fn with(text: &str, name: &str, value: &str) -> String {
        let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let mut out: Vec<String> = Vec::new();
        let mut done = false;
        for line in text.lines() {
            if setting(line, name).is_some() {
                if !done {
                    out.push(format!("{name} = {value}"));
                    done = true;
                }
                continue;
            }
            out.push(line.to_owned());
        }
        if !done {
            out.push(format!("{name} = {value}"));
        }
        out.join(end) + end
    }

    /// A key as the bindings file names it (matches `portside_core::mnk_bindings::parse_vk`).
    pub(super) fn name(vk: u8) -> String {
        match vk {
            b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
            1 => "Mouse1".into(),
            2 => "Mouse2".into(),
            4 => "Mouse3".into(),
            5 => "Mouse4".into(),
            6 => "Mouse5".into(),
            8 => "Backspace".into(),
            9 => "Tab".into(),
            13 => "Enter".into(),
            16 => "Shift".into(),
            17 => "Ctrl".into(),
            18 => "Alt".into(),
            19 => "Pause".into(),
            20 => "CapsLock".into(),
            27 => "Esc".into(),
            32 => "Space".into(),
            33 => "PageUp".into(),
            34 => "PageDown".into(),
            35 => "End".into(),
            36 => "Home".into(),
            37 => "Left".into(),
            38 => "Up".into(),
            39 => "Right".into(),
            40 => "Down".into(),
            44 => "PrintScreen".into(),
            45 => "Insert".into(),
            46 => "Delete".into(),
            0x60..=0x69 => format!("Numpad{}", vk - 0x60),
            0x6A => "NumpadMul".into(),
            0x6B => "NumpadAdd".into(),
            0x6D => "NumpadSub".into(),
            0x6E => "NumpadDot".into(),
            0x6F => "NumpadDiv".into(),
            0x70..=0x7B => format!("F{}", vk - 0x6F),
            0x90 => "NumLock".into(),
            0x91 => "ScrollLock".into(),
            0xA0 => "LShift".into(),
            0xA1 => "RShift".into(),
            0xA2 => "LCtrl".into(),
            0xA3 => "RCtrl".into(),
            0xA4 => "LAlt".into(),
            0xA5 => "RAlt".into(),
            0xBA => "Semicolon".into(),
            0xBB => "Plus".into(),
            0xBC => "Comma".into(),
            0xBD => "Minus".into(),
            0xBE => "Period".into(),
            0xBF => "Slash".into(),
            0xC0 => "Tilde".into(),
            0xDB => "LBracket".into(),
            0xDC => "Backslash".into(),
            0xDD => "RBracket".into(),
            0xDE => "Quote".into(),
            _ => format!("0x{vk:02X}"),
        }
    }

    #[cfg(test)]
    pub(super) fn edited(text: &str, name: &str, value: &str) -> String {
        with(text, name, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mark that lands ends the warm-up; one that cannot (here, beside a
    /// file of the same name) does not: the launcher arms a new warm-up
    /// whenever no mark exists, and a restart without one would come back
    /// here for ever.
    #[test]
    fn a_mark_that_cannot_be_written_does_not_end_the_warm_up() {
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("a file");
        std::fs::write(&blocked, b"not a folder").unwrap();
        assert!(mark_written(&dir.path().join("warmed").join("mark")));
        assert!(!mark_written(&blocked.join("mark")));
    }

    #[test]
    fn a_change_is_saved_at_once_however_the_game_was_started() {
        let home = std::env::temp_dir().join(format!("portside-menu-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        // SAFETY: no other test in this crate reads these two.
        unsafe {
            std::env::remove_var("PORTSIDE_MENU_FILE");
            std::env::set_var("PORTSIDE_HOME", &home);
        }
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None };
        menu.started = menu.values.clone();
        let dlss = ITEMS.iter().position(|i| i.var == "PORTSIDE_MENU_DLSS").expect("in the menu");
        menu.change_and_save(dlss, 1);
        let text = std::fs::read_to_string(home.join("portside-settings.txt")).expect("saved without a save line");
        assert!(text.contains("PORTSIDE_MENU_DLSS=quality"), "{text}");
        assert_eq!(menu.note, "SAVED. APPLIES WHEN THE LAUNCHER STARTS THE GAME");
        // Every note fits the box and has its letters.
        for note in [menu.note.as_str(), "SAVED. ON NOW", "SAVED. APPLIES AT THE NEXT START", "NO FOLDER FOR THE SETTINGS FILE"] {
            assert!(note.len() <= COLUMNS as usize, "{note}");
            assert!(note.bytes().all(|c| glyph(c) != glyph(b'#')), "{note}");
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn every_line_fits_and_every_character_has_a_picture() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None };
        menu.started = menu.values.clone();
        for at in 0..ITEMS.len() + ACTIONS.len() {
            menu.at = at;
            for line in menu.lines() {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                for c in line.bytes() {
                    assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                }
            }
        }
    }

    #[test]
    fn the_link_is_always_right_under_the_note() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None };
        menu.started = menu.values.clone();
        for note in ["", "SAVED"] {
            menu.note = note.to_owned();
            for at in 0..ITEMS.len() + ACTIONS.len() {
                menu.at = at;
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                let n = lines.len();
                assert!(lines[n - 2].starts_with("* = CHANGED") || lines[n - 2] == note, "{}", lines[n - 2]);
                assert_eq!(lines[n - 1], REPO);
                // What a preload costs, and what MFG Unlocker is, is said while it is picked, and only then.
                let about = &lines[n - 5..n - 2];
                if at == ITEMS.len() + PRELOAD {
                    assert_eq!(about, ABOUT_PRELOAD);
                } else if at == ITEMS.len() + EXPORT {
                    assert_eq!(about, ABOUT_EXPORT);
                } else if at == ITEMS.len() + IMPORT {
                    assert_eq!(about, ABOUT_IMPORT);
                } else if at < ITEMS.len() && ITEMS[at].var == MFG {
                    assert_eq!(about, ABOUT_MFG);
                } else if at < ITEMS.len() && ITEMS[at].var == S_RES {
                    assert_eq!(about, ABOUT_S_RES);
                } else if at < ITEMS.len() && ITEMS[at].var == GLITCH_FIX {
                    assert_eq!(about, ABOUT_GLITCH_FIX);
                } else {
                    assert!(about.iter().all(String::is_empty), "{about:?}");
                }
            }
        }
        assert_eq!(ACTIONS[PRELOAD], "PRELOAD SHADERS (RESTARTS THE GAME)");
        assert!(CONFIRM_PRELOAD.len() <= COLUMNS as usize);
        assert_eq!(ACTIONS[EXPORT], "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)");
        assert_eq!(ACTIONS[IMPORT], "IMPORT SAVE (PICK FROM SAVES)");
        let pick = [PICK_TITLE, PICK_HELP, PICK_NONE, PICK_BACK, CONFIRM_IMPORT, "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE"];
        for line in ABOUT_EXPORT.iter().chain(&ABOUT_IMPORT).chain(&ABOUT_PICK).chain(&ABOUT_GLITCH_FIX).chain(&pick) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        assert!(ABOUT_MFG.iter().all(|l| l.len() <= COLUMNS as usize));
        for line in ABOUT_NO_DLSS {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        // DLSS picked on where NVIDIA's files are missing (no PORTSIDE_STREAMLINE_DIR in tests): said so.
        let dlss = ITEMS.iter().position(|i| i.var == DLSS).expect("in the menu");
        menu.at = dlss;
        menu.values[dlss] = "quality".to_owned();
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_NO_DLSS);
        menu.values[dlss] = "off".to_owned();
        let lines = menu.lines();
        assert!(lines[lines.len() - 5..lines.len() - 2].iter().all(String::is_empty));
        assert_eq!(ITEMS.iter().filter(|i| i.var == MFG).count(), 1);
        // Frame generation turned on in a run started without it (no Streamline in tests): a
        // restart is required, and the menu says so; OFF needs no word.
        for line in ABOUT_FRAMEGEN_RESTART {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        let fg = ITEMS.iter().position(|i| i.var == FRAMEGEN).expect("in the menu");
        menu.at = fg;
        menu.values[fg] = "0".to_owned();
        menu.change(fg, 1);
        assert_eq!(menu.values[fg], "2");
        assert_eq!(menu.note, "RESTART REQUIRED TO ENABLE FRAME GENERATION");
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FRAMEGEN_RESTART);
        menu.change(fg, -1);
        assert!(menu.note.is_empty());
        let lines = menu.lines();
        assert!(lines[lines.len() - 5..lines.len() - 2].iter().all(String::is_empty));
    }

    #[test]
    fn the_picture_line_is_the_consoles() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None };
        menu.started = menu.values.clone();
        let at = |var: &str| ITEMS.iter().position(|i| i.var == var).expect("in the menu");
        let (console, x, s, dlss) = (at(CONSOLE), at(X_RES), at(S_RES), at(DLSS));
        let shown = |menu: &Menu, label: &str| menu.lines().iter().any(|l| l.contains(label));
        "series-x".clone_into(&mut menu.values[console]);
        assert!(shown(&menu, "SERIES X PICTURE") && !shown(&menu, "SERIES S PICTURE"));
        // down from the console: the Series X line, never the hidden one
        menu.at = console;
        assert_eq!(menu.step(1), x);
        assert!(!menu.rows().contains(&s));
        "series-s".clone_into(&mut menu.values[console]);
        assert!(shown(&menu, "SERIES S PICTURE") && !shown(&menu, "SERIES X PICTURE"));
        assert_eq!(menu.step(1), s);
        assert_eq!(menu.step(-1), console - 1);
        // the size and DLSS's mode follow each other on Series S
        "quality".clone_into(&mut menu.values[dlss]);
        "720".clone_into(&mut menu.values[s]);
        menu.change(s, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("626", "balanced"));
        menu.change(s, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("540", "performance"));
        menu.change(dlss, -2);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "quality"));
        // DLSS off is 720, and 720 leaves it off; another size turns DLSS on at its mode
        menu.change(dlss, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(s, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("1080", "dlaa"));
        "off".clone_into(&mut menu.values[dlss]);
        "626".clone_into(&mut menu.values[s]);
        menu.change(s, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(s, 2);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("540", "performance"));
        menu.at = s;
        assert_eq!(&menu.lines()[menu.lines().len() - 5..menu.lines().len() - 2], ABOUT_S_RES);
        for line in ABOUT_S_RES {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|b| glyph(b) != glyph(b'#') || b == b'#'), "{line}");
        }
    }

    #[test]
    fn key_bindings_are_shown_and_written() {
        let text = "# keys\r\nSensitivity = 0.135\r\nRT = Mouse1\r\nY = F # car\r\nY = G\r\n";
        let edited = binds::edited(text, "Y", "E");
        assert_eq!(edited, "# keys\r\nSensitivity = 0.135\r\nRT = Mouse1\r\nY = E\r\n");
        assert!(binds::edited("A = Shift\n", "LB", "Tab").ends_with("LB = Tab\n"));
        let b = binds::Binds::of(&edited);
        assert_eq!((b.value("rt").as_str(), b.value("Y").as_str(), b.value("LB").as_str()), ("MOUSE1", "E", ""));
        assert_eq!(
            (binds::name(b'W'), binds::name(1), binds::name(0xA2), binds::name(0x14), binds::name(0x2E), binds::name(0x71), binds::name(0x60), binds::name(0xE1)),
            ("W".to_owned(), "Mouse1".to_owned(), "LCtrl".to_owned(), "CapsLock".to_owned(), "Delete".to_owned(), "F2".to_owned(), "Numpad0".to_owned(), "0xE1".to_owned())
        );
        // Every named key produced by `binds::name` uses only letters/digits present in the menu font.
        for vk in 1..255u8 {
            let n = binds::name(vk);
            assert!(n.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "vk={vk:#x} name={n}");
        }
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: Some(b) };
        menu.started = menu.values.clone();
        let mut fixed = [
            BINDS_TITLE,
            BINDS_HELP,
            BINDS_RESET,
            CONFIRM_BINDS_RESET,
            BINDS_BACK,
            BINDS_OFF,
            BINDS_SAVED_LIVE,
            BINDS_MNK_HINT,
            "COULD NOT SAVE BINDINGS.INI",
            "MOUSE SENSITIVITY: 0.150",
            "MOUSE SENSITIVITY: 0.135 (DEFAULT)",
            "KEY BINDINGS RESET TO GTA PC DEFAULTS",
            "MAX 3 KEYS PER ACTION (ENTER TO REPLACE)",
        ]
        .map(str::to_owned)
        .to_vec();
        fixed.extend(binds::ROWS.iter().map(|(_, l)| format!("PRESS A KEY OR MOUSE BUTTON: {l}")));
        fixed.extend(binds::ROWS.iter().map(|(_, l)| format!("PRESS ALT KEY / MOUSE BUTTON: {l}")));
        for at in 0..=binds::ROWS.len() + 1 {
            menu.binds.as_mut().expect("shown").at = at;
            let lines = menu.lines();
            assert_eq!(lines.len(), 3 + ROWS + 1 + 3 + 2);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_BINDS);
            assert!(lines.iter().any(|l| l.starts_with('>')));
            fixed.extend(lines);
        }
        for line in fixed.iter().map(String::as_str).chain(ABOUT_BINDS) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            for c in line.bytes() {
                assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
            }
        }
    }

    #[test]
    fn key_bindings_editor_creates_edits_adds_detects_conflicts_and_resets() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("bindings.ini");
        assert!(!path.exists());

        // Opening a missing file auto-creates it with shipped GTA PC defaults.
        let mut b = binds::Binds::open_from(path.clone()).expect("auto-creates bindings.ini");
        assert!(path.is_file());
        assert_eq!(b.value("DpadRight"), "E, RIGHT");
        assert_eq!(b.value("DpadDown"), "ALT, DOWN");
        assert_eq!(b.value("RS"), "C, MOUSE3");
        assert_eq!(b.value("Y"), "F");

        // Adding a secondary key appends cleanly and rejects duplicates.
        assert_eq!(b.add("Y", "G"), binds::AddOutcome::Added("F, G".to_owned()));
        assert_eq!(b.add("Y", "f"), binds::AddOutcome::AlreadyPresent);
        assert_eq!(b.value("Y"), "F, G");

        // Conflict detection warns when binding a key already used by another action.
        assert_eq!(b.conflict("DpadRight", "F"), Some("ENTER VEHICLE (Y)"));
        assert_eq!(b.conflict("LS", "LShift"), Some("SPRINT / CONFIRM (A)"));
        assert_eq!(b.conflict("Y", "H"), None);

        // Popping removes the secondary key first; popping a single key restores that row's default.
        assert_eq!(b.pop_or_default("Y"), Some((false, "F".to_owned())));
        assert!(b.set("DpadRight", "H"));
        assert_eq!(b.pop_or_default("DpadRight"), Some((true, "E, Right".to_owned())));

        // Sensitivity step & reset default.
        assert_eq!(b.sensitivity(1), Some("0.150".to_owned()));
        assert_eq!(b.reset_sensitivity(), Some("0.135".to_owned()));

        // Full reset restores all GTA PC defaults cleanly.
        assert!(b.set("MoveUp", "I"));
        assert!(b.reset_defaults());
        assert_eq!(b.value("MoveUp"), "W");
        assert_eq!(b.value("DpadRight"), "E, RIGHT");
    }

    #[test]
    fn values_cycle_both_ways() {
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None };
        menu.started = menu.values.clone();
        let n = ITEMS[0].values.len();
        for _ in 0..n {
            menu.change(0, 1);
        }
        assert_eq!(menu.values[0], ITEMS[0].values[0].0);
        menu.change(0, -1);
        assert_eq!(menu.values[0], ITEMS[0].values[n - 1].0);
    }

    #[test]
    fn a_shared_save_name_is_shown_in_letters_the_menu_has() {
        let names = vec!["save 2026-11-27 23-45-10.zip".to_owned(), "Jason's boat ~ 100% [\u{e9}] and a very long name that goes on and on.zip".to_owned()];
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: ITEMS.len() + IMPORT, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: names, import_at: 0, picking: true, binds: None };
        menu.started = menu.values.clone();
        let check = |menu: &Menu| {
            let lines = menu.lines();
            assert_eq!(lines.len(), LINES as usize);
            assert_eq!(lines[lines.len() - 1], REPO);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_PICK);
            for line in &lines {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "{line}");
            }
            lines
        };
        let lines = check(&menu);
        assert!(lines.iter().any(|l| l == "> SAVE 2026-11-27 23-45-10.ZIP"), "{lines:?}");
        assert!(lines.iter().any(|l| l == &format!("  {PICK_BACK}")), "{lines:?}");
        menu.import_at = 1;
        check(&menu);
        menu.import_at = 2;
        assert!(check(&menu).iter().any(|l| l == &format!("> {PICK_BACK}")));
        // Many saves: the list scrolls and the box keeps its size.
        menu.imports = (0..50).map(|i| format!("save {i}.zip")).collect();
        for at in [0, 25, 49, 50] {
            menu.import_at = at;
            let lines = check(&menu);
            let picked = if at == 50 { format!("> {PICK_BACK}") } else { format!("> SAVE {at}.ZIP") };
            assert!(lines.contains(&picked), "{at}: {lines:?}");
        }
        menu.imports.clear();
        menu.import_at = 0;
        let lines = check(&menu);
        assert!(lines.iter().any(|l| l == PICK_NONE));
        assert!(lines.iter().any(|l| l == &format!("> {PICK_BACK}")));
    }

    fn menu_at(at: usize) -> Menu {
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at, note: String::new(), changed: false, painted: None, buffers: None, look: Look::default(), failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None };
        menu.started = menu.values.clone();
        menu
    }

    /// The look's view has every line the dot letters have, once, the same one picked, with a
    /// heading over each group; the line picked is always in the part shown.
    #[test]
    fn the_view_holds_every_line_once_under_headings() {
        for (var, _) in SECTIONS {
            assert!(ITEMS.iter().any(|i| i.var == var), "a heading over {var}, which is not in the menu");
        }
        let mut menu = menu_at(0);
        for at in menu.rows() {
            menu.at = at;
            let view = menu.view();
            let shown: Vec<&Line> = view.lines.iter().filter(|l| !matches!(l, Line::Heading(_))).collect();
            assert_eq!(shown.len(), menu.rows().len());
            assert!(!matches!(view.lines[view.picked], Line::Heading(_) | Line::Info(_)));
            let window = view.window();
            assert!(window.contains(&view.picked) && window.len() == look::SLOTS, "{at}: {window:?}");
            assert_eq!(view.about, menu.about());
            assert_eq!(view.lines.iter().filter(|l| matches!(l, Line::Heading(_))).count(), SECTIONS.len() + 1);
        }
        menu.binds = Some(binds::Binds::of(binds::DEFAULT_INI));
        for at in 0..binds::ROWS.len() + 2 {
            menu.binds.as_mut().expect("shown").at = at;
            let view = menu.view();
            assert_eq!(view.lines.iter().filter(|l| !matches!(l, Line::Heading(_))).count(), binds::ROWS.len() + 2);
            assert!(!matches!(view.lines[view.picked], Line::Heading(_)) && view.window().contains(&view.picked));
        }
        menu.binds = None;
        menu.picking = true;
        menu.imports = (0..40).map(|i| format!("save {i}.zip")).collect();
        for at in [0, 20, 40] {
            menu.import_at = at;
            let view = menu.view();
            assert_eq!(view.lines.len(), 41);
            assert!(!matches!(view.lines[view.picked], Line::Heading(_)) && view.window().contains(&view.picked));
        }
    }

    /// The mouse picks what a line shows as Up/Down would (a heading: nothing), in each list;
    /// moving off a line drops a second Enter asked for, as a key would.
    #[test]
    fn the_mouse_picks_lines_as_the_keys_do() {
        let mut menu = menu_at(0);
        let view = menu.view();
        assert_eq!(view.targets.len(), view.lines.len());
        assert!(!menu.point(0), "a heading");
        assert!(menu.point(1));
        assert_eq!(menu.at, 0);
        let preload = view.targets.iter().position(|t| *t == Some(ITEMS.len() + PRELOAD)).expect("its line");
        menu.at = ITEMS.len() + PRELOAD;
        CONFIRM_PRELOAD.clone_into(&mut menu.note);
        assert!(menu.point(preload));
        assert_eq!(menu.note, CONFIRM_PRELOAD, "the same line: still asked");
        assert!(menu.point(1));
        assert!(menu.note.is_empty());
        // The key bindings: a heading first.
        menu.binds = Some(binds::Binds::of(binds::DEFAULT_INI));
        assert!(!menu.point(0));
        assert!(menu.point(3));
        assert_eq!(menu.binds.as_ref().expect("shown").at, 2);
        // The saves.
        menu.binds = None;
        menu.picking = true;
        menu.imports = vec!["a.zip".to_owned(), "b.zip".to_owned()];
        assert!(menu.point(1));
        assert_eq!(menu.import_at, 1);
        assert!(menu.point(2), "the line back");
        assert_eq!(menu.import_at, 2);
    }

    /// The panel and the pill are made (on a PC with Segoe UI) at the sizes the layout gives.
    #[test]
    fn the_panel_and_the_pill_are_drawn() {
        assert_eq!(look::scale(1920, 1080), 1.0);
        assert_eq!(look::scale(3840, 2160), 2.0);
        let Some(mut ty) = look::Type::new(1.0) else {
            eprintln!("no Segoe UI on this PC: not drawn");
            return;
        };
        let menu = menu_at(3);
        let picture = look::menu_picture(&menu.view(), &mut ty, 1.0, &mut None);
        assert_eq!((picture.width, picture.height), (892, 838));
        // Clear outside the shadow, see-through in the panel, not clear where it is.
        assert_eq!(picture.pixels[0], [0; 4]);
        let side = picture.pixels[436 * picture.width + 46];
        assert!(side[3] > 180 && side[3] < 255, "{side:?}");
        let pill = look::pill_picture(Rate { tenths: 431, per: 1 }, &mut ty, 1.0);
        let with_fg = look::pill_picture(Rate { tenths: 431, per: 2 }, &mut ty, 1.0);
        assert_eq!(pill.height, 34 + 2 * 12);
        assert!(pill.width > 120 && with_fg.width > pill.width, "{} {}", pill.width, with_fg.width);
    }

    /// Writes previews of the look over a made-up picture into the folder `PORTSIDE_LOOK_PREVIEW`
    /// names: `cargo test -p portside-gpu --release look_preview -- --ignored`.
    #[test]
    #[ignore = "writes picture files for a person to look at"]
    fn look_preview() {
        let Some(dir) = std::env::var_os("PORTSIDE_LOOK_PREVIEW").map(std::path::PathBuf::from) else { return };
        std::fs::create_dir_all(&dir).unwrap();
        let shot = |name: &str, (w, h): (usize, usize), pictures: &[(&look::Canvas, (usize, usize))]| {
            // A dusk sky, dark blocks and bright dots: what is behind must show through.
            let mut rgb: Vec<[f32; 3]> = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let t = y as f32 / h as f32;
                    let block = (x * 1920 / w / 90) % 3 == 0 && t > 0.45 + 0.08 * ((x * 1920 / w / 90) % 5) as f32;
                    if block {
                        [0.08, 0.07, 0.10]
                    } else if (x / 7 + y / 11) % 23 == 0 {
                        [1.0, 0.95, 0.7]
                    } else {
                        [1.0 - 0.6 * t, 0.45 - 0.2 * t, 0.35 + 0.25 * t]
                    }
                })
                .collect();
            for (p, (ox, oy)) in pictures {
                for y in 0..p.height.min(h - oy) {
                    for x in 0..p.width.min(w - ox) {
                        let c = p.pixels[y * p.width + x];
                        let a = f32::from(c[3]) / 255.0;
                        let px = &mut rgb[(oy + y) * w + ox + x];
                        for k in 0..3 {
                            px[k] = f32::from(c[k]) / 255.0 + px[k] * (1.0 - a);
                        }
                    }
                }
            }
            let bytes: Vec<u8> = rgb.iter().flat_map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
            write_png(&dir.join(name), w, h, &bytes);
        };
        // What a key press costs at 4K: the first picture (its shared part made), then the next.
        let mut ty = look::Type::new(2.0).expect("Segoe UI");
        let (mut base, menu) = (None, menu_at(3));
        for what in ["first", "next"] {
            let began = std::time::Instant::now();
            let p = look::menu_picture(&menu.view(), &mut ty, 2.0, &mut base);
            eprintln!("4K menu picture, {what}: {:.1} ms ({}x{})", began.elapsed().as_secs_f64() * 1e3, p.width, p.height);
        }
        for (w, h) in [(1920, 1080), (1280, 720)] {
            let u = look::scale(w as u32, h as u32);
            let mut ty = look::Type::new(u).expect("Segoe UI");
            // MFG UNLOCKER picked (it has words about it), a live setting changed, news in the note.
            let mut menu = menu_at(3);
            menu.values[5] = "0".to_owned();
            menu.values[7] = "1".to_owned();
            menu.note = "SAVED. ON NOW".to_owned();
            let p = look::menu_picture(&menu.view(), &mut ty, u, &mut None);
            shot(&format!("look-settings-{h}.png"), (w, h), &[(&p, ((w - p.width) / 2, (h - p.height) / 2))]);
            menu.at = ITEMS.len() + 2;
            menu.note.clear();
            let p = look::menu_picture(&menu.view(), &mut ty, u, &mut None);
            shot(&format!("look-actions-{h}.png"), (w, h), &[(&p, ((w - p.width) / 2, (h - p.height) / 2))]);
            let mut b = binds::Binds::of(binds::DEFAULT_INI);
            b.at = 4;
            menu.binds = Some(b);
            let p = look::menu_picture(&menu.view(), &mut ty, u, &mut None);
            shot(&format!("look-binds-{h}.png"), (w, h), &[(&p, ((w - p.width) / 2, (h - p.height) / 2))]);
            let edge = (18.0 * u).round() as usize - (12.0 * u).round() as usize;
            let pill = look::pill_picture(Rate { tenths: 431, per: 1 }, &mut ty, u);
            let fg = look::pill_picture(Rate { tenths: 431, per: 2 }, &mut ty, u);
            shot(
                &format!("look-pill-{h}.png"),
                (w, h),
                &[(&pill, (w - edge - pill.width, edge)), (&fg, (w - edge - fg.width, edge + pill.height))],
            );
        }
    }

    pub(super) fn write_png(path: &std::path::Path, width: usize, height: usize, rgb: &[u8]) {
        let mut raw = Vec::with_capacity((width * 3 + 1) * height);
        for row in rgb.chunks(width * 3) {
            raw.push(0);
            raw.extend_from_slice(row);
        }
        let mut packed = vec![0u8; zlib_rs::compress_bound(raw.len())];
        let (packed, _) = zlib_rs::compress_slice(&mut packed, &raw, zlib_rs::DeflateConfig::new(6));
        let crc = |data: &[u8]| {
            let mut c = !0u32;
            for &b in data {
                c ^= u32::from(b);
                for _ in 0..8 {
                    c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                }
            }
            !c
        };
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8], body: &[u8]| {
            out.extend((body.len() as u32).to_be_bytes());
            let mut k = kind.to_vec();
            k.extend_from_slice(body);
            out.extend(&k);
            out.extend(crc(&k).to_be_bytes());
        };
        let mut head = (width as u32).to_be_bytes().to_vec();
        head.extend((height as u32).to_be_bytes());
        head.extend([8, 2, 0, 0, 0]);
        chunk(b"IHDR", &head);
        chunk(b"IDAT", packed);
        chunk(b"IEND", &[]);
        std::fs::write(path, out).unwrap();
    }
}
