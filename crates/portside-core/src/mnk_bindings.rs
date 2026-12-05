//! Shared Mouse & Keyboard bindings (`bindings.ini`) and UI prompt glyph
//! resolution.
//!
//! Consumed by both:
//! - `portside-hle` (`modules::mnk`) for live keyboard/mouse-to-gamepad input
//!   sampling, and
//! - `portside-loader` (`mnk_ui`) for rendering native Scaleform in-game KBM
//!   button prompts that dynamically mirror the player's `bindings.ini`.

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

/// Gamepad button bitmasks matching `portside-hle`'s `gameinput` module.
pub mod pad_bits {
    pub const MENU: u32 = 0x1;
    pub const VIEW: u32 = 0x2;
    pub const A: u32 = 0x4;
    pub const B: u32 = 0x8;
    pub const X: u32 = 0x10;
    pub const Y: u32 = 0x20;
    pub const UP: u32 = 0x40;
    pub const DOWN: u32 = 0x80;
    pub const LEFT: u32 = 0x100;
    pub const RIGHT: u32 = 0x200;
    pub const LEFT_SHOULDER: u32 = 0x400;
    pub const RIGHT_SHOULDER: u32 = 0x800;
    pub const LEFT_STICK: u32 = 0x1000;
    pub const RIGHT_STICK: u32 = 0x2000;
}

/// INI key names mapped to their gamepad button bit.
pub const BUTTON_SPECS: &[(&str, u32)] = &[
    ("A", pad_bits::A),
    ("B", pad_bits::B),
    ("X", pad_bits::X),
    ("Y", pad_bits::Y),
    ("LB", pad_bits::LEFT_SHOULDER),
    ("RB", pad_bits::RIGHT_SHOULDER),
    ("LS", pad_bits::LEFT_STICK),
    ("RS", pad_bits::RIGHT_STICK),
    ("Menu", pad_bits::MENU),
    ("View", pad_bits::VIEW),
    ("DpadUp", pad_bits::UP),
    ("DpadDown", pad_bits::DOWN),
    ("DpadLeft", pad_bits::LEFT),
    ("DpadRight", pad_bits::RIGHT),
];

/// INI axis names in the exact order stored in [`MnkBindings::axes`].
pub const AXIS_NAMES: [&str; 6] = ["LT", "RT", "MoveLeft", "MoveRight", "MoveDown", "MoveUp"];

/// Axis indices into [`MnkBindings::axes`].
pub const AXIS_LT: usize = 0;
pub const AXIS_RT: usize = 1;
pub const AXIS_MOVE_LEFT: usize = 2;
pub const AXIS_MOVE_RIGHT: usize = 3;
pub const AXIS_MOVE_DOWN: usize = 4;
pub const AXIS_MOVE_UP: usize = 5;

/// Default `bindings.ini` profile shipped at the repository root.
pub const SHIPPED_DEFAULT_INI: &str = include_str!("../../../bindings.ini");

/// Parsed contents of `bindings.ini`.
#[derive(Debug, Clone, PartialEq)]
pub struct MnkBindings {
    /// `(vk, gamepad_button_bit)` pairs in declaration order.
    pub buttons: Vec<(u8, u32)>,
    /// `[LT, RT, MoveLeft, MoveRight, MoveDown, MoveUp]` virtual-key lists.
    pub axes: [Vec<u8>; 6],
    /// Mouse look sensitivity (stick deflection per pixel over 8 ms).
    pub sensitivity: f32,
}

impl Default for MnkBindings {
    fn default() -> Self {
        Self::shipped_defaults()
    }
}

/// Highlighted region or motion cue on a PC mouse prompt icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseHighlight {
    /// Left mouse button (`Mouse1` / `VK_LBUTTON`).
    Left,
    /// Right mouse button (`Mouse2` / `VK_RBUTTON`).
    Right,
    /// Middle mouse button / wheel click (`Mouse3` / `VK_MBUTTON`).
    Middle,
    /// Side back button (`Mouse4` / `VK_XBUTTON1`).
    Side4,
    /// Side forward button (`Mouse5` / `VK_XBUTTON2`).
    Side5,
    /// Omnidirectional mouse look / camera movement.
    Move,
    /// Horizontal camera pan.
    MoveHorizontal,
    /// Vertical camera pitch.
    MoveVertical,
    /// Scroll wheel up/down.
    Wheel,
    /// Neutral mouse outline.
    None,
}

/// Optional directional emphasis on a key cluster (`WASD` or `D-Pad`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
    Horizontal,
    Vertical,
    All,
}

/// Visual glyph representation of a bound KBM prompt.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum KeyGlyph {
    /// Single keyboard keycap (e.g. `"F"`, `"SHIFT"`, `"SPACE"`, `"↑"`).
    KeyCap(String),
    /// PC mouse silhouette with button or motion highlight.
    Mouse(MouseHighlight),
    /// 4-key movement cluster (`[up, left, down, right]`, default `W/A/S/D`).
    WasdCluster {
        keys: [String; 4],
        highlight: Option<Direction>,
    },
    /// 4-key D-pad cluster (`[up, left, down, right]`, default `↑/←/↓/→`).
    DpadCluster {
        keys: [String; 4],
        highlight: Option<Direction>,
    },
    /// Two glyphs joined by a `+` separator (e.g. `TAB + Q`).
    Combo(Box<KeyGlyph>, Box<KeyGlyph>),
}

/// Logical Xbox controller prompt actions shown by in-game UI icons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PadAction {
    A,
    B,
    X,
    Y,
    Lb,
    Rb,
    Lt,
    Rt,
    LsClick,
    RsClick,
    Menu,
    View,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    DpadHorizontal,
    DpadVertical,
    DpadAll,
    LsMove,
    LsUp,
    LsDown,
    LsLeft,
    LsRight,
    LsHorizontal,
    LsVertical,
    RsLook,
    RsUp,
    RsDown,
    RsLeft,
    RsRight,
    RsHorizontal,
    RsVertical,
    LbRb,
    LtRt,
    LsRs,
}

impl PadAction {
    /// Parses a short action name (case-insensitive) used in diagnostic overrides.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_uppercase().as_str() {
            "A" => Self::A,
            "B" => Self::B,
            "X" => Self::X,
            "Y" => Self::Y,
            "LB" => Self::Lb,
            "RB" => Self::Rb,
            "LT" => Self::Lt,
            "RT" => Self::Rt,
            "LS" | "LS_CLICK" | "L3" => Self::LsClick,
            "RS" | "RS_CLICK" | "R3" => Self::RsClick,
            "MENU" | "START" => Self::Menu,
            "VIEW" | "BACK" | "SELECT" => Self::View,
            "DPAD_UP" | "DPADUP" | "UP" => Self::DpadUp,
            "DPAD_DOWN" | "DPADDOWN" | "DOWN" => Self::DpadDown,
            "DPAD_LEFT" | "DPADLEFT" | "LEFT" => Self::DpadLeft,
            "DPAD_RIGHT" | "DPADRIGHT" | "RIGHT" => Self::DpadRight,
            "DPAD_LR" | "DPAD_H" | "DPAD_HORIZONTAL" => Self::DpadHorizontal,
            "DPAD_UD" | "DPAD_V" | "DPAD_VERTICAL" => Self::DpadVertical,
            "DPAD" | "DPAD_ALL" => Self::DpadAll,
            "LS_MOVE" | "LSTICK" | "WASD" => Self::LsMove,
            "LS_UP" => Self::LsUp,
            "LS_DOWN" => Self::LsDown,
            "LS_LEFT" => Self::LsLeft,
            "LS_RIGHT" => Self::LsRight,
            "LS_LR" | "LS_H" | "LS_HORIZONTAL" => Self::LsHorizontal,
            "LS_UD" | "LS_V" | "LS_VERTICAL" => Self::LsVertical,
            "RS_LOOK" | "RSTICK" | "MOUSE" => Self::RsLook,
            "RS_UP" => Self::RsUp,
            "RS_DOWN" => Self::RsDown,
            "RS_LEFT" => Self::RsLeft,
            "RS_RIGHT" => Self::RsRight,
            "RS_LR" | "RS_H" | "RS_HORIZONTAL" => Self::RsHorizontal,
            "RS_UD" | "RS_V" | "RS_VERTICAL" => Self::RsVertical,
            "LB_RB" | "LB+RB" => Self::LbRb,
            "LT_RT" | "LT+RT" => Self::LtRt,
            "LS_RS" | "LS+RS" | "L3+R3" => Self::LsRs,
            _ => return None,
        })
    }
}

/// Parses a `bindings.ini` key token into a Windows virtual-key code (`1..=254`).
pub fn parse_vk(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0]);
    }
    if let Some(hex) = name.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16)
            .ok()
            .filter(|v| *v > 0 && *v < 255);
    }
    Some(match name.as_str() {
        // Mouse buttons
        "MOUSE1" | "LMB" | "LEFTCLICK" => 0x01,
        "MOUSE2" | "RMB" | "RIGHTCLICK" => 0x02,
        "MOUSE3" | "MMB" | "MIDDLECLICK" => 0x04,
        "MOUSE4" | "M4" | "MB4" | "XBUTTON1" => 0x05,
        "MOUSE5" | "M5" | "MB5" | "XBUTTON2" => 0x06,
        // Editing, control & navigation
        "BACKSPACE" | "BACK" | "BKSP" => 0x08,
        "TAB" => 0x09,
        "ENTER" | "RETURN" => 0x0D,
        "SHIFT" => 0x10,
        "CTRL" | "CONTROL" => 0x11,
        "ALT" => 0x12,
        "PAUSE" => 0x13,
        "CAPSLOCK" | "CAPS" => 0x14,
        "ESC" | "ESCAPE" => 0x1B,
        "SPACE" | "SPACEBAR" => 0x20,
        "PAGEUP" | "PGUP" => 0x21,
        "PAGEDOWN" | "PGDN" => 0x22,
        "END" => 0x23,
        "HOME" => 0x24,
        "LEFT" => 0x25,
        "UP" => 0x26,
        "RIGHT" => 0x27,
        "DOWN" => 0x28,
        "PRINTSCREEN" | "PRTSC" => 0x2C,
        "INSERT" | "INS" => 0x2D,
        "DELETE" | "DEL" => 0x2E,
        // Numpad
        "NUMPAD0" | "NUM0" => 0x60,
        "NUMPAD1" | "NUM1" => 0x61,
        "NUMPAD2" | "NUM2" => 0x62,
        "NUMPAD3" | "NUM3" => 0x63,
        "NUMPAD4" | "NUM4" => 0x64,
        "NUMPAD5" | "NUM5" => 0x65,
        "NUMPAD6" | "NUM6" => 0x66,
        "NUMPAD7" | "NUM7" => 0x67,
        "NUMPAD8" | "NUM8" => 0x68,
        "NUMPAD9" | "NUM9" => 0x69,
        "NUMPADMUL" | "NUMMUL" | "MULTIPLY" => 0x6A,
        "NUMPADADD" | "NUMADD" | "ADD" => 0x6B,
        "NUMPADSUB" | "NUMSUB" | "SUBTRACT" => 0x6D,
        "NUMPADDOT" | "NUMDOT" | "NUMPADDECIMAL" | "DECIMAL" => 0x6E,
        "NUMPADDIV" | "NUMDIV" | "DIVIDE" => 0x6F,
        // Function keys
        "F1" => 0x70,
        "F2" => 0x71,
        "F3" => 0x72,
        "F4" => 0x73,
        "F5" => 0x74,
        "F6" => 0x75,
        "F7" => 0x76,
        "F8" => 0x77,
        "F9" => 0x78,
        "F10" => 0x79,
        "F11" => 0x7A,
        "F12" => 0x7B,
        // Lock keys
        "NUMLOCK" => 0x90,
        "SCROLLLOCK" => 0x91,
        // Left / right modifier keys
        "LSHIFT" | "LEFTSHIFT" => 0xA0,
        "RSHIFT" | "RIGHTSHIFT" => 0xA1,
        "LCTRL" | "LEFTCTRL" | "LCONTROL" | "LEFTCONTROL" => 0xA2,
        "RCTRL" | "RIGHTCTRL" | "RCONTROL" | "RIGHTCONTROL" => 0xA3,
        "LALT" | "LEFTALT" => 0xA4,
        "RALT" | "RIGHTALT" => 0xA5,
        // OEM punctuation keys (US layout VK codes; comma token uses name "Comma" since `,` delimits keys)
        "SEMICOLON" | ";" => 0xBA,
        "PLUS" | "EQUALS" | "=" | "+" => 0xBB,
        "COMMA" => 0xBC,
        "MINUS" | "-" => 0xBD,
        "PERIOD" | "." => 0xBE,
        "SLASH" | "/" => 0xBF,
        "TILDE" | "BACKTICK" | "GRAVE" | "`" | "~" => 0xC0,
        "LBRACKET" | "[" => 0xDB,
        "BACKSLASH" | "\\" => 0xDC,
        "RBRACKET" | "]" => 0xDD,
        "QUOTE" | "APOSTROPHE" | "'" => 0xDE,
        _ => return None,
    })
}

/// Converts a Windows virtual-key code into a display [`KeyGlyph`].
pub fn vk_to_glyph(vk: u8) -> KeyGlyph {
    match vk {
        1 => KeyGlyph::Mouse(MouseHighlight::Left),
        2 => KeyGlyph::Mouse(MouseHighlight::Right),
        4 => KeyGlyph::Mouse(MouseHighlight::Middle),
        5 => KeyGlyph::Mouse(MouseHighlight::Side4),
        6 => KeyGlyph::Mouse(MouseHighlight::Side5),
        _ => KeyGlyph::KeyCap(vk_keycap_label(vk)),
    }
}

/// Human-readable uppercase keycap label for a virtual-key code.
pub fn vk_keycap_label(vk: u8) -> String {
    match vk {
        1 => "LMB".to_owned(),
        2 => "RMB".to_owned(),
        4 => "MMB".to_owned(),
        5 => "M4".to_owned(),
        6 => "M5".to_owned(),
        8 => "BKSP".to_owned(),
        9 => "TAB".to_owned(),
        13 => "ENTER".to_owned(),
        16 | 0xA0 | 0xA1 => "SHIFT".to_owned(),
        17 | 0xA2 | 0xA3 => "CTRL".to_owned(),
        18 | 0xA4 | 0xA5 => "ALT".to_owned(),
        19 => "PAUSE".to_owned(),
        20 => "CAPS".to_owned(),
        27 => "ESC".to_owned(),
        32 => "SPACE".to_owned(),
        33 => "PGUP".to_owned(),
        34 => "PGDN".to_owned(),
        35 => "END".to_owned(),
        36 => "HOME".to_owned(),
        37 => "\u{2190}".to_owned(), // ←
        38 => "\u{2191}".to_owned(), // ↑
        39 => "\u{2192}".to_owned(), // →
        40 => "\u{2193}".to_owned(), // ↓
        44 => "PRTSC".to_owned(),
        45 => "INS".to_owned(),
        46 => "DEL".to_owned(),
        b'0'..=b'9' | b'A'..=b'Z' => (vk as char).to_string(),
        0x60..=0x69 => format!("N{}", vk - 0x60),
        0x6A => "NMUL".to_owned(),
        0x6B => "N+".to_owned(),
        0x6D => "N-".to_owned(),
        0x6E => "N.".to_owned(),
        0x6F => "N/".to_owned(),
        0x70..=0x7B => format!("F{}", vk - 0x6F),
        0x90 => "NUMLK".to_owned(),
        0x91 => "SCRLK".to_owned(),
        0xBA => ";".to_owned(),
        0xBB => "+".to_owned(),
        0xBC => ",".to_owned(),
        0xBD => "-".to_owned(),
        0xBE => ".".to_owned(),
        0xBF => "/".to_owned(),
        0xC0 => "~".to_owned(),
        0xDB => "LBR".to_owned(),
        0xDC => "BSL".to_owned(),
        0xDD => "RBR".to_owned(),
        0xDE => "QUO".to_owned(),
        _ => format!("{vk:02X}"),
    }
}

/// Short label (ideally 1-2 characters) for a key inside a 4-key cluster.
fn vk_cluster_label(vk: u8) -> String {
    match vk {
        37 => "\u{2190}".to_owned(),
        38 => "\u{2191}".to_owned(),
        39 => "\u{2192}".to_owned(),
        40 => "\u{2193}".to_owned(),
        b'0'..=b'9' | b'A'..=b'Z' => (vk as char).to_string(),
        1 => "M1".to_owned(),
        2 => "M2".to_owned(),
        4 => "M3".to_owned(),
        5 => "M4".to_owned(),
        6 => "M5".to_owned(),
        0x60..=0x69 => format!("{}", vk - 0x60),
        _ => vk_keycap_label(vk).chars().take(2).collect(),
    }
}

impl MnkBindings {
    /// Parses a `bindings.ini` text document.
    pub fn parse(file: &str) -> Result<Self, String> {
        let mut b = Self {
            buttons: Vec::new(),
            axes: Default::default(),
            sensitivity: 0.135,
        };
        for (i, line) in file.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let err = || format!("Invalid binding on line {}: {}", i + 1, line);
            let (out, input) = line.split_once('=').ok_or_else(err)?;
            let out = out.trim();
            if out.eq_ignore_ascii_case("Sensitivity") {
                b.sensitivity = input
                    .trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .ok_or_else(err)?;
                continue;
            }
            let keys = input
                .split(',')
                .map(|k| parse_vk(k).ok_or_else(err))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some((_, bit)) = BUTTON_SPECS
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(out))
            {
                b.buttons.extend(keys.into_iter().map(|k| (k, *bit)));
            } else {
                let index = AXIS_NAMES
                    .iter()
                    .position(|s| s.eq_ignore_ascii_case(out))
                    .ok_or_else(err)?;
                b.axes[index].extend(keys);
            }
        }
        Ok(b)
    }

    /// Returns the built-in default bindings matching the shipped `bindings.ini`.
    pub fn shipped_defaults() -> Self {
        Self::parse(SHIPPED_DEFAULT_INI).expect("SHIPPED_DEFAULT_INI is always valid")
    }

    /// Resolves the default user `bindings.ini` path:
    /// `PORTSIDE_HOME/bindings.ini` if set, else `%LOCALAPPDATA%\portside\bindings.ini`.
    pub fn default_bindings_path() -> Option<PathBuf> {
        default_bindings_path_with(
            crate::config::home_override(),
            std::env::var_os("LOCALAPPDATA"),
        )
    }

    /// Loads `bindings.ini` according to the runtime environment:
    /// - If `PORTSIDE_MNK=0`: explicitly disabled (`Ok(None)`).
    /// - If `PORTSIDE_MNK_BINDINGS` is set and non-empty: reads that file.
    /// - Else if `PORTSIDE_MNK=1`: falls back to `PORTSIDE_HOME/bindings.ini` or
    ///   `%LOCALAPPDATA%\portside\bindings.ini`, auto-writing [`SHIPPED_DEFAULT_INI`]
    ///   if it does not exist yet.
    /// - Otherwise: returns `Ok(None)` so controller / fallback-pad mode stays active.
    pub fn load_from_env() -> Result<Option<Self>, String> {
        let mnk = std::env::var("PORTSIDE_MNK").ok();
        let bindings_env = std::env::var_os("PORTSIDE_MNK_BINDINGS");
        load_from_env_with(
            mnk.as_deref(),
            bindings_env.as_deref(),
            crate::config::home_override(),
            std::env::var_os("LOCALAPPDATA"),
        )
    }

    /// Loads `bindings.ini` from `PORTSIDE_MNK_BINDINGS`, falling back to
    /// `PORTSIDE_HOME/bindings.ini` or `%LOCALAPPDATA%\portside\bindings.ini`,
    /// and finally [`Self::shipped_defaults`] so UI prompt rendering always has
    /// valid labels.
    pub fn load_or_default() -> Self {
        let candidates = [
            std::env::var_os("PORTSIDE_MNK_BINDINGS")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            crate::config::home_override().map(|h| h.join("bindings.ini")),
            std::env::var_os("LOCALAPPDATA")
                .filter(|v| !v.is_empty())
                .map(|base| PathBuf::from(base).join("portside").join("bindings.ini")),
        ];
        for path in candidates.into_iter().flatten() {
            if let Ok(text) = std::fs::read_to_string(&path)
                && let Ok(b) = Self::parse(&text)
            {
                return b;
            }
        }
        Self::shipped_defaults()
    }

    /// Primary virtual-key bound to a gamepad button bitmask.
    pub fn primary_button_vk(&self, bit: u32) -> Option<u8> {
        self.buttons
            .iter()
            .find_map(|&(vk, b)| (b == bit).then_some(vk))
    }

    /// Primary virtual-key bound to an axis index (`AXIS_LT..=AXIS_MOVE_UP`).
    pub fn primary_axis_vk(&self, axis: usize) -> Option<u8> {
        self.axes.get(axis).and_then(|v| v.first().copied())
    }

    /// Dynamic 4-key movement cluster labels `[up, left, down, right]`.
    pub fn move_cluster_keys(&self) -> [String; 4] {
        [
            self.primary_axis_vk(AXIS_MOVE_UP)
                .map_or_else(|| "W".to_owned(), vk_cluster_label),
            self.primary_axis_vk(AXIS_MOVE_LEFT)
                .map_or_else(|| "A".to_owned(), vk_cluster_label),
            self.primary_axis_vk(AXIS_MOVE_DOWN)
                .map_or_else(|| "S".to_owned(), vk_cluster_label),
            self.primary_axis_vk(AXIS_MOVE_RIGHT)
                .map_or_else(|| "D".to_owned(), vk_cluster_label),
        ]
    }

    /// Dynamic 4-key D-pad cluster labels `[up, left, down, right]`.
    ///
    /// When a direction includes its natural arrow key (even as a secondary nav
    /// binding such as `DpadDown = Alt, Down` or `DpadRight = E, Right`), the
    /// 4-way cluster renders clean directional arrows (`↑ / ← / ↓ / →`), while
    /// single-direction prompts still display the primary action key (`ALT`, `E`).
    pub fn dpad_cluster_keys(&self) -> [String; 4] {
        let dir_label = |bit: u32, arrow_vk: u8, fallback: &str| {
            if self.buttons.iter().any(|&(vk, b)| b == bit && vk == arrow_vk) {
                return vk_cluster_label(arrow_vk);
            }
            self.primary_button_vk(bit)
                .map_or_else(|| fallback.to_owned(), vk_cluster_label)
        };
        [
            dir_label(pad_bits::UP, 0x26, "\u{2191}"),
            dir_label(pad_bits::LEFT, 0x25, "\u{2190}"),
            dir_label(pad_bits::DOWN, 0x28, "\u{2193}"),
            dir_label(pad_bits::RIGHT, 0x27, "\u{2192}"),
        ]
    }

    /// Resolves any [`PadAction`] to the live [`KeyGlyph`] reflecting this binding set.
    pub fn glyph_for(&self, action: PadAction) -> KeyGlyph {
        let button = |bit: u32, fallback: &str| {
            self.primary_button_vk(bit)
                .map(vk_to_glyph)
                .unwrap_or_else(|| KeyGlyph::KeyCap(fallback.to_owned()))
        };
        let axis = |idx: usize, fallback: KeyGlyph| {
            self.primary_axis_vk(idx)
                .map(vk_to_glyph)
                .unwrap_or(fallback)
        };
        match action {
            PadAction::A => button(pad_bits::A, "SHIFT"),
            PadAction::B => button(pad_bits::B, "R"),
            PadAction::X => button(pad_bits::X, "SPACE"),
            PadAction::Y => button(pad_bits::Y, "F"),
            PadAction::Lb => button(pad_bits::LEFT_SHOULDER, "TAB"),
            PadAction::Rb => button(pad_bits::RIGHT_SHOULDER, "Q"),
            PadAction::Lt => axis(AXIS_LT, KeyGlyph::Mouse(MouseHighlight::Right)),
            PadAction::Rt => axis(AXIS_RT, KeyGlyph::Mouse(MouseHighlight::Left)),
            PadAction::LsClick => button(pad_bits::LEFT_STICK, "CTRL"),
            PadAction::RsClick => button(pad_bits::RIGHT_STICK, "C"),
            PadAction::Menu => button(pad_bits::MENU, "ESC"),
            PadAction::View => button(pad_bits::VIEW, "V"),
            PadAction::DpadUp => button(pad_bits::UP, "\u{2191}"),
            PadAction::DpadDown => button(pad_bits::DOWN, "ALT"),
            PadAction::DpadLeft => button(pad_bits::LEFT, "\u{2190}"),
            PadAction::DpadRight => button(pad_bits::RIGHT, "E"),
            PadAction::DpadHorizontal => KeyGlyph::DpadCluster {
                keys: self.dpad_cluster_keys(),
                highlight: Some(Direction::Horizontal),
            },
            PadAction::DpadVertical => KeyGlyph::DpadCluster {
                keys: self.dpad_cluster_keys(),
                highlight: Some(Direction::Vertical),
            },
            PadAction::DpadAll => KeyGlyph::DpadCluster {
                keys: self.dpad_cluster_keys(),
                highlight: Some(Direction::All),
            },
            PadAction::LsMove => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: None,
            },
            PadAction::LsUp => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: Some(Direction::Up),
            },
            PadAction::LsDown => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: Some(Direction::Down),
            },
            PadAction::LsLeft => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: Some(Direction::Left),
            },
            PadAction::LsRight => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: Some(Direction::Right),
            },
            PadAction::LsHorizontal => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: Some(Direction::Horizontal),
            },
            PadAction::LsVertical => KeyGlyph::WasdCluster {
                keys: self.move_cluster_keys(),
                highlight: Some(Direction::Vertical),
            },
            PadAction::RsLook | PadAction::RsUp | PadAction::RsDown | PadAction::RsLeft | PadAction::RsRight => {
                KeyGlyph::Mouse(MouseHighlight::Move)
            }
            PadAction::RsHorizontal => KeyGlyph::Mouse(MouseHighlight::MoveHorizontal),
            PadAction::RsVertical => KeyGlyph::Mouse(MouseHighlight::MoveVertical),
            PadAction::LbRb => KeyGlyph::Combo(
                Box::new(self.glyph_for(PadAction::Lb)),
                Box::new(self.glyph_for(PadAction::Rb)),
            ),
            PadAction::LtRt => KeyGlyph::Combo(
                Box::new(self.glyph_for(PadAction::Lt)),
                Box::new(self.glyph_for(PadAction::Rt)),
            ),
            PadAction::LsRs => KeyGlyph::Combo(
                Box::new(self.glyph_for(PadAction::LsClick)),
                Box::new(self.glyph_for(PadAction::RsClick)),
            ),
        }
    }
}

fn default_bindings_path_with(
    home: Option<PathBuf>,
    local_app_data: Option<OsString>,
) -> Option<PathBuf> {
    home.map(|h| h.join("bindings.ini")).or_else(|| {
        local_app_data
            .filter(|v| !v.is_empty())
            .map(|base| PathBuf::from(base).join("portside").join("bindings.ini"))
    })
}

fn load_from_env_with(
    mnk: Option<&str>,
    bindings_env: Option<&OsStr>,
    home: Option<PathBuf>,
    local_app_data: Option<OsString>,
) -> Result<Option<MnkBindings>, String> {
    let mnk_trimmed = mnk.map(str::trim);
    if mnk_trimmed == Some("0") {
        return Ok(None);
    }
    if let Some(file) = bindings_env.filter(|v| !v.is_empty()) {
        let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
        return MnkBindings::parse(&text).map(Some);
    }
    if mnk_trimmed != Some("1") {
        return Ok(None);
    }
    let Some(path) = default_bindings_path_with(home, local_app_data) else {
        return Ok(Some(MnkBindings::shipped_defaults()));
    };
    if !path.is_file() {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if std::fs::write(&path, SHIPPED_DEFAULT_INI).is_err() {
            return Ok(Some(MnkBindings::shipped_defaults()));
        }
    }
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    MnkBindings::parse(&text).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_defaults_match_expected_glyphs() {
        let b = MnkBindings::shipped_defaults();
        assert!((b.sensitivity - 0.135).abs() < 1e-6);
        assert_eq!(b.glyph_for(PadAction::A), KeyGlyph::KeyCap("SHIFT".into()));
        assert_eq!(b.glyph_for(PadAction::B), KeyGlyph::KeyCap("R".into()));
        assert_eq!(b.glyph_for(PadAction::X), KeyGlyph::KeyCap("SPACE".into()));
        assert_eq!(b.glyph_for(PadAction::Y), KeyGlyph::KeyCap("F".into()));
        assert_eq!(b.glyph_for(PadAction::Lb), KeyGlyph::KeyCap("TAB".into()));
        assert_eq!(b.glyph_for(PadAction::Rb), KeyGlyph::KeyCap("Q".into()));
        assert_eq!(
            b.glyph_for(PadAction::Lt),
            KeyGlyph::Mouse(MouseHighlight::Right)
        );
        assert_eq!(
            b.glyph_for(PadAction::Rt),
            KeyGlyph::Mouse(MouseHighlight::Left)
        );
        assert_eq!(
            b.glyph_for(PadAction::LsClick),
            KeyGlyph::KeyCap("CTRL".into())
        );
        assert_eq!(
            b.glyph_for(PadAction::RsClick),
            KeyGlyph::KeyCap("C".into())
        );
        assert_eq!(b.glyph_for(PadAction::Menu), KeyGlyph::KeyCap("ESC".into()));
        assert_eq!(b.glyph_for(PadAction::View), KeyGlyph::KeyCap("V".into()));
        assert_eq!(
            b.glyph_for(PadAction::DpadUp),
            KeyGlyph::KeyCap("\u{2191}".into())
        );
        assert_eq!(
            b.glyph_for(PadAction::DpadDown),
            KeyGlyph::KeyCap("ALT".into())
        );
        assert_eq!(
            b.glyph_for(PadAction::DpadLeft),
            KeyGlyph::KeyCap("\u{2190}".into())
        );
        assert_eq!(
            b.glyph_for(PadAction::DpadRight),
            KeyGlyph::KeyCap("E".into())
        );
        assert_eq!(
            b.glyph_for(PadAction::DpadAll),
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
        assert_eq!(
            b.glyph_for(PadAction::LsMove),
            KeyGlyph::WasdCluster {
                keys: ["W".into(), "A".into(), "S".into(), "D".into()],
                highlight: None,
            }
        );
        assert_eq!(
            b.glyph_for(PadAction::RsLook),
            KeyGlyph::Mouse(MouseHighlight::Move)
        );
    }

    #[test]
    fn custom_rebinds_update_glyphs_and_clusters() {
        let ini = "\
            # AZERTY layout + custom interact/sprint/dpad
            Sensitivity = 0.2
            MoveUp = Z
            MoveLeft = Q
            MoveDown = S
            MoveRight = D
            Y = E
            A = Space
            LB = Mouse4
            RB = 0x47
            DpadUp = I
            DpadLeft = J
            DpadDown = K
            DpadRight = L
        ";
        let b = MnkBindings::parse(ini).unwrap();
        assert_eq!(b.glyph_for(PadAction::Y), KeyGlyph::KeyCap("E".into()));
        assert_eq!(b.glyph_for(PadAction::A), KeyGlyph::KeyCap("SPACE".into()));
        assert_eq!(
            b.glyph_for(PadAction::Lb),
            KeyGlyph::Mouse(MouseHighlight::Side4)
        );
        assert_eq!(b.glyph_for(PadAction::Rb), KeyGlyph::KeyCap("G".into()));
        assert_eq!(
            b.glyph_for(PadAction::LsMove),
            KeyGlyph::WasdCluster {
                keys: ["Z".into(), "Q".into(), "S".into(), "D".into()],
                highlight: None,
            }
        );
        assert_eq!(
            b.glyph_for(PadAction::DpadAll),
            KeyGlyph::DpadCluster {
                keys: ["I".into(), "J".into(), "K".into(), "L".into()],
                highlight: Some(Direction::All),
            }
        );
        assert_eq!(
            b.glyph_for(PadAction::LbRb),
            KeyGlyph::Combo(
                Box::new(KeyGlyph::Mouse(MouseHighlight::Side4)),
                Box::new(KeyGlyph::KeyCap("G".into())),
            )
        );
    }

    #[test]
    fn parse_vk_supports_all_common_pc_key_names() {
        for (token, expected) in [
            ("LShift", 0xA0),
            ("RShift", 0xA1),
            ("Shift", 0x10),
            ("LCtrl", 0xA2),
            ("RCtrl", 0xA3),
            ("Ctrl", 0x11),
            ("LAlt", 0xA4),
            ("RAlt", 0xA5),
            ("Alt", 0x12),
            ("CapsLock", 0x14),
            ("Caps", 0x14),
            ("Esc", 0x1B),
            ("Escape", 0x1B),
            ("Enter", 0x0D),
            ("Return", 0x0D),
            ("Space", 0x20),
            ("Tab", 0x09),
            ("Backspace", 0x08),
            ("Insert", 0x2D),
            ("Delete", 0x2E),
            ("Del", 0x2E),
            ("Home", 0x24),
            ("End", 0x23),
            ("PageUp", 0x21),
            ("PgUp", 0x21),
            ("PageDown", 0x22),
            ("PgDn", 0x22),
            ("F2", 0x71),
            ("F12", 0x7B),
            ("Mouse1", 0x01),
            ("Mouse5", 0x06),
            ("Numpad0", 0x60),
            ("Numpad9", 0x69),
            ("Minus", 0xBD),
            ("Plus", 0xBB),
            ("Comma", 0xBC),
            ("Period", 0xBE),
            ("Slash", 0xBF),
            ("Tilde", 0xC0),
            ("Backtick", 0xC0),
            ("0xA2", 0xA2),
        ] {
            assert_eq!(parse_vk(token), Some(expected), "token={token}");
            assert_eq!(
                parse_vk(&token.to_ascii_lowercase()),
                Some(expected),
                "lowercase token={token}"
            );
        }
    }

    #[test]
    fn load_from_env_falls_back_and_auto_writes_defaults() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");

        // Neither PORTSIDE_MNK nor PORTSIDE_MNK_BINDINGS: disabled (controller mode).
        assert_eq!(
            load_from_env_with(None, None, Some(home.clone()), None).unwrap(),
            None
        );

        // PORTSIDE_MNK=1 without PORTSIDE_MNK_BINDINGS: auto-writes default bindings.ini.
        let loaded = load_from_env_with(Some("1"), None, Some(home.clone()), None)
            .unwrap()
            .expect("loads defaults");
        let created = home.join("bindings.ini");
        assert!(created.is_file(), "default bindings.ini must be created");
        assert_eq!(loaded, MnkBindings::shipped_defaults());

        // Edits to that file are picked up on reload.
        std::fs::write(&created, "Sensitivity = 0.25\nY = G\n").unwrap();
        let reloaded = load_from_env_with(Some("1"), None, Some(home.clone()), None)
            .unwrap()
            .expect("reloads edited file");
        assert!((reloaded.sensitivity - 0.25).abs() < 1e-6);
        assert_eq!(reloaded.primary_button_vk(pad_bits::Y), Some(b'G'));

        // Explicit PORTSIDE_MNK=0 disables even if PORTSIDE_MNK_BINDINGS is set.
        assert_eq!(
            load_from_env_with(Some("0"), Some(created.as_os_str()), Some(home.clone()), None)
                .unwrap(),
            None
        );

        // Explicit PORTSIDE_MNK_BINDINGS loads even without PORTSIDE_MNK=1.
        let explicit = load_from_env_with(None, Some(created.as_os_str()), None, None)
            .unwrap()
            .expect("explicit file loads");
        assert_eq!(explicit.primary_button_vk(pad_bits::Y), Some(b'G'));

        // LOCALAPPDATA fallback when PORTSIDE_HOME is unset.
        let local = tmp.path().join("local");
        let via_local = load_from_env_with(Some("1"), None, None, Some(local.clone().into_os_string()))
            .unwrap()
            .expect("loads via LOCALAPPDATA");
        assert!(local.join("portside").join("bindings.ini").is_file());
        assert_eq!(via_local, MnkBindings::shipped_defaults());
    }

    #[test]
    fn parse_rejects_invalid_keys_and_sensitivity() {
        assert!(MnkBindings::parse("RT = NotAKey").is_err());
        assert!(MnkBindings::parse("Sensitivity = 0").is_err());
        assert!(MnkBindings::parse("Sensitivity = -1.0").is_err());
        assert!(MnkBindings::parse("UnknownAction = E").is_err());
        assert!(MnkBindings::parse("Y = 0x00").is_err());
        assert!(MnkBindings::parse("Y = 0xFF").is_err());
        assert_eq!(parse_vk("0xA2"), Some(0xA2));
        assert_eq!(vk_to_glyph(0xA2), KeyGlyph::KeyCap("CTRL".into()));
    }

    #[test]
    fn pad_action_name_parsing() {
        assert_eq!(PadAction::from_name("a"), Some(PadAction::A));
        assert_eq!(PadAction::from_name("LS_MOVE"), Some(PadAction::LsMove));
        assert_eq!(PadAction::from_name("RS_LOOK"), Some(PadAction::RsLook));
        assert_eq!(PadAction::from_name("LB+RB"), Some(PadAction::LbRb));
        assert_eq!(PadAction::from_name("BOGUS"), None);
    }
}
