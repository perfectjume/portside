//! The look of the F1 menu and of the frame-rate pill: a dark, see-through panel with rounded
//! corners, one accent colour, its text in the system's sans-serif (Segoe UI, from GDI's glyph
//! outlines), and motion: the panel fades and slides in and out, its lines come in one after
//! another, the highlight glides from line to line, the list scrolls smoothly, a changed value
//! slides in from the side it was changed to (a switch's knob slides), and a sheen runs along
//! the accent line now and then. The pill eases its numbers, colours itself from green to amber
//! to red with the frame time, draws the frame times of the last seconds, and fades in and out.
//! Every motion is timed by the clock, not by frames.
//!
//! The pictures are made on the CPU, with alpha, only when something in them changes (the menu
//! every frame while something in it moves; the pill a few times a second at most). On the card
//! the swap chain's buffer only ever sees copies, as the layer's other overlays do: the part
//! under the picture is copied into a buffer of ours, a compute shader blends the picture over
//! it there (the fades and the sheen are its constants), and the part is copied back. Pictures
//! go up through upload buffers the card is known to be done with (a fence of ours). If any
//! part of that cannot be had (no font, a swap chain format it does not blend, no pipeline),
//! the menu goes back to its dot letters (`menu.rs`) for the rest of the run.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, CLIP_DEFAULT_PRECIS, CreateCompatibleDC, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH,
    DeleteDC, DeleteObject, FF_SWISS, FIXED, FW_NORMAL, FW_SEMIBOLD, GDI_ERROR, GGI_MARK_NONEXISTING_GLYPHS,
    GGO_GRAY8_BITMAP, GLYPHMETRICS, GetGlyphIndicesW, GetGlyphOutlineW, HDC, HFONT, HGDIOBJ, MAT2, OUT_TT_PRECIS,
    SelectObject,
};
use windows::core::{PCWSTR, s, w};

use crate::host::{Host, HostList, transition};

/// Lines of the list shown at once, section headings included.
pub(super) const SLOTS: usize = 20;

/// A line of the list.
pub(super) enum Line {
    /// The heading of a group of settings.
    Heading(&'static str),
    /// A setting: its name, the value shown, changed since the start, applied at once, and
    /// (`Some`) on or off where its values are ON and OFF (drawn as a switch).
    Setting { label: &'static str, value: String, changed: bool, live: bool, switch: Option<bool> },
    /// A line Enter runs.
    Action { text: &'static str },
    /// A key binding: its action and its keys (`A, B`).
    Keys { label: &'static str, keys: String },
    /// A save that can be imported.
    Save { name: String },
    /// A word where the list has nothing.
    Info(&'static str),
}

/// A key and what it does, for the hints under the list (`plain`: the key in letters, for a
/// font without arrows).
pub(super) struct Key {
    pub(super) symbol: &'static str,
    pub(super) plain: &'static str,
    pub(super) does: &'static str,
}

/// What the menu shows.
pub(super) struct View {
    /// Which list: under the product's name.
    pub(super) place: &'static str,
    pub(super) keys: &'static [Key],
    /// Every line of the list; [`SLOTS`] of them around the one picked are shown.
    pub(super) lines: Vec<Line>,
    pub(super) picked: usize,
    /// What the line picked does (blank lines: nothing to say).
    pub(super) about: [&'static str; 3],
    /// The note under it, and whether it is news (else the standing legend).
    pub(super) note: String,
    pub(super) status: bool,
    pub(super) link: &'static str,
    /// What picking each line picks (the menu's row, binding or save; `None`: a heading or a
    /// word, not picked).
    pub(super) targets: Vec<Option<usize>>,
    /// The first line shown where the wheel scrolled the list (`None`: about the line picked).
    pub(super) first: Option<usize>,
}

impl View {
    /// The lines shown: where the wheel scrolled them, else the one picked in the middle, but at
    /// the ends.
    pub(super) fn window(&self) -> std::ops::Range<usize> {
        let total = self.lines.len();
        let most = total.saturating_sub(SLOTS);
        let first = self.first.unwrap_or_else(|| self.picked.saturating_sub(SLOTS / 2)).min(most);
        first..(first + SLOTS).min(total)
    }
}

/// Where the mouse is over the menu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Hit {
    /// Off the panel.
    Away,
    /// On the panel, not on a line.
    Panel,
    /// On line `0` of the view, not on its value.
    Line(usize),
    /// On the value of a setting on line `0`: its left half (-1, ‹) or its right (+1, ›).
    Value(usize, isize),
    /// On the switch of a setting on line `0`.
    Switch(usize),
}

impl Hit {
    /// The line it is on, if any.
    pub(super) fn line(self) -> Option<usize> {
        match self {
            Hit::Line(l) | Hit::Value(l, _) | Hit::Switch(l) => Some(l),
            Hit::Away | Hit::Panel => None,
        }
    }
}

/// Where the menu's picture was put last, and where its lines and values were in it: what the
/// mouse is matched against.
struct Layout {
    /// Its top left corner in the swap chain's buffer, and the buffer's size.
    origin: (f32, f32),
    size: (f32, f32),
    u: f32,
    /// The first line shown (a fraction while scrolling), and how many lines.
    scroll: f32,
    lines: usize,
    /// Each setting's value drawn: its line, its left and right in the picture, a switch.
    values: Vec<(usize, f32, f32, bool)>,
}

/// The frame rate for the pill: tenths of a frame a second, and frames shown for each rendered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Rate {
    pub(super) tenths: u32,
    pub(super) per: u32,
}

/// What a frame shows.
pub(super) struct Frame<'a> {
    /// The menu is open.
    pub(super) open: bool,
    /// The rate for the pill, if it is wanted (the menu closed).
    pub(super) rate: Option<Rate>,
    /// Something the menu shows changed since it was last drawn.
    pub(super) changed: bool,
    /// What the menu shows, made when it is drawn again.
    pub(super) view: &'a dyn Fn() -> View,
}

// ---------------------------------------------------------------------------------------------
// Colours (sRGB, straight alpha), sizes (pixels of a 1080-line picture) and times (seconds).

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Rgba(f32, f32, f32, f32);

const fn rgb(r: u8, g: u8, b: u8, a: f32) -> Rgba {
    Rgba(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a)
}

impl Rgba {
    fn faded(self, by: f32) -> Rgba {
        Rgba(self.0, self.1, self.2, self.3 * by)
    }
}

fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    Rgba(lerp(a.0, b.0, t), lerp(a.1, b.1, t), lerp(a.2, b.2, t), lerp(a.3, b.3, t))
}

/// The one accent colour.
const ACCENT: Rgba = rgb(64, 156, 255, 1.0);
const PANEL: Rgba = rgb(14, 16, 21, 0.84);
const SHADE: Rgba = rgb(0, 0, 0, 0.42);
const EDGE: Rgba = rgb(255, 255, 255, 0.10);
const FAINT: Rgba = rgb(255, 255, 255, 0.08);
const HIGHLIGHT: Rgba = rgb(64, 156, 255, 0.20);
const CARD: Rgba = rgb(255, 255, 255, 0.05);
const KEYCAP: Rgba = rgb(255, 255, 255, 0.11);
const KEYCAP_EDGE: Rgba = rgb(255, 255, 255, 0.10);
const TAG_EDGE: Rgba = rgb(255, 255, 255, 0.24);
const TRACK: Rgba = rgb(255, 255, 255, 0.06);
const THUMB: Rgba = rgb(255, 255, 255, 0.30);
const SWITCH_OFF: Rgba = rgb(255, 255, 255, 0.16);
const KNOB_OFF: Rgba = rgb(200, 206, 216, 1.0);
const TEXT: Rgba = rgb(242, 244, 248, 1.0);
const VALUE: Rgba = rgb(226, 230, 237, 1.0);
const DIM: Rgba = rgb(192, 198, 209, 1.0);
const MUTED: Rgba = rgb(136, 145, 160, 1.0);
const FAR: Rgba = rgb(255, 255, 255, 0.34);
const PILL: Rgba = rgb(14, 16, 21, 0.74);
const BAR: Rgba = rgb(255, 255, 255, 0.18);
/// The pill's colours by frame time: smooth (60 a second and more), fair (30), slow (20 and less).
const GOOD: Rgba = rgb(48, 209, 88, 1.0);
const FAIR: Rgba = rgb(255, 184, 0, 1.0);
const SLOW: Rgba = rgb(255, 69, 58, 1.0);

const PANEL_W: f32 = 820.0;
const PANEL_H: f32 = 766.0;
/// Room around the panel for its shadow.
const MARGIN: f32 = 36.0;
/// From the panel's side to the highlight of a line, and from that to its text.
const PAD: f32 = 28.0;
const INSET: f32 = 14.0;
const RADIUS: f32 = 16.0;
const SLOT: f32 = 25.0;
const LIST_TOP: f32 = 88.0;
const CARD_TOP: f32 = 600.0;
const CARD_H: f32 = 74.0;
const NOTE_MID: f32 = 692.0;
const FOOT_LINE: f32 = 712.0;
const KEYS_MID: f32 = 739.0;
/// The accent line along the panel's top.
const STRIP: f32 = 3.0;
/// Room at the right of a setting for its marks (`*`, `LIVE`).
const MARK: f32 = 60.0;
/// The chevrons around a value.
const CHEVRON_H: f32 = 9.0;
const CHEVRON_W: f32 = CHEVRON_H * 0.5;
/// A switch.
const SWITCH_W: f32 = 36.0;
const SWITCH_H: f32 = 20.0;
/// The pill: height, and room around it for its shadow; from the picture's corner.
const PILL_H: f32 = 34.0;
const PILL_MARGIN: f32 = 12.0;
const PILL_EDGE: f32 = 18.0;
/// Its graph of frame times.
const GRAPH_W: f32 = 56.0;
const GRAPH_H: f32 = 15.0;

/// The panel coming in (fade, and up from this far) and going (fade, and down this far).
const OPEN_S: f32 = 0.18;
const OPEN_RISE: f32 = 18.0;
const CLOSE_S: f32 = 0.14;
const CLOSE_DROP: f32 = 10.0;
/// The highlight's glide, the list's scroll, a value's change.
const GLIDE_S: f32 = 0.13;
const SCROLL_S: f32 = 0.18;
const VALUE_S: f32 = 0.18;
const VALUE_SLIDE: f32 = 14.0;
/// Lines coming in: each this much after the one above, taking this long, from this far left.
const STAGGER_S: f32 = 0.018;
const ENTER_S: f32 = 0.22;
const ENTER_SLIDE: f32 = 14.0;
/// The sheen along the accent line: once every period, crossing in the sweep's time.
const SHEEN_PERIOD_S: f32 = 4.5;
const SHEEN_SWEEP_S: f32 = 1.3;
const SHEEN_W: f32 = 70.0;
/// The pill coming in (down from above this far) and going.
const PILL_IN_S: f32 = 0.25;
const PILL_OUT_S: f32 = 0.2;
const PILL_SLIDE: f32 = 10.0;
/// How fast the numbers shown follow the rate measured (the time to two thirds of the way).
const RATE_EASE_S: f64 = 0.3;
/// The pill is made again at most this often.
const PILL_EVERY_S: f32 = 1.0 / 20.0;
/// The graph: the longest frame of each of these spans, so many of them.
const BIN_S: f32 = 0.2;
const BINS: usize = 24;

/// Pixels of the picture for one of a 1080-line one: by its height (not below 0.75, for letters
/// that can be read, where the panel still fits), unless the panel would not fit across.
pub(super) fn scale(width: u32, height: u32) -> f32 {
    let (width, height) = (width as f32, height as f32);
    let fits = (height / (PANEL_H + 2.0 * MARGIN)).min(width / (PANEL_W + 2.0 * MARGIN + 24.0));
    let u = (height / 1080.0).max(0.75).min(fits);
    (u.max(0.5) * 100.0).round() / 100.0
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Seconds from `at` to `now`.
fn since(at: Instant, now: Instant) -> f32 {
    now.saturating_duration_since(at).as_secs_f32()
}

/// Fast, then settling (`t` from 0 to 1).
fn ease_out(t: f32) -> f32 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

/// Slow, then fast.
fn ease_in(t: f32) -> f32 {
    t.clamp(0.0, 1.0).powi(3)
}

fn ease_in_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) / 2.0 }
}

/// A moment long enough ago that every motion started then has ended.
fn long_ago(now: Instant) -> Instant {
    now.checked_sub(Duration::from_secs(30)).unwrap_or(now)
}

// ---------------------------------------------------------------------------------------------
// A picture: premultiplied RGBA, top row first.

#[derive(Clone)]
pub(super) struct Canvas {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<[u8; 4]>,
    /// What is drawn is this much of itself (a line coming in).
    alpha: f32,
    /// What is drawn lands only within (left, top, right, bottom).
    clip: [usize; 4],
}

/// The distance from (`px`, `py`) to the edge of a box with corners of radius `r` (negative
/// inside).
fn distance([x0, y0, x1, y1]: [f32; 4], r: f32, px: f32, py: f32) -> f32 {
    let qx = (px - (x0 + x1) / 2.0).abs() - ((x1 - x0) / 2.0 - r);
    let qy = (py - (y0 + y1) / 2.0).abs() - ((y1 - y0) / 2.0 - r);
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
}

/// The distance from `p` to the segment from `a` to `b`.
fn segment(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy).max(1e-6)).clamp(0.0, 1.0);
    (p.0 - a.0 - dx * t).hypot(p.1 - a.1 - dy * t)
}

fn smoothstep(from: f32, to: f32, x: f32) -> f32 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Canvas {
    fn new(width: usize, height: usize) -> Canvas {
        Canvas { width, height, pixels: vec![[0; 4]; width * height], alpha: 1.0, clip: [0, 0, width, height] }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.pixels.len() as u64 * 4
    }

    /// Draws only within `b` (and the clip there was) until the clip returned is put back.
    fn clip_to(&mut self, [x0, y0, x1, y1]: [f32; 4]) -> [usize; 4] {
        let old = self.clip;
        let at = |v: f32, n: usize| (v.max(0.0) as usize).min(n);
        self.clip = [
            old[0].max(at(x0.floor(), self.width)),
            old[1].max(at(y0.floor(), self.height)),
            old[2].min(at(x1.ceil(), self.width)),
            old[3].min(at(y1.ceil(), self.height)),
        ];
        old
    }

    /// `c` over the pixel, `cover` of it.
    #[inline]
    fn put(&mut self, x: usize, y: usize, c: Rgba, cover: f32) {
        let a = c.3 * cover * self.alpha;
        if a <= 0.0 || x < self.clip[0] || y < self.clip[1] || x >= self.clip[2] || y >= self.clip[3] {
            return;
        }
        let p = &mut self.pixels[y * self.width + x];
        let keep = 1.0 - a;
        let mix = |old: u8, new: f32| (new * 255.0 + f32::from(old) * keep + 0.5) as u8;
        *p = [mix(p[0], c.0 * a), mix(p[1], c.1 * a), mix(p[2], c.2 * a), mix(p[3], a)];
    }

    /// Paints box `b` (left, top, right, bottom) with corners of radius `r`: each pixel `cover`
    /// of `c`, from its distance to the box's edge and its centre. The cover is `inner` wherever
    /// that distance is below `-reach`, and nothing beyond `reach`.
    fn paint(&mut self, b: [f32; 4], r: f32, reach: f32, inner: f32, c: Rgba, cover: impl Fn(f32, f32, f32) -> f32) {
        let [x0, y0, x1, y1] = b;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let r = r.min((x1 - x0) / 2.0).min((y1 - y0) / 2.0).max(0.0);
        let clip = |v: f32, n: usize| (v.max(0.0) as usize).min(n);
        let (bx0, bx1) = (clip((x0 - reach).floor(), self.width), clip((x1 + reach).ceil(), self.width));
        let (by0, by1) = (clip((y0 - reach).floor(), self.height), clip((y1 + reach).ceil(), self.height));
        let mx0 = clip((x0 + reach).ceil(), self.width).clamp(bx0, bx1);
        let mx1 = clip((x1 - reach).floor(), self.width).clamp(mx0, bx1);
        for y in by0..by1 {
            let py = y as f32 + 0.5;
            // Away from the corners and the top and bottom, the middle is all `inner`.
            let middle = py >= y0 + r + reach && py <= y1 - r - reach && mx0 < mx1;
            let (left, right) = if middle { (mx0, mx1) } else { (bx1, bx1) };
            for x in (bx0..left).chain(right..bx1) {
                let px = x as f32 + 0.5;
                let k = cover(distance(b, r, px, py), px, py);
                self.put(x, y, c, k);
            }
            if middle && inner > 0.0 {
                for x in mx0..mx1 {
                    self.put(x, y, c, inner);
                }
            }
        }
    }

    /// A filled box with corners of radius `r`, its edge smoothed.
    fn fill(&mut self, b: [f32; 4], r: f32, c: Rgba) {
        self.paint(b, r, 1.0, 1.0, c, |d, _, _| (0.5 - d).clamp(0.0, 1.0));
    }

    /// The edge of a box, `t` wide, inside it.
    fn ring(&mut self, b: [f32; 4], r: f32, t: f32, c: Rgba) {
        self.paint(b, r, t + 1.0, 0.0, c, move |d, _, _| (0.5 - d).clamp(0.0, 1.0) - (0.5 - d - t).clamp(0.0, 1.0));
    }

    /// The soft shadow of box `b`, `drop` below it, `blur` wide; none under the box itself.
    fn shadow(&mut self, b: [f32; 4], r: f32, drop: f32, blur: f32, c: Rgba) {
        let cast = [b[0], b[1] + drop, b[2], b[3] + drop];
        let r = r.min((b[2] - b[0]) / 2.0).min((b[3] - b[1]) / 2.0).max(0.0);
        self.paint(b, r, drop + blur, 0.0, c, move |d, px, py| {
            (1.0 - smoothstep(-blur, blur, distance(cast, r, px, py))) * (d + 0.5).clamp(0.0, 1.0)
        });
    }

    /// The top `height` of box `b` (its rounded corners kept) in `c`.
    fn cap_strip(&mut self, b: [f32; 4], r: f32, height: f32, c: Rgba) {
        let [x0, y0, x1, _] = b;
        let r = r.min((b[2] - b[0]) / 2.0).min((b[3] - b[1]) / 2.0).max(0.0);
        let rows = (y0.floor().max(0.0) as usize)..((y0 + height).ceil() as usize + 1).min(self.height);
        for y in rows {
            let py = y as f32 + 0.5;
            let v = (y0 + height - py + 0.5).clamp(0.0, 1.0);
            if v <= 0.0 {
                continue;
            }
            for x in (x0.floor().max(0.0) as usize)..(x1.ceil() as usize).min(self.width) {
                let k = (0.5 - distance(b, r, x as f32 + 0.5, py)).clamp(0.0, 1.0) * v;
                self.put(x, y, c, k);
            }
        }
    }

    /// A chevron pointing left (`dir` -1) or right (1), centred on (`cx`, `cy`), `h` tall, its
    /// strokes `t` wide.
    fn chevron(&mut self, cx: f32, cy: f32, h: f32, dir: f32, t: f32, c: Rgba) {
        let w = h * 0.5;
        let tip = (cx + dir * w / 2.0, cy);
        let (a, b) = ((cx - dir * w / 2.0, cy - h / 2.0), (cx - dir * w / 2.0, cy + h / 2.0));
        let reach = t / 2.0 + 1.0;
        let clip = |v: f32, n: usize| (v.max(0.0) as usize).min(n);
        for y in clip((cy - h / 2.0 - reach).floor(), self.height)..clip((cy + h / 2.0 + reach).ceil(), self.height) {
            for x in clip((cx - w / 2.0 - reach).floor(), self.width)..clip((cx + w / 2.0 + reach).ceil(), self.width) {
                let p = (x as f32 + 0.5, y as f32 + 0.5);
                let d = segment(p, a, tip).min(segment(p, tip, b));
                self.put(x, y, c, (t / 2.0 + 0.5 - d).clamp(0.0, 1.0));
            }
        }
    }

    /// A glyph with its origin at `x` and its baseline at `baseline`.
    fn glyph(&mut self, g: &Glyph, x: i32, baseline: i32, c: Rgba) {
        let top = baseline - g.top;
        for gy in 0..g.height {
            let y = top + gy as i32;
            if y < 0 || y as usize >= self.height {
                continue;
            }
            for gx in 0..g.width {
                let v = g.cover[gy * g.width + gx];
                let x = x + gx as i32;
                if v == 0 || x < 0 {
                    continue;
                }
                self.put(x as usize, y as usize, c, f32::from(v) / 255.0);
            }
        }
    }

    /// `layer` over this picture with its top left corner at (`x0`, `y0`), each of its rows
    /// `mask` of itself.
    fn over(&mut self, layer: &Canvas, x0: usize, y0: usize, mask: impl Fn(usize) -> f32) {
        for ly in 0..layer.height {
            let y = y0 + ly;
            if y >= self.height {
                break;
            }
            let m = mask(ly);
            if m <= 0.0 {
                continue;
            }
            for lx in 0..layer.width.min(self.width.saturating_sub(x0)) {
                let s = layer.pixels[ly * layer.width + lx];
                if s[3] == 0 {
                    continue;
                }
                let keep = 1.0 - f32::from(s[3]) / 255.0 * m;
                let p = &mut self.pixels[y * self.width + x0 + lx];
                let mix = |new: u8, old: u8| (f32::from(new) * m + f32::from(old) * keep + 0.5) as u8;
                *p = [mix(s[0], p[0]), mix(s[1], p[1]), mix(s[2], p[2]), mix(s[3], p[3])];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Letters: Segoe UI's glyphs, as GDI draws them (grey levels), kept once made.

#[derive(Clone, Copy)]
enum F {
    Title,
    Sub,
    Section,
    Label,
    Value,
    Small,
    Key,
    Big,
    Unit,
}

/// Each face's size (pixels of a 1080-line picture) and weight, in the order of [`F`].
const FACES: [(f32, u32); 9] = [
    (26.0, FW_SEMIBOLD.0),
    (12.5, FW_SEMIBOLD.0),
    (11.5, FW_SEMIBOLD.0),
    (15.0, FW_NORMAL.0),
    (15.0, FW_SEMIBOLD.0),
    (12.5, FW_NORMAL.0),
    (11.5, FW_SEMIBOLD.0),
    (17.0, FW_SEMIBOLD.0),
    (11.0, FW_SEMIBOLD.0),
];

struct Glyph {
    width: usize,
    height: usize,
    left: i32,
    /// From the baseline up to its top row.
    top: i32,
    advance: f32,
    /// 0 to 255, a row after another.
    cover: Vec<u8>,
}

struct Face {
    font: HFONT,
    /// The height of a capital.
    cap: f32,
    /// `None`: the font has no such glyph.
    glyphs: HashMap<char, Option<Glyph>>,
}

/// The faces. Their glyphs are made in a memory DC of the thread that wants them, let go at
/// once (a DC is not to be shared between threads; the presenting thread may change).
pub(super) struct Type {
    faces: Vec<Face>,
}

impl Drop for Type {
    fn drop(&mut self) {
        // SAFETY: our own fonts, no longer used (no DC holds them).
        unsafe {
            for face in &self.faces {
                let _ = DeleteObject(HGDIOBJ(face.font.0));
            }
        }
    }
}

/// The glyph of `unit` in the font selected into `dc`.
fn outline(dc: HDC, unit: u16) -> Option<Glyph> {
    let mut index = 0u16;
    let text = [unit, 0];
    let one = FIXED { fract: 0, value: 1 };
    let zero = FIXED { fract: 0, value: 0 };
    let identity = MAT2 { eM11: one, eM12: zero, eM21: zero, eM22: one };
    let mut gm = GLYPHMETRICS::default();
    // SAFETY: our DC; a terminated text of one; buffers of the sizes given.
    unsafe {
        let found = GetGlyphIndicesW(dc, PCWSTR(text.as_ptr()), 1, &mut index, GGI_MARK_NONEXISTING_GLYPHS);
        if found == GDI_ERROR as u32 || index == 0xFFFF {
            return None;
        }
        let size = GetGlyphOutlineW(dc, u32::from(unit), GGO_GRAY8_BITMAP, &mut gm, 0, None, &identity);
        if size == GDI_ERROR as u32 {
            return None;
        }
        let mut bits = vec![0u8; size as usize];
        if size > 0
            && GetGlyphOutlineW(dc, u32::from(unit), GGO_GRAY8_BITMAP, &mut gm, size, Some(bits.as_mut_ptr().cast()), &identity)
                == GDI_ERROR as u32
        {
            return None;
        }
        let (width, height) = if size > 0 { (gm.gmBlackBoxX as usize, gm.gmBlackBoxY as usize) } else { (0, 0) };
        // Rows of whole double words, 65 levels; a little fuller, for light letters on dark.
        let pitch = width.next_multiple_of(4);
        let mut cover = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let v = f32::from(bits.get(y * pitch + x).copied().unwrap_or(0).min(64)) / 64.0;
                cover.push((v.powf(0.85) * 255.0).round() as u8);
            }
        }
        Some(Glyph { width, height, left: gm.gmptGlyphOrigin.x, top: gm.gmptGlyphOrigin.y, advance: f32::from(gm.gmCellIncX), cover })
    }
}

impl Type {
    /// The faces at `u` ([`scale`]); `None` without the font.
    pub(super) fn new(u: f32) -> Option<Type> {
        // SAFETY: fonts of our own, let go in `drop`.
        let mut ty = unsafe {
            let mut ty = Type { faces: Vec::new() };
            for &(px, weight) in &FACES {
                let font = CreateFontW(
                    -((px * u).round().max(8.0) as i32),
                    0,
                    0,
                    0,
                    weight as i32,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_TT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    ANTIALIASED_QUALITY,
                    u32::from(DEFAULT_PITCH.0 | FF_SWISS.0),
                    w!("Segoe UI"),
                );
                if font.0.is_null() {
                    return None;
                }
                ty.faces.push(Face { font, cap: px * u * 0.7, glyphs: HashMap::new() });
            }
            ty
        };
        for i in 0..ty.faces.len() {
            if let Some(top) = ty.glyph_at(i, 'H').map(|g| g.top) {
                ty.faces[i].cap = top as f32;
            }
        }
        // Letters, at least: else there is no font to write with.
        ty.glyph(F::Label, 'A')?;
        Some(ty)
    }

    fn glyph_at(&mut self, face: usize, c: char) -> Option<&Glyph> {
        let font = self.faces[face].font;
        self.faces[face]
            .glyphs
            .entry(c)
            .or_insert_with(|| {
                let unit = u16::try_from(u32::from(c)).ok()?;
                // SAFETY: a memory DC of this thread with our font in it, its own font put back
                // before it is let go.
                unsafe {
                    let dc = CreateCompatibleDC(None);
                    if dc.0.is_null() {
                        return None;
                    }
                    let old = SelectObject(dc, HGDIOBJ(font.0));
                    let glyph = outline(dc, unit);
                    SelectObject(dc, old);
                    let _ = DeleteDC(dc);
                    glyph
                }
            })
            .as_ref()
    }

    fn glyph(&mut self, f: F, c: char) -> Option<&Glyph> {
        self.glyph_at(f as usize, c)
    }

    fn cap(&self, f: F) -> f32 {
        self.faces[f as usize].cap
    }

    /// `c`, or a plain letter for it if the font does not have it.
    fn resolve(&mut self, f: F, c: char) -> char {
        if c == ' ' || self.glyph(f, c).is_some() {
            return c;
        }
        let plain = match c {
            '‹' | '←' => '<',
            '›' | '→' => '>',
            '↑' => '^',
            '↓' => 'v',
            '·' | '•' => '-',
            '…' => '.',
            '×' => 'x',
            _ => '?',
        };
        if self.glyph(f, plain).is_some() { plain } else { ' ' }
    }

    fn advance(&mut self, f: F, c: char) -> f32 {
        let c = self.resolve(f, c);
        // A space a pixel wider than GDI's: words in capitals ran together at small sizes.
        let wider = if c == ' ' { (self.cap(f) * 0.12).round().max(1.0) } else { 0.0 };
        match self.glyph(f, c) {
            Some(g) => g.advance + wider,
            None => (self.cap(f) * 0.38).round() + wider,
        }
    }

    fn measure(&mut self, f: F, s: &str, track: f32) -> f32 {
        let track = track.round();
        let (mut width, mut n) = (0.0, 0usize);
        for c in s.chars() {
            width += self.advance(f, c);
            n += 1;
        }
        width + track * n.saturating_sub(1) as f32
    }

    /// The font has every letter of `s`.
    fn has(&mut self, f: F, s: &str) -> bool {
        s.chars().all(|c| c == ' ' || self.glyph(f, c).is_some())
    }
}

/// Writes `s` from `x` on `baseline`, `track` apart; where it ends.
#[allow(clippy::too_many_arguments)]
fn text(cv: &mut Canvas, ty: &mut Type, f: F, x: f32, baseline: f32, s: &str, c: Rgba, track: f32) -> f32 {
    // Whole pixels: the advances are, and letters land on the same grid at every size.
    let (mut pen, track) = (x.round(), track.round());
    let base = baseline.round() as i32;
    for (i, ch) in s.chars().enumerate() {
        if i > 0 {
            pen += track;
        }
        let ch = ty.resolve(f, ch);
        let advance = ty.advance(f, ch);
        if let Some(g) = ty.glyph(f, ch) {
            cv.glyph(g, (pen + g.left as f32).round() as i32, base, c);
        }
        pen += advance;
    }
    pen
}

/// `s`, cut with an ellipsis to fit in `room`.
fn fit(ty: &mut Type, f: F, s: &str, track: f32, room: f32) -> String {
    if ty.measure(f, s, track) <= room {
        return s.to_owned();
    }
    let mut kept: Vec<char> = s.chars().collect();
    while kept.pop().is_some() {
        let cut = format!("{}…", kept.iter().collect::<String>().trim_end());
        if ty.measure(f, &cut, track) <= room {
            return cut;
        }
    }
    String::new()
}

/// A key's cap, its right side at `right`; its width.
fn keycap(cv: &mut Canvas, ty: &mut Type, u: f32, s: &str, right: f32, mid: f32) -> f32 {
    let (w, h) = (ty.measure(F::Key, s, 0.4 * u) + 14.0 * u, 19.0 * u);
    let b = [right - w, mid - h / 2.0, right, mid + h / 2.0];
    cv.fill(b, 5.0 * u, KEYCAP);
    cv.ring(b, 5.0 * u, u.max(1.0), KEYCAP_EDGE);
    text(cv, ty, F::Key, right - w + 7.0 * u, (mid + ty.cap(F::Key) / 2.0).round(), s, TEXT, 0.4 * u);
    w
}

/// A switch, its right side at `right`, `on` from 0 (off) to 1 (on); its left side.
fn switch(cv: &mut Canvas, u: f32, right: f32, mid: f32, on: f32) -> f32 {
    let (w, h) = (SWITCH_W * u, SWITCH_H * u);
    let track = [right - w, mid - h / 2.0, right, mid + h / 2.0];
    cv.fill(track, h / 2.0, mix(SWITCH_OFF, ACCENT, on));
    let r = h / 2.0 - 3.0 * u;
    let cx = track[0] + h / 2.0 + on * (w - h);
    cv.fill([cx - r, mid - r, cx + r, mid + r], r, mix(KNOB_OFF, TEXT, on));
    track[0]
}

// ---------------------------------------------------------------------------------------------
// The menu's picture, and what moves in it.

/// A value easing from one place to another.
#[derive(Clone, Copy)]
struct Glide {
    from: f32,
    to: f32,
    at: Instant,
    length: f32,
}

impl Glide {
    fn still(to: f32, now: Instant, length: f32) -> Glide {
        Glide { from: to, to, at: now, length }
    }

    fn now(&self, now: Instant) -> f32 {
        lerp(self.from, self.to, ease_out(since(self.at, now) / self.length))
    }

    fn moving(&self, now: Instant) -> bool {
        self.from != self.to && since(self.at, now) < self.length
    }

    /// Off from where it is now towards `to` (at once there, from further than `snap`).
    fn aim(&mut self, to: f32, now: Instant, snap: f32) {
        if to == self.to {
            return;
        }
        let here = self.now(now);
        *self = if (to - here).abs() > snap { Glide::still(to, now, self.length) } else { Glide { from: here, to, at: now, length: self.length } };
    }
}

/// A setting's value changed with Left/Right (or Enter): what it was, and which way.
pub(super) struct Moved {
    label: &'static str,
    old: String,
    dir: f32,
    at: Instant,
}

/// What moves in the menu.
struct MenuMotion {
    /// The list it moves in: another list comes in afresh.
    place: &'static str,
    /// The highlight, and the first line shown, in lines.
    picked: Glide,
    scroll: Glide,
    moved: Option<Moved>,
    /// When the list came in (its lines one after another).
    entered: Instant,
}

impl MenuMotion {
    fn new(view: &View, now: Instant, calm: bool) -> MenuMotion {
        MenuMotion {
            place: view.place,
            picked: Glide::still(view.picked as f32, now, GLIDE_S),
            scroll: Glide::still(view.window().start as f32, now, SCROLL_S),
            moved: None,
            entered: if calm { long_ago(now) } else { now },
        }
    }

    fn aim(&mut self, view: &View, now: Instant, calm: bool) {
        if view.place != self.place {
            *self = MenuMotion::new(view, now, calm);
            return;
        }
        let snap = if calm { 0.0 } else { SLOTS as f32 };
        self.picked.aim(view.picked as f32, now, snap);
        self.scroll.aim(view.window().start as f32, now, snap);
    }

    fn moving(&self, now: Instant) -> bool {
        self.picked.moving(now)
            || self.scroll.moving(now)
            || self.moved.as_ref().is_some_and(|m| since(m.at, now) < VALUE_S)
            || since(self.entered, now) < STAGGER_S * SLOTS as f32 + ENTER_S
    }
}

/// Its size in pixels at `u`.
fn menu_size(u: f32) -> (usize, usize) {
    (((PANEL_W + 2.0 * MARGIN) * u).ceil() as usize, ((PANEL_H + 2.0 * MARGIN) * u).ceil() as usize)
}

/// What every view of the menu shares: shadow, panel, edges, the product's name.
fn menu_base(ty: &mut Type, u: f32) -> Canvas {
    let (width, height) = menu_size(u);
    let mut cv = Canvas::new(width, height);
    let o = (MARGIN * u).round();
    let panel = [o, o, o + PANEL_W * u, o + PANEL_H * u];
    let r = RADIUS * u;
    cv.shadow(panel, r, 10.0 * u, 26.0 * u, SHADE);
    cv.fill(panel, r, PANEL);
    cv.ring(panel, r, u.max(1.0), EDGE);
    cv.cap_strip(panel, r, STRIP * u, ACCENT);
    for y in [LIST_TOP - 8.0, FOOT_LINE] {
        let y = (o + y * u).round();
        cv.fill([o + PAD * u, y, o + (PANEL_W - PAD) * u, y + u.max(1.0).round()], 0.0, FAINT);
    }
    let baseline = o + 24.0 * u + ty.cap(F::Title);
    text(&mut cv, ty, F::Title, o + (PAD + INSET) * u, baseline, crate::brand::window_title(), TEXT, 0.0);
    cv
}

/// The menu as `view` has it, settled (nothing moving); `base` keeps what every view shares.
#[cfg(test)]
pub(super) fn menu_picture(view: &View, ty: &mut Type, u: f32, base: &mut Option<Canvas>) -> Canvas {
    let now = Instant::now();
    menu_frame(view, ty, u, base, &MenuMotion::new(view, now, true), now).0
}

/// The menu as `view` has it, with what moves where it is at `now`; and where each setting's
/// value is in it (its line, left, right, a switch).
fn menu_frame(view: &View, ty: &mut Type, u: f32, base: &mut Option<Canvas>, m: &MenuMotion, now: Instant) -> (Canvas, Vec<(usize, f32, f32, bool)>) {
    let mut cv = base.get_or_insert_with(|| menu_base(ty, u)).clone();
    let o = (MARGIN * u).round();
    let at = |x: f32| o + x * u;
    let (tx0, tx1) = (at(PAD + INSET), at(PANEL_W - PAD - INSET));
    let (left, right) = (at(PAD), at(PANEL_W - PAD));

    // Under the product's name: the layer's, and which list this is; the link at the right.
    let sub = (o + 24.0 * u + ty.cap(F::Title) + 22.0 * u).round();
    let mut x = text(&mut cv, ty, F::Sub, tx0, sub, crate::brand::LAYER_NAME, ACCENT, 0.4 * u);
    x = text(&mut cv, ty, F::Sub, x + 9.0 * u, sub, "·", MUTED, 0.0);
    text(&mut cv, ty, F::Sub, x + 9.0 * u, sub, view.place, MUTED, 1.1 * u);
    let link = ty.measure(F::Small, view.link, 0.4 * u);
    text(&mut cv, ty, F::Small, tx1 - link, sub, view.link, FAR, 0.4 * u);

    // The list, in a picture of its own: it scrolls, and fades at the edges it scrolls from.
    let slot = SLOT * u;
    let top = (o + LIST_TOP * u).round();
    let (lw, lh) = ((right - left).round() as usize, (SLOTS as f32 * slot).round() as usize);
    let mut layer = Canvas::new(lw, lh);
    let scroll = m.scroll.now(now);
    let picked = m.picked.now(now);
    let entered = since(m.entered, now);
    // Each line comes in after the one above it.
    let enter = |k: f32| ease_out((entered - STAGGER_S * k.max(0.0)) / ENTER_S);
    let moved = m.moved.as_ref().map(|mv| (mv, ease_out(since(mv.at, now) / VALUE_S)));
    {
        let y = (picked - scroll) * slot;
        let e = enter(picked - scroll);
        let dx = (1.0 - e) * ENTER_SLIDE * u;
        layer.alpha = e;
        layer.fill([dx, y + u, lw as f32 + dx, y + slot - u], 7.0 * u, HIGHLIGHT);
        layer.fill([dx, y + 6.0 * u, dx + 3.0 * u, y + slot - 6.0 * u], 1.5 * u, ACCENT);
    }
    let first = (scroll.floor() as usize).saturating_sub(1);
    let last = ((scroll + SLOTS as f32).ceil() as usize + 1).min(view.lines.len());
    let mut values = Vec::new();
    for i in first..last {
        let k = i as f32 - scroll;
        let y = k * slot;
        if y <= -slot || y >= lh as f32 {
            continue;
        }
        let e = enter(k);
        if e <= 0.0 {
            continue;
        }
        layer.alpha = e;
        let dx = (1.0 - e) * ENTER_SLIDE * u;
        // As near the highlight as it is, the line's letters light up.
        let near = (1.0 - (i as f32 - picked).abs()).clamp(0.0, 1.0);
        let value = row(&mut layer, ty, u, &view.lines[i], near, (dx + INSET * u, lw as f32 - INSET * u + dx), (y, y + slot), moved);
        if let Some((x0, x1, switch)) = value {
            values.push((i, x0 + left.round(), x1 + left.round(), switch));
        }
    }
    layer.alpha = 1.0;
    let fade = 16.0 * u;
    let most = view.lines.len().saturating_sub(SLOTS) as f32;
    let (from_above, from_below) = (scroll > 0.01, scroll < most - 0.01);
    cv.over(&layer, left.round() as usize, top as usize, |y| {
        let y = y as f32 + 0.5;
        let mut k = 1.0;
        if from_above {
            k *= (y / fade).clamp(0.0, 1.0);
        }
        if from_below {
            k *= ((lh as f32 - y) / fade).clamp(0.0, 1.0);
        }
        k
    });
    let total = view.lines.len();
    if total > SLOTS {
        let height = SLOTS as f32 * slot;
        let x = right + 9.0 * u;
        cv.fill([x, top, x + 3.0 * u, top + height], 1.5 * u, TRACK);
        let thumb = (height * SLOTS as f32 / total as f32).max(24.0 * u);
        let y = top + (height - thumb) * (scroll / (total - SLOTS) as f32).clamp(0.0, 1.0);
        cv.fill([x, y, x + 3.0 * u, y + thumb], 1.5 * u, THUMB);
    }

    // What the line picked does.
    if view.about.iter().any(|l| !l.is_empty()) {
        let card = [left, o + CARD_TOP * u, right, o + (CARD_TOP + CARD_H) * u];
        cv.fill(card, 10.0 * u, CARD);
        cv.fill([card[0] + 10.0 * u, card[1] + 12.0 * u, card[0] + 13.0 * u, card[3] - 12.0 * u], 1.5 * u, ACCENT);
        for (i, line) in view.about.iter().enumerate() {
            let mid = card[1] + 10.0 * u + 18.0 * u * i as f32 + 9.0 * u;
            let line = fit(ty, F::Small, line, 0.2 * u, card[2] - card[0] - 40.0 * u);
            text(&mut cv, ty, F::Small, card[0] + 26.0 * u, (mid + ty.cap(F::Small) / 2.0).round(), &line, DIM, 0.2 * u);
        }
    }

    // The note: news after a dot, else the legend.
    let mid = o + NOTE_MID * u;
    let b = (mid + ty.cap(F::Small) / 2.0).round();
    if view.status {
        cv.fill([tx0, mid - 3.5 * u, tx0 + 7.0 * u, mid + 3.5 * u], 3.5 * u, ACCENT);
        let note = fit(ty, F::Small, &view.note, 0.2 * u, tx1 - tx0 - 16.0 * u);
        text(&mut cv, ty, F::Small, tx0 + 16.0 * u, b, &note, TEXT, 0.2 * u);
    } else if let Some(rest) = view.note.strip_prefix('*') {
        let x = text(&mut cv, ty, F::Value, tx0, b, "*", ACCENT, 0.0);
        let rest = fit(ty, F::Small, rest, 0.2 * u, tx1 - x);
        text(&mut cv, ty, F::Small, x, b, &rest, MUTED, 0.2 * u);
    } else {
        let note = fit(ty, F::Small, &view.note, 0.2 * u, tx1 - tx0);
        text(&mut cv, ty, F::Small, tx0, b, &note, MUTED, 0.2 * u);
    }

    // The keys.
    let mid = o + KEYS_MID * u;
    let mut x = tx0;
    for key in view.keys {
        let label = if ty.has(F::Key, key.symbol) { key.symbol } else { key.plain };
        let (w, h) = (ty.measure(F::Key, label, 0.4 * u) + 16.0 * u, 22.0 * u);
        let does = ty.measure(F::Small, key.does, 0.3 * u);
        if x + w + 7.0 * u + does > tx1 {
            break;
        }
        cv.fill([x, mid - h / 2.0, x + w, mid + h / 2.0], 6.0 * u, KEYCAP);
        text(&mut cv, ty, F::Key, x + 8.0 * u, (mid + ty.cap(F::Key) / 2.0).round(), label, TEXT, 0.4 * u);
        let end = text(&mut cv, ty, F::Small, x + w + 7.0 * u, (mid + ty.cap(F::Small) / 2.0).round(), key.does, MUTED, 0.3 * u);
        x = end + 20.0 * u;
    }
    (cv, values)
}

/// A line of the list between `top` and `bottom`, its text between `tx0` and `tx1`; `near`: how
/// near the highlight it is (1: under it); `moved`: a value changing, and how far along. A
/// setting's value: where it was drawn (left, right, a switch).
#[allow(clippy::too_many_arguments)]
fn row(cv: &mut Canvas, ty: &mut Type, u: f32, line: &Line, near: f32, (tx0, tx1): (f32, f32), (top, bottom): (f32, f32), moved: Option<(&Moved, f32)>) -> Option<(f32, f32, bool)> {
    let mut drawn = None;
    let mid = (top + bottom) / 2.0;
    let ink = mix(DIM, TEXT, near);
    let label_base = (mid + ty.cap(F::Label) / 2.0).round();
    let value_base = (mid + ty.cap(F::Value) / 2.0).round();
    let chevron = mix(FAR, ACCENT, near);
    let stroke = (1.6 * u).max(1.2);
    match line {
        Line::Heading(name) => {
            let b = (mid + ty.cap(F::Section) / 2.0 + 3.0 * u).round();
            let end = text(cv, ty, F::Section, tx0, b, name, MUTED, 1.2 * u);
            let y = (b - ty.cap(F::Section) / 2.0).round();
            if end + 12.0 * u < tx1 {
                cv.fill([end + 12.0 * u, y, tx1, y + u.max(1.0).round()], 0.0, FAINT);
            }
        }
        Line::Setting { label, value, changed, live, switch: on, .. } => {
            let marks = tx1 - MARK * u;
            if *live {
                let tw = ty.measure(F::Unit, "LIVE", 0.8 * u);
                let (w, h) = (tw + 12.0 * u, 16.0 * u);
                let b = [tx1 - w, mid - h / 2.0, tx1, mid + h / 2.0];
                cv.ring(b, h / 2.0, u.max(1.0), TAG_EDGE);
                text(cv, ty, F::Unit, tx1 - w + 6.0 * u, (mid + ty.cap(F::Unit) / 2.0).round(), "LIVE", MUTED, 0.8 * u);
            }
            if *changed {
                text(cv, ty, F::Value, marks, value_base, "*", ACCENT, 0.0);
            }
            let moving = moved.filter(|(m, e)| m.label == *label && *e < 1.0);
            let right = marks - 10.0 * u;
            let value_left = if let Some(on) = on {
                // A switch: its knob slides from where the old value had it.
                let to = if *on { 1.0 } else { 0.0 };
                let from = moving.and_then(|(m, e)| match m.old.as_str() {
                    "ON" => Some((1.0, e)),
                    "OFF" => Some((0.0, e)),
                    _ => None,
                });
                let at = from.map_or(to, |(from, e)| lerp(from, to, e));
                switch(cv, u, right, mid, at)
            } else {
                // ‹ value ›: a new value slides in from the side it was changed to.
                let new = fit(ty, F::Value, value, 0.0, 300.0 * u);
                let new_w = ty.measure(F::Value, &new, 0.0);
                let old = moving.map(|(m, e)| {
                    let old = fit(ty, F::Value, &m.old, 0.0, 300.0 * u);
                    let w = ty.measure(F::Value, &old, 0.0);
                    (old, w, m.dir, e)
                });
                let width = old.as_ref().map_or(new_w, |(_, w, _, e)| lerp(*w, new_w, *e));
                let close = right - CHEVRON_W * u / 2.0;
                let end = close - CHEVRON_W * u / 2.0 - 10.0 * u;
                let open = end - width - 10.0 * u - CHEVRON_W * u / 2.0;
                cv.chevron(close, mid, CHEVRON_H * u, 1.0, stroke, chevron);
                cv.chevron(open, mid, CHEVRON_H * u, -1.0, stroke, chevron);
                let colour = mix(VALUE, TEXT, near);
                let kept = cv.clip_to([end - width - 2.0 * u, top, end + 2.0 * u, bottom]);
                match old {
                    Some((old, old_w, dir, e)) => {
                        let slide = VALUE_SLIDE * u;
                        text(cv, ty, F::Value, end - old_w - dir * slide * e, value_base, &old, colour.faded(1.0 - e), 0.0);
                        text(cv, ty, F::Value, end - new_w + dir * slide * (1.0 - e), value_base, &new, colour.faded(e), 0.0);
                    }
                    None => {
                        text(cv, ty, F::Value, end - new_w, value_base, &new, colour, 0.0);
                    }
                }
                cv.clip = kept;
                open - CHEVRON_W * u / 2.0
            };
            let label = fit(ty, F::Label, label, 0.0, value_left - 16.0 * u - tx0);
            text(cv, ty, F::Label, tx0, label_base, &label, ink, 0.0);
            drawn = Some((value_left, right, on.is_some()));
        }
        Line::Action { text: words, .. } => {
            let close = tx1 - CHEVRON_W * u / 2.0;
            cv.chevron(close, mid, CHEVRON_H * u, 1.0, stroke, chevron);
            let words = fit(ty, F::Label, words, 0.0, close - 16.0 * u - tx0);
            text(cv, ty, F::Label, tx0, label_base, &words, ink, 0.0);
        }
        Line::Keys { label, keys, .. } => {
            let mut x = tx1;
            let named: Vec<&str> = keys.split(',').map(str::trim).filter(|k| !k.is_empty()).collect();
            if named.is_empty() || keys == "NONE" {
                let w = ty.measure(F::Value, "NONE", 0.0);
                text(cv, ty, F::Value, tx1 - w, value_base, "NONE", MUTED, 0.0);
                x = tx1 - w;
            } else {
                for key in named.iter().rev() {
                    if x - tx0 < 260.0 * u {
                        break;
                    }
                    x -= keycap(cv, ty, u, key, x, mid) + 6.0 * u;
                }
            }
            let label = fit(ty, F::Label, label, 0.0, x - 16.0 * u - tx0);
            text(cv, ty, F::Label, tx0, label_base, &label, ink, 0.0);
        }
        Line::Save { name, .. } => {
            let name = fit(ty, F::Label, name, 0.0, tx1 - tx0);
            text(cv, ty, F::Label, tx0, label_base, &name, ink, 0.0);
        }
        Line::Info(words) => {
            let words = fit(ty, F::Small, words, 0.2 * u, tx1 - tx0);
            text(cv, ty, F::Small, tx0, (mid + ty.cap(F::Small) / 2.0).round(), &words, MUTED, 0.2 * u);
        }
    }
    drawn
}

// ---------------------------------------------------------------------------------------------
// The frame-rate pill.

/// The pill's colour for a frame time.
fn status(ms: f32) -> Rgba {
    if ms <= 18.0 {
        GOOD
    } else if ms <= 33.4 {
        mix(GOOD, FAIR, (ms - 18.0) / (33.4 - 18.0))
    } else {
        mix(FAIR, SLOW, ((ms - 33.4) / (50.0 - 33.4)).clamp(0.0, 1.0))
    }
}

/// Whether the pill draws the frame times of the last seconds (`PORTSIDE_FPS_GRAPH=0`: not).
fn graph_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_FPS_GRAPH").is_none_or(|v| v != "0"))
}

/// What the pill shows.
struct PillShown {
    fps: f64,
    per: u32,
    /// The longest frame of each span, oldest first (milliseconds).
    bins: Vec<f32>,
    graph: bool,
}

/// What the pill measures and eases.
#[derive(Default)]
struct PillMotion {
    /// The rate shown, following the rate measured.
    shown: f64,
    rate: Option<Rate>,
    eased: Option<Instant>,
    /// The last frame, the span being filled (its start and longest frame), and those filled.
    last: Option<Instant>,
    span: Option<(Instant, f32)>,
    bins: VecDeque<f32>,
    /// Counts the spans filled.
    filled: u64,
}

impl PillMotion {
    /// A frame is shown at `now`, with `rate` measured.
    fn tick(&mut self, rate: Rate, now: Instant, calm: bool) {
        if let Some(last) = self.last.replace(now) {
            let ms = since(last, now) * 1000.0;
            let span = self.span.get_or_insert((now, 0.0));
            if ms < 1000.0 {
                span.1 = span.1.max(ms);
            }
            if since(span.0, now) >= BIN_S {
                if span.1 > 0.0 {
                    self.bins.push_back(span.1);
                    if self.bins.len() > BINS {
                        self.bins.pop_front();
                    }
                    self.filled += 1;
                }
                self.span = Some((now, 0.0));
            }
        }
        let target = f64::from(rate.tenths) / 10.0;
        match self.eased {
            Some(at) if !calm && self.rate.is_some() => {
                let dt = f64::from(since(at, now));
                self.shown += (target - self.shown) * (1.0 - (-dt / RATE_EASE_S).exp());
                if (target - self.shown).abs() < 0.05 {
                    self.shown = target;
                }
            }
            _ => self.shown = target,
        }
        self.eased = Some(now);
        self.rate = Some(rate);
    }

    /// Shown again after a while: the frame times start afresh.
    fn again(&mut self) {
        self.last = None;
        self.span = None;
    }
}

/// What a pill drawn shows (its numbers and colour all follow from the rate shown, in tenths):
/// it is made again when this changes. Plain numbers, so a frame that changes nothing costs no
/// more than comparing them.
#[derive(Clone, Copy, PartialEq, Debug)]
struct PillKey {
    tenths: i64,
    per: u32,
    filled: u64,
}

enum Bit {
    Dot(Rgba),
    Bar,
    Words(F, String, Rgba, f32),
    /// Words on a small accent-coloured pill.
    Badge(String),
    Graph(Rgba),
}

/// The pill for `rate`, settled (the rate shown as measured, no graph yet).
#[cfg(test)]
pub(super) fn pill_picture(rate: Rate, ty: &mut Type, u: f32) -> Canvas {
    pill_frame(&PillShown { fps: f64::from(rate.tenths) / 10.0, per: rate.per, bins: Vec::new(), graph: graph_on() }, ty, u, &mut None)
}

/// The pill, with room for its shadow around it ([`PILL_MARGIN`]); `base` keeps its shadow and
/// body for the width they were made for (its numbers change far more often than their width).
/// The big numbers are the frames shown, a second and each; with frame generation an accent
/// badge says how many are shown for each rendered (FG 2X), and after it the frames rendered, a
/// second and each. Its colour is the rendered frames' time (what the game itself makes).
fn pill_frame(p: &PillShown, ty: &mut Type, u: f32, base: &mut Option<(usize, Canvas)>) -> Canvas {
    let rendered = p.fps.max(0.1);
    let shown = rendered * f64::from(p.per.max(1));
    let colour = status((1000.0 / rendered) as f32);
    let mut bits = vec![
        (0.0, Bit::Dot(colour)),
        (9.0, Bit::Words(F::Big, format!("{shown:.1}"), TEXT, 0.0)),
        (4.0, Bit::Words(F::Unit, "FPS".to_owned(), MUTED, 0.8 * u)),
        (11.0, Bit::Bar),
        (11.0, Bit::Words(F::Big, format!("{:.1}", 1000.0 / shown), VALUE, 0.0)),
        (3.0, Bit::Words(F::Unit, "ms".to_owned(), MUTED, 0.3 * u)),
    ];
    if p.per > 1 {
        bits.push((11.0, Bit::Badge(format!("FG {}X", p.per))));
        bits.push((8.0, Bit::Words(F::Value, format!("{rendered:.1}"), DIM, 0.0)));
        bits.push((3.0, Bit::Words(F::Unit, "FPS".to_owned(), MUTED, 0.8 * u)));
        bits.push((7.0, Bit::Words(F::Value, format!("{:.1}", 1000.0 / rendered), DIM, 0.0)));
        bits.push((3.0, Bit::Words(F::Unit, "ms".to_owned(), MUTED, 0.3 * u)));
    }
    if p.graph {
        bits.push((11.0, Bit::Bar));
        bits.push((11.0, Bit::Graph(colour)));
    }
    let widths: Vec<f32> = bits
        .iter()
        .map(|(_, bit)| match bit {
            Bit::Dot(_) => 7.0 * u,
            Bit::Bar => u.max(1.0),
            Bit::Words(f, s, _, track) => ty.measure(*f, s, *track),
            Bit::Badge(s) => ty.measure(F::Unit, s, 0.6 * u) + 12.0 * u,
            Bit::Graph(_) => GRAPH_W * u,
        })
        .collect();
    let pad = 14.0 * u;
    let inner: f32 = bits.iter().zip(&widths).map(|((gap, _), w)| gap * u + w).sum();
    let (w, h, m) = ((inner + 2.0 * pad).round(), (PILL_H * u).round(), (PILL_MARGIN * u).round());
    let size = (w + 2.0 * m) as usize;
    let mut cv = match base {
        Some((width, made)) if *width == size => made.clone(),
        _ => {
            let mut made = Canvas::new(size, (h + 2.0 * m) as usize);
            let pill = [m, m, m + w, m + h];
            made.shadow(pill, h / 2.0, 2.0 * u, 8.0 * u, rgb(0, 0, 0, 0.35));
            made.fill(pill, h / 2.0, PILL);
            made.ring(pill, h / 2.0, u.max(1.0), EDGE);
            *base = Some((size, made.clone()));
            made
        }
    };
    let mid = m + h / 2.0;
    let base = (mid + ty.cap(F::Big) / 2.0).round();
    let mut x = m + pad;
    for ((gap, bit), width) in bits.iter().zip(&widths) {
        x += gap * u;
        match bit {
            Bit::Dot(c) => cv.fill([x, mid - 3.5 * u, x + 7.0 * u, mid + 3.5 * u], 3.5 * u, *c),
            Bit::Bar => cv.fill([x.round(), (mid - 7.0 * u).round(), x.round() + u.max(1.0).round(), (mid + 7.0 * u).round()], 0.0, BAR),
            Bit::Words(f, s, c, track) => {
                text(&mut cv, ty, *f, x, base, s, *c, *track);
            }
            Bit::Badge(s) => {
                let h = 17.0 * u;
                cv.fill([x, mid - h / 2.0, x + width, mid + h / 2.0], h / 2.0, ACCENT);
                text(&mut cv, ty, F::Unit, x + 6.0 * u, (mid + ty.cap(F::Unit) / 2.0).round(), s, TEXT, 0.6 * u);
            }
            Bit::Graph(c) => graph(&mut cv, [x, mid - GRAPH_H * u / 2.0, x + width, mid + GRAPH_H * u / 2.0], &p.bins, *c, u),
        }
        x += width;
    }
    cv
}

/// The frame times `bins` as a line with a faint fill under it, the newest at the right.
fn graph(cv: &mut Canvas, [x0, y0, x1, y1]: [f32; 4], bins: &[f32], c: Rgba, u: f32) {
    cv.fill([x0, y1 - u.max(1.0), x1, y1], 0.0, rgb(255, 255, 255, 0.10));
    if bins.len() < 2 {
        return;
    }
    let top = bins.iter().fold(25.0f32, |m, &v| m.max(v)) * 1.15;
    let step = (x1 - x0) / (BINS - 1) as f32;
    let first = BINS.saturating_sub(bins.len());
    let points: Vec<(f32, f32)> =
        bins.iter().enumerate().map(|(i, &v)| (x0 + (first + i) as f32 * step, y1 - (v / top).clamp(0.0, 1.0) * (y1 - y0))).collect();
    let stroke = (1.4 * u).max(1.0);
    let clip = |v: f32, n: usize| (v.max(0.0) as usize).min(n);
    for y in clip((y0 - 2.0).floor(), cv.height)..clip((y1 + 1.0).ceil(), cv.height) {
        for x in clip((points[0].0 - 2.0).floor(), cv.width)..clip((x1 + 2.0).ceil(), cv.width) {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let j = (((px - points[0].0) / step).floor().max(0.0) as usize).min(points.len() - 2);
            let (a, b) = (points[j], points[j + 1]);
            let line = lerp(a.1, b.1, ((px - a.0) / (b.0 - a.0)).clamp(0.0, 1.0));
            if px >= points[0].0 && px <= x1 && py > line && py < y1 {
                cv.put(x, y, c, 0.18);
            }
            let mut d = f32::MAX;
            for k in j.saturating_sub(1)..(j + 2).min(points.len() - 1) {
                d = d.min(segment((px, py), points[k], points[k + 1]));
            }
            cv.put(x, y, c, (stroke / 2.0 + 0.5 - d).clamp(0.0, 1.0));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// On the card: the part of the swap chain's buffer under the picture is copied into a buffer of
// ours, the picture is blended over it there by a compute shader, and the part is copied back.

/// The shader. Every thread is one pixel of the part, and reads and writes only within the
/// picture and the part (no pixel runs outside them, as a pixel shader's helpers would).
const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=13, b0), SRV(t0), UAV(u0)"
cbuffer Place : register(b0) {
    uint2 part;         // the part's size
    int2 from;          // where in the picture the part's corner is
    uint sheet_pitch;   // pixels in a row of the picture
    uint2 sheet_size;   // the picture's size
    uint bg_pitch;      // bytes in a row of the part
    uint mode;          // the part's format: 0 RGBA8, 1 BGRA8, 2 RGB10A2, 3 RGBA16F (linear)
    float fade;         // how much of the picture
    float sheen_x;      // the sheen's middle along the accent line, in the picture
    float sheen_w;      // its half width (0: none)
    uint strip;         // the accent line's rows in the picture: first | (end << 16)
};
ByteAddressBuffer sheet : register(t0);
RWByteAddressBuffer bg : register(u0);

float3 to_linear(float3 c) {
    return c <= 0.04045 ? c / 12.92 : pow(max((c + 0.055) / 1.055, 0.0), 2.4);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void cs(uint3 id : SV_DispatchThreadID) {
    if (id.x >= part.x || id.y >= part.y) return;
    int2 s = int2(id.xy) + from;
    if (s.x < 0 || s.y < 0 || (uint)s.x >= sheet_size.x || (uint)s.y >= sheet_size.y) return;
    uint c = sheet.Load(((uint)s.y * sheet_pitch + (uint)s.x) * 4);
    float4 p = float4(c & 255, (c >> 8) & 255, (c >> 16) & 255, c >> 24) / 255.0;
    if (sheen_w > 0 && (uint)s.y >= (strip & 0xFFFF) && (uint)s.y < (strip >> 16)) {
        float d = ((float)s.x - sheen_x) / sheen_w;
        p.rgb = min(p.rgb + p.a * 0.65 * exp(-d * d), p.a);
    }
    p *= fade;
    if (p.a <= 0.0) return;
    uint at = id.y * bg_pitch + id.x * (mode == 3 ? 8 : 4);
    if (mode == 3) {
        uint2 v = bg.Load2(at);
        float3 d = float3(f16tof32(v.x), f16tof32(v.x >> 16), f16tof32(v.y));
        float3 src = to_linear(p.rgb / p.a) * p.a;
        d = src + d * (1.0 - p.a);
        bg.Store2(at, uint2(f32tof16(d.r) | (f32tof16(d.g) << 16), f32tof16(d.b) | (v.y & 0xFFFF0000)));
    } else {
        uint v = bg.Load(at);
        float3 d;
        float3 src = p.rgb;
        if (mode == 2) {
            d = float3(v & 1023, (v >> 10) & 1023, (v >> 20) & 1023) / 1023.0;
        } else {
            d = float3(v & 255, (v >> 8) & 255, (v >> 16) & 255) / 255.0;
            if (mode == 1) src = src.bgr;
        }
        d = saturate(src + d * (1.0 - p.a));
        uint o;
        if (mode == 2) {
            uint3 q = uint3(round(d * 1023.0));
            o = q.x | (q.y << 10) | (q.z << 20) | (v & 0xC0000000);
        } else {
            uint3 q = uint3(round(d * 255.0));
            o = q.x | (q.y << 8) | (q.z << 16) | (v & 0xFF000000);
        }
        bg.Store(at, o);
    }
}
"#;

/// The shader's code, compiled once.
fn shader() -> Option<&'static [u8]> {
    static CODE: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    CODE.get_or_init(|| {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out pointer is ours.
        unsafe {
            if let Err(e) = D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                s!("menu look"),
                None,
                None,
                s!("cs"),
                s!("cs_5_1"),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut code,
                None,
            ) {
                tracing::warn!(%e, "settings menu: its shader did not compile");
                return None;
            }
            let blob = code?;
            Some(std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec())
        }
    })
    .as_deref()
}

/// Compiles the shader on a thread of its own, so the first frame drawn does not.
pub(super) fn warm() {
    let _ = std::thread::Builder::new().name("menu look".into()).spawn(|| {
        let _ = shader();
    });
}

/// How the shader reads and writes a swap chain buffer of `format` (`None`: it does not).
fn mode(format: DXGI_FORMAT) -> Option<u32> {
    Some(match format.0 {
        27..=29 => 0,
        87 | 90 | 91 => 1,
        23 | 24 => 2,
        9 | 10 => 3,
        _ => return None,
    })
}

/// Pictures each kept in a buffer of its own, used again once the card is done with it.
const RING_MOST: usize = 6;

struct Slot {
    buffer: ID3D12Resource,
    map: *mut u8,
    room: u64,
    /// The card is done with it once our fence has this value.
    free_at: u64,
}

#[derive(Default)]
struct Ring {
    slots: Vec<Slot>,
    /// The slot of the picture shown, and its size.
    shown: Option<usize>,
    width: u32,
    height: u32,
}

impl Ring {
    /// `picture` into a slot the card is done with (the fence at `done`); false if none could be
    /// had (the picture shown stays).
    fn write(&mut self, host: &Host, picture: &Canvas, done: u64) -> bool {
        let bytes = picture.bytes();
        let free = |i: usize, slots: &[Slot]| Some(i) != self.shown && slots[i].free_at <= done;
        let mut pick = (0..self.slots.len()).find(|&i| free(i, &self.slots) && self.slots[i].room >= bytes);
        if pick.is_none() {
            // One the card is done with, too small: made again bigger.
            if let Some(i) = (0..self.slots.len()).find(|&i| free(i, &self.slots)) {
                let Some((buffer, map)) = host.upload_buffer(bytes) else { return false };
                self.slots[i] = Slot { buffer, map, room: bytes, free_at: 0 };
                pick = Some(i);
            } else if self.slots.len() < RING_MOST {
                let Some((buffer, map)) = host.upload_buffer(bytes) else { return false };
                self.slots.push(Slot { buffer, map, room: bytes, free_at: 0 });
                pick = Some(self.slots.len() - 1);
            }
        }
        let Some(i) = pick else { return false };
        // SAFETY: a mapped upload buffer with room for the picture, which the card is done with.
        unsafe { std::ptr::copy_nonoverlapping(picture.pixels.as_ptr().cast::<u8>(), self.slots[i].map, bytes as usize) };
        self.shown = Some(i);
        (self.width, self.height) = (picture.width as u32, picture.height as u32);
        true
    }
}

/// The pipeline, the fence, the pictures and the buffer the part is blended in.
struct Gpu {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// Signalled on the queue at every frame drawn, before its list is sent: the value of a frame
    /// is reached once every list sent before it has run (the previous frame's among them).
    fence: ID3D12Fence,
    ticks: u64,
    done: u64,
    menu: Ring,
    pill: Ring,
    part: Option<(ID3D12Resource, u64)>,
}

impl Gpu {
    fn new(host: &Host) -> Result<Gpu, &'static str> {
        let code = shader().ok_or("its shader did not compile")?;
        // SAFETY: the shader's bytes outlive the calls; the description's copy of the root
        // signature is never released (`ManuallyDrop`).
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, code).map_err(|e| {
                tracing::warn!(%e, "settings menu: no root signature for its look");
                "no root signature"
            })?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&desc).map_err(|e| {
                tracing::warn!(%e, "settings menu: no pipeline for its look");
                "no pipeline"
            })?;
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|_| "no fence")?;
            Ok(Gpu { root, pso, fence, ticks: 0, done: 0, menu: Ring::default(), pill: Ring::default(), part: None })
        }
    }

    /// A frame is drawn: the fence's next value is signalled, and what it has reached read.
    fn tick(&mut self, host: &Host) {
        self.ticks += 1;
        // SAFETY: our fence, signalled on the host's queue, which runs the presenting lists.
        unsafe {
            let _ = host.queue().Signal(&self.fence, self.ticks);
            self.done = self.fence.GetCompletedValue();
        }
    }

    /// A buffer for the part, with room for `bytes` (a smaller one is kept by `list` until it has
    /// run).
    fn part(&mut self, host: &Host, list: &HostList, bytes: u64) -> Result<ID3D12Resource, &'static str> {
        if self.part.as_ref().is_none_or(|(_, room)| *room < bytes) {
            if let Some((old, _)) = self.part.take() {
                list.keep(&old);
            }
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
                    .map_err(|_| "no buffer to blend in")?;
            }
            self.part = Some((made.ok_or("no buffer to blend in")?, bytes));
        }
        self.part.as_ref().map(|(b, _)| b.clone()).ok_or("no buffer to blend in")
    }
}

/// How a picture is put on the buffer this frame.
struct Put {
    /// Its top left corner in the buffer.
    x: i32,
    y: i32,
    fade: f32,
    /// The sheen's middle and half width (0: none), and the accent line's rows.
    sheen: (f32, f32),
    strip: (u32, u32),
}

/// Blends the picture `ring` holds over `back` (in the copy-destination state, as it is left).
#[allow(clippy::too_many_arguments)]
fn record(host: &Host, list: &HostList, back: &ID3D12Resource, (format, mode): (DXGI_FORMAT, u32), (width, height): (u32, u32), gpu: &mut Gpu, pill: bool, put: &Put) -> Result<(), &'static str> {
    let ticks = gpu.ticks;
    let ring = if pill { &mut gpu.pill } else { &mut gpu.menu };
    let Some(i) = ring.shown else { return Ok(()) };
    let (pw, ph) = (ring.width as i32, ring.height as i32);
    let sheet = ring.slots[i].buffer.clone();
    // Read by this frame's list: free once the next frame's signal is reached.
    ring.slots[i].free_at = ticks + 1;
    let (x0, y0) = (put.x.max(0), put.y.max(0));
    let (x1, y1) = ((put.x + pw).min(width as i32), (put.y + ph).min(height as i32));
    if x1 <= x0 || y1 <= y0 || put.fade <= 0.0 {
        return Ok(());
    }
    let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let bytes_per = if mode == 3 { 8 } else { 4 };
    let pitch = (w * bytes_per).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let part = gpu.part(host, list, u64::from(pitch) * u64::from(h))?;
    let place: [u32; 13] = [
        w,
        h,
        (x0 - put.x) as u32,
        (y0 - put.y) as u32,
        pw as u32,
        pw as u32,
        ph as u32,
        pitch,
        mode,
        put.fade.to_bits(),
        put.sheen.0.to_bits(),
        put.sheen.1.to_bits(),
        put.strip.0 | (put.strip.1 << 16),
    ];
    let l = &list.list;
    // SAFETY: an open list and live resources. The swap chain's buffer is only copied from and
    // into, within its size; the part's buffer holds `pitch` x `h` bytes, and the shader reads
    // the picture and the part only within their sizes. A buffer is in the common state at the
    // start of a list, and left in it.
    unsafe {
        let in_part = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&part),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                },
            },
        };
        let in_back = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(back),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        l.ResourceBarrier(&[
            transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&part, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        let area = D3D12_BOX { left: x0 as u32, top: y0 as u32, front: 0, right: x1 as u32, bottom: y1 as u32, back: 1 };
        l.CopyTextureRegion(&in_part, 0, 0, 0, &in_back, Some(&area));
        l.ResourceBarrier(&[transition(&part, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        l.SetComputeRootSignature(&gpu.root);
        l.SetPipelineState(&gpu.pso);
        l.SetComputeRoot32BitConstants(0, place.len() as u32, place.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, sheet.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(2, part.GetGPUVirtualAddress());
        l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        l.ResourceBarrier(&[
            transition(&part, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        let whole = D3D12_BOX { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 };
        l.CopyTextureRegion(&in_back, x0 as u32, y0 as u32, 0, &in_part, Some(&whole));
        l.ResourceBarrier(&[transition(&part, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.mark_gpu_cmd();
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The look: fonts, the card's side, the pictures and their motion.

#[derive(Default)]
pub(super) struct Look {
    /// It could not be drawn: the dot letters from then on.
    broken: bool,
    /// Nothing moves (tests).
    calm: bool,
    ty: Option<Type>,
    u: f32,
    gpu: Option<Gpu>,
    base: Option<Canvas>,
    /// The menu: what moves in it, and whether its picture is up for `u`.
    menu: Option<MenuMotion>,
    menu_held: bool,
    /// When it was last seen open, and when it closed (and how far in it was then).
    was_open: bool,
    opened: Option<Instant>,
    closed: Option<(Instant, f32)>,
    /// The pill: what it measures, since when it is shown, since when it is going, what its
    /// picture shows and when it was made.
    pill: PillMotion,
    pill_in: Option<Instant>,
    pill_out: Option<Instant>,
    pill_key: Option<PillKey>,
    pill_made: Option<Instant>,
    pill_base: Option<(usize, Canvas)>,
    /// Where the menu was drawn last (the mouse is matched against it), where the wheel scrolled
    /// its list to, and the line the mouse was last over.
    layout: Option<Layout>,
    first: Option<usize>,
    hovered: Option<usize>,
}

// SAFETY: free-threaded resources, mapped memory and GDI objects only used under the
// presenter's lock.
unsafe impl Send for Look {}

impl Look {
    #[cfg(test)]
    pub(super) fn calm() -> Look {
        Look { calm: true, ..Look::default() }
    }

    pub(super) fn broken(&self) -> bool {
        self.broken
    }

    /// Something is still on its way out though neither the menu nor the pill is wanted: the
    /// frame must still be drawn on.
    pub(super) fn busy(&self, open: bool, rate: bool) -> bool {
        if self.broken || open {
            return false;
        }
        let now = Instant::now();
        (self.was_open && !self.calm)
            || self.closed.is_some_and(|(at, _)| since(at, now) < CLOSE_S)
            || (!rate && (self.pill_in.is_some() || self.pill_out.is_some_and(|at| since(at, now) < PILL_OUT_S)))
    }

    /// Where the mouse is (parts of the window's client area) over the menu as last drawn.
    pub(super) fn hit(&self, x: f32, y: f32) -> Hit {
        let Some(l) = &self.layout else { return Hit::Away };
        let u = l.u;
        let (x, y) = (x * l.size.0 - l.origin.0, y * l.size.1 - l.origin.1);
        let o = (MARGIN * u).round();
        if x < o || y < o || x > o + PANEL_W * u || y > o + PANEL_H * u {
            return Hit::Away;
        }
        let (left, right) = (o + PAD * u, o + (PANEL_W - PAD) * u);
        let (top, slot) = ((o + LIST_TOP * u).round(), SLOT * u);
        if x < left || x > right || y < top || y >= top + SLOTS as f32 * slot {
            return Hit::Panel;
        }
        let line = (l.scroll + (y - top) / slot).floor();
        if line < 0.0 || line as usize >= l.lines {
            return Hit::Panel;
        }
        let line = line as usize;
        let reach = 8.0 * u;
        match l.values.iter().find(|v| v.0 == line) {
            Some(&(_, x0, x1, switch)) if x >= x0 - reach && x <= x1 + reach => {
                if switch {
                    Hit::Switch(line)
                } else {
                    Hit::Value(line, if x < (x0 + x1) / 2.0 { -1 } else { 1 })
                }
            }
            _ => Hit::Line(line),
        }
    }

    /// The mouse is over `line`: whether that is another line than it was over before.
    pub(super) fn hovered(&mut self, line: usize) -> bool {
        self.hovered.replace(line) != Some(line)
    }

    /// The wheel turned `delta` (120 a notch, positive away from the player) over the list of
    /// `view`: three lines a notch. Whether the list moved.
    pub(super) fn wheel(&mut self, delta: i32, view: &View) -> bool {
        let most = view.lines.len().saturating_sub(SLOTS);
        let now = view.window().start;
        let lines = -(delta as f32 / 120.0 * 3.0).round() as isize;
        let next = (now as isize + lines).clamp(0, most as isize) as usize;
        self.first = Some(next);
        next != now
    }

    /// Where the wheel scrolled the list, if it did since the keys last moved in it.
    pub(super) fn first(&self) -> Option<usize> {
        self.first
    }

    /// The keys moved in the list: it follows the line picked again (and the mouse picks the
    /// line it is over again when it next moves).
    pub(super) fn follow(&mut self) {
        self.first = None;
        self.hovered = None;
    }

    /// The mouse is off the lines.
    pub(super) fn off_lines(&mut self) {
        self.hovered = None;
    }

    /// The setting `label`'s value changed from `old`, `step` (+1 / -1) through its values: it
    /// slides in from that side.
    pub(super) fn moved(&mut self, label: &'static str, old: String, step: isize) {
        if let Some(m) = self.menu.as_mut() {
            m.moved = Some(Moved { label, old, dir: if step < 0 { -1.0 } else { 1.0 }, at: Instant::now() });
        }
    }

    /// Records this frame's menu or pill onto `back` (in the copy-destination state, as it is
    /// left). An error: nothing was recorded, and the look is not tried again.
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, size: (u32, u32), frame: Frame<'_>) -> Result<(), &'static str> {
        let done = self.try_draw(host, list, back, size, frame);
        if done.is_err() {
            self.broken = true;
        }
        done
    }

    fn try_draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), frame: Frame<'_>) -> Result<(), &'static str> {
        let now = Instant::now();
        // SAFETY: a live resource.
        let format = unsafe { back.GetDesc() }.Format;
        let mode = mode(format).ok_or("a swap chain format it does not blend")?;
        let u = scale(width, height);
        if self.ty.is_none() || self.u != u {
            self.ty = None;
            self.ty = Some(Type::new(u).ok_or("no Segoe UI font")?);
            self.u = u;
            self.base = None;
            self.menu_held = false;
            self.pill_key = None;
            self.pill_base = None;
        }
        if self.gpu.is_none() {
            self.gpu = Some(Gpu::new(host)?);
        }
        let calm = self.calm;
        let (Some(ty), Some(gpu)) = (self.ty.as_mut(), self.gpu.as_mut()) else { return Err("no font or pipeline") };
        gpu.tick(host);

        // The menu opening and closing.
        if frame.open && !self.was_open {
            self.opened = Some(if calm { long_ago(now) } else { now });
            self.closed = None;
            self.menu = None;
            self.pill_in = None;
            self.pill_out = None;
            self.layout = None;
            self.first = None;
            self.hovered = None;
        }
        let opening = if calm { 1.0 } else { self.opened.map_or(1.0, |at| ease_out(since(at, now) / OPEN_S)) };
        if !frame.open && self.was_open {
            self.closed = (!calm).then_some((now, opening));
        }
        self.was_open = frame.open;
        let closing = self.closed.filter(|(at, _)| since(*at, now) < CLOSE_S);
        if !frame.open && closing.is_none() {
            self.closed = None;
        }

        if frame.open || closing.is_some() {
            if frame.open {
                let moving = self.menu.as_ref().is_some_and(|m| m.moving(now));
                // Another size of the buffer: where the picture lies (for the mouse) is made again.
                let resized = self.layout.as_ref().is_some_and(|l| l.size != (width as f32, height as f32));
                if frame.changed || moving || resized || !self.menu_held || self.menu.is_none() {
                    let mut view = (frame.view)();
                    view.first = self.first;
                    let m = self.menu.get_or_insert_with(|| MenuMotion::new(&view, now, calm));
                    m.aim(&view, now, calm);
                    let (picture, values) = menu_frame(&view, ty, u, &mut self.base, m, now);
                    // No buffer free (the card behind): the next frame makes it again.
                    self.menu_held = gpu.menu.write(host, &picture, gpu.done);
                    let (w, h) = (picture.width as f32, picture.height as f32);
                    self.layout = Some(Layout {
                        origin: (((width as f32 - w) / 2.0).trunc(), ((height as f32 - h) / 2.0).trunc()),
                        size: (width as f32, height as f32),
                        u,
                        scroll: m.scroll.now(now),
                        lines: view.lines.len(),
                        values,
                    });
                }
            }
            let (fade, dy) = match closing {
                Some((at, from)) => {
                    let e = ease_in(since(at, now) / CLOSE_S);
                    (from * (1.0 - e), e * CLOSE_DROP * u)
                }
                None => (opening, (1.0 - opening) * OPEN_RISE * u),
            };
            let o = (MARGIN * u).round();
            let sheen = self.opened.filter(|_| !calm).and_then(|at| {
                let t = (since(at, now) - 0.4).rem_euclid(SHEEN_PERIOD_S);
                (since(at, now) > 0.4 && t < SHEEN_SWEEP_S).then(|| {
                    let reach = SHEEN_W * u;
                    (lerp(o - reach, o + PANEL_W * u + reach, ease_in_out(t / SHEEN_SWEEP_S)), reach)
                })
            });
            let put = Put {
                x: (width as i32 - gpu.menu.width as i32) / 2,
                y: (height as i32 - gpu.menu.height as i32) / 2 + dy.round() as i32,
                fade,
                sheen: sheen.unwrap_or((0.0, 0.0)),
                strip: (o as u32, (o + STRIP * u).ceil() as u32 + 1),
            };
            return record(host, list, back, (format, mode), (width, height), gpu, false, &put);
        }

        // The pill.
        let fade = match frame.rate {
            Some(rate) => {
                if self.pill_in.is_none() {
                    self.pill_in = Some(if calm { long_ago(now) } else { now });
                    self.pill_out = None;
                    self.pill.again();
                }
                self.pill.tick(rate, now, calm);
                let graph = graph_on();
                let key = PillKey { tenths: (self.pill.shown * 10.0).round() as i64, per: rate.per, filled: if graph { self.pill.filled } else { 0 } };
                let due = self.pill_made.is_none_or(|at| since(at, now) >= PILL_EVERY_S) || self.pill_key.is_none();
                if self.pill_key != Some(key) && due {
                    let shown = PillShown {
                        fps: key.tenths as f64 / 10.0,
                        per: rate.per,
                        bins: self.pill.bins.iter().copied().collect(),
                        graph,
                    };
                    let picture = pill_frame(&shown, ty, u, &mut self.pill_base);
                    if gpu.pill.write(host, &picture, gpu.done) {
                        self.pill_key = Some(key);
                        self.pill_made = Some(now);
                    }
                }
                self.pill_in.map_or(1.0, |at| ease_out(since(at, now) / PILL_IN_S))
            }
            None => {
                if self.pill_in.take().is_some() {
                    self.pill_out = (!calm).then_some(now);
                }
                match self.pill_out {
                    Some(at) if since(at, now) < PILL_OUT_S => 1.0 - ease_in(since(at, now) / PILL_OUT_S),
                    _ => {
                        self.pill_out = None;
                        return Ok(());
                    }
                }
            }
        };
        let (edge, margin) = ((PILL_EDGE * u).round() as i32, (PILL_MARGIN * u).round() as i32);
        let put = Put {
            x: width as i32 - edge - gpu.pill.width as i32 + margin,
            y: edge - margin - ((1.0 - fade) * PILL_SLIDE * u).round() as i32,
            fade,
            sheen: (0.0, 0.0),
            strip: (0, 0),
        };
        record(host, list, back, (format, mode), (width, height), gpu, true, &put)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's picture, blended on the card over a grey one as a frame's would be, in every
    /// swap chain format the shader writes: each pixel is the picture made on the CPU over the
    /// grey, in its place, and the buffer's alpha is left as it was. The menu is drawn into a
    /// picture smaller than itself (its edges cut).
    #[test]
    fn pictures_are_blended_over_the_frame_on_the_card() {
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device: not drawn");
            return;
        };
        let view = View {
            place: "SETTINGS",
            keys: &[],
            lines: vec![
                Line::Heading("GROUP"),
                Line::Setting { label: "A SETTING", value: "QUALITY".into(), changed: true, live: true, switch: None },
                Line::Setting { label: "A SWITCH", value: "ON".into(), changed: false, live: false, switch: Some(true) },
                Line::Action { text: "CLOSE" },
            ],
            picked: 1,
            about: ["ABOUT IT", "", ""],
            note: "SAVED".into(),
            status: true,
            link: "EXAMPLE.COM",
            targets: vec![None, Some(0), Some(1), Some(2)],
            first: None,
        };
        let cases = [
            (DXGI_FORMAT_R8G8B8A8_UNORM, (1000u32, 200u32), false),
            (DXGI_FORMAT_B8G8R8A8_UNORM, (1000, 200), false),
            (DXGI_FORMAT_R10G10B10A2_UNORM, (1000, 200), false),
            (DXGI_FORMAT_R8G8B8A8_UNORM, (800, 600), true),
        ];
        for (format, (width, height), open) in cases {
            let u = scale(width, height);
            let Some(mut ty) = Type::new(u) else {
                eprintln!("no Segoe UI: not drawn");
                return;
            };
            let rate = Rate { tenths: 600, per: 2 };
            let picture = if open { menu_picture(&view, &mut ty, u, &mut None) } else { pill_picture(rate, &mut ty, u) };
            let (ox, oy) = if open {
                ((width as i32 - picture.width as i32) / 2, (height as i32 - picture.height as i32) / 2)
            } else {
                let (edge, margin) = ((PILL_EDGE * u).round() as i32, (PILL_MARGIN * u).round() as i32);
                (width as i32 - edge - picture.width as i32 + margin, edge - margin)
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let pitch = (width * 4).next_multiple_of(256);
            let list = host.new_list().unwrap();
            let mut look = Look::calm();
            let made = || view_copy(&view);
            // SAFETY: our own resources and list; the read back is mapped after the card is done.
            unsafe {
                let mut target: Option<ID3D12Resource> = None;
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut target).unwrap();
                let target = target.unwrap();
                let read = host.read_back_buffer(u64::from(pitch) * u64::from(height)).unwrap();
                let l = &list.list;
                l.ClearRenderTargetView(host.rtv(Some(&target), None), &[0.5, 0.5, 0.5, 1.0], None);
                l.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
                // The card's time for the draw: a timestamp before it and after it.
                let mut stamps: Option<ID3D12QueryHeap> = None;
                host.device
                    .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)
                    .unwrap();
                let stamps = stamps.unwrap();
                let times = host.read_back_buffer(16).unwrap();
                let frame = Frame { open, rate: (!open).then_some(rate), changed: true, view: &made };
                l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                look.draw(host, &list, &target, (width, height), frame).unwrap();
                l.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                l.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &times, 0);
                l.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&read),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: width, Height: height, Depth: 1, RowPitch: pitch },
                        },
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&target),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                list.close();
                host.execute(&[&list]);
                let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                host.queue().Signal(&fence, 1).unwrap();
                let began = Instant::now();
                while fence.GetCompletedValue() < 1 && began.elapsed() < Duration::from_secs(10) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                host.device.GetDeviceRemovedReason().unwrap();
                let mut ticks = std::ptr::null_mut();
                times.Map(0, None, Some(&mut ticks)).unwrap();
                let [t0, t1] = std::ptr::read(ticks.cast::<[u64; 2]>());
                times.Unmap(0, None);
                let rate_hz = host.queue().GetTimestampFrequency().unwrap_or(1).max(1);
                eprintln!(
                    "the {} on the card (format {}, {}x{}): {:.1} us",
                    if open { "menu" } else { "pill" },
                    format.0,
                    width,
                    height,
                    t1.saturating_sub(t0) as f64 * 1e6 / rate_hz as f64
                );
                let mut data = std::ptr::null_mut();
                read.Map(0, None, Some(&mut data)).unwrap();
                let bytes = std::slice::from_raw_parts(data.cast::<u8>(), (pitch * height) as usize);
                // Each pixel as RGB in 0..1 and its alpha bits, and the grey as written.
                let pixel = |x: usize, y: usize| -> ([f32; 3], u32) {
                    let v = u32::from_le_bytes(bytes[y * pitch as usize + x * 4..][..4].try_into().unwrap());
                    match format {
                        DXGI_FORMAT_R10G10B10A2_UNORM => {
                            ([(v & 1023) as f32 / 1023.0, ((v >> 10) & 1023) as f32 / 1023.0, ((v >> 20) & 1023) as f32 / 1023.0], v >> 30)
                        }
                        DXGI_FORMAT_B8G8R8A8_UNORM => {
                            ([((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0], v >> 24)
                        }
                        _ => ([(v & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, ((v >> 16) & 255) as f32 / 255.0], v >> 24),
                    }
                };
                let (grey, alpha) = pixel(0, height as usize - 1);
                let step = if format == DXGI_FORMAT_R10G10B10A2_UNORM { 1.0 / 1023.0 } else { 1.0 / 255.0 };
                let mut worst = 0.0f32;
                for y in 0..height as usize {
                    for x in 0..width as usize {
                        let (got, a) = pixel(x, y);
                        let (px, py) = (x as i32 - ox, y as i32 - oy);
                        let inside = px >= 0 && py >= 0 && (px as usize) < picture.width && (py as usize) < picture.height;
                        let over = if inside { picture.pixels[py as usize * picture.width + px as usize] } else { [0; 4] };
                        let k = 1.0 - f32::from(over[3]) / 255.0;
                        for c in 0..3 {
                            let want = f32::from(over[c]) / 255.0 + grey[c] * k;
                            worst = worst.max((got[c] - want).abs() / step);
                        }
                        assert_eq!(a, alpha, "the buffer's alpha at ({x}, {y}), format {}", format.0);
                    }
                }
                read.Unmap(0, None);
                assert!(worst <= 1.6, "off by {worst} steps in format {} ({}x{})", format.0, width, height);
            }
            // What a frame costs the presenting thread once the picture is up and nothing in it
            // changes (recorded into a list that is never sent).
            if !open {
                let spare = host.new_list().unwrap();
                let mut target: Option<ID3D12Resource> = None;
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                // SAFETY: plain creation of a texture.
                unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut target).unwrap() };
                let target = target.unwrap();
                let frames = 500;
                let began = Instant::now();
                for _ in 0..frames {
                    let frame = Frame { open: false, rate: Some(rate), changed: false, view: &made };
                    look.draw(host, &spare, &target, (width, height), frame).unwrap();
                }
                eprintln!("an unchanged pill frame (format {}): {:.1} us on the presenting thread", format.0, began.elapsed().as_secs_f64() * 1e6 / f64::from(frames));
                spare.close();
            }
        }
    }

    fn view_copy(view: &View) -> View {
        View {
            place: view.place,
            keys: view.keys,
            lines: view
                .lines
                .iter()
                .map(|l| match l {
                    Line::Heading(h) => Line::Heading(h),
                    Line::Setting { label, value, changed, live, switch } => {
                        Line::Setting { label, value: value.clone(), changed: *changed, live: *live, switch: *switch }
                    }
                    Line::Action { text } => Line::Action { text },
                    Line::Keys { label, keys } => Line::Keys { label, keys: keys.clone() },
                    Line::Save { name } => Line::Save { name: name.clone() },
                    Line::Info(i) => Line::Info(i),
                })
                .collect(),
            picked: view.picked,
            about: view.about,
            note: view.note.clone(),
            status: view.status,
            link: view.link,
            targets: view.targets.clone(),
            first: view.first,
        }
    }

    /// Writes frames of the motions, halfway, into the folder `PORTSIDE_LOOK_PREVIEW` names:
    /// `cargo test -p portside-gpu --release motion_preview -- --ignored`.
    #[test]
    #[ignore = "writes picture files for a person to look at"]
    fn motion_preview() {
        let Some(dir) = std::env::var_os("PORTSIDE_LOOK_PREVIEW").map(std::path::PathBuf::from) else { return };
        std::fs::create_dir_all(&dir).unwrap();
        let u = 1.0;
        let mut ty = Type::new(u).expect("Segoe UI");
        let lines = (0..30)
            .map(|i| match i % 6 {
                0 => Line::Heading("A GROUP"),
                1 | 4 => Line::Setting { label: "A SETTING", value: "QUALITY".into(), changed: false, live: false, switch: None },
                2 => Line::Setting { label: "A SWITCH", value: "ON".into(), changed: true, live: true, switch: Some(true) },
                3 => Line::Setting { label: "ANOTHER", value: "BALANCED".into(), changed: false, live: false, switch: None },
                _ => Line::Action { text: "AN ACTION" },
            })
            .collect();
        let view = View { place: "SETTINGS", keys: &[], lines, picked: 13, about: ["", "", ""], note: "SAVED".into(), status: true, link: "", targets: vec![Some(0); 30], first: None };
        let start = Instant::now();
        let at = |s: f32| start + Duration::from_secs_f32(s);
        let write = |name: &str, p: &Canvas| {
            let rgb: Vec<u8> = p
                .pixels
                .iter()
                .flat_map(|c| {
                    let k = 1.0 - f32::from(c[3]) / 255.0;
                    [0.55f32, 0.35, 0.45].iter().enumerate().map(move |(i, bg)| (f32::from(c[i]) + bg * 255.0 * k).round() as u8).collect::<Vec<_>>()
                })
                .collect();
            crate::host::menu::tests::write_png(&dir.join(name), p.width, p.height, &rgb);
        };
        // Coming in: the lines one after another.
        let m = MenuMotion::new(&view, start, false);
        write("motion-enter.png", &menu_frame(&view, &mut ty, u, &mut None, &m, at(0.15)).0);
        // The highlight gliding down two lines, the list scrolling with it, a value and a switch
        // changing.
        let mut m = MenuMotion::new(&view, start, false);
        let mut next = View { picked: 15, ..view_copy(&view) };
        m.aim(&next, at(20.0), false);
        m.moved = Some(Moved { label: "ANOTHER", old: "QUALITY".into(), dir: 1.0, at: at(20.0) });
        write("motion-glide.png", &menu_frame(&next, &mut ty, u, &mut None, &m, at(20.0 + GLIDE_S * 0.4)).0);
        m.moved = Some(Moved { label: "A SWITCH", old: "OFF".into(), dir: 1.0, at: at(20.0) });
        next.picked = 14;
        write("motion-switch.png", &menu_frame(&next, &mut ty, u, &mut None, &m, at(20.0 + VALUE_S * 0.5)).0);
        // The pill with frame times: a stutter in them.
        let bins: Vec<f32> = (0..BINS).map(|i| if i == 17 { 61.0 } else { 24.0 + (i % 5) as f32 * 1.7 }).collect();
        for (name, fps) in [("pill-fast.png", 75.0), ("pill-fair.png", 33.0), ("pill-slow.png", 19.5)] {
            let shown = PillShown { fps, per: 1, bins: bins.clone(), graph: true };
            write(name, &pill_frame(&shown, &mut ty, u, &mut None));
        }
        // What making the pill again costs (its numbers easing, a span of the graph filled), and
        // a frame of the menu while something in it moves, at 1080 lines.
        let shown = PillShown { fps: 43.1, per: 2, bins: bins.clone(), graph: true };
        write("pill-fg.png", &pill_frame(&shown, &mut ty, u, &mut None));
        let mut kept = None;
        let _ = pill_frame(&shown, &mut ty, u, &mut kept);
        let began = Instant::now();
        for _ in 0..200 {
            std::hint::black_box(pill_frame(&shown, &mut ty, u, &mut kept));
        }
        eprintln!("a pill made again: {:.0} us", began.elapsed().as_secs_f64() * 1e6 / 200.0);
        let mut base = None;
        let _ = menu_frame(&next, &mut ty, u, &mut base, &m, at(20.0));
        let began = Instant::now();
        for i in 0..50 {
            std::hint::black_box(menu_frame(&next, &mut ty, u, &mut base, &m, at(20.0 + 0.002 * i as f32)));
        }
        eprintln!("a moving menu frame: {:.2} ms", began.elapsed().as_secs_f64() * 1e3 / 50.0);
    }

    /// The mouse finds a setting's name, the halves of its value, a switch, the header and what
    /// is off the panel, where they were drawn; the wheel scrolls three lines a notch, not past
    /// the ends.
    #[test]
    fn the_mouse_finds_what_was_drawn_and_the_wheel_scrolls() {
        let Some(mut ty) = Type::new(1.0) else {
            eprintln!("no Segoe UI: not drawn");
            return;
        };
        let view = View {
            place: "SETTINGS",
            keys: &[],
            lines: vec![
                Line::Heading("GROUP"),
                Line::Setting { label: "A SETTING", value: "QUALITY".into(), changed: false, live: false, switch: None },
                Line::Setting { label: "A SWITCH", value: "ON".into(), changed: false, live: true, switch: Some(true) },
                Line::Action { text: "CLOSE" },
            ],
            picked: 1,
            about: ["", "", ""],
            note: String::new(),
            status: false,
            link: "",
            targets: vec![None, Some(0), Some(1), Some(2)],
            first: None,
        };
        let now = Instant::now();
        let (picture, values) = menu_frame(&view, &mut ty, 1.0, &mut None, &MenuMotion::new(&view, now, true), now);
        let origin = (((1920 - picture.width) / 2) as f32, ((1080 - picture.height) / 2) as f32);
        let look = Look {
            layout: Some(Layout { origin, size: (1920.0, 1080.0), u: 1.0, scroll: 0.0, lines: 4, values: values.clone() }),
            ..Look::default()
        };
        // A place in the picture, as parts of the window.
        let hit = |x: f32, y: f32| look.hit((x + origin.0) / 1920.0, (y + origin.1) / 1080.0);
        let o = MARGIN;
        let mid = |line: usize| o + LIST_TOP + (line as f32 + 0.5) * SLOT;
        assert_eq!(hit(o + PAD + INSET + 10.0, mid(1)), Hit::Line(1));
        assert_eq!(hit(o + PAD + INSET + 10.0, mid(3)), Hit::Line(3));
        let &(_, x0, x1, switch) = values.iter().find(|v| v.0 == 1).expect("its value");
        assert!(!switch && x0 < x1);
        assert_eq!(hit(x0 + 3.0, mid(1)), Hit::Value(1, -1));
        assert_eq!(hit(x1 - 3.0, mid(1)), Hit::Value(1, 1));
        let &(_, x0, x1, switch) = values.iter().find(|v| v.0 == 2).expect("its switch");
        assert!(switch);
        assert_eq!(hit((x0 + x1) / 2.0, mid(2)), Hit::Switch(2));
        assert_eq!(hit(o + 100.0, o + 30.0), Hit::Panel);
        assert_eq!(hit(o - 10.0, mid(1)), Hit::Away);
        assert_eq!(Look::default().hit(0.5, 0.5), Hit::Away);
        // The wheel: down a notch is three lines on, up past the top stops there.
        let mut long = view_copy(&view);
        long.lines = (0..40).map(|_| Line::Action { text: "X" }).collect();
        long.targets = (0..40).map(Some).collect();
        long.picked = 0;
        let mut look = Look::default();
        assert!(look.wheel(-120, &long));
        assert_eq!(look.first(), Some(3));
        long.first = look.first();
        assert!(look.wheel(240, &long));
        assert_eq!(look.first(), Some(0));
        // Down past the bottom stops at the last whole list.
        long.first = Some(19);
        assert!(look.wheel(-360, &long));
        assert_eq!(look.first(), Some(20));
        long.first = look.first();
        assert!(!look.wheel(-120, &long));
        assert_eq!(look.first(), Some(20));
        look.follow();
        assert_eq!(look.first(), None);
    }

    /// Time eases every motion: none jumps, each has ended once its time is out.
    #[test]
    fn motions_are_timed_and_end() {
        let now = Instant::now();
        let later = |s: f32| now + Duration::from_secs_f32(s);
        let mut g = Glide::still(3.0, now, GLIDE_S);
        g.aim(4.0, now, 20.0);
        assert_eq!(g.now(now), 3.0);
        let half = g.now(later(GLIDE_S / 2.0));
        assert!(half > 3.5 && half < 4.0, "{half}");
        assert_eq!(g.now(later(GLIDE_S)), 4.0);
        assert!(!g.moving(later(GLIDE_S)));
        // Far off: there at once.
        g.aim(40.0, later(1.0), 20.0);
        assert_eq!(g.now(later(1.0)), 40.0);
        // The rate shown follows the rate measured, without jumping, and gets there.
        let mut p = PillMotion::default();
        p.tick(Rate { tenths: 300, per: 1 }, now, false);
        assert_eq!(p.shown, 30.0);
        p.tick(Rate { tenths: 600, per: 1 }, later(0.1), false);
        assert!(p.shown > 30.0 && p.shown < 45.0, "{}", p.shown);
        p.tick(Rate { tenths: 600, per: 1 }, later(3.0), false);
        assert_eq!(p.shown, 60.0);
        // The colour by frame time.
        assert_eq!(status(10.0), GOOD);
        assert_eq!(status(60.0), SLOW);
        assert!((status(33.4).0 - FAIR.0).abs() < 1e-3);
    }
}
