//! Procedural **Style 1 — Classic RAGE PC White** keycap and PC mouse icon
//! renderer.
//!
//! Generates crisp 4x-supersampled (rotated-grid SSAA + analytic SDF) RGBA
//! icons completely procedurally at runtime — zero binary assets, zero
//! proprietary bytes (`docs/asset-policy.md`).

use portside_core::mnk_bindings::{Direction, KeyGlyph, MouseHighlight};

/// Default render height (in pixels) for embedded Scaleform bitmap icons.
/// High enough to remain razor-sharp at 1080p, 1440p, and 4K UI scales.
pub const DEFAULT_ICON_HEIGHT: u32 = 96;

/// Straight (non-premultiplied) RGBA8 image buffer, top-to-bottom row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl RgbaImage {
    /// Creates a blank transparent image.
    pub fn new_transparent(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0u8; (width as usize) * (height as usize) * 4],
        }
    }

    /// Creates a solid-filled image.
    pub fn new_filled(width: u32, height: u32, color: [u8; 4]) -> Self {
        let count = (width as usize) * (height as usize);
        let mut rgba = Vec::with_capacity(count * 4);
        for _ in 0..count {
            rgba.extend_from_slice(&color);
        }
        Self {
            width,
            height,
            rgba,
        }
    }

    /// Alpha-blends a single straight-RGBA pixel onto `(x, y)` if in bounds.
    pub fn blend_pixel(&mut self, x: i32, y: i32, src: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let a = f32::from(src[3]) / 255.0;
        if a <= 0.0 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        let dst = &mut self.rgba[idx..idx + 4];
        let da = f32::from(dst[3]) / 255.0;
        let out_a = a + da * (1.0 - a);
        if out_a <= 1e-6 {
            dst.copy_from_slice(&[0, 0, 0, 0]);
            return;
        }
        for c in 0..3 {
            let sc = f32::from(src[c]) / 255.0;
            let dc = f32::from(dst[c]) / 255.0;
            let out_c = (sc * a + dc * da * (1.0 - a)) / out_a;
            dst[c] = (out_c.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        dst[3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    /// Composites `src` onto `self` with its top-left at `(dst_x, dst_y)`.
    pub fn blit_over(&mut self, src: &Self, dst_x: i32, dst_y: i32) {
        for sy in 0..src.height {
            let dy = dst_y + sy as i32;
            if dy < 0 || dy >= self.height as i32 {
                continue;
            }
            for sx in 0..src.width {
                let dx = dst_x + sx as i32;
                if dx < 0 || dx >= self.width as i32 {
                    continue;
                }
                let sidx = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
                let px = [
                    src.rgba[sidx],
                    src.rgba[sidx + 1],
                    src.rgba[sidx + 2],
                    src.rgba[sidx + 3],
                ];
                self.blend_pixel(dx, dy, px);
            }
        }
    }

    /// Converts straight RGBA8 pixels to SWF `DefineBitsLossless2` format-5
    /// premultiplied ARGB8 (`[A, R*A, G*A, B*A]`).
    pub fn to_swf_argb_premultiplied(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rgba.len());
        for px in self.rgba.chunks_exact(4) {
            let a = px[3];
            let premul = |c: u8| -> u8 { ((u16::from(c) * u16::from(a) + 127) / 255) as u8 };
            out.push(a);
            out.push(premul(px[0]));
            out.push(premul(px[1]));
            out.push(premul(px[2]));
        }
        out
    }
}

/// Renders a [`KeyGlyph`] in **Style 1 — Classic RAGE PC White** at the given
/// pixel height (typically [`DEFAULT_ICON_HEIGHT`]).
pub fn render_glyph(glyph: &KeyGlyph, height: u32) -> RgbaImage {
    let h = height.max(16);
    match glyph {
        KeyGlyph::KeyCap(label) => render_keycap(label, h, false),
        KeyGlyph::Mouse(highlight) => render_mouse(*highlight, h),
        KeyGlyph::WasdCluster { keys, highlight } => render_cluster(keys, *highlight, h),
        KeyGlyph::DpadCluster { keys, highlight } => render_cluster(keys, *highlight, h),
        KeyGlyph::Combo(left, right) => render_combo(left, right, h),
    }
}

/// 4x Rotated Grid Supersampling (RGSS) offsets in `[-0.5, +0.5]`.
const RGSS_4X: [(f32, f32); 4] = [
    (-0.375, -0.125),
    (0.125, -0.375),
    (0.375, 0.125),
    (-0.125, 0.375),
];

/// Style 1 — Classic RAGE PC White color palette (RGB in `0.0..=1.0`).
const FACE_TOP: [f32; 3] = [248.0 / 255.0, 250.0 / 255.0, 252.0 / 255.0]; // #f8fafc
const FACE_BOT: [f32; 3] = [226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0]; // #e2e8f0
const BEVEL_TOP: [f32; 3] = [203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0]; // #cbd5e1
const BEVEL_BOT: [f32; 3] = [148.0 / 255.0, 163.0 / 255.0, 184.0 / 255.0]; // #94a3b8
const INK_DARK: [f32; 3] = [15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0]; // #0f172a
const ACTIVE_TOP: [f32; 3] = [30.0 / 255.0, 41.0 / 255.0, 59.0 / 255.0]; // #1e293b
const SHADOW_RGB: [f32; 3] = [2.0 / 255.0, 6.0 / 255.0, 23.0 / 255.0]; // #020617
const WHITE_RGB: [f32; 3] = [1.0, 1.0, 1.0];

// Recessed / inactive keycap colors for directional cluster emphasis.
const DIM_FACE_TOP: [f32; 3] = [148.0 / 255.0, 163.0 / 255.0, 184.0 / 255.0]; // #94a3b8
const DIM_FACE_BOT: [f32; 3] = [100.0 / 255.0, 116.0 / 255.0, 139.0 / 255.0]; // #64748b
const DIM_BEVEL: [f32; 3] = [71.0 / 255.0, 85.0 / 255.0, 105.0 / 255.0]; // #475569

/// Premultiplied linear-ish RGBA helper for clean Porter-Duff over blending.
#[derive(Clone, Copy, Default)]
struct Premul {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl Premul {
    fn from_straight(rgb: [f32; 3], a: f32) -> Self {
        let a = a.clamp(0.0, 1.0);
        Self {
            r: rgb[0] * a,
            g: rgb[1] * a,
            b: rgb[2] * a,
            a,
        }
    }

    fn over(self, dst: Self) -> Self {
        let inv = 1.0 - self.a;
        Self {
            r: self.r + dst.r * inv,
            g: self.g + dst.g * inv,
            b: self.b + dst.b * inv,
            a: self.a + dst.a * inv,
        }
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed distance to an axis-aligned rounded rectangle centered at `(cx, cy)`
/// with half-extents `(hx, hy)` and corner radius `r`. Negative inside.
#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let r = r.min(hx).min(hy).max(0.0);
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    ox.hypot(oy) + qx.max(qy).min(0.0) - r
}

/// Unsigned distance from point `(px, py)` to line segment `(ax, ay)-(bx, by)`.
#[inline]
fn dist_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let len_sq = vx * vx + vy * vy;
    if len_sq <= 1e-8 {
        return wx.hypot(wy);
    }
    let t = ((wx * vx + wy * vy) / len_sq).clamp(0.0, 1.0);
    (px - (ax + t * vx)).hypot(py - (ay + t * vy))
}

/// Signed distance to a triangle `(ax,ay), (bx,by), (cx,cy)` (negative inside).
fn sd_triangle(px: f32, py: f32, a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    let e0 = (b.0 - a.0, b.1 - a.1);
    let e1 = (c.0 - b.0, c.1 - b.1);
    let e2 = (a.0 - c.0, a.1 - c.1);

    let v0 = (px - a.0, py - a.1);
    let v1 = (px - b.0, py - b.1);
    let v2 = (px - c.0, py - c.1);

    let d0 = dist_segment(px, py, a.0, a.1, b.0, b.1);
    let d1 = dist_segment(px, py, b.0, b.1, c.0, c.1);
    let d2 = dist_segment(px, py, c.0, c.1, a.0, a.1);
    let d = d0.min(d1).min(d2);

    let s = (e0.0 * e2.1 - e0.1 * e2.0).signum();
    let c0 = s * (v0.0 * e0.1 - v0.1 * e0.0);
    let c1 = s * (v1.0 * e1.1 - v1.1 * e1.0);
    let c2 = s * (v2.0 * e2.1 - v2.1 * e2.0);
    if c0 >= 0.0 && c1 >= 0.0 && c2 >= 0.0 {
        -d
    } else {
        d
    }
}

/// Renders an image by evaluating `sample(x, y)` with 4x rotated-grid SSAA.
fn render_ssaa<F: Fn(f32, f32) -> Premul>(width: u32, height: u32, sample: F) -> RgbaImage {
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        let fy = y as f32 + 0.5;
        for x in 0..width {
            let fx = x as f32 + 0.5;
            let mut acc = Premul::default();
            for &(ox, oy) in &RGSS_4X {
                let s = sample(fx + ox, fy + oy);
                acc.r += s.r;
                acc.g += s.g;
                acc.b += s.b;
                acc.a += s.a;
            }
            acc.r *= 0.25;
            acc.g *= 0.25;
            acc.b *= 0.25;
            acc.a *= 0.25;

            let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
            if acc.a > 1e-5 {
                let inv_a = 1.0 / acc.a;
                rgba[idx] = ((acc.r * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 1] = ((acc.g * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 2] = ((acc.b * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 3] = (acc.a.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    RgbaImage {
        width,
        height,
        rgba,
    }
}

/// Precomputed line segments for a label string in image pixel coordinates.
struct TextLayout {
    segments: Vec<(f32, f32, f32, f32)>,
    stroke_radius: f32,
}

impl TextLayout {
    fn build(text: &str, cx: f32, cy: f32, max_w: f32, max_h: f32) -> Self {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            return Self {
                segments: Vec::new(),
                stroke_radius: 1.0,
            };
        }

        let char_aspect = 0.68_f32;
        let gap_ratio = 0.24_f32;
        let total_units =
            chars.len() as f32 * char_aspect + (chars.len().saturating_sub(1)) as f32 * gap_ratio;

        let h_from_w = if total_units > 0.0 {
            max_w / total_units
        } else {
            max_h
        };
        let char_h = max_h.min(h_from_w);
        let char_w = char_h * char_aspect;
        let gap = char_h * gap_ratio;
        let total_w =
            chars.len() as f32 * char_w + (chars.len().saturating_sub(1)) as f32 * gap;
        let start_x = cx - total_w * 0.5;
        let start_y = cy - char_h * 0.5;
        let stroke_radius = (char_h * 0.115).max(1.1);

        let mut segments = Vec::new();
        for (i, &ch) in chars.iter().enumerate() {
            let ox = start_x + i as f32 * (char_w + gap);
            for &(x0, y0, x1, y1) in glyph_strokes(ch) {
                segments.push((
                    ox + x0 * char_w,
                    start_y + y0 * char_h,
                    ox + x1 * char_w,
                    start_y + y1 * char_h,
                ));
            }
        }
        Self {
            segments,
            stroke_radius,
        }
    }

    #[inline]
    fn signed_dist(&self, px: f32, py: f32) -> f32 {
        let mut d = f32::INFINITY;
        for &(x0, y0, x1, y1) in &self.segments {
            let sd = dist_segment(px, py, x0, y0, x1, y1);
            if sd < d {
                d = sd;
            }
        }
        d - self.stroke_radius
    }
}

/// Renders a single Style 1 Classic RAGE PC White keycap.
fn render_keycap(label: &str, height: u32, dimmed: bool) -> RgbaImage {
    let char_count = label.chars().count();
    let aspect = match char_count {
        0 | 1 => 1.0,
        2 => 1.18,
        3 => 1.38,
        4 => 1.56,
        _ => 1.78,
    };
    let width = ((height as f32) * aspect).round().max(height as f32) as u32;
    let wf = width as f32;
    let hf = height as f32;

    let pad = (hf * 0.065).max(2.0);
    let cap_w = wf - 2.0 * pad;
    let cap_h = hf - 2.0 * pad;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let hx = cap_w * 0.5;
    let hy = cap_h * 0.5;
    let radius = cap_h * 0.22;
    let border = (hf * 0.036).clamp(1.6, 4.0);
    let bevel_h = (cap_h * 0.115).max(2.0);
    let shadow_off_y = (hf * 0.032).max(1.5);
    let shadow_blur = (hf * 0.045).max(2.0);

    // Top face sits slightly higher inside the outer keycap to reveal the 3D bottom ledge.
    let face_hx = (hx - border).max(1.0);
    let face_hy = ((cap_h - 2.0 * border - bevel_h) * 0.5).max(1.0);
    let face_cy = (cy - hy + border) + face_hy;
    let face_r = (radius - border * 0.75).max(2.0);

    let text_max_h = match char_count {
        0 | 1 => face_hy * 1.16,
        2 => face_hy * 0.96,
        3 => face_hy * 0.84,
        4 => face_hy * 0.76,
        _ => face_hy * 0.70,
    };
    let text_max_w = face_hx * 1.58;
    let text = TextLayout::build(label, cx, face_cy, text_max_w, text_max_h);

    let (top_col, bot_col, bevel_top, bevel_bot) = if dimmed {
        (DIM_FACE_TOP, DIM_FACE_BOT, DIM_BEVEL, DIM_BEVEL)
    } else {
        (FACE_TOP, FACE_BOT, BEVEL_TOP, BEVEL_BOT)
    };

    render_ssaa(width, height, |px, py| {
        let mut out = Premul::default();

        // 1. Soft outer drop shadow for bright-sky contrast.
        let d_shadow = sd_rounded_box(px, py, cx, cy + shadow_off_y, hx, hy, radius);
        if d_shadow < shadow_blur {
            let shadow_a = (1.0 - smoothstep(-shadow_blur * 0.25, shadow_blur, d_shadow)) * 0.36;
            out = Premul::from_straight(SHADOW_RGB, shadow_a).over(out);
        }

        // 2. Outer crisp #0f172a border silhouette.
        let d_outer = sd_rounded_box(px, py, cx, cy, hx, hy, radius);
        let a_outer = 1.0 - smoothstep(-0.6, 0.6, d_outer);
        if a_outer > 0.0 {
            out = Premul::from_straight(INK_DARK, a_outer).over(out);
        }

        // 3. Inner keycap body (shows as 3D bottom bevel ledge below the raised face).
        let d_inner = sd_rounded_box(
            px,
            py,
            cx,
            cy,
            (hx - border).max(1.0),
            (hy - border).max(1.0),
            (radius - border * 0.7).max(1.5),
        );
        let a_inner = 1.0 - smoothstep(-0.5, 0.5, d_inner);
        if a_inner > 0.0 {
            let t_bevel = ((py - (cy + hy - border - bevel_h)) / bevel_h).clamp(0.0, 1.0);
            let bevel_col = lerp3(bevel_top, bevel_bot, t_bevel);
            out = Premul::from_straight(bevel_col, a_inner).over(out);
        }

        // 4. Raised keycap face with Style 1 vertical gradient (#f8fafc -> #e2e8f0).
        let d_face = sd_rounded_box(px, py, cx, face_cy, face_hx, face_hy, face_r);
        let a_face = 1.0 - smoothstep(-0.5, 0.5, d_face);
        if a_face > 0.0 {
            let t = ((py - (face_cy - face_hy)) / (2.0 * face_hy)).clamp(0.0, 1.0);
            let mut face_col = lerp3(top_col, bot_col, t);

            // Crisp top inner specular rim (#ffffff).
            if !dimmed {
                let top_dist = py - (face_cy - face_hy);
                let rim = (1.0 - smoothstep(0.0, (hf * 0.04).max(1.5), top_dist))
                    * (1.0 - smoothstep(-2.5, -0.5, d_face));
                if rim > 0.0 {
                    face_col = lerp3(face_col, WHITE_RGB, rim * 0.85);
                }
            }
            out = Premul::from_straight(face_col, a_face).over(out);
        }

        // 5. Bold geometric sans-serif text (#0f172a).
        if !text.segments.is_empty() {
            let d_txt = text.signed_dist(px, py);
            let a_txt = 1.0 - smoothstep(-0.6, 0.6, d_txt);
            if a_txt > 0.0 {
                out = Premul::from_straight(INK_DARK, a_txt * a_face.max(0.0)).over(out);
            }
        }

        out
    })
}

/// Renders a crisp Style 1 PC mouse icon with optional button highlight or motion arrows.
fn render_mouse(highlight: MouseHighlight, height: u32) -> RgbaImage {
    let has_arrows = matches!(
        highlight,
        MouseHighlight::Move
            | MouseHighlight::MoveHorizontal
            | MouseHighlight::MoveVertical
            | MouseHighlight::Wheel
    );
    let aspect = match highlight {
        MouseHighlight::Move | MouseHighlight::MoveHorizontal => 1.12,
        MouseHighlight::Side4 | MouseHighlight::Side5 => 0.96,
        _ => 0.88,
    };
    let width = ((height as f32) * aspect).round().max(16.0) as u32;
    let wf = width as f32;
    let hf = height as f32;

    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let body_scale = if has_arrows { 0.68 } else { 0.84 };
    let body_h = hf * body_scale;
    let body_w = body_h * 0.66;
    let hx = body_w * 0.5;
    let hy = body_h * 0.5;
    let radius = body_w * 0.44;
    let border = (hf * 0.034).clamp(1.6, 3.6);
    let seam_y = cy - hy * 0.14;
    let seam_half = (border * 0.52).max(0.9);
    let wheel_hx = (body_w * 0.095).max(2.0);
    let wheel_hy = (body_h * 0.125).max(3.5);
    let wheel_cy = cy - hy * 0.50;
    let shadow_off_y = (hf * 0.03).max(1.5);
    let shadow_blur = (hf * 0.04).max(2.0);

    // Side thumb buttons on the left outer flank (for Side4 / Side5).
    let side_x = cx - hx - border * 0.55;
    let side_hx = (border * 0.95).max(2.0);
    let side_hy = (body_h * 0.105).max(3.0);
    let side5_cy = cy - hy * 0.02; // forward (upper thumb button)
    let side4_cy = cy + hy * 0.28; // back (lower thumb button)

    // Motion arrow triangles (outside the mouse silhouette).
    let arrow_gap = hf * 0.055;
    let arrow_len = hf * 0.115;
    let arrow_hw = hf * 0.095;
    let arrow_stroke = (border * 0.72).max(1.4);

    let show_lr = matches!(
        highlight,
        MouseHighlight::Move | MouseHighlight::MoveHorizontal
    );
    let show_ud = matches!(
        highlight,
        MouseHighlight::Move | MouseHighlight::MoveVertical | MouseHighlight::Wheel
    );

    let tri_up = (
        (cx, cy - hy - arrow_gap - arrow_len),
        (cx - arrow_hw, cy - hy - arrow_gap),
        (cx + arrow_hw, cy - hy - arrow_gap),
    );
    let tri_down = (
        (cx, cy + hy + arrow_gap + arrow_len),
        (cx + arrow_hw, cy + hy + arrow_gap),
        (cx - arrow_hw, cy + hy + arrow_gap),
    );
    let tri_left = (
        (cx - hx - arrow_gap - arrow_len, cy),
        (cx - hx - arrow_gap, cy + arrow_hw),
        (cx - hx - arrow_gap, cy - arrow_hw),
    );
    let tri_right = (
        (cx + hx + arrow_gap + arrow_len, cy),
        (cx + hx + arrow_gap, cy - arrow_hw),
        (cx + hx + arrow_gap, cy + arrow_hw),
    );

    render_ssaa(width, height, |px, py| {
        let mut out = Premul::default();

        // 1. Soft drop shadow under mouse body.
        let d_shadow = sd_rounded_box(px, py, cx, cy + shadow_off_y, hx, hy, radius);
        if d_shadow < shadow_blur {
            let sa = (1.0 - smoothstep(-shadow_blur * 0.2, shadow_blur, d_shadow)) * 0.36;
            out = Premul::from_straight(SHADOW_RGB, sa).over(out);
        }

        // 2. Side thumb button nubs when showing Side4 / Side5.
        if matches!(highlight, MouseHighlight::Side4 | MouseHighlight::Side5) {
            for &(btn_cy, is_active) in &[
                (side5_cy, highlight == MouseHighlight::Side5),
                (side4_cy, highlight == MouseHighlight::Side4),
            ] {
                let d_btn = sd_rounded_box(px, py, side_x, btn_cy, side_hx, side_hy, side_hx * 0.6);
                let a_btn = 1.0 - smoothstep(-0.5, 0.5, d_btn);
                if a_btn > 0.0 {
                    let col = if is_active { INK_DARK } else { BEVEL_BOT };
                    out = Premul::from_straight(col, a_btn).over(out);
                }
            }
        }

        // 3. Outer crisp #0f172a mouse silhouette border.
        let d_outer = sd_rounded_box(px, py, cx, cy, hx, hy, radius);
        let a_outer = 1.0 - smoothstep(-0.6, 0.6, d_outer);
        if a_outer > 0.0 {
            out = Premul::from_straight(INK_DARK, a_outer).over(out);
        }

        // 4. Inner mouse body with Style 1 white gradient + subtle bottom shading.
        let inner_hx = (hx - border).max(1.0);
        let inner_hy = (hy - border).max(1.0);
        let inner_r = (radius - border * 0.85).max(2.0);
        let d_inner = sd_rounded_box(px, py, cx, cy, inner_hx, inner_hy, inner_r);
        let a_inner = 1.0 - smoothstep(-0.5, 0.5, d_inner);
        if a_inner > 0.0 {
            let t = ((py - (cy - inner_hy)) / (2.0 * inner_hy)).clamp(0.0, 1.0);
            let mut body_col = lerp3(FACE_TOP, FACE_BOT, t);
            // Subtle bottom 3D bevel curvature.
            if t > 0.82 {
                let bt = (t - 0.82) / 0.18;
                body_col = lerp3(body_col, BEVEL_TOP, bt * 0.75);
            }

            // Highlight active left or right mouse button quadrant in crisp dark slate.
            let in_top_zone = py < seam_y;
            let active_lmb = highlight == MouseHighlight::Left && in_top_zone && px < cx;
            let active_rmb = highlight == MouseHighlight::Right && in_top_zone && px > cx;
            if active_lmb || active_rmb {
                let qt = ((py - (cy - inner_hy)) / (seam_y - (cy - inner_hy))).clamp(0.0, 1.0);
                body_col = lerp3(ACTIVE_TOP, INK_DARK, qt);
            }

            out = Premul::from_straight(body_col, a_inner).over(out);

            // Crisp seam lines (horizontal button divider + vertical center divider in upper half).
            let d_hseam = (py - seam_y).abs() - seam_half;
            let d_vseam = if py <= seam_y {
                (px - cx).abs() - seam_half
            } else {
                f32::INFINITY
            };
            let d_seam = d_hseam.min(d_vseam);
            let a_seam = (1.0 - smoothstep(-0.5, 0.5, d_seam)) * a_inner;
            if a_seam > 0.0 {
                out = Premul::from_straight(INK_DARK, a_seam).over(out);
            }

            // Scroll wheel pill (with crisp contrast halo if LMB/RMB is dark).
            let wheel_outer = sd_rounded_box(
                px,
                py,
                cx,
                wheel_cy,
                wheel_hx + seam_half * 1.1,
                wheel_hy + seam_half * 1.1,
                wheel_hx + seam_half,
            );
            let a_w_outer = (1.0 - smoothstep(-0.5, 0.5, wheel_outer)) * a_inner;
            if a_w_outer > 0.0 {
                let rim_col = if matches!(highlight, MouseHighlight::Left | MouseHighlight::Right) {
                    FACE_TOP
                } else {
                    INK_DARK
                };
                out = Premul::from_straight(rim_col, a_w_outer).over(out);
            }

            let d_wheel = sd_rounded_box(px, py, cx, wheel_cy, wheel_hx, wheel_hy, wheel_hx);
            let a_wheel = (1.0 - smoothstep(-0.5, 0.5, d_wheel)) * a_inner;
            if a_wheel > 0.0 {
                let wheel_col = if matches!(
                    highlight,
                    MouseHighlight::Middle | MouseHighlight::Wheel
                ) {
                    INK_DARK
                } else {
                    BEVEL_TOP
                };
                out = Premul::from_straight(wheel_col, a_wheel).over(out);
            }
        }

        // 5. Crisp directional motion arrows (white fill with #0f172a outline).
        let draw_tri = |acc: Premul, tri: ((f32, f32), (f32, f32), (f32, f32))| -> Premul {
            let d = sd_triangle(px, py, tri.0, tri.1, tri.2);
            let a_stroke = 1.0 - smoothstep(-0.5, 0.5, d - arrow_stroke);
            let mut acc = if a_stroke > 0.0 {
                Premul::from_straight(INK_DARK, a_stroke).over(acc)
            } else {
                acc
            };
            let a_fill = 1.0 - smoothstep(-0.5, 0.5, d);
            if a_fill > 0.0 {
                acc = Premul::from_straight(FACE_TOP, a_fill).over(acc);
            }
            acc
        };
        if show_ud {
            out = draw_tri(out, tri_up);
            out = draw_tri(out, tri_down);
        }
        if show_lr {
            out = draw_tri(out, tri_left);
            out = draw_tri(out, tri_right);
        }

        out
    })
}

/// Renders a compact inverted-T 4-key cluster (`[up, left, down, right]`).
fn render_cluster(keys: &[String; 4], highlight: Option<Direction>, height: u32) -> RgbaImage {
    let key_h = ((height as f32) * 0.50).round().max(16.0) as u32;
    let gap = ((height as f32) * 0.025).round().max(1.0) as i32;

    let is_active = |idx: usize| -> bool {
        match highlight {
            None | Some(Direction::All) => true,
            Some(Direction::Up) => idx == 0,
            Some(Direction::Left) => idx == 1,
            Some(Direction::Down) => idx == 2,
            Some(Direction::Right) => idx == 3,
            Some(Direction::Vertical) => idx == 0 || idx == 2,
            Some(Direction::Horizontal) => idx == 1 || idx == 3,
        }
    };

    let up = render_keycap(&keys[0], key_h, !is_active(0));
    let left = render_keycap(&keys[1], key_h, !is_active(1));
    let down = render_keycap(&keys[2], key_h, !is_active(2));
    let right = render_keycap(&keys[3], key_h, !is_active(3));

    let bot_w = left.width as i32 + down.width as i32 + right.width as i32 + 2 * gap;
    let total_w = bot_w.max(up.width as i32) as u32;
    let total_h = (key_h as i32 * 2 + gap).max(height as i32) as u32;

    let mut canvas = RgbaImage::new_transparent(total_w, total_h);
    let y0 = ((total_h as i32) - (key_h as i32 * 2 + gap)) / 2;
    let y1 = y0 + key_h as i32 + gap;

    let bot_x0 = (total_w as i32 - bot_w) / 2;
    let down_x = bot_x0 + left.width as i32 + gap;
    let up_x = down_x + (down.width as i32 - up.width as i32) / 2;

    canvas.blit_over(&up, up_x, y0);
    canvas.blit_over(&left, bot_x0, y1);
    canvas.blit_over(&down, down_x, y1);
    canvas.blit_over(&right, down_x + down.width as i32 + gap, y1);
    canvas
}

/// Renders two glyphs joined by a high-contrast Style 1 `+` separator.
fn render_combo(left: &KeyGlyph, right: &KeyGlyph, height: u32) -> RgbaImage {
    let a = render_glyph(left, height);
    let b = render_glyph(right, height);
    let plus_w = ((height as f32) * 0.34).round().max(12.0) as u32;
    let total_w = a.width + plus_w + b.width;
    let mut canvas = RgbaImage::new_transparent(total_w, height);
    canvas.blit_over(&a, 0, (height as i32 - a.height as i32) / 2);
    canvas.blit_over(&b, (a.width + plus_w) as i32, (height as i32 - b.height as i32) / 2);

    // Crisp outlined white `+` between the two icons.
    let plus_cx = a.width as f32 + plus_w as f32 * 0.5;
    let plus_cy = height as f32 * 0.5;
    let arm = (height as f32 * 0.13).max(3.0);
    let fill_r = (height as f32 * 0.036).max(1.4);
    let outline_r = fill_r + (height as f32 * 0.028).max(1.2);

    let x_start = a.width.saturating_sub(2);
    let x_end = (a.width + plus_w + 2).min(total_w);
    for y in 0..height {
        let fy = y as f32 + 0.5;
        for x in x_start..x_end {
            let fx = x as f32 + 0.5;
            let dh = dist_segment(fx, fy, plus_cx - arm, plus_cy, plus_cx + arm, plus_cy);
            let dv = dist_segment(fx, fy, plus_cx, plus_cy - arm, plus_cx, plus_cy + arm);
            let d = dh.min(dv);
            let a_out = 1.0 - smoothstep(-0.6, 0.6, d - outline_r);
            if a_out > 0.0 {
                canvas.blend_pixel(
                    x as i32,
                    y as i32,
                    [15, 23, 42, (a_out * 255.0).round() as u8],
                );
            }
            let a_in = 1.0 - smoothstep(-0.6, 0.6, d - fill_r);
            if a_in > 0.0 {
                canvas.blend_pixel(
                    x as i32,
                    y as i32,
                    [248, 250, 252, (a_in * 255.0).round() as u8],
                );
            }
        }
    }
    canvas
}

/// Stamps crisp anti-aliased diagnostic text onto `img` (used by Stage 0 contact sheets).
pub fn draw_label(img: &mut RgbaImage, text: &str, left_x: f32, top_y: f32, char_h: f32, color: [u8; 4]) {
    let char_w = char_h * 0.64;
    let gap = char_h * 0.24;
    let stroke_r = (char_h * 0.105).max(0.85);
    let mut segments = Vec::new();
    for (i, ch) in text.chars().enumerate() {
        let ox = left_x + i as f32 * (char_w + gap);
        for &(x0, y0, x1, y1) in glyph_strokes(ch) {
            segments.push((
                ox + x0 * char_w,
                top_y + y0 * char_h,
                ox + x1 * char_w,
                top_y + y1 * char_h,
            ));
        }
    }
    if segments.is_empty() {
        return;
    }
    let min_x = (left_x - stroke_r - 1.0).floor().max(0.0) as u32;
    let max_x = (left_x + text.chars().count() as f32 * (char_w + gap) + stroke_r + 1.0)
        .ceil()
        .min(img.width as f32) as u32;
    let min_y = (top_y - stroke_r - 1.0).floor().max(0.0) as u32;
    let max_y = (top_y + char_h + stroke_r + 1.0)
        .ceil()
        .min(img.height as f32) as u32;

    for y in min_y..max_y {
        let py = y as f32 + 0.5;
        for x in min_x..max_x {
            let px = x as f32 + 0.5;
            let mut d = f32::INFINITY;
            for &(x0, y0, x1, y1) in &segments {
                let sd = dist_segment(px, py, x0, y0, x1, y1);
                if sd < d {
                    d = sd;
                }
            }
            let cov = 1.0 - smoothstep(-0.6, 0.6, d - stroke_r);
            if cov > 0.01 {
                let a = (f32::from(color[3]) * cov).round() as u8;
                img.blend_pixel(x as i32, y as i32, [color[0], color[1], color[2], a]);
            }
        }
    }
}

/// Encodes an [`RgbaImage`] as a standard 8-bit RGBA PNG using `zlib-rs`
/// (pure Rust, zero external image-crate dependency; used for Stage 0 probe sheets).
pub fn encode_png(img: &RgbaImage) -> Option<Vec<u8>> {
    if img.width == 0 || img.height == 0 {
        return None;
    }
    let row_bytes = (img.width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * (img.height as usize));
    for y in 0..(img.height as usize) {
        raw.push(0u8); // PNG filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&img.rgba[start..start + row_bytes]);
    }
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (packed, rc) =
        zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(6));
    if rc != zlib_rs::ReturnCode::Ok {
        return None;
    }
    let idat = packed.to_vec();

    let mut out = Vec::with_capacity(64 + idat.len());
    // Standard PNG magic signature.
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&img.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&img.height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type: RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    push_png_chunk(&mut out, *b"IHDR", &ihdr);
    push_png_chunk(&mut out, *b"IDAT", &idat);
    push_png_chunk(&mut out, *b"IEND", &[]);
    Some(out)
}

fn push_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let crc = zlib_rs::crc32::crc32(0, &kind);
    let crc = zlib_rs::crc32::crc32(crc, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Clean bold geometric sans-serif stroke definitions in normalized `[0, 1] x [0, 1]`.
#[rustfmt::skip]
fn glyph_strokes(ch: char) -> &'static [(f32, f32, f32, f32)] {
    match ch.to_ascii_uppercase() {
        'A' => &[
            (0.08, 1.00, 0.50, 0.00), (0.50, 0.00, 0.92, 1.00), (0.24, 0.67, 0.76, 0.67),
        ],
        'B' => &[
            (0.12, 0.00, 0.12, 1.00),
            (0.12, 0.00, 0.62, 0.00), (0.62, 0.00, 0.84, 0.12), (0.84, 0.12, 0.84, 0.34),
            (0.84, 0.34, 0.62, 0.47), (0.12, 0.47, 0.66, 0.47),
            (0.66, 0.47, 0.90, 0.60), (0.90, 0.60, 0.90, 0.86),
            (0.90, 0.86, 0.66, 1.00), (0.66, 1.00, 0.12, 1.00),
        ],
        'C' => &[
            (0.88, 0.22, 0.72, 0.03), (0.72, 0.03, 0.34, 0.03), (0.34, 0.03, 0.12, 0.22),
            (0.12, 0.22, 0.12, 0.78), (0.12, 0.78, 0.34, 0.97), (0.34, 0.97, 0.72, 0.97),
            (0.72, 0.97, 0.88, 0.78),
        ],
        'D' => &[
            (0.12, 0.00, 0.12, 1.00), (0.12, 0.00, 0.56, 0.00),
            (0.56, 0.00, 0.86, 0.20), (0.86, 0.20, 0.86, 0.80),
            (0.86, 0.80, 0.56, 1.00), (0.56, 1.00, 0.12, 1.00),
        ],
        'E' => &[
            (0.14, 0.00, 0.14, 1.00), (0.14, 0.00, 0.88, 0.00),
            (0.14, 0.49, 0.76, 0.49), (0.14, 1.00, 0.88, 1.00),
        ],
        'F' => &[
            (0.14, 0.00, 0.14, 1.00), (0.14, 0.00, 0.88, 0.00), (0.14, 0.49, 0.76, 0.49),
        ],
        'G' => &[
            (0.88, 0.22, 0.72, 0.03), (0.72, 0.03, 0.34, 0.03), (0.34, 0.03, 0.12, 0.22),
            (0.12, 0.22, 0.12, 0.78), (0.12, 0.78, 0.34, 0.97), (0.34, 0.97, 0.74, 0.97),
            (0.74, 0.97, 0.88, 0.80), (0.88, 0.80, 0.88, 0.52), (0.88, 0.52, 0.54, 0.52),
        ],
        'H' => &[
            (0.12, 0.00, 0.12, 1.00), (0.88, 0.00, 0.88, 1.00), (0.12, 0.49, 0.88, 0.49),
        ],
        'I' => &[
            (0.50, 0.00, 0.50, 1.00), (0.24, 0.00, 0.76, 0.00), (0.24, 1.00, 0.76, 1.00),
        ],
        'J' => &[
            (0.76, 0.00, 0.76, 0.76), (0.76, 0.76, 0.58, 0.97),
            (0.58, 0.97, 0.30, 0.97), (0.30, 0.97, 0.12, 0.78),
        ],
        'K' => &[
            (0.14, 0.00, 0.14, 1.00), (0.88, 0.00, 0.16, 0.54), (0.36, 0.40, 0.90, 1.00),
        ],
        'L' => &[
            (0.16, 0.00, 0.16, 1.00), (0.16, 1.00, 0.88, 1.00),
        ],
        'M' => &[
            (0.08, 1.00, 0.08, 0.00), (0.08, 0.00, 0.50, 0.62),
            (0.50, 0.62, 0.92, 0.00), (0.92, 0.00, 0.92, 1.00),
        ],
        'N' => &[
            (0.12, 1.00, 0.12, 0.00), (0.12, 0.00, 0.88, 1.00), (0.88, 1.00, 0.88, 0.00),
        ],
        'O' => &[
            (0.32, 0.03, 0.68, 0.03), (0.68, 0.03, 0.88, 0.22), (0.88, 0.22, 0.88, 0.78),
            (0.88, 0.78, 0.68, 0.97), (0.68, 0.97, 0.32, 0.97), (0.32, 0.97, 0.12, 0.78),
            (0.12, 0.78, 0.12, 0.22), (0.12, 0.22, 0.32, 0.03),
        ],
        'P' => &[
            (0.14, 0.00, 0.14, 1.00), (0.14, 0.00, 0.66, 0.00), (0.66, 0.00, 0.88, 0.14),
            (0.88, 0.14, 0.88, 0.40), (0.88, 0.40, 0.66, 0.54), (0.66, 0.54, 0.14, 0.54),
        ],
        'Q' => &[
            (0.32, 0.03, 0.68, 0.03), (0.68, 0.03, 0.88, 0.22), (0.88, 0.22, 0.88, 0.74),
            (0.88, 0.74, 0.68, 0.94), (0.68, 0.94, 0.32, 0.94), (0.32, 0.94, 0.12, 0.74),
            (0.12, 0.74, 0.12, 0.22), (0.12, 0.22, 0.32, 0.03), (0.58, 0.68, 0.94, 1.02),
        ],
        'R' => &[
            (0.14, 0.00, 0.14, 1.00), (0.14, 0.00, 0.66, 0.00), (0.66, 0.00, 0.88, 0.14),
            (0.88, 0.14, 0.88, 0.38), (0.88, 0.38, 0.66, 0.52), (0.66, 0.52, 0.14, 0.52),
            (0.54, 0.52, 0.88, 1.00),
        ],
        'S' => &[
            (0.86, 0.18, 0.68, 0.03), (0.68, 0.03, 0.30, 0.03), (0.30, 0.03, 0.12, 0.18),
            (0.12, 0.18, 0.12, 0.34), (0.12, 0.34, 0.30, 0.46), (0.30, 0.46, 0.70, 0.54),
            (0.70, 0.54, 0.88, 0.67), (0.88, 0.67, 0.88, 0.84), (0.88, 0.84, 0.68, 0.97),
            (0.68, 0.97, 0.28, 0.97), (0.28, 0.97, 0.12, 0.82),
        ],
        'T' => &[
            (0.06, 0.00, 0.94, 0.00), (0.50, 0.00, 0.50, 1.00),
        ],
        'U' => &[
            (0.12, 0.00, 0.12, 0.76), (0.12, 0.76, 0.32, 0.97),
            (0.32, 0.97, 0.68, 0.97), (0.68, 0.97, 0.88, 0.76), (0.88, 0.76, 0.88, 0.00),
        ],
        'V' => &[
            (0.08, 0.00, 0.50, 1.00), (0.50, 1.00, 0.92, 0.00),
        ],
        'W' => &[
            (0.04, 0.00, 0.24, 1.00), (0.24, 1.00, 0.50, 0.36),
            (0.50, 0.36, 0.76, 1.00), (0.76, 1.00, 0.96, 0.00),
        ],
        'X' => &[
            (0.10, 0.00, 0.90, 1.00), (0.90, 0.00, 0.10, 1.00),
        ],
        'Y' => &[
            (0.08, 0.00, 0.50, 0.50), (0.92, 0.00, 0.50, 0.50), (0.50, 0.50, 0.50, 1.00),
        ],
        'Z' => &[
            (0.10, 0.00, 0.90, 0.00), (0.90, 0.00, 0.10, 1.00), (0.10, 1.00, 0.90, 1.00),
        ],
        '0' => &[
            (0.32, 0.03, 0.68, 0.03), (0.68, 0.03, 0.86, 0.22), (0.86, 0.22, 0.86, 0.78),
            (0.86, 0.78, 0.68, 0.97), (0.68, 0.97, 0.32, 0.97), (0.32, 0.97, 0.14, 0.78),
            (0.14, 0.78, 0.14, 0.22), (0.14, 0.22, 0.32, 0.03), (0.22, 0.78, 0.78, 0.22),
        ],
        '1' => &[
            (0.24, 0.20, 0.54, 0.00), (0.54, 0.00, 0.54, 1.00), (0.22, 1.00, 0.82, 1.00),
        ],
        '2' => &[
            (0.14, 0.24, 0.32, 0.03), (0.32, 0.03, 0.70, 0.03), (0.70, 0.03, 0.86, 0.20),
            (0.86, 0.20, 0.86, 0.38), (0.86, 0.38, 0.12, 1.00), (0.12, 1.00, 0.88, 1.00),
        ],
        '3' => &[
            (0.16, 0.14, 0.34, 0.03), (0.34, 0.03, 0.70, 0.03), (0.70, 0.03, 0.86, 0.18),
            (0.86, 0.18, 0.86, 0.36), (0.86, 0.36, 0.66, 0.48), (0.42, 0.48, 0.66, 0.48),
            (0.66, 0.48, 0.88, 0.62), (0.88, 0.62, 0.88, 0.84), (0.88, 0.84, 0.68, 0.97),
            (0.68, 0.97, 0.30, 0.97), (0.30, 0.97, 0.14, 0.84),
        ],
        '4' => &[
            (0.70, 1.00, 0.70, 0.00), (0.70, 0.00, 0.10, 0.68), (0.10, 0.68, 0.92, 0.68),
        ],
        '5' => &[
            (0.84, 0.00, 0.18, 0.00), (0.18, 0.00, 0.14, 0.44), (0.14, 0.44, 0.66, 0.44),
            (0.66, 0.44, 0.88, 0.58), (0.88, 0.58, 0.88, 0.82), (0.88, 0.82, 0.68, 0.97),
            (0.68, 0.97, 0.28, 0.97), (0.28, 0.97, 0.14, 0.84),
        ],
        '6' => &[
            (0.80, 0.12, 0.62, 0.03), (0.62, 0.03, 0.32, 0.03), (0.32, 0.03, 0.14, 0.24),
            (0.14, 0.24, 0.14, 0.80), (0.14, 0.80, 0.34, 0.97), (0.34, 0.97, 0.68, 0.97),
            (0.68, 0.97, 0.88, 0.80), (0.88, 0.80, 0.88, 0.60), (0.88, 0.60, 0.68, 0.45),
            (0.68, 0.45, 0.14, 0.45),
        ],
        '7' => &[
            (0.12, 0.00, 0.88, 0.00), (0.88, 0.00, 0.36, 1.00),
        ],
        '8' => &[
            (0.32, 0.03, 0.68, 0.03), (0.68, 0.03, 0.84, 0.16), (0.84, 0.16, 0.84, 0.36),
            (0.84, 0.36, 0.68, 0.48), (0.68, 0.48, 0.32, 0.48), (0.32, 0.48, 0.16, 0.36),
            (0.16, 0.36, 0.16, 0.16), (0.16, 0.16, 0.32, 0.03),
            (0.68, 0.48, 0.88, 0.62), (0.88, 0.62, 0.88, 0.84), (0.88, 0.84, 0.68, 0.97),
            (0.68, 0.97, 0.32, 0.97), (0.32, 0.97, 0.12, 0.84), (0.12, 0.84, 0.12, 0.62),
            (0.12, 0.62, 0.32, 0.48),
        ],
        '9' => &[
            (0.18, 0.88, 0.36, 0.97), (0.36, 0.97, 0.68, 0.97), (0.68, 0.97, 0.86, 0.76),
            (0.86, 0.76, 0.86, 0.20), (0.86, 0.20, 0.66, 0.03), (0.66, 0.03, 0.32, 0.03),
            (0.32, 0.03, 0.12, 0.20), (0.12, 0.20, 0.12, 0.40), (0.12, 0.40, 0.32, 0.54),
            (0.32, 0.54, 0.86, 0.54),
        ],
        '\u{2191}' => &[ // ↑
            (0.50, 0.94, 0.50, 0.08), (0.12, 0.46, 0.50, 0.08), (0.88, 0.46, 0.50, 0.08),
        ],
        '\u{2193}' => &[ // ↓
            (0.50, 0.06, 0.50, 0.92), (0.12, 0.54, 0.50, 0.92), (0.88, 0.54, 0.50, 0.92),
        ],
        '\u{2190}' => &[ // ←
            (0.94, 0.50, 0.06, 0.50), (0.44, 0.14, 0.06, 0.50), (0.44, 0.86, 0.06, 0.50),
        ],
        '\u{2192}' => &[ // →
            (0.06, 0.50, 0.94, 0.50), (0.56, 0.14, 0.94, 0.50), (0.56, 0.86, 0.94, 0.50),
        ],
        '+' => &[
            (0.14, 0.50, 0.86, 0.50), (0.50, 0.14, 0.50, 0.86),
        ],
        '-' => &[
            (0.16, 0.50, 0.84, 0.50),
        ],
        '/' => &[
            (0.18, 1.00, 0.82, 0.00),
        ],
        '.' => &[
            (0.48, 0.90, 0.52, 0.94),
        ],
        ',' => &[
            (0.54, 0.86, 0.40, 1.04),
        ],
        ';' => &[
            (0.50, 0.34, 0.50, 0.38), (0.54, 0.84, 0.40, 1.02),
        ],
        '~' => &[
            (0.08, 0.56, 0.32, 0.38), (0.32, 0.38, 0.68, 0.62), (0.68, 0.62, 0.92, 0.44),
        ],
        '#' => &[
            (0.32, 0.04, 0.24, 0.96), (0.76, 0.04, 0.68, 0.96),
            (0.08, 0.34, 0.92, 0.34), (0.04, 0.66, 0.88, 0.66),
        ],
        '\u{2022}' => &[ // •
            (0.46, 0.46, 0.54, 0.54),
        ],
        '?' => &[
            (0.18, 0.22, 0.34, 0.04), (0.34, 0.04, 0.70, 0.04), (0.70, 0.04, 0.84, 0.20),
            (0.84, 0.20, 0.84, 0.38), (0.84, 0.38, 0.50, 0.56), (0.50, 0.56, 0.50, 0.70),
            (0.50, 0.92, 0.50, 0.96),
        ],
        ' ' => &[],
        _ => &[
            (0.18, 0.12, 0.82, 0.12), (0.82, 0.12, 0.82, 0.88),
            (0.82, 0.88, 0.18, 0.88), (0.18, 0.88, 0.18, 0.12),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keycap_has_style1_white_face_dark_ink_and_transparent_margin() {
        let img = render_glyph(&KeyGlyph::KeyCap("F".into()), 64);
        assert_eq!(img.width, 64);
        assert_eq!(img.height, 64);
        // Corner pixel should be transparent margin.
        assert_eq!(img.rgba[3], 0, "top-left corner must remain transparent");

        let mut bright_white = 0usize;
        let mut dark_ink = 0usize;
        for px in img.rgba.chunks_exact(4) {
            if px[3] > 230 {
                if px[0] > 215 && px[1] > 220 && px[2] > 230 {
                    bright_white += 1;
                } else if px[0] < 40 && px[1] < 45 && px[2] < 65 {
                    dark_ink += 1;
                }
            }
        }
        assert!(bright_white > 500, "expected bright Style 1 white key face, got {bright_white}");
        assert!(dark_ink > 200, "expected crisp #0f172a outline & letter ink, got {dark_ink}");
    }

    #[test]
    fn wide_pill_preserves_wider_aspect_ratio() {
        let single = render_glyph(&KeyGlyph::KeyCap("E".into()), 64);
        let tab = render_glyph(&KeyGlyph::KeyCap("TAB".into()), 64);
        let shift = render_glyph(&KeyGlyph::KeyCap("SHIFT".into()), 64);
        assert!(tab.width > single.width);
        assert!(shift.width > tab.width);
        assert_eq!(shift.height, 64);
    }

    #[test]
    fn mouse_lmb_vs_rmb_highlight_flips_horizontal_balance() {
        let lmb = render_glyph(&KeyGlyph::Mouse(MouseHighlight::Left), 64);
        let rmb = render_glyph(&KeyGlyph::Mouse(MouseHighlight::Right), 64);
        let dark_in_quadrant = |img: &RgbaImage, left_half: bool| -> usize {
            let mut count = 0;
            for y in (img.height / 6)..(img.height / 2) {
                let x_range = if left_half {
                    0..(img.width / 2)
                } else {
                    (img.width / 2)..img.width
                };
                for x in x_range {
                    let idx = ((y * img.width + x) * 4) as usize;
                    if img.rgba[idx + 3] > 220 && img.rgba[idx] < 50 {
                        count += 1;
                    }
                }
            }
            count
        };
        assert!(dark_in_quadrant(&lmb, true) > dark_in_quadrant(&lmb, false));
        assert!(dark_in_quadrant(&rmb, false) > dark_in_quadrant(&rmb, true));
    }

    #[test]
    fn wasd_cluster_combo_and_swf_argb_premul_invariants() {
        let wasd = render_glyph(
            &KeyGlyph::WasdCluster {
                keys: ["W".into(), "A".into(), "S".into(), "D".into()],
                highlight: Some(Direction::Up),
            },
            64,
        );
        assert!(wasd.width > wasd.height);

        let combo = render_glyph(
            &KeyGlyph::Combo(
                Box::new(KeyGlyph::KeyCap("TAB".into())),
                Box::new(KeyGlyph::KeyCap("Q".into())),
            ),
            64,
        );
        assert!(combo.width > 128);

        let argb = wasd.to_swf_argb_premultiplied();
        assert_eq!(argb.len(), wasd.rgba.len());
        for px in argb.chunks_exact(4) {
            let a = px[0];
            assert!(px[1] <= a && px[2] <= a && px[3] <= a, "premul channel exceeded alpha");
        }
    }

    #[test]
    fn png_encoder_produces_valid_signature_and_chunks() {
        let img = render_glyph(&KeyGlyph::KeyCap("A".into()), 32);
        let png = encode_png(&img).expect("png encoding succeeds");
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }
}
