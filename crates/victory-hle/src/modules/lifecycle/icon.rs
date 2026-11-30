//! The game's own logo as its window's icon (title bar, taskbar, Alt+Tab): read at run time
//! from the game's content folder (`VICTORY_GAME_DIR`, else the title's package folder, its
//! `G:`: `xbs_logo_44.png`, `xbs_logo_150.png`, `xbs_logo_480.png`), decoded here and made into
//! a big and a small icon. Nothing of the game's is copied anywhere; without those files the
//! window keeps the icon it has.

use std::path::Path;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS,
    DeleteObject,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HICON};

/// The logo's files, smallest first.
const LOGOS: [(u32, &str); 3] = [(44, "xbs_logo_44.png"), (150, "xbs_logo_150.png"), (480, "xbs_logo_480.png")];

/// The corners of the icon are rounded by this much of its side (0: square, as the file).
const CORNER: f32 = 0.16;

/// Gives `hwnd` (a top-level window of the title, on its own thread) the game's logo as its
/// big and small icon, and its class's; false when the logo cannot be read.
pub(super) fn set(hwnd: HWND) -> bool {
    let Some((big, small)) = icons() else { return false };
    // SAFETY: a window of this thread and two icons that live as long as the process. The
    // default procedure is called straight, so the title's procedure cannot drop the change;
    // the class's icons are what the shell falls back on.
    unsafe {
        wm::DefWindowProcW(hwnd, wm::WM_SETICON, wm::ICON_BIG as usize, big as isize);
        wm::DefWindowProcW(hwnd, wm::WM_SETICON, wm::ICON_SMALL as usize, small as isize);
        wm::SetClassLongPtrW(hwnd, wm::GCLP_HICON, big as isize);
        wm::SetClassLongPtrW(hwnd, wm::GCLP_HICONSM, small as isize);
    }
    true
}

/// The icon `WM_GETICON` asks for (`kind`: `ICON_BIG`, `ICON_SMALL` or `ICON_SMALL2`), if the
/// logo was made into icons: answered here, whatever the title's procedure would answer.
pub(super) fn asked(kind: usize) -> Option<HICON> {
    let (big, small) = icons()?;
    Some(if kind == wm::ICON_BIG as usize { big } else { small })
}

/// The two icons, made once (`None`: no logo).
fn icons() -> Option<(HICON, HICON)> {
    static MADE: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    let &(big, small) = MADE
        .get_or_init(|| {
            let set = std::env::var_os("VICTORY_GAME_DIR").filter(|d| !d.is_empty()).map(std::path::PathBuf::from);
            let mut dirs = set.into_iter().chain(crate::modules::files::mounted('G'));
            // SAFETY: plain metric queries.
            let (big, small) = unsafe { (wm::GetSystemMetrics(wm::SM_CXICON), wm::GetSystemMetrics(wm::SM_CXSMICON)) };
            let side = |px: i32| px.clamp(16, 256) as u32;
            let made = dirs.find_map(|dir| {
                let made = (icon(&dir, side(big))?, icon(&dir, side(small))?);
                tracing::info!(dir = %dir.display(), big, small, "window icon: the game's logo");
                Some(made)
            });
            if made.is_none() {
                tracing::info!("window icon: no logo of the game's found; the icon stays");
            }
            made.map(|(big, small)| (big as usize, small as usize))
        })
        .as_ref()?;
    Some((big as HICON, small as HICON))
}

/// An icon `side` pixels square from the smallest logo at least that big (else the biggest).
fn icon(dir: &Path, side: u32) -> Option<HICON> {
    let order = LOGOS.iter().filter(|(px, _)| *px >= side).chain(LOGOS.iter().rev().filter(|(px, _)| *px < side));
    let logo = order.filter_map(|(_, name)| std::fs::read(dir.join(name)).ok()).find_map(|bytes| png::decode(&bytes))?;
    let pixels = shrink(&logo, side);
    make_icon(&pixels, side)
}

/// `image` scaled to `side` x `side` (box filter; a logo not square is fitted in the middle),
/// with rounded corners: straight-alpha BGRA, top row first.
fn shrink(image: &png::Image, side: u32) -> Vec<u8> {
    let (w, h) = (image.width as f32, image.height as f32);
    let fit = (side as f32 / w).min(side as f32 / h);
    let (dw, dh) = (w * fit, h * fit);
    let (ox, oy) = ((side as f32 - dw) / 2.0, (side as f32 - dh) / 2.0);
    let radius = side as f32 * CORNER;
    let mut out = vec![0u8; (side * side * 4) as usize];
    for y in 0..side {
        for x in 0..side {
            // The source pixels under this one.
            let sx0 = ((x as f32 - ox) / fit).max(0.0);
            let sy0 = ((y as f32 - oy) / fit).max(0.0);
            let sx1 = ((x as f32 + 1.0 - ox) / fit).min(w);
            let sy1 = ((y as f32 + 1.0 - oy) / fit).min(h);
            if sx1 <= sx0 || sy1 <= sy0 {
                continue;
            }
            let (mut sum, mut weight) = ([0f32; 4], 0f32);
            let mut sy = sy0.floor();
            while sy < sy1 {
                let wy = (sy + 1.0).min(sy1) - sy.max(sy0);
                let mut sx = sx0.floor();
                while sx < sx1 {
                    let wx = (sx + 1.0).min(sx1) - sx.max(sx0);
                    let at = ((sy as u32 * image.width + sx as u32) * 4) as usize;
                    let p = &image.rgba[at..at + 4];
                    let a = f32::from(p[3]) / 255.0 * wx * wy;
                    for c in 0..3 {
                        sum[c] += f32::from(p[c]) * a;
                    }
                    sum[3] += a;
                    weight += wx * wy;
                    sx += 1.0;
                }
                sy += 1.0;
            }
            if sum[3] <= 0.0 || weight <= 0.0 {
                continue;
            }
            let cover = corner_cover(x as f32 + 0.5, y as f32 + 0.5, side as f32, radius);
            let at = ((y * side + x) * 4) as usize;
            // BGRA, straight alpha (as an icon's image is).
            out[at] = (sum[2] / sum[3]).round() as u8;
            out[at + 1] = (sum[1] / sum[3]).round() as u8;
            out[at + 2] = (sum[0] / sum[3]).round() as u8;
            out[at + 3] = (sum[3] / weight * cover * 255.0).round() as u8;
        }
    }
    out
}

/// How much of the pixel centred at (`x`, `y`) lies inside a `side` square with corners of
/// `radius`.
fn corner_cover(x: f32, y: f32, side: f32, radius: f32) -> f32 {
    if radius <= 0.0 {
        return 1.0;
    }
    let half = side / 2.0;
    let qx = (x - half).abs() - (half - radius);
    let qy = (y - half).abs() - (half - radius);
    let d = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - radius;
    (0.5 - d).clamp(0.0, 1.0)
}

/// An icon of `pixels` (BGRA, straight alpha, `side` square, top row first).
fn make_icon(pixels: &[u8], side: u32) -> Option<HICON> {
    let header = BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: side as i32,
        // Top row first.
        biHeight: -(side as i32),
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        ..Default::default()
    };
    let info = BITMAPINFO { bmiHeader: header, ..Default::default() };
    // The mask: set where the icon is see-through (for displays without alpha), rows of whole
    // 16-bit words.
    let stride = side.div_ceil(16) as usize * 2;
    let mut mask = vec![0u8; stride * side as usize];
    for y in 0..side as usize {
        for x in 0..side as usize {
            if pixels[(y * side as usize + x) * 4 + 3] < 128 {
                mask[y * stride + x / 8] |= 0x80 >> (x % 8);
            }
        }
    }
    // SAFETY: a DIB of the size described, filled with as many bytes; the bitmaps are let go
    // once the icon (which copies them) is made.
    unsafe {
        let mut bits = std::ptr::null_mut();
        let colour = CreateDIBSection(std::ptr::null_mut(), &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        if colour.is_null() || bits.is_null() {
            return None;
        }
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits.cast::<u8>(), pixels.len());
        let mask = CreateBitmap(side as i32, side as i32, 1, 1, mask.as_ptr().cast());
        let info = wm::ICONINFO { fIcon: 1, xHotspot: 0, yHotspot: 0, hbmMask: mask, hbmColor: colour };
        let icon = if mask.is_null() { std::ptr::null_mut() } else { wm::CreateIconIndirect(&info) };
        DeleteObject(colour);
        if !mask.is_null() {
            DeleteObject(mask);
        }
        (!icon.is_null()).then_some(icon)
    }
}

/// Just enough of PNG for a logo: every colour type, 1 to 16 bits, not interlaced.
pub(super) mod png {
    /// Straight-alpha RGBA, top row first.
    pub(crate) struct Image {
        pub(crate) width: u32,
        pub(crate) height: u32,
        pub(crate) rgba: Vec<u8>,
    }

    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

    pub(crate) fn decode(file: &[u8]) -> Option<Image> {
        let mut rest = file.strip_prefix(SIGNATURE)?;
        let (mut header, mut palette, mut alphas, mut data) = (None, Vec::new(), Vec::new(), Vec::new());
        while rest.len() >= 12 {
            let len = u32::from_be_bytes(rest[..4].try_into().ok()?) as usize;
            let kind = &rest[4..8];
            let body = rest.get(8..8 + len)?;
            rest = rest.get(12 + len..).unwrap_or(&[]);
            match kind {
                b"IHDR" if len >= 13 => header = Some(body[..13].to_vec()),
                b"PLTE" => palette = body.to_vec(),
                b"tRNS" => alphas = body.to_vec(),
                b"IDAT" => data.extend_from_slice(body),
                b"IEND" => break,
                _ => {}
            }
        }
        let header = header?;
        let width = u32::from_be_bytes(header[0..4].try_into().ok()?);
        let height = u32::from_be_bytes(header[4..8].try_into().ok()?);
        let (depth, colour, interlaced) = (usize::from(header[8]), header[9], header[12] != 0);
        if interlaced || width == 0 || height == 0 || width > 16384 || height > 16384 {
            return None;
        }
        let channels = match (colour, depth) {
            (0, 1 | 2 | 4 | 8 | 16) => 1,
            (3, 1 | 2 | 4 | 8) => 1,
            (2, 8 | 16) => 3,
            (4, 8 | 16) => 2,
            (6, 8 | 16) => 4,
            _ => return None,
        };
        let bits = channels * depth;
        let stride = (width as usize * bits).div_ceil(8);
        // The distance a filter looks back: a whole pixel, at least a byte.
        let back = bits.div_ceil(8);
        let rows = height as usize;
        let mut raw = vec![0u8; (stride + 1) * rows];
        let (inflated, code) = zlib_rs::decompress_slice(&mut raw, &data, zlib_rs::InflateConfig::default());
        if code != zlib_rs::ReturnCode::Ok || inflated.len() != (stride + 1) * rows {
            return None;
        }
        let mut lines = vec![0u8; stride * rows];
        for y in 0..rows {
            let line = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
            let (done, now) = lines.split_at_mut(y * stride);
            let now = &mut now[..stride];
            let above = if y > 0 { &done[(y - 1) * stride..] } else { &[][..] };
            for x in 0..stride {
                let a = if x >= back { now[x - back] } else { 0 };
                let b = above.get(x).copied().unwrap_or(0);
                let c = if x >= back { above.get(x - back).copied().unwrap_or(0) } else { 0 };
                let guess = match line[0] {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    4 => paeth(a, b, c),
                    _ => return None,
                };
                now[x] = line[1 + x].wrapping_add(guess);
            }
        }
        let mut rgba = Vec::with_capacity(width as usize * rows * 4);
        for y in 0..rows {
            let line = &lines[y * stride..(y + 1) * stride];
            // Sample `i` of the line, as 8 bits (a palette index as it is).
            let sample = |i: usize| -> u8 {
                match depth {
                    8 => line[i],
                    16 => line[2 * i],
                    _ => {
                        let per = 8 / depth;
                        let v = (line[i / per] >> (8 - depth * (i % per + 1))) & ((1 << depth) - 1) as u8;
                        if colour == 3 { v } else { (u32::from(v) * 255 / ((1 << depth) - 1)) as u8 }
                    }
                }
            };
            for x in 0..width as usize {
                let i = x * channels;
                let pixel: [u8; 4] = match colour {
                    0 => [sample(i), sample(i), sample(i), 255],
                    2 => [sample(i), sample(i + 1), sample(i + 2), 255],
                    3 => {
                        let index = usize::from(sample(i));
                        let rgb = palette.get(index * 3..index * 3 + 3)?;
                        [rgb[0], rgb[1], rgb[2], alphas.get(index).copied().unwrap_or(255)]
                    }
                    4 => [sample(i), sample(i), sample(i), sample(i + 1)],
                    _ => [sample(i), sample(i + 1), sample(i + 2), sample(i + 3)],
                };
                rgba.extend_from_slice(&pixel);
            }
        }
        Some(Image { width, height, rgba })
    }

    fn paeth(a: u8, b: u8, c: u8) -> u8 {
        let p = i16::from(a) + i16::from(b) - i16::from(c);
        let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
        if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG of `rows` (`colour` type, 8 bits), each row filtered with the next filter in turn.
    fn encode(width: u32, colour: u8, channels: usize, rows: &[Vec<u8>]) -> Vec<u8> {
        let mut filtered = Vec::new();
        let back = channels;
        for (y, row) in rows.iter().enumerate() {
            let filter = (y % 5) as u8;
            filtered.push(filter);
            for x in 0..row.len() {
                let a = if x >= back { row[x - back] } else { 0 };
                let b = if y > 0 { rows[y - 1][x] } else { 0 };
                let c = if x >= back && y > 0 { rows[y - 1][x - back] } else { 0 };
                let guess = match filter {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    _ => png_paeth(a, b, c),
                };
                filtered.push(row[x].wrapping_sub(guess));
            }
        }
        let mut packed = vec![0u8; zlib_rs::compress_bound(filtered.len())];
        let (packed, code) = zlib_rs::compress_slice(&mut packed, &filtered, zlib_rs::DeflateConfig::new(6));
        assert_eq!(code, zlib_rs::ReturnCode::Ok);
        let chunk = |kind: &[u8], body: &[u8]| {
            let mut c = (body.len() as u32).to_be_bytes().to_vec();
            c.extend_from_slice(kind);
            c.extend_from_slice(body);
            c.extend_from_slice(&[0; 4]); // the check sum, not read
            c
        };
        let mut ihdr = width.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&(rows.len() as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, colour, 0, 0, 0]);
        let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
        file.extend(chunk(b"IHDR", &ihdr));
        // Split over two IDAT chunks, as encoders may.
        let half = packed.len() / 2;
        file.extend(chunk(b"IDAT", &packed[..half]));
        file.extend(chunk(b"IDAT", &packed[half..]));
        file.extend(chunk(b"IEND", &[]));
        file
    }

    fn png_paeth(a: u8, b: u8, c: u8) -> u8 {
        let p = i16::from(a) + i16::from(b) - i16::from(c);
        let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
        if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
    }

    #[test]
    fn rgb_png_decodes_through_every_filter() {
        let (w, h) = (7u32, 10usize);
        let rows: Vec<Vec<u8>> = (0..h)
            .map(|y| (0..w as usize * 3).map(|i| ((y * 37 + i * 11) % 251) as u8).collect())
            .collect();
        let image = png::decode(&encode(w, 2, 3, &rows)).expect("decodes");
        assert_eq!((image.width, image.height), (w, h as u32));
        for y in 0..h {
            for x in 0..w as usize {
                let at = (y * w as usize + x) * 4;
                assert_eq!(&image.rgba[at..at + 3], &rows[y][x * 3..x * 3 + 3], "({x}, {y})");
                assert_eq!(image.rgba[at + 3], 255);
            }
        }
        // RGBA keeps its alpha.
        let rows: Vec<Vec<u8>> = (0..3).map(|y| (0..8).map(|i| (y * 50 + i * 30) as u8).collect()).collect();
        let image = png::decode(&encode(2, 6, 4, &rows)).expect("decodes");
        assert_eq!(&image.rgba[..], &rows.concat()[..]);
        assert!(png::decode(b"not a png").is_none());
        assert!(png::decode(&encode(w, 2, 3, &rows[..0])).is_none());
    }

    /// The logos of the game's folder `VICTORY_GAME_DIR` names decode and make icons
    /// (`cargo test -p victory-hle --release logos -- --ignored --nocapture`).
    #[test]
    #[ignore = "needs the game's folder"]
    fn the_games_logos_make_icons() {
        let Some(dir) = std::env::var_os("VICTORY_GAME_DIR").map(std::path::PathBuf::from) else { return };
        for (px, name) in LOGOS {
            let image = png::decode(&std::fs::read(dir.join(name)).unwrap()).expect(name);
            assert_eq!((image.width, image.height), (px, px), "{name}");
            let n = image.rgba.len() as f64 / 4.0;
            let mean: Vec<f64> = (0..4).map(|c| image.rgba.iter().skip(c).step_by(4).map(|&v| f64::from(v)).sum::<f64>() / n).collect();
            eprintln!("{name}: mean RGBA {mean:.0?}");
        }
        for side in [16, 32, 48, 64] {
            assert!(icon(&dir, side).is_some(), "{side}");
        }
    }

    #[test]
    fn a_logo_shrinks_to_an_icon_with_round_corners() {
        // A 44-pixel red logo: 32-pixel icon, red, opaque in the middle, clear in the corners.
        let image = png::Image { width: 44, height: 44, rgba: [200, 10, 20, 255].repeat(44 * 44) };
        let icon = shrink(&image, 32);
        let at = |x: usize, y: usize| &icon[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4];
        assert_eq!(at(16, 16), &[20, 10, 200, 255]);
        assert_eq!((at(0, 16)[3], at(16, 0)[3], at(31, 16)[3]), (255, 255, 255));
        assert_eq!((at(0, 0)[3], at(31, 0)[3], at(0, 31)[3], at(31, 31)[3]), (0, 0, 0, 0));
        // A logo not square is fitted in the middle: clear above and below it.
        let wide = png::Image { width: 44, height: 22, rgba: [0, 0, 255, 255].repeat(44 * 22) };
        let icon = shrink(&wide, 32);
        assert_eq!(icon[(4 * 32 + 16) * 4 + 3], 0);
        assert_eq!(&icon[(16 * 32 + 16) * 4..(16 * 32 + 16) * 4 + 4], &[255, 0, 0, 255]);
    }
}
