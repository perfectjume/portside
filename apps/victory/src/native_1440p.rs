//! A 2560x1440 SDR display for the supported Series X retail image (the game,
//! 1.0.2.1): the title presents at 3840x2160 on Series X, its scene drawn at
//! 2560x1440 and scaled up by its own temporal pass. With 1440p asked for
//! (`VICTORY_NATIVE_1440P=1`, or `VICTORY_RENDER_1080P=1` for a 1920x1080
//! scene scaled to 1440p), the image's SDR display mode, the scanout
//! reservation, the temporal scene scale and the Settings viewport load are
//! patched before it is mapped: the title then makes a 1440p output, and no
//! 4K pass runs.
//!
//! Ported from DexNom's fork (DexNom/VIctory, `apps/victory/src/native_1440p.rs`,
//! GPL-3.0-or-later), its native 1440p part only. Every field is checked
//! against the stock bytes first: another build is refused, not patched.

use anyhow::{Context, Result, ensure};
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use victory_hle::streamline::Mode;
use victory_loader::PreparedImage;

/// Whether `bytes` are the stock ones whose BLAKE3 hash (hex) is `hash`.
/// The stock bytes of each place patched are kept as their hash only: no
/// bytes of the title are in this repository.
fn same(bytes: &[u8], hash: &str) -> bool {
    blake3::hash(bytes).to_hex().as_str() == hash
}

pub(super) const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
pub(super) const WIDTH: u32 = 2560;
pub(super) const HEIGHT: u32 = 1440;
pub(super) const WIDTH_1080: u32 = 1920;
pub(super) const HEIGHT_1080: u32 = 1080;
const SDR_MODE_1440: u32 = 0x0615_c0f0;
const SDR_MODE: u32 = 0x0615_c100;
const STOCK_SDR_MODE: &str = "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf";
const SCANOUT_RESERVATION: u32 = 0x0247_ad4a;
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;
const UI_VIEWPORT_LOAD: u32 = 0x0580_48d4;
/// `IsOver1080p()` (`dispW >= 1921 || dispH >= 1081`, the display size the
/// title set): returns `false` at 1080p on Series X, flipping the `"hd"`
/// datafile/UI condition off while `:xbsx` layouts still expect HD asset
/// overrides. Its two callers in the retail image: the `hd` data file
/// condition's evaluator (name hash `0xb4b8f414`) and a lookup of HD
/// overrides done only above 1080p. Forced true (`hd_ui`), a 1080p output
/// gets the interface the title has at 1440p and 4K.
const IS_OVER_1080P: u32 = 0x0274_ba10;
const STOCK_IS_OVER_1080P: &str =
    "3e665a059c828742964bf13f678f4f6212a2a2a03bbcc0c2d10cff8c319dd347";
/// Resolution-tiered UI asset selector (`cmp ebp, 1081`): lowered to `720` at
/// 1080p (`hd_ui`) so Series X selects the same HD UI asset tier as 1440p/4K.
/// (It maps an asset's name to one of up to three variants by a height the
/// title keeps, `>= 1081` or not, and one more flag.)
const ASSET_TIER_CMP_1: u32 = 0x01a3_f650;
const ASSET_TIER_CMP_2: u32 = 0x01a3_f692;
const STOCK_ASSET_TIER_CMP: &str =
    "288955dbfbe07a5fca10678fb8ac529b0c393e79fd52d65e4f4a69a8b2a55e0d";

/// Two 64 KiB-aligned, tiled RGBA8 scanout buffers, rounded to 2 MiB to match
/// the title's allocation check.
fn scanout_pool_size(width: u32, height: u32) -> Result<u32> {
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth_or_array: 1,
        mips: 1,
        format: 28,
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    })
    .map_err(|error| anyhow::anyhow!("{width}x{height} scanout layout: {error:?}"))?;
    Ok(u32::try_from(
        (texture.size.next_multiple_of(64 * 1024) * 2).next_multiple_of(2 << 20),
    )?)
}

/// Patches `image` for a `output` SDR display (`(2560, 1440)` or `(1920, 1080)`)
/// with the scene drawn at `render`. Returns the scene's size.
///
/// `hd_ui` (an output below 1440p only): the title's 1440p/4K interface tier
/// is kept (`IS_OVER_1080P`, `ASSET_TIER_CMP_*` patched); without it, the
/// title chooses its interface for the output as it is (its own 1080p tier).
pub(super) fn prepare_output(
    image: &mut PreparedImage,
    output: (u32, u32),
    render: (u32, u32),
    hd_ui: bool,
) -> Result<(u32, u32)> {
    let (out_w, out_h) = output;
    let (render_width, render_height) = render;
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "{out_w}x{out_h} output is only known for the retail build {RETAIL_BUILD}"
    );

    let mode = field::<16>(image, SDR_MODE)?;
    ensure!(same(&mode[..], STOCK_SDR_MODE), "unexpected Series X SDR mode");
    mode[..4].copy_from_slice(&out_w.to_le_bytes());
    mode[4..8].copy_from_slice(&out_h.to_le_bytes());

    if out_w < WIDTH || out_h < HEIGHT {
        // The mode table has a 2560x1440 entry right before the 4K one:
        // clamp it too so the title does not pick 1440p over our smaller output
        // and overflow the matching scanout reservation.
        let mode_1440 = field::<16>(image, SDR_MODE_1440)?;
        let expected_1440 = [WIDTH, HEIGHT, 60, 1].map(u32::to_le_bytes).concat();
        ensure!(mode_1440[..] == expected_1440[..], "unexpected Series X 1440p SDR mode");
        mode_1440[..4].copy_from_slice(&out_w.to_le_bytes());
        mode_1440[4..8].copy_from_slice(&out_h.to_le_bytes());

        // With `hd_ui`: keep Series X's `hd=true` UI asset/layout tier active at
        // 1080p so Scaleform/Settings menus don't drop HD overrides and zoom/clip.
        // Without it the stock bytes are still checked: another build is refused either way.
        let is_over_1080p = field::<29>(image, IS_OVER_1080P)?;
        ensure!(same(&is_over_1080p[..], STOCK_IS_OVER_1080P), "unexpected HD resolution check");
        if hd_ui {
            // `mov al, 1; ret`
            is_over_1080p[..3].copy_from_slice(&[0xb0, 0x01, 0xc3]);
        }

        for rva in [ASSET_TIER_CMP_1, ASSET_TIER_CMP_2] {
            let cmp = field::<6>(image, rva)?;
            ensure!(same(&cmp[..], STOCK_ASSET_TIER_CMP), "unexpected asset tier height check");
            if hd_ui {
                // `cmp ebp, 720` (lowered from 1081).
                cmp[2..6].copy_from_slice(&720u32.to_le_bytes());
            }
        }
    }

    let pool_size = scanout_pool_size(out_w, out_h)?;
    let reservation = field::<5>(image, SCANOUT_RESERVATION)?;
    ensure!(*reservation == [0xb9, 0, 0, 0, 4], "unexpected Series X scanout reservation");
    reservation[1..].copy_from_slice(&pool_size.to_le_bytes());

    let scale = field::<4>(image, TEMPORAL_SCALE)?;
    ensure!(*scale == (2.0f32 / 3.0).to_le_bytes(), "unexpected Series X temporal scene scale");
    *scale = (render_width as f32 / out_w as f32).to_le_bytes();

    // Settings lays out its preview panels with a viewport setter of its
    // own that loads the legacy UI size (3840x2160) even when a smaller UI
    // surface was made: it reads the selected SDR mode instead.
    let viewport = field::<8>(image, UI_VIEWPORT_LOAD)?;
    ensure!(
        *viewport == [0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05],
        "unexpected Settings viewport size load"
    );
    let displacement = (SDR_MODE as i32) - (UI_VIEWPORT_LOAD as i32 + 8);
    viewport[4..].copy_from_slice(&displacement.to_le_bytes());
    Ok((render_width, render_height))
}

/// Patches `image` for a 2560x1440 output; the scene is drawn at 2560x1440,
/// or at 1920x1080 with `render_1080p`. Returns the scene's size.
pub(super) fn prepare(image: &mut PreparedImage, render_1080p: bool) -> Result<(u32, u32)> {
    let render = if render_1080p { (WIDTH_1080, HEIGHT_1080) } else { (WIDTH, HEIGHT) };
    // (A 1440p output is over 1080p for the title itself: `hd_ui` changes nothing.)
    prepare_output(image, (WIDTH, HEIGHT), render, true)
}

/// Patches `image` for a native 1920x1080 output and 1920x1080 scene; with
/// `hd_ui`, the interface the title has at 1440p and 4K is kept (`prepare_output`).
pub(super) fn prepare_1080p(image: &mut PreparedImage, hd_ui: bool) -> Result<(u32, u32)> {
    prepare_output(image, (WIDTH_1080, HEIGHT_1080), (WIDTH_1080, HEIGHT_1080), hd_ui)
}

/// The title lays out an interface tree against a "screen": its UI canvas
/// (`0x1492d7924`, the display's size: 1920x1080 here), or, for a tree whose
/// layout data gives it a fixed size of its own, a screen of that size
/// (vtable `0x1461a8ef0`, made by `0x145774470` at the tree root's +0x1f0).
/// Its layout scale is `min(w/3840, h/2160)` of that screen (`0x1405c61a0`).
/// The Series X menus and HUD (title prompts, the pause menu's right column,
/// Settings, prompts) have a fixed 2560x1440: 2/3 at every output, so at 1080p
/// they keep their 1440p pixel size while the canvas's own trees (the pause
/// menu's left list) get 1/2. The fixed size is read in one place
/// (`0x1457743e0`), which gives it to that screen and to the tree's own size.
const FIXED_SIZE_LOADS: u32 = 0x0577_43f7;
/// `vmovss xmm1, [rdi]; vmovss xmm0, [rdi+4]`: the fixed width and height.
const STOCK_FIXED_SIZE_LOADS: [u8; 9] = [0xc5, 0xfa, 0x10, 0x0f, 0xc5, 0xfa, 0x10, 0x47, 0x04];
/// The UI canvas height (`0x141de4030` sets it: the display's, without a UI plane).
const CANVAS_HEIGHT: u32 = 0x092d_7928;
/// `.text`'s raw data runs 154 bytes (int3 padding) past its virtual size; the
/// fit is placed there and the virtual size raised to the raw size.
const TEXT_RVA: u32 = 0x1000;
const TEXT_VIRTUAL_SIZE: u32 = 0x05f3_f966;
const TEXT_CAVE: u32 = 0x05f4_0970;

/// The fit, called in place of the two loads: the same loads, then, when the
/// fixed height is above the canvas's (and the canvas is known), width and
/// height scaled by canvas/height. Leaves ecx, xmm2, xmm3 and the flags
/// changed, all dead at the call site (a call precedes it, rcx is loaded
/// before its next use, xmm2 is zeroed right after); rax, which the caller
/// returns when there is no fixed size, is kept.
fn fit_code(cave: u32) -> Vec<u8> {
    let mut code = vec![
        0xc5, 0xfa, 0x10, 0x0f, //       vmovss    xmm1, [rdi]       ; width
        0xc5, 0xfa, 0x10, 0x47, 0x04, // vmovss    xmm0, [rdi+4]     ; height
        0x8b, 0x0d, 0, 0, 0, 0, //       mov       ecx, [rip+canvas height]
        0x85, 0xc9, //                   test      ecx, ecx
        0x7e, 0x16, //                   jle       done
        0xc5, 0xea, 0x2a, 0xd1, //       vcvtsi2ss xmm2, xmm2, ecx
        0xc5, 0xf8, 0x2e, 0xc2, //       vucomiss  xmm0, xmm2
        0x76, 0x0c, //                   jbe       done              ; fits (or NaN)
        0xc5, 0xea, 0x5e, 0xd8, //       vdivss    xmm3, xmm2, xmm0  ; canvas / height
        0xc5, 0xf2, 0x59, 0xcb, //       vmulss    xmm1, xmm1, xmm3
        0xc5, 0xf8, 0x28, 0xc2, //       vmovaps   xmm0, xmm2
        0xc3, //                         done: ret
    ];
    let displacement = CANVAS_HEIGHT as i32 - (cave as i32 + 15);
    code[11..15].copy_from_slice(&displacement.to_le_bytes());
    code
}

/// Patches `image` so that interface trees with a fixed size larger than the
/// output (at 1080p: the 2560x1440 menus and HUD) are laid out at the canvas's
/// size, as the canvas's own trees are (`VICTORY_1080P_UI_SCALE=1`). Fixed sizes
/// that fit (screens drawn into textures, the phone's) are left alone. Every
/// field is checked first; nothing is written if one differs.
pub(super) fn prepare_ui_fit(image: &mut PreparedImage) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the interface fit is only known for the retail build {RETAIL_BUILD}"
    );
    let text = image.info.sections.first().context("no sections")?.clone();
    ensure!(
        text.rva == TEXT_RVA && text.virtual_size == TEXT_VIRTUAL_SIZE,
        "unexpected .text section"
    );
    let code = fit_code(TEXT_CAVE);
    let cave_delta = (TEXT_CAVE - TEXT_RVA) as usize;
    ensure!(
        TEXT_CAVE >= TEXT_RVA + TEXT_VIRTUAL_SIZE && cave_delta + code.len() <= text.file_size as usize,
        "the fit's place is not in .text's padding"
    );
    let cave = text.file_offset as usize + cave_delta;
    ensure!(
        image.bytes.get(cave..cave + code.len()).is_some_and(|b| b.iter().all(|&x| x == 0xcc)),
        "unexpected bytes in .text's padding"
    );
    // The section header's VirtualSize (+8), VirtualAddress (+12), SizeOfRawData (+16).
    let u32_at = |bytes: &[u8], at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let bytes = image.bytes.as_slice();
    let pe = u32_at(bytes, 0x3c).context("no PE header")? as usize;
    let optional =
        u16::from_le_bytes(bytes.get(pe + 20..pe + 22).context("no COFF header")?.try_into()?) as usize;
    let header = pe + 24 + optional;
    ensure!(
        bytes.get(header..header + 8) == Some(&b".text\0\0\0"[..])
            && u32_at(bytes, header + 8) == Some(TEXT_VIRTUAL_SIZE)
            && u32_at(bytes, header + 12) == Some(TEXT_RVA)
            && u32_at(bytes, header + 16) == Some(text.file_size),
        "unexpected .text section header"
    );
    ensure!(*field::<9>(image, FIXED_SIZE_LOADS)? == STOCK_FIXED_SIZE_LOADS, "unexpected fixed layout size loads");

    image.bytes[cave..cave + code.len()].copy_from_slice(&code);
    image.bytes[header + 8..header + 12].copy_from_slice(&text.file_size.to_le_bytes());
    let call = (TEXT_CAVE as i32 - (FIXED_SIZE_LOADS as i32 + 5)).to_le_bytes();
    // `call fit` and a 4-byte nop.
    *field::<9>(image, FIXED_SIZE_LOADS)? = [0xe8, call[0], call[1], call[2], call[3], 0x0f, 0x1f, 0x40, 0x00];
    Ok(())
}

/// The title's renderer selection: `mov eax, 6; cmovne eax, ecx` (the
/// title's own temporal pass, or on Series S with the upscaler there the
/// FidelityFX path, 7).
const RENDERER_SELECTION: u32 = 0x007e_9421;
const STOCK_RENDERER_SELECTION: &str = "f0633abf37df17124108b1e37be64645bd4b2412b0524c2f89334f22bd948464";
/// The FidelityFX path's render size: the console check's result (Series S)
/// is noted as the FidelityFX quality mode and picks the scaled branch
/// (`movzx eax, al; mov [r14+0x90], eax; test al, al; jne`), whose scale
/// multiplies the output size.
const UPSCALER_SIZING: u32 = 0x028e_f69a;
const STOCK_UPSCALER_SIZING: &str = "2ae2ac102d12ca003cb218413ef018e4dba68fc2003654a30c1743e13a820ffd";
/// The native branch's load of 1.0, and the scaled branch's of the scale.
const NATIVE_LOAD: u32 = 0x028e_f6a8;
const STOCK_NATIVE_LOAD: &str = "2579c24601d173b086a8136edf54ffd82720e6bf186f9139274bb09a45ddadf5";
const SCALED_LOAD: u32 = 0x028e_f6b2;
const STOCK_SCALED_LOAD: &str = "e218882c95d2e16163a409d55b3451519414eb87c4d6220785dc09852d4e14f4";
/// The scale the scaled branch loads (shared with other code: not written).
const UPSCALER_SCALE: u32 = 0x0615_d95c;

/// Makes the title render through its FidelityFX upscaler path (renderer 7,
/// as Series S does) with the scene at `mode`'s scale of the output, so that
/// DLSS can take its upscale dispatches over (`victory_hle::modules::fidelityfx`).
/// On Series X the stock title uses its own temporal pass instead and never
/// loads its upscaler. The FidelityFX quality mode the title notes is
/// `mode`'s; the temporal scene scale (the title's own pass, and
/// `prepare`'s 1440p patch) is set to the same scale, as the stock Series X
/// image pairs them (2/3 each). Every patched instruction is checked against
/// the stock bytes first; nothing is written if one differs.
///
/// From DexNom's fork (DexNom/VIctory, `apps/victory/src/native_1440p.rs`,
/// `prepare_fsr_4k`, GPL-3.0-or-later), there for a 4K output; kept here
/// with the 1440p one.
pub(super) fn prepare_upscaler(image: &mut PreparedImage, mode: Mode) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the upscaler path is only known for the retail build {RETAIL_BUILD}"
    );
    ensure!(same(&field::<8>(image, RENDERER_SELECTION)?[..], STOCK_RENDERER_SELECTION), "unexpected renderer selection");
    ensure!(same(&field::<14>(image, UPSCALER_SIZING)?[..], STOCK_UPSCALER_SIZING), "unexpected upscaler render size selection");
    ensure!(same(&field::<10>(image, NATIVE_LOAD)?[..], STOCK_NATIVE_LOAD), "unexpected upscaler native scale load");
    ensure!(same(&field::<8>(image, SCALED_LOAD)?[..], STOCK_SCALED_LOAD), "unexpected upscaler scaled load");
    ensure!(*field::<4>(image, UPSCALER_SCALE)? == (2.0f32 / 3.0).to_le_bytes(), "unexpected upscaler scale");
    let temporal = f32::from_le_bytes(*field::<4>(image, TEMPORAL_SCALE)?);
    ensure!(
        temporal == 2.0 / 3.0 || temporal == 1.0,
        "unexpected temporal scene scale {temporal} (stock 2/3, or 1 with the 1440p output)"
    );
    // Renderer 7 every time it is asked (the console check has run).
    *field::<8>(image, RENDERER_SELECTION)? = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90];
    // `mov eax, mode; mov [r14+0x90], eax; jmp scaled`.
    *field::<14>(image, UPSCALER_SIZING)? = [0xb8, mode.ffx_mode(), 0, 0, 0, 0x41, 0x89, 0x86, 0x90, 0, 0, 0, 0xeb, 0x0a];
    if mode != Mode::Quality {
        // The jump leaves the native branch unreached: its load's operand
        // becomes a literal of ours, which the scaled branch loads.
        let literal = NATIVE_LOAD + 4;
        *field::<4>(image, literal)? = mode.scale().to_le_bytes();
        let displacement = literal as i32 - (SCALED_LOAD as i32 + 8);
        *field::<4>(image, SCALED_LOAD + 4)? = displacement.to_le_bytes();
    }
    *field::<4>(image, TEMPORAL_SCALE)? = mode.scale().to_le_bytes();
    Ok(())
}

fn field<const N: usize>(image: &mut PreparedImage, rva: u32) -> Result<&mut [u8; N]> {
    let offset = image.info.rva_to_file_offset(rva).context("display profile field missing")? as usize;
    image
        .bytes
        .get_mut(offset..offset + N)
        .context("incomplete display profile field")?
        .try_into()
        .context("invalid display profile field length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scanout_pool_size_is_2mib_aligned_and_smaller_for_1080p() {
        let p1080 = scanout_pool_size(WIDTH_1080, HEIGHT_1080).unwrap();
        let p1440 = scanout_pool_size(WIDTH, HEIGHT).unwrap();
        assert_eq!(p1080 % (2 << 20), 0);
        assert_eq!(p1440 % (2 << 20), 0);
        assert!(p1080 > 0 && p1080 < p1440, "1080p={p1080} 1440p={p1440}");
    }

    /// With the retail executable named by `VICTORY_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): the four fields hold what a 1080p output
    /// needs, and the interface tier checks are patched with `hd_ui` only;
    /// without it, nothing is checked.
    #[test]
    fn patches_the_retail_image_for_1080p() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for hd_ui in [true, false] {
            let mut image = victory_loader::prepare(&bytes).unwrap();
            assert_eq!(prepare_1080p(&mut image, hd_ui).unwrap(), (WIDTH_1080, HEIGHT_1080));
            let mode = *field::<16>(&mut image, SDR_MODE).unwrap();
            assert_eq!(mode[..4], WIDTH_1080.to_le_bytes());
            assert_eq!(mode[4..8], HEIGHT_1080.to_le_bytes());
            let mode_1440 = *field::<16>(&mut image, SDR_MODE_1440).unwrap();
            assert_eq!(mode_1440[..4], WIDTH_1080.to_le_bytes());
            assert_eq!(mode_1440[4..8], HEIGHT_1080.to_le_bytes());
            let scale = f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap());
            assert_eq!(scale, 1.0);
            let load = *field::<8>(&mut image, UI_VIEWPORT_LOAD).unwrap();
            let disp = i32::from_le_bytes(load[4..].try_into().unwrap());
            assert_eq!(UI_VIEWPORT_LOAD.wrapping_add(8).wrapping_add_signed(disp), SDR_MODE);
            let over = *field::<29>(&mut image, IS_OVER_1080P).unwrap();
            assert_eq!(over[..3] == [0xb0, 0x01, 0xc3], hd_ui);
            assert_eq!(same(&over[..], STOCK_IS_OVER_1080P), !hd_ui);
            for rva in [ASSET_TIER_CMP_1, ASSET_TIER_CMP_2] {
                let cmp = *field::<6>(&mut image, rva).unwrap();
                assert_eq!(cmp[2..6] == 720u32.to_le_bytes(), hd_ui);
                assert_eq!(same(&cmp[..], STOCK_ASSET_TIER_CMP), !hd_ui);
            }
            // Patched once, the image is no longer the stock one: refused.
            assert!(prepare_1080p(&mut image, hd_ui).is_err());
        }
    }

    /// The fit starts with the two loads it replaces, both its short jumps
    /// land on its `ret`, and its load of the canvas height reaches
    /// `CANVAS_HEIGHT` from where it is placed.
    #[test]
    fn fit_code_jumps_to_its_end_and_reads_the_canvas_height() {
        let code = fit_code(TEXT_CAVE);
        assert_eq!(code.len(), 42);
        assert_eq!(code[..9], STOCK_FIXED_SIZE_LOADS);
        assert_eq!(code[41], 0xc3);
        for at in [17, 27] {
            assert!(matches!(code[at], 0x7e | 0x76), "short jump at {at}");
            assert_eq!(at + 2 + code[at + 1] as usize, 41);
        }
        assert_eq!(code[9..11], [0x8b, 0x0d]);
        let disp = i32::from_le_bytes(code[11..15].try_into().unwrap());
        assert_eq!((TEXT_CAVE + 15).wrapping_add_signed(disp), CANVAS_HEIGHT);
    }

    /// With the retail executable (as above): after the 1080p patch, the fixed
    /// size loads call the fit, placed in `.text`'s padding.
    #[test]
    fn fits_the_retail_image_interface() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let mut image = victory_loader::prepare(&bytes).unwrap();
        prepare_1080p(&mut image, true).unwrap();
        prepare_ui_fit(&mut image).unwrap();
        let site = *field::<9>(&mut image, FIXED_SIZE_LOADS).unwrap();
        assert_eq!(site[0], 0xe8);
        let rel = i32::from_le_bytes(site[1..5].try_into().unwrap());
        assert_eq!((FIXED_SIZE_LOADS + 5).wrapping_add_signed(rel), TEXT_CAVE);
        let text = image.info.sections[0].clone();
        let cave = (text.file_offset + TEXT_CAVE - TEXT_RVA) as usize;
        assert_eq!(image.bytes[cave..cave + 42], fit_code(TEXT_CAVE)[..]);
        // Patched once: refused.
        assert!(prepare_ui_fit(&mut image).is_err());
    }

    /// With the retail executable named by `VICTORY_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): the four fields hold what a 1440p
    /// output needs, for both scene sizes; without it, nothing is checked.
    #[test]
    fn patches_the_retail_image_for_1440p() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for (render_1080p, scene) in [(false, (2560, 1440)), (true, (1920, 1080))] {
            let mut image = victory_loader::prepare(&bytes).unwrap();
            assert_eq!(prepare(&mut image, render_1080p).unwrap(), scene);
            let mode = *field::<16>(&mut image, SDR_MODE).unwrap();
            assert_eq!(mode[..4], WIDTH.to_le_bytes());
            assert_eq!(mode[4..8], HEIGHT.to_le_bytes());
            let scale = f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap());
            assert_eq!((WIDTH as f32 * scale) as u32, scene.0);
            let load = *field::<8>(&mut image, UI_VIEWPORT_LOAD).unwrap();
            let disp = i32::from_le_bytes(load[4..].try_into().unwrap());
            assert_eq!(UI_VIEWPORT_LOAD.wrapping_add(8).wrapping_add_signed(disp), SDR_MODE);
            // Patched once, the image is no longer the stock one: refused.
            assert!(prepare(&mut image, render_1080p).is_err());
        }
    }

    /// With the retail executable (as above): the upscaler path at each
    /// scale, alone (4K output) and after the 1440p patch; the scaled
    /// branch then loads the mode's scale and the noted mode is its
    /// FidelityFX mode.
    #[test]
    fn patches_the_upscaler_path() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for native in [false, true] {
            for mode in [Mode::Dlaa, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance] {
                let mut image = victory_loader::prepare(&bytes).unwrap();
                if native {
                    prepare(&mut image, false).unwrap();
                }
                prepare_upscaler(&mut image, mode).unwrap();
                assert_eq!(*field::<8>(&mut image, RENDERER_SELECTION).unwrap(), [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90]);
                let sizing = *field::<14>(&mut image, UPSCALER_SIZING).unwrap();
                assert_eq!(sizing[1], mode.ffx_mode());
                assert_eq!(sizing[12..], [0xeb, 0x0a]);
                // The jump lands on the scaled load.
                assert_eq!(UPSCALER_SIZING + 14 + 0x0a, SCALED_LOAD);
                let disp = i32::from_le_bytes(*field::<4>(&mut image, SCALED_LOAD + 4).unwrap());
                let loaded = (SCALED_LOAD + 8).wrapping_add_signed(disp);
                assert_eq!(f32::from_le_bytes(*field::<4>(&mut image, loaded).unwrap()), mode.scale());
                assert_eq!(f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap()), mode.scale());
                // The shared constant stays as it was.
                assert_eq!(*field::<4>(&mut image, UPSCALER_SCALE).unwrap(), (2.0f32 / 3.0).to_le_bytes());
                // Patched once, refused.
                assert!(prepare_upscaler(&mut image, mode).is_err());
            }
        }
    }
}
