//! A 2560x1440 SDR display for the supported Series X retail image (the game,
//! 1.0.2.1): the title presents at 3840x2160 on Series X, its scene drawn at
//! 2560x1440 and scaled up by its own temporal pass. With 1440p asked for
//! (`PORTSIDE_NATIVE_1440P=1`, or `PORTSIDE_RENDER_1080P=1` for a 1920x1080
//! scene scaled to 1440p), the image's SDR display mode, the scanout
//! reservation, the temporal scene scale and the Settings viewport load are
//! patched before it is mapped: the title then makes a 1440p output, and no
//! 4K pass runs.
//!
//! Ported from DexNom's fork (DexNom/Portside, `apps/portside/src/native_1440p.rs`,
//! GPL-3.0-or-later), its native 1440p part only. Every field is checked
//! against the stock bytes first: another build is refused, not patched.

use anyhow::{Context, Result, ensure};
use portside_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use portside_hle::streamline::Mode;
use portside_loader::PreparedImage;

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

/// Two 64 KiB-aligned, tiled RGBA8 scanout buffers of `width`x`height`.
fn scanout_buffers(width: u32, height: u32) -> Result<u64> {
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
    Ok(texture.size.next_multiple_of(64 * 1024) * 2)
}

/// The scanout reservation for the buffers of `planes` (each `(width,
/// height)`), rounded to 2 MiB: the title's bump allocator (`0x1456a2a60`)
/// stops at an int3 when a buffer does not fit, and `0x14247ad10` at one when
/// 2 MiB or more are left over. With its interface on its own plane the title
/// takes that plane's buffers (`0x145eb2590`, 2560x1440 RGBA8) from it first.
fn scanout_pool(planes: &[(u32, u32)]) -> Result<u32> {
    let mut bytes = 0;
    for &(width, height) in planes {
        bytes += scanout_buffers(width, height)?;
    }
    Ok(u32::try_from(bytes.next_multiple_of(2 << 20))?)
}

/// Two 64 KiB-aligned, tiled RGBA8 scanout buffers, rounded to 2 MiB to match
/// the title's allocation check.
fn scanout_pool_size(width: u32, height: u32) -> Result<u32> {
    scanout_pool(&[(width, height)])
}

/// Patches `image` for a `output` SDR display (`(2560, 1440)` or `(1920, 1080)`)
/// with the scene drawn at `render`. Returns the scene's size.
///
/// `hd_ui` (an output below 1440p only): the title's 1440p/4K interface tier
/// is kept (`IS_OVER_1080P`, `ASSET_TIER_CMP_*` patched); without it, the
/// title chooses its interface for the output as it is (its own 1080p tier).
///
/// `ui_plane`: the interface is drawn on its own plane (`prepare_ui_plane`),
/// so the Settings viewport keeps loading the plane's size, as it does stock.
pub(super) fn prepare_output(
    image: &mut PreparedImage,
    output: (u32, u32),
    render: (u32, u32),
    hd_ui: bool,
    ui_plane: bool,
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

    // With the interface on its own plane its buffers come from the same reservation.
    let pool_size = if ui_plane { scanout_pool(&[UI_PLANE, (out_w, out_h)])? } else { scanout_pool_size(out_w, out_h)? };
    let reservation = field::<5>(image, SCANOUT_RESERVATION)?;
    ensure!(*reservation == [0xb9, 0, 0, 0, 4], "unexpected Series X scanout reservation");
    reservation[1..].copy_from_slice(&pool_size.to_le_bytes());

    let scale = field::<4>(image, TEMPORAL_SCALE)?;
    ensure!(*scale == (2.0f32 / 3.0).to_le_bytes(), "unexpected Series X temporal scene scale");
    *scale = (render_width as f32 / out_w as f32).to_le_bytes();

    // Settings lays out its preview panels with a viewport setter of its
    // own that loads the legacy UI size (3840x2160) even when a smaller UI
    // surface was made: it reads the selected SDR mode instead. With the
    // interface on its own plane that size is the plane's: left as it is.
    let viewport = field::<8>(image, UI_VIEWPORT_LOAD)?;
    ensure!(
        *viewport == [0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05],
        "unexpected Settings viewport size load"
    );
    if !ui_plane {
        let displacement = (SDR_MODE as i32) - (UI_VIEWPORT_LOAD as i32 + 8);
        viewport[4..].copy_from_slice(&displacement.to_le_bytes());
    }
    Ok((render_width, render_height))
}

/// Patches `image` for a 2560x1440 output; the scene is drawn at 2560x1440,
/// or at 1920x1080 with `render_1080p`. Returns the scene's size.
pub(super) fn prepare(image: &mut PreparedImage, render_1080p: bool) -> Result<(u32, u32)> {
    let render = if render_1080p { (WIDTH_1080, HEIGHT_1080) } else { (WIDTH, HEIGHT) };
    // (A 1440p output is over 1080p for the title itself: `hd_ui` changes nothing.)
    prepare_output(image, (WIDTH, HEIGHT), render, true, false)
}

/// Patches `image` for a native 1920x1080 output and 1920x1080 scene; with
/// `hd_ui`, the interface the title has at 1440p and 4K is kept; with
/// `ui_plane`, the interface is on its own plane (`prepare_ui_plane`, applied
/// first) and the Settings viewport is left stock (`prepare_output`).
pub(super) fn prepare_1080p(image: &mut PreparedImage, hd_ui: bool, ui_plane: bool) -> Result<(u32, u32)> {
    prepare_output(image, (WIDTH_1080, HEIGHT_1080), (WIDTH_1080, HEIGHT_1080), hd_ui, ui_plane)
}

/// The title can draw its interface on a plane of its own, the "UI plane"
/// the console's display scales to the screen: its video settings
/// (`[settings manager]+0x450`: a flag at +0x1e8, the plane's size at
/// +0x1ec/+0x1f0, the display's at +0x204/+0x208) say so, and the device
/// parameters carry it (+0x13c, the size at +0x134/+0x138; `0x14a9438f4`,
/// `0x14a9438ec`/`f0` once copied). Then the interface's canvas is the
/// plane's (`0x141de4030`), its targets are made at that size
/// (`0x145eb2590`) and the frame is presented with the plane as a second one.
/// Here the flag is off: the interface is drawn into the output at its own
/// pixel size, which the title designs for a 1440p plane (the HUD, menus and
/// prompts keep their 1440p size at every output; only trees laid out against
/// the canvas follow it). Its three readers are patched to a 2560x1440 plane.
///
/// `0x1407b4e10` picks the plane's size (the settings' when the flag is set,
/// else the display's) into its last two outputs: they get 2560 and 1440.
const UI_PLANE_SIZE_PICK: u32 = 0x007b_4ec1;
const STOCK_UI_PLANE_SIZE_PICK: &str = "6edc2d9aa10e20397c17be7642f15260625433ac75c9af7d5755536b16f7b814";
/// `0x141e0fb30` (the device parameters made at the start) copies the flag:
/// `mov al, [rdi+0x1e8]` becomes `mov al, 1` (the size comes from the pick).
const UI_PLANE_FLAG_COPY: u32 = 0x01e0_fb69;
const STOCK_UI_PLANE_FLAG_COPY: &str = "79b808935d64ed64f88414b9bb8f696c996005b2ce05e5a81ac93b3c6218f739";
/// `0x1426192a0` (the parameters made again after a change of the settings)
/// reads the flag and the size into its own copy, before `0x141de4030`.
const UI_PLANE_REBUILD: u32 = 0x0261_92d2;
const STOCK_UI_PLANE_REBUILD: &str = "3b563737bf19ca4ed754a63c464f01cc73b0d01c2d5f089fd302c90a7bd3eabe";
/// The plane: the title's interface design size.
const UI_PLANE: (u32, u32) = (WIDTH, HEIGHT);

/// `nop dword [rax+rax+0]`.
const NOP8: [u8; 8] = [0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0];

/// The size pick's 46 bytes: `mov rcx, [rsp+0xc0]` (its last output, as
/// before), `mov dword [rbp], w`, `mov dword [rcx], h`, nops. What follows is
/// the function's epilogue: rdi, rsi and eax, no longer set, are not read.
fn ui_plane_size_pick() -> [u8; 46] {
    let (w, h) = UI_PLANE;
    let mut code = [0x90; 46];
    code[..8].copy_from_slice(&[0x48, 0x8b, 0x8c, 0x24, 0xc0, 0, 0, 0]);
    code[8..11].copy_from_slice(&[0xc7, 0x45, 0x00]);
    code[11..15].copy_from_slice(&w.to_le_bytes());
    code[15..17].copy_from_slice(&[0xc7, 0x01]);
    code[17..21].copy_from_slice(&h.to_le_bytes());
    for at in [21, 29, 37] {
        code[at..at + 8].copy_from_slice(&NOP8);
    }
    code
}

/// The rebuild's 46 bytes: `mov dword [rsi+0x134], w`, `mov dword
/// [rsi+0x138], h`, `mov byte [rsi+0x13c], 1`, `mov rcx, rsi` (the argument
/// of the call that follows, as before), nops.
fn ui_plane_rebuild() -> [u8; 46] {
    let (w, h) = UI_PLANE;
    let mut code = [0x90; 46];
    code[..6].copy_from_slice(&[0xc7, 0x86, 0x34, 0x01, 0, 0]);
    code[6..10].copy_from_slice(&w.to_le_bytes());
    code[10..16].copy_from_slice(&[0xc7, 0x86, 0x38, 0x01, 0, 0]);
    code[16..20].copy_from_slice(&h.to_le_bytes());
    code[20..27].copy_from_slice(&[0xc6, 0x86, 0x3c, 0x01, 0, 0, 0x01]);
    code[27..30].copy_from_slice(&[0x48, 0x89, 0xf1]);
    code[30..38].copy_from_slice(&NOP8);
    code[38..46].copy_from_slice(&NOP8);
    code
}

/// Patches `image` so that the title draws its interface on a 2560x1440 plane
/// of its own, presented as a second plane and scaled to the screen with the
/// frame (`PORTSIDE_1080P_UI_PLANE=1`), as on the console: the HUD, menus and
/// prompts then keep their proportions at a 1080p output. Use with
/// `prepare_1080p(.., ui_plane: true)`. Every field is checked first; nothing
/// is written if one differs.
pub(super) fn prepare_ui_plane(image: &mut PreparedImage) -> Result<()> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the interface plane is only known for the retail build {RETAIL_BUILD}"
    );
    ensure!(same(&field::<46>(image, UI_PLANE_SIZE_PICK)?[..], STOCK_UI_PLANE_SIZE_PICK), "unexpected interface plane size pick");
    ensure!(same(&field::<6>(image, UI_PLANE_FLAG_COPY)?[..], STOCK_UI_PLANE_FLAG_COPY), "unexpected interface plane flag copy");
    ensure!(same(&field::<46>(image, UI_PLANE_REBUILD)?[..], STOCK_UI_PLANE_REBUILD), "unexpected interface plane rebuild");
    *field::<46>(image, UI_PLANE_SIZE_PICK)? = ui_plane_size_pick();
    // `mov al, 1` and a 4-byte nop.
    *field::<6>(image, UI_PLANE_FLAG_COPY)? = [0xb0, 0x01, 0x0f, 0x1f, 0x40, 0x00];
    *field::<46>(image, UI_PLANE_REBUILD)? = ui_plane_rebuild();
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
/// DLSS can take its upscale dispatches over (`portside_hle::modules::fidelityfx`).
/// On Series X the stock title uses its own temporal pass instead and never
/// loads its upscaler. The FidelityFX quality mode the title notes is
/// `mode`'s; the temporal scene scale (the title's own pass, and
/// `prepare`'s 1440p patch) is set to the same scale, as the stock Series X
/// image pairs them (2/3 each). Every patched instruction is checked against
/// the stock bytes first; nothing is written if one differs.
///
/// From DexNom's fork (DexNom/Portside, `apps/portside/src/native_1440p.rs`,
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

    /// With the retail executable named by `PORTSIDE_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): the four fields hold what a 1080p output
    /// needs, and the interface tier checks are patched with `hd_ui` only;
    /// without it, nothing is checked.
    #[test]
    fn patches_the_retail_image_for_1080p() {
        let Some(path) = std::env::var_os("PORTSIDE_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for hd_ui in [true, false] {
            let mut image = portside_loader::prepare(&bytes).unwrap();
            assert_eq!(prepare_1080p(&mut image, hd_ui, false).unwrap(), (WIDTH_1080, HEIGHT_1080));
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
            assert!(prepare_1080p(&mut image, hd_ui, false).is_err());
        }
    }

    /// The reservation with the interface plane holds its two 2560x1440
    /// buffers (0xf00000 each: the size the title asked for when the 1080p
    /// reservation alone was too small) and the output's two, with less than
    /// 2 MiB left over (the title's check).
    #[test]
    fn scanout_pool_holds_the_ui_plane_buffers() {
        assert_eq!(scanout_buffers(2560, 1440).unwrap(), 2 * 0xf0_0000);
        assert_eq!(scanout_buffers(1920, 1080).unwrap(), 2 * 0x87_0000);
        let used = scanout_buffers(2560, 1440).unwrap() + scanout_buffers(1920, 1080).unwrap();
        let pool = u64::from(scanout_pool(&[UI_PLANE, (WIDTH_1080, HEIGHT_1080)]).unwrap());
        assert_eq!(pool, 0x300_0000);
        assert!(pool >= used && pool - used < 2 << 20, "pool={pool:#x} used={used:#x}");
        assert_eq!(scanout_pool(&[(WIDTH_1080, HEIGHT_1080)]).unwrap(), scanout_pool_size(WIDTH_1080, HEIGHT_1080).unwrap());
    }

    /// The plane's code: its sizes where the instructions take them, and the
    /// lengths of the stock code it replaces.
    #[test]
    fn ui_plane_code_holds_the_plane_size() {
        let (w, h) = UI_PLANE;
        let pick = ui_plane_size_pick();
        assert_eq!(pick[..8], [0x48, 0x8b, 0x8c, 0x24, 0xc0, 0, 0, 0]);
        assert_eq!(pick[8..11], [0xc7, 0x45, 0x00]);
        assert_eq!(pick[11..15], w.to_le_bytes());
        assert_eq!(pick[15..17], [0xc7, 0x01]);
        assert_eq!(pick[17..21], h.to_le_bytes());
        assert_eq!(pick[45], 0x90);
        let rebuild = ui_plane_rebuild();
        assert_eq!(rebuild[6..10], w.to_le_bytes());
        assert_eq!(rebuild[16..20], h.to_le_bytes());
        assert_eq!(rebuild[20..27], [0xc6, 0x86, 0x3c, 0x01, 0, 0, 0x01]);
        assert_eq!(rebuild[27..30], [0x48, 0x89, 0xf1]);
        assert_eq!((w, h), (2560, 1440));
    }

    /// With the retail executable (as above): the plane's three readers are
    /// patched, the 1080p output's other fields are as without it, and the
    /// Settings viewport keeps its stock load; patched once, refused.
    #[test]
    fn patches_the_retail_image_for_the_ui_plane() {
        let Some(path) = std::env::var_os("PORTSIDE_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let mut image = portside_loader::prepare(&bytes).unwrap();
        prepare_ui_plane(&mut image).unwrap();
        assert_eq!(prepare_1080p(&mut image, true, true).unwrap(), (WIDTH_1080, HEIGHT_1080));
        assert_eq!(*field::<46>(&mut image, UI_PLANE_SIZE_PICK).unwrap(), ui_plane_size_pick());
        assert_eq!(*field::<6>(&mut image, UI_PLANE_FLAG_COPY).unwrap(), [0xb0, 0x01, 0x0f, 0x1f, 0x40, 0x00]);
        assert_eq!(*field::<46>(&mut image, UI_PLANE_REBUILD).unwrap(), ui_plane_rebuild());
        let load = *field::<8>(&mut image, UI_VIEWPORT_LOAD).unwrap();
        assert_eq!(load, [0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05]);
        let mode = *field::<16>(&mut image, SDR_MODE).unwrap();
        assert_eq!(mode[..8], [WIDTH_1080.to_le_bytes(), HEIGHT_1080.to_le_bytes()].concat()[..]);
        // The scanout reservation holds the plane's buffers too.
        let reservation = *field::<5>(&mut image, SCANOUT_RESERVATION).unwrap();
        assert_eq!(reservation[0], 0xb9);
        let pool = u32::from_le_bytes(reservation[1..].try_into().unwrap());
        assert_eq!(pool, scanout_pool(&[UI_PLANE, (WIDTH_1080, HEIGHT_1080)]).unwrap());
        assert!(prepare_ui_plane(&mut image).is_err());
    }

    /// With the retail executable named by `PORTSIDE_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): the four fields hold what a 1440p
    /// output needs, for both scene sizes; without it, nothing is checked.
    #[test]
    fn patches_the_retail_image_for_1440p() {
        let Some(path) = std::env::var_os("PORTSIDE_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for (render_1080p, scene) in [(false, (2560, 1440)), (true, (1920, 1080))] {
            let mut image = portside_loader::prepare(&bytes).unwrap();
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
        let Some(path) = std::env::var_os("PORTSIDE_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for native in [false, true] {
            for mode in [Mode::Dlaa, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance] {
                let mut image = portside_loader::prepare(&bytes).unwrap();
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
