//! `PORTSIDE_NAN_SCRUB` ([`super::nan_scrub`]): translated programs write +0
//! where a float leaving them is no number or infinite (pixel colours, UAV
//! stores, vertex and mesh outputs; a mesh or vertex position becomes one
//! that lights nothing), and translate exactly as before with it off.
//!
//! GPU cases run on WARP only.

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::{Dispatch, Draw, Host, Root, View};
use super::shader::Shader;
use super::valu_tests::{
    ONE_AT_A_TIME, build_cs, build_table_typed_cs, mubuf_idxen, run_cases_on, s_load_dwordx4_off,
    vgpr, vop1,
};
use super::{HostShader, emit, scrub};
use crate::dxbc::{Container, FourCC};
use crate::native::{
    ComputeIo, HwStage, MeshIo, NativeProgram, PsInput, ResourceType, RootParam, RootType,
    StageIo, Usage, UsedResource, VsOutput,
};
use crate::{io, ir, resource, structure};

const NAN: u32 = 0x7FC0_0000;
const INF: u32 = 0x7F80_0000;
const NEG_INF: u32 = 0xFF80_0000;
const S_ENDPGM: u32 = 0xBF81_0000;

/// `f()` with [`super::nan_scrub`] giving `bits` on this thread.
fn with_scrub<T>(bits: u8, f: impl FnOnce() -> T) -> T {
    let prev = super::NAN_SCRUB_FOR_TESTS.replace(Some(bits));
    let out = f();
    super::NAN_SCRUB_FOR_TESTS.set(prev);
    out
}

fn finite(bits: u32) -> bool {
    bits & 0x7F80_0000 != 0x7F80_0000
}

/// FNV-1a (64 bits) of a translation.
fn digest(dxil: &[u8]) -> u64 {
    dxil.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[test]
fn the_switch_is_a_comma_list_and_off_by_default() {
    use super::parse_nan_scrub as parse;
    for off in [None, Some(""), Some("0"), Some("off"), Some("none"), Some("bogus")] {
        assert_eq!(parse(off), 0, "{off:?}");
    }
    assert_eq!(parse(Some("ps")), scrub::PS);
    assert_eq!(parse(Some("uav")), scrub::UAV);
    assert_eq!(parse(Some("vs")), scrub::VS);
    assert_eq!(parse(Some("ps,uav")), scrub::PS | scrub::UAV);
    assert_eq!(parse(Some(" UAV , vs ")), scrub::UAV | scrub::VS);
    assert_eq!(parse(Some("ps,bogus")), scrub::PS);
    assert_eq!(parse(Some("all")), scrub::ALL);
    assert_eq!(parse(Some("1")), scrub::ALL);
    let off = with_scrub(0, super::translation_fingerprint);
    let on = with_scrub(scrub::PS, super::translation_fingerprint);
    assert_ne!(off, on, "the switch must change translation_fingerprint()");
}

/// VOP2 `v_add_f32 v0, v1, v2`: the sum of root constants 0 and 1, a float
/// a float instruction wrote, stored raw (`buffer_store_dword`).
const ADD_F32: u32 = 3 << 25 | 2 << 9 | 257;

fn raw_float_store() -> HostShader {
    build_cs(&[ADD_F32], 1, 0)
}

/// `v_mov_b32 v0, v1`: root constant 0 as it is, stored raw: an integer as
/// far as the translation knows.
fn raw_integer_store() -> HostShader {
    build_cs(&[vop1(1, 0, vgpr(1))], 1, 0)
}

/// Raw stores: a dword a float instruction wrote is scrubbed under `uav`
/// alone; one the translation cannot tell from an integer is not.
#[test]
fn raw_stores_of_floats_become_zero_where_not_finite() {
    let cases = [
        [NAN, 0, 0, 0],
        [INF, 0, 0, 0],
        [NEG_INF, 0, 0, 0],
        [INF, NEG_INF, 0, 0],
        [1.5f32.to_bits(), 2.0f32.to_bits(), 0, 0],
        [(-0.5f32).to_bits(), 0, 0, 0],
    ];
    let warp = &[("warp", true)];
    for bits in [0, scrub::PS | scrub::VS, scrub::UAV, scrub::ALL] {
        let on = bits & scrub::UAV != 0;
        let shader = with_scrub(bits, raw_float_store);
        run_cases_on(&shader, &cases, warp, |backend, i, inputs, got| {
            let want = f32::from_bits(inputs[0]) + f32::from_bits(inputs[1]);
            if want.is_finite() {
                assert_eq!(got, want.to_bits(), "{backend} {bits:#x} case {i}");
            } else if on {
                assert_eq!(got, 0, "{backend} {bits:#x} case {i}: {got:#x}");
            } else {
                assert!(!finite(got), "{backend} {bits:#x} case {i}: {got:#x}");
            }
        });
    }
    let shader = with_scrub(scrub::ALL, raw_integer_store);
    let ints = [[u32::MAX, 0, 0, 0], [NAN, 0, 0, 0], [0x7F80_1234, 0, 0, 0], [7, 0, 0, 0]];
    run_cases_on(&shader, &ints, warp, |backend, i, inputs, got| {
        assert_eq!(got, inputs[0], "{backend} case {i}: an integer store changed");
    });
}

/// `buffer_load_format_d16_xyzw` then `buffer_store_format_d16_xyzw`
/// through typed table views (as `typed_d16_table_uav_roundtrip_uint_sint_and_float`),
/// with a raw dump of what was loaded.
fn typed_d16_copy() -> HostShader {
    let mut body = Vec::new();
    body.extend_from_slice(&s_load_dwordx4_off(8, 4, 0));
    body.extend_from_slice(&s_load_dwordx4_off(12, 4, 32));
    body.extend_from_slice(&s_load_dwordx4_off(16, 4, 64));
    body.extend_from_slice(&mubuf_idxen(0x83, 2, 0, 8));
    body.extend_from_slice(&mubuf_idxen(0x87, 2, 0, 12));
    body.push(0x3408_0083); // v_lshlrev_b32 v4, 3, v0
    body.extend_from_slice(&[
        0x38 << 26 | 0x1D << 18 | 1 << 12,
        0x80 << 24 | (16u32 >> 2) << 16 | (2u32 << 8) | 4u32,
    ]); // buffer_store_dwordx2 v[2:3], v4, s[16:19], 0 offen
    let used = (0..3u32)
        .map(|k| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: k * 8,
            lower_bound: k,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 0,
        })
        .collect();
    build_table_typed_cs(&body, used)
}

/// Typed 16-bit stores: halves that are no finite number become +0 through
/// a float view; through integer views the host marks (`VIEW_INTEGER`)
/// every bit pattern, those of no number included, is kept.
#[test]
fn typed_half_stores_scrub_float_views_and_keep_integer_ones() {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_UINT,
    };
    let _serial = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let uint_bits: [u32; 8] = [
        0x7E00_FFFF, 0x7C00_FC00, 0xFFFF_8000, 0xABCD_1234, 0x0002_7E01, 0x7BFF_FBFF,
        0xDEAD_BEEF, 0xFFFF_FFFF,
    ];
    // NaN 0x7E00, +Inf 0x7C00, -Inf 0xFC00 among 1.0, 0.5, -2.0...
    let float_bits: [u32; 8] = [
        0x7E00_3C00, 0x3800_7C00, 0xFC00_C000, 0x4500_0000, 0x3E00_BE00, 0x7E00_7C00,
        0x3C00_0000, 0x4200_C000,
    ];
    let scrubbed = |dword: u32| {
        let half = |h: u32| if h & 0x7C00 == 0x7C00 { 0 } else { h };
        half(dword & 0xFFFF) | half(dword >> 16) << 16
    };
    let zeros = [0u32; 8];
    let Ok(host) = Host::new(true) else {
        eprintln!("no WARP device; skipped");
        return;
    };
    for bits in [0, scrub::UAV] {
        let shader = with_scrub(bits, typed_d16_copy);
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        for (label, format, word, input) in [
            ("UINT", DXGI_FORMAT_R16G16B16A16_UINT, 8 | super::VIEW_INTEGER, &uint_bits),
            ("FLOAT", DXGI_FORMAT_R16G16B16A16_FLOAT, 8, &float_bits),
        ] {
            let views = [
                View::TypedUav { data: input, format, elem_bytes: 8 },
                View::TypedUav { data: &zeros, format, elem_bytes: 8 },
                View::RawUav(8),
            ];
            // The table at heap index 0.
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(ud)),
                            (1, Root::View { srv: true, data: vec![word, word, 1] }),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            let stored = &out[1];
            if label == "UINT" || bits == 0 {
                if label == "UINT" {
                    assert_eq!(stored, input, "{label} {bits:#x}: integer bits changed");
                } else {
                    // Without the switch the halves stay what they were
                    // (no number stays no number).
                    for (k, (&got, &was)) in stored.iter().zip(input).enumerate() {
                        assert_eq!(scrubbed(got), scrubbed(was), "{label} off, dword {k}");
                        assert_eq!(got & 0x7C00_7C00, was & 0x7C00_7C00, "{label} off, dword {k}");
                    }
                }
            } else {
                let want: Vec<u32> = input.iter().map(|&d| scrubbed(d)).collect();
                assert_eq!(stored, &want, "{label} {bits:#x}: {stored:08x?}");
            }
        }
    }
}

/// `image_store v[2:5], v[6:7], s[8:15] dmask:0xf 2D` of root constants 0..3
/// to texel (0, 0) of the texture UAV at table entry 0.
fn texture_store() -> HostShader {
    let mut words = vec![
        0xBE85_0380u32, // s_mov_b32 s5, 0
        0xF40C_0202,    // s_load_dwordx8 s[8:15], s[4:5], 0
        0xFA00_0000,
        vop1(1, 6, 128), // v_mov_b32 v6, 0
        vop1(1, 7, 128), // v_mov_b32 v7, 0
    ];
    for k in 0..4u8 {
        words.push(vop1(1, 2 + k, u16::from(k))); // v_mov_b32 v<2+k>, s<k>
    }
    words.extend([0xF020_1F08, 0x0002_0206, S_ENDPGM]);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let lowered = super::lower::lower(&super::lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .unwrap();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        uses_resource_heap: false,
        table_cbv_computed: Vec::new(),
    };
    validate(&shader);
    shader
}

/// Texture stores (RGBA32F UAV): every channel that is no finite number
/// becomes +0 under `uav`, whatever wrote it.
#[test]
fn texture_stores_become_zero_where_not_finite() {
    let _serial = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no WARP device; skipped");
        return;
    };
    let input = [NAN, INF, 0.75f32.to_bits(), NEG_INF];
    for bits in [0, scrub::PS | scrub::VS, scrub::UAV] {
        let shader = with_scrub(bits, texture_store);
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Constants {
                ud[u.index as usize] = input[u.dword as usize];
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::TextureUav(1, 1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch");
        let texel = &out[0][..4];
        assert_eq!(texel[2], input[2], "{bits:#x}: {texel:08x?}");
        for k in [0, 1, 3] {
            if bits & scrub::UAV != 0 {
                assert_eq!(texel[k], 0, "{bits:#x}: {texel:08x?}");
            } else {
                assert!(!finite(texel[k]), "{bits:#x}: {texel:08x?}");
            }
        }
    }
}

/// `SPI_PS_INPUT_ADDR` PERSP_CENTER: I and J in v0, v1.
const PERSP_CENTER: u32 = 1 << 1;

fn element(name: &str, kind: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

/// A pixel program exporting TEXCOORD0 (attribute 0, row 0) as it is
/// interpolated, to mrt0.
fn colour_pixel() -> HostShader {
    let mut words = Vec::new();
    for c in 0..4u32 {
        words.push(0xC800_0000 | (2 + c) << 18 | c << 8); // v_interp_p1_f32 v<2+c>, v0, attr0.c
        words.push(0xC801_0001 | (2 + c) << 18 | c << 8); // v_interp_p2_f32 v<2+c>, v1, attr0.c
    }
    words.extend([0xF800_180F, 0x0504_0302, S_ENDPGM]); // exp mrt0 v2, v3, v4, v5 done vm
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1111,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: PERSP_CENTER,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut target = element("SV_Target", 16, 0);
    target.usage = 15;
    let isg1 = super::container::signature(&[element("TEXCOORD", 0, 0)], true);
    let osg1 = super::container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let st = structure::structure(&p).unwrap();
    let shader = emit(&c, &native, &p, &st, &io, &res).unwrap();
    validate(&shader);
    shader
}

fn validate(shader: &HostShader) {
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut shader.dxil.clone()).unwrap();
    }
}

/// Our vertex program: POSITION and TEXCOORD through as they are.
fn pass_through_vertex() -> HostShader {
    let mut s = Shader::new(false);
    s.inputs = vec![element("POSITION", 0, 0), element("TEXCOORD", 0, 1)];
    for e in &mut s.inputs {
        e.usage = 15;
    }
    s.outputs = vec![element("TEXCOORD", 0, 0), element("SV_Position", 3, 1)];
    for (i, e) in s.outputs.iter_mut().enumerate() {
        e.usage = 15;
        e.interp = if i == 1 { 4 } else { 2 };
    }
    for row in 0..2 {
        for col in 0..4 {
            let args = [s.m.i32(row), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let v = s.op(s.entry, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let args = [s.m.i32(1 - row), s.m.i32(0), s.m.i8(col), v];
            s.op(s.entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.m.terminate(s.entry, Term::Ret);
    HostShader {
        stage: HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        uses_resource_heap: false,
        table_cbv_computed: Vec::new(),
    }
}

/// Pixel colours: TEXCOORD0 = (NaN, +Inf, 0.25, -Inf) at every corner of a
/// triangle over an 8x8 target, exported as interpolated. With `ps` the
/// target holds (0, 0, 0.25, 0); without it (or with `uav,vs` alone) what
/// was no number stays so.
#[test]
fn pixel_colours_become_zero_where_not_finite() {
    let _serial = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no WARP device; skipped");
        return;
    };
    let vs = pass_through_vertex();
    validate(&vs);
    let t = [f32::NAN, f32::INFINITY, 0.25, f32::NEG_INFINITY];
    let mut vertices = Vec::new();
    for p in [[-1.0f32, 1.0], [-1.0, -3.0], [3.0, 1.0]] {
        vertices.extend([p[0], p[1], 0.5, 1.0]);
        vertices.extend(t);
    }
    for bits in [0, scrub::UAV | scrub::VS, scrub::PS] {
        let ps = with_scrub(bits, colour_pixel);
        let (root, pso) = host.pipeline(&vs, &ps).expect("pipeline");
        let out = host
            .draw(
                &root,
                &pso,
                &Draw {
                    roots: Vec::new(),
                    textures: &[],
                    samplers: &[],
                    vertices: &vertices,
                    stride: 32,
                    size: (8, 8),
                    mesh_groups: 0,
                },
            )
            .expect("draw");
        assert_eq!(out.len(), 64);
        for (n, texel) in out.iter().enumerate() {
            assert!((texel[2] - 0.25).abs() < 1e-6, "{bits:#x} pixel {n}: {texel:?}");
            for k in [0, 1, 3] {
                if bits & scrub::PS != 0 {
                    assert_eq!(texel[k].to_bits(), 0, "{bits:#x} pixel {n}: {texel:?}");
                } else {
                    assert!(!texel[k].is_finite(), "{bits:#x} pixel {n}: {texel:?}");
                }
            }
        }
    }
}

/// How a mesh program's lane-1 corner of its triangle comes out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Corner {
    Finite,
    /// Its x not a number.
    NaN,
    /// Its x +Inf.
    Inf,
}

/// A one-wave triangle mesh program (as `emit::tests::triangle_mesh`): vertex
/// `lane` at (lane & 1 ? 3 : -1, lane & 2 ? 3 : -1, 0.5, 1), triangle
/// (0, 1, 2) over the whole target, and TEXCOORD0 = (n, i, 0.5, 1) with
/// n = 0 * (1 / (lane - 1)) and i = (1 / (lane - 1))^2: no number and +Inf
/// at vertex 1, finite (+-0 and 1) at the others.
fn triangle_mesh(corner: Corner) -> HostShader {
    let mut words = vec![
        0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04FF, // v_mul_f32 v4, 4.0, v2
        4.0f32.to_bits(),
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06FF, // v_mul_f32 v5, 2.0, v3
        2.0f32.to_bits(),
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7E18_0D01, // v_cvt_f32_u32 v12, v1
        0x0618_18F3, // v_add_f32 v12, -1.0, v12
        0x7E1A_550C, // v_rcp_f32 v13, v12 (lane 1: +Inf)
        0x101C_1A80, // v_mul_f32 v14, 0, v13 (lane 1: no number, else +-0)
        0x101E_1B0D, // v_mul_f32 v15, v13, v13 (lane 1: +Inf, else 1)
    ];
    match corner {
        Corner::Finite => {}
        Corner::NaN => words.push(0x0608_1D04), // v_add_f32 v4, v4, v14
        Corner::Inf => words.push(0x1008_1F04), // v_mul_f32 v4, v4, v15
    }
    words.extend([
        0x7E12_02FF, // v_mov_b32 v9, triangle (0, 1, 2)
        1 << 10 | 2 << 20,
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xF800_020F, // exp param0 v14, v15, v6, v7
        0x0706_0F0E,
        S_ENDPGM,
    ]);
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 0,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut texcoord = element("TEXCOORD", 0, 0);
    texcoord.usage = 0xF;
    texcoord.interp = 2;
    let mut position = element("SV_Position", 3, 1);
    position.usage = 0xF;
    let osg1 = super::container::signature(&[texcoord, position], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let shader = emit(&c, &native, &p, &st, &io, &res).unwrap();
    validate(&shader);
    shader
}

/// Mesh outputs on WARP (where it has mesh programs): with `vs`, the
/// attributes that are no finite number at one vertex reach the pixels as
/// +0 there (a scrubbed `colour_pixel` would hide nothing: it is not); a
/// triangle whose corner is no number or infinite lights nothing; a finite
/// triangle lights the whole target as without the switch.
#[test]
fn mesh_outputs_become_zero_and_bad_corners_light_nothing() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
        D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let _serial = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no WARP device; skipped");
        return;
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: the query writes the structure of the given size.
    let queried = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
        eprintln!("no mesh programs on WARP; skipped");
        return;
    }
    // The pixel program as without the switch.
    let ps = with_scrub(0, colour_pixel);
    let draw = |ms: &HostShader| {
        let root = host
            .root_signature_for(&[
                (ms, D3D12_SHADER_VISIBILITY_MESH),
                (&ps, D3D12_SHADER_VISIBILITY_PIXEL),
            ])
            .expect("root signature");
        let pso = host.mesh_pipeline_with(&root, &ms.dxil, &ps.dxil).expect("mesh pipeline");
        host.draw(
            &root,
            &pso,
            &Draw {
                roots: vec![(0, Root::Constants(vec![0])), (1, Root::Constants(vec![0]))],
                textures: &[],
                samplers: &[],
                vertices: &[],
                stride: 0,
                size: (16, 16),
                mesh_groups: 1,
            },
        )
        .expect("draw")
    };
    for bits in [0, scrub::PS | scrub::UAV, scrub::VS] {
        let on = bits & scrub::VS != 0;
        let texels = draw(&with_scrub(bits, || triangle_mesh(Corner::Finite)));
        assert_eq!(texels.len(), 256);
        for (n, t) in texels.iter().enumerate() {
            assert_eq!((t[2], t[3]), (0.5, 1.0), "{bits:#x} texel {n}: {t:?}");
            if on {
                assert_eq!(t[0], 0.0, "{bits:#x} texel {n}: {t:?}");
                assert!((0.0..=1.0).contains(&t[1]), "{bits:#x} texel {n}: {t:?}");
            } else {
                assert!(t[0].is_nan(), "{bits:#x} texel {n}: {t:?}");
                assert!(!t[1].is_finite(), "{bits:#x} texel {n}: {t:?}");
            }
        }
        for corner in [Corner::NaN, Corner::Inf] {
            let texels = draw(&with_scrub(bits, || triangle_mesh(corner)));
            let lit = texels.iter().filter(|t| t[3] != 0.0).count();
            if on {
                assert_eq!(lit, 0, "{bits:#x} {corner:?}: a bad corner's triangle lit texels");
            } else {
                eprintln!("{corner:?} corner without the switch: {lit} of 256 texels lit");
            }
        }
    }
}

/// With the switch off, these programs translate to the bytes the translator
/// made before it had the switch (recorded from that translator); with it
/// on they change, and the bits of other stages change nothing. (An
/// unrelated change to how one of them translates means recording these
/// again: the point is the off path, not these numbers.)
#[test]
fn off_translates_as_before_the_switch() {
    let programs: [(&str, u8, fn() -> HostShader); 7] = [
        ("raw float store", scrub::UAV, raw_float_store),
        ("raw integer store", 0, raw_integer_store),
        ("typed half store", scrub::UAV, typed_d16_copy),
        ("texture store", scrub::UAV, texture_store),
        ("pixel colour", scrub::PS, colour_pixel),
        ("mesh outputs", scrub::VS, || triangle_mesh(Corner::Finite)),
        ("mesh bad corner", scrub::VS, || triangle_mesh(Corner::NaN)),
    ];
    const BEFORE: [u64; 7] = [
        0xffcb_f9ee_7325_19da,
        0x7570_ba62_8dda_608d,
        0x8732_6eb5_cfb2_91d7,
        0x19f0_235b_61bc_bc03,
        0x7131_04b0_8646_00df,
        0x3692_d535_20a6_9d59,
        0x20f8_ec9f_60b0_ccef,
    ];
    let off: Vec<u64> = programs
        .iter()
        .map(|&(_, _, make)| digest(&with_scrub(0, make).dxil))
        .collect();
    let report: Vec<String> = programs
        .iter()
        .zip(&off)
        .map(|((name, ..), d)| format!("{name}: {d:#018x}"))
        .collect();
    assert_eq!(off, BEFORE, "off: {report:#?}");
    for (&(name, mine, make), &before) in programs.iter().zip(&off) {
        let others = with_scrub(scrub::ALL & !mine, make);
        assert_eq!(digest(&others.dxil), before, "{name}: other stages' bits changed it");
        if mine != 0 {
            let on = with_scrub(scrub::ALL, make);
            assert_ne!(digest(&on.dxil), before, "{name}: the switch changed nothing");
        }
    }
}
