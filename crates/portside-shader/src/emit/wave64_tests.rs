//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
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
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    dispatched_words(shader, constants, 1).map(|words| words[0])
}

/// The first `dwords` dwords of the UAV after `shader` ran with root constants `constants`;
/// none without a device that takes it.
fn dispatched_words(shader: &HostShader, constants: &[u32], dwords: u32) -> Option<Vec<u32>> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][..dwords as usize].to_vec())
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `PORTSIDE_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 64-bit mask the program does not track, read as a number by a select, in a console wave of
/// 64 that runs as two host waves of 32 (the DPP move makes it take the console's lanes, so the
/// halves form): `v_cndmask_b32` reads s[2:3] (root constants), so each lane takes its own bit of
/// it, lanes 32-63 the high dword's. Their host lane numbers are 0-31 in the second host wave, so
/// they must be numbered by their console lane, not by the host lane.
#[test]
fn lanes_past_32_take_the_high_dword_of_a_mask_held_as_a_number() {
    let words = [
        0x7E0E_02FA,
        0xFFFF_B100, // v_mov_b32_dpp v7, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        0xD501_0005,
        0x0009_0280, // v_cndmask_b32 v5, 0, 1, s[2:3]
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8002_0506, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    for (lo, hi) in [(0x5555_0F0F, 0xA0F0_1234), (u32::MAX, 0), (0, u32::MAX)] {
        let Some(out) = dispatched_words(&shader, &[0, 0, lo, hi], 64) else {
            return;
        };
        for lane in 0..64u32 {
            let bit = if lane < 32 {
                (lo >> lane) & 1
            } else {
                (hi >> (lane - 32)) & 1
            };
            assert_eq!(
                out[lane as usize], bit,
                "lane {lane} of the mask {hi:08x}{lo:08x}"
            );
        }
    }
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/Portside bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The wave size a lowering of `native` at a host of 32-lane waves asks for, and the shader.
fn lowered_with_wave(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
) -> (Option<u32>, HostShader) {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res.root_indexed_views,
    };
    (lowered.wave_size, shader)
}

/// Two console waves in a group of 128 threads, each run as two host waves of 32. Lane t goes
/// round a per-lane loop (t >> 4) + 1 times: it writes its sum to LDS and adds that of lane
/// t ^ 63 (in the other host wave of its console wave) with no barrier between, as one console
/// wave may; after the loop every lane adds lane 63's sum (`v_readlane_b32`). The loop's back
/// edge is taken as the console takes it, by each console wave as a whole, and the two console
/// waves go round 4 and 8 times: their host waves meet per console wave
/// ([`lower::with_pair_meetings`]). A group barrier in the loop would wait for the threads of
/// the console wave that left it (`CS_DefragHeap_ComputeRelocations`, groups of 128, whose
/// console waves walk a heap each its own way).
#[test]
fn console_waves_of_one_group_meet_on_their_own_in_loops_of_their_own() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half, same wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let back = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    // per lane, the loop's LDS write and read stand where not every lane runs: still 64 lanes,
    // and the lowering names the loop
    lower::take_needs();
    let (wave, _) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &HashSet::new()));
    assert_eq!(wave, Some(64));
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::with_pair_meetings(|| lower::branches_around(&st, &needs)), Some(vec![back]));
    // the back edge taken per console wave: waves of 32, meeting per console wave
    let wide = HashSet::from([back]);
    let (wave, shader) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &wide));
    assert_eq!(wave, Some(32));
    assert!(lower::take_needs().is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: each wave's lanes in step, writes before reads
    let console = |s0: u32| {
        let mut out = [0u32; 128];
        let mut lds = [0u32; 128];
        for w in 0..2u32 {
            let lanes = 64 * w..64 * w + 64;
            let mut sum: Vec<u32> = lanes.clone().map(|t| s0.wrapping_add(t)).collect();
            for round in 0..8 {
                let on: Vec<u32> = lanes.clone().filter(|t| round < (t >> 4) + 1).collect();
                if on.is_empty() {
                    break;
                }
                for &t in &on {
                    lds[t as usize] = sum[(t - 64 * w) as usize];
                }
                for &t in &on {
                    let k = (t - 64 * w) as usize;
                    sum[k] = sum[k].wrapping_add(lds[(t ^ 63) as usize]);
                }
            }
            let last = sum[63];
            for t in lanes {
                out[t as usize] = sum[(t - 64 * w) as usize].wrapping_add(last);
            }
        }
        out
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    for s0 in [0u32, 1000, 0xFFFF_FF00] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let want = console(s0);
        assert_eq!(&out[0][..128], &want[..], "s0 = {s0:#x}");
    }
    eprintln!("ran on the hardware device: both console waves' loops, as the console runs them");
}

/// Which LDS accesses need the host waves of their console wave to meet
/// ([`lower::LdsOrder`]): before a barrier a lane writes its dword and reads it back (the
/// order counts); after it the lanes read and add with atomics only (it does not: a read
/// there may see another lane's atomic, so it is not taken as alike in every lane).
#[test]
fn lds_accesses_after_the_last_plain_write_need_no_meeting() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xD800_0000,
        0x0000_0001, // ds_add_u32 v1, v0
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st);
    let name = |&(b, i): &(usize, usize)| (p.blocks[b].insts[i].name(), p.blocks[b].insts[i].machine.offset);
    let mut unordered: Vec<_> = order.unordered.iter().map(name).collect();
    unordered.sort_unstable_by_key(|x| x.1);
    let unstable: Vec<_> = order.unstable.iter().map(name).collect();
    assert_eq!(unordered.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32", "ds_add_u32"]);
    assert_eq!(unstable.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32"]);
    assert!(unordered[0].1 > 0x10, "the read after the barrier");
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (issue #1243); the waves now take
/// their threads from a group counter. With `PORTSIDE_THREAD_TICKET=0` (the old rounding) the
/// count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        // SAFETY: tests that read this switch hold ONE_AT_A_TIME
        unsafe { std::env::set_var("PORTSIDE_THREAD_TICKET", if ticket { "1" } else { "0" }) };
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        unsafe { std::env::remove_var("PORTSIDE_THREAD_TICKET") };
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

/// Pure 1D wave32 compute groups (`[N, 1, 1]`) have linear 32-aligned warps on
/// NVIDIA and skip the LDS `ticket` entry barrier (0 barriers, 0 LDS dwords),
/// while still assigning every console thread uniquely.
#[test]
fn one_dimensional_wave32_group_skips_ticket_barrier() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let native = native_of(&words, false, 64); // 1D [64, 1, 1]
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let prep = lower::prepare(&lower::Parts {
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
    .expect("prepare");
    lower::TEST_HOST_WAVE.set(was);
    let bar_idx = super::bitcode::census::KINDS
        .iter()
        .position(|&k| k == "barrier")
        .unwrap();
    assert_eq!(
        prep.module().census().counts[bar_idx],
        0,
        "1D wave32 group must not emit a ticket entry barrier"
    );
    let lowered = prep.finish();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    if let Some(out) = dispatched_words(&shader, &[0; 4], 64) {
        let missing: Vec<usize> = (0..64).filter(|&i| out[i] != 1).collect();
        assert!(missing.is_empty(), "1D group threads not written once: {missing:?}");
    }
}

/// `split_lds` (wave64 on wave32) uses `lds_order.unordered` + per-block
/// `LdsState` tracking so:
/// - the first write at entry/after `s_barrier` emits NO meeting,
/// - consecutive `ds_read`s emit NO meeting between reads,
/// - reads after the last `s_barrier` (unordered piece) emit NO meeting,
/// - RAW (`ds_write` -> `ds_read`) and WAR (`ds_read` -> `ds_write`) STILL meet!
#[test]
fn split_lds_skips_redundant_barriers_and_keeps_raw_war_sound() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0 (own LDS byte addr)
        0x3A06_00BF, // v_xor_b32 v3, 63, v0 (partner in other wave32 half)
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3 (partner LDS byte addr)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0 (s0 + lane)
        // Entry (Clean): ds_write needs NO meeting before it -> becomes Dirty
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        // RAW (Dirty -> ds_read): MUST meet once -> becomes ReadOnly
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        // Consecutive ds_read (ReadOnly): NO meeting
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A08_0B04, // v_add_nc_u32 v4, v4, v5
        // WAR (ReadOnly -> ds_write): MUST meet once -> becomes Dirty
        0xD834_0000,
        0x0000_0401, // ds_write_b32 v1, v4
        // Explicit s_barrier -> resets to Clean; reads after it are unordered too!
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0600_0003, // ds_read_b32 v6, v3 (NO meeting)
        0xD8D8_0000,
        0x0700_0001, // ds_read_b32 v7, v1 (NO meeting)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7
        0xE070_1000,
        0x8002_0601, // buffer_store_dword v6, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let prep = lower::prepare(&lower::Parts {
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
    .expect("prepare");
    lower::TEST_HOST_WAVE.set(was);
    let bar_idx = super::bitcode::census::KINDS
        .iter()
        .position(|&k| k == "barrier")
        .unwrap();
    // Exact minimal barriers: 1 RAW meet + 1 WAR meet + 1 title `s_barrier` = 3
    // (0 entry barrier since 1D group skips ticket and there is no cross-lane exchange;
    // previously 7: every one of the 6 DS ops got a meet plus `s_barrier`!).
    assert_eq!(
        prep.module().census().counts[bar_idx],
        3,
        "expected exactly 3 barriers (RAW + WAR + s_barrier)"
    );
    let lowered = prep.finish();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    if let Some(out) = dispatched_words(&shader, &[100, 0, 0, 0], 64) {
        for t in 0..64u32 {
            // Round 1: lds[t] = 100 + t -> v4 = (100 + (t^63)) + (100 + t) = 263
            // Round 2: lds[t] = 263 -> v6 = 263 + 263 = 526
            assert_eq!(out[t as usize], 526, "lane {t} cross-half LDS hazard mismatch");
        }
    }
}

/// Pure-LDS `s_barrier` (UAV writes only after the barrier) omits the device-wide
/// UAV fence bit (`2`, `MEMBAR.GL`) and emits `barrier(9)` (`1 | 8`), whereas an
/// `s_barrier` with a UAV write reaching it and a UAV access reachable after it
/// (including around a loop) keeps bit 2 (`barrier(11)` = `1 | 2 | 8`).
#[test]
fn s_barrier_omits_uav_fence_on_pure_lds_and_keeps_it_across_uav_hazards() {
    let dump_barriers = |words: &[u32]| -> Option<Vec<String>> {
        let mut native = native_of(words, false, 64);
        if let StageIo::Cs(cs) = &mut native.io {
            cs.rsrc2 |= 1 << 15;
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
        }
        let mut tmp = std::env::temp_dir();
        tmp.push(format!("portside_bar_{}.dxil", std::process::id()));
        std::fs::write(&tmp, &shader.dxil).ok()?;
        let dxc = std::path::PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut versions: Vec<_> = std::fs::read_dir(&dxc)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path().join(r"x64\dxc.exe"))
            .filter(|p| p.exists())
            .collect();
        versions.sort();
        let exe = versions.pop()?;
        let out = std::process::Command::new(exe)
            .args(["-dumpbin", tmp.to_str()?])
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&tmp);
        let text = String::from_utf8_lossy(&out.stdout);
        Some(
            text.lines()
                .filter(|l| l.contains("call void @dx.op.barrier("))
                .map(|l| l.trim().to_string())
                .collect(),
        )
    };

    // Case 1: Pure LDS barrier, UAV store only AFTER the barrier -> mode 9 (no bit 2).
    let pure_lds = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    // Case 2: UAV store BEFORE s_barrier, UAV load AFTER s_barrier -> mode 11 (bit 2 set).
    let uav_cross = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE070_1000,
        0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
        0xBF8A_0000, // s_barrier
        0xE030_1000,
        0x8002_0201, // buffer_load_dword v2, v1, s[8:11], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    // Case 3: Loop with s_barrier BEFORE buffer_store inside the loop -> next iteration
    // reaches s_barrier, so mode MUST be 11 (bit 2 set)!
    let uav_loop = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF8A_0000, // loop: s_barrier
        0xE070_1000,
        0x8002_0001, // buffer_store_dword v0, v1, s[8:11], 0 offen
        0x8006_8106, // s_add_u32 s6, s6, 1
        0xBF0A_8406, // s_cmp_lt_u32 s6, 4
        0xBF85_FFFA, // s_cbranch_scc1 loop
    ];

    if let Some(bars) = dump_barriers(&pure_lds) {
        assert_eq!(bars.len(), 1, "{bars:?}");
        assert!(bars[0].contains("i32 9)"), "pure LDS barrier must be mode 9: {bars:?}");
    }
    if let Some(bars) = dump_barriers(&uav_cross) {
        assert_eq!(bars.len(), 1, "{bars:?}");
        assert!(bars[0].contains("i32 11)"), "cross-UAV barrier must be mode 11: {bars:?}");
    }
    if let Some(bars) = dump_barriers(&uav_loop) {
        assert_eq!(bars.len(), 1, "{bars:?}");
        assert!(bars[0].contains("i32 11)"), "loop UAV barrier must be mode 11: {bars:?}");
    }
}

/// Double-buffered `exchange_halves` (1 barrier instead of 2, safely alternating
/// across loop iterations) AND packed guarded `v_readfirstlane_b32` (1 barrier
/// instead of 4). Validated by `dxil.dll` and executed on the hardware GPU.
#[test]
fn double_buffered_exchange_and_packed_readfirstlane_halve_barriers() {
    // Wave64 program: in a 6-iteration uniform loop, mask lanes `v0 >= s0` (no branch,
    // so both `s_bcnt1_i32_b64` and `v_readfirstlane_b32` run under a guard in an
    // all-lane block!), count active lanes + read first active lane's value
    // `v0 + 100 + iter`, and accumulate both into `v4`.
    let words = [
        0xBE86_0380, // s_mov_b32 s6, 0 (iter)
        0x7E08_0280, // v_mov_b32 v4, 0 (acc)
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        // loop (word 3):
        0x4A04_0006, // v_add_nc_u32 v2, s6, v0
        0x4A04_04FF,
        0x0000_0064, // v_add_nc_u32 v2, 100, v2 (v0 + iter + 100)
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0 (lanes >= s0)
        0x87FE_7E6A, // s_and_b64 exec, vcc, exec (guarded without skip branch)
        0xBE85_107E, // s_bcnt1_i32_b64 s5, exec (1-word double-buffered exchange!)
        0x7E0E_0502, // v_readfirstlane_b32 s7, v2 (2-word packed double-buffered exchange!)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x4A08_0807, // v_add_nc_u32 v4, s7, v4
        0x4A08_0805, // v_add_nc_u32 v4, s5, v4
        0x8006_8106, // s_add_u32 s6, s6, 1
        0xBF0A_8606, // s_cmp_lt_u32 s6, 6
        0xBF85_FFF3, // s_cbranch_scc1 loop (-13 words: PC 16 -> word 3)
        0xE070_0000,
        0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
    ];
    let native = native_of(&words, true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let prep = lower::prepare(&lower::Parts {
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
    .expect("prepare");
    lower::TEST_HOST_WAVE.set(was);
    let bar_idx = super::bitcode::census::KINDS
        .iter()
        .position(|&k| k == "barrier")
        .unwrap();
    // 0 entry `wave_base` sync (1D [64,1,1] NVIDIA linear warps) + 1 double-buffered
    // `s_bcnt1` barrier + 1 packed double-buffered guarded `v_readfirstlane` barrier = 2
    // (previously 1 + 2 + 4 = 7 barriers!).
    assert_eq!(
        prep.module().census().counts[bar_idx],
        2,
        "1D [64,1,1] s_bcnt1 + guarded v_readfirstlane should use 2 total barriers (0 entry + 1 + 1)"
    );
    let lowered = prep.finish();
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    // Test lower-half active (s0=5), upper-half-only active (s0=40, s0=63), and none active (s0=64 -> lane 0).
    for (s0, first_lane) in [(0u32, 0u32), (5, 5), (31, 31), (32, 32), (40, 40), (63, 63), (64, 0)] {
        let Some(got) = dispatched(&shader, &[s0, 0, 0, 0]) else {
            return;
        };
        let active = 64u32.saturating_sub(s0);
        // sum_{iter=0..6} (first_lane + iter + 100 + active) = 6 * (first_lane + 100 + active) + 15
        let want = 6 * (first_lane + 100 + active) + 15;
        assert_eq!(got, want, "s0={s0} (first lane {first_lane}) over 6 double-buffered iterations");
    }
}

/// Allocation-idiom wave64 compute shader with an early-out: `emit` picks exact,
/// barrier-free `local waves (idiom)` on the original program BEFORE falling back
/// to `without_early_outs` (keeping the early-out and emitting 0 barriers for the
/// allocation idiom).
#[test]
fn local_waves_idiom_runs_before_stripping_early_outs() {
    let words = [
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0 (early-out: lanes >= s0 leave)
        0xBF88_0013, // s_cbranch_execz +19 (to s_endpgm at word 21)
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec (wave count)
        0xBE87_147E, // s_ff1_i32_b64 s7, exec (first lane)
        0xD765_0002,
        0x0001_007E, // v_mbcnt_lo_u32_b32 v2, exec_lo, 0
        0xD766_0002,
        0x0002_047F, // v_mbcnt_hi_u32_b32 v2, exec_hi, v2 (prefix)
        0x7D84_0007, // v_cmp_eq_u32 vcc, s7, v0 (first lane test)
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x7E06_0206, // v_mov_b32 v3, s6
        0xE0C8_4000,
        0x8002_0300, // buffer_atomic_add v3, off, s[8:11], 0 glc
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E0E_0503, // v_readfirstlane_b32 s7, v3 (broadcast reserved base)
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2 (base + prefix)
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2 (slot 1..=count, keeping dword 0 as counter)
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2
        0xE070_1000,
        0x8002_0002, // buffer_store_dword v0, v2, s[8:11], 0 offen
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    lower::TEST_HOST_WAVE.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    // Verify via dxc -dumpbin (when installed) that `local waves (idiom)` ran on
    // the original program with early-out intact: 0 barriers (except possibly 1
    // `wave_base` sync for thread IDs) and NEVER 2+ exchange barriers.
    let dxc = std::path::PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(&dxc) {
        let mut versions: Vec<_> = entries
            .filter_map(Result::ok)
            .map(|e| e.path().join(r"x64\dxc.exe"))
            .filter(|p| p.exists())
            .collect();
        versions.sort();
        if let Some(exe) = versions.pop() {
            let mut tmp = std::env::temp_dir();
            tmp.push(format!("portside_idiom_{}.dxil", std::process::id()));
            if std::fs::write(&tmp, &shader.dxil).is_ok() {
                if let Ok(out) = std::process::Command::new(exe)
                    .args(["-dumpbin", tmp.to_str().unwrap()])
                    .output()
                {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let bars = text.lines().filter(|l| l.contains("call void @dx.op.barrier(")).count();
                    assert!(
                        bars <= 1,
                        "local waves (idiom) should emit 0 idiom barriers (at most 1 entry wave_base), got {bars}"
                    );
                }
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    // Verify execution: counter (dword 0) == s0, and slots 1..=s0 contain a permutation of 0..s0.
    for count in [1u32, 17, 32, 45, 64] {
        let Some(out) = dispatched_words(&shader, &[count, 0, 0, 0], 68) else {
            return;
        };
        assert_eq!(out[0], count, "counter mismatch for count={count}");
        let mut got: Vec<u32> = out[1..=count as usize].to_vec();
        got.sort_unstable();
        let want: Vec<u32> = (0..count).collect();
        assert_eq!(got, want, "allocated slots mismatch for count={count}");
    }
}

/// Coalesced `PORTSIDE_LDS_BOUNDS` for `ds_write_b128`: fast coalesced path for
/// in-bounds writes, exact partial-straddle fallback at the end of LDS, and OOB
/// writes dropped cleanly on GPU.
#[test]
fn coalesced_lds_bounds_handles_in_bounds_straddle_and_oob_writes() {
    // 1 thread writes 4 dwords via ds_write_b128 to byte offset s0, then reads
    // the last 4 dwords of the 512-byte (128-dword) LDS (bytes 496..511) plus
    // dwords at s0 (via ds_read_b128) and stores them to UAV.
    let words = [
        // Initialize last 4 dwords of 512-byte LDS (byte offset 496) to 0xAAAA_AAAA
        0x7E02_02FF,
        0x0000_01F0, // v_mov_b32 v1, 496
        0x7E04_02FF,
        0xAAAA_AAAA, // v_mov_b32 v2, 0xAAAA_AAAA
        0x7E06_0302, // v_mov_b32 v3, v2
        0x7E08_0302, // v_mov_b32 v4, v2
        0x7E0A_0302, // v_mov_b32 v5, v2
        0xDB7C_0000,
        0x0000_0201, // ds_write_b128 v1, v[2:5]
        // Write sentinel values [0x11, 0x22, 0x33, 0x44] to dynamic byte offset s0
        0x7E0C_0200, // v_mov_b32 v6, s0
        0x7E04_0291, // v_mov_b32 v2, 17 (0x11)
        0x7E06_02A2, // v_mov_b32 v3, 34 (0x22)
        0x7E08_02B3, // v_mov_b32 v4, 51 (0x33)
        0x7E0A_02FF,
        0x0000_0044, // v_mov_b32 v5, 0x44
        0xDB7C_0000,
        0x0000_0206, // ds_write_b128 v6, v[2:5]
        // Read back the last 4 dwords of LDS (byte offset 496) via ds_read_b128
        0xDBFC_0000,
        0x0800_0001, // ds_read_b128 v[8:11], v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // Store v[8:11] to UAV dwords 0..3 (GFX10 MUBUF op 0x1E = buffer_store_dwordx4)
        0xE078_0000,
        0x8002_0800, // buffer_store_dwordx4 v[8:11], off, s[8:11], 0
    ];
    let mut native = native_of(&words, false, 1);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes (128 dwords) LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let a = 0xAAAA_AAAAu32;
    // s0=496: fully in-bounds (fast coalesced path) -> [0x11, 0x22, 0x33, 0x44]
    // s0=504: partially straddles end of 512B LDS -> [a, a, 0x11, 0x22] (last 2 dropped!)
    // s0=512: completely OOB -> [a, a, a, a]
    // s0=4096: far OOB -> [a, a, a, a]
    for (s0, want) in [
        (496u32, [0x11, 0x22, 0x33, 0x44]),
        (504, [a, a, 0x11, 0x22]),
        (512, [a, a, a, a]),
        (4096, [a, a, a, a]),
    ] {
        let Some(out) = dispatched_words(&shader, &[s0, 0, 0, 0], 4) else {
            return;
        };
        assert_eq!(&out[..4], &want[..], "ds_write_b128 at byte offset {s0}");
    }
}

/// Fix #2C: When `without_early_outs` strips a group-entry early-out
/// (`v_cmpx_gt_u32 exec, s0, (s1 + v0); s_cbranch_execz s_endpgm`) so that
/// Wave64-on-Wave32 LDS/barrier lowering can keep all lanes converged,
/// `try_group_uniform_early_out` re-materializes a 100% group-uniform early
/// `ret` (`no_wrap && group_base >= bound`) before the body and barriers.
#[test]
fn group_uniform_entry_early_out_preserved_with_lds_and_barrier() {
    let words = [
        0x4A02_0001, // 0: v_add_nc_u32 v1, s1, v0 (gid = group_base + lane)
        0x7DA8_0200, // 1: v_cmpx_gt_u32 exec, s0, v1 (early-out: lanes >= s0 leave)
        0xBF88_000A, // 2: s_cbranch_execz +10 (to S_ENDPGM at index 13)
        0x3404_0082, // 3: v_lshlrev_b32 v2, 2, v0
        0x4A06_0281, // 4: v_add_nc_u32 v3, 1, v1
        0xD834_0000, // 5: ds_write_b32 v2, v3
        0x0000_0302, // 6
        0xBF8A_0000, // 7: s_barrier
        0xD8D8_0000, // 8: ds_read_b32 v4, v2
        0x0400_0002, // 9
        0xBF8C_C07F, // 10: s_waitcnt lgkmcnt(0)
        0xE070_1000, // 11: buffer_store_dword v4, v2, s[8:11], 0 offen
        0x8002_0402, // 12
    ];
    let mut native = native_of(&words, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let stripped = ir::without_early_outs(&p).expect("without_early_outs must strip entry early-out");
    assert!(
        !stripped.early_out_offsets.is_empty(),
        "without_early_outs must record stripped early-out block offset"
    );
    let st_s = structure::structure(&stripped).expect("structure");
    let res_s = resource::track(&stripped, &native.layout, native.stage, Some(&st_s)).expect("res");
    let io_s = io::raise(&stripped, &native).expect("io");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let prep = lower::prepare(&lower::Parts {
        native: &native,
        p: &stripped,
        st: &st_s,
        io: &io_s,
        res: &res_s,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("prepare stripped");
    // Entry block (or pre-barrier block) must branch to a pure `Term::Ret` early-out block
    // before executing the shader body/barriers!
    let ret_blocks = prep.module().ret_block_count();
    assert!(
        ret_blocks >= 2,
        "expected re-materialized group-uniform early-out `ret` block alongside normal exit (got {ret_blocks} ret blocks)"
    );
    let lowered = prep.finish();
    lower::TEST_HOST_WAVE.set(was);
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        uses_resource_heap: lowered.uses_resource_heap,
        table_cbv_computed: Vec::new(),
        root_indexed_views: res_s.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    // Verify hardware execution:
    // - (s0=0, s1=0) and (s0=64, s1=64): entire group early-exits (UAV all 0s).
    // - (s0=17, s1=0), (s0=100, s1=64), (s0=64, s1=0): active lanes write gid + 1, inactive stay 0.
    for (s0, s1) in [(0u32, 0u32), (64, 64), (17, 0), (100, 64), (64, 0)] {
        let Some(out) = dispatched_words(&shader, &[s0, s1, 0, 0], 64) else {
            return;
        };
        for lane in 0..64u32 {
            let gid = s1.wrapping_add(lane);
            let want = if gid < s0 { gid + 1 } else { 0 };
            assert_eq!(
                out[lane as usize], want,
                "s0={s0} s1={s1} lane={lane} mismatch"
            );
        }
    }
}

/// Wave 7.2: Warp-aggregated uniform-address `buffer_atomic_add` (both `glc`
/// returning sequential unique slots and non-`glc` sum), `buffer_atomic_or`,
/// and `buffer_atomic_umax` execute bit-identically under divergent `EXEC`
/// masks on hardware GPU and WARP.
#[test]
fn warp_aggregated_buffer_atomics_execute_exact_under_divergence() {
    // 32 threads: active lanes have `v0 < s0` (s0 in 0..=32).
    // - dword 0: `buffer_atomic_add` glc with +1 -> returns unique slot `r` in 0..s0;
    //            active lane writes `v0 + 100` to dword `4 + r`!
    // - dword 1: `buffer_atomic_add` (non-glc) with `v0 + 1` -> total sum = s0*(s0+1)/2.
    // - dword 2: `buffer_atomic_or`  (non-glc) with `1 << v0` -> bitmask `(1u64 << s0) - 1`.
    // - dword 3: `buffer_atomic_umax`(non-glc) with `v0 * 7 + 3` -> `(s0 - 1)*7 + 3` (or 0).
    let words = [
        // Divergent lane guard: v_cmpx_gt_u32 exec_lo, s0, v0
        0x7DA8_0000u32,
        // v1 = 1; buffer_atomic_add v1, off, s[8:11], 0 glc (offset 0)
        0x7E02_0281,
        0xE0C8_4000,
        0x8002_0100,
        // store (v0 + 100) at byte offset (4 + v1) * 4
        0x4A02_0284, // v_add_nc_u32 v1, 4, v1
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x4A04_00FF,
        100,         // v_add_nc_u32 v2, 100, v0
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
        // v3 = v0 + 1; buffer_atomic_add v3, off, s[8:11], 0 offset:4 (non-glc)
        0x4A06_0081,
        0xE0C8_0004,
        0x8002_0300,
        // v4 = 1 << v0; buffer_atomic_or v4, off, s[8:11], 0 offset:8 (non-glc)
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x3408_0B00, // v_lshlrev_b32 v4, v0, v5
        0x38 << 26 | 0x3A << 18 | 8,
        0x8002_0400, // buffer_atomic_or v4, off, s[8:11], 0 offset:8
        // v6 = (v0 * 7) + 3; buffer_atomic_umax v6, off, s[8:11], 0 offset:12 (non-glc)
        0xD543_0006, // v_mad_u32_u24 v6, v0, 7, 3 (VOP3 0x143)
        256 | (135 << 9) | (131 << 18),
        0x38 << 26 | 0x38 << 18 | 12,
        0x8002_0600, // buffer_atomic_umax v6, off, s[8:11], 0 offset:12
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    for count in [0u32, 1, 7, 19, 31, 32] {
        let Some(out) = dispatched_words(&shader, &[count, 0, 0, 0], 40) else {
            return;
        };
        assert_eq!(out[0], count, "atomic_add glc counter mismatch for count={count}");
        assert_eq!(
            out[1],
            count * (count + 1) / 2,
            "atomic_add non-glc sum mismatch for count={count}"
        );
        let want_or = if count == 32 {
            u32::MAX
        } else {
            (1u32 << count).wrapping_sub(1)
        };
        assert_eq!(out[2], want_or, "atomic_or bitmask mismatch for count={count}");
        let want_max = if count == 0 { 0 } else { (count - 1) * 7 + 3 };
        assert_eq!(out[3], want_max, "atomic_umax mismatch for count={count}");
        let mut slots: Vec<u32> = out[4..4 + count as usize].to_vec();
        slots.sort_unstable();
        let want_slots: Vec<u32> = (0..count).map(|i| i + 100).collect();
        assert_eq!(slots, want_slots, "allocated slots mismatch for count={count}");
    }
}

/// Wave 7.5: `v_cmp_lg_f32` lowered via `pred::ONE` on NVIDIA wave-32 executes
/// identically to RDNA2 (including returning `0` for all NaN inputs).
#[test]
fn v_cmp_lg_f32_pred_one_executes_exact_on_nvidia_wave32() {
    let words = [
        0x7E02_0200u32, // v_mov_b32 v1, s0
        0x7E04_0201,    // v_mov_b32 v2, s1
        0xD405_0014,    // v_cmp_lg_f32_e64 s20, v1, v2
        0x0002_0501,
        0xD501_0003,    // v_cndmask_b32_e64 v3, 0, 1, s20
        0x0051_0280,
        0xE070_0000,
        0x8002_0300,    // buffer_store_dword v3, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let prev_v = lower::TEST_HOST_VENDOR.replace(Some(0x10DE));
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    lower::TEST_HOST_VENDOR.set(prev_v);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let f = f32::to_bits;
    let nan = f32::NAN.to_bits();
    for (a, b, want) in [
        (f(1.0), f(2.0), 1u32),
        (f(2.0), f(1.0), 1),
        (f(1.0), f(1.0), 0),
        (f(0.0), f(-0.0), 0),
        (nan, f(1.0), 0),
        (f(1.0), nan, 0),
        (nan, nan, 0),
    ] {
        let Some(out) = dispatched_words(&shader, &[a, b, 0, 0], 4) else {
            return;
        };
        assert_eq!(out[0], want, "v_cmp_lg_f32({a:#010x}, {b:#010x})");
    }
}

/// Wave 7.3: Compute shader lowered with `PORTSIDE_FLOAT_FAST=cs` (`fmf = 0x19`
/// on float Add/Sub/Mul, CS `FMad` for `v_mad_f32`/`v_mac_f32`/`v_mad_legacy_f32`,
/// fast `med3` and `fract`) validates with `dxil.dll` and executes accurately on GPU.
#[test]
fn float_fast_cs_validates_and_executes_on_gpu() {
    let vop3 = |op: u16, vdst: u8, s0: u16, s1: u16, s2: u16| -> [u32; 2] {
        [
            0xD400_0000 | (u32::from(op) << 16) | u32::from(vdst),
            u32::from(s0 & 0x1FF)
                | (u32::from(s1 & 0x1FF) << 9)
                | (u32::from(s2 & 0x1FF) << 18),
        ]
    };
    let (v1, v2, v3, v4, v5) = (257u16, 258, 259, 260, 261);
    let mut words = vec![
        0x7E02_0200u32, // v_mov_b32 v1, s0 (a)
        0x7E04_0201,    // v_mov_b32 v2, s1 (b)
        0x7E06_0202,    // v_mov_b32 v3, s2 (c)
        0x0608_0501,    // v_add_f32 v4, v1, v2 (a + b)
    ];
    words.extend(vop3(0x141, 5, v4, v3, v1)); // v_mad_f32 v5, (a+b), c, a
    words.extend(vop3(0x157, 4, v1, v2, v5)); // v_med3_f32 v4, a, b, v5
    words.push(0x7E0A_4104); // v_fract_f32 v5, v4
    words.extend([
        0xE070_0000,
        0x8002_0400, // store med3 at dword 0
        0xE070_0004,
        0x8002_0500, // store fract(med3) at dword 1
    ]);
    let native = native_of(&words, false, 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let prev_ff = super::FLOAT_FAST_FOR_TESTS.replace(Some(super::FloatFast::Cs));
    let prev_ie = super::LEGACY_MUL_IEEE_FOR_TESTS.replace(Some(true));
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    super::LEGACY_MUL_IEEE_FOR_TESTS.set(prev_ie);
    super::FLOAT_FAST_FOR_TESTS.set(prev_ff);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    for (a, b, c) in [(1.25f32, 3.5f32, 0.5f32), (-2.25, 4.75, 1.5), (0.5, 2.5, 2.0)] {
        let Some(out) = dispatched_words(&shader, &[a.to_bits(), b.to_bits(), c.to_bits(), 0], 4)
        else {
            return;
        };
        let mad = (a + b) * c + a;
        let mut sorted = [a, b, mad];
        sorted.sort_by(f32::total_cmp);
        let want_med = sorted[1];
        let want_frc = want_med - want_med.floor();
        let got_med = f32::from_bits(out[0]);
        let got_frc = f32::from_bits(out[1]);
        assert!(
            (got_med - want_med).abs() < 1e-5,
            "med3 mismatch for ({a},{b},{c}): got {got_med}, want {want_med}"
        );
        assert!(
            (got_frc - want_frc).abs() < 1e-5,
            "fract mismatch for ({a},{b},{c}): got {got_frc}, want {want_frc}"
        );
    }
}

/// W9-1 (`17af15c4` BatchCull pattern): Warp-aggregated `buffer_atomic_add ... idxen glc`
/// with wave-uniform scalar index (`v2 = s1`) and wave-uniform non-1 scalar addend
/// (`v1 = s2 = 4`) executes via `WaveActiveCountBits * s2` + `WavePrefixSum(1) * s2`
/// bit-identically under divergent `EXEC` masks on GPU and WARP.
#[test]
fn warp_aggregated_uniform_idxen_and_scalar_data_execute_exact_under_divergence() {
    let words = [
        // Active iff `v0 < s0`
        0x7DA8_0000u32, // v_cmpx_gt_u32 exec_lo, s0, v0
        0x7E02_0202,    // v_mov_b32 v1, s2 (uniform scalar addend = 4)
        0x7E04_0201,    // v_mov_b32 v2, s1 (uniform scalar element index = 2)
        0xE0C8_6000,
        0x8002_0102,    // buffer_atomic_add v1, v2, s[8:11], 0 idxen glc
        0x4A02_0290,    // v_add_nc_u32 v1, 16, v1 (byte offset 16 + slot)
        0x4A06_00FF,
        200,            // v_add_nc_u32 v3, 200, v0
        0xE070_1000,
        0x8002_0301,    // buffer_store_dword v3, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 32);
    native.used[0].stride = 4;
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    for count in [0u32, 1, 7, 19, 31, 32] {
        let Some(out) = dispatched_words(&shader, &[count, 2, 4, 0], 40) else {
            return;
        };
        assert_eq!(
            out[2],
            count * 4,
            "uniform idxen[2] atomic_add(4) total mismatch for count={count}"
        );
        let mut slots: Vec<u32> = out[4..4 + count as usize].to_vec();
        slots.sort_unstable();
        let want: Vec<u32> = (0..count).map(|i| i + 200).collect();
        assert_eq!(
            slots, want,
            "uniform idxen + uniform addend allocated slots mismatch for count={count}"
        );
    }
}

/// `if (v0 < s0) { [v0 * 4] = 1 }` (a region no other lane is needed for: a store of its own
/// lane's dword), then `if (v0 < s1) { region }`: a console wave64 program of 64 threads with
/// 512 bytes of LDS.
fn two_skips(region: &[u32]) -> NativeProgram {
    let mut words = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz past the store
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x7E02_0281, // v_mov_b32 v1, 1
        0xE070_1000,
        0x8002_0102, // buffer_store_dword v1, v2, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7D88_0001, // v_cmp_gt_u32 vcc, s1, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | region.len() as u32, // s_cbranch_execz past the region
    ];
    words.extend_from_slice(region);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let mut native = native(&words);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    native
}

/// Regions that need another lane than their own, or the group.
const GROUP_REGIONS: [(&str, &[u32]); 4] = [
    (
        "an LDS write and a read of the other half's",
        &[
            0x3406_0082, // v_lshlrev_b32 v3, 2, v0
            0xD834_0000,
            0x0000_0003, // ds_write_b32 v3, v0
            0x3A0A_06FF,
            0x0000_0080, // v_xor_b32 v5, 0x80, v3 (the dword of lane ^ 32)
            0xD8D8_0000,
            0x0400_0005, // ds_read_b32 v4, v5
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_1100,
            0x8002_0403, // buffer_store_dword v4, v3, s[8:11], 0 offen offset:256
        ],
    ),
    ("a group barrier", &[0xBF8A_0000 /* s_barrier */]),
    (
        "a lane read across the halves",
        &[
            0xD760_0014,
            0x0001_0100, // v_readlane_b32 s20, v0, 0
            0x7E06_0214, // v_mov_b32 v3, s20
        ],
    ),
    (
        "a lane mask read as a number",
        &[
            0xBE94_106A, // s_bcnt1_i32_b64 s20, vcc
            0x7E06_0214, // v_mov_b32 v3, s20
        ],
    ),
];

/// `PORTSIDE_WAVE_KEEP_SKIPS`: of the skips the form without skips leaves out
/// ([`ir::without_skips`]), the one around a region that needs no other lane comes back
/// ([`ir::without_skips_but`] with [`super::group_offsets`]); the one around shared memory, a
/// group barrier, a lane read across the two host waves or a mask read as a number stays out.
#[test]
fn a_skip_around_a_region_that_needs_no_other_lane_comes_back() {
    for (what, region) in GROUP_REGIONS {
        let native = two_skips(region);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let (outs, skips) = ir::execz_branches(&p);
        assert!(outs.is_empty(), "{what}");
        let [plain, group] = skips[..] else {
            panic!("{what}: two skips, not {skips:?}");
        };
        let offsets = super::group_offsets(&p, &st);
        let store = p.blocks.iter().find(|b| b.insts.iter().any(|i| i.name() == "buffer_store_dword")).expect("the store");
        assert!(!offsets.contains(&store.offset), "{what}: the store's region needs no other lane");
        for deep in [false, true] {
            let full = ir::without_skips(&p, deep).expect("without skips");
            assert!(ir::execz_branches(&full).1.is_empty(), "{what}: both skips left out");
            let kept = ir::without_skips_but(&p, deep, &offsets).expect("a skip left out");
            assert_eq!(
                ir::execz_branches(&kept).1,
                [plain],
                "{what}: only the store's skip comes back, not {group:#x}'s"
            );
        }
    }
    // with a second region that needs no other lane either, nothing is left out
    let native = two_skips(&[0x7E06_0280 /* v_mov_b32 v3, 0 */]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    assert!(ir::without_skips(&p, true).is_some());
    assert!(ir::without_skips_but(&p, true, &super::group_offsets(&p, &st)).is_none());
}

/// The form with the store's skip kept translates as the one without it does on a host of
/// 32-lane waves (the LDS write and read, in code every lane runs, keep their barrier), with
/// the store's region behind the host's own branch instead of every lane walking it under
/// guards; what both store is the console's. The program as it is does not fit waves of 32
/// (its LDS write and read are behind a lane branch).
#[test]
fn the_kept_skip_translates_to_waves_of_32_with_fewer_guards() {
    let native = two_skips(GROUP_REGIONS[0].1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    // (guard selects are tagged only for the census: the selects, of which they are the difference)
    let selects = super::census::KINDS.iter().position(|k| *k == "select").expect("kind");
    let prepared = |p: &ir::Program| {
        let st = structure::structure(p).expect("structure");
        let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(p, &native).expect("io::raise");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        lower::take_needs();
        let prep = lower::prepare(&lower::Parts {
            native: &native,
            p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("prepare");
        lower::TEST_HOST_WAVE.set(was);
        lower::take_needs();
        let guarded = prep.module().census().counts[selects];
        let wave = prep.wave_size();
        let l = prep.finish();
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            uses_resource_heap: l.uses_resource_heap,
            table_cbv_computed: Vec::new(),
            root_indexed_views: res.root_indexed_views,
        };
        (wave, guarded, shader)
    };
    assert_eq!(prepared(&p).0, Some(64), "as it is, the program needs waves of 64");
    let full = ir::without_skips(&p, false).expect("without skips");
    let kept = ir::without_skips_but(&p, false, &super::group_offsets(&p, &st)).expect("kept");
    let (full_wave, full_guards, full_shader) = prepared(&full);
    let (kept_wave, kept_guards, kept_shader) = prepared(&kept);
    assert_eq!((full_wave, kept_wave), (Some(32), Some(32)));
    assert!(kept_guards < full_guards, "kept: {kept_guards} selects, without skips: {full_guards}");
    for shader in [&full_shader, &kept_shader] {
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
        }
    }
    // (dwords 0-63: the store's; 64-127: what each lane read of lane ^ 32's LDS write)
    for below in [0u32, 1, 31, 32, 33, 64] {
        for shader in [&full_shader, &kept_shader] {
            let Some(out) = dispatched_words(shader, &[below, 64, 0, 0], 128) else {
                return;
            };
            for lane in 0..64u32 {
                assert_eq!(out[lane as usize], u32::from(lane < below), "{below} lanes below: lane {lane}");
                assert_eq!(out[64 + lane as usize], lane ^ 32, "{below} lanes below: lane {lane}'s read");
            }
        }
    }
}

/// Wave-wide branches on the form with the half-wave regions' skips kept: a kept skip the
/// lowering would want taken wave-wide stops the widening (the form without that skip has no
/// branch, and no barrier, there).
#[test]
fn a_kept_skip_is_never_taken_wave_wide() {
    let native = program(0xBF88_0000);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the branch");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let free = super::widen(&c, &native, &p, false, false, false, &HashSet::new());
    let kept = super::widen(&c, &native, &p, false, false, false, &HashSet::from([p.blocks[branch].offset]));
    lower::TEST_HOST_WAVE.set(was);
    assert!(matches!(&free, Ok(e) if e.wave() == Some(32)), "{:?}", free.err());
    assert!(
        matches!(&kept, Err(ShaderError::Unsupported { what, .. }) if *what == "a kept skip taken wave-wide"),
        "{:?}",
        kept.map(|e| e.wave())
    );
}

/// The wave scan of the ray-tracing structure builder's `Box16Rehydration`
/// (`XboxBvhBuilder`, caa78b8ca62bc3d6, its bytes 0x7c-0x15c; its load of v12 left out):
/// over the lanes that run (t < s0), the total of the counts in v12's top byte (s41), the
/// lanes that run (s40) and each lane's exclusive prefix of the counts (v2), through
/// `dpp8`, `row_mirror`, `row_shr`, `v_permlanex16_b32` and `v_readlane_b32` across the two
/// host waves, translated as the title's programs are ([`super::emit`]). On the card most
/// structures the builder unpacked came out empty or broken (3 Dec 2026); this is where its
/// node offsets come from.
#[test]
fn the_structure_builders_wave_scan_is_the_consoles() {
    let mut words = vec![
        0x161A_0087, // v_mul_u32_u24 v13, 7, v0
        0x4A1A_1A83, // v_add_nc_u32 v13, 3, v13
        0x361A_1A8F, // v_and_b32 v13, 15, v13: count (7t + 3) & 15
        0x3418_1A98, // v_lshlrev_b32 v12, 24, v13
        0x3818_1900, // v_or_b32 v12, v0, v12: a mask below it
        0x341C_0082, // v_lshlrev_b32 v14, 2, v0
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
    ];
    words.extend_from_slice(&[
        0xBEA8_107E, // s_bcnt1_i32_b64 s40, exec
        0x3610_18FF, 0x00FF_FFFF, // v_and_b32 v8, lit(0x00ffffff), v12
        0x2C14_1898, // v_lshrrev_b32 v10, 24, v12
        0xBE80_25C1, // s_or_saveexec_b64 s[0:1], -1
        0xD501_0001, 0x0002_1480, // v_cndmask_b32 v1, 0, v10, s[0:1]
        0x4A02_02E9, 0xDE54_C101, // v_add_nc_u32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x4A02_02E9, 0x9360_1201, // v_add_nc_u32 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x4A02_02E9, 0x0009_2401, // v_add_nc_u32 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x4A02_02FA, 0xFF09_4001, // v_add_nc_u32 v1, v1, v1 row_mirror bound_ctrl:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_0002, 0x0001_4101, // v_readlane_b32 s2, v1, 32
        0x4A02_0202, // v_add_nc_u32 v1, s2, v1
        0xD760_0029, 0x0001_0101, // v_readlane_b32 s41, v1, 0
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xD764_0009, 0x0001_0108, // v_bcnt_u32_b32 v9, v8, 0
        0xBE80_25C1, // s_or_saveexec_b64 s[0:1], -1
        0xD501_0001, 0x0002_1480, // v_cndmask_b32 v1, 0, v10, s[0:1]
        0x7E04_0301, // v_mov_b32 v2, v1
        0x4A04_04FA, 0xFF09_1102, // v_add_nc_u32 v2, v2, v2 row_shr:1 bound_ctrl:1
        0x4A04_04FA, 0xFF01_1202, // v_add_nc_u32 v2, v2, v2 row_shr:2
        0x4A04_04FA, 0xFF01_1402, // v_add_nc_u32 v2, v2, v2 row_shr:4
        0x4A04_04FA, 0xFF01_1802, // v_add_nc_u32 v2, v2, v2 row_shr:8
        0xBEFE_03FF, 0xFFFF_0000, // s_mov_b32 exec_lo, lit(0xffff0000)
        0xBEFF_03FF, 0xFFFF_0000, // s_mov_b32 exec_hi, lit(0xffff0000)
        0xD778_4803, 0x0305_8302, // v_permlanex16_b32 v3, v2, -1, -1 fi:1
        0x4A04_0503, // v_add_nc_u32 v2, v3, v2
        0xD760_0002, 0x0001_3F02, // v_readlane_b32 s2, v2, 31
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xBEFF_03C1, // s_mov_b32 exec_hi, -1
        0x4A04_0402, // v_add_nc_u32 v2, s2, v2
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0xBEFF_03C1, // s_mov_b32 exec_hi, -1
        0x4C04_0302, // v_sub_nc_u32 v2, v2, v1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
    ]);
    words.extend_from_slice(&[
        0xE070_1000, 0x8002_020E, // buffer_store_dword v2, v14, s[8:11], 0 offen
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E06_0229, // v_mov_b32 v3, s41
        0x7E1E_02FF, 0x0000_0100, // v_mov_b32 v15, 256
        0xE070_1000, 0x8002_030F, // buffer_store_dword v3, v15, s[8:11], 0 offen
        0x7E06_0228, // v_mov_b32 v3, s40
        0x7E1E_02FF, 0x0000_0104, // v_mov_b32 v15, 260
        0xE070_1000, 0x8002_030F, // buffer_store_dword v3, v15, s[8:11], 0 offen
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    lower::TEST_HOST_WAVE.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let count = |t: u32| (7 * t + 3) & 15;
    for n in [64u32, 1, 5, 31, 32, 33, 47, 63, 0] {
        let Some(out) = dispatched_words(&shader, &[n, 0, 0, 0], 66) else {
            return;
        };
        let mut prefix = 0;
        let mut wrong = Vec::new();
        for t in 0..n {
            if out[t as usize] != prefix {
                wrong.push((t, out[t as usize], prefix));
            }
            prefix += count(t);
        }
        assert!(wrong.is_empty(), "{n} lanes: prefixes (lane, got, want) {wrong:?}");
        assert_eq!(out[64], prefix, "{n} lanes: total");
        assert_eq!(out[65], n, "{n} lanes: lanes counted");
    }
}

/// The structure builder's box chunks dispatched counted in threads: a console wave starts
/// with only its lanes below the count ([`structure::with_entry_lanes`]), which `s_bcnt1 exec`
/// counts and `s_or_saveexec_b64 -1` turns the others on beside (the wave scan of
/// [`the_structure_builders_wave_scan_is_the_consoles`]). Two thread groups, each storing its
/// prefixes, total and count at 66 dwords of its own. Before 3 Dec 2026 every lane ran: the
/// last chunk, of one lane, counted 64.
#[test]
fn a_console_wave_counted_in_threads_starts_with_its_lanes_below_the_count() {
    let mut words = vec![
        0x161A_0087, // v_mul_u32_u24 v13, 7, v0
        0x4A1A_1A83, // v_add_nc_u32 v13, 3, v13
        0x361A_1A8F, // v_and_b32 v13, 15, v13: count (7t + 3) & 15
        0x3418_1A98, // v_lshlrev_b32 v12, 24, v13
        0x3818_1900, // v_or_b32 v12, v0, v12: a mask below it
        0x341C_0082, // v_lshlrev_b32 v14, 2, v0
        0x7E20_0206, // v_mov_b32 v16, s6: the thread group
        0x1620_20FF, 0x0000_0108, // v_mul_u32_u24 v16, 264, v16
        0x4A1C_210E, // v_add_nc_u32 v14, v14, v16
        0xBEA8_107E, // s_bcnt1_i32_b64 s40, exec
        0x3610_18FF, 0x00FF_FFFF, // v_and_b32 v8, lit(0x00ffffff), v12
        0x2C14_1898, // v_lshrrev_b32 v10, 24, v12
        0xBE80_25C1, // s_or_saveexec_b64 s[0:1], -1
        0xD501_0001, 0x0002_1480, // v_cndmask_b32 v1, 0, v10, s[0:1]
        0x4A02_02E9, 0xDE54_C101, // v_add_nc_u32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x4A02_02E9, 0x9360_1201, // v_add_nc_u32 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x4A02_02E9, 0x0009_2401, // v_add_nc_u32 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x4A02_02FA, 0xFF09_4001, // v_add_nc_u32 v1, v1, v1 row_mirror bound_ctrl:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_0002, 0x0001_4101, // v_readlane_b32 s2, v1, 32
        0x4A02_0202, // v_add_nc_u32 v1, s2, v1
        0xD760_0029, 0x0001_0101, // v_readlane_b32 s41, v1, 0
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xD764_0009, 0x0001_0108, // v_bcnt_u32_b32 v9, v8, 0
        0xBE80_25C1, // s_or_saveexec_b64 s[0:1], -1
        0xD501_0001, 0x0002_1480, // v_cndmask_b32 v1, 0, v10, s[0:1]
        0x7E04_0301, // v_mov_b32 v2, v1
        0x4A04_04FA, 0xFF09_1102, // v_add_nc_u32 v2, v2, v2 row_shr:1 bound_ctrl:1
        0x4A04_04FA, 0xFF01_1202, // v_add_nc_u32 v2, v2, v2 row_shr:2
        0x4A04_04FA, 0xFF01_1402, // v_add_nc_u32 v2, v2, v2 row_shr:4
        0x4A04_04FA, 0xFF01_1802, // v_add_nc_u32 v2, v2, v2 row_shr:8
        0xBEFE_03FF, 0xFFFF_0000, // s_mov_b32 exec_lo, lit(0xffff0000)
        0xBEFF_03FF, 0xFFFF_0000, // s_mov_b32 exec_hi, lit(0xffff0000)
        0xD778_4803, 0x0305_8302, // v_permlanex16_b32 v3, v2, -1, -1 fi:1
        0x4A04_0503, // v_add_nc_u32 v2, v3, v2
        0xD760_0002, 0x0001_3F02, // v_readlane_b32 s2, v2, 31
        0xBEFE_0380, // s_mov_b32 exec_lo, 0
        0xBEFF_03C1, // s_mov_b32 exec_hi, -1
        0x4A04_0402, // v_add_nc_u32 v2, s2, v2
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0xBEFF_03C1, // s_mov_b32 exec_hi, -1
        0x4C04_0302, // v_sub_nc_u32 v2, v2, v1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
    ];
    words.extend_from_slice(&[
        0xE070_1000, 0x8002_020E, // buffer_store_dword v2, v14, s[8:11], 0 offen
        0x7E06_0229, // v_mov_b32 v3, s41
        0x7E1E_02FF, 0x0000_0100, // v_mov_b32 v15, 256
        0x4A1E_210F, // v_add_nc_u32 v15, v15, v16
        0xE070_1000, 0x8002_030F, // buffer_store_dword v3, v15, s[8:11], 0 offen
        0x7E06_0228, // v_mov_b32 v3, s40
        0x7E1E_02FF, 0x0000_0104, // v_mov_b32 v15, 260
        0x4A1E_210F, // v_add_nc_u32 v15, v15, v16
        0xE070_1000, 0x8002_030F, // buffer_store_dword v3, v15, s[8:11], 0 offen
    ]);
    let mut native = native(&words);
    // s0..s5 (s5 set in the prologue), the thread group's x in s6
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 6 << 1 | 1 << 7,
        threads: [64, 1, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::with_entry_lanes(true, || structure::structure(&p)).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    lower::TEST_HOST_WAVE.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    }
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("the count of threads asked for");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    let count = |t: u32| (7 * t + 3) & 15;
    for n in [65u32, 66, 70, 95, 96, 97, 127, 128, 0] {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        constants[limit.index as usize] = n;
        let out = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(132)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let out = &out[0];
        for g in 0..2u32 {
            let alive = if n == 0 { 64 } else { n.saturating_sub(64 * g).min(64) };
            let at = (66 * g) as usize;
            let mut prefix = 0;
            let mut wrong = Vec::new();
            for t in 0..64 {
                let want = if t < alive { prefix } else { 0 };
                if out[at + t as usize] != want {
                    wrong.push((t, out[at + t as usize], want));
                }
                if t < alive {
                    prefix += count(t);
                }
            }
            assert!(wrong.is_empty(), "count {n}, group {g}: (lane, got, want) {wrong:?}");
            assert_eq!(out[at + 64], prefix, "count {n}, group {g}: total");
            assert_eq!(out[at + 65], alive, "count {n}, group {g}: lanes counted");
        }
    }
}

/// (By hand: `PORTSIDE_DXIL_OF=<container file>` translates it, the DXIL written beside it as
/// `<file>.dxil`.)
#[test]
#[ignore]
fn dxil_of_a_container() {
    let Some(path) = std::env::var_os("PORTSIDE_DXIL_OF") else { return };
    let bytes = std::fs::read(&path).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::translate(&bytes).expect("translate");
    lower::TEST_HOST_WAVE.set(was);
    let mut out = std::path::PathBuf::from(&path).into_os_string();
    out.push(".dxil");
    std::fs::write(&out, &shader.dxil).expect("write");
    eprintln!("{} bytes of DXIL", shader.dxil.len());
}
