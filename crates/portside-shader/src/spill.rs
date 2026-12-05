//! The spilled user-data table of a compute program.
//!
//! A compute program has as many user SGPRs as `COMPUTE_PGM_RSRC2` says. A
//! root signature that needs more dwords than that keeps none of its
//! parameters in registers: user-data dwords 0 and 1 then hold the 40-bit
//! address of a table in memory (`s0`, and `s1 & 0xff` as bits 32-39), and
//! the parameter the layout declares at user-data index N (16 or above) is
//! at byte `4 * (N - 16)` of that table. The code reads it with
//! `s_load_dword*` through that pointer. (Every compute program of the
//! console's ray-tracing structure builder, `XboxBvhBuilder.dll`, is of this
//! kind; measured there: 118 of 118 such loads land on a declared parameter.)
//!
//! [`user_data`] rewrites those loads away: each dword they read becomes the
//! entry value of the SGPR its user-data index names, as if the parameter
//! had arrived in a register. Resource tracking and lowering then treat a
//! spilled parameter like any other (the host binds user data by root slot
//! and dword, not by register).

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Encoding, Fields, Instruction, NULL, Operand};
use crate::ir::{self, EXEC, Inst, M0, PARKED, Program, Reg, VCC, Value};
use crate::native::{HwStage, NativeProgram, StageIo};

/// The user-data index of the table's first dword.
const FIRST: u32 = 16;

/// [`ir::build`] of `native`'s code as the hardware runs it, with AMD
/// SGPR-to-VGPR lane spills ([`unspill_vgpr_lanes`]) and loads of a spilled
/// user-data table ([`user_data`]) rewritten.
pub fn build(native: &NativeProgram) -> Result<Program, ShaderError> {
    let mut p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    unspill_vgpr_lanes(&mut p, Some(native));
    user_data(&mut p, native);
    Ok(p)
}

/// Whether `native` is a compute program that keeps its root parameters in
/// a spilled user-data table (see the module): the entries no register
/// holds, as (first user-data index, dwords), if the table starts at index
/// 16 and the program has the two registers of its address.
fn spilled(native: &NativeProgram) -> Option<Vec<(u32, u32)>> {
    let StageIo::Cs(cs) = &native.io else {
        return None;
    };
    if native.stage != HwStage::Cs {
        return None;
    }
    let registers = u32::from(cs.user_sgprs());
    let spilled: Vec<(u32, u32)> = native
        .layout
        .iter()
        .filter(|e| e.sgprs > 0 && u32::from(e.user_data) >= registers)
        .map(|e| (u32::from(e.user_data), e.sgprs))
        .collect();
    // Only the one arrangement seen: the table starts at index 16.
    (spilled.iter().map(|e| e.0).min() == Some(FIRST) && registers >= 2).then_some(spilled)
}

/// Whether `native` reads its root parameters from a spilled user-data
/// table. (In the title exactly the compute programs of the
/// console's ray-tracing structure builder do.)
pub fn is_spilled(native: &NativeProgram) -> bool {
    spilled(native).is_some()
}

/// Rewrites the loads of `native`'s spilled user-data table in `p`; returns
/// how many loads it replaced. Nothing changes unless the program is a
/// compute program whose layout has entries past its user SGPRs, the first
/// at index 16. A load is left alone (and resource tracking then refuses it
/// as before) when its offset is not a constant on a dword, or when a dword
/// it reads and the program uses is in no layout entry.
pub fn user_data(p: &mut Program, native: &NativeProgram) -> usize {
    let Some(spilled) = spilled(native) else {
        return 0;
    };
    let entry = |reg: Reg, p: &Program| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
    let (Some(low), Some(high)) = (entry(Reg::S(0), p), entry(Reg::S(1), p)) else {
        return 0;
    };

    // The pointer's halves: `s0` and its copies, `s1 & 0xff` and its copies.
    let mut lows = vec![low];
    let mut highs: Vec<Value> = Vec::new();
    let mut raw_highs = vec![high];
    // Instructions that only form the pointer: dropped when nothing reads
    // them any more.
    let mut forming: Vec<(usize, usize)> = Vec::new();
    loop {
        let mut changed = false;
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let Fields::Sop { dst, src, .. } = &inst.fields else {
                    continue;
                };
                let Some(Operand::Scalar { code: d, .. }) = *dst else {
                    continue;
                };
                let Some(out) = inst.write(Reg::S(d)) else {
                    continue;
                };
                let read = |op: &Operand| match *op {
                    Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                let found = match (inst.name(), &src[..]) {
                    ("s_mov_b32", [s]) => match read(s) {
                        Some(v) if lows.contains(&v) => Some(&mut lows),
                        Some(v) if highs.contains(&v) => Some(&mut highs),
                        Some(v) if raw_highs.contains(&v) => Some(&mut raw_highs),
                        _ => None,
                    },
                    ("s_and_b32", [x, y]) => {
                        let masked = |a: &Operand, m: &Operand| {
                            matches!(*m, Operand::Literal(0xff))
                                && read(a).is_some_and(|v| raw_highs.contains(&v))
                        };
                        (masked(x, y) || masked(y, x)).then_some(&mut highs)
                    }
                    _ => None,
                };
                if let Some(set) = found
                    && !set.contains(&out)
                {
                    set.push(out);
                    forming.push((b, i));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    if highs.is_empty() {
        return 0;
    }

    // Values some instruction or phi reads.
    let mut read_somewhere = std::collections::HashSet::new();
    for block in &p.blocks {
        read_somewhere.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
        read_somewhere.extend(block.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)));
    }
    let mut next = p
        .inputs
        .iter()
        .map(|i| i.1)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .map(|phi| phi.value)
                .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1)))
        }))
        .map(|v| v.0 + 1)
        .max()
        .unwrap_or(0);

    // Each load through the pointer: its dwords become entry values.
    let mut replaced: std::collections::HashMap<Value, Value> = Default::default();
    let mut gone: Vec<(usize, usize)> = Vec::new();
    let mut inputs = p.inputs.clone();
    for (b, block) in p.blocks.iter().enumerate() {
        'insts: for (i, inst) in block.insts.iter().enumerate() {
            let Fields::Smem {
                data: Some(Operand::Scalar { code: first, .. }),
                base: Operand::Scalar { code: base, .. },
                offset,
                soffset,
                ..
            } = inst.fields
            else {
                continue;
            };
            if !inst.name().starts_with("s_load_dword")
                || !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128))
                || offset < 0
                || offset % 4 != 0
                || !inst.read(Reg::S(base)).is_some_and(|v| lows.contains(&v))
                || !inst.read(Reg::S(base + 1)).is_some_and(|v| highs.contains(&v))
            {
                continue;
            }
            let mut dwords = Vec::new();
            for &(reg, v) in &inst.writes {
                let Reg::S(code) = reg else {
                    continue 'insts;
                };
                let Some(k) = code.checked_sub(first) else {
                    continue 'insts;
                };
                let index = FIRST + offset as u32 / 4 + u32::from(k);
                let declared = spilled.iter().any(|&(at, n)| index >= at && index < at + n);
                if !declared {
                    if read_somewhere.contains(&v) {
                        continue 'insts;
                    }
                    continue;
                }
                // SGPR codes end at 105; no root signature reaches there.
                let Ok(code) = u8::try_from(index) else {
                    continue 'insts;
                };
                if code > 105 {
                    continue 'insts;
                }
                dwords.push((Reg::S(code), v));
            }
            for (reg, v) in dwords {
                let value = match inputs.iter().find(|e| e.0 == reg) {
                    Some(e) => e.1,
                    None => {
                        let value = Value(next);
                        next += 1;
                        inputs.push((reg, value));
                        value
                    }
                };
                replaced.insert(v, value);
            }
            gone.push((b, i));
        }
    }
    if gone.is_empty() {
        return 0;
    }
    p.inputs = inputs;
    let renamed = |v: &mut Value| {
        if let Some(&to) = replaced.get(v) {
            *v = to;
        }
    };
    for block in &mut p.blocks {
        for phi in &mut block.phis {
            phi.args.iter_mut().for_each(renamed);
        }
        for inst in &mut block.insts {
            inst.reads.iter_mut().for_each(|r| renamed(&mut r.1));
        }
    }
    // The loads go, then what only formed the pointer (last first, so a
    // copy goes before what it copied).
    let mut drop = gone.clone();
    loop {
        let read_somewhere = {
            let mut used = std::collections::HashSet::new();
            for (b, block) in p.blocks.iter().enumerate() {
                used.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
                for (i, inst) in block.insts.iter().enumerate() {
                    if !drop.contains(&(b, i)) {
                        used.extend(inst.reads.iter().map(|r| r.1));
                    }
                }
            }
            used
        };
        let before = drop.len();
        for &site in &forming {
            let inst = &p.blocks[site.0].insts[site.1];
            if !drop.contains(&site) && inst.writes.iter().all(|w| !read_somewhere.contains(&w.1)) {
                drop.push(site);
            }
        }
        if drop.len() == before {
            break;
        }
    }
    for (b, block) in p.blocks.iter_mut().enumerate() {
        let mut i = 0;
        block.insts.retain(|_| {
            i += 1;
            !drop.contains(&(b, i - 1))
        });
    }
    // The pointer's registers are no inputs once nothing reads them.
    let mut read = std::collections::HashSet::new();
    for block in &p.blocks {
        read.extend(block.phis.iter().flat_map(|phi| phi.args.iter().copied()));
        read.extend(block.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)));
    }
    p.inputs
        .retain(|&(reg, v)| !matches!(reg, Reg::S(0 | 1)) || read.contains(&v));
    gone.len()
}

/// SSA-level AMD SGPR-to-VGPR spill elimination (`v_writelane_b32` /
/// `v_readlane_b32` -> `s_mov_b32` / `s_mov_b64` through virtual scalar codes
/// from [`PARKED`] up).
///
/// [`ir::build`]'s pre-SSA `unspill` handles VGPRs used exclusively for
/// constant-lane parking of `s0..s104` (or single-block tail reuse). Real RDNA2
/// shaders (such as `CS_Slod_BatchCull` and `CS_GenerateShadowMasks_HairOnly`)
/// still retain `v_writelane_b32` / `v_readlane_b32` spills when:
/// - a spill uses `s105`, `vcc_lo`/`vcc_hi`, `m0`, `null`, `exec`, an inline
///   constant, a 32-bit literal, or a literal lane index; or
/// - the spill VGPR was used as an ordinary VGPR earlier or reused after the
///   spill lifetime across multiple basic blocks.
///
/// This pass builds per-`(VGPR, lane)` SSA def-use webs and rewrites every
/// provably sound web (where every `v_readlane_b32` is fed exclusively by
/// `v_writelane_b32` of that lane — or uninitialized entry on a non-input VGPR
/// — and no ordinary VGPR read or dynamic-lane read can observe the written
/// lane) to `s_mov_b32` (or `s_mov_b64` for Wave64 consecutive pairs), then
/// rebuilds canonical SSA via [`ir::thread_edges`].
///
/// Returns the number of `v_writelane_b32` and `v_readlane_b32` instructions
/// eliminated.
pub fn unspill_vgpr_lanes(p: &mut Program, native: Option<&NativeProgram>) -> usize {
    if !p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_writelane_b32")
    {
        return 0;
    }

    let order = ir::reverse_postorder(&p.blocks);
    let mut reachable = vec![false; p.blocks.len()];
    for &b in &order {
        reachable[b] = true;
    }

    let hw_input = hw_input_vgprs(native);
    let wave_lanes = if p.wave64 { 64u32 } else { 32u32 };

    let max_val = p
        .inputs
        .iter()
        .map(|i| i.1.0 + 1)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .map(|phi| phi.value.0 + 1)
                .chain(b.insts.iter().flat_map(|inst| {
                    inst.writes
                        .iter()
                        .chain(&inst.reads)
                        .map(|r| r.1.0 + 1)
                }))
        }))
        .max()
        .unwrap_or(0) as usize;

    let mut def_inst: Vec<Option<(usize, usize)>> = vec![None; max_val];
    let mut def_phi: Vec<Option<(usize, usize)>> = vec![None; max_val];
    let mut input_reg: Vec<Option<Reg>> = vec![None; max_val];
    let mut uses_inst: Vec<Vec<(usize, usize, Reg)>> = vec![Vec::new(); max_val];
    let mut uses_phi: Vec<Vec<(usize, usize)>> = vec![Vec::new(); max_val];
    let mut used_scalar = [false; 256];

    for &(reg, v) in &p.inputs {
        input_reg[v.0 as usize] = Some(reg);
        if let Reg::S(c) = reg {
            used_scalar[usize::from(c)] = true;
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        for (pi, phi) in block.phis.iter().enumerate() {
            def_phi[phi.value.0 as usize] = Some((b, pi));
            if let Reg::S(c) = phi.reg {
                used_scalar[usize::from(c)] = true;
            }
            if reachable[b] {
                for &arg in &phi.args {
                    uses_phi[arg.0 as usize].push((b, pi));
                }
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(reg, v) in &inst.writes {
                def_inst[v.0 as usize] = Some((b, i));
                if let Reg::S(c) = reg {
                    used_scalar[usize::from(c)] = true;
                }
            }
            for &(reg, v) in &inst.reads {
                if reachable[b] {
                    uses_inst[v.0 as usize].push((b, i, reg));
                }
                if let Reg::S(c) = reg {
                    used_scalar[usize::from(c)] = true;
                }
            }
            mark_scalar_field_codes(&inst.fields, &mut used_scalar);
        }
    }

    let entry_exec = {
        let lo = p.inputs.iter().find(|i| i.0 == Reg::S(EXEC)).map(|i| i.1);
        let hi = if p.wave64 {
            p.inputs
                .iter()
                .find(|i| i.0 == Reg::S(EXEC + 1))
                .map(|i| i.1)
        } else {
            None
        };
        lo.and_then(|l| if p.wave64 { hi.map(|h| (l, Some(h))) } else { Some((l, None)) })
    };

    #[derive(Clone, Copy)]
    struct LaneWrite {
        b: usize,
        i: usize,
        reg: u8,
        lane: u32,
        src: Operand,
        old_val: Option<Value>,
        def_val: Value,
    }

    #[derive(Clone, Copy)]
    struct LaneRead {
        b: usize,
        i: usize,
        reg: u8,
        lane: u32,
        dst: u8,
        in_val: Value,
    }

    let lane_of = |op: Operand| -> Option<u32> {
        let k = match op {
            Operand::Const(c @ 128..=191) => u32::from(c) - 128,
            Operand::Literal(k) => k,
            _ => return None,
        };
        (k < wave_lanes).then_some(k)
    };
    let plain_valu = |v: &crate::gfx10::Valu| {
        v.abs == 0
            && v.neg == 0
            && v.opsel == 0
            && !v.clamp
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
    };
    let valid_scalar_src = |op: Operand| match op {
        Operand::Scalar { dwords: 1, .. } | Operand::Literal(_) => true,
        Operand::Const(253) => true,
        Operand::Const(c) => crate::resource::inline(c).is_some(),
        _ => false,
    };

    let mut writes: Vec<LaneWrite> = Vec::new();
    let mut reads: Vec<LaneRead> = Vec::new();
    let mut write_at: HashMap<(usize, usize), usize> = HashMap::new();
    let mut read_at: HashMap<(usize, usize), usize> = HashMap::new();
    let mut has_ordinary_write = [false; 256];

    for &b in &order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let mut matched_write = None;
            if let Fields::Valu(v) = &inst.fields
                && plain_valu(v)
            {
                match (inst.name(), v.dst, v.src.as_slice()) {
                    (
                        "v_writelane_b32",
                        Some(Operand::Vector { reg, dwords: 1 }),
                        &[src0, lane_op],
                    ) if valid_scalar_src(src0) => {
                        if let Some(lane) = lane_of(lane_op)
                            && let Some(def_val) = inst.write(Reg::V(reg))
                        {
                            let idx = writes.len();
                            writes.push(LaneWrite {
                                b,
                                i,
                                reg,
                                lane,
                                src: src0,
                                old_val: inst.read(Reg::V(reg)),
                                def_val,
                            });
                            write_at.insert((b, i), idx);
                            matched_write = Some(reg);
                        }
                    }
                    (
                        "v_readlane_b32",
                        Some(Operand::Scalar {
                            code: dst,
                            dwords: 1,
                        }),
                        &[Operand::Vector { reg, dwords: 1 }, lane_op],
                    ) => {
                        if let Some(lane) = lane_of(lane_op)
                            && let Some(in_val) = inst.read(Reg::V(reg))
                        {
                            let idx = reads.len();
                            reads.push(LaneRead {
                                b,
                                i,
                                reg,
                                lane,
                                dst,
                                in_val,
                            });
                            read_at.insert((b, i), idx);
                        }
                    }
                    _ => {}
                }
            }
            for &(reg, _) in &inst.writes {
                if let Reg::V(r) = reg
                    && matched_write != Some(r)
                {
                    has_ordinary_write[usize::from(r)] = true;
                }
            }
        }
    }
    if writes.is_empty() {
        return 0;
    }

    let exec_of = |inst: &Inst| -> Option<(Value, Option<Value>)> {
        let lo = inst.read(Reg::S(EXEC))?;
        if p.wave64 {
            Some((lo, Some(inst.read(Reg::S(EXEC + 1))?)))
        } else {
            Some((lo, None))
        }
    };

    let exec_subset_of = |sub: (Value, Option<Value>), sup: (Value, Option<Value>)| -> bool {
        fn check(
            p: &Program,
            def_inst: &[Option<(usize, usize)>],
            entry_exec: Option<(Value, Option<Value>)>,
            sub: (Value, Option<Value>),
            sup: (Value, Option<Value>),
            depth: u8,
        ) -> bool {
            if Some(sup) == entry_exec || sub == sup {
                return true;
            }
            if depth == 0 {
                return false;
            }
            let Some((db, di)) = def_inst[sub.0.0 as usize] else {
                return false;
            };
            if let Some(hi) = sub.1
                && def_inst[hi.0 as usize] != Some((db, di))
            {
                return false;
            }
            let inst = &p.blocks[db].insts[di];
            let Fields::Sop { src, .. } = &inst.fields else {
                return false;
            };
            let suffix = if p.wave64 { "_b64" } else { "_b32" };
            let Some(stem) = inst.name().strip_suffix(suffix) else {
                return false;
            };
            let pair_of = |code: u8| -> Option<(Value, Option<Value>)> {
                let lo = inst.read(Reg::S(code))?;
                if p.wave64 {
                    Some((lo, Some(inst.read(Reg::S(code + 1))?)))
                } else {
                    Some((lo, None))
                }
            };
            let op_pair = |k: usize| -> Option<(Value, Option<Value>)> {
                match src.get(k) {
                    Some(&Operand::Scalar { code, .. }) if code != NULL => pair_of(code),
                    _ => None,
                }
            };
            match stem {
                "s_mov" => op_pair(0).is_some_and(|a| check(p, def_inst, entry_exec, a, sup, depth - 1)),
                "s_and_saveexec" | "s_and_wrexec" => {
                    // EXEC = src0 & old_exec (dst holds old_exec for saveexec).
                    let wrote_exec = inst.write(Reg::S(EXEC)) == Some(sub.0)
                        && (!p.wave64 || inst.write(Reg::S(EXEC + 1)) == sub.1);
                    if !wrote_exec {
                        // `dst` of `s_and_saveexec` is `old_exec` unchanged.
                        return pair_of(EXEC)
                            .is_some_and(|e| check(p, def_inst, entry_exec, e, sup, depth - 1));
                    }
                    pair_of(EXEC).is_some_and(|e| check(p, def_inst, entry_exec, e, sup, depth - 1))
                        || op_pair(0).is_some_and(|a| check(p, def_inst, entry_exec, a, sup, depth - 1))
                }
                "s_and" => {
                    op_pair(0).is_some_and(|a| check(p, def_inst, entry_exec, a, sup, depth - 1))
                        || op_pair(1).is_some_and(|b| check(p, def_inst, entry_exec, b, sup, depth - 1))
                }
                "s_andn2" => {
                    op_pair(0).is_some_and(|a| check(p, def_inst, entry_exec, a, sup, depth - 1))
                }
                "s_or" | "s_xor" => {
                    op_pair(0).is_some_and(|a| check(p, def_inst, entry_exec, a, sup, depth - 1))
                        && op_pair(1)
                            .is_some_and(|b| check(p, def_inst, entry_exec, b, sup, depth - 1))
                }
                "s_or_saveexec" | "s_or_wrexec" | "s_xor_saveexec" | "s_xor_wrexec" => {
                    let wrote_exec = inst.write(Reg::S(EXEC)) == Some(sub.0)
                        && (!p.wave64 || inst.write(Reg::S(EXEC + 1)) == sub.1);
                    if !wrote_exec {
                        return pair_of(EXEC)
                            .is_some_and(|e| check(p, def_inst, entry_exec, e, sup, depth - 1));
                    }
                    pair_of(EXEC).is_some_and(|e| check(p, def_inst, entry_exec, e, sup, depth - 1))
                        && op_pair(0)
                            .is_some_and(|a| check(p, def_inst, entry_exec, a, sup, depth - 1))
                }
                _ => false,
            }
        }
        check(p, &def_inst, entry_exec, sub, sup, 8)
    };

    let overwrite_kills_old = |wb: usize, wi: usize, reg: u8| -> bool {
        let winst = &p.blocks[wb].insts[wi];
        if !is_full_vgpr_overwrite(p, winst, reg) {
            return false;
        }
        let Some(w_exec) = exec_of(winst) else {
            return false;
        };
        if Some(w_exec) == entry_exec {
            return true;
        }
        let Some(def_val) = winst.write(Reg::V(reg)) else {
            return false;
        };
        let mut seen_vals = HashSet::from([def_val]);
        let mut touched_phis: Vec<(usize, usize)> = Vec::new();
        let mut work = vec![def_val];
        while let Some(v) = work.pop() {
            for &(pb, pi) in &uses_phi[v.0 as usize] {
                let phi = &p.blocks[pb].phis[pi];
                if phi.reg == Reg::V(reg) && seen_vals.insert(phi.value) {
                    touched_phis.push((pb, pi));
                    work.push(phi.value);
                }
            }
            for &(ub, ui, ureg) in &uses_inst[v.0 as usize] {
                if ureg != Reg::V(reg) {
                    continue;
                }
                let uinst = &p.blocks[ub].insts[ui];
                if is_cross_lane_inst(uinst) {
                    return false;
                }
                let Some(u_exec) = exec_of(uinst) else {
                    return false;
                };
                if !exec_subset_of(u_exec, w_exec) {
                    return false;
                }
                if let Some(next_v) = uinst.write(Reg::V(reg))
                    && seen_vals.insert(next_v)
                {
                    work.push(next_v);
                }
            }
        }
        // Every reached Phi must draw exclusively from `seen_vals` (no old-value escape).
        touched_phis
            .into_iter()
            .all(|(pb, pi)| p.blocks[pb].phis[pi].args.iter().all(|a| seen_vals.contains(a)))
    };

    let n_writes = writes.len();
    let n_nodes = n_writes + reads.len();
    let mut uf: Vec<usize> = (0..n_nodes).collect();
    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    fn unite(uf: &mut [usize], a: usize, b: usize) {
        let (ra, rb) = (find(uf, a), find(uf, b));
        if ra != rb {
            uf[ra.max(rb)] = ra.min(rb);
        }
    }

    let mut read_bad = vec![false; reads.len()];
    let mut read_needs_parked = vec![false; reads.len()];
    for (r_idx, r) in reads.iter().enumerate() {
        let mut seen = HashSet::from([r.in_val]);
        let mut work = vec![r.in_val];
        let mut reached_writes = 0usize;
        while let Some(val) = work.pop() {
            if let Some((pb, pi)) = def_phi[val.0 as usize] {
                for &arg in &p.blocks[pb].phis[pi].args {
                    if seen.insert(arg) {
                        work.push(arg);
                    }
                }
            } else if let Some((db, di)) = def_inst[val.0 as usize] {
                if let Some(&w_idx) = write_at.get(&(db, di))
                    && writes[w_idx].reg == r.reg
                {
                    if writes[w_idx].lane == r.lane {
                        unite(&mut uf, w_idx, n_writes + r_idx);
                        reached_writes += 1;
                    } else if let Some(ov) = writes[w_idx].old_val {
                        if seen.insert(ov) {
                            work.push(ov);
                        }
                    } else {
                        read_bad[r_idx] = true;
                    }
                } else {
                    read_bad[r_idx] = true;
                }
            } else if input_reg[val.0 as usize] == Some(Reg::V(r.reg)) {
                if hw_input[usize::from(r.reg)] {
                    read_bad[r_idx] = true;
                } else {
                    read_needs_parked[r_idx] = true;
                }
            } else {
                read_bad[r_idx] = true;
            }
        }
        if reached_writes == 0 {
            read_bad[r_idx] = true;
        }
    }

    let mut write_bad = vec![false; n_writes];
    for (w_idx, w) in writes.iter().enumerate() {
        let mut seen = HashSet::from([w.def_val]);
        let mut work = vec![w.def_val];
        while let Some(val) = work.pop() {
            for &(pb, pi) in &uses_phi[val.0 as usize] {
                let phi = &p.blocks[pb].phis[pi];
                if phi.reg == Reg::V(w.reg) && seen.insert(phi.value) {
                    work.push(phi.value);
                }
            }
            for &(ub, ui, ureg) in &uses_inst[val.0 as usize] {
                if ureg != Reg::V(w.reg) {
                    continue;
                }
                if let Some(&w2) = write_at.get(&(ub, ui))
                    && writes[w2].reg == w.reg
                {
                    if writes[w2].lane != w.lane && seen.insert(writes[w2].def_val) {
                        work.push(writes[w2].def_val);
                    }
                    continue;
                }
                if let Some(&r2) = read_at.get(&(ub, ui))
                    && reads[r2].reg == w.reg
                {
                    if reads[r2].lane == w.lane {
                        unite(&mut uf, w_idx, n_writes + r2);
                    }
                    continue;
                }
                let uinst = &p.blocks[ub].insts[ui];
                if uinst.name() == "v_movrels_b32"
                    && !has_ordinary_write[usize::from(w.reg)]
                    && matches!(
                        &uinst.fields,
                        Fields::Valu(v)
                            if !matches!(v.src.first(), Some(&Operand::Vector { reg: base, .. }) if base == w.reg)
                    )
                {
                    continue;
                }
                if overwrite_kills_old(ub, ui, w.reg) {
                    continue;
                }
                if is_full_vgpr_overwrite(p, uinst, w.reg) {
                    if let Some(next_v) = uinst.write(Reg::V(w.reg))
                        && seen.insert(next_v)
                    {
                        work.push(next_v);
                    }
                } else {
                    write_bad[w_idx] = true;
                }
            }
        }
    }

    struct Web {
        reg: u8,
        lane: u32,
        writes: Vec<usize>,
        reads: Vec<usize>,
        bad: bool,
        needs_parked: bool,
        touches_exec: bool,
    }
    let mut web_map: HashMap<usize, Web> = HashMap::new();
    for (w_idx, w) in writes.iter().enumerate() {
        let root = find(&mut uf, w_idx);
        let touches_exec = matches!(
            w.src,
            Operand::Scalar { code, .. } if code == EXEC || (p.wave64 && code == EXEC + 1)
        );
        let entry = web_map.entry(root).or_insert_with(|| Web {
            reg: w.reg,
            lane: w.lane,
            writes: Vec::new(),
            reads: Vec::new(),
            bad: false,
            needs_parked: false,
            touches_exec: false,
        });
        entry.writes.push(w_idx);
        entry.bad |= write_bad[w_idx];
        entry.touches_exec |= touches_exec;
    }
    for (r_idx, r) in reads.iter().enumerate() {
        let root = find(&mut uf, n_writes + r_idx);
        let touches_exec = r.dst == EXEC || (p.wave64 && r.dst == EXEC + 1);
        let entry = web_map.entry(root).or_insert_with(|| Web {
            reg: r.reg,
            lane: r.lane,
            writes: Vec::new(),
            reads: Vec::new(),
            bad: false,
            needs_parked: false,
            touches_exec: false,
        });
        entry.reads.push(r_idx);
        entry.bad |= read_bad[r_idx];
        entry.needs_parked |= read_needs_parked[r_idx];
        entry.touches_exec |= touches_exec;
    }

    let mut eligible: Vec<Web> = web_map
        .into_values()
        .filter(|w| !w.bad && !w.writes.is_empty())
        .collect();
    if eligible.is_empty() {
        return 0;
    }
    eligible.sort_by_key(|w| (w.reg, w.lane, w.writes[0]));

    // Build quick lookup of which eligible web owns each write/read index.
    let mut write_web: Vec<Option<usize>> = vec![None; n_writes];
    let mut read_web: Vec<Option<usize>> = vec![None; reads.len()];
    for (wi, web) in eligible.iter().enumerate() {
        for &w_idx in &web.writes {
            write_web[w_idx] = Some(wi);
        }
        for &r_idx in &web.reads {
            read_web[r_idx] = Some(wi);
        }
    }

    // Detect Wave64 pairs (`s_mov_b64`): neighbouring lanes `(reg, lane)` and
    // `(reg, lane + 1)` whose every save and every restore come together in the
    // same block for consecutive scalar registers `code` and `code + 1`.
    let valid_pair_code = |code: u8| -> bool {
        code < 105
            || code == VCC
            || code == EXEC
            || (108..123).contains(&code)
            || (PARKED..254).contains(&code)
    };
    let find_save_partner = |w_idx: usize, upper_web: usize| -> Option<usize> {
        let w = writes[w_idx];
        let Operand::Scalar { code, dwords: 1 } = w.src else {
            return None;
        };
        if !valid_pair_code(code) {
            return None;
        }
        let insts = &p.blocks[w.b].insts;
        for (j, inst) in insts.iter().enumerate().skip(w.i + 1) {
            if let Some(&w2) = write_at.get(&(w.b, j))
                && write_web[w2] == Some(upper_web)
                && matches!(writes[w2].src, Operand::Scalar { code: c2, dwords: 1 } if c2 == code + 1)
            {
                return Some(w2);
            }
            if write_at
                .get(&(w.b, j))
                .is_some_and(|&w2| {
                    writes[w2].reg == w.reg
                        && (writes[w2].lane == w.lane || writes[w2].lane == w.lane + 1)
                })
                || read_at
                    .get(&(w.b, j))
                    .is_some_and(|&r2| reads[r2].reg == w.reg && reads[r2].lane == w.lane)
                || inst.write(Reg::S(code)).is_some()
                || inst.write(Reg::S(code + 1)).is_some()
            {
                return None;
            }
        }
        None
    };
    let find_restore_partner = |r_idx: usize, upper_web: usize| -> Option<usize> {
        let r = reads[r_idx];
        if !valid_pair_code(r.dst) {
            return None;
        }
        let insts = &p.blocks[r.b].insts;
        for (j, inst) in insts.iter().enumerate().skip(r.i + 1) {
            if let Some(&r2) = read_at.get(&(r.b, j))
                && read_web[r2] == Some(upper_web)
                && reads[r2].dst == r.dst + 1
            {
                return Some(r2);
            }
            if write_at
                .get(&(r.b, j))
                .is_some_and(|&w2| writes[w2].reg == r.reg && (writes[w2].lane == r.lane || writes[w2].lane == r.lane + 1))
                || inst.write(Reg::S(r.dst)).is_some()
                || inst.write(Reg::S(r.dst + 1)).is_some()
                || inst.read(Reg::S(r.dst + 1)).is_some()
            {
                return None;
            }
        }
        None
    };

    struct PairPlan {
        lo: usize,
        hi: usize,
        save_pairs: Vec<(usize, usize)>,
        restore_pairs: Vec<(usize, usize)>,
    }
    let mut paired = vec![false; eligible.len()];
    let mut pair_plans: Vec<PairPlan> = Vec::new();
    if p.wave64 {
        for lo in 0..eligible.len() {
            if paired[lo] || eligible[lo].reads.is_empty() {
                continue;
            }
            let (reg, lane) = (eligible[lo].reg, eligible[lo].lane);
            let Some(hi) = (0..eligible.len()).find(|&k| {
                !paired[k]
                    && eligible[k].reg == reg
                    && eligible[k].lane == lane + 1
                    && eligible[k].writes.len() == eligible[lo].writes.len()
                    && eligible[k].reads.len() == eligible[lo].reads.len()
            }) else {
                continue;
            };
            let mut save_pairs = Vec::with_capacity(eligible[lo].writes.len());
            let mut seen_hi_w = HashSet::new();
            let mut ok = true;
            for &w_lo in &eligible[lo].writes {
                let Some(w_hi) = find_save_partner(w_lo, hi) else {
                    ok = false;
                    break;
                };
                if !seen_hi_w.insert(w_hi) {
                    ok = false;
                    break;
                }
                save_pairs.push((w_lo, w_hi));
            }
            if !ok {
                continue;
            }
            let mut restore_pairs = Vec::with_capacity(eligible[lo].reads.len());
            let mut seen_hi_r = HashSet::new();
            for &r_lo in &eligible[lo].reads {
                let Some(r_hi) = find_restore_partner(r_lo, hi) else {
                    ok = false;
                    break;
                };
                if !seen_hi_r.insert(r_hi) {
                    ok = false;
                    break;
                }
                restore_pairs.push((r_lo, r_hi));
            }
            if ok {
                paired[lo] = true;
                paired[hi] = true;
                pair_plans.push(PairPlan {
                    lo,
                    hi,
                    save_pairs,
                    restore_pairs,
                });
            }
        }
    }

    enum PlanItem {
        Dead(usize),
        Pair(usize),
        Single(usize),
    }
    let mut items: Vec<(usize, u8, u32, PlanItem)> = Vec::new();
    for (pi, pp) in pair_plans.iter().enumerate() {
        let w = &eligible[pp.lo];
        items.push((w.reads.len() * 2, w.reg, w.lane, PlanItem::Pair(pi)));
    }
    for (wi, w) in eligible.iter().enumerate() {
        if paired[wi] {
            continue;
        }
        if w.reads.is_empty() {
            items.push((usize::MAX, w.reg, w.lane, PlanItem::Dead(wi)));
            continue;
        }
        // In Wave64, keep unpaired EXEC moves untouched so `structure` never
        // sees a half-width EXEC move.
        if p.wave64 && w.touches_exec {
            continue;
        }
        items.push((w.reads.len(), w.reg, w.lane, PlanItem::Single(wi)));
    }
    // Allocate hottest spill lanes first (dead writes cost 0 scalar codes).
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));

    enum Edit {
        Drop,
        Mov32 { dst: u8, src: Operand },
        Mov64 { dst: u8, src: u8 },
    }
    let mut edits: HashMap<(usize, usize), Edit> = HashMap::new();
    let mut eliminated = 0usize;

    let alloc_single = |used: &mut [bool; 256], needs_parked: bool| -> Option<u8> {
        let c = (usize::from(PARKED)..255)
            .find(|&c| !used[c])
            .or_else(|| (!needs_parked).then(|| (108..=123).find(|&c| !used[c])).flatten())?;
        used[c] = true;
        Some(c as u8)
    };
    let alloc_pair = |used: &mut [bool; 256], needs_parked: bool| -> Option<u8> {
        let c = (usize::from(PARKED)..254)
            .find(|&c| !used[c] && !used[c + 1])
            .or_else(|| {
                (!needs_parked)
                    .then(|| (108..123).find(|&c| !used[c] && !used[c + 1]))
                    .flatten()
            })?;
        used[c] = true;
        used[c + 1] = true;
        Some(c as u8)
    };

    for (_, _, _, item) in items {
        match item {
            PlanItem::Dead(wi) => {
                for &w_idx in &eligible[wi].writes {
                    let w = writes[w_idx];
                    edits.insert((w.b, w.i), Edit::Drop);
                    eliminated += 1;
                }
            }
            PlanItem::Pair(pi) => {
                let pp = &pair_plans[pi];
                let needs_parked =
                    eligible[pp.lo].needs_parked || eligible[pp.hi].needs_parked;
                let Some(slot) = alloc_pair(&mut used_scalar, needs_parked) else {
                    continue;
                };
                for &(w_lo, w_hi) in &pp.save_pairs {
                    let lo = writes[w_lo];
                    let hi = writes[w_hi];
                    let Operand::Scalar { code, .. } = lo.src else {
                        unreachable!()
                    };
                    edits.insert((lo.b, lo.i), Edit::Drop);
                    edits.insert((hi.b, hi.i), Edit::Mov64 { dst: slot, src: code });
                    eliminated += 2;
                }
                for &(r_lo, r_hi) in &pp.restore_pairs {
                    let lo = reads[r_lo];
                    let hi = reads[r_hi];
                    edits.insert(
                        (lo.b, lo.i),
                        Edit::Mov64 {
                            dst: lo.dst,
                            src: slot,
                        },
                    );
                    edits.insert((hi.b, hi.i), Edit::Drop);
                    eliminated += 2;
                }
            }
            PlanItem::Single(wi) => {
                let web = &eligible[wi];
                let Some(slot) = alloc_single(&mut used_scalar, web.needs_parked) else {
                    continue;
                };
                for &w_idx in &web.writes {
                    let w = writes[w_idx];
                    edits.insert(
                        (w.b, w.i),
                        Edit::Mov32 {
                            dst: slot,
                            src: w.src,
                        },
                    );
                    eliminated += 1;
                }
                for &r_idx in &web.reads {
                    let r = reads[r_idx];
                    if r.dst == NULL {
                        edits.insert((r.b, r.i), Edit::Drop);
                    } else {
                        edits.insert(
                            (r.b, r.i),
                            Edit::Mov32 {
                                dst: r.dst,
                                src: Operand::Scalar {
                                    code: slot,
                                    dwords: 1,
                                },
                            },
                        );
                    }
                    eliminated += 1;
                }
            }
        }
    }

    if edits.is_empty() {
        return 0;
    }

    let mut candidate = p.clone();
    for (b, block) in candidate.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut block.insts);
        block.insts.reserve(old.len());
        for (i, inst) in old.into_iter().enumerate() {
            match edits.get(&(b, i)) {
                None => block.insts.push(inst),
                Some(Edit::Drop) => {}
                Some(&Edit::Mov32 { dst, src }) => {
                    block.insts.push(make_s_mov_b32(inst.machine.offset, dst, src));
                }
                Some(&Edit::Mov64 { dst, src }) => {
                    block.insts.push(make_s_mov_b64(inst.machine.offset, dst, src));
                }
            }
        }
    }

    match ir::thread_edges(&candidate, &[]) {
        Ok(rebuilt) => {
            *p = rebuilt;
            eliminated
        }
        Err(_) => 0,
    }
}

/// Hardware input VGPRs for `native`, matching `io::raise`.
fn hw_input_vgprs(native: Option<&NativeProgram>) -> [bool; 256] {
    let Some(native) = native else {
        return [true; 256];
    };
    let mut hw = [false; 256];
    match (&native.io, native.stage) {
        (StageIo::Cs(cs), HwStage::Cs) => {
            for c in 0..cs.thread_id_vgprs() {
                hw[usize::from(c)] = true;
            }
        }
        (StageIo::Ms(_), HwStage::Ms) => {
            hw[..=5].fill(true);
        }
        (StageIo::Vs { inputs, .. }, HwStage::Vs) => {
            hw[0] = true;
            hw[2] = true;
            hw[3] = true;
            for inp in inputs {
                for ch in 0..4u8 {
                    if (inp.mask >> ch) & 1 != 0 {
                        let r = usize::from(inp.vgpr) + usize::from(ch);
                        if r < 256 {
                            hw[r] = true;
                        }
                    }
                }
            }
        }
        (StageIo::Ps { input_addr, .. }, HwStage::Ps) => {
            const WIDTHS: [usize; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
            let mut next = 0usize;
            for (bit, &w) in WIDTHS.iter().enumerate() {
                if (input_addr >> bit) & 1 != 0 {
                    let end = (next + w).min(256);
                    if next < end {
                        hw[next..end].fill(true);
                    }
                    next += w;
                }
            }
        }
        _ => hw.fill(true),
    }
    hw
}

fn mark_scalar_op(op: &Operand, used: &mut [bool; 256]) {
    if let Operand::Scalar { code, dwords } = *op
        && code != NULL
    {
        let end = (u16::from(code) + u16::from(dwords)).min(256);
        for c in u16::from(code)..end {
            used[usize::from(c)] = true;
        }
    }
}

fn mark_scalar_field_codes(fields: &Fields, used: &mut [bool; 256]) {
    match fields {
        Fields::Sop { dst, src, .. } => {
            if let Some(d) = dst {
                mark_scalar_op(d, used);
            }
            for s in src {
                mark_scalar_op(s, used);
            }
        }
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => {
            if let Some(d) = data {
                mark_scalar_op(d, used);
            }
            mark_scalar_op(base, used);
            mark_scalar_op(soffset, used);
        }
        Fields::Valu(v) => {
            if let Some(d) = &v.dst {
                mark_scalar_op(d, used);
            }
            if let Some(c) = &v.carry {
                mark_scalar_op(c, used);
            }
            for s in &v.src {
                mark_scalar_op(s, used);
            }
        }
        Fields::Buffer { rsrc, soffset, .. } => {
            mark_scalar_op(rsrc, used);
            mark_scalar_op(soffset, used);
        }
        Fields::Image { rsrc, sampler, .. } => {
            mark_scalar_op(rsrc, used);
            if let Some(s) = sampler {
                mark_scalar_op(s, used);
            }
        }
        Fields::Flat { saddr, .. } => {
            if let Some(s) = saddr {
                mark_scalar_op(s, used);
            }
        }
        Fields::Sopp { .. } | Fields::Vintrp { .. } | Fields::Ds { .. } | Fields::Exp { .. } => {}
    }
}

fn is_cross_lane_inst(inst: &Inst) -> bool {
    let name = inst.name();
    matches!(
        name,
        "v_readlane_b32"
            | "v_writelane_b32"
            | "v_readfirstlane_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
    ) || name.starts_with("v_movrel")
        || name.starts_with("v_swaprel")
        || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
        || (matches!(&inst.fields, Fields::Ds { .. })
            && (name.starts_with("ds_swizzle") || name.contains("permute")))
}

/// Whether `inst` completely overwrites all 32 bits of `Reg::V(reg)` in every
/// active lane without reading `Reg::V(reg)` as an operand.
fn is_full_vgpr_overwrite(p: &Program, inst: &Inst, reg: u8) -> bool {
    if inst.write(Reg::V(reg)).is_none() || ir::operand_reads(p, inst).contains(&Reg::V(reg)) {
        return false;
    }
    let name = inst.name();
    if is_cross_lane_inst(inst)
        || name.contains("fmac")
        || name.contains("mac_")
        || name.contains("dot")
        || name.contains("_f16")
        || name.contains("_u16")
        || name.contains("_i16")
        || name.contains("_b16")
        || name.contains("_d16")
    {
        return false;
    }
    match &inst.fields {
        Fields::Valu(v) => v.sdwa.is_none() && v.dpp.is_none() && v.opsel == 0,
        Fields::Buffer { tfe, .. } => !tfe,
        Fields::Image { d16, tfe, lwe, .. } => !d16 && !tfe && !lwe,
        Fields::Vintrp { .. } | Fields::Ds { .. } | Fields::Flat { .. } => true,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } | Fields::Exp { .. } => {
            false
        }
    }
}

fn make_s_mov_b32(offset: usize, dst: u8, src: Operand) -> Inst {
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let words = match src {
        Operand::Scalar { code, .. } => {
            vec![0xBE80_0300 | (field(dst) << 16) | field(code)]
        }
        Operand::Const(c) => {
            vec![0xBE80_0300 | (field(dst) << 16) | u32::from(c)]
        }
        Operand::Literal(x) => {
            vec![0xBE80_03FF | (field(dst) << 16), x]
        }
        _ => unreachable!("non-scalar operand in make_s_mov_b32"),
    };
    let mut reads = Vec::new();
    match src {
        Operand::Scalar { code, .. } if code != NULL => reads.push((Reg::S(code), Value(0))),
        Operand::Const(253) => reads.push((Reg::Scc, Value(0))),
        Operand::Const(254) => reads.push((Reg::S(M0), Value(0))),
        _ => {}
    }
    Inst {
        machine: Instruction::new(offset, Encoding::Sop1, 3, words),
        fields: Fields::Sop {
            dst: Some(Operand::Scalar {
                code: dst,
                dwords: 1,
            }),
            src: vec![src],
            imm: None,
        },
        reads,
        writes: vec![(Reg::S(dst), Value(0))],
    }
}

fn make_s_mov_b64(offset: usize, dst: u8, src: u8) -> Inst {
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let word = 0xBE80_0400 | (field(dst) << 16) | field(src);
    Inst {
        machine: Instruction::new(offset, Encoding::Sop1, 4, vec![word]),
        fields: Fields::Sop {
            dst: Some(Operand::Scalar {
                code: dst,
                dwords: 2,
            }),
            src: vec![Operand::Scalar {
                code: src,
                dwords: 2,
            }],
            imm: None,
        },
        reads: vec![(Reg::S(src), Value(0)), (Reg::S(src + 1), Value(0))],
        writes: vec![(Reg::S(dst), Value(0)), (Reg::S(dst + 1), Value(0))],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, RootType};

    fn param(root: RootType, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        }
    }

    /// A compute program with `registers` user SGPRs and the group id after
    /// them.
    fn native(words: &[u32], registers: u32, layout: Vec<RootParam>) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout,
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: registers << 1 | 1 << 7,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    // s_and_b32 s3, s1, 0xff; s_mov_b32 s2, s0; s_load_dword s5, s[2:3],
    // 0x10; s_load_dwordx2 s[0:1], s[2:3], 0; s_endpgm.
    const TABLE: [u32; 8] = [
        0x8703_FF01,
        0x0000_00FF,
        0xBE82_0300,
        0xF400_0141,
        0xFA00_0010,
        0xF404_0001,
        0xFA00_0000,
        0xBF81_0000,
    ];

    #[test]
    fn loads_of_the_spilled_table_become_entry_registers() {
        let n = native(
            &TABLE,
            4,
            vec![
                param(RootType::Descriptor, 16, 2, 0),
                param(RootType::Descriptor, 18, 2, 1),
                param(RootType::Constants, 20, 16, 2),
            ],
        );
        let mut p = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(user_data(&mut p, &n), 2);
        let names: Vec<&str> = p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()).collect();
        assert!(!names.iter().any(|n| n.starts_with("s_load_")), "{names:?}");
        // The pointer is gone with the loads; byte 0x10 is index 20, the
        // first root constant, and bytes 0-7 are the first root view.
        let mut regs: Vec<Reg> = p.inputs.iter().map(|i| i.0).collect();
        regs.sort();
        assert_eq!(regs, [Reg::S(16), Reg::S(17), Reg::S(20)]);
    }

    #[test]
    fn parameters_in_registers_are_left_alone() {
        // The same code where s0 and s1 are a root view the layout declares.
        let n = native(&TABLE, 6, vec![param(RootType::Descriptor, 0, 2, 0)]);
        let mut p = ir::build(&n.code, false, 256).unwrap();
        let before = p.clone();
        assert_eq!(user_data(&mut p, &n), 0);
        assert_eq!(p, before);
    }

    #[test]
    fn a_used_dword_no_parameter_declares_keeps_its_load() {
        // As above with `s_mov_b32 s6, s5` before the end: the dword at
        // byte 0x10 (index 20) is read, and here nothing declares it.
        let mut words = TABLE.to_vec();
        words.insert(7, 0xBE86_0305);
        let n = native(&words, 4, vec![param(RootType::Descriptor, 16, 2, 0)]);
        let mut p = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(user_data(&mut p, &n), 1);
        let loads = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name().starts_with("s_load_"))
            .count();
        assert_eq!(loads, 1);
        // The pointer is still read, by the load that stays.
        assert!(p.inputs.iter().any(|i| i.0 == Reg::S(0)));
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn v_writelane(vreg: u8, src0: u32, lane: u8) -> [u32; 2] {
        [
            0xD761_0000 | u32::from(vreg),
            (u32::from(128 + lane) << 9) | src0,
        ]
    }

    fn v_readlane(sdst: u8, vreg: u8, lane_src: u32) -> [u32; 2] {
        [
            0xD760_0000 | u32::from(sdst),
            (lane_src << 9) | (256 + u32::from(vreg)),
        ]
    }

    fn v_mov_v(vdst: u8, vsrc: u8) -> u32 {
        0x7E00_0200 | (u32::from(vdst) << 17) | (256 + u32::from(vsrc))
    }

    fn v_add_nc_u32(vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
        0x4A00_0000
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | (256 + u32::from(vsrc0))
    }

    fn s_mov_b32_imm(sdst: u8, imm: u8) -> u32 {
        0xBE80_0300 | (u32::from(sdst) << 16) | u32::from(128 + imm)
    }

    fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | (u32::from(src1) << 8) | u32::from(src0)
    }

    fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
        0xBF84_0000 | u32::from(rel_dwords as u16)
    }

    fn s_branch(rel_dwords: i16) -> u32 {
        0xBF82_0000 | u32::from(rel_dwords as u16)
    }

    fn count_name(p: &Program, name: &str) -> usize {
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name() == name)
            .count()
    }

    /// Models `1c4b3c05` (`CS_Slod_BatchCull`): `v40` is used as an ordinary VGPR
    /// before and after the spill lifetime, and scalars (including `s105`, `vcc_lo`,
    /// inline constants, and 32-bit literals) are saved into `v40` lanes `0..4` and
    /// reloaded across multiple basic blocks.
    #[test]
    fn unspill_multi_block_with_s105_vcc_const_and_vgpr_reuse() {
        let mut words: Vec<u32> = vec![
            // Prologue: ordinary VGPR use of v40 before spill.
            v_mov_v(40, 0),
            v_add_nc_u32(1, 40, 0),
            // Initialize s105 and vcc_lo (106) as ordinary scalars.
            s_mov_b32_imm(105, 11),
            s_mov_b32_imm(106, 22),
        ];
        // Spill 5 scalars into v40 lanes 0..4: s0, s105, vcc_lo (106), const 7, literal.
        words.extend_from_slice(&v_writelane(40, 0, 0));
        words.extend_from_slice(&v_writelane(40, 105, 1));
        words.extend_from_slice(&v_writelane(40, 106, 2));
        words.extend_from_slice(&v_writelane(40, 128 + 7, 3));
        words.push(0xD761_0000 | 40);
        words.push(((128u32 + 4) << 9) | 255); // literal src0, lane 4
        words.push(0x1234_5678);
        // Branch across two arms, each reloading lanes of v40.
        words.push(s_cmp_eq_u32(0, 1));
        words.push(s_cbranch_scc0(5)); // skip arm A (5 dwords: 2 readlanes + s_branch)
        // Arm A:
        words.extend_from_slice(&v_readlane(5, 40, 128));
        words.extend_from_slice(&v_readlane(105, 40, 128 + 1));
        words.push(s_branch(4)); // skip arm B (4 dwords: 2 readlanes)
        // Arm B:
        words.extend_from_slice(&v_readlane(5, 40, 128 + 2));
        words.extend_from_slice(&v_readlane(106, 40, 128 + 3));
        // Join: reload lane 0 and lane 4, then reuse v40 as an ordinary VGPR!
        words.extend_from_slice(&v_readlane(6, 40, 128));
        words.extend_from_slice(&v_readlane(7, 40, 128 + 4));
        words.push(v_mov_v(40, 2));
        words.push(v_add_nc_u32(3, 40, 2));
        words.push(S_ENDPGM);

        let n = native(&words, 4, vec![param(RootType::Constants, 0, 4, 0)]);
        let raw = ir::build(&n.code, true, 256).unwrap();
        // `ir::unspill` cannot eliminate this pattern (multi-block + ordinary VGPR uses + s105/vcc/const/literal).
        assert_eq!(count_name(&raw, "v_writelane_b32"), 5);
        assert_eq!(count_name(&raw, "v_readlane_b32"), 6);

        let mut p = raw;
        let removed = unspill_vgpr_lanes(&mut p, Some(&n));
        assert_eq!(removed, 11);
        assert_eq!(count_name(&p, "v_writelane_b32"), 0);
        assert_eq!(count_name(&p, "v_readlane_b32"), 0);
        // Both ordinary VGPR uses of v40 remain intact.
        assert_eq!(count_name(&p, "v_add_nc_u32"), 2);
        // Rewritten program passes downstream structure / io / resource stages cleanly.
        let st = crate::structure::structure(&p).expect("structure succeeds");
        let _io = crate::io::raise(&p, &n).expect("io::raise succeeds");
        let _res = crate::resource::track(&p, &n.layout, n.stage, Some(&st))
            .expect("resource::track succeeds");
    }

    #[test]
    fn unspill_conditional_spill_on_non_input_vgpr_uses_parked_slot() {
        let mut words: Vec<u32> = Vec::new();
        words.push(s_mov_b32_imm(105, 9));
        words.push(s_cmp_eq_u32(0, 1));
        words.push(s_cbranch_scc0(2)); // skip writelane (2 dwords)
        words.extend_from_slice(&v_writelane(40, 105, 0));
        words.push(s_cbranch_scc0(2)); // skip readlane (2 dwords)
        words.extend_from_slice(&v_readlane(6, 40, 128));
        words.push(S_ENDPGM);

        let n = native(&words, 4, vec![param(RootType::Constants, 0, 4, 0)]);
        // Without `NativeProgram`, conservatively assumes v40 might be a hardware input.
        let mut p_unknown = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(count_name(&p_unknown, "v_writelane_b32"), 1);
        assert_eq!(unspill_vgpr_lanes(&mut p_unknown, None), 0);

        // With `NativeProgram`, v40 is proven non-input in CS and gets a `PARKED` slot.
        let mut p = ir::build(&n.code, false, 256).unwrap();
        assert_eq!(unspill_vgpr_lanes(&mut p, Some(&n)), 2);
        assert_eq!(count_name(&p, "v_writelane_b32"), 0);
        assert_eq!(count_name(&p, "v_readlane_b32"), 0);
        assert!(
            p.inputs
                .iter()
                .any(|&(reg, _)| matches!(reg, Reg::S(c) if c >= PARKED)),
            "conditional spill reaching entry must allocate a PARKED (>=128) slot: {:?}",
            p.inputs
        );
    }

    #[test]
    fn unspill_negative_vgpr_ordinary_read_dynamic_lane_and_mixed_phi() {
        // Case A: VGPR touched by `v_add_nc_u32` reading the written lane MUST NOT be rewritten.
        let mut words_a = Vec::new();
        words_a.extend_from_slice(&v_writelane(40, 0, 0));
        words_a.push(v_add_nc_u32(1, 40, 0));
        words_a.extend_from_slice(&v_readlane(5, 40, 128));
        words_a.push(S_ENDPGM);
        let n_a = native(&words_a, 4, vec![param(RootType::Constants, 0, 4, 0)]);
        let mut p_a = ir::build(&n_a.code, false, 256).unwrap();
        assert_eq!(unspill_vgpr_lanes(&mut p_a, Some(&n_a)), 0);
        assert_eq!(count_name(&p_a, "v_writelane_b32"), 1);
        assert_eq!(count_name(&p_a, "v_readlane_b32"), 1);

        // Case B: `v_readlane_b32` with dynamic lane (`m0` = 124) MUST NOT be rewritten.
        let mut words_b = Vec::new();
        words_b.extend_from_slice(&v_writelane(40, 0, 0));
        words_b.extend_from_slice(&v_readlane(5, 40, u32::from(M0)));
        words_b.push(S_ENDPGM);
        let n_b = native(&words_b, 4, vec![param(RootType::Constants, 0, 4, 0)]);
        let mut p_b = ir::build(&n_b.code, false, 256).unwrap();
        assert_eq!(unspill_vgpr_lanes(&mut p_b, Some(&n_b)), 0);
        assert_eq!(count_name(&p_b, "v_writelane_b32"), 1);
        assert_eq!(count_name(&p_b, "v_readlane_b32"), 1);

        // Case C: Ordinary VGPR write reaches `v_readlane_b32` on one branch -> MUST NOT rewrite.
        let mut words_c = Vec::new();
        words_c.push(v_add_nc_u32(40, 0, 1));
        words_c.push(s_cmp_eq_u32(0, 1));
        words_c.push(s_cbranch_scc0(2)); // skip writelane
        words_c.extend_from_slice(&v_writelane(40, 0, 0));
        words_c.extend_from_slice(&v_readlane(5, 40, 128));
        words_c.push(S_ENDPGM);
        let n_c = native(&words_c, 4, vec![param(RootType::Constants, 0, 4, 0)]);
        let mut p_c = ir::build(&n_c.code, false, 256).unwrap();
        assert_eq!(unspill_vgpr_lanes(&mut p_c, Some(&n_c)), 0);
        assert_eq!(count_name(&p_c, "v_writelane_b32"), 1);
        assert_eq!(count_name(&p_c, "v_readlane_b32"), 1);
    }

    #[test]
    fn unspill_wave64_pair_s104_s105_becomes_s_mov_b64() {
        let mut words = vec![
            // Earlier ordinary use of v40 + s105 forces `ir::unspill` to leave this alone.
            v_mov_v(40, 0),
            v_add_nc_u32(1, 40, 0),
            s_mov_b32_imm(104, 3),
            s_mov_b32_imm(105, 4),
        ];
        words.extend_from_slice(&v_writelane(40, 104, 0));
        words.extend_from_slice(&v_writelane(40, 105, 1));
        words.push(s_cmp_eq_u32(0, 1));
        words.push(s_cbranch_scc0(1));
        words.push(s_mov_b32_imm(2, 1));
        words.extend_from_slice(&v_readlane(8, 40, 128));
        words.extend_from_slice(&v_readlane(9, 40, 128 + 1));
        words.push(S_ENDPGM);

        let mut n = native(&words, 4, vec![param(RootType::Constants, 0, 4, 0)]);
        n.wave64 = true;
        let mut p = ir::build(&n.code, true, 256).unwrap();
        assert_eq!(count_name(&p, "v_writelane_b32"), 2);
        assert_eq!(count_name(&p, "v_readlane_b32"), 2);
        assert_eq!(unspill_vgpr_lanes(&mut p, Some(&n)), 4);
        assert_eq!(count_name(&p, "v_writelane_b32"), 0);
        assert_eq!(count_name(&p, "v_readlane_b32"), 0);
        assert_eq!(count_name(&p, "s_mov_b64"), 2);
    }
}
