//! Instructions the console's CPU (Zen 2) has and a PC's may lack – a title raises
//! STATUS_ILLEGAL_INSTRUCTION on them on an Intel CPU before Ice Lake / Alder Lake (CLWB,
//! SHA) or on any Intel CPU (CLZERO, RDPRU, MONITORX / MWAITX and SSE4a's EXTRQ / INSERTQ,
//! which are AMD's). The exception handler (`eh`) emulates the ones decoded here and steps over
//! them.

/// A console-only instruction at the faulting address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleOnly {
    /// `clwb m8`: write a cache line back – nothing to do, the PC's memory is coherent
    Clwb,
    /// `clzero`: zero the 64-byte cache line at rAX
    Clzero,
    /// `clzero` loop: `clzero; add rax, 0x40; cmp rax, <reg>; jb -12` – zero `[rax..reg)`
    ClzeroLoop { end_reg: u8 },
    /// `clzero` loop (Pattern 2): `mov rax, a; add a, 0x40; clzero; cmp a, b; jb -15`
    ClzeroLoop2 { cur_reg: u8, end_reg: u8 },
    /// `rdpru`: ecx = 0 MPERF / 1 APERF → edx:eax (a counter)
    Rdpru,
    /// `monitorx` / `mwaitx`: a wait the emulation skips
    Monitorx,
    Mwaitx,
    /// `rdpid r64`: TSC_AUX (the processor number) into the register (CONTEXT order: rax, rcx,
    /// rdx, rbx, rsp, rbp, rsi, rdi, r8..r15)
    Rdpid(u8),
    /// SSE4a `extrq xmm, imm8 (length), imm8 (index)` / `extrq xmm1, xmm2` (`src` Some: the
    /// length and index in xmm2's bits 5:0 and 13:8): a bit field of the low quadword, moved
    /// down and zero-extended (the high quadword zeroed). Registers are XMM numbers 0..15.
    Extrq { dst: u8, src: Option<u8>, len: u8, idx: u8 },
    /// SSE4a `insertq xmm1, xmm2, imm8 (length), imm8 (index)` / `insertq xmm1, xmm2` (`reg`:
    /// the length and index in xmm2's bits 69:64 and 77:72): the low bits of xmm2 put into a
    /// bit field of xmm1's low quadword.
    Insertq { dst: u8, src: u8, reg: bool, len: u8, idx: u8 },
    /// `ud2`: the title's own trap (not emulated)
    Ud2,
}

/// A field length of SSE4a's six bits: 0 is 64.
fn field_len(len: u8) -> u32 {
    match len & 63 {
        0 => 64,
        n => n as u32,
    }
}

/// EXTRQ on a low quadword: `len` bits from bit `idx`, zero-extended (a field past bit 63 is
/// undefined on the console; here it is what a shift gives).
pub fn extrq(v: u64, len: u8, idx: u8) -> u64 {
    let (len, idx) = (field_len(len), (idx & 63) as u32);
    let field = v.checked_shr(idx).unwrap_or(0);
    if len >= 64 {
        field
    } else {
        field & ((1u64 << len) - 1)
    }
}

/// INSERTQ on a low quadword: the low `len` bits of `src` put at bit `idx` of `dst`.
pub fn insertq(dst: u64, src: u64, len: u8, idx: u8) -> u64 {
    let (len, idx) = (field_len(len), (idx & 63) as u32);
    let ones = if len >= 64 { u64::MAX } else { (1u64 << len) - 1 };
    let mask = ones.checked_shl(idx).unwrap_or(0);
    (dst & !mask) | ((src & ones).checked_shl(idx).unwrap_or(0) & mask)
}

/// The length of a ModRM-encoded operand (ModRM, SIB and displacement) at `b[0]`, None when the
/// bytes run out.
fn modrm_len(b: &[u8]) -> Option<usize> {
    let modrm = *b.first()?;
    let (md, rm) = (modrm >> 6, modrm & 7);
    if md == 3 {
        return Some(1);
    }
    let mut len = 1;
    let mut base = rm;
    if rm == 4 {
        base = *b.get(1)? & 7;
        len += 1;
    }
    len += match md {
        0 if base == 5 => 4, // disp32 (rip-relative, or a SIB without a base)
        0 => 0,
        1 => 1,
        _ => 4,
    };
    (b.len() >= len).then_some(len)
}

/// Decodes Pattern 1 of a `clzero` loop starting at `clzero` (`0f 01 fc`):
///
/// ```text
/// top: clzero          ; 3 bytes (`0f 01 fc`)
///      add rax, 0x40   ; 4 bytes (`48 83 c0 40`)
///      cmp rax, end    ; 3 bytes (`39 /r` or `3b /r`)
///      jb|jne top      ; 2 bytes (`72 f4` or `75 f4`)
/// ```
///
/// Returns `(end_reg, jcc)` (`end_reg` in `1..=15`, `jcc` is `0x72` or `0x75`) when matched.
pub fn decode_clzero_loop1(code: &[u8]) -> Option<(u8, u8)> {
    if code.len() < 12
        || code[0..3] != [0x0F, 0x01, 0xFC]
        || code[3..7] != [0x48, 0x83, 0xC0, 0x40]
        || !matches!(code[10], 0x72 | 0x75)
        || code[11] != 0xF4
    {
        return None;
    }
    let end_reg = match [code[7], code[8], code[9]] {
        // cmp rax, reg (39 /r: rm = rax, reg = end_reg)
        [rex @ (0x48 | 0x4C), 0x39, m] if m & 0xC7 == 0xC0 => ((m >> 3) & 7) | ((rex & 4) << 1),
        // cmp rax, reg (3B /r: reg = rax, rm = end_reg)
        [rex @ (0x48 | 0x49), 0x3B, m] if m & 0xF8 == 0xC0 => (m & 7) | ((rex & 1) << 3),
        _ => return None,
    };
    (end_reg != 0).then_some((end_reg, code[10]))
}

/// Decodes a countdown `clzero` loop starting at `clzero` (`0f 01 fc`):
///
/// ```text
/// top: clzero          ; 3 bytes (`0f 01 fc`)
///      add rax, 0x40   ; 4 bytes (`48 83 c0 40`)
///      dec|sub|add r   ; 2..=4 bytes (`dec r`, `sub r, 1`, or `add r, -1`)
///      jne top         ; 2 bytes (`75 rel8`)
/// ```
///
/// Returns `(cnt_reg, step_len, total_len)` (`cnt_reg` in `1..=15`, excluding `rsp`).
pub fn decode_clzero_countdown(code: &[u8]) -> Option<(u8, usize, usize)> {
    if code.len() < 11
        || code[0..3] != [0x0F, 0x01, 0xFC]
        || code[3..7] != [0x48, 0x83, 0xC0, 0x40]
    {
        return None;
    }
    let rest = &code[7..];
    let (cnt_reg, step_len) = match *rest {
        // dec r64 / dec r32d (r8d..r15d)
        [rex @ (0x41 | 0x48 | 0x49), 0xFF, m, ..] if m & 0xF8 == 0xC8 => {
            ((m & 7) | ((rex & 1) << 3), 3usize)
        }
        // dec r32 (eax..edi)
        [0xFF, m, ..] if m & 0xF8 == 0xC8 => (m & 7, 2usize),
        // sub r64/r32d, 1
        [rex @ (0x41 | 0x48 | 0x49), 0x83, m, 0x01, ..] if m & 0xF8 == 0xE8 => {
            ((m & 7) | ((rex & 1) << 3), 4usize)
        }
        // add r64/r32d, -1
        [rex @ (0x41 | 0x48 | 0x49), 0x83, m, 0xFF, ..] if m & 0xF8 == 0xC0 => {
            ((m & 7) | ((rex & 1) << 3), 4usize)
        }
        // sub r32, 1
        [0x83, m, 0x01, ..] if m & 0xF8 == 0xE8 => (m & 7, 3usize),
        // add r32, -1
        [0x83, m, 0xFF, ..] if m & 0xF8 == 0xC0 => (m & 7, 3usize),
        _ => return None,
    };
    if cnt_reg == 0 || cnt_reg == 4 {
        return None;
    }
    let jcc_at = 7 + step_len;
    let total = jcc_at + 2;
    if code.len() < total || code[jcc_at] != 0x75 || i64::from(code[jcc_at + 1] as i8) != -(total as i64) {
        return None;
    }
    Some((cnt_reg, step_len, total))
}

/// The console-only instruction at the start of `code` and its length.
pub fn decode(code: &[u8]) -> Option<(ConsoleOnly, usize)> {
    let mut i = 0;
    // `rep`: the last of F2 / F3, which decides between them (and over 66) for SSE4a
    let (mut p66, mut pf3, mut rep, mut rex) = (false, false, 0u8, 0u8);
    while let Some(&b) = code.get(i) {
        match b {
            0x66 => p66 = true,
            0xF2 => rep = 0xF2,
            0xF3 => {
                pf3 = true;
                rep = 0xF3;
            }
            0x2E | 0x3E | 0x26 | 0x36 | 0x64 | 0x65 | 0x67 => {}
            // REX counts only right before the opcode: one before a legacy prefix is ignored
            0x40..=0x4F => {
                rex = b;
                i += 1;
                continue;
            }
            _ => break,
        }
        rex = 0;
        i += 1;
    }
    if *code.get(i)? != 0x0F {
        return None;
    }
    match (*code.get(i + 1)?, code.get(i + 2).copied()) {
        (0x01, Some(0xFC)) => {
            // clzero (0F 01 FC); add rax, 0x40 (48 83 C0 40); cmp rax, <reg> (39|3B); jb|jne -12
            // (not after an 0x67: that CLZERO is at EAX, and the jcc goes back to the 0F, past the
            // prefix – it is stepped alone, the loop is taken from the next one)
            if !code[..i].contains(&0x67)
                && let Some((end_reg, _)) = decode_clzero_loop1(&code[i..])
            {
                return Some((ConsoleOnly::ClzeroLoop { end_reg }, i + 12));
            }
            Some((ConsoleOnly::Clzero, i + 3))
        }
        (0x01, Some(0xFD)) => Some((ConsoleOnly::Rdpru, i + 3)),
        (0x01, Some(0xFA)) => Some((ConsoleOnly::Monitorx, i + 3)),
        (0x01, Some(0xFB)) => Some((ConsoleOnly::Mwaitx, i + 3)),
        (0x0B, _) => Some((ConsoleOnly::Ud2, i + 2)),
        // SSE4a: register operands only (ModRM mod 3); REX.R extends reg, REX.B rm
        // (the last of F2 / F3 decides: F2 INSERTQ, F3 #UD; neither with 66: EXTRQ)
        (0x78 | 0x79, Some(m)) if (rep == 0xF2 || (rep == 0 && p66)) && m >> 6 == 3 => {
            let reg = ((m >> 3) & 7) | (rex & 4) << 1;
            let rm = (m & 7) | (rex & 1) << 3;
            let imm = |k: usize| code.get(i + 3 + k).copied();
            match (code[i + 1], rep == 0xF2) {
                // extrq xmm(rm), imm8, imm8 – the ModRM reg field is /0
                (0x78, false) if (m >> 3) & 7 == 0 => Some((ConsoleOnly::Extrq { dst: rm, src: None, len: imm(0)?, idx: imm(1)? }, i + 5)),
                (0x79, false) => Some((ConsoleOnly::Extrq { dst: reg, src: Some(rm), len: 0, idx: 0 }, i + 3)),
                (0x78, true) => Some((ConsoleOnly::Insertq { dst: reg, src: rm, reg: false, len: imm(0)?, idx: imm(1)? }, i + 5)),
                (0x79, true) => Some((ConsoleOnly::Insertq { dst: reg, src: rm, reg: true, len: 0, idx: 0 }, i + 3)),
                _ => None,
            }
        }
        // 66 0F AE /6 with a memory operand (without 66 it is xsaveopt)
        (0xAE, Some(m)) if p66 && (m >> 3) & 7 == 6 && m >> 6 != 3 => Some((ConsoleOnly::Clwb, i + 2 + modrm_len(&code[i + 2..])?)),
        // F3 0F C7 /7 with a register operand
        (0xC7, Some(m)) if pf3 && (m >> 3) & 7 == 7 && m >> 6 == 3 => Some((ConsoleOnly::Rdpid((m & 7) | (rex & 1) << 3), i + 3)),
        _ => None,
    }
}

/// Decodes Pattern 2 of a `clzero` loop centered at `clzero` (`0f 01 fc`):
///
/// ```text
/// top: mov rax, a      ; 3 bytes (`before[0..3]`)
///      add a, 0x40     ; 4 bytes (`before[3..7]`)
///      clzero          ; 3 bytes (at faulting RIP)
///      cmp a, b        ; 3 bytes (`after[0..3]`)
///      jb  top         ; 2 bytes (`after[3..5]`, rel8 = -15 = 0xf1)
/// ```
///
/// Returns `(a, b)` (register indices `1..=15`, `a != b`) when matched.
pub fn decode_clzero_loop2(before: &[u8; 7], after: &[u8; 5]) -> Option<(u8, u8)> {
    // mov rax, a: 89 /r (rm = rax, reg = a) or 8B /r (reg = rax, rm = a)
    let a = match [before[0], before[1], before[2]] {
        [rex @ (0x48 | 0x4C), 0x89, m] if m & 0xC7 == 0xC0 => ((m >> 3) & 7) | ((rex & 4) << 1),
        [rex @ (0x48 | 0x49), 0x8B, m] if m & 0xF8 == 0xC0 => (m & 7) | ((rex & 1) << 3),
        _ => return None,
    };
    // add a, 0x40: REX.W(+B) 83 /0 40
    let [add_rex @ (0x48 | 0x49), 0x83, add_m, 0x40] = [before[3], before[4], before[5], before[6]] else {
        return None;
    };
    if add_m & 0xF8 != 0xC0 || ((add_m & 7) | ((add_rex & 1) << 3)) != a {
        return None;
    }
    // cmp a, b (39 /r or 3B /r) + jb/jne -15 (72 F1 or 75 F1)
    if !matches!(after[3], 0x72 | 0x75) || after[4] != 0xF1 {
        return None;
    }
    let [cmp_rex @ 0x48..=0x4F, cmp_op, cmp_m] = [after[0], after[1], after[2]] else {
        return None;
    };
    if cmp_m >> 6 != 3 {
        return None;
    }
    let rm = (cmp_m & 7) | ((cmp_rex & 1) << 3);
    let reg = ((cmp_m >> 3) & 7) | ((cmp_rex & 4) << 1);
    let (cmp_a, b) = match cmp_op {
        0x39 => (rm, reg),
        0x3B => (reg, rm),
        _ => return None,
    };
    if cmp_a != a || a == 0 || b == 0 || a == b {
        return None;
    }
    Some((a, b))
}

/// Decodes the exact byte length of a single x86-64 (64-bit mode) instruction at the start of
/// `code`. Returns `None` on invalid, ambiguous, or truncated encodings so `.pdata` walkers stop
/// cleanly instead of desynchronizing into inline data.
pub fn insn_len(code: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    let (mut p66, mut p67, mut lock, mut rep) = (false, false, false, 0u8);
    while let Some(&b) = code.get(i) {
        match b {
            0x66 => p66 = true,
            0x67 => p67 = true,
            0xF0 => lock = true,
            0xF2 => rep = 0xF2,
            0xF3 => rep = 0xF3,
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 => {}
            _ => break,
        }
        i += 1;
        if i >= 15 {
            return None;
        }
    }

    let first = *code.get(i)?;

    // VEX 2-byte (`C5`) and 3-byte (`C4`) prefixes (valid only without 66/F2/F3/F0/REX).
    if matches!(first, 0xC4 | 0xC5) {
        if p66 || rep != 0 || lock {
            return None;
        }
        let (map, op_at) = if first == 0xC5 {
            // C5 byte1 opcode
            (1u8, i + 2)
        } else {
            // C4 byte1 byte2 opcode
            let b1 = *code.get(i + 1)?;
            let _b2 = *code.get(i + 2)?;
            (b1 & 0x1F, i + 3)
        };
        let op = *code.get(op_at)?;
        let rest = code.get(op_at + 1..)?;
        let total = match map {
            1 => {
                if op == 0x77 {
                    // vzeroupper / vzeroall: no ModRM, no immediate.
                    op_at + 1
                } else {
                    let imm = match op {
                        0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6 => 1usize,
                        0x10..=0x17
                        | 0x28..=0x2F
                        | 0x50..=0x6F
                        | 0x74..=0x76
                        | 0x7C..=0x7F
                        | 0xAE
                        | 0xD0..=0xFF => 0usize,
                        _ => return None,
                    };
                    op_at + 1 + modrm_len(rest)? + imm
                }
            }
            2 => op_at + 1 + modrm_len(rest)?,
            3 => op_at + 1 + modrm_len(rest)? + 1,
            _ => return None,
        };
        return (total <= 15 && total <= code.len()).then_some(total);
    }

    // Optional single REX prefix immediately before opcode.
    let rex = if (0x40..=0x4F).contains(&first) {
        i += 1;
        first
    } else {
        0
    };
    let rex_w = rex & 8 != 0;
    let op = *code.get(i)?;
    i += 1;
    let imm_v: usize = if p66 && !rex_w { 2 } else { 4 };

    let total = if op != 0x0F {
        match op {
            // ALU r/m, r & r, r/m
            0x00..=0x03
            | 0x08..=0x0B
            | 0x10..=0x13
            | 0x18..=0x1B
            | 0x20..=0x23
            | 0x28..=0x2B
            | 0x30..=0x33
            | 0x38..=0x3B
            | 0x63
            | 0x84..=0x8E
            | 0xD0..=0xD3
            | 0xD8..=0xDF => i + modrm_len(code.get(i..)?)?,
            // ALU AL, imm8 / jcc rel8 / mov r8, imm8 / loop / jmp rel8 / in/out imm8
            0x04
            | 0x0C
            | 0x14
            | 0x1C
            | 0x24
            | 0x2C
            | 0x34
            | 0x3C
            | 0x6A
            | 0x70..=0x7F
            | 0xA8
            | 0xB0..=0xB7
            | 0xCD
            | 0xE0..=0xE7
            | 0xEB => i + 1,
            // ALU rAX, immz / push immz / test rAX, immz
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0x68 | 0xA9 => i + imm_v,
            // 1-byte no-operand instructions
            0x50..=0x5F
            | 0x6C..=0x6F
            | 0x90..=0x99
            | 0x9B..=0x9F
            | 0xA4..=0xA7
            | 0xAA..=0xAF
            | 0xC3
            | 0xC9
            | 0xCB
            | 0xCC
            | 0xCF
            | 0xD7
            | 0xEC..=0xEF
            | 0xF1
            | 0xF4..=0xF5
            | 0xF8..=0xFD => i,
            // imul r, r/m, immz / Group 1 immz
            0x69 | 0x81 => i + modrm_len(code.get(i..)?)? + imm_v,
            // imul r, r/m, imm8 / Group 1 imm8 / Group 2 shift imm8
            0x6B | 0x80 | 0x83 | 0xC0 | 0xC1 => i + modrm_len(code.get(i..)?)? + 1,
            // pop r/m64 (reg == 0 only; rejects XOP)
            0x8F => {
                let m = *code.get(i)?;
                if (m >> 3) & 7 != 0 {
                    return None;
                }
                i + modrm_len(code.get(i..)?)?
            }
            // mov AL/rAX, moffs
            0xA0..=0xA3 => i + if p67 { 4 } else { 8 },
            // mov r, imm16/32/64
            0xB8..=0xBF => i + if rex_w { 8 } else if p66 { 2 } else { 4 },
            // ret imm16 / retf imm16
            0xC2 | 0xCA => i + 2,
            // mov r/m8, imm8 (reg == 0)
            0xC6 => {
                let m = *code.get(i)?;
                if (m >> 3) & 7 != 0 {
                    return None;
                }
                i + modrm_len(code.get(i..)?)? + 1
            }
            // mov r/m, immz (reg == 0)
            0xC7 => {
                let m = *code.get(i)?;
                if (m >> 3) & 7 != 0 {
                    return None;
                }
                i + modrm_len(code.get(i..)?)? + imm_v
            }
            // enter imm16, imm8
            0xC8 => i + 3,
            // call/jmp rel32 (reject unusual 0x66 override)
            0xE8 | 0xE9 => {
                if p66 {
                    return None;
                }
                i + 4
            }
            // Group 3 byte: /0 and /1 (test) take imm8
            0xF6 => {
                let m = *code.get(i)?;
                let imm = usize::from((m >> 3) & 7 <= 1);
                i + modrm_len(code.get(i..)?)? + imm
            }
            // Group 3 word/dword/qword: /0 and /1 (test) take immz
            0xF7 => {
                let m = *code.get(i)?;
                let imm = if (m >> 3) & 7 <= 1 { imm_v } else { 0 };
                i + modrm_len(code.get(i..)?)? + imm
            }
            // Group 4: inc/dec r/m8 (/0, /1)
            0xFE => {
                let m = *code.get(i)?;
                if (m >> 3) & 7 > 1 {
                    return None;
                }
                i + modrm_len(code.get(i..)?)?
            }
            // Group 5: inc/dec/call/jmp/push (/0..=/6)
            0xFF => {
                let m = *code.get(i)?;
                if (m >> 3) & 7 > 6 {
                    return None;
                }
                i + modrm_len(code.get(i..)?)?
            }
            _ => return None,
        }
    } else {
        // Two-byte (`0F xx`) and three-byte (`0F 38 xx`, `0F 3A xx`) escape maps.
        let op2 = *code.get(i)?;
        i += 1;
        match op2 {
            0x38 => {
                let _op3 = *code.get(i)?;
                i += 1;
                i + modrm_len(code.get(i..)?)?
            }
            0x3A => {
                let _op3 = *code.get(i)?;
                i += 1;
                i + modrm_len(code.get(i..)?)? + 1
            }
            // No-ModRM 0F opcodes
            0x05..=0x09
            | 0x0B
            | 0x30..=0x35
            | 0x37
            | 0x77
            | 0xA0..=0xA2
            | 0xA8..=0xAA
            | 0xC8..=0xCF => i,
            // ModRM, no immediate
            0x00..=0x03
            | 0x0D
            | 0x10..=0x1F
            | 0x20..=0x23
            | 0x28..=0x2F
            | 0x40..=0x4F
            | 0x50..=0x6F
            | 0x74..=0x76
            | 0x7C..=0x7F
            | 0x90..=0x9F
            | 0xA3
            | 0xA5
            | 0xAB
            | 0xAD..=0xB9
            | 0xBB..=0xC1
            | 0xC3
            | 0xC7
            | 0xD0..=0xFF => i + modrm_len(code.get(i..)?)?,
            // ModRM + imm8
            0x70..=0x73 | 0xA4 | 0xAC | 0xBA | 0xC2 | 0xC4..=0xC6 => {
                i + modrm_len(code.get(i..)?)? + 1
            }
            // SSE4a imm forms (66 0F 78 /0 ib ib, F2 0F 78 /r ib ib) or VMREAD (0F 78 /r)
            0x78 => {
                let m = *code.get(i)?;
                if rep == 0xF2 && m >> 6 == 3 {
                    i + 1 + 2
                } else if rep == 0 && p66 && m >> 6 == 3 && (m >> 3) & 7 == 0 {
                    i + 1 + 2
                } else if rep == 0 && !p66 {
                    i + modrm_len(code.get(i..)?)?
                } else {
                    return None;
                }
            }
            // SSE4a reg forms (66/F2 0F 79 /r) or VMWRITE (0F 79 /r)
            0x79 => {
                let m = *code.get(i)?;
                if rep == 0xF2 || (rep == 0 && p66) {
                    if m >> 6 != 3 {
                        return None;
                    }
                    i + 1
                } else if rep == 0 && !p66 {
                    i + modrm_len(code.get(i..)?)?
                } else {
                    return None;
                }
            }
            // Near conditional jumps (jcc rel32)
            0x80..=0x8F => {
                if p66 {
                    return None;
                }
                i + 4
            }
            _ => return None,
        }
    };
    (total <= 15 && total <= code.len()).then_some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// EXTRQ / INSERTQ as AMD's manual gives them: a length of 0 is 64.
    #[test]
    fn sse4a_bit_fields() {
        assert_eq!(extrq(0x1234_5678_9ABC_DEF0, 8, 16), 0xBC);
        assert_eq!(extrq(0x1234_5678_9ABC_DEF0, 0, 0), 0x1234_5678_9ABC_DEF0);
        assert_eq!(extrq(0x8000_0000_0000_0000, 1, 63), 1);
        assert_eq!(insertq(0xFFFF_FFFF_FFFF_FFFF, 0xAB, 8, 8), 0xFFFF_FFFF_FFFF_ABFF);
        assert_eq!(insertq(0, 0x1FF, 4, 60), 0xF000_0000_0000_0000);
        assert_eq!(insertq(0x1111, 0xDEAD_BEEF_0000_0000, 0, 0), 0xDEAD_BEEF_0000_0000);
        for (v, len, idx) in [(0x0123_4567_89AB_CDEFu64, 12u8, 20u8), (u64::MAX, 63, 1), (0x55, 3, 0)] {
            assert_eq!(extrq(insertq(0, v, len, idx), len, idx), extrq(v, len, 0));
        }
    }

    #[test]
    fn decodes_the_console_only_instructions() {
        assert_eq!(decode(&[0x0F, 0x01, 0xFC]), Some((ConsoleOnly::Clzero, 3)));
        // clzero loop against r10 (4C 39 D0 = cmp rax, r10)
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4]),
            Some((ConsoleOnly::ClzeroLoop { end_reg: 10 }, 12))
        );
        // clzero loop against rdx (48 39 D0 = cmp rax, rdx)
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4]),
            Some((ConsoleOnly::ClzeroLoop { end_reg: 2 }, 12))
        );
        // the same loop after an address-size prefix: that one CLZERO alone
        assert_eq!(decode(&[0x67, 0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4]), Some((ConsoleOnly::Clzero, 4)));
        assert_eq!(decode(&[0x0F, 0x01, 0xFD]), Some((ConsoleOnly::Rdpru, 3)));
        assert_eq!(decode(&[0x0F, 0x01, 0xFA]), Some((ConsoleOnly::Monitorx, 3)));
        assert_eq!(decode(&[0x0F, 0x01, 0xFB]), Some((ConsoleOnly::Mwaitx, 3)));
        assert_eq!(decode(&[0x0F, 0x0B]), Some((ConsoleOnly::Ud2, 2)));
        // clwb [rax]; clwb [rcx+0x40]; clwb [rsp+8]; clwb [rip+disp32]; clwb [r8]
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x30]), Some((ConsoleOnly::Clwb, 4)));
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x71, 0x40]), Some((ConsoleOnly::Clwb, 5)));
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x74, 0x24, 0x08]), Some((ConsoleOnly::Clwb, 6)));
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x35, 1, 2, 3, 4]), Some((ConsoleOnly::Clwb, 8)));
        assert_eq!(decode(&[0x66, 0x41, 0x0F, 0xAE, 0x30]), Some((ConsoleOnly::Clwb, 5)));
        // rdpid rax; rdpid r9
        assert_eq!(decode(&[0xF3, 0x0F, 0xC7, 0xF8]), Some((ConsoleOnly::Rdpid(0), 4)));
        assert_eq!(decode(&[0xF3, 0x41, 0x0F, 0xC7, 0xF9]), Some((ConsoleOnly::Rdpid(9), 5)));
        // not console-only: clflushopt (/7), xsaveopt (no 66), a plain mov, truncated bytes
        // SSE4a, as a retail game has it (#216: insertq xmm0, xmm1 with length / index bytes)
        assert_eq!(decode(&[0xF2, 0x0F, 0x78, 0xC1, 0x08, 0x10]), Some((ConsoleOnly::Insertq { dst: 0, src: 1, reg: false, len: 8, idx: 16 }, 6)));
        assert_eq!(decode(&[0xF2, 0x45, 0x0F, 0x79, 0xC1]), Some((ConsoleOnly::Insertq { dst: 8, src: 9, reg: true, len: 0, idx: 0 }, 5)));
        assert_eq!(decode(&[0x66, 0x0F, 0x78, 0xC2, 0x04, 0x08]), Some((ConsoleOnly::Extrq { dst: 2, src: None, len: 4, idx: 8 }, 6)));
        assert_eq!(decode(&[0x66, 0x0F, 0x79, 0xCA]), Some((ConsoleOnly::Extrq { dst: 1, src: Some(2), len: 0, idx: 0 }, 4)));
        assert_eq!(decode(&[0xF2, 0x0F, 0x78, 0xC1, 0x08]), None, "an immediate missing");
        assert_eq!(decode(&[0x0F, 0x78, 0xC1, 0x08, 0x10]), None, "VMREAD without a prefix is not SSE4a");
        // prefixes as a Zen 5 runs them (Kalmarv on #209): the last of F2 / F3 decides, 66 next
        // to them does not; 0x67 and a REX before a legacy prefix are ignored
        let insertq = Some((ConsoleOnly::Insertq { dst: 0, src: 1, reg: false, len: 16, idx: 16 }, 7));
        for code in [[0x66, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10], [0xF2, 0x66, 0x0F, 0x78, 0xC1, 0x10, 0x10], [0xF3, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10], [0x67, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10], [0x41, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10]] {
            assert_eq!(decode(&code), insertq, "{code:02x?}");
        }
        for code in [[0xF2, 0xF3, 0x0F, 0x78, 0xC1, 0x10, 0x10], [0xF3, 0x66, 0x0F, 0x78, 0xC1, 0x10, 0x10], [0x66, 0xF3, 0x0F, 0x78, 0xC0, 0x10, 0x10]] {
            assert_eq!(decode(&code), None, "#UD on the CPU: {code:02x?}");
        }
        assert_eq!(decode(&[0x67, 0x0F, 0x01, 0xFC]), Some((ConsoleOnly::Clzero, 4)));
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x38]), None);
        assert_eq!(decode(&[0x0F, 0xAE, 0x30]), None);
        assert_eq!(decode(&[0x48, 0x8B, 0x01]), None);
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x74, 0x24]), None);
        assert_eq!(decode(&[0x0F]), None);
    }

    #[test]
    fn clzero_loop_pattern1_rejects_invalid_cmp_operands() {
        // cmp rax, r8 (4C 39 C0) is valid
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xC0, 0x72, 0xF4]),
            Some((ConsoleOnly::ClzeroLoop { end_reg: 8 }, 12))
        );
        // cmp rax, rax (48 39 C0): falls back to single clzero
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xC0, 0x72, 0xF4]),
            Some((ConsoleOnly::Clzero, 3))
        );
        // cmp rcx, rdx (48 39 D1, rm != rax): falls back to single clzero
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD1, 0x72, 0xF4]),
            Some((ConsoleOnly::Clzero, 3))
        );
        // cmp [rax], rdx (48 39 10, mod != 3): falls back to single clzero
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0x10, 0x72, 0xF4]),
            Some((ConsoleOnly::Clzero, 3))
        );
    }

    #[test]
    fn decodes_clzero_loop_pattern2() {
        // mov rax, rdx; add rdx, 0x40; [clzero]; cmp rdx, r8; jb -15
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x4C, 0x39, 0xC2, 0x72, 0xF1]),
            Some((2, 8))
        );
        // High registers: mov rax, r9; add r9, 0x40; [clzero]; cmp r9, r10; jb -15
        assert_eq!(
            decode_clzero_loop2(&[0x4C, 0x89, 0xC8, 0x49, 0x83, 0xC1, 0x40], &[0x4D, 0x39, 0xD1, 0x72, 0xF1]),
            Some((9, 10))
        );
        // Alternate 8B / 3B forms: mov rax, rdi; add rdi, 0x40; [clzero]; cmp rdi, rsi; jb -15
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x8B, 0xC7, 0x48, 0x83, 0xC7, 0x40], &[0x48, 0x3B, 0xFE, 0x72, 0xF1]),
            Some((7, 6))
        );
        // Rejects a == rax, b == rax, a == b, mismatched register, wrong jump offset, non-reg cmp.
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xC0, 0x48, 0x83, 0xC0, 0x40], &[0x48, 0x39, 0xD0, 0x72, 0xF1]),
            None,
            "a == rax"
        );
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x48, 0x39, 0xC2, 0x72, 0xF1]),
            None,
            "b == rax"
        );
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x48, 0x39, 0xD2, 0x72, 0xF1]),
            None,
            "a == b"
        );
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC1, 0x40], &[0x4C, 0x39, 0xC2, 0x72, 0xF1]),
            None,
            "add register differs from mov register"
        );
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x4C, 0x39, 0xC2, 0x72, 0xF4]),
            None,
            "wrong jb offset"
        );
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x4C, 0x39, 0x02, 0x72, 0xF1]),
            None,
            "memory operand in cmp"
        );
        assert_eq!(
            decode_clzero_loop2(&[0x49, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x4C, 0x39, 0xC2, 0x72, 0xF1]),
            None,
            "mov dst is r8, not rax"
        );
        // jne -15 variant in Pattern 2
        assert_eq!(
            decode_clzero_loop2(&[0x48, 0x89, 0xD0, 0x48, 0x83, 0xC2, 0x40], &[0x4C, 0x39, 0xC2, 0x75, 0xF1]),
            Some((2, 8))
        );
    }

    #[test]
    fn decodes_clzero_loop1_variants_and_countdown() {
        // Pattern 1 with 0x3B cmp (cmp rax, r8 = 49 3B C0) + jb -12
        assert_eq!(
            decode_clzero_loop1(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x49, 0x3B, 0xC0, 0x72, 0xF4]),
            Some((8, 0x72))
        );
        // Pattern 1 with 0x3B cmp (cmp rax, rdx = 48 3B C2) + jne -12
        assert_eq!(
            decode_clzero_loop1(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x3B, 0xC2, 0x75, 0xF4]),
            Some((2, 0x75))
        );
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x3B, 0xC2, 0x75, 0xF4]),
            Some((ConsoleOnly::ClzeroLoop { end_reg: 2 }, 12))
        );
        // Countdown: clzero; add rax, 0x40; dec rcx; jne -12 (0xF4)
        assert_eq!(
            decode_clzero_countdown(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0xFF, 0xC9, 0x75, 0xF4]),
            Some((1, 3, 12))
        );
        // Countdown: clzero; add rax, 0x40; sub r9, 1; jne -13 (0xF3)
        assert_eq!(
            decode_clzero_countdown(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x49, 0x83, 0xE9, 0x01, 0x75, 0xF3]),
            Some((9, 4, 13))
        );
        // Countdown: clzero; add rax, 0x40; add edx, -1; jne -12 (0xF4)
        assert_eq!(
            decode_clzero_countdown(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x83, 0xC2, 0xFF, 0x75, 0xF4]),
            Some((2, 3, 12))
        );
        // Countdown: clzero; add rax, 0x40; dec ecx; jne -11 (0xF5)
        assert_eq!(
            decode_clzero_countdown(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0xFF, 0xC9, 0x75, 0xF5]),
            Some((1, 2, 11))
        );
        // Rejects rax / rsp counters and mismatched branch offsets.
        assert_eq!(
            decode_clzero_countdown(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0xFF, 0xC8, 0x75, 0xF4]),
            None
        );
        assert_eq!(
            decode_clzero_countdown(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0xFF, 0xCC, 0x75, 0xF4]),
            None
        );
    }

    #[test]
    fn insn_len_decodes_x64_instruction_classes() {
        // Basic 1-byte, REX, immediates, TLS load, patched TLS call+nop4
        assert_eq!(insn_len(&[0x90]), Some(1));
        assert_eq!(insn_len(&[0xC3]), Some(1));
        assert_eq!(insn_len(&[0xCC]), Some(1));
        assert_eq!(insn_len(&[0x31, 0xC9]), Some(2)); // xor ecx, ecx
        assert_eq!(insn_len(&[0xB9, 0x01, 0x00, 0x00, 0x00]), Some(5)); // mov ecx, 1
        assert_eq!(insn_len(&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8]), Some(10)); // mov rax, imm64
        assert_eq!(insn_len(&[0x66, 0xB8, 1, 2]), Some(4)); // mov ax, imm16
        assert_eq!(insn_len(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0]), Some(9)); // mov rax, gs:[0x58]
        assert_eq!(insn_len(&[0xE8, 0x10, 0x00, 0x00, 0x00]), Some(5)); // call rel32
        assert_eq!(insn_len(&[0x0F, 0x1F, 0x40, 0x00]), Some(4)); // nop4
        // 15-byte LLVM alignment NOP
        assert_eq!(
            insn_len(&[0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0, 0, 0, 0]),
            Some(15)
        );
        // Group 3 test vs neg
        assert_eq!(insn_len(&[0xF6, 0xC0, 0x01]), Some(3)); // test al, 1
        assert_eq!(insn_len(&[0xF6, 0xD8]), Some(2)); // neg al
        assert_eq!(insn_len(&[0x48, 0xF7, 0xC0, 1, 2, 3, 4]), Some(7)); // test rax, imm32
        assert_eq!(insn_len(&[0x48, 0xF7, 0xD8]), Some(3)); // neg rax
        // Console-only instructions
        assert_eq!(insn_len(&[0x0F, 0x01, 0xFA]), Some(3)); // monitorx
        assert_eq!(insn_len(&[0x0F, 0x01, 0xFB]), Some(3)); // mwaitx
        assert_eq!(insn_len(&[0x0F, 0x01, 0xFC]), Some(3)); // clzero
        assert_eq!(insn_len(&[0x0F, 0x01, 0xFD]), Some(3)); // rdpru
        assert_eq!(insn_len(&[0x66, 0x0F, 0x78, 0xC0, 0x08, 0x10]), Some(6)); // extrq imm
        assert_eq!(insn_len(&[0x66, 0x41, 0x0F, 0x78, 0xC0, 0x08, 0x10]), Some(7)); // extrq imm REX
        assert_eq!(insn_len(&[0xF2, 0x45, 0x0F, 0x78, 0xC1, 0x10, 0x10]), Some(7)); // insertq imm REX
        assert_eq!(insn_len(&[0x66, 0x45, 0x0F, 0x79, 0xC1]), Some(5)); // extrq reg REX
        assert_eq!(insn_len(&[0xF2, 0x0F, 0x79, 0xC1]), Some(4)); // insertq reg
        // VEX2 / VEX3 (AVX/AVX2/FMA)
        assert_eq!(insn_len(&[0xC5, 0xF8, 0x77]), Some(3)); // vzeroupper
        assert_eq!(insn_len(&[0xC5, 0xFD, 0xEF, 0xC0]), Some(4)); // vpxor ymm0, ymm0, ymm0
        assert_eq!(insn_len(&[0xC5, 0xFE, 0x7F, 0x04, 0x24]), Some(5)); // vmovdqu [rsp], ymm0
        assert_eq!(insn_len(&[0xC4, 0xE2, 0x7D, 0xB8, 0xC1]), Some(5)); // vfmadd231ps ymm0, ymm0, ymm1
        assert_eq!(insn_len(&[0xC4, 0xE3, 0x7D, 0x00, 0xC1, 0xE4]), Some(6)); // vpermq ymm0, ymm1, 0xE4
        // Invalid 64-bit opcodes stop cleanly
        assert_eq!(insn_len(&[0x06]), None); // push es (invalid in x64)
        assert_eq!(insn_len(&[0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC0]), None); // EVEX / bound
        assert_eq!(insn_len(&[]), None);
    }
}
