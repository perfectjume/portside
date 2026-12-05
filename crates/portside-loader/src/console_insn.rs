//! Instructions the console's CPU (Zen 2) has and an Intel PC's lacks, emulated: the title's
//! code raises STATUS_ILLEGAL_INSTRUCTION on them (the title zeroes memory with a `clzero` loop at
//! its first frames), and the vectored handler steps over them here.
//!
//! Ported from XCL (github.com/ivall/xcl, GPL-2.0-only): `insn.rs` (decoder, as
//! `console_insn_decode.rs`) and `eh.rs` `emulate_console_only`.

#[path = "console_insn_decode.rs"]
mod decode;

use decode::ConsoleOnly;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use portside_pe::{ImageInfo, layout};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

const CONTINUE_EXECUTION: i32 = -1;
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// Whether what Windows said about memory is remembered per thread (the regions it found
/// writable, the code bytes it found readable) and not asked again at every emulated
/// instruction. A query walks the pages of the region it answers for: asked from outside, it
/// took 2-9 ms in the title's heaps of 0.6-2.2 GB and 89 ms in its 6.2 GB page pool (run 30),
/// and the title zeroes blocks of them with `clzero` loops all through a frame: six of its
/// threads spent 25-78 % of their time inside that query (runs 29 and 30), about 27 s of
/// processor time in Windows per 9 s frame. On by default; `PORTSIDE_CLZERO_ASK=1` asks every
/// time, as before.
fn remembers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_CLZERO_ASK").is_none_or(|v| v != "1"))
}

/// Answers a remembered region gives before Windows is asked about it again: one freed or
/// protected meanwhile is forgotten then.
const ANSWERS: u32 = 4096;
const WRITABLE_ENTRIES: usize = 64;

#[derive(Clone, Copy)]
struct WritableEntry {
    from: usize,
    to: usize,
    uses: u32,
}

impl WritableEntry {
    const EMPTY: Self = Self { from: 0, to: 0, uses: 0 };

    #[inline]
    fn contains(&self, va: usize) -> bool {
        self.from <= va && va < self.to
    }
}

struct WritableCache {
    /// Most recently matched region (keeps sequential walks across multi-GB heaps at 100% hit rate).
    last: WritableEntry,
    /// 64-entry direct-mapped cache indexed by `(va >> 16) & 63` with per-entry TTL.
    slots: [WritableEntry; WRITABLE_ENTRIES],
}

impl WritableCache {
    const fn new() -> Self {
        Self {
            last: WritableEntry::EMPTY,
            slots: [WritableEntry::EMPTY; WRITABLE_ENTRIES],
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.last = WritableEntry::EMPTY;
        self.slots = [WritableEntry::EMPTY; WRITABLE_ENTRIES];
    }

    fn lookup(&mut self, va: usize) -> Option<usize> {
        if self.last.contains(va) {
            let to = self.last.to;
            self.last.uses += 1;
            if self.last.uses >= ANSWERS {
                let expired_from = self.last.from;
                self.last = WritableEntry::EMPTY;
                let idx = (va >> 16) & (WRITABLE_ENTRIES - 1);
                if self.slots[idx].from == expired_from {
                    self.slots[idx] = WritableEntry::EMPTY;
                }
            }
            return Some(to);
        }
        let idx = (va >> 16) & (WRITABLE_ENTRIES - 1);
        let slot = &mut self.slots[idx];
        if slot.contains(va) {
            let to = slot.to;
            slot.uses += 1;
            if slot.uses >= ANSWERS {
                *slot = WritableEntry::EMPTY;
            } else {
                self.last = *slot;
            }
            return Some(to);
        }
        None
    }

    fn insert(&mut self, va: usize, from: usize, to: usize) {
        let entry = WritableEntry { from, to, uses: 1 };
        self.last = entry;
        let idx = (va >> 16) & (WRITABLE_ENTRIES - 1);
        self.slots[idx] = entry;
    }
}

thread_local! {
    /// The regions Windows last said are committed and writable, with O(1) lookup and per-entry TTL.
    static WRITABLE: RefCell<WritableCache> = const { RefCell::new(WritableCache::new()) };
    /// Cross-page faulting addresses and prior-page readability probes, newest first.
    /// Entries with `addr & 0xfff != 0` cache `readable_code_len(rip)` (`n` in `1..=16`).
    /// Entries with `addr & 0xfff == 0` cache `read_before_7` prior-page readability (`2` readable, `1` not).
    static CODE: Cell<[(usize, usize); 8]> = const { Cell::new([(0, 0); 8]) };
}

/// Instructions emulated, the times Windows was asked about memory for them, and the bytes
/// `clzero` loops zeroed, since the start.
static EMULATED: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);

/// Whether `monitorx` and `mwaitx` are replaced in the title's code (`monitorx` by a 3-byte
/// no-op, `mwaitx` by `pause` and a no-op), so that they never fault. On by default;
/// `PORTSIDE_PATCH_WAITS=0` emulates each time, as before.
fn patches_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PATCH_WAITS").is_none_or(|v| v != "0"))
}

/// Whether `rdpru` preceded by constant `ecx <= 1` is replaced by `rdtsc; nop` (`0f 31 90`).
/// On by default; `PORTSIDE_PATCH_RDPRU=0` disables patching.
fn patches_rdpru() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PATCH_RDPRU").is_none_or(|v| v != "0"))
}

/// Whether SSE4a `extrq`/`insertq` instructions (>= 5 bytes) are patched to pure-SSE2 stubs.
/// On by default; `PORTSIDE_PATCH_SSE4A=0` disables patching.
fn patches_sse4a() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PATCH_SSE4A").is_none_or(|v| v != "0"))
}

/// Whether load-time image patching runs when mapping title images.
/// On by default; `PORTSIDE_PATCH_LOAD=0` disables load-time patching.
fn patches_load_time() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PATCH_LOAD").is_none_or(|v| v != "0"))
}

/// Whether a `clzero` loop ([`ConsoleOnly::ClzeroLoop`]) is replaced by a jump to the same loop
/// with plain/AVX2 stores ([`clzero_stub`]). On by default; `PORTSIDE_PATCH_CLZERO=0` emulates.
fn patches_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PATCH_CLZERO").is_none_or(|v| v != "0"))
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// Validates `cmp rax, reg` (3 bytes, `0x39` or `0x3B` form) for a Pattern 1 `clzero` loop stub
/// and returns `reg`. Rejects `rax` (0) and `rsp` (4, shifted by the stub's saved stack state).
fn clzero_end_reg(cmp: [u8; 3]) -> Option<u8> {
    let end_reg = match cmp {
        [rex @ (0x48 | 0x4c), 0x39, m] if m & 0xc7 == 0xc0 => ((m >> 3) & 7) | ((rex & 4) << 1),
        [rex @ (0x48 | 0x49), 0x3b, m] if m & 0xf8 == 0xc0 => (m & 7) | ((rex & 1) << 3),
        _ => return None,
    };
    (end_reg != 0 && end_reg != 4).then_some(end_reg)
}

/// The Pattern 1 `clzero` loop of 12 bytes at `at` with plain/AVX2 stores, as code at `stub`:
/// every GPR except `rax`, `ymm0`, `rax & 63`, and final `cmp` EFLAGS come out as the loop
/// leaves them. `cmp` is its `cmp rax, reg` (3 bytes, `reg` neither `rax` nor `rsp`), and
/// `jcc` is its conditional back-branch opcode (`0x72` `jb` or `0x75` `jne`).
fn clzero_stub_jcc_with(at: usize, stub: usize, cmp: [u8; 3], jcc: u8, avx2: bool) -> Option<Vec<u8>> {
    if !matches!(jcc, 0x72 | 0x75) {
        return None;
    }
    let end_reg = clzero_end_reg(cmp)?;
    // Scratch GPR distinct from rax (0), rsp (4), and end_reg: rcx (1) unless end_reg is rcx, then rdx (2).
    let s: u8 = if end_reg == 1 { 2 } else { 1 };
    let mut code = Vec::with_capacity(96);
    // Setup hoisted outside the loop.
    code.push(0x50 + s); // push scratch
    if avx2 {
        code.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]); // lea rsp, [rsp - 32]
        code.extend([0xc5, 0xfe, 0x7f, 0x04, 0x24]); // vmovdqu [rsp], ymm0
        code.extend([0xc5, 0xfd, 0xef, 0xc0]); // vpxor ymm0, ymm0, ymm0
    }
    code.extend([0x48, 0x89, 0xc0 | s]); // mov scratch, rax
    code.extend([0x48, 0x83, 0xe0 | s, 0xc0]); // and scratch, -64
    let loop_start = code.len();
    if avx2 {
        code.extend([0xc5, 0xfd, 0x7f, s]); // vmovdqa [scratch], ymm0
        code.extend([0xc5, 0xfd, 0x7f, 0x40 | s, 0x20]); // vmovdqa [scratch + 32], ymm0
    } else {
        for k in 0..8 {
            code.extend([0x48, 0xc7, 0x40 | s, k * 8, 0, 0, 0, 0]); // mov qword [scratch + 8k], 0
        }
    }
    code.extend([0x48, 0x83, 0xc0 | s, 0x40]); // add scratch, 0x40
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = loop_start as i64 - (code.len() as i64 + 2);
    code.extend([jcc, i8::try_from(back).ok()? as u8]); // jb/jne .loop
    // Teardown (preserves EFLAGS from `cmp`).
    if avx2 {
        code.extend([0xc5, 0xfe, 0x6f, 0x04, 0x24]); // vmovdqu ymm0, [rsp]
        code.extend([0x48, 0x8d, 0x64, 0x24, 0x20]); // lea rsp, [rsp + 32]
    }
    code.push(0x58 + s); // pop scratch
    let end = stub + code.len();
    code.extend(jump(end, at + 12)?);
    Some(code)
}

#[cfg(test)]
fn clzero_stub_with(at: usize, stub: usize, cmp: [u8; 3], avx2: bool) -> Option<Vec<u8>> {
    clzero_stub_jcc_with(at, stub, cmp, 0x72, avx2)
}

#[cfg(test)]
fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    clzero_stub_jcc_with(at, stub, cmp, 0x72, std::is_x86_feature_detected!("avx2"))
}

fn clzero_stub_jcc(at: usize, stub: usize, cmp: [u8; 3], jcc: u8) -> Option<Vec<u8>> {
    clzero_stub_jcc_with(at, stub, cmp, jcc, std::is_x86_feature_detected!("avx2"))
}

/// Countdown `clzero` loop (`clzero; add rax, 0x40; <dec|sub|add>; jne top`) of `total_len`
/// bytes at `at`, as code at `stub`. Replays the exact counter step bytes to preserve operand
/// width and EFLAGS.
fn clzero_countdown_stub_with(
    at: usize,
    stub: usize,
    cnt_reg: u8,
    step: &[u8],
    total_len: usize,
    avx2: bool,
) -> Option<Vec<u8>> {
    if cnt_reg == 0 || cnt_reg == 4 || step.is_empty() || step.len() > 4 {
        return None;
    }
    let s: u8 = if cnt_reg == 1 { 2 } else { 1 };
    let mut code = Vec::with_capacity(96);
    code.push(0x50 + s); // push scratch
    if avx2 {
        code.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]); // lea rsp, [rsp - 32]
        code.extend([0xc5, 0xfe, 0x7f, 0x04, 0x24]); // vmovdqu [rsp], ymm0
        code.extend([0xc5, 0xfd, 0xef, 0xc0]); // vpxor ymm0, ymm0, ymm0
    }
    code.extend([0x48, 0x89, 0xc0 | s]); // mov scratch, rax
    code.extend([0x48, 0x83, 0xe0 | s, 0xc0]); // and scratch, -64
    let loop_start = code.len();
    if avx2 {
        code.extend([0xc5, 0xfd, 0x7f, s]); // vmovdqa [scratch], ymm0
        code.extend([0xc5, 0xfd, 0x7f, 0x40 | s, 0x20]); // vmovdqa [scratch + 32], ymm0
    } else {
        for k in 0..8 {
            code.extend([0x48, 0xc7, 0x40 | s, k * 8, 0, 0, 0, 0]);
        }
    }
    code.extend([0x48, 0x83, 0xc0 | s, 0x40]); // add scratch, 0x40
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend_from_slice(step);
    let back = loop_start as i64 - (code.len() as i64 + 2);
    code.extend([0x75, i8::try_from(back).ok()? as u8]); // jne .loop
    if avx2 {
        code.extend([0xc5, 0xfe, 0x6f, 0x04, 0x24]); // vmovdqu ymm0, [rsp]
        code.extend([0x48, 0x8d, 0x64, 0x24, 0x20]); // lea rsp, [rsp + 32]
    }
    code.push(0x58 + s); // pop scratch
    let end = stub + code.len();
    code.extend(jump(end, at + total_len)?);
    Some(code)
}

/// Validates Pattern 2 `clzero` loop operands for stub generation, returning `(cur_reg, end_reg)`.
/// Rejects `rsp` (4) for either operand since the stub shifts `rsp` while running.
fn clzero2_regs(before: [u8; 7], after: [u8; 5]) -> Option<(u8, u8)> {
    let (a, b) = decode::decode_clzero_loop2(&before, &after)?;
    (a != 4 && b != 4).then_some((a, b))
}

/// Pattern 2 `clzero` loop (`mov rax, a; add a, 0x40; clzero; cmp a, b; jb|jne -15`) entered at
/// `clzero` (`at`, after the first iteration's `mov` and `add`), as code at `stub` exiting to
/// `at + 8`. Preserves every GPR except `rax` and `a`, `ymm0`, and final `cmp a, b` EFLAGS.
fn clzero_stub2_with(at: usize, stub: usize, before: [u8; 7], after: [u8; 5], avx2: bool) -> Option<Vec<u8>> {
    let (a, b) = clzero2_regs(before, after)?;
    let jcc = after[3]; // 0x72 (jb) or 0x75 (jne)
    let jdone = if jcc == 0x72 { 0x73 } else { 0x74 }; // jae or je
    // Scratch GPR distinct from rax (0), rsp (4), `a`, and `b`: one of rcx (1), rdx (2), rbx (3).
    let s = [1u8, 2, 3].into_iter().find(|&r| r != a && r != b)?;
    let mut code = Vec::with_capacity(96);
    code.push(0x50 + s); // push scratch
    if avx2 {
        code.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]); // lea rsp, [rsp - 32]
        code.extend([0xc5, 0xfe, 0x7f, 0x04, 0x24]); // vmovdqu [rsp], ymm0
        code.extend([0xc5, 0xfd, 0xef, 0xc0]); // vpxor ymm0, ymm0, ymm0
        // Iteration 0: zero line at `rax & -64`, then test `cmp a, b`.
        code.extend([0x48, 0x89, 0xc0 | s]); // mov scratch, rax
        code.extend([0x48, 0x83, 0xe0 | s, 0xc0]); // and scratch, -64
        code.extend([0xc5, 0xfd, 0x7f, s]); // vmovdqa [scratch], ymm0
        code.extend([0xc5, 0xfd, 0x7f, 0x40 | s, 0x20]); // vmovdqa [scratch + 32], ymm0
        code.extend(&after[0..3]); // cmp a, b
        let jdone_pos = code.len();
        code.extend([jdone, 0x00]); // jae/je .done (patched below)
        // Remaining iterations: `scratch` tracks `a & -64` via `add scratch, 0x40`;
        // `mov rax, a` is hoisted out of the loop and reconstructed once on exit via
        // `lea rax, [a - 0x40]` (which leaves EFLAGS untouched).
        code.extend([0x48 | ((a >> 3) << 2), 0x89, 0xc0 | ((a & 7) << 3) | s]); // mov scratch, a
        code.extend([0x48, 0x83, 0xe0 | s, 0xc0]); // and scratch, -64
        let loop_start = code.len();
        code.extend(&before[3..7]); // add a, 0x40
        code.extend([0xc5, 0xfd, 0x7f, s]); // vmovdqa [scratch], ymm0
        code.extend([0xc5, 0xfd, 0x7f, 0x40 | s, 0x20]); // vmovdqa [scratch + 32], ymm0
        code.extend([0x48, 0x83, 0xc0 | s, 0x40]); // add scratch, 0x40
        code.extend(&after[0..3]); // cmp a, b
        let back = loop_start as i64 - (code.len() as i64 + 2);
        code.extend([jcc, i8::try_from(back).ok()? as u8]); // jb/jne .loop
        // Reconstruct `rax = a - 0x40` without modifying EFLAGS (SIB 0x24 required for r12).
        code.extend([0x48 | (a >> 3), 0x8d, 0x40 | (a & 7)]);
        if (a & 7) == 4 {
            code.push(0x24);
        }
        code.push(0xc0); // disp8 = -0x40
        let done_pos = code.len();
        code[jdone_pos + 1] = i8::try_from(done_pos - (jdone_pos + 2)).ok()? as u8;
        // Teardown (preserves EFLAGS from `cmp a, b`).
        code.extend([0xc5, 0xfe, 0x6f, 0x04, 0x24]); // vmovdqu ymm0, [rsp]
        code.extend([0x48, 0x8d, 0x64, 0x24, 0x20]); // lea rsp, [rsp + 32]
    } else {
        let jmp_pos = code.len();
        code.extend([0xeb, 0x00]); // jmp .zero (skips first `mov rax, a; add a, 0x40`)
        let loop_start = code.len();
        code.extend(before); // mov rax, a; add a, 0x40
        let zero_pos = code.len();
        code[jmp_pos + 1] = i8::try_from(zero_pos - (jmp_pos + 2)).ok()? as u8;
        code.extend([0x48, 0x89, 0xc0 | s]); // mov scratch, rax
        code.extend([0x48, 0x83, 0xe0 | s, 0xc0]); // and scratch, -64
        for k in 0..8 {
            code.extend([0x48, 0xc7, 0x40 | s, k * 8, 0, 0, 0, 0]); // mov qword [scratch + 8k], 0
        }
        code.extend(&after[0..3]); // cmp a, b
        let back = loop_start as i64 - (code.len() as i64 + 2);
        code.extend([jcc, i8::try_from(back).ok()? as u8]); // jb/jne .loop
    }
    code.push(0x58 + s); // pop scratch
    let end = stub + code.len();
    code.extend(jump(end, at + 8)?);
    Some(code)
}

fn clzero_stub2(at: usize, stub: usize, before: [u8; 7], after: [u8; 5]) -> Option<Vec<u8>> {
    clzero_stub2_with(at, stub, before, after, std::is_x86_feature_detected!("avx2"))
}

/// Emits legacy SSE2 `op xmm(reg), xmm(rm)` with optional REX (`pref` is `0x66` or `0xF3`).
fn emit_sse_rr(code: &mut Vec<u8>, pref: u8, op: u8, reg: u8, rm: u8) {
    code.push(pref);
    let rex = 0x40 | ((reg >> 3) << 2) | (rm >> 3);
    if rex != 0x40 {
        code.push(rex);
    }
    code.extend([0x0f, op, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
}

/// Emits legacy SSE2 `psllq`/`psrlq xmm(dst), imm8` (`subop = 6` for `psllq`, `2` for `psrlq`).
fn emit_sse_shift_q(code: &mut Vec<u8>, subop: u8, dst: u8, shift: u8) {
    code.push(0x66);
    if dst >= 8 {
        code.push(0x41);
    }
    code.extend([0x0f, 0x73, 0xc0 | (subop << 3) | (dst & 7), shift]);
}

/// Pure-SSE2 stub for SSE4a `extrq`/`insertq` (both immediate and register forms).
/// Preserves all GPRs, EFLAGS, stack pointer, source XMM, and upper YMM[255:128] bits.
fn sse4a_stub(at: usize, insn_len: usize, stub: usize, what: ConsoleOnly) -> Option<Vec<u8>> {
    if insn_len < 5 {
        return None;
    }
    match what {
        ConsoleOnly::Extrq { dst, src: None, len, idx } => {
            // Immediate extrq: zero GPRs, zero EFLAGS, zero stack, zero memory.
            let dst = dst & 15;
            let n = match len & 63 {
                0 => 64u8,
                v => v,
            };
            let idx = idx & 63;
            let mut code = Vec::with_capacity(28);
            // movq xmm_dst, xmm_dst -> zeroes bits 127:64, keeps low 64 bits and YMM[255:128].
            emit_sse_rr(&mut code, 0xf3, 0x7e, dst, dst);
            if n < 64 && u16::from(idx) + u16::from(n) <= 64 {
                let left = 64 - (idx + n);
                let right = 64 - n;
                if left > 0 {
                    emit_sse_shift_q(&mut code, 6, dst, left); // psllq
                }
                emit_sse_shift_q(&mut code, 2, dst, right); // psrlq
            } else if idx > 0 {
                // n == 64, or idx + n > 64 (masking by (1 << n) - 1 is a no-op after >> idx).
                emit_sse_shift_q(&mut code, 2, dst, idx); // psrlq
            }
            let end = stub + code.len();
            code.extend(jump(end, at + insn_len)?);
            Some(code)
        }
        ConsoleOnly::Insertq { dst, src, reg: false, len, idx } => {
            // Immediate insertq: pure legacy SSE2, zero GPRs (except balanced rsp), zero EFLAGS.
            let (dst, src) = (dst & 15, src & 15);
            let n = match len & 63 {
                0 => 64u32,
                v => u32::from(v),
            };
            let idx = u32::from(idx & 63);
            let ones = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
            let mask = ones.checked_shl(idx).unwrap_or(0);
            let mut code = Vec::with_capacity(96);
            if mask == u64::MAX {
                // Full 64-bit replacement (len == 64, idx == 0): movq xmm_dst, xmm_src.
                emit_sse_rr(&mut code, 0xf3, 0x7e, dst, src);
                let end = stub + code.len();
                code.extend(jump(end, at + insn_len)?);
                return Some(code);
            }
            // Pick two low scratch XMM registers (0..=3) distinct from `dst` and `src`.
            let mut scratch = [0u8; 2];
            let mut found = 0usize;
            for r in 0..4u8 {
                if r != dst && r != src {
                    scratch[found] = r;
                    found += 1;
                    if found == 2 {
                        break;
                    }
                }
            }
            let (t1, t2) = (scratch[0], scratch[1]);
            // lea rsp, [rsp - 32] (no EFLAGS change, Windows x64 has no red zone)
            code.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]);
            // movdqu [rsp], t1; movdqu [rsp + 16], t2
            code.extend([0xf3, 0x0f, 0x7f, (t1 << 3) | 4, 0x24]);
            code.extend([0xf3, 0x0f, 0x7f, 0x40 | (t2 << 3) | 4, 0x24, 0x10]);
            // movq t1, xmm_src; [psllq t1, idx]
            emit_sse_rr(&mut code, 0xf3, 0x7e, t1, src);
            if idx > 0 {
                emit_sse_shift_q(&mut code, 6, t1, idx as u8);
            }
            // movq t2, [rip + disp32_mask] (t2 in 0..4, no REX needed)
            code.extend([0xf3, 0x0f, 0x7e, (t2 << 3) | 5]);
            let disp_pos = code.len();
            code.extend([0, 0, 0, 0]);
            let rip_after_load = code.len();
            // pand t1, t2 -> (src << idx) & mask
            emit_sse_rr(&mut code, 0x66, 0xdb, t1, t2);
            // movq xmm_dst, xmm_dst -> clears dst.high
            emit_sse_rr(&mut code, 0xf3, 0x7e, dst, dst);
            // pandn t2, xmm_dst -> (~mask) & dst.low (high stays 0)
            emit_sse_rr(&mut code, 0x66, 0xdf, t2, dst);
            // por t2, t1
            emit_sse_rr(&mut code, 0x66, 0xeb, t2, t1);
            // movq xmm_dst, t2
            emit_sse_rr(&mut code, 0xf3, 0x7e, dst, t2);
            // Restore t1, t2 and rsp
            code.extend([0xf3, 0x0f, 0x6f, (t1 << 3) | 4, 0x24]);
            code.extend([0xf3, 0x0f, 0x6f, 0x40 | (t2 << 3) | 4, 0x24, 0x10]);
            code.extend([0x48, 0x8d, 0x64, 0x24, 0x20]); // lea rsp, [rsp + 32]
            let end = stub + code.len();
            code.extend(jump(end, at + insn_len)?);
            let const_pos = code.len();
            let disp = i32::try_from(const_pos as i64 - rip_after_load as i64).ok()?;
            code[disp_pos..disp_pos + 4].copy_from_slice(&disp.to_le_bytes());
            code.extend(mask.to_le_bytes());
            Some(code)
        }
        ConsoleOnly::Extrq { dst, src: Some(src), .. } => {
            // Register extrq xmm_dst, xmm_src: saves rax, rcx, rdx, eflags; preserves YMM[255:128].
            let (dst, src) = (dst & 15, src & 15);
            let mut code = Vec::with_capacity(80);
            code.extend([0x50, 0x51, 0x52, 0x9c]); // push rax, rcx, rdx, fq
            // movq rdx, xmm_src (66 [48|4C] 0F 7E modrm(reg=src, rm=2))
            code.extend([0x66, 0x48 | ((src >> 3) << 2), 0x0f, 0x7e, 0xc0 | ((src & 7) << 3) | 2]);
            // movq rax, xmm_dst (66 [48|4C] 0F 7E modrm(reg=dst, rm=0))
            code.extend([0x66, 0x48 | ((dst >> 3) << 2), 0x0f, 0x7e, 0xc0 | ((dst & 7) << 3)]);
            code.extend([0x89, 0xd1]); // mov ecx, edx
            code.extend([0xc1, 0xe9, 0x08]); // shr ecx, 8
            code.extend([0x83, 0xe1, 0x3f]); // and ecx, 63
            code.extend([0x48, 0xd3, 0xe8]); // shr rax, cl
            code.extend([0x89, 0xd1]); // mov ecx, edx
            code.extend([0x83, 0xe1, 0x3f]); // and ecx, 63
            let jz_pos = code.len();
            code.extend([0x74, 0x00]); // jz .no_mask
            code.extend([0xba, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
            code.extend([0x48, 0xd3, 0xe2]); // shl rdx, cl
            code.extend([0x48, 0xff, 0xca]); // dec rdx
            code.extend([0x48, 0x21, 0xd0]); // and rax, rdx
            let no_mask = code.len();
            code[jz_pos + 1] = i8::try_from(no_mask - (jz_pos + 2)).ok()? as u8;
            // movq xmm_dst, rax (66 [48|4C] 0F 6E modrm(reg=dst, rm=0))
            code.extend([0x66, 0x48 | ((dst >> 3) << 2), 0x0f, 0x6e, 0xc0 | ((dst & 7) << 3)]);
            code.extend([0x9d, 0x5a, 0x59, 0x58]); // popfq, pop rdx, rcx, rax
            let end = stub + code.len();
            code.extend(jump(end, at + insn_len)?);
            Some(code)
        }
        ConsoleOnly::Insertq { dst, src, reg: true, .. } => {
            // Register insertq xmm_dst, xmm_src: saves rax, rcx, rdx, r8, r9, eflags; preserves YMM[255:128].
            let (dst, src) = (dst & 15, src & 15);
            let mut code = Vec::with_capacity(128);
            code.extend([0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x9c]); // push rax, rcx, rdx, r8, r9, fq
            code.extend([0x48, 0x8d, 0x64, 0x24, 0xf0]); // lea rsp, [rsp - 16]
            // movdqu [rsp], xmm_src
            code.push(0xf3);
            if src >= 8 {
                code.push(0x44);
            }
            code.extend([0x0f, 0x7f, ((src & 7) << 3) | 4, 0x24]);
            code.extend([0x4c, 0x8b, 0x04, 0x24]); // mov r8, [rsp] (src.low)
            code.extend([0x4c, 0x8b, 0x4c, 0x24, 0x08]); // mov r9, [rsp + 8] (src.high = ctrl)
            code.extend([0x48, 0x8d, 0x64, 0x24, 0x10]); // lea rsp, [rsp + 16]
            // movq rax, xmm_dst
            code.extend([0x66, 0x48 | ((dst >> 3) << 2), 0x0f, 0x7e, 0xc0 | ((dst & 7) << 3)]);
            code.extend([0x48, 0xc7, 0xc2, 0xff, 0xff, 0xff, 0xff]); // mov rdx, -1
            code.extend([0x44, 0x89, 0xc9]); // mov ecx, r9d
            code.extend([0x83, 0xe1, 0x3f]); // and ecx, 63
            let jz_pos = code.len();
            code.extend([0x74, 0x00]); // jz .ones_full
            code.extend([0xba, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
            code.extend([0x48, 0xd3, 0xe2]); // shl rdx, cl
            code.extend([0x48, 0xff, 0xca]); // dec rdx
            let ones_full = code.len();
            code[jz_pos + 1] = i8::try_from(ones_full - (jz_pos + 2)).ok()? as u8;
            code.extend([0x44, 0x89, 0xc9]); // mov ecx, r9d
            code.extend([0xc1, 0xe9, 0x08]); // shr ecx, 8
            code.extend([0x83, 0xe1, 0x3f]); // and ecx, 63
            code.extend([0x48, 0xd3, 0xe2]); // shl rdx, cl -> mask
            code.extend([0x49, 0xd3, 0xe0]); // shl r8, cl -> src.low << idx
            code.extend([0x49, 0x21, 0xd0]); // and r8, rdx -> (src.low << idx) & mask
            code.extend([0x48, 0xf7, 0xd2]); // not rdx -> !mask
            code.extend([0x48, 0x21, 0xd0]); // and rax, rdx -> dst.low & !mask
            code.extend([0x4c, 0x09, 0xc0]); // or rax, r8
            // movq xmm_dst, rax (low = rax, high = 0)
            code.extend([0x66, 0x48 | ((dst >> 3) << 2), 0x0f, 0x6e, 0xc0 | ((dst & 7) << 3)]);
            code.extend([0x9d, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]); // popfq, pop r9, r8, rdx, rcx, rax
            let end = stub + code.len();
            code.extend(jump(end, at + insn_len)?);
            Some(code)
        }
        _ => None,
    }
}

/// Slabs for runtime [`install_stub`]s near each code region: `(base, bytes_used)`.
static STUBS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
pub(crate) const STUBS_LEN: usize = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at`.
pub(crate) fn near(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find_map(|place| {
        // SAFETY: reserves free memory at that address or fails.
        let got = unsafe { VirtualAlloc(place as *const _, STUBS_LEN, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        (got != 0).then_some(got)
    })
}

/// Load-time patcher for one mapped PE image (called before any thread runs the image).
/// Allocates `near()` slabs for stubs, patches all `clzero` loops (zero alignment restriction)
/// plus `.pdata`-verified `monitorx`/`mwaitx`/`rdpru`/`extrq`/`insertq` sites, and seals slabs
/// to `PAGE_EXECUTE_READ` when finished.
pub(crate) struct ImagePatcher {
    base: usize,
    pdata: Vec<(u32, u32)>,
    slabs: Vec<(usize, usize)>,
    avx2: bool,
    clzero_loops: usize,
    waits: usize,
    rdpru: usize,
    sse4a: usize,
}

impl ImagePatcher {
    /// Creates a load-time patcher for the mapped image at `base` described by `info`.
    ///
    /// # Safety
    /// `base..base + info.size_of_image` must be a mapped PE32+ image not yet executing.
    pub(crate) unsafe fn new(base: usize, info: &ImageInfo) -> Self {
        // SAFETY: forwarded from caller.
        let pdata = unsafe { read_pdata_ranges(base, info) };
        Self {
            base,
            pdata,
            slabs: Vec::new(),
            avx2: std::is_x86_feature_detected!("avx2"),
            clzero_loops: 0,
            waits: 0,
            rdpru: 0,
            sse4a: 0,
        }
    }

    fn alloc_stub(&mut self, at: usize, build: impl Fn(usize) -> Option<Vec<u8>>) -> Option<[u8; 5]> {
        for idx in 0..self.slabs.len() {
            let (place, used) = self.slabs[idx];
            if used >= STUBS_LEN {
                continue;
            }
            let stub = place + used;
            let Some(jmp) = jump(at, stub) else {
                continue;
            };
            let Some(body) = build(stub) else {
                continue;
            };
            if used + body.len() <= STUBS_LEN {
                // SAFETY: `stub..stub + body.len()` is inside our writable load-time slab.
                unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len()) };
                self.slabs[idx].1 += body.len().next_multiple_of(16);
                return Some(jmp);
            }
        }
        let place = near(at)?;
        let Some((jmp, body)) = jump(at, place).zip(build(place)).filter(|(_, b)| b.len() <= STUBS_LEN) else {
            // SAFETY: `place` was just allocated by `near(at)` and never published.
            unsafe {
                let _ = windows_sys::Win32::System::Memory::VirtualFree(
                    place as *mut _,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                );
            }
            return None;
        };
        // SAFETY: `place..place + body.len()` lies inside our newly allocated writable slab.
        unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), place as *mut u8, body.len()) };
        self.slabs.push((place, body.len().next_multiple_of(16)));
        Some(jmp)
    }

    /// Patches one already-writable executable section `[sec_rva .. sec_rva + code.len())`.
    pub(crate) fn patch_section(&mut self, sec_rva: u32, code: &mut [u8]) {
        if !patches_load_time() || code.is_empty() {
            return;
        }
        let sec_base = self.base + sec_rva as usize;
        let avx2 = self.avx2;

        // Pass 1: Long-pattern direct scan for `clzero` loops (Pattern 1, Pattern 2, Countdown).
        // Zero 16-byte alignment restrictions; also catches leaf functions without `.pdata`.
        if patches_clzero() && code.len() >= 11 {
            let mut i = 0usize;
            while i + 3 <= code.len() {
                if code[i] == 0x0f && code[i + 1] == 0x01 && code[i + 2] == 0xfc {
                    let has_p67 = i > 0 && code[i - 1] == 0x67;
                    let at = sec_base + i;
                    // Pattern 1 (12B): clzero; add rax, 0x40; cmp rax, reg [39|3B]; jb|jne -12
                    if !has_p67
                        && let Some((_, jcc)) = decode::decode_clzero_loop1(&code[i..])
                    {
                        let cmp = [code[i + 7], code[i + 8], code[i + 9]];
                        if let Some(jmp) = self.alloc_stub(at, |stub| clzero_stub_jcc_with(at, stub, cmp, jcc, avx2)) {
                            code[i..i + 5].copy_from_slice(&jmp);
                            code[i + 5..i + 12].fill(0x90);
                            self.clzero_loops += 1;
                            i += 12;
                            continue;
                        }
                    }
                    // Pattern 2 (15B centered at `clzero`): mov rax, a; add a, 0x40; clzero; cmp a, b; jb|jne -15
                    if i >= 7 && i + 8 <= code.len() {
                        let before: [u8; 7] = code[i - 7..i].try_into().unwrap();
                        let after: [u8; 5] = code[i + 3..i + 8].try_into().unwrap();
                        if clzero2_regs(before, after).is_some()
                            && let Some(jmp) = self.alloc_stub(at, |stub| clzero_stub2_with(at, stub, before, after, avx2))
                        {
                            code[i..i + 5].copy_from_slice(&jmp);
                            code[i + 5..i + 8].fill(0x90);
                            self.clzero_loops += 1;
                            i += 8;
                            continue;
                        }
                    }
                    // Countdown loop (11..=13B): clzero; add rax, 0x40; dec|sub|add r; jne top
                    if !has_p67
                        && let Some((cnt_reg, step_len, total)) = decode::decode_clzero_countdown(&code[i..])
                    {
                        let mut step = [0u8; 4];
                        step[..step_len].copy_from_slice(&code[i + 7..i + 7 + step_len]);
                        if let Some(jmp) =
                            self.alloc_stub(at, |stub| clzero_countdown_stub_with(at, stub, cnt_reg, &step[..step_len], total, avx2))
                        {
                            code[i..i + 5].copy_from_slice(&jmp);
                            code[i + 5..i + total].fill(0x90);
                            self.clzero_loops += 1;
                            i += total;
                            continue;
                        }
                    }
                    i += 3;
                } else {
                    i += 1;
                }
            }
        }

        // Pass 2: `.pdata`-guided exact instruction-boundary scan for 3B waits/rdpru and SSE4a.
        let do_waits = patches_waits();
        let do_rdpru = patches_rdpru();
        let do_sse4a = patches_sse4a();
        if !(do_waits || do_rdpru || do_sse4a) {
            return;
        }
        let sec_end = sec_rva.saturating_add(code.len().min(u32::MAX as usize) as u32);
        // Copy indices out of `self.pdata` range by index so `self.alloc_stub` can borrow `&mut self`.
        for idx in 0..self.pdata.len() {
            let (begin_rva, end_rva) = self.pdata[idx];
            if begin_rva < sec_rva || end_rva > sec_end || begin_rva >= end_rva {
                continue;
            }
            let mut pos = (begin_rva - sec_rva) as usize;
            let end = (end_rva - sec_rva) as usize;
            let mut ecx_ok = false;
            while pos < end {
                let Some(len) = decode::insn_len(&code[pos..end]) else {
                    // Stop cleanly on any invalid/unrecognized opcode (e.g. inline data).
                    break;
                };
                let insn = &code[pos..pos + len];
                if len == 3 && insn == [0x0f, 0x01, 0xfa] {
                    if do_waits {
                        code[pos..pos + 3].copy_from_slice(&[0x0f, 0x1f, 0x00]);
                        self.waits += 1;
                    }
                    ecx_ok = false;
                } else if len == 3 && insn == [0x0f, 0x01, 0xfb] {
                    if do_waits {
                        code[pos..pos + 3].copy_from_slice(&[0xf3, 0x90, 0x90]);
                        self.waits += 1;
                    }
                    ecx_ok = false;
                } else if len == 3 && insn == [0x0f, 0x01, 0xfd] {
                    if do_rdpru && ecx_ok {
                        code[pos..pos + 3].copy_from_slice(&[0x0f, 0x31, 0x90]);
                        self.rdpru += 1;
                    }
                    ecx_ok = false;
                } else if do_sse4a
                    && len >= 5
                    && matches!(insn[0], 0x66 | 0xf2 | 0xf3 | 0x67 | 0x40..=0x4f)
                    && let Some((what @ (ConsoleOnly::Extrq { .. } | ConsoleOnly::Insertq { .. }), dlen)) =
                        decode::decode(insn)
                    && dlen == len
                {
                    let at = sec_base + pos;
                    if let Some(jmp) = self.alloc_stub(at, |stub| sse4a_stub(at, len, stub, what)) {
                        code[pos..pos + 5].copy_from_slice(&jmp);
                        code[pos + 5..pos + len].fill(0x90);
                        self.sse4a += 1;
                    }
                    ecx_ok = false;
                } else if sets_ecx_0_or_1(insn) {
                    ecx_ok = true;
                } else if !is_nop_or_fence(insn) {
                    ecx_ok = false;
                }
                pos += len;
            }
        }
    }

    /// Seals all allocated load-time stub slabs to `PAGE_EXECUTE_READ` and logs a summary.
    pub(crate) fn finish(self) {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        for &(place, _) in &self.slabs {
            let mut old = 0u32;
            // SAFETY: our own load-time slab of `STUBS_LEN` bytes, sealing RX before execution.
            unsafe {
                let _ = VirtualProtect(place as *const _, STUBS_LEN, PAGE_EXECUTE_READ, &mut old);
                let _ = FlushInstructionCache(GetCurrentProcess(), place as *const _, STUBS_LEN);
            }
        }
        let total = self.clzero_loops + self.waits + self.rdpru + self.sse4a;
        if total > 0 {
            tracing::info!(
                base = format_args!("{:#x}", self.base),
                clzero_loops = self.clzero_loops,
                waits = self.waits,
                rdpru = self.rdpru,
                sse4a = self.sse4a,
                slabs = self.slabs.len(),
                "load-time patched console-only instructions"
            );
        }
    }
}

/// Whether `insn` sets `ecx` to `0` or `1` (`xor ecx, ecx`, `xor rcx, rcx`, `mov ecx, 0|1`).
fn sets_ecx_0_or_1(insn: &[u8]) -> bool {
    matches!(
        insn,
        [0x31, 0xc9]
            | [0x33, 0xc9]
            | [0x48, 0x31, 0xc9]
            | [0x48, 0x33, 0xc9]
            | [0xb9, 0x00, 0x00, 0x00, 0x00]
            | [0xb9, 0x01, 0x00, 0x00, 0x00]
    )
}

/// Whether `insn` is a pure NOP or memory fence that preserves `ecx` and cannot branch.
fn is_nop_or_fence(insn: &[u8]) -> bool {
    matches!(insn, [0x90] | [0x66, 0x90] | [0x0f, 0xae, 0xe8] | [0x0f, 0xae, 0xf0])
        || (insn.len() >= 3 && insn[0] == 0x0f && insn[1] == 0x1f)
}

/// Checks if the 7 bytes immediately before `rdpru` end with `xor ecx, ecx` or `mov ecx, 0|1`.
fn preceded_by_const_ecx01(before: &[u8; 7]) -> bool {
    sets_ecx_0_or_1(&before[5..7]) || sets_ecx_0_or_1(&before[4..7]) || sets_ecx_0_or_1(&before[2..7])
}

/// Reads `(BeginAddress, EndAddress)` ranges from the mapped image's PE `EXCEPTION` (`.pdata`) directory.
///
/// # Safety
/// `base..base + info.size_of_image` must be a mapped PE32+ image.
unsafe fn read_pdata_ranges(base: usize, info: &ImageInfo) -> Vec<(u32, u32)> {
    let image_len = info.size_of_image as usize;
    if !info.has_exception_table || image_len < 0x100 {
        return Vec::new();
    }
    // SAFETY: mapped PE headers within `base..base + image_len`.
    let hdr = unsafe { std::slice::from_raw_parts(base as *const u8, image_len.min(0x4000)) };
    let Some(dd_off) = layout::data_directory_offset(hdr, layout::dir::EXCEPTION) else {
        return Vec::new();
    };
    let (Some(rva), Some(size)) = (layout::read_u32(hdr, dd_off), layout::read_u32(hdr, dd_off + 4)) else {
        return Vec::new();
    };
    let (rva, size) = (rva as usize, size as usize);
    if rva == 0 || size < 12 || rva.checked_add(size).is_none_or(|e| e > image_len) {
        return Vec::new();
    }
    // SAFETY: `.pdata` table lies completely within `base..base + image_len`.
    let table = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, size) };
    let mut ranges = Vec::with_capacity(size / 12);
    let mut last_end = 0u32;
    for entry in table.chunks_exact(12) {
        let begin = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let end = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
        if begin < end && end <= info.size_of_image && begin >= last_end {
            ranges.push((begin, end));
            last_end = end;
        }
    }
    ranges
}

/// Load-time patches AMD/console-only instructions in every executable section of the mapped
/// image at `base` (described by `info`) before any title thread executes it.
pub fn patch_image(base: usize, info: &ImageInfo) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if !patches_load_time() || base == 0 {
        return;
    }
    // SAFETY: `base` is the newly mapped image `info` describes, not yet running.
    let mut patcher = unsafe { ImagePatcher::new(base, info) };
    let image_len = info.size_of_image as usize;
    for section in info.sections.iter().filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0) {
        let rva = section.rva as usize;
        let raw_len = if section.virtual_size != 0 { section.virtual_size } else { section.file_size } as usize;
        let len = raw_len.min(image_len.saturating_sub(rva));
        if len == 0 {
            continue;
        }
        let start = base + rva;
        let mut old = 0u32;
        // SAFETY: executable section of the mapped image, made RWX once and restored.
        unsafe {
            if VirtualProtect(start as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                continue;
            }
            let code = std::slice::from_raw_parts_mut(start as *mut u8, len);
            patcher.patch_section(section.rva, code);
            let _ = VirtualProtect(start as *const _, len, old, &mut old);
            let _ = FlushInstructionCache(GetCurrentProcess(), start as *const _, len);
        }
    }
    patcher.finish();
}

/// Finds or allocates a slab within `jmp rel32` reach of `at`, copies the stub produced by
/// `build(stub_addr)`, and atomically patches `was` at `at` with the jump. Only advances a
/// slab's used byte count if `patch` succeeds.
///
/// # Safety
/// `at` is in mapped code that stays mapped, and the stub built by `build` does for it what
/// the loop starting at `at` does.
unsafe fn install_stub(at: usize, was: [u8; 5], build: impl Fn(usize) -> Option<Vec<u8>>) -> bool {
    if (at & 15) + 5 > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    let mut chosen = None;
    for (idx, &(place, used)) in stubs.iter().enumerate() {
        if used >= STUBS_LEN {
            continue;
        }
        let stub = place + used;
        let Some(jmp) = jump(at, stub) else {
            continue;
        };
        let Some(body) = build(stub) else {
            continue;
        };
        if used + body.len() <= STUBS_LEN {
            chosen = Some((idx, stub, body, jmp));
            break;
        }
    }
    let (idx, stub, body, jmp) = match chosen {
        Some(c) => c,
        None => {
            let Some(place) = near(at) else {
                return false;
            };
            let Some((jmp, body)) = jump(at, place).zip(build(place)).filter(|(_, b)| b.len() <= STUBS_LEN) else {
                // SAFETY: `place` was just allocated by `near(at)` and never published.
                unsafe {
                    let _ = windows_sys::Win32::System::Memory::VirtualFree(
                        place as *mut _,
                        0,
                        windows_sys::Win32::System::Memory::MEM_RELEASE,
                    );
                }
                return false;
            };
            let idx = stubs.len();
            stubs.push((place, 0));
            (idx, place, body, jmp)
        }
    };
    // SAFETY: `stub..stub + body.len()` lies inside our slab under `STUBS` and nothing jumps
    // there yet; `at` is mapped code that stays mapped (caller's contract).
    let patched = unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        patch(at, was, jmp)
    };
    if patched {
        stubs[idx].1 += body.len().next_multiple_of(16);
    }
    patched
}

/// Replaces the Pattern 1 `clzero` loop at `at`, whose 12 bytes are `code`: whether it did.
///
/// No thread is ever inside the loop's other instructions (the emulation does the whole loop
/// in one), so the five bytes of the jump may take the place of two of them.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_clzero(at: usize, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, jcc @ (0x72 | 0x75), 0xf4] = code else {
        return false;
    };
    let cmp = [x, y, z];
    if clzero_end_reg(cmp).is_none() {
        return false;
    }
    // SAFETY: forwarded from caller.
    unsafe { install_stub(at, [a, b, c, d, e], |stub| clzero_stub_jcc(at, stub, cmp, jcc)) }
}

/// Replaces the 8 bytes at `at` (`clzero [3B] + cmp a, b [3B] + jb -15 [2B]`) of a Pattern 2
/// `clzero` loop with a jump to an equivalent stub: whether it did.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_clzero2(at: usize, before: [u8; 7], after: [u8; 5]) -> bool {
    if clzero2_regs(before, after).is_none() {
        return false;
    }
    let was = [0x0f, 0x01, 0xfc, after[0], after[1]];
    // SAFETY: forwarded from caller.
    unsafe { install_stub(at, was, |stub| clzero_stub2(at, stub, before, after)) }
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at` replaced; `None`
/// where they do not all lie in those 16. (16 and not 8: the title's busiest one lies over the
/// end of its 8 and took 28,000 exceptions a second, run cpu-6.)
fn with_patch(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// One thread at a time changes code: a second one would take the first one's loosened
/// protection for the page's own.
static PATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Code changed at run time, `start..end`: a thread that faulted there before the change finds
/// the new bytes in its handler ([`patched_meanwhile`]).
static PATCHED: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Notes `at..at + len` as changed. The caller holds `PATCHING`, so a thread waiting for it in
/// [`patched_meanwhile`] finds the note.
fn note_patched(at: usize, len: usize) {
    let mut p = PATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if !p.contains(&(at, at + len)) {
        p.push((at, at + len));
    }
}

/// The instruction at `rip` faulted but is no longer one of the console's: another thread
/// replaced it (by a jump to a stub, or by plain instructions) between this thread's fault and
/// this handler, as when two threads reach a place for the first time together. Run again, it
/// runs the replacement. Only where code was replaced, and once per thread and place, so an
/// instruction that faults for another reason still reaches the crash report as before.
fn patched_meanwhile(rip: usize) -> i32 {
    thread_local! {
        static AGAIN: Cell<usize> = const { Cell::new(0) };
    }
    // Waits for a replacement under way to be noted.
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let replaced = PATCHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(start, end)| start < rip.saturating_add(16) && rip < end);
    if !replaced || AGAIN.with(|a| a.replace(rip)) == rip {
        return 0;
    }
    CONTINUE_EXECUTION
}

/// Replaces the bytes at `at`, which are `was`, by `patch`, in one store that other threads
/// see whole: whether they are replaced now (not where they cross 16 aligned bytes, or the page
/// cannot be written).
///
/// # Safety
/// `at` is in code that stays mapped, and `patch` does for it what `was` does.
unsafe fn patch<const N: usize>(at: usize, was: [u8; N], patch: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if (at & 15) + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + N;
    let mut old = 0u32;
    // SAFETY: the aligned 16 bytes around the instruction lie in one page of mapped code, made
    // writable for the store and put back; the processor has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // What is there (zeros are replaced by zeros).
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == patch {
                // (Another thread's fault at the same place: done already.)
                break true;
            }
            let Some(new) = (bytes == was).then(|| with_patch(now, at, &patch)).flatten() else {
                break false;
            };
            let there = std::arch::x86_64::cmpxchg16b(word, now, new, SeqCst, SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        if done {
            note_patched(at, N);
        }
        done
    }
}

/// Diagnostics: how often each place in the title's code raises one of these exceptions, the
/// busiest logged every five seconds.
#[cfg(feature = "diagnostics")]
mod sites {
    use super::{AtomicU64, Relaxed};
    use std::sync::atomic::AtomicUsize;

    /// Address, what is there (an index into [`NAMES`]), exceptions since the last line.
    static SITES: [(AtomicUsize, AtomicUsize, AtomicU64); 512] =
        [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 512];
    const NAMES: [&str; 8] = ["other", "clwb", "monitorx", "mwaitx", "clzero", "clzero loop", "rdpru", "extrq/insertq"];
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static PATCHED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn patched() {
        PATCHED.fetch_add(1, Relaxed);
    }

    pub(super) fn count(at: usize, what: super::ConsoleOnly) {
        use super::ConsoleOnly as C;
        let kind = match what {
            C::Clwb => 1,
            C::Monitorx => 2,
            C::Mwaitx => 3,
            C::Clzero => 4,
            C::ClzeroLoop { .. } | C::ClzeroLoop2 { .. } => 5,
            C::Rdpru => 6,
            C::Extrq { .. } | C::Insertq { .. } => 7,
            _ => 0,
        };
        let mut i = (at ^ at >> 9) % SITES.len();
        for _ in 0..8 {
            let s = &SITES[i];
            let there = s.0.compare_exchange(0, at, Relaxed, Relaxed).unwrap_or_else(|there| there);
            if there == 0 || there == at {
                s.1.store(kind, Relaxed);
                s.2.fetch_add(1, Relaxed);
                break;
            }
            i = (i + 1) % SITES.len();
        }
        // Now and then: is a line due? Never waited for.
        if let Ok(mut last) = LAST.try_lock() {
            let since = *last.get_or_insert_with(std::time::Instant::now);
            if since.elapsed().as_secs() >= 5 {
                let s = since.elapsed().as_secs_f64();
                *last = Some(std::time::Instant::now());
                drop(last);
                line(s);
            }
        }
    }

    fn line(seconds: f64) {
        let mut all: Vec<(u64, usize, usize)> =
            SITES.iter().map(|s| (s.2.swap(0, Relaxed), s.0.load(Relaxed), s.1.load(Relaxed))).filter(|s| s.0 > 0).collect();
        all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let mut kinds = [0u64; NAMES.len()];
        for s in &all {
            kinds[s.2] += s.0;
        }
        let kinds: Vec<String> = NAMES
            .iter()
            .zip(kinds)
            .filter(|(_, n)| *n > 0)
            .map(|(name, n)| format!("{name} {:.0}", n as f64 / seconds))
            .collect();
        let top: Vec<String> =
            all.iter().take(8).map(|s| format!("{:#x} {} {:.0}", s.1, NAMES[s.2], s.0 as f64 / seconds)).collect();
        tracing::info!(
            "console CPU instructions that fault, a second: {}; places replaced so far: {}; the busiest places: {}",
            kinds.join(", "),
            PATCHED.load(Relaxed),
            top.join(", ")
        );
    }
}

fn readable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let Some(end) = va.checked_add(bytes) else {
        return false;
    };
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
        && (m.BaseAddress as usize).saturating_add(m.RegionSize) >= end
}

fn writable(va: usize, bytes: usize) -> bool {
    va.checked_add(bytes).is_some_and(|end| writable_to(va, end) == Some(end))
}

/// Where the committed, writable memory that `va` lies in ends, at most `end`; None if `va`
/// is not in such memory. A region found is remembered ([`remembers`]).
/// shortcut: a remembered region that was freed or protected since is written all the same
/// for up to [`ANSWERS`] answers: the write then faults inside the handler, which the guard
/// on view memory opens as it does any write, and which is a crash otherwise (as the
/// unchecked single-line emulation behind this one already is).
fn writable_to(va: usize, end: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery};
    let remember = remembers();
    if remember && let Some(to) = WRITABLE.with(|w| w.borrow_mut().lookup(va)) {
        return Some(to.min(end));
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || m.State != MEM_COMMIT || m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 {
        return None;
    }
    let (from, to) = (m.BaseAddress as usize, (m.BaseAddress as usize).saturating_add(m.RegionSize));
    if remember {
        WRITABLE.with(|w| w.borrow_mut().insert(va, from, to));
    }
    Some(to.min(end))
}

/// How many bytes starting at `rip` (up to 16) are readable.
///
/// The CPU just fetched the faulting instruction at `rip`, so all bytes up to the end of
/// `rip`'s 4 KiB page are readable without asking Windows (`VirtualQuery`). Only addresses
/// within 15 bytes of a page boundary query the next page (cached in `CODE`).
fn readable_code_len(rip: usize) -> usize {
    let page_room = (0x1000 - (rip & 0xfff)).min(16);
    if page_room == 16 {
        return 16;
    }
    let remember = remembers();
    let known = if remember { CODE.with(Cell::get) } else { [(0, 0); 8] };
    if let Some(&(_, n)) = known.iter().find(|&&(at, n)| at == rip && n > 0) {
        return n;
    }
    let next_bytes = 16 - page_room;
    let n = if let Some(next_page) = rip.checked_add(page_room)
        && readable(next_page, next_bytes)
    {
        16
    } else {
        page_room
    };
    if remember {
        let mut known = known;
        known.rotate_right(1);
        known[0] = (rip, n);
        CODE.with(|c| c.set(known));
    }
    n
}

/// Reads the 7 bytes immediately preceding `rip` if readable, skipping `VirtualQuery` when
/// they lie inside `rip`'s own 4 KiB page and reusing the `CODE` TLS cache for prior pages.
///
/// # Safety
/// `rip`'s 4 KiB page is readable (the CPU just fetched the faulting instruction there).
unsafe fn read_before_7(rip: usize) -> Option<[u8; 7]> {
    let start = rip.checked_sub(7)?;
    let page_offset = rip & 0xfff;
    if page_offset < 7 {
        let prev_page = start & !0xfff;
        let remember = remembers();
        let ok = if remember && prev_page != 0 {
            let known = CODE.with(Cell::get);
            if let Some(&(_, state)) = known.iter().find(|&&(at, s)| at == prev_page && s != 0) {
                state == 2
            } else {
                let ok = readable(start, 7 - page_offset);
                let mut known = known;
                known.rotate_right(1);
                known[0] = (prev_page, if ok { 2 } else { 1 });
                CODE.with(|c| c.set(known));
                ok
            }
        } else {
            readable(start, 7 - page_offset)
        };
        if !ok {
            return None;
        }
    }
    // SAFETY: bytes inside `rip`'s page are readable by caller's contract, and any preceding
    // bytes on the prior page were checked with `readable` above.
    Some(unsafe { (start as *const [u8; 7]).read_unaligned() })
}

/// Distinct bit in `SEEN` for each `ConsoleOnly` variant.
fn seen_bit(what: ConsoleOnly) -> u32 {
    match what {
        ConsoleOnly::Clwb => 1,
        ConsoleOnly::Clzero => 1 << 1,
        ConsoleOnly::ClzeroLoop { .. } => 1 << 2,
        ConsoleOnly::ClzeroLoop2 { .. } => 1 << 3,
        ConsoleOnly::Rdpru => 1 << 4,
        ConsoleOnly::Monitorx => 1 << 5,
        ConsoleOnly::Mwaitx => 1 << 6,
        ConsoleOnly::Rdpid(_) => 1 << 7,
        ConsoleOnly::Extrq { .. } => 1 << 8,
        ConsoleOnly::Insertq { .. } => 1 << 9,
        ConsoleOnly::Ud2 => 1 << 10,
    }
}

fn gpr_get(ctx: &CONTEXT, n: u8) -> u64 {
    match n & 15 {
        0 => ctx.Rax,
        1 => ctx.Rcx,
        2 => ctx.Rdx,
        3 => ctx.Rbx,
        4 => ctx.Rsp,
        5 => ctx.Rbp,
        6 => ctx.Rsi,
        7 => ctx.Rdi,
        8 => ctx.R8,
        9 => ctx.R9,
        10 => ctx.R10,
        11 => ctx.R11,
        12 => ctx.R12,
        13 => ctx.R13,
        14 => ctx.R14,
        _ => ctx.R15,
    }
}

fn gpr_mut(ctx: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        _ => &mut ctx.R15,
    }
}

/// An illegal instruction at `ctx.Rip`: a console-only one is emulated and stepped over
/// (`CONTINUE_EXECUTION`); anything else returns 0 (the crash report and the title's handlers
/// see it).
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip as usize;
    if rip == 0 {
        return 0;
    }
    let n = readable_code_len(rip);
    // SAFETY: `n` bytes at `rip` lie in `rip`'s page (fetched by the CPU) plus the next page
    // only when verified readable by `readable_code_len`.
    let code = unsafe { std::slice::from_raw_parts(rip as *const u8, n) };
    let Some((mut what, mut len)) = decode::decode(code) else {
        return patched_meanwhile(rip);
    };
    let mut loop2_before = None;
    if what == ConsoleOnly::Clzero
        && len == 3
        && code.len() >= 8
        && matches!(code[6], 0x72 | 0x75)
        && code[7] == 0xf1
        // SAFETY: `rip`'s page is readable (the CPU just fetched the faulting instruction).
        && let Some(before) = unsafe { read_before_7(rip) }
        && let Some((cur_reg, end_reg)) =
            decode::decode_clzero_loop2(&before, &[code[3], code[4], code[5], code[6], code[7]])
    {
        what = ConsoleOnly::ClzeroLoop2 { cur_reg, end_reg };
        len = 8;
        loop2_before = Some(before);
    }
    if what != ConsoleOnly::Ud2 {
        static SEEN: AtomicU32 = AtomicU32::new(0);
        let bit = seen_bit(what);
        if SEEN.load(Relaxed) & bit == 0 && SEEN.fetch_or(bit, Relaxed) & bit == 0 {
            tracing::warn!(instruction = ?what, at = format_args!("{rip:#x}"), "a console CPU instruction this CPU lacks: emulated (logged once)");
        }
    }
    #[cfg(feature = "diagnostics")]
    if what != ConsoleOnly::Ud2 {
        sites::count(rip, what);
    }
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            // nothing to write back on the PC: patched to NOPs, no exception next time
            use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
            let mut old = 0u32;
            let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the instruction's own bytes, made writable for the patch and restored.
            unsafe {
                if VirtualProtect(rip as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) != 0 {
                    std::slice::from_raw_parts_mut(rip as *mut u8, len).fill(0x90);
                    VirtualProtect(rip as *const _, len, old, &mut old);
                    note_patched(rip, len);
                }
            }
        }
        ConsoleOnly::Monitorx => {
            // Only bytes 1..3 change (`0f 01 fa` -> `0f 1f 00`): patching 2 bytes at `rip + 1`
            // halves 16-byte alignment rejections while remaining atomic to other threads.
            if len == 3
                && patches_waits()
                // SAFETY: the title's code, where `monitorx` just faulted (`code[0]` stays `0x0f`).
                && unsafe { patch(rip + 1, [code[1], code[2]], [0x1f, 0x00]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            std::hint::spin_loop();
        }
        ConsoleOnly::Mwaitx => {
            // Without a prefix, so 3 bytes: replaced, the next pass does not fault.
            if len == 3
                && patches_waits()
                // SAFETY: the title's code, where `mwaitx` just faulted.
                && unsafe { patch(rip, [code[0], code[1], code[2]], [0xf3, 0x90, 0x90]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            std::hint::spin_loop();
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67) the line is at EAX, zero-extended
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if !writable(line, 64) {
                return 0; // the real instruction faults there too
            }
            // SAFETY: the 64-byte line is committed and writable.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            // the whole `clzero; add rax,40h; cmp rax,end; jb|jne` loop at once
            // (and not again: the next time it is plain/AVX2 stores)
            let jcc = code[len - 2];
            let end = gpr_get(ctx, end_reg) as usize;
            let start = ctx.Rax as usize;
            if jcc == 0x75 && !(end > start && (end - start).is_multiple_of(64)) {
                // Non-aligned or wrapping `jne` loop: if another thread already patched `rip` to
                // `jmp rel32`, re-execute `rip` so the stub runs; otherwise step only `clzero`
                // without patching `rip..rip+5` so `rip + 3` stays valid.
                // SAFETY: `rip` is mapped executable code.
                if unsafe { (rip as *const u8).read_volatile() } == 0xe9 {
                    return CONTINUE_EXECUTION;
                }
                let line = start & !63;
                if !writable(line, 64) {
                    return 0;
                }
                // SAFETY: the 64-byte line is committed and writable.
                unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
                len = 3;
            } else {
                if len == 12
                    && patches_clzero()
                    // SAFETY: the title's code, where the loop's first instruction just faulted.
                    && unsafe { patch_clzero(rip, &code[..12]) }
                {
                    #[cfg(feature = "diagnostics")]
                    sites::patched();
                }
                // A pass zeroes the whole line `rax` is in, wherever in it, and the test comes
                // after it: lines are zeroed past an `end` inside one, and one is for an `end`
                // not above the start. (The bytes from `start` to `end` were, `rax` came out as
                // `end`, and the flags stayed what they were.)
                const MOST: usize = (2 << 30) / 64;
                let wanted = if end > start { (end - start).div_ceil(64) } else { 1 };
                let passes = wanted.min(MOST);
                let first = start & !63;
                let Some(stop) = first.checked_add(passes * 64) else { return 0 };
                // Region by region: a block may lie across several (the title's pages are
                // mapped one view each), and one answer for all of it was a refusal, after
                // which every 64-byte line took an exception of its own.
                let mut at = first;
                while at < stop {
                    let Some(to) = writable_to(at, stop) else { break };
                    // SAFETY: committed and writable from `at` to `to`.
                    unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                    at = to;
                }
                let done = (at - first) / 64;
                if done == 0 {
                    return 0;
                }
                ZEROED.fetch_add((done * 64) as u64, Relaxed);
                ctx.Rax = ctx.Rax.wrapping_add((done * 64) as u64);
                if done < wanted {
                    // What follows is not writable (or the block is huge): the loop goes on
                    // there (the same instruction again), where the real one faults too.
                    return CONTINUE_EXECUTION;
                }
                ctx.EFlags = ctx.EFlags & !crate::crash::CMP_FLAGS | crate::crash::cmp_flags(ctx.Rax, end as u64);
            }
        }
        ConsoleOnly::ClzeroLoop2 { cur_reg, end_reg } => {
            // Pattern 2: `mov rax, a; add a, 0x40; clzero; cmp a, b; jb|jne -15`.
            // Entered at `clzero` after the first pass's `mov` and `add`, so `rax` already
            // holds line 0's address and `a` has already advanced by 0x40.
            let after = [code[3], code[4], code[5], code[6], code[7]];
            let jcc = after[3];
            let cur_a = gpr_get(ctx, cur_reg) as usize;
            let limit = gpr_get(ctx, end_reg) as usize;
            let line0 = (ctx.Rax as usize) & !63;
            if jcc == 0x75 && limit != cur_a && !(limit > cur_a && (limit - cur_a).is_multiple_of(64)) {
                // Non-aligned or wrapping `jne` loop: if another thread already patched `rip` to
                // `jmp rel32`, re-execute `rip` so the stub runs; otherwise step only `clzero`
                // without patching `rip..rip+5` so `rip + 3` stays valid.
                // SAFETY: `rip` is mapped executable code.
                if unsafe { (rip as *const u8).read_volatile() } == 0xe9 {
                    return CONTINUE_EXECUTION;
                }
                if !writable(line0, 64) {
                    return 0;
                }
                // SAFETY: the 64-byte line at `line0` is committed and writable.
                unsafe { std::ptr::write_bytes(line0 as *mut u8, 0, 64) };
                len = 3;
            } else {
                if let Some(before) = loop2_before
                    && patches_clzero()
                    // SAFETY: the title's code, where the loop's `clzero` just faulted.
                    && unsafe { patch_clzero2(rip, before, after) }
                {
                    #[cfg(feature = "diagnostics")]
                    sites::patched();
                }
                const MOST: usize = (2 << 30) / 64;
                let extra_wanted = if limit > cur_a { (limit - cur_a).div_ceil(64) } else { 0 };
                let first_extra = cur_a & !63;
                let max_extra = ((usize::MAX & !63) - first_extra) / 64;
                let extra_passes = extra_wanted.min(MOST).min(max_extra);
                let contiguous = extra_passes > 0 && line0.checked_add(64) == Some(first_extra);
                let done_total = if contiguous {
                    let stop = line0 + (1 + extra_passes) * 64;
                    let mut at = line0;
                    while at < stop {
                        let Some(to) = writable_to(at, stop) else { break };
                        // SAFETY: committed and writable from `at` to `to`.
                        unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                        at = to;
                    }
                    (at - line0) / 64
                } else {
                    if !writable(line0, 64) {
                        return 0;
                    }
                    // SAFETY: the 64-byte line at `line0` is committed and writable.
                    unsafe { std::ptr::write_bytes(line0 as *mut u8, 0, 64) };
                    if extra_passes == 0 {
                        1
                    } else {
                        let stop = first_extra + extra_passes * 64;
                        let mut at = first_extra;
                        while at < stop {
                            let Some(to) = writable_to(at, stop) else { break };
                            // SAFETY: committed and writable from `at` to `to`.
                            unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                            at = to;
                        }
                        1 + (at - first_extra) / 64
                    }
                };
                if done_total == 0 {
                    return 0;
                }
                ZEROED.fetch_add((done_total * 64) as u64, Relaxed);
                let extra_done = done_total - 1;
                if extra_done < extra_wanted {
                    // Stopped early (unwritable page or block > 2 GiB): position at the next
                    // iteration's `clzero` with `rip` unchanged so the fault/stub continues there.
                    ctx.Rax = (cur_a as u64).wrapping_add((extra_done * 64) as u64);
                    *gpr_mut(ctx, cur_reg) = (cur_a as u64).wrapping_add(((extra_done + 1) * 64) as u64);
                    return CONTINUE_EXECUTION;
                }
                if extra_wanted > 0 {
                    ctx.Rax = (cur_a as u64).wrapping_add(((extra_wanted - 1) * 64) as u64);
                    *gpr_mut(ctx, cur_reg) = (cur_a as u64).wrapping_add((extra_wanted * 64) as u64);
                }
                ctx.EFlags = ctx.EFlags & !crate::crash::CMP_FLAGS | crate::crash::cmp_flags(gpr_get(ctx, cur_reg), limit as u64);
            }
        }
        ConsoleOnly::Rdpru => {
            let known = ctx.Rcx as u32 <= 1;
            if known
                && len == 3
                && patches_rdpru()
                // SAFETY: `rip`'s page is readable (just fetched by the CPU).
                && unsafe { read_before_7(rip) }.is_some_and(|b| preceded_by_const_ecx01(&b))
                // SAFETY: `0f 01 fd` -> `0f 31 90` (`rdtsc; nop`), patching bytes 1..3 at `rip + 1`.
                && unsafe { patch(rip + 1, [code[1], code[2]], [0x31, 0x90]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: RDTSC is baseline x86-64 (matches Zen 2 MPERF/APERF cycle units).
            let v = if known { unsafe { std::arch::x86_64::_rdtsc() } } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            // SAFETY: no preconditions.
            let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() } as u64;
            *gpr_mut(ctx, r) = cpu;
        }
        // the low quadword changes; the high one is zeroed, as a Zen 5 does
        ConsoleOnly::Extrq { dst, src, len: flen, idx } => {
            if len >= 5
                && patches_sse4a()
                // SAFETY: title code at `rip`; stub preserves all GPRs, EFLAGS, stack, and YMM[255:128].
                && unsafe { install_stub(rip, [code[0], code[1], code[2], code[3], code[4]], |stub| sse4a_stub(rip, len, stub, what)) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: the context's XMM registers (CONTEXT_FLOATING_POINT is captured for exceptions).
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (flen, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (flen, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::extrq(d.Low, flen, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq { dst, src, reg, len: flen, idx } => {
            if len >= 5
                && patches_sse4a()
                // SAFETY: title code at `rip`; stub preserves all GPRs, EFLAGS, stack, and YMM[255:128].
                && unsafe { install_stub(rip, [code[0], code[1], code[2], code[3], code[4]], |stub| sse4a_stub(rip, len, stub, what)) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: as above.
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let s = x[src as usize & 15];
            let (flen, idx) = if reg { (s.High as u8, (s.High >> 8) as u8) } else { (flen, idx) };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::insertq(d.Low, s.Low, flen, idx);
            d.High = 0;
        }
    }
    ctx.Rip += len as u64;
    // How often this runs at all (each one is an exception: a trip into Windows and back).
    let emulated = EMULATED.fetch_add(1, Relaxed) + 1;
    if emulated >= 1 << 16 && emulated.is_power_of_two() {
        tracing::info!(
            emulated,
            asked = ASKED.load(Relaxed),
            zeroed_mb = ZEROED.load(Relaxed) >> 20,
            "console CPU instructions emulated so far, the times Windows was asked about memory for them, and what clzero loops zeroed"
        );
    }
    CONTINUE_EXECUTION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_instructions_are_replaced_inside_sixteen_aligned_bytes() {
        let word = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 0x0f, 0x01, 0xfb, 11, 12, 13, 14, 15, 16]);
        let new = with_patch(word, 0x1007, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(new.to_le_bytes(), [1, 2, 3, 4, 5, 6, 7, 0xf3, 0x90, 0x90, 11, 12, 13, 14, 15, 16]);
        assert!(with_patch(word, 0x100d, &[0; 3]).is_some());
        assert!(with_patch(word, 0x100e, &[0; 3]).is_none(), "crosses into the next sixteen");
    }

    /// `monitorx; mwaitx; ret` in a page of its own: each is replaced at its first fault,
    /// and the page is protected as before.
    #[test]
    fn a_wait_faults_once_and_the_page_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect, VirtualQuery,
        };
        // SAFETY: memory of our own, read, written and run within its page.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            let code = [0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0xc3];
            // The first over the end of its aligned eight bytes, as the title's is; and one
            // over the end of its sixteen (at 46), which is left alone.
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(6), code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(46), code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old), 0);
            let at = page as usize;
            let mut context: CONTEXT = std::mem::zeroed();
            for rip in [at + 6, at + 9, at + 46] {
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, rip as u64 + 3);
            }
            if patches_waits() {
                let now = std::slice::from_raw_parts(page.add(6), 7);
                assert_eq!(now, [0x0f, 0x1f, 0x00, 0xf3, 0x90, 0x90, 0xc3]);
                // They run now.
                let run: extern "system" fn() = std::mem::transmute(page.add(6));
                run();
                // A second thread that faulted at the same place meanwhile.
                assert!(patch(at + 6, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]));
                assert!(!patch(at + 46, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]), "crosses its sixteen bytes");
            }
            assert_eq!(std::slice::from_raw_parts(page.add(46), 3), [0x0f, 0x01, 0xfa]);
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(page.cast(), &mut m, size_of_val(&m));
            assert_eq!(m.Protect, PAGE_EXECUTE_READ);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn a_thread_that_faulted_before_another_replaced_the_instruction_runs_it_again() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: memory of our own, read and written within its page.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            // `insertq xmm1, xmm1, 8, 24` (f2 0f 78 c9 08 18), as in the crash of 5 Dec, and
            // after it bytes no processor runs (`0f 0b` is ud2, `0f ff` is ud0).
            let code = [0xf2, 0x0f, 0x78, 0xc9, 0x08, 0x18, 0xc3];
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(16), code.len());
            std::ptr::copy_nonoverlapping([0x0f, 0xff, 0xc0].as_ptr(), page.add(256), 3);
            let at = page as usize + 16;
            let mut context: CONTEXT = std::mem::zeroed();
            // The first thread: emulated, and (by default) replaced by a jump to a stub.
            context.Rip = at as u64;
            assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
            assert_eq!(context.Rip, at as u64 + 6);
            if patches_sse4a() {
                assert_eq!(*page.add(16), 0xe9, "a jump now");
                // The second one faulted on the old bytes; its handler finds the jump: it runs
                // it (where the crash report was).
                let second = std::thread::spawn(move || {
                    let mut context: CONTEXT = std::mem::zeroed();
                    context.Rip = at as u64;
                    let first = emulate(&mut context);
                    let rip_after = context.Rip;
                    // Again at the same place: not run a third time.
                    let again = emulate(&mut context);
                    (first, rip_after, again)
                })
                .join()
                .unwrap();
                assert_eq!(second, (CONTINUE_EXECUTION, at as u64, 0));
            }
            // Bytes no one replaced still go to the crash report.
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = page as u64 + 256;
            assert_eq!(emulate(&mut context), 0);
            // (The page goes: its notes too, as no title code does.)
            let span = page as usize..page as usize + 4096;
            PATCHED.lock().unwrap().retain(|&(start, _)| !span.contains(&start));
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// Builds a Win64-ABI test function `(start: usize, end: usize, state: *mut [u64; 8]) -> usize`
    /// with a Pattern 1 `clzero` loop at offset 64. Captures post-loop `ymm0` (if `has_avx2`),
    /// `rcx`, `rdx`, `rbx`, and `EFlags` into `state`.
    fn build_loop1_harness(cmp: [u8; 3], by: u8, has_avx2: bool) -> Vec<u8> {
        let mut head = vec![
            0x53, // push rbx
            0x4d, 0x89, 0xc1, // mov r9, r8 (state)
            0x48, 0x89, 0xc8, // mov rax, rcx (start)
            0x49, 0x89, 0xd2, // mov r10, rdx (end)
            0x48, 0xc7, 0xc1, 0x11, 0x11, 0x11, 0x11, // mov rcx, 0x1111_1111
            0x48, 0xc7, 0xc2, 0x22, 0x22, 0x22, 0x22, // mov rdx, 0x2222_2222
            0x48, 0xc7, 0xc3, 0x33, 0x33, 0x33, 0x33, // mov rbx, 0x3333_3333
            0x49, 0xc7, 0xc0, 0x44, 0x44, 0x44, 0x44, // mov r8, 0x4444_4444
        ];
        match by {
            1 => head.extend([0x4c, 0x89, 0xd1]), // mov rcx, r10
            2 => head.extend([0x4c, 0x89, 0xd2]), // mov rdx, r10
            8 => head.extend([0x4d, 0x89, 0xd0]), // mov r8, r10
            _ => unreachable!("unsupported test end_reg {by}"),
        }
        if has_avx2 {
            head.extend([0xc4, 0xc1, 0x7e, 0x6f, 0x01]); // vmovdqu ymm0, [r9]
        }
        assert!(head.len() <= 64);
        head.resize(64, 0x90);
        let mut code = head;
        code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
        code.extend(cmp);
        code.extend([0x72, 0xf4]);
        code.extend([0x9c, 0x41, 0x5b]); // pushfq; pop r11
        if has_avx2 {
            code.extend([0xc4, 0xc1, 0x7e, 0x7f, 0x01]); // vmovdqu [r9], ymm0
        }
        code.extend([0x49, 0x89, 0x49, 0x20]); // mov [r9 + 32], rcx
        code.extend([0x49, 0x89, 0x51, 0x28]); // mov [r9 + 40], rdx
        code.extend([0x49, 0x89, 0x59, 0x30]); // mov [r9 + 48], rbx
        code.extend([0x4d, 0x89, 0x59, 0x38]); // mov [r9 + 56], r11
        if has_avx2 {
            code.extend([0xc5, 0xf8, 0x77]); // vzeroupper
        }
        code.extend([0x5b, 0xc3]); // pop rbx; ret
        code
    }

    /// Builds a Win64-ABI test function `(start: usize, end: usize, state: *mut [u64; 10]) -> usize`
    /// with a Pattern 2 `clzero` loop centered at offset 64 (`mov rax, a; add a, 0x40` at 57..64,
    /// `clzero; cmp a, b; jb -15` at 64..72). Captures post-loop `ymm0` (if `has_avx2`), `rcx`,
    /// `rdx`, `rbx`, `EFlags`, `a`, and `b` into `state`.
    fn build_loop2_harness(before: [u8; 7], after: [u8; 5], a: u8, b: u8, has_avx2: bool) -> Vec<u8> {
        let mut head = vec![
            0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, // push rbx, rdi, rsi, r12, r13, r14
            0x4d, 0x89, 0xc6, // mov r14, r8 (state)
            0x49, 0x89, 0xcc, // mov r12, rcx (start)
            0x49, 0x89, 0xd5, // mov r13, rdx (end)
            0x48, 0xc7, 0xc1, 0x11, 0x11, 0x11, 0x11, // mov rcx, 0x1111_1111
            0x48, 0xc7, 0xc2, 0x22, 0x22, 0x22, 0x22, // mov rdx, 0x2222_2222
            0x48, 0xc7, 0xc3, 0x33, 0x33, 0x33, 0x33, // mov rbx, 0x3333_3333
            0x4c | (a >> 3), 0x89, 0xe0 | (a & 7), // mov a, r12
            0x4c | (b >> 3), 0x89, 0xe8 | (b & 7), // mov b, r13
        ];
        if has_avx2 {
            head.extend([0xc4, 0xc1, 0x7e, 0x6f, 0x06]); // vmovdqu ymm0, [r14]
        }
        assert!(head.len() <= 57);
        head.resize(57, 0x90);
        let mut code = head;
        code.extend(before);
        code.extend([0x0f, 0x01, 0xfc]);
        code.extend(after);
        code.extend([0x9c, 0x41, 0x5b]); // pushfq; pop r11
        if has_avx2 {
            code.extend([0xc4, 0xc1, 0x7e, 0x7f, 0x06]); // vmovdqu [r14], ymm0
        }
        code.extend([0x49, 0x89, 0x4e, 0x20]); // mov [r14 + 32], rcx
        code.extend([0x49, 0x89, 0x56, 0x28]); // mov [r14 + 40], rdx
        code.extend([0x49, 0x89, 0x5e, 0x30]); // mov [r14 + 48], rbx
        code.extend([0x4d, 0x89, 0x5e, 0x38]); // mov [r14 + 56], r11
        code.extend([0x49 | ((a >> 3) << 2), 0x89, 0x46 | ((a & 7) << 3), 0x40]); // mov [r14 + 64], a
        code.extend([0x49 | ((b >> 3) << 2), 0x89, 0x46 | ((b & 7) << 3), 0x48]); // mov [r14 + 72], b
        if has_avx2 {
            code.extend([0xc5, 0xf8, 0x77]); // vzeroupper
        }
        code.extend([0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5e, 0x5f, 0x5b, 0xc3]); // pop r14..rbx; ret
        code
    }

    /// `clzero` loops run as plain/AVX2 stores: the lines they name are zero and no other byte,
    /// and the pointer, `ymm0`, scratch registers, and flags come out as from the loop.
    #[test]
    fn a_clzero_loop_becomes_plain_stores() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        type CheckFn = unsafe extern "system" fn(usize, usize, *mut [u64; 8]) -> usize;
        let has_avx2 = std::is_x86_feature_detected!("avx2");
        let ymm_sentinel = [
            0x1122_3344_5566_7788u64,
            0x99aa_bbcc_ddee_ff00,
            0xdead_beef_cafe_babe,
            0x0123_4567_89ab_cdef,
        ];
        // Against rdx (rm rax, reg rdx), against rcx (scratch register), and against r8 (REX.R).
        for (cmp, by) in [([0x48, 0x39, 0xd0], 2u8), ([0x48, 0x39, 0xc8], 1), ([0x4c, 0x39, 0xc0], 8)] {
            // SAFETY: memory of our own, written and run inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(page, 0);
                let code = build_loop1_harness(cmp, by, has_avx2);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut context: CONTEXT = std::mem::zeroed();
                let mut block = vec![0xaau8; 64 * 8 + 64];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                let at = first - base;
                // The fault itself: emulated whole, and replaced.
                context.Rip = page as u64 + 64;
                context.Rax = first as u64;
                context.Rdx = first as u64 + 128;
                context.Rcx = context.Rdx;
                context.R8 = context.Rdx;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!((context.Rip, context.Rax), (page as u64 + 76, first as u64 + 128));
                assert_eq!(
                    context.EFlags & crate::crash::CMP_FLAGS,
                    crate::crash::cmp_flags(first as u64 + 128, first as u64 + 128)
                );
                let verify = |run: CheckFn, start: usize, end: usize, lines: usize, block: &mut [u8]| {
                    block.fill(0xaa);
                    let mut state = [0u64; 8];
                    state[..4].copy_from_slice(&ymm_sentinel);
                    let got = run(start, end, &mut state);
                    let expected_rax = start + lines * 64;
                    assert_eq!(got, expected_rax);
                    assert!(block[at..at + lines * 64].iter().all(|&b| b == 0));
                    assert!(block[..at].iter().chain(&block[at + lines * 64..]).all(|&b| b == 0xaa));
                    if has_avx2 {
                        assert_eq!(&state[..4], &ymm_sentinel, "ymm0 preserved");
                    }
                    assert_eq!(state[4], if by == 1 { end as u64 } else { 0x1111_1111 }, "rcx preserved");
                    assert_eq!(state[5], if by == 2 { end as u64 } else { 0x2222_2222 }, "rdx preserved");
                    assert_eq!(state[6], 0x3333_3333, "rbx preserved");
                    assert_eq!(
                        state[7] as u32 & crate::crash::CMP_FLAGS,
                        crate::crash::cmp_flags(expected_rax as u64, end as u64),
                        "EFlags preserved"
                    );
                };
                if patches_clzero() {
                    assert_eq!(*((page + 64) as *const u8), 0xe9, "a jump");
                    let run: CheckFn = std::mem::transmute(page);
                    // From inside a line to inside the third: whole lines, one past the end.
                    verify(run, first + 8, first + 130, 2, &mut block);
                    // An end at the start: one line.
                    verify(run, first, first, 1, &mut block);
                }
                // Also verify the non-AVX2 scalar fallback stub directly on the same page.
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let stub_addr = page + 0x400;
                let scalar = clzero_stub_with(page + 64, stub_addr, cmp, false).expect("scalar stub");
                let jmp = jump(page + 64, stub_addr).expect("same-page jump");
                std::ptr::copy_nonoverlapping(scalar.as_ptr(), stub_addr as *mut u8, scalar.len());
                std::ptr::copy_nonoverlapping(jmp.as_ptr(), (page + 64) as *mut u8, jmp.len());
                let run: CheckFn = std::mem::transmute(page);
                verify(run, first + 8, first + 130, 2, &mut block);
                verify(run, first, first, 1, &mut block);
                let _ = VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        assert!(clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xc0]).is_none(), "against rax itself");
        assert!(clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xe0]).is_none(), "against rsp");
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
    }

    /// Patching sites separated by > 2 GiB allocates a fresh reachable slab in `STUBS`, and
    /// failed patches (misaligned or already-patched) do not leak stub space.
    #[test]
    fn multi_region_stubs_reach_distant_sites_without_leaking() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: allocates two distant pages of our own, patches and executes them, then frees them.
        unsafe {
            let page1 = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page1, 0);
            // Find a second page separated by > 2 GiB (specifically >= 4 GiB).
            let page2 = (1usize..=64)
                .flat_map(|k| {
                    let delta = k << 32;
                    [page1.checked_add(delta), page1.checked_sub(delta)]
                })
                .flatten()
                .filter(|addr| (0x1_0000..0x7000_0000_0000).contains(addr))
                .find_map(|hint| {
                    let got = VirtualAlloc(hint as *const _, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                    (got != 0 && got.abs_diff(page1) > i32::MAX as usize).then_some(got)
                })
                .expect("allocated a second page > 2 GiB away");
            let loop_bytes = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4];
            let mut func = vec![0x48, 0x89, 0xc8]; // mov rax, rcx
            func.resize(16, 0x90);
            func.extend(loop_bytes);
            func.push(0xc3); // ret
            for page in [page1, page2] {
                std::ptr::copy_nonoverlapping(func.as_ptr(), page as *mut u8, func.len());
            }
            assert!(patch_clzero(page1 + 16, &loop_bytes));
            assert!(patch_clzero(page2 + 16, &loop_bytes));
            let target_of = |site: usize| -> usize {
                let (op, rel_bytes) = (
                    *(site as *const u8),
                    ((site + 1) as *const [u8; 4]).read_unaligned(),
                );
                assert_eq!(op, 0xe9);
                let rel = i32::from_le_bytes(rel_bytes);
                (site as i64 + 5 + i64::from(rel)) as usize
            };
            let t1 = target_of(page1 + 16);
            let t2 = target_of(page2 + 16);
            assert!(
                t1.abs_diff(t2) > i32::MAX as usize,
                "distant sites must use distinct slabs: t1={t1:#x}, t2={t2:#x}"
            );
            // Both patched loops run natively and zero memory cleanly.
            let mut block = vec![0xaau8; 64 * 4];
            let first = (block.as_mut_ptr() as usize).next_multiple_of(64);
            let at = first - block.as_mut_ptr() as usize;
            for page in [page1, page2] {
                block.fill(0xaa);
                let run: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
                assert_eq!(run(first, first + 128), first + 128);
                assert!(block[at..at + 128].iter().all(|&b| b == 0));
                assert!(block[..at].iter().chain(&block[at + 128..]).all(|&b| b == 0xaa));
            }
            // Failed patches (misaligned or already patched) must not advance slab `used`.
            let misaligned = page1 + 0x100 + 12; // (12 & 15) + 5 == 17 > 16
            std::ptr::copy_nonoverlapping(loop_bytes.as_ptr(), misaligned as *mut u8, loop_bytes.len());
            let total_used = || -> usize { STUBS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|&(_, u)| u).sum() };
            let before = total_used();
            for _ in 0..2000 {
                assert!(!patch_clzero(misaligned, &loop_bytes));
                assert!(!patch_clzero(page1 + 16, &loop_bytes));
            }
            let after = total_used();
            assert!(
                after.saturating_sub(before) < 4096,
                "failed patches leaked stub space: before={before}, after={after}"
            );
            let _ = VirtualFree(page1 as *mut _, 0, MEM_RELEASE);
            let _ = VirtualFree(page2 as *mut _, 0, MEM_RELEASE);
        }
    }

    /// Pattern 2 (`mov rax, a; add a, 0x40; clzero; cmp a, b; jb -15`) emulates the whole loop in
    /// one exception and patches `clzero..jb` with a jump to an equivalent AVX2/scalar stub.
    #[test]
    fn pattern2_clzero_loop_emulates_and_patches() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        type CheckFn2 = unsafe extern "system" fn(usize, usize, *mut [u64; 10]) -> usize;
        let has_avx2 = std::is_x86_feature_detected!("avx2");
        let ymm_sentinel = [
            0xfeed_face_dead_beefu64,
            0x0102_0304_0506_0708,
            0xf0e0_d0c0_b0a0_9080,
            0x55aa_33cc_0f0f_f0f0,
        ];
        // (before, after, a_reg, b_reg): covers scratch=rcx, scratch=rbx (a=rcx,b=rdx), high regs, and 8B/3B forms.
        let cases: [([u8; 7], [u8; 5], u8, u8); 4] = [
            ([0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40], [0x4c, 0x39, 0xc2, 0x72, 0xf1], 2, 8),   // rdx, r8
            ([0x48, 0x89, 0xc8, 0x48, 0x83, 0xc1, 0x40], [0x48, 0x39, 0xd1, 0x72, 0xf1], 1, 2),   // rcx, rdx (scratch=rbx)
            ([0x4c, 0x89, 0xc8, 0x49, 0x83, 0xc1, 0x40], [0x4d, 0x39, 0xd1, 0x72, 0xf1], 9, 10),  // r9, r10
            ([0x48, 0x8b, 0xc7, 0x48, 0x83, 0xc7, 0x40], [0x48, 0x3b, 0xfe, 0x72, 0xf1], 7, 6),   // rdi, rsi (8B / 3B)
        ];
        for (before, after, a, b) in cases {
            // SAFETY: memory of our own, written and executed inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(page, 0);
                let code = build_loop2_harness(before, after, a, b, has_avx2);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut block = vec![0xaau8; 64 * 8 + 64];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                let at = first - base;
                // First fault at `clzero` (page + 64), after the first pass's `mov rax, a; add a, 0x40`.
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = page as u64 + 64;
                context.Rax = first as u64;
                *gpr_mut(&mut context, a) = first as u64 + 64;
                *gpr_mut(&mut context, b) = first as u64 + 192;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, page as u64 + 72);
                assert_eq!(context.Rax, first as u64 + 128);
                assert_eq!(gpr_get(&context, a), first as u64 + 192);
                assert_eq!(gpr_get(&context, b), first as u64 + 192);
                assert_eq!(
                    context.EFlags & crate::crash::CMP_FLAGS,
                    crate::crash::cmp_flags(first as u64 + 192, first as u64 + 192)
                );
                assert!(block[at..at + 192].iter().all(|&x| x == 0));
                assert!(block[..at].iter().chain(&block[at + 192..]).all(|&x| x == 0xaa));
                let check_run = |run: CheckFn2, start: usize, end: usize, lines: usize, block: &mut [u8]| {
                    block.fill(0xaa);
                    let mut state = [0u64; 10];
                    state[..4].copy_from_slice(&ymm_sentinel);
                    let got_rax = run(start, end, &mut state);
                    let expected_rax = start + (lines - 1) * 64;
                    let expected_a = start + lines * 64;
                    assert_eq!(got_rax, expected_rax, "a={a} b={b} final rax");
                    assert_eq!(state[8], expected_a as u64, "a={a} b={b} final a");
                    assert_eq!(state[9], end as u64, "a={a} b={b} final b");
                    assert!(block[at..at + lines * 64].iter().all(|&x| x == 0));
                    assert!(block[..at].iter().chain(&block[at + lines * 64..]).all(|&x| x == 0xaa));
                    if has_avx2 {
                        assert_eq!(&state[..4], &ymm_sentinel, "a={a} b={b} ymm0 preserved");
                    }
                    let exp_rcx = if a == 1 { expected_a as u64 } else if b == 1 { end as u64 } else { 0x1111_1111 };
                    let exp_rdx = if a == 2 { expected_a as u64 } else if b == 2 { end as u64 } else { 0x2222_2222 };
                    assert_eq!(state[4], exp_rcx, "a={a} b={b} rcx preserved");
                    assert_eq!(state[5], exp_rdx, "a={a} b={b} rdx preserved");
                    assert_eq!(state[6], 0x3333_3333, "a={a} b={b} rbx preserved");
                    assert_eq!(
                        state[7] as u32 & crate::crash::CMP_FLAGS,
                        crate::crash::cmp_flags(expected_a as u64, end as u64),
                        "a={a} b={b} EFlags preserved"
                    );
                };
                if patches_clzero() {
                    assert_eq!(*((page + 64) as *const u8), 0xe9, "Pattern 2 patched");
                    let run: CheckFn2 = std::mem::transmute(page);
                    // Unaligned multi-line clear (2 lines: first..first+128).
                    check_run(run, first + 8, first + 130, 2, &mut block);
                    // Single-line clears (end <= start + 64).
                    check_run(run, first, first, 1, &mut block);
                    check_run(run, first, first + 64, 1, &mut block);
                }
                // Also verify the non-AVX2 scalar Pattern 2 stub directly.
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let stub_addr = page + 0x400;
                let scalar = clzero_stub2_with(page + 64, stub_addr, before, after, false).expect("scalar stub2");
                let jmp = jump(page + 64, stub_addr).expect("same-page jump");
                std::ptr::copy_nonoverlapping(scalar.as_ptr(), stub_addr as *mut u8, scalar.len());
                std::ptr::copy_nonoverlapping(jmp.as_ptr(), (page + 64) as *mut u8, jmp.len());
                let run: CheckFn2 = std::mem::transmute(page);
                check_run(run, first + 8, first + 130, 2, &mut block);
                check_run(run, first, first, 1, &mut block);
                let _ = VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        // Emulation edge cases on a misaligned `clzero` (at +60, so never patched):
        // single-line (`cur_a >= limit`), non-contiguous `rax` vs `a`, and partial writability.
        // SAFETY: allocates our own code page and two-page data buffer (second page NOACCESS).
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page, 0);
            let before = [0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40]; // mov rax, rdx; add rdx, 0x40
            let after = [0x4c, 0x39, 0xc2, 0x72, 0xf1]; // cmp rdx, r8; jb -15
            let rip = page + 60; // (60 & 15) + 5 == 17 > 16 -> never patched
            std::ptr::copy_nonoverlapping(before.as_ptr(), (rip - 7) as *mut u8, 7);
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfc].as_ptr(), rip as *mut u8, 3);
            std::ptr::copy_nonoverlapping(after.as_ptr(), (rip + 3) as *mut u8, 5);
            let mut block = vec![0xaau8; 64 * 4 + 64];
            let base = block.as_mut_ptr() as usize;
            let first = base.next_multiple_of(64);
            let at = first - base;
            // 1. Single-line (`cur_a >= limit`): `rax` and `rdx` stay unchanged.
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = rip as u64;
            ctx.Rax = first as u64;
            ctx.Rdx = first as u64 + 64;
            ctx.R8 = first as u64 + 64;
            assert_eq!(emulate(&mut ctx), CONTINUE_EXECUTION);
            assert_eq!((ctx.Rip, ctx.Rax, ctx.Rdx), (rip as u64 + 8, first as u64, first as u64 + 64));
            assert!(block[at..at + 64].iter().all(|&x| x == 0));
            assert!(block[at + 64..at + 128].iter().all(|&x| x == 0xaa));
            // 2. Non-contiguous `rax` vs `rdx`: zeroes line 0 (`first`) and line 2 (`first + 128`), leaves line 1 intact.
            block.fill(0xaa);
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = rip as u64;
            ctx.Rax = first as u64;
            ctx.Rdx = first as u64 + 128;
            ctx.R8 = first as u64 + 192;
            assert_eq!(emulate(&mut ctx), CONTINUE_EXECUTION);
            assert_eq!((ctx.Rip, ctx.Rax, ctx.Rdx), (rip as u64 + 8, first as u64 + 128, first as u64 + 192));
            assert!(block[at..at + 64].iter().all(|&x| x == 0));
            assert!(block[at + 64..at + 128].iter().all(|&x| x == 0xaa));
            assert!(block[at + 128..at + 192].iter().all(|&x| x == 0));
            // 3. Partial writability across a page boundary (last 64B of page 1 writable, page 2 NOACCESS).
            WRITABLE.with(|w| w.borrow_mut().clear());
            let data = VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
            assert!(!data.is_null());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(data.add(0x1000).cast(), 0x1000, PAGE_NOACCESS, &mut old), 0);
            std::ptr::write_bytes(data.add(0xfc0), 0xbb, 64);
            let line0 = data.add(0xfc0) as u64;
            let page2 = data.add(0x1000) as u64;
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = rip as u64;
            ctx.Rax = line0;
            ctx.Rdx = page2;
            ctx.R8 = page2 + 128;
            assert_eq!(emulate(&mut ctx), CONTINUE_EXECUTION);
            // Line 0 was zeroed; execution resumes at `clzero` positioned at the unwritable line on page 2.
            assert!(std::slice::from_raw_parts(data.add(0xfc0), 64).iter().all(|&x| x == 0));
            assert_eq!((ctx.Rip, ctx.Rax, ctx.Rdx), (rip as u64, page2, page2 + 64));
            // Next call sees `rax` on the NOACCESS page and declines (returns 0).
            assert_eq!(emulate(&mut ctx), 0);
            WRITABLE.with(|w| w.borrow_mut().clear());
            let _ = VirtualFree(data.cast(), 0, MEM_RELEASE);
            let _ = VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
        // Rejects `rsp` as either operand in Pattern 2 stub generation.
        assert!(
            clzero_stub2(
                0x1000,
                0x2000,
                [0x48, 0x89, 0xe0, 0x48, 0x83, 0xc4, 0x40],
                [0x48, 0x39, 0xd4, 0x72, 0xf1],
            )
            .is_none(),
            "cur_reg == rsp"
        );
        assert!(
            clzero_stub2(
                0x1000,
                0x2000,
                [0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40],
                [0x48, 0x39, 0xe2, 0x72, 0xf1],
            )
            .is_none(),
            "end_reg == rsp"
        );
    }

    /// `emulate` never faults reading across page boundaries when an adjacent page is unreadable.
    #[test]
    fn cross_page_emulate_stops_at_unreadable_adjacent_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        // SAFETY: three contiguous pages of our own; page 0 and page 2 are NOACCESS, page 1 is executable.
        unsafe {
            CODE.with(|c| c.set([(0, 0); 8]));
            let pages = VirtualAlloc(std::ptr::null(), 0x3000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!pages.is_null());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(pages.cast(), 0x1000, PAGE_NOACCESS, &mut old), 0);
            assert_ne!(VirtualProtect(pages.add(0x2000).cast(), 0x1000, PAGE_NOACCESS, &mut old), 0);
            let mid = pages.add(0x1000);
            // 1. `clzero` in the last 3 bytes of page 1 (followed by NOACCESS page 2).
            let tail = mid.add(0x1000 - 3);
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfc].as_ptr(), tail, 3);
            // 2. `clzero; cmp rdx, r8; jb -15` at byte 0 of page 1 (preceded by NOACCESS page 0).
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfc, 0x4c, 0x39, 0xc2, 0x72, 0xf1].as_ptr(), mid, 8);
            #[repr(align(64))]
            struct Line([u8; 64]);
            let mut line = Line([0xee; 64]);
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = tail as u64;
            ctx.Rax = line.0.as_mut_ptr() as u64;
            assert_eq!(emulate(&mut ctx), CONTINUE_EXECUTION);
            assert_eq!(ctx.Rip, tail as u64 + 3);
            assert!(line.0.iter().all(|&b| b == 0));

            line.0.fill(0xee);
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = mid as u64;
            ctx.Rax = line.0.as_mut_ptr() as u64;
            assert_eq!(emulate(&mut ctx), CONTINUE_EXECUTION);
            // Prior page is NOACCESS, so Pattern 2 lookup returns None and single `clzero` runs.
            assert_eq!(ctx.Rip, mid as u64 + 3);
            assert!(line.0.iter().all(|&b| b == 0));
            CODE.with(|c| c.set([(0, 0); 8]));
            let _ = VirtualFree(pages.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn writable_cache_expires_entries_individually_without_wiping_neighbors() {
        let mut cache = WritableCache::new();
        cache.insert(0x1000_0000, 0x1000_0000, 0x1001_0000);
        cache.insert(0x1002_0000, 0x1002_0000, 0x1003_0000);
        // Entry 1 starts at `uses = 1` from `insert`; `ANSWERS - 1` lookups expire it individually.
        for _ in 1..ANSWERS {
            assert_eq!(cache.lookup(0x1000_0040), Some(0x1001_0000));
        }
        // Entry 1 has now expired; entry 2 is still warm and intact.
        assert_eq!(cache.lookup(0x1000_0040), None);
        assert_eq!(cache.lookup(0x1002_0080), Some(0x1003_0000));
    }

    /// Executes generated SSE4a stubs (`extrq` imm/reg, `insertq` imm/reg, low & high XMM,
    /// `dst == src`) natively and verifies exact output, EFLAGS, GPR preservation, and upper
    /// YMM[255:128] preservation.
    #[test]
    fn sse4a_stubs_match_reference_and_preserve_state() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // Win64 ABI test function: `(dst_ptr: *mut [u64; 4], src_ptr: *const [u64; 4], flags_out: *mut u64)`
        // Loads dst into xmm(d) (and ymm(d) if avx2), src into xmm(s), sets known EFLAGS, runs
        // the patched SSE4a site, stores ymm(d) back to dst_ptr and EFLAGS to flags_out.
        type RunSse4a = unsafe extern "system" fn(*mut [u64; 4], *const [u64; 4], *mut u64);
        let has_avx2 = std::is_x86_feature_detected!("avx2");
        let cases: &[(&[u8], u64, u64, u64, u64)] = &[
            // extrq xmm0, len=8, idx=20
            (&[0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14], 0x1111_2222_abcd_4444, 0x9999, 0, 0),
            // extrq xmm9, len=0 (64), idx=16 (REX.B)
            (&[0x66, 0x41, 0x0f, 0x78, 0xc1, 0x00, 0x10], 0x1234_5678_9abc_def0, 0x7777, 0, 0),
            // extrq xmm2, len=12, idx=56 (idx + len > 64)
            (&[0x66, 0x0f, 0x78, 0xc2, 0x0c, 0x38], 0xfe00_0000_0000_0000, 0x1234, 0, 0),
            // insertq xmm0, xmm1, len=16, idx=16
            (&[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10], 0x1111_2222_3333_4444, 0x5555, 0xabcd, 0x6666),
            // insertq xmm8, xmm9, len=16, idx=16 (REX.R + REX.B)
            (&[0xf2, 0x45, 0x0f, 0x78, 0xc1, 0x10, 0x10], 0x1111_2222_3333_4444, 0x5555, 0xabcd, 0x6666),
            // insertq xmm0, xmm0, len=8, idx=8 (dst == src!)
            (&[0xf2, 0x0f, 0x78, 0xc0, 0x08, 0x08], 0x1122_3344_5566_77ab, 0x5555, 0x1122_3344_5566_77ab, 0x5555),
            // insertq xmm1, xmm2, len=0 (64), idx=0 (full replace fast path)
            (&[0xf2, 0x0f, 0x78, 0xca, 0x00, 0x00], 0x1111, 0x2222, 0xdead_beef_cafe_f00d, 0x3333),
            // extrq xmm8, xmm9 (5B REX register form: len=8, idx=20 in src.low)
            (&[0x66, 0x45, 0x0f, 0x79, 0xc1], 0x1111_2222_abcd_4444, 0x5555, 0x14_08, 0),
            // insertq xmm8, xmm9 (5B REX register form: len=16, idx=16 in src.high)
            (&[0xf2, 0x45, 0x0f, 0x79, 0xc1], 0x1111_2222_3333_4444, 0x5555, 0xabcd, 0x10_10),
        ];

        // SAFETY: allocates an executable test page, runs generated stubs, and frees it.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page, 0);
            for &(insn, dst_lo, dst_hi, src_lo, src_hi) in cases {
                let (what, len) = decode::decode(insn).expect("valid SSE4a");
                assert_eq!(len, insn.len());
                let (dst_reg, src_reg, expected_lo) = match what {
                    ConsoleOnly::Extrq { dst, src, len: flen, idx } => {
                        let (l, i) = match src {
                            Some(_) => (src_lo as u8, (src_lo >> 8) as u8),
                            None => (flen, idx),
                        };
                        (dst, src.unwrap_or(if dst == 0 { 1 } else { 0 }), decode::extrq(dst_lo, l, i))
                    }
                    ConsoleOnly::Insertq { dst, src, reg, len: flen, idx } => {
                        let (l, i) = if reg { (src_hi as u8, (src_hi >> 8) as u8) } else { (flen, idx) };
                        (dst, src, decode::insertq(dst_lo, src_lo, l, i))
                    }
                    _ => unreachable!(),
                };
                // Save callee-saved xmm6..xmm15 on stack, load dst/src, run stub.
                let mut fn_code = Vec::new();
                fn_code.extend([0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00]); // sub rsp, 0xa8
                for r in 6..16u8 {
                    let off = u32::from(r - 6) * 16;
                    fn_code.push(0xf3);
                    if r >= 8 {
                        fn_code.push(0x44);
                    }
                    fn_code.extend([0x0f, 0x7f, 0x84 | ((r & 7) << 3), 0x24]);
                    fn_code.extend(off.to_le_bytes());
                }
                // Load src (rdx) first, then dst (rcx) so dst == src loads dst cleanly.
                let load_vec = |buf: &mut Vec<u8>, reg: u8, gpr: u8| {
                    if has_avx2 {
                        // vmovdqu ymm(reg), [gpr] (C4 [RXB|01] 7E 6F modrm)
                        let rxb = 0x61 | if reg < 8 { 0x80 } else { 0 };
                        buf.extend([0xc4, rxb, 0x7e, 0x6f, ((reg & 7) << 3) | gpr]);
                    } else {
                        buf.push(0xf3);
                        if reg >= 8 {
                            buf.push(0x44);
                        }
                        buf.extend([0x0f, 0x6f, ((reg & 7) << 3) | gpr]);
                    }
                };
                load_vec(&mut fn_code, src_reg, 2); // rdx
                load_vec(&mut fn_code, dst_reg, 1); // rcx
                // Set recognizable EFLAGS (CF=1, ZF=0, SF=1): `xor eax, eax; cmp eax, 1`
                fn_code.extend([0x31, 0xc0, 0x83, 0xf8, 0x01]);
                let site_off = fn_code.len();
                fn_code.extend_from_slice(insn);
                // Capture EFLAGS into [r8]
                fn_code.extend([0x9c, 0x58, 0x49, 0x89, 0x00]); // pushfq; pop rax; mov [r8], rax
                // Store ymm/xmm(dst_reg) back to [rcx]
                if has_avx2 {
                    let rxb = 0x61 | if dst_reg < 8 { 0x80 } else { 0 };
                    fn_code.extend([0xc4, rxb, 0x7e, 0x7f, ((dst_reg & 7) << 3) | 1]); // vmovdqu [rcx], ymm(dst)
                    fn_code.extend([0xc5, 0xf8, 0x77]); // vzeroupper
                } else {
                    fn_code.push(0xf3);
                    if dst_reg >= 8 {
                        fn_code.push(0x44);
                    }
                    fn_code.extend([0x0f, 0x7f, ((dst_reg & 7) << 3) | 1]);
                }
                for r in 6..16u8 {
                    let off = u32::from(r - 6) * 16;
                    fn_code.push(0xf3);
                    if r >= 8 {
                        fn_code.push(0x44);
                    }
                    fn_code.extend([0x0f, 0x6f, 0x84 | ((r & 7) << 3), 0x24]);
                    fn_code.extend(off.to_le_bytes());
                }
                fn_code.extend([0x48, 0x81, 0xc4, 0xa8, 0x00, 0x00, 0x00, 0xc3]); // add rsp, 0xa8; ret

                let site = page + site_off;
                let stub = page + 0x400;
                let body = sse4a_stub(site, len, stub, what).expect("sse4a stub");
                let jmp = jump(site, stub).expect("same-page jmp");
                fn_code[site_off..site_off + 5].copy_from_slice(&jmp);
                fn_code[site_off + 5..site_off + len].fill(0x90);
                std::ptr::copy_nonoverlapping(fn_code.as_ptr(), page as *mut u8, fn_code.len());
                std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());

                let mut dst_buf = [dst_lo, dst_hi, 0xdead_c0de_1234_5678u64, 0xfeed_face_8765_4321];
                let src_buf = [src_lo, src_hi, 0, 0];
                let mut flags = 0u64;
                let f: RunSse4a = std::mem::transmute(page);
                f(&mut dst_buf, &src_buf, &mut flags);
                assert_eq!(dst_buf[0], expected_lo, "low qword mismatch for {insn:02x?}");
                assert_eq!(dst_buf[1], 0, "high qword must be zeroed for {insn:02x?}");
                if has_avx2 {
                    assert_eq!(
                        &dst_buf[2..4],
                        &[0xdead_c0de_1234_5678, 0xfeed_face_8765_4321],
                        "YMM upper 128 bits must be preserved for {insn:02x?}"
                    );
                }
                assert_eq!(
                    flags as u32 & crate::crash::CMP_FLAGS,
                    crate::crash::cmp_flags(0, 1),
                    "EFLAGS must be preserved for {insn:02x?}"
                );
            }
            let _ = VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn load_time_patcher_handles_misaligned_loops_and_pdata_boundaries() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: allocates a synthetic code page for load-time patching, then frees it.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page, 0);
            let mut sec = vec![0x90u8; 256];
            // 1. Misaligned Pattern 1 `clzero` loop (offset 13: 13 + 5 = 18 > 16!) with 0x3B cmp + jne.
            sec[13..25].copy_from_slice(&[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x3b, 0xc2, 0x75, 0xf4]);
            // 2. `.pdata` function at [64..86): `xor ecx, ecx; rdpru; monitorx; mwaitx; mov eax, 0x00fa010f; extrq xmm0, 8, 16; ret`
            //    Note the inline imm32 `0x00fa010f` inside `mov eax, imm32` contains `0f 01 fa` bytes that MUST NOT be patched!
            let fn_bytes: &[u8] = &[
                0x31, 0xc9, // xor ecx, ecx
                0x0f, 0x01, 0xfd, // rdpru -> 0f 31 90
                0x0f, 0x01, 0xfa, // monitorx -> 0f 1f 00
                0x0f, 0x01, 0xfb, // mwaitx -> f3 90 90
                0xb8, 0x0f, 0x01, 0xfa, 0x00, // mov eax, 0x00fa010f (must stay untouched!)
                0x66, 0x0f, 0x78, 0xc0, 0x08, 0x10, // extrq xmm0, 8, 16 -> jmp rel32; nop
                0xc3, // ret
            ];
            sec[64..64 + fn_bytes.len()].copy_from_slice(fn_bytes);
            // 3. `.pdata` function at [128..134): `rdpru` WITHOUT preceding `ecx <= 1` must NOT be patched.
            sec[128..132].copy_from_slice(&[0x0f, 0x01, 0xfd, 0xc3]);

            std::ptr::copy_nonoverlapping(sec.as_ptr(), page as *mut u8, sec.len());
            let mut patcher = ImagePatcher {
                base: page,
                pdata: vec![(64, (64 + fn_bytes.len()) as u32), (128, 132)],
                slabs: Vec::new(),
                avx2: std::is_x86_feature_detected!("avx2"),
                clzero_loops: 0,
                waits: 0,
                rdpru: 0,
                sse4a: 0,
            };
            let code = std::slice::from_raw_parts_mut(page as *mut u8, sec.len());
            patcher.patch_section(0, code);
            if patches_load_time() {
                if patches_clzero() {
                    assert_eq!(code[13], 0xe9, "misaligned clzero loop patched at load time");
                    assert_eq!(patcher.clzero_loops, 1);
                }
                if patches_rdpru() {
                    assert_eq!(&code[66..69], &[0x0f, 0x31, 0x90], "rdpru after xor ecx,ecx patched");
                    assert_eq!(&code[128..131], &[0x0f, 0x01, 0xfd], "rdpru without const ecx left alone");
                }
                if patches_waits() {
                    assert_eq!(&code[69..72], &[0x0f, 0x1f, 0x00], "monitorx patched");
                    assert_eq!(&code[72..75], &[0xf3, 0x90, 0x90], "mwaitx patched");
                    assert_eq!(&code[75..80], &[0xb8, 0x0f, 0x01, 0xfa, 0x00], "imm32 bytes untouched");
                }
                if patches_sse4a() {
                    assert_eq!(code[80], 0xe9, "extrq imm patched to jmp rel32");
                    assert_eq!(code[85], 0x90, "trailing extrq byte NOPed");
                }
            }
            // Free test slabs instead of leaking them in unit tests.
            for &(place, _) in &patcher.slabs {
                let _ = VirtualFree(place as *mut _, 0, MEM_RELEASE);
            }
            let _ = VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }
}
