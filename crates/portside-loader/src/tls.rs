//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index. Every such load is turned into a call to a thunk that
//! yields `&array[index]` instead, and the image's `_tls_index` (which CRT
//! code does read, and adds to the array pointer) is set to 0.

use std::ffi::c_void;

use anyhow::{Result, bail};
use portside_pe::ImageInfo;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;

/// Per-register thunk stride: 16 bytes (`disp8`, all 16 thunks in 256 bytes / 4 L1i lines)
/// when `index * 8` fits in a signed byte (`index < 16`), else 32 bytes (`disp32`).
fn thunk_stride(index: u32) -> usize {
    if index < 16 { 16 } else { 32 }
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0, folding load-time console-instruction patching into the same
/// single `VirtualProtect` + `FlushInstructionCache` pass over executable
/// sections. Returns `(tls_loads_patched, console_insn_patched)`.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<(usize, bool)> {
    let Some(tls) = &info.tls else { return Ok((0, false)) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    if index == 0 {
        return Ok((0, false));
    }
    let (thunks, stride) = thunks(near(base, info.size_of_image as usize)?, index)?;
    // SAFETY: `base` is the mapped image `info` describes, not yet running.
    let mut console_patcher = unsafe { crate::console_insn::ImagePatcher::new(base, info) };
    let mut patched = 0;
    let image_len = info.size_of_image as usize;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let rva = section.rva as usize;
        let start = base + rva;
        let raw_len = if section.virtual_size != 0 {
            section.virtual_size
        } else {
            section.file_size
        } as usize;
        let len = raw_len.min(image_len.saturating_sub(rva));
        if len == 0 {
            continue;
        }
        let mut old = 0;
        // SAFETY: the section is part of the mapped image.
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            bail!(
                "VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += patch(code, start, thunks, stride);
        console_patcher.patch_section(section.rva, code);
        // SAFETY: restoring the protection we changed; flushing our own code.
        unsafe {
            let _ = VirtualProtect(start as _, len, old, &mut old);
            let _ = FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
    }
    console_patcher.finish();
    // SAFETY: see `index_at`; `.data` is writable.
    unsafe { index_at.write(0) };
    tracing::info!(index, patched, stride, "static TLS redirected");
    Ok((patched, true))
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` (at address `at`) as
/// `call thunks[r]; nop4`. `thunks` must be within 2 GiB of `code`.
fn patch(code: &mut [u8], at: usize, thunks: usize, stride: usize) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i + LOAD_LEN <= code.len() {
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            let rel = (thunks + reg * stride) as i64 - (at + i + 5) as i64;
            code[i] = 0xE8;
            code[i + 1..i + 5].copy_from_slice(&(rel as i32).to_le_bytes());
            code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
            count += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    count
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
/// Returns `(block_addr, stride)`.
fn thunks(block: *mut u8, index: u32) -> Result<(usize, usize)> {
    let stride = thunk_stride(index);
    let use_disp8 = index < 16;
    let disp32 = (index * 8).to_le_bytes();
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = Vec::with_capacity(18);
        code.extend([0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0]);
        if use_disp8 {
            code.extend([0x48 | r << 2 | r, 0x8D, 0x40 | low << 3 | low]);
            if low == 4 {
                code.push(0x24); // SIB: [r12 + disp8]
            }
            code.push((index * 8) as u8);
        } else {
            code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
            if low == 4 {
                code.push(0x24); // SIB: [r12 + disp32]
            }
            code.extend(disp32);
        }
        code.push(0xC3);
        debug_assert!(code.len() <= stride);
        // SAFETY: `block` holds 16 thunks of `stride` bytes and is still writable.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code.as_ptr(),
                block.add(usize::from(reg) * stride),
                code.len(),
            )
        };
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: flushing our newly emitted thunk page.
    unsafe {
        let _ = FlushInstructionCache(GetCurrentProcess(), block as _, 4096);
    }
    Ok((block as usize, stride))
}

/// One writable page within `rel32` reach of `[base, base + size)`. Leaked:
/// title code calls into it for the life of the process.
fn near(base: usize, size: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for TLS thunks within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub((k + 1) * GRANULE),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    4096,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("no free page near the image for TLS thunks")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads the thread's TLS array pointer the way title code does.
    fn tls_array() -> usize {
        let array: usize;
        // SAFETY: reads TEB.ThreadLocalStoragePointer.
        unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array) };
        array
    }

    #[test]
    fn loads_become_calls_that_yield_the_title_slot() {
        let page = near(tls_array as *const () as usize, 0).unwrap();
        // Test both disp8 (16-byte stride, index < 16) and disp32 (32-byte stride, index >= 16).
        for (index, expected_stride) in [(3u32, 16usize), (20u32, 32usize)] {
            let (thunks, stride) = thunks(near(page as usize, 4096).unwrap(), index).unwrap();
            assert_eq!(stride, expected_stride);
            // (before the load, REX, ModRM, after the load): each case returns
            // the loaded register in rax; r12 and r13 are saved, being callee-saved.
            let cases: [(&[u8], u8, u8, &[u8]); 4] = [
                (&[], 0x48, 0x04, &[0xC3]),                   // rax
                (&[], 0x4C, 0x04, &[0x4C, 0x89, 0xC0, 0xC3]), // r8
                (
                    &[0x41, 0x54],
                    0x4C,
                    0x24,
                    &[0x4C, 0x89, 0xE0, 0x41, 0x5C, 0xC3],
                ), // r12 (SIB required)
                (
                    &[0x41, 0x55],
                    0x4C,
                    0x2C,
                    &[0x4C, 0x89, 0xE8, 0x41, 0x5D, 0xC3],
                ), // r13 (low == 5)
            ];
            for (before, rex, modrm, after) in cases {
                let mut code = before.to_vec();
                code.extend([0x65, rex, 0x8B, modrm, 0x25, 0x58, 0, 0, 0]);
                code.extend(after);
                // SAFETY: the page is ours and writable.
                let bytes = unsafe { std::slice::from_raw_parts_mut(page, code.len()) };
                bytes.copy_from_slice(&code);
                assert_eq!(patch(bytes, page as usize, thunks, stride), 1);
                let mut old = 0;
                // SAFETY: our page, made executable to run the patched code.
                unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) };
                // SAFETY: the page holds the patched load and a return.
                let f: extern "system" fn() -> usize = unsafe { std::mem::transmute(page) };
                assert_eq!(
                    f(),
                    tls_array() + usize::from(index as u16) * 8,
                    "index {index} REX {rex:#x} ModRM {modrm:#x}"
                );
                // SAFETY: our page again.
                unsafe { VirtualProtect(page as _, 4096, PAGE_READWRITE, &mut old) };
            }
        }
    }
}
