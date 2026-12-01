//! The title's fence wait without spinning (`VICTORY_TITLE_FENCE_SLEEP=1`; off without it).
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets): +0x4fb0ad0 waits until a
//! fence's value (its address in `rdi`, read through the fence's method +0x60, which is ours and gives
//! the address of the value itself) reaches a target (`rsi`; reached when `(value - target)` has bit 55
//! clear). On the console it sleeps in `mwaitx` on the value's cache line; here `monitorx`/`mwaitx` are
//! a no-op and `pause` (console_insn), so the loop is: read, `pause`, read, `Sleep(0)` (+0x4fb0e90, at
//! +0x4fb0c22), its watchdog (+0x10a0c0), again. That keeps a thread running for as long as the card
//! works on what the title waits for (its frame limiter waits here every frame).
//!
//! The patch: the `call` to `Sleep(0)` at +0x4fb0c22 goes to a few bytes of ours that call
//! [`wait`] with the value's address and the target, which returns at once if the target is
//! reached, else waits on the value's address (`WaitOnAddress`, at most 1 ms): our fences wake
//! that address whenever they move (`victory-gpu`'s `fence::set`). The loop then reads the value
//! again as before. The bytes around the `call` are compared first (length and BLAKE3 hash; no bytes
//! of the title are kept here).

/// The bytes compared in the fence wait (from the read after its `mwaitx` to the jump back: the reads,
/// the `call` to `Sleep(0)`, the watchdog's call; its `monitorx`/`mwaitx` are patched before this
/// runs), their length and BLAKE3 hash (hex), and the place of the `call` to `Sleep(0)`.
pub const WINDOW: usize = 0x4fb_0c03;
pub const WINDOW_LEN: usize = 0x2e;
pub const WINDOW_HASH: &str = "9e4159c35329f8250575c315ce8e993d7f4f9d9a8dc06770bdc722ff583e88fa";
pub const CALL_SLEEP: usize = 0x4fb_0c22;

/// Whether it is asked for: `VICTORY_TITLE_FENCE_SLEEP=1`.
pub fn asked() -> bool {
    std::env::var_os("VICTORY_TITLE_FENCE_SLEEP").is_some_and(|v| v == "1")
}

/// Waits a little for the fence value at `value` to move, unless it already reached `target`
/// (the title's test: bit 55 of the difference clear; or the value is -1, a lost device).
///
/// # Safety
/// `value` is the address of a fence's value (8 bytes, aligned), as the title's loop reads it.
#[cfg(windows)]
pub unsafe extern "system" fn wait(value: *const u64, target: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    // SAFETY: the caller's promise; the value is only read.
    let now = unsafe { (*value.cast::<AtomicU64>()).load(Ordering::Acquire) };
    if now == u64::MAX || now.wrapping_sub(target) & (1 << 55) == 0 {
        return;
    }
    // SAFETY: waits until the value at `value` differs from `now`, or 1 ms passes.
    unsafe {
        windows_sys::Win32::System::Threading::WaitOnAddress(value.cast(), (&raw const now).cast(), 8, 1);
    }
}

/// The bytes that go between the title's `call` and [`wait`]: `mov rcx, rdi; mov rdx, rsi;
/// mov rax, wait; jmp rax` (the title's `call` left room for the callee's home space, as for
/// `Sleep`).
pub fn trampoline(to: u64) -> Vec<u8> {
    let mut c = vec![0x48, 0x89, 0xf9, 0x48, 0x89, 0xf2, 0x48, 0xb8];
    c.extend(to.to_le_bytes());
    c.extend([0xff, 0xe0]);
    c
}

/// What became of the fence wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Makes the title's fence wait sleep on the value instead of spinning. Said in the log too.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let done = (|| {
        if WINDOW + WINDOW_LEN > size {
            return Patched::Failed("outside the image");
        }
        // SAFETY: inside the mapped image (checked above).
        let code = unsafe { std::slice::from_raw_parts((base + WINDOW) as *const u8, WINDOW_LEN) };
        if blake3::hash(code).to_hex().as_str() != WINDOW_HASH || code[CALL_SLEEP - WINDOW] != 0xe8 {
            return Patched::Differs;
        }
        let site = base + CALL_SLEEP;
        let near = (site & !0xffff) as isize;
        let Some(stub) = (0x10_0000..0x7000_0000isize).step_by(0x10_0000).flat_map(|d| [near - d, near + d]).find_map(|place| {
            // SAFETY: reserves free memory at that address or fails.
            let got = unsafe { VirtualAlloc(place as *const _, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
            (got != 0).then_some(got)
        }) else {
            return Patched::Failed("no memory within reach for the stub");
        };
        let Ok(rel) = i32::try_from(stub as i64 - (site as i64 + 5)) else {
            return Patched::Failed("the stub is out of reach");
        };
        let tramp = trampoline(wait as unsafe extern "system" fn(*const u64, u64) as usize as u64);
        let mut old = 0;
        // SAFETY: our page, then the title's 5 bytes made writable for this and put back; nothing runs
        // them yet.
        unsafe {
            std::ptr::copy_nonoverlapping(tramp.as_ptr(), stub as *mut u8, tramp.len());
            VirtualProtect(stub as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old);
            if VirtualProtect(site as *const _, 5, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            let mut call = [0xe8, 0, 0, 0, 0];
            call[1..].copy_from_slice(&rel.to_le_bytes());
            std::ptr::copy_nonoverlapping(call.as_ptr(), site as *mut u8, 5);
            VirtualProtect(site as *const _, 5, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), site as *const _, 5);
            FlushInstructionCache(GetCurrentProcess(), stub as *const _, tramp.len());
        }
        Patched::Done
    })();
    let offset = format_args!("{CALL_SLEEP:#x}");
    match done {
        Patched::Done => tracing::info!(site = %offset, "fence wait: the title sleeps on the fence's value instead of spinning (VICTORY_TITLE_FENCE_SLEEP=1)"),
        Patched::Differs => tracing::warn!(site = %offset, "fence wait: not patched, the title's bytes there are not the ones expected (another build?)"),
        Patched::Failed(why) => tracing::warn!(site = %offset, why, "fence wait: not patched"),
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trampoline_passes_the_value_and_target() {
        let t = trampoline(0x1122_3344_5566_7788);
        assert_eq!(&t[..6], &[0x48, 0x89, 0xf9, 0x48, 0x89, 0xf2], "mov rcx, rdi; mov rdx, rsi");
        assert_eq!(&t[6..8], &[0x48, 0xb8], "mov rax, imm64");
        assert_eq!(&t[8..16], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&t[16..], &[0xff, 0xe0], "jmp rax");
    }

    #[cfg(windows)]
    #[test]
    fn wait_returns_at_once_when_reached_and_after_a_change_otherwise() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let v = AtomicU64::new(10);
        let t = std::time::Instant::now();
        // SAFETY: a value of ours.
        unsafe { wait(v.as_ptr(), 10) };
        // SAFETY: as above.
        unsafe { wait(v.as_ptr(), 3) };
        assert!(t.elapsed() < std::time::Duration::from_millis(50));
        let v = std::sync::Arc::new(v);
        let w = v.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            w.store(11, Ordering::Release);
            // SAFETY: wakes waiters on our own value.
            unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(w.as_ptr().cast()) };
        });
        // Not reached: returns after the change or 1 ms, whichever is first; either way it returns.
        // SAFETY: as above.
        unsafe { wait(v.as_ptr(), 11) };
        h.join().unwrap();
        // 56-bit wrap: a value just below the target "behind" by the title's test.
        let near_wrap = AtomicU64::new(0x00ff_ffff_ffff_fff0);
        let t = std::time::Instant::now();
        // SAFETY: as above.
        unsafe { wait(near_wrap.as_ptr(), 0x00ff_ffff_ffff_fff0) };
        assert!(t.elapsed() < std::time::Duration::from_millis(50));
    }
}
