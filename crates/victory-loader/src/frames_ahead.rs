//! How far the title may run ahead of the card (`VICTORY_TITLE_FRAMES_AHEAD=2`; off without it):
//! its own limit is changed at load from one frame in flight to two.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - Its present routine (+0x24846d0) presents (+0xcd72b0, which hands back a fence token: the
//!   queue in the top byte, the value the present raises it to below) and gives that token to
//!   +0x2474740, its frame limiter.
//! - The limiter keeps the tokens in a ring of two (+0x75ddb60, `count & 1`), with a count of
//!   tokens put (+0x75ddb78) and of tokens waited for (+0x75ddb74). It puts the new token, then,
//!   while more than one is outstanding, waits (+0x4fb0a50: its fence wait, a spin on the fence's
//!   value with `Sleep(0)`) for the oldest. So at the present of frame `n` the title waits until
//!   the card has finished frame `n - 1`, and only then begins frame `n + 1`: one frame in flight.
//!   Its flush (+0x126880, before resources are made again) calls it with -1 (no token) once per
//!   display buffer (+0xa9437b4, 2), which waits for every token.
//! - Nothing else reads the ring or the two counts.
//!
//! On the console the card keeps up; here every frame's lists are translated after the title
//! submits them, so the card's frame ends later than the title expects, the title waits, and the
//! card then waits for the title's next frame (lower part of Jason's house, 1440p, 1 Dec 2026: the
//! card idle ~13-14 ms of a ~40 ms frame).
//!
//! The patch lets two frames be in flight: the ring moves to four places of our own (the two
//! counts stay where they are), `count & 1` becomes `count & 3`, the wait runs while more than two
//! are outstanding, and the closing `mov edi, esi` (the waited count set to the put count, which
//! only holds for a limit of one) becomes a no-op, so the waited count is the one the loop kept.
//! The flush's two calls still wait for every token. The function's bytes are compared first (length
//! and BLAKE3 hash, past its TLS load; no bytes of the title are kept here), and the image is left alone if they differ.
//!
//! What may go wrong: per-frame data the title keeps in two halves by frame parity (some does:
//! `frame & 1` at a few places) is written for frame `n + 1` while the card may still run frame
//! `n - 1`. Memory the card reads in place is where that would show.

/// The limiter's offset in the image and its length; the BLAKE3 hash (hex) of its bytes from
/// `HASHED_FROM` on (before that lies its load of the thread's TLS array, which the loader turns into
/// a call of its own: `tls.rs`).
pub const LIMITER: usize = 0x247_4740;
pub const LIMITER_LEN: usize = 0x129;
pub const HASHED_FROM: usize = 0x17;
pub const LIMITER_HASH: &str = "26e610d6c77119cdf1f2b7e49619ad9549d73826d08fd60a86260ee1485985be";

/// Places in the limiter (offsets from its start) and what they hold.
/// `lea rbx, [rip + ring]`: the ring's address (the displacement is the last four bytes).
const LEA_RING: usize = 0x39;
/// `and eax, 1` where the token is put, and where the oldest is read.
const MASK_PUT: usize = 0x45;
const MASK_READ: usize = 0x5b;
/// `cmp ebp, 2` before the wait (`jb` past it), and `cmp ebp, 1` at the loop's end (`ja` back).
const CMP_FIRST: usize = 0x54;
const CMP_LOOP: usize = 0x73;
/// `mov edi, esi` after the loop.
const SET_WAITED: usize = 0x78;

/// The frames the title may have in flight that are asked for: `VICTORY_TITLE_FRAMES_AHEAD`, 2
/// (its own limit is 1; more than 2 would leave tokens its flush does not wait for). `None` when
/// unset or 1 (said why when it is something else).
pub fn asked() -> Option<u32> {
    let v = std::env::var("VICTORY_TITLE_FRAMES_AHEAD").ok()?;
    match v.trim() {
        "" | "1" => None,
        "2" => Some(2),
        other => {
            eprintln!("VIctory: VICTORY_TITLE_FRAMES_AHEAD={other}: expected 1 (the title's own) or 2");
            None
        }
    }
}

/// What became of the limiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// The changes for a limit of two, as (offset from the limiter's start, bytes), where `ring_disp`
/// is the displacement the `lea` takes to reach the ring of four. `None` if an instruction is not
/// the one expected.
pub fn changes(code: &[u8], ring_disp: i32) -> Option<Vec<(usize, Vec<u8>)>> {
    let at = |o: usize, want: &[u8]| code.get(o..o + want.len()).is_some_and(|b| b == want);
    let ok = at(LEA_RING, &[0x48, 0x8d, 0x1d])
        && at(MASK_PUT, &[0x83, 0xe0, 0x01])
        && at(MASK_READ, &[0x83, 0xe0, 0x01])
        && at(CMP_FIRST, &[0x83, 0xfd, 0x02])
        && at(CMP_LOOP, &[0x83, 0xfd, 0x01])
        && at(SET_WAITED, &[0x89, 0xf7]);
    if !ok {
        return None;
    }
    let d = ring_disp.to_le_bytes();
    Some(vec![
        (LEA_RING + 3, d.to_vec()),
        (MASK_PUT, vec![0x83, 0xe0, 0x03]),
        (MASK_READ, vec![0x83, 0xe0, 0x03]),
        (CMP_FIRST, vec![0x83, 0xfd, 0x03]),
        (CMP_LOOP, vec![0x83, 0xfd, 0x02]),
        (SET_WAITED, vec![0x66, 0x90]),
    ])
}

/// Memory for the ring of four, within reach of a `rip`-relative address at `at`.
#[cfg(windows)]
fn ring_near(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find_map(|place| {
        // SAFETY: reserves free memory at that address or fails.
        let got = unsafe { VirtualAlloc(place as *const _, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        (got != 0).then_some(got)
    })
}

/// Lets the title have two frames in flight (see the module's notes). Said in the log too.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let done = (|| {
        if LIMITER + LIMITER_LEN > size {
            return Patched::Failed("outside the image");
        }
        let at = base + LIMITER;
        // SAFETY: inside the mapped image (checked above).
        let code = unsafe { std::slice::from_raw_parts(at as *const u8, LIMITER_LEN) };
        if blake3::hash(&code[HASHED_FROM..]).to_hex().as_str() != LIMITER_HASH {
            return Patched::Differs;
        }
        let lea_end = at + LEA_RING + 7;
        let Some(ring) = ring_near(lea_end) else {
            return Patched::Failed("no memory within reach for the ring");
        };
        let Ok(disp) = i32::try_from(ring as i64 - lea_end as i64) else {
            return Patched::Failed("the ring is out of reach");
        };
        let Some(changes) = changes(code, disp) else {
            return Patched::Differs;
        };
        let mut old = 0;
        // SAFETY: the limiter's bytes, made writable for this and put back; nothing runs them yet.
        unsafe {
            if VirtualProtect(at as *const _, LIMITER_LEN, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            for (o, bytes) in &changes {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (at + o) as *mut u8, bytes.len());
            }
            VirtualProtect(at as *const _, LIMITER_LEN, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, LIMITER_LEN);
        }
        Patched::Done
    })();
    let offset = format_args!("{LIMITER:#x}");
    match done {
        Patched::Done => tracing::info!(site = %offset, "frames ahead: the title may have two frames in flight (VICTORY_TITLE_FRAMES_AHEAD=2)"),
        Patched::Differs => tracing::warn!(site = %offset, "frames ahead: not patched, the title's bytes there are not the ones expected (another build?)"),
        Patched::Failed(why) => tracing::warn!(site = %offset, why, "frames ahead: not patched"),
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in with the instructions the patch touches at their places (and `int3` elsewhere).
    fn stand_in() -> Vec<u8> {
        let mut c = vec![0xcc; LIMITER_LEN];
        c[LEA_RING..LEA_RING + 7].copy_from_slice(&[0x48, 0x8d, 0x1d, 0xe0, 0x93, 0x16, 0x05]);
        c[MASK_PUT..MASK_PUT + 3].copy_from_slice(&[0x83, 0xe0, 0x01]);
        c[MASK_READ..MASK_READ + 3].copy_from_slice(&[0x83, 0xe0, 0x01]);
        c[CMP_FIRST..CMP_FIRST + 3].copy_from_slice(&[0x83, 0xfd, 0x02]);
        c[CMP_LOOP..CMP_LOOP + 3].copy_from_slice(&[0x83, 0xfd, 0x01]);
        c[SET_WAITED..SET_WAITED + 2].copy_from_slice(&[0x89, 0xf7]);
        c
    }

    #[test]
    fn changes_widen_the_ring_and_the_limit() {
        let mut c = stand_in();
        let ch = changes(&c, -0x1234_5678).expect("the instructions are the expected ones");
        for (o, b) in &ch {
            c[*o..*o + b.len()].copy_from_slice(b);
        }
        assert_eq!(&c[LEA_RING..LEA_RING + 7], &[0x48, 0x8d, 0x1d, 0x88, 0xa9, 0xcb, 0xed]);
        assert_eq!(&c[MASK_PUT..MASK_PUT + 3], &[0x83, 0xe0, 0x03]);
        assert_eq!(&c[MASK_READ..MASK_READ + 3], &[0x83, 0xe0, 0x03]);
        assert_eq!(&c[CMP_FIRST..CMP_FIRST + 3], &[0x83, 0xfd, 0x03]);
        assert_eq!(&c[CMP_LOOP..CMP_LOOP + 3], &[0x83, 0xfd, 0x02]);
        assert_eq!(&c[SET_WAITED..SET_WAITED + 2], &[0x66, 0x90]);
        // Nothing else changed.
        let s = stand_in();
        let touched = |i: usize| ch.iter().any(|(o, b)| (*o..*o + b.len()).contains(&i));
        assert!((0..LIMITER_LEN).filter(|&i| !touched(i)).all(|i| c[i] == s[i]));
    }

    #[test]
    fn other_bytes_are_left_alone() {
        let mut c = stand_in();
        c[CMP_LOOP + 2] = 0x03;
        assert!(changes(&c, 0).is_none());
        assert!(changes(&c[..0x40], 0).is_none());
    }

    /// The limiter's loop as patched, run on its own: at the present of frame `n` it waits for the
    /// token of frame `n - 2`, every token is waited for once and in order, and the flush (two
    /// calls without a token) waits for all that are left.
    #[test]
    fn two_in_flight_waits_for_frame_n_minus_2() {
        struct L {
            ring: [i64; 4],
            put: u32,
            waited: u32,
            log: Vec<i64>,
        }
        impl L {
            fn call(&mut self, token: i64) {
                let c = self.put;
                let mut w = self.waited;
                self.put = c + 1;
                let mut out = (c + 1).wrapping_sub(w);
                self.ring[(c & 3) as usize] = token;
                if out >= 3 {
                    loop {
                        let t = self.ring[(w & 3) as usize];
                        if t != -1 {
                            self.log.push(t);
                        }
                        w += 1;
                        out -= 1;
                        if out <= 2 {
                            break;
                        }
                    }
                }
                self.waited = w;
            }
        }
        let mut l = L { ring: [0; 4], put: 0, waited: 0, log: Vec::new() };
        for n in 0..10 {
            l.call(100 + n);
            let want: Vec<i64> = (0..=n - 2).map(|k| 100 + k).collect();
            assert_eq!(l.log, want, "after the present of frame {n}");
        }
        l.call(-1);
        l.call(-1);
        assert_eq!(l.log, (0..10).map(|k| 100 + k).collect::<Vec<_>>());
    }
}
