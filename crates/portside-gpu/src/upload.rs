//! Memory `allocate_upload` (`list.rs`) hands out: the title's CPU writes
//! it and its shaders read it at the same address (the structure builder's
//! instance descriptions lie there).
//!
//! The console's GPU addresses have 40 bits, and a translated shader that
//! reads by address has no more (`portside_shader`'s `Lower::memory`): memory
//! from the process heap lies above 2^40 and was read at another address, as
//! zeros. So this memory is taken in blocks of 64 KiB out of arenas in
//! [4 GiB, 2^37), as upstream Portside 0f637570 and 6d021fe3 place it (there
//! an allocation of its own each). An arena is a title buffer to the host
//! copies ([`crate::shadow`]) and lives as long as the process: the directory
//! of memory by address ([`crate::memory`]) keeps the copy it found at an
//! address for good, so the same addresses must stay the same copy.
//! `PORTSIDE_UPLOAD_LOW=0`: from the process heap, as before.

use std::sync::{Mutex, OnceLock};

/// What blocks are cut on: a page of the directory of memory by address.
const BLOCK: usize = 64 << 10;
/// An arena's size, if one request does not need more.
const ARENA: usize = 4 << 20;

/// Compact 64-bit word bitset tracking occupied blocks in an [`Arena`] with
/// O(1) full-arena rejection (`free`) and next-fit cursor (`hint`).
///
/// Invariant: bit `i` (`0 <= i < len`) in `words[i >> 6]` is `1` when block `i`
/// is handed out and `0` when free; padding bits `len..words.len() * 64` are
/// always `1` so free-bit scans never wander past `len`.
struct Bitset {
    words: Vec<u64>,
    len: usize,
    free: usize,
    hint: usize,
}

impl Bitset {
    fn new(len: usize) -> Self {
        let word_count = len.div_ceil(64);
        let mut words = vec![0u64; word_count];
        let rem = len & 63;
        if rem != 0 {
            words[word_count - 1] = !0u64 << rem;
        }
        Self {
            words,
            len,
            free: len,
            hint: 0,
        }
    }

    fn new_with_prefix_taken(len: usize, taken: usize) -> Self {
        let mut bits = Self::new(len);
        bits.set_taken(0, taken);
        bits.hint = if taken < len { taken } else { 0 };
        bits
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn free_blocks(&self) -> usize {
        self.free
    }

    fn set_taken(&mut self, first: usize, n: usize) {
        if n == 0 {
            return;
        }
        debug_assert!(first + n <= self.len);
        let end = first + n;
        let start_word = first >> 6;
        let start_bit = first & 63;
        let end_word = (end - 1) >> 6;
        let end_bit = ((end - 1) & 63) + 1;
        let first_mask = !0u64 << start_bit;
        let last_mask = !0u64 >> (64 - end_bit);
        let mut newly_set = 0usize;
        if start_word == end_word {
            let mask = first_mask & last_mask;
            let w = &mut self.words[start_word];
            newly_set += (!*w & mask).count_ones() as usize;
            *w |= mask;
        } else {
            let w0 = &mut self.words[start_word];
            newly_set += (!*w0 & first_mask).count_ones() as usize;
            *w0 |= first_mask;
            for w in &mut self.words[(start_word + 1)..end_word] {
                newly_set += (!*w).count_ones() as usize;
                *w = !0u64;
            }
            let wl = &mut self.words[end_word];
            newly_set += (!*wl & last_mask).count_ones() as usize;
            *wl |= last_mask;
        }
        self.free -= newly_set;
    }

    fn clear_taken(&mut self, first: usize, n: usize) {
        if n == 0 {
            return;
        }
        debug_assert!(first + n <= self.len);
        let end = first + n;
        let start_word = first >> 6;
        let start_bit = first & 63;
        let end_word = (end - 1) >> 6;
        let end_bit = ((end - 1) & 63) + 1;
        let first_mask = !0u64 << start_bit;
        let last_mask = !0u64 >> (64 - end_bit);
        let mut newly_cleared = 0usize;
        if start_word == end_word {
            let mask = first_mask & last_mask;
            let w = &mut self.words[start_word];
            newly_cleared += (*w & mask).count_ones() as usize;
            *w &= !mask;
        } else {
            let w0 = &mut self.words[start_word];
            newly_cleared += (*w0 & first_mask).count_ones() as usize;
            *w0 &= !first_mask;
            for w in &mut self.words[(start_word + 1)..end_word] {
                newly_cleared += w.count_ones() as usize;
                *w = 0;
            }
            let wl = &mut self.words[end_word];
            newly_cleared += (*wl & last_mask).count_ones() as usize;
            *wl &= !last_mask;
        }
        self.free += newly_cleared;
    }

    /// First run of `n` consecutive free (`0`) bits within `[start, end)`.
    fn find_gap_in_range(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        if n == 0 {
            return Some(start);
        }
        if end <= start || end - start < n {
            return None;
        }
        let w_start = start >> 6;
        let w_end = (end - 1) >> 6;
        let mut run_start = 0usize;
        let mut run_len = 0usize;
        for w in w_start..=w_end {
            let mut word = self.words[w];
            let base = w << 6;
            if w == w_start {
                let lo = start & 63;
                if lo != 0 {
                    word |= (1u64 << lo) - 1;
                }
            }
            if w == w_end {
                let hi = ((end - 1) & 63) + 1;
                if hi < 64 {
                    word |= !0u64 << hi;
                }
            }
            if word == 0 {
                if run_len == 0 {
                    run_start = base;
                }
                run_len += 64;
                if run_len >= n {
                    return Some(run_start);
                }
                continue;
            }
            if word == u64::MAX {
                run_len = 0;
                continue;
            }
            let mut pos = 0usize;
            if run_len > 0 {
                let tz = word.trailing_zeros() as usize;
                if run_len + tz >= n {
                    return Some(run_start);
                }
                run_len = 0;
                pos = tz;
            }
            while pos < 64 {
                let ones = (word >> pos).trailing_ones() as usize;
                pos += ones;
                if pos >= 64 {
                    break;
                }
                let rem = word >> pos;
                if rem == 0 {
                    let tail = 64 - pos;
                    if tail >= n {
                        return Some(base + pos);
                    }
                    run_start = base + pos;
                    run_len = tail;
                    break;
                }
                let zeros = rem.trailing_zeros() as usize;
                if zeros >= n {
                    return Some(base + pos);
                }
                pos += zeros;
            }
        }
        None
    }

    /// Next-fit search for `n` consecutive free blocks starting from `self.hint`
    /// and wrapping around to `0` if needed.
    fn find_gap(&self, n: usize) -> Option<usize> {
        if n == 0 {
            return Some(self.hint.min(self.len));
        }
        if n > self.free || self.len == 0 {
            return None;
        }
        if n == 1 {
            let start_word = self.hint >> 6;
            let start_bit = self.hint & 63;
            let tail = !self.words[start_word] & (!0u64 << start_bit);
            if tail != 0 {
                return Some((start_word << 6) + tail.trailing_zeros() as usize);
            }
            for (offset, &word) in self.words[(start_word + 1)..].iter().enumerate() {
                let free = !word;
                if free != 0 {
                    return Some(((start_word + 1 + offset) << 6) + free.trailing_zeros() as usize);
                }
            }
            for (w, &word) in self.words[..start_word].iter().enumerate() {
                let free = !word;
                if free != 0 {
                    return Some((w << 6) + free.trailing_zeros() as usize);
                }
            }
            if start_bit != 0 {
                let head = !self.words[start_word] & ((1u64 << start_bit) - 1);
                if head != 0 {
                    return Some((start_word << 6) + head.trailing_zeros() as usize);
                }
            }
            return None;
        }
        if self.len - self.hint >= n
            && let Some(first) = self.find_gap_in_range(self.hint, self.len, n)
        {
            return Some(first);
        }
        if self.hint > 0 {
            let wrap_end = self.hint.saturating_add(n - 1).min(self.len);
            return self.find_gap_in_range(0, wrap_end, n);
        }
        None
    }

    /// Allocates `n` contiguous blocks using next-fit and advances `self.hint`.
    fn alloc(&mut self, n: usize) -> Option<usize> {
        let first = self.find_gap(n)?;
        self.set_taken(first, n);
        let next = first + n;
        self.hint = if next < self.len { next } else { 0 };
        Some(first)
    }

    /// Number of consecutive occupied blocks starting at `first`.
    fn taken_run_from(&self, first: usize) -> usize {
        if first >= self.len {
            return 0;
        }
        let max_run = self.len - first;
        let mut w = first >> 6;
        let bit = first & 63;
        let first_ones = (self.words[w] >> bit).trailing_ones() as usize;
        let mut count = first_ones;
        if first_ones == 64 - bit {
            w += 1;
            while w < self.words.len() && count < max_run {
                let word = self.words[w];
                if word == u64::MAX {
                    count += 64;
                    w += 1;
                } else {
                    count += word.trailing_ones() as usize;
                    break;
                }
            }
        }
        count.min(max_run)
    }
}

struct Arena {
    at: usize,
    /// Per-block occupancy bitset, free count, and next-fit cursor.
    blocks: Bitset,
}

/// Arenas kept sorted by `at` so `Drop` and [`block`] locate an arena in O(log A).
static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());

/// Upload memory of one request, zeroed, given back when dropped.
pub(crate) struct Upload(Kind);

enum Kind {
    /// Address, bytes.
    Low(usize, usize),
    Heap(Vec<u8>),
}

fn low() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_UPLOAD_LOW").is_none_or(|v| v != "0"))
}

/// The first place of `n` free blocks side by side (test adapter over [`Bitset`]).
#[cfg(test)]
fn gap(taken: &[bool], n: usize) -> Option<usize> {
    let mut bits = Bitset::new(taken.len());
    for (i, &t) in taken.iter().enumerate() {
        if t {
            bits.set_taken(i, 1);
        }
    }
    bits.find_gap(n)
}

const MEM_WRITE_WATCH: u32 = 0x20_0000;
const MEM_TOP_DOWN: u32 = 0x10_0000;

/// `VirtualAlloc2` in [4 GiB, 2^37): its address, or the error.
fn allocate_in_window(len: usize, kind: u32) -> Result<usize, u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
    };
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: (1usize << 32) as *mut _,
        HighestEndingAddress: ((1usize << 37) - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation; the parameter points at `requirements`,
    // which outlives the call.
    let at = unsafe { VirtualAlloc2(std::ptr::null_mut(), std::ptr::null(), len, kind, PAGE_READWRITE, &mut parameter, 1) }
        as usize;
    if at == 0 {
        // SAFETY: plain call.
        Err(unsafe { GetLastError() })
    } else {
        Ok(at)
    }
}

/// Pieces of address space in [4 GiB, 2^37), [`EARLY_PIECE`] each, reserved
/// at the start (`PORTSIDE_LOW_EARLY_MB`, 3,200 with the structure
/// builder, else 0). [`reserve`] commits a whole one for a request of that
/// size (an arena of memory by address) before it looks for room.
///
/// By the time the builder runs, the title's mappings and ours fill that
/// range: no 64 MiB gap was left after 19 of the builder's arenas (RTX 4090,
/// 11-27), and the pages it could not hold read zeros (broken reflections,
/// flicker). Reserved before the title spreads, the range costs no memory
/// until a piece is committed. Each piece is a reservation of its own: as
/// one reservation of 3.2 GB the submissions' write-watch askings ran
/// across the arenas in single long walks, 2 ms a frame more.
static EARLY: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// The size of an [`EARLY`] piece: `memory.rs`'s `ARENA`.
const EARLY_PIECE: usize = 64 << 20;

/// Reserves [`EARLY`]; once, as early as the host is made.
pub(crate) fn reserve_early() {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let builder = std::env::var_os("PORTSIDE_BVH_BUILDER").is_some_and(|v| v == "1");
        let mb = std::env::var("PORTSIDE_LOW_EARLY_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(if builder { 3200 } else { 0 });
        let mut early = EARLY.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..(mb << 20) / EARLY_PIECE {
            let Ok(at) = allocate_in_window(EARLY_PIECE, MEM_RESERVE | MEM_WRITE_WATCH) else {
                break;
            };
            early.push(at);
        }
        // The lowest first.
        early.sort_unstable_by(|a, b| b.cmp(a));
        if mb > 0 {
            tracing::info!(mb, pieces = early.len(), "low memory reserved early (PORTSIDE_LOW_EARLY_MB)");
        }
    });
}

/// A whole [`EARLY`] piece, committed, for a request of its size.
fn from_early(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    if len != EARLY_PIECE {
        return None;
    }
    let at = EARLY.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    // SAFETY: a reservation of our own, not committed before.
    let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) } as usize;
    (done == at).then_some(at)
}

/// The address space every run reserves first thing ([`reserve_space`]),
/// at the top of [4 GiB, 2^37): [`POOL_PIECES`] reservations of
/// [`EARLY_PIECE`] (one each, for the write-watch walks as above), before
/// anything else can fill that window. On players' PCs it was full by the
/// first ray-traced frame (the title's 2 GiB pool went above 2^37 there):
/// the first upload asked for failed, and the title threw "D3D12 XDXR
/// Error: Failed to allocate upload buffer" and ended the game (RTX 4090,
/// 5080, 5090, 11-27).
const POOL_PIECES: usize = 32;

/// Per piece of the pool: its start and how much of it is handed out.
static POOL: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Reserves the pool (address space only, nothing committed). Called first
/// thing in `main`; [`reserve`] does it otherwise.
pub fn reserve_space() {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..POOL_PIECES {
            let Ok(at) = allocate_in_window(EARLY_PIECE, MEM_RESERVE | MEM_WRITE_WATCH | MEM_TOP_DOWN) else {
                break;
            };
            pool.push((at, 0));
        }
    });
}

/// `len` bytes of the pool committed, from the first piece with room.
fn from_pool(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    static TOLD: std::sync::Once = std::sync::Once::new();
    let len = len.div_ceil(BLOCK) * BLOCK;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    TOLD.call_once(|| {
        let lowest = pool.iter().map(|p| p.0).min().unwrap_or(0);
        tracing::info!(
            pieces = pool.len(),
            lowest = format_args!("{lowest:#x}"),
            "address space for memory shaders read by address, reserved at the start"
        );
    });
    let (start, used) = pool.iter_mut().find(|(_, used)| EARLY_PIECE - *used >= len)?;
    let want = *start + *used;
    // SAFETY: committing pages of our own reservation, none handed out before.
    let at = unsafe { VirtualAlloc(want as *const _, len, MEM_COMMIT, PAGE_READWRITE) } as usize;
    (at == want).then(|| {
        *used += len;
        at
    })
}

/// Fresh zeroed memory in [4 GiB, 2^37) (where the directory of memory by
/// address reaches, `MEMORY_PAGES`), write-watched as the title's own
/// pools are (copies then take only written pages). From [`EARLY`], then
/// the pool, then wherever the window has room. A search of a full window
/// takes long in the kernel; after one failed, none is made for a second
/// (PR #88: thousands of searches a frame, 30 s frames, the title's
/// watchdog).
pub(crate) fn reserve(len: usize) -> Option<usize> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    static FAILED_AT_MS: AtomicU64 = AtomicU64::new(0);
    static FAILURES: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    reserve_space();
    if let Some(at) = from_early(len).or_else(|| from_pool(len)) {
        return Some(at);
    }
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let failed = FAILED_AT_MS.load(Relaxed);
    if failed != 0 && now < failed + 1000 {
        return None;
    }
    match allocate_in_window(len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH) {
        Ok(at) => Some(at),
        Err(error) => {
            FAILED_AT_MS.store(now, Relaxed);
            let n = FAILURES.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    bytes = len,
                    error,
                    times = n,
                    "no room left below 2^37 for memory shaders read by address; none looked for again for a second"
                );
            }
            None
        }
    }
}

impl Upload {
    pub(crate) fn new(len: usize) -> Option<Upload> {
        if !low() {
            return Some(Upload(Kind::Heap(vec![0; len])));
        }
        let n = len.max(1).div_ceil(BLOCK);
        // Fast path: scan existing arenas under `ARENAS`, skipping any arena
        // with fewer than `n` free blocks in O(1), and drop the lock before
        // zeroing so sibling title recording threads never stall on memset.
        let reused_at = {
            let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
            arenas.iter_mut().find_map(|arena| {
                if arena.blocks.free_blocks() < n {
                    return None;
                }
                let first = arena.blocks.alloc(n)?;
                Some(arena.at + first * BLOCK)
            })
        };
        if let Some(at) = reused_at {
            // SAFETY: the `[first..first + n)` blocks were carved exclusively
            // from `arena` for this `Upload`.
            unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
            return Some(Upload(Kind::Low(at, len)));
        }

        // Slow path: reserve and register a new arena completely outside
        // `ARENAS` so `VirtualAlloc`/`VirtualAlloc2` and `shadow::register`
        // never stall other title recording threads.
        let blocks = n.max(ARENA / BLOCK);
        let Some(at) = reserve(blocks * BLOCK) else {
            // Better than null, which the title throws on, ending
            // the game: its shaders may read zeros from this.
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| {
                tracing::warn!(
                    bytes = len,
                    "an upload from the process heap instead: ray tracing may miss some of it"
                );
            });
            return Some(Upload(Kind::Heap(vec![0; len])));
        };
        crate::shadow::register(at, at as u64, (blocks * BLOCK) as u64);
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes = blocks * BLOCK,
            "memory for lists' uploads, where shaders reach it by address"
        );
        // Pre-carve `[0..n)` before publishing the arena. Pages freshly
        // committed by `reserve` are OS-guaranteed zeroed; skipping
        // `write_bytes` avoids faulting untouched pages and dirtying
        // `MEM_WRITE_WATCH`.
        let arena = Arena {
            at,
            blocks: Bitset::new_with_prefix_taken(blocks, n),
        };
        {
            let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
            let pos = arenas.partition_point(|a| a.at < arena.at);
            arenas.insert(pos, arena);
        }
        Some(Upload(Kind::Low(at, len)))
    }

    pub(crate) fn start(&mut self) -> *mut u8 {
        match &mut self.0 {
            Kind::Low(at, _) => *at as *mut u8,
            Kind::Heap(block) => block.as_mut_ptr(),
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let Kind::Low(at, len) = self.0 else { return };
        let n = len.max(1).div_ceil(BLOCK);
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(idx) = arenas.partition_point(|a| a.at <= at).checked_sub(1) else {
            return;
        };
        let arena = &mut arenas[idx];
        if at < arena.at + arena.blocks.len() * BLOCK {
            let first = (at - arena.at) / BLOCK;
            arena.blocks.clear_taken(first, n);
        }
    }
}

/// The block handed out that holds `address`: its start and bytes (whole
/// [`BLOCK`]s).
pub(crate) fn block(address: usize) -> Option<(usize, usize)> {
    let arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    let idx = arenas.partition_point(|a| a.at <= address).checked_sub(1)?;
    let arena = &arenas[idx];
    if address >= arena.at + arena.blocks.len() * BLOCK {
        return None;
    }
    let first = (address - arena.at) / BLOCK;
    let n = arena.blocks.taken_run_from(first);
    (n > 0).then_some((arena.at + first * BLOCK, n * BLOCK))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_lie_below_40_bits_and_are_used_again_zeroed() {
        let mut a = Upload::new(100).unwrap();
        let mut b = Upload::new(BLOCK + 1).unwrap();
        let (pa, pb) = (a.start(), b.start());
        assert!((pa as usize) >= 1 << 32 && (pb as usize) + 2 * BLOCK <= 1 << 40);
        assert!((pa as usize).is_multiple_of(BLOCK) && pa != pb);
        // SAFETY: 100 bytes were handed out.
        unsafe { pa.write_bytes(0xab, 100) };
        drop(a);
        // The lowest free place (another test may have taken it meanwhile;
        // zeroed either way).
        let mut c = Upload::new(100).unwrap();
        // SAFETY: as above.
        assert!(unsafe { std::slice::from_raw_parts(c.start(), 100) }.iter().all(|&x| x == 0));
        // More than an arena.
        let mut d = Upload::new(ARENA + 1).unwrap();
        // SAFETY: the bytes were handed out.
        unsafe { d.start().add(ARENA).write(1) };
        drop(b);
    }

    #[test]
    fn the_pool_is_reserved_in_the_window_and_handed_out_once() {
        reserve_space();
        assert!(!POOL.lock().unwrap().is_empty(), "the pool is reserved");
        let a = reserve(100).unwrap();
        let b = reserve(BLOCK).unwrap();
        // Larger than a piece: from the window.
        let c = reserve(EARLY_PIECE + BLOCK).unwrap();
        for at in [a, b, c] {
            assert!(at >= 1 << 32 && at + BLOCK <= 1 << 37 && at.is_multiple_of(BLOCK));
        }
        assert!(a != b);
        // SAFETY: committed, at least a block each.
        unsafe {
            assert_eq!(*(a as *const u8), 0);
            (b as *mut u8).add(BLOCK - 1).write(7);
        }
    }

    #[test]
    fn a_gap_is_blocks_side_by_side() {
        assert_eq!(gap(&[true, false, true, false, false, true], 1), Some(1));
        assert_eq!(gap(&[true, false, true, false, false, true], 2), Some(3));
        assert_eq!(gap(&[true, false, true, false, false, true], 3), None);
    }

    #[test]
    fn bitset_multi_block_next_fit_wraparound_and_coalesce() {
        // 130 blocks spans 3 u64 words with 62 occupied padding bits in word 2.
        let mut b = Bitset::new(130);
        assert_eq!(b.len(), 130);
        assert_eq!(b.free_blocks(), 130);

        assert_eq!(b.alloc(60), Some(0));
        assert_eq!(b.hint, 60);
        // Crosses the 64-bit word boundary (blocks 60..68).
        assert_eq!(b.alloc(8), Some(60));
        assert_eq!(b.hint, 68);
        assert_eq!(b.alloc(60), Some(68));
        assert_eq!(b.hint, 128);
        assert_eq!(b.free_blocks(), 2);
        assert_eq!(b.taken_run_from(0), 128);
        assert_eq!(b.taken_run_from(60), 68);
        assert_eq!(b.taken_run_from(128), 0);

        // O(1) rejection when fewer than `n` blocks remain, then exact tail fit.
        assert_eq!(b.alloc(3), None);
        assert_eq!(b.alloc(2), Some(128));
        assert_eq!(b.hint, 0);
        assert_eq!(b.free_blocks(), 0);
        // Padding bits beyond `len` must never be counted as taken.
        assert_eq!(b.taken_run_from(128), 2);
        assert_eq!(b.taken_run_from(63), 67);
        assert_eq!(b.alloc(1), None);

        // Free two adjacent ranges across the word boundary and coalesce them.
        b.clear_taken(60, 8);
        b.clear_taken(68, 6);
        assert_eq!(b.free_blocks(), 14);
        assert_eq!(b.taken_run_from(60), 0);
        assert_eq!(b.taken_run_from(74), 56);
        assert_eq!(b.alloc(12), Some(60));
        assert_eq!(b.hint, 72);
        assert_eq!(b.free_blocks(), 2);

        // Multi-block wraparound when the only fitting gap straddles `hint`.
        let mut s = Bitset::new(130);
        assert_eq!(s.alloc(62), Some(0));
        assert_eq!(s.alloc(2), Some(62));
        s.set_taken(66, 64);
        s.clear_taken(62, 2);
        assert_eq!(s.hint, 64);
        assert_eq!(s.free_blocks(), 4);
        assert_eq!(s.alloc(4), Some(62));
        assert_eq!(s.hint, 66);
        assert_eq!(s.free_blocks(), 0);

        // Single-block next-fit cursor advancement and wraparound.
        let mut c = Bitset::new(64);
        for i in 0..64 {
            assert_eq!(c.alloc(1), Some(i));
        }
        assert_eq!(c.hint, 0);
        assert_eq!(c.free_blocks(), 0);
        c.clear_taken(5, 1);
        c.clear_taken(50, 1);
        assert_eq!(c.alloc(1), Some(5));
        assert_eq!(c.hint, 6);
        c.clear_taken(2, 1);
        assert_eq!(c.alloc(1), Some(50));
        assert_eq!(c.hint, 51);
        assert_eq!(c.alloc(1), Some(2));
        assert_eq!(c.hint, 3);
        assert_eq!(c.free_blocks(), 0);

        // End-to-end `Upload` + `block()` lookup with binary-searched `ARENAS`.
        let mut u = Upload::new(2 * BLOCK).unwrap();
        let ptr = u.start() as usize;
        let (start, bytes) = block(ptr + 123).unwrap();
        assert_eq!(start, ptr);
        assert!(bytes >= 2 * BLOCK);
    }
}
