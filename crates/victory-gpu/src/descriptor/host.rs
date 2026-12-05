//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::{Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// Bound dynamic raw views to their host buffer. Set VICTORY_RAW_VIEW_CLAMP=0
/// to use the requested range without querying the host width. From
/// fxceless/victory-fork pull request 1266 by lichenlang89 (dd5e8c9e), as
/// carried in CuteBooty/victory-8gb.
fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEW_CLAMP").is_none_or(|v| v != "0"))
}

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

/// Cache-line padded mutex so neighbouring sharded slot locks never
/// false-share across recording and heap-sync threads.
#[repr(align(64))]
struct PaddedMutex(Mutex<()>);

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    locks: [PaddedMutex; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made { keys, locks: [const { PaddedMutex(Mutex::new(())) }; Self::LOCKS] }
    }

    /// The lock slot `index` is made under. Neighbours have different ones.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.lock_by_id(Self::lock_id(index))
    }

    #[inline]
    fn lock_id(index: u32) -> usize {
        index as usize % Self::LOCKS
    }

    fn lock_by_id(&self, id: usize) -> std::sync::MutexGuard<'_, ()> {
        self.locks[id].0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lock `id` if nobody holds it.
    fn try_lock_by_id(&self, id: usize) -> Option<std::sync::MutexGuard<'_, ()>> {
        match self.locks[id].0.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// The locks `ids` (ascending, each once), all held together: a batch of
    /// the heaps' records commits its slots under them
    /// ([`HostHeap::mirror_words_batch`]).
    ///
    /// With [`made_backoff`], none of them is held while this waits for
    /// another: they are tried in turn, and at one that is held the others
    /// are let go, that one is waited for alone (and kept), and the rest
    /// tried again. Taken in order and waited for one by one, as before, a
    /// batch held the first of its 64 while it waited for the next behind
    /// another batch, which waited behind a third: the title's job threads,
    /// which write views into slots under those locks, waited 2.2 ms a
    /// frame (3.8 ms in one go) for the `victory-records` helpers, and the
    /// locks with the lowest numbers (taken first, so held longest) were the
    /// ones waited for (timeline2, 2026-11-30). What is done under them is
    /// unchanged; only no one waits while holding one. After
    /// [`BACKOFF_ROUNDS`] rounds it takes them in order, as before (never a
    /// deadlock: ascending).
    fn lock_all(&self, ids: &[usize]) -> Vec<std::sync::MutexGuard<'_, ()>> {
        if !made_backoff() {
            return ids.iter().map(|&id| self.lock_by_id(id)).collect();
        }
        let mut held: Vec<Option<std::sync::MutexGuard<'_, ()>>> = ids.iter().map(|_| None).collect();
        for _ in 0..BACKOFF_ROUNDS {
            let mut busy = None;
            for (n, &id) in ids.iter().enumerate() {
                if held[n].is_some() {
                    continue;
                }
                match self.try_lock_by_id(id) {
                    Some(guard) => held[n] = Some(guard),
                    None => {
                        busy = Some(n);
                        break;
                    }
                }
            }
            let Some(n) = busy else {
                return held.into_iter().flatten().collect();
            };
            MADE_BACKOFFS.fetch_add(1, Ordering::Relaxed);
            held.iter_mut().for_each(|guard| *guard = None);
            // Holding none of them: waits for this one alone.
            held[n] = Some(self.lock_by_id(ids[n]));
        }
        held.iter_mut().for_each(|guard| *guard = None);
        ids.iter().map(|&id| self.lock_by_id(id)).collect()
    }
}

/// Dynamic tables not made for want of free slots after every wait (each
/// one's draw or dispatch is left out of its frame: a canopy gone for a frame
/// was one), their slots, and tables made only after waiting for the card,
/// since the start. Counted in every build; the frame line shows them. (A
/// refused ask of the pool alone says little: a list asks for a 128-slot slab
/// first and may get its table's own few slots right after.)
pub(crate) static TABLES_NOT_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A table that was made only after waiting for the card: counted, and the
/// pool counts as low for [`take_room_low_percent`].
pub(crate) fn note_table_waited() {
    ROOM_LOW.store(0, Ordering::Relaxed);
    TABLES_NOT_MADE[2].fetch_add(1, Ordering::Relaxed);
}

/// The fewest free slots a dynamic pool had left after a take since
/// [`take_room_low_percent`] last looked (0 after a table not made), and the
/// slots of the biggest pool.
static ROOM_LOW: AtomicU64 = AtomicU64::new(u64::MAX);
static ROOM_POOL: AtomicU64 = AtomicU64::new(0);

/// The fewest free dynamic slots since the last call, in percent of the
/// pool (100: nothing taken meanwhile, or no pool).
pub(crate) fn take_room_low_percent() -> u64 {
    let low = ROOM_LOW.swap(u64::MAX, Ordering::Relaxed);
    let pool = ROOM_POOL.load(Ordering::Relaxed);
    if pool == 0 || low == u64::MAX {
        return 100;
    }
    low.min(pool) * 100 / pool
}

/// Counts a table not made and, at most every 200 ms, says so with the time,
/// so a frame that lost a draw can be matched with recorded frames.
pub(crate) fn note_table_not_made(n: u32, free: u32) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LOGGED_MS: AtomicU64 = AtomicU64::new(0);
    static LOGGED_COUNT: AtomicU64 = AtomicU64::new(0);
    ROOM_LOW.store(0, Ordering::Relaxed);
    let all = TABLES_NOT_MADE[0].fetch_add(1, Ordering::Relaxed) + 1;
    TABLES_NOT_MADE[1].fetch_add(u64::from(n), Ordering::Relaxed);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let last = LOGGED_MS.load(Ordering::Relaxed);
    if (last == 0 || now >= last + 200)
        && LOGGED_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let before = LOGGED_COUNT.swap(all, Ordering::Relaxed);
        tracing::info!(
            "dynamic tables not made (no free slots, after waiting): {} since the last such line, {all} since the start; this one {n} slots, {free} free",
            all - before
        );
    }
}

/// Rounds of [`Made::lock_all`] before it waits for the locks in order.
const BACKOFF_ROUNDS: usize = 16;

/// Times [`Made::lock_all`] let go of what it held to wait for a lock alone.
pub(crate) static MADE_BACKOFFS: AtomicU64 = AtomicU64::new(0);

/// Whether a batch of the heaps' records waits for a slot lock holding none
/// of the others ([`Made::lock_all`]; `VICTORY_MADE_BACKOFF=0`: in order,
/// holding those taken, as before). Read once. On by default: the same locks
/// are held for the same work, only taken otherwise.
fn made_backoff() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MADE_BACKOFF").is_none_or(|v| v != "0"))
}

/// Whether a view the title's own thread writes into a slot whose lock a
/// helper holds is left to the next holder instead of waited for
/// (`VICTORY_MIRROR_OWE=1`; off by default: waited for, as before). Read
/// once ([`HostHeap::mirror_or_owe`]).
///
/// The title needs nothing back from the write: it only has to be in the host
/// heap before anything of ours reads the slot for work the title sent after
/// it. Such a write is made by the next `mirror` of that slot before its own
/// (the slot's lock taken: [`HostHeap::lock_slot`]), and all of them by
/// [`super::settle_owed`] where a chunk of a list's calls begins to be
/// translated, where a round of the heaps' records and a submission begin,
/// and at the heap passes over buffers and textures, each from the record the
/// title has there then (a later write of the slot is never undone by an
/// earlier one). Off by default: what else reads a slot's host state without
/// its lock between the write and those points (flips, evictions, slots of
/// textures found unmapped) sees it as before the write, which a waited-for
/// write never let it; and a write after the title sent a list, while the
/// list waits on the card, is made at the next of those points.
pub(crate) fn mirror_owe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_OWE").is_some_and(|v| v == "1"))
}

/// Writes owed to the slots' locks ([`mirror_owe`]), in all heaps: none is
/// looked for while this is 0.
static OWED_ANY: AtomicU64 = AtomicU64::new(0);

/// Writes owed, since the start: left to the lock's next holder, made by
/// that slot's next `mirror`, made by a settle ([`super::settle_owed`]).
pub(crate) static OWED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// One lock's writes owed ([`Owed`]).
#[repr(align(64))]
#[derive(Default)]
struct OwedShard {
    /// Whether `slots` holds any (set and cleared under its lock).
    any: std::sync::atomic::AtomicBool,
    /// The slots and the title handles of their records, in the order
    /// written.
    slots: Mutex<Vec<(u32, u64)>>,
}

/// The title's writes left for the holder of their slot's lock
/// ([`HostHeap::mirror_or_owe`]): for each lock of [`Made`] (none unless
/// [`mirror_owe`]).
struct Owed {
    shards: Box<[OwedShard]>,
    /// How many entries wait in `shards`.
    count: AtomicU64,
}

impl Owed {
    fn new() -> Self {
        Self::with(mirror_owe())
    }

    /// With `on`, a shard for each lock; else none (nothing is owed).
    fn with(on: bool) -> Self {
        let n = if on { Made::LOCKS } else { 0 };
        Owed { shards: (0..n).map(|_| OwedShard::default()).collect(), count: AtomicU64::new(0) }
    }

    /// Slot `index`'s record at `handle` is owed under lock `id`.
    fn push(&self, id: usize, index: u32, handle: u64) {
        let Some(shard) = self.shards.get(id) else {
            return;
        };
        // (Counted first: a count may say one more than there is, never
        // fewer.)
        self.count.fetch_add(1, Ordering::AcqRel);
        OWED_ANY.fetch_add(1, Ordering::AcqRel);
        let mut slots = shard.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.push((index, handle));
        shard.any.store(true, Ordering::Release);
    }

    /// The entries owed under lock `id` (`only`: of that slot alone), taken
    /// out; in the order written, each slot once (its latest handle).
    fn take(&self, id: usize, only: Option<u32>) -> Vec<(u32, u64)> {
        let Some(shard) = self.shards.get(id) else {
            return Vec::new();
        };
        if !shard.any.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut slots = shard.slots.lock().unwrap_or_else(|e| e.into_inner());
        let mut taken = match only {
            None => std::mem::take(&mut *slots),
            Some(index) => {
                if !slots.iter().any(|&(i, _)| i == index) {
                    return Vec::new();
                }
                let (mine, rest): (Vec<_>, Vec<_>) = slots.drain(..).partition(|&(i, _)| i == index);
                *slots = rest;
                mine
            }
        };
        shard.any.store(!slots.is_empty(), Ordering::Release);
        drop(slots);
        let n = taken.len() as u64;
        self.count.fetch_sub(n, Ordering::AcqRel);
        OWED_ANY.fetch_sub(n, Ordering::AcqRel);
        // A slot written twice is made once, from what it holds now.
        let mut seen = std::collections::HashSet::with_capacity(taken.len());
        taken.retain(|&(index, _)| seen.insert(index));
        taken
    }
}

impl Drop for Owed {
    fn drop(&mut self) {
        let n = *self.count.get_mut();
        if n > 0 {
            OWED_ANY.fetch_sub(n, Ordering::AcqRel);
        }
    }
}

/// Whether any write is owed in any heap ([`mirror_owe`]).
pub(crate) fn owed_any() -> bool {
    OWED_ANY.load(Ordering::Acquire) != 0
}

/// A slot's lock, held ([`HostHeap::lock_slot`]), with what the writes owed
/// under it that were made found stale: made null once it is let go
/// ([`HostHeap::unmake_stale`]).
struct SlotHeld<'a> {
    heap: &'a HostHeap,
    guard: Option<std::sync::MutexGuard<'a, ()>>,
    stale: Vec<(u32, Vec<(u32, u64)>)>,
}

impl Drop for SlotHeld<'_> {
    fn drop(&mut self) {
        drop(self.guard.take());
        for (index, stale) in std::mem::take(&mut self.stale) {
            self.heap.unmake_stale(index, stale);
        }
    }
}

impl Made {
    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Thread-safe dynamic slot allocator state shared via `Weak` with per-worker
/// thread-local bump slabs ([`DYNAMIC_SLAB`]) so worker threads amortize
/// `next` lock acquisitions without risking use-after-free on heap drop or
/// slot leaks on thread exit.
struct DynamicPool {
    dynamic: u32,
    /// Where the big zone starts: tables longer than [`SMALL_TABLE`] are
    /// made in `[split, dynamic)` first, everything else (the slabs lists
    /// and workers carve) in `[0, split)` first; each goes to the other
    /// zone when its own has no room ([`big_share`]).
    split: u32,
    /// Where the search for free dynamic slots of the small zone starts,
    /// and which are taken (by lists not yet reset or cached in a worker
    /// slab), packed 64 slots per word (32 KiB L1-resident).
    next: Mutex<(u32, Vec<u64>)>,
    /// Where the search in the big zone starts (changed under `next`'s lock).
    next_big: std::sync::atomic::AtomicU32,
    /// How many slots of the big zone are free (changed under `next`'s
    /// lock): slabs and short tables go there only while more stay free
    /// than the long tables may need ([`DynamicPool::kept_for_long`]).
    free_big: std::sync::atomic::AtomicU32,
    /// Slots long tables asked for lately, halved each frame (under
    /// `next`'s lock), and the frame it was last halved in.
    long_asked: std::sync::atomic::AtomicU32,
    long_frame: AtomicU64,
    /// Per zone (small, big): the shortest run not found in it since it
    /// last got slots back (under `next`'s lock; `u32::MAX`: none), so a
    /// full zone is not searched again for every slab.
    zone_short: [std::sync::atomic::AtomicU32; 2],
    /// How many dynamic slots are free in `next` (changed under `next`'s lock).
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    too_long: std::sync::atomic::AtomicU32,
    /// As `too_long`, for the long tables ([`SMALL_TABLE`]), which may find
    /// room where the rest may not (the half of the big zone kept for them).
    too_long_big: std::sync::atomic::AtomicU32,
}

/// Tables of up to this many slots are made in the slabs lists carve (the
/// small zone of [`DynamicPool`]); longer ones are made on their own, in the
/// big zone first.
pub(crate) const SMALL_TABLE: u32 = 128;

/// The big zone's share of a dynamic pool, in percent
/// (`VICTORY_DYNAMIC_BIG_SHARE`, 0 to 90; 0: one zone, as before). On the
/// upper back deck the 262,144 slots ran out for long tables (80 to 200
/// slots) with 36,000 to 72,000 of them free: the lists' slabs, whose unused
/// ends go back when a list is closed and the rest when it has run, had cut
/// the free slots into runs too short for them everywhere (the search went
/// round the whole pool), and 11 to 175 tables a frame were not made: 17 to
/// 40 draws a frame dropped, and frames showed the bay without its water
/// surface. With a big zone of 40 % (half of it the long tables' alone):
/// 1.3 tables a frame not made, all short, and 0.6 draws dropped (steer-14).
fn big_share() -> u32 {
    static SHARE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SHARE.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_BIG_SHARE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(40)
            .min(90)
    })
}

/// The first slot of the big zone of a pool of `dynamic` slots whose big
/// zone takes `share` percent; pools too small to share stay one zone.
fn zone_split(dynamic: u32, share: u32) -> u32 {
    if dynamic < 1 << 16 || share == 0 {
        return dynamic;
    }
    dynamic - (u64::from(dynamic) * u64::from(share.min(90)) / 100) as u32
}

/// [`find_free_run`] inside `lo..hi`: from `cursor` (clamped into the zone)
/// to `hi`, then wrapping to `lo`.
fn find_free_run_in(bits: &[u64], lo: usize, hi: usize, cursor: usize, n: usize) -> Option<usize> {
    if hi <= lo || n > hi - lo {
        return None;
    }
    let cursor = if (lo..hi).contains(&cursor) { cursor } else { lo };
    scan_free_range(bits, cursor, hi, n)
        .or_else(|| scan_free_range(bits, lo, cursor.saturating_add(n.saturating_sub(1)).min(hi), n))
}

impl DynamicPool {
    fn new(dynamic: u32) -> Self {
        Self::with_split(dynamic, zone_split(dynamic, big_share()))
    }

    fn with_split(dynamic: u32, split: u32) -> Self {
        ROOM_POOL.fetch_max(u64::from(dynamic), Ordering::Relaxed);
        DynamicPool {
            dynamic,
            split: split.min(dynamic),
            next: Mutex::new((0, vec![0u64; (dynamic as usize).div_ceil(64)])),
            next_big: std::sync::atomic::AtomicU32::new(split.min(dynamic)),
            free_big: std::sync::atomic::AtomicU32::new(dynamic - split.min(dynamic)),
            long_asked: std::sync::atomic::AtomicU32::new(0),
            long_frame: AtomicU64::new(0),
            zone_short: [const { std::sync::atomic::AtomicU32::new(u32::MAX) }; 2],
            free: std::sync::atomic::AtomicU32::new(dynamic),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            too_long_big: std::sync::atomic::AtomicU32::new(u32::MAX),
        }
    }

    /// `given` slots from relative slot `at` were given back: counted for the
    /// big zone if they lie in it (a run never spans both zones).
    fn gave_back(&self, at: usize, given: u32) {
        if given == 0 {
            return;
        }
        let in_big = at >= self.split as usize;
        if in_big {
            self.free_big.fetch_add(given, Ordering::Relaxed);
        }
        self.zone_short[usize::from(in_big)].store(u32::MAX, Ordering::Relaxed);
    }

    fn release_rel_locked(&self, guard: &mut (u32, Vec<u64>), rel: u32, n: u32) {
        let end = rel.saturating_add(n).min(self.dynamic) as usize;
        if (rel as usize) < end {
            let given = clear_bits(&mut guard.1, rel as usize, end - rel as usize);
            self.gave_back(rel as usize, given);
            if given > 0 {
                self.free.fetch_add(given, Ordering::Relaxed);
                self.too_long.store(u32::MAX, Ordering::Relaxed);
                self.too_long_big.store(u32::MAX, Ordering::Relaxed);
            }
        }
    }

    fn release_rel(&self, rel: u32, n: u32) {
        if n == 0 {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        self.release_rel_locked(&mut guard, rel, n);
    }

    /// The big zone's slots kept for long tables (under `next`'s lock): three
    /// times what they asked for lately (three to six frames' worth; two or
    /// three are held, and the free slots are not all in long runs), at most
    /// half the zone. A place without long tables keeps none, and the slabs
    /// have the whole pool as before. (One and a half times lost 1.6 long
    /// tables a frame on the deck, steer-15; half the zone always, 7e72108,
    /// 1.2 short ones, steer-14.)
    fn kept_for_long(&self) -> u32 {
        let now = crate::frame::current();
        let then = self.long_frame.swap(now, Ordering::Relaxed);
        let asked = self.long_asked.load(Ordering::Relaxed);
        let asked = match now.saturating_sub(then) {
            0 => asked,
            k if k >= 32 => 0,
            k => asked >> k,
        };
        self.long_asked.store(asked, Ordering::Relaxed);
        asked.saturating_mul(3).min((self.dynamic - self.split) / 2)
    }

    /// Takes `req` free slots in a row under `next`'s lock: in the big zone
    /// first if `big`, else in the small zone first; the other zone after.
    fn take_locked(&self, next: &mut u32, taken: &mut [u64], req: u32, big: bool) -> Option<u32> {
        self.take_locked_as(next, taken, req, big, false)
    }

    /// [`DynamicPool::take_locked`]; `last`: a short table's last try, which
    /// leaves the long ones a third of what they are kept ([`last_resort`]).
    fn take_locked_as(&self, next: &mut u32, taken: &mut [u64], req: u32, big: bool, last: bool) -> Option<u32> {
        let (split, end, n) = (self.split as usize, self.dynamic as usize, req as usize);
        let zones = if big { [(split, end), (0, split)] } else { [(0, split), (split, end)] };
        for (lo, hi) in zones {
            if hi <= lo {
                continue;
            }
            let in_big = lo == split;
            // The slabs and short tables leave the long ones what they need.
            if in_big && !big {
                let kept = if last { self.kept_for_long() / 3 } else { self.kept_for_long() };
                if self.free_big.load(Ordering::Relaxed) < req.saturating_add(kept) {
                    continue;
                }
            }
            let short = &self.zone_short[usize::from(in_big)];
            if req >= short.load(Ordering::Relaxed) {
                continue;
            }
            let cursor = if in_big { self.next_big.load(Ordering::Relaxed) as usize } else { *next as usize };
            let Some(first) = find_free_run_in(taken, lo, hi, cursor, n) else {
                short.fetch_min(req, Ordering::Relaxed);
                continue;
            };
            set_bits(taken, first, n);
            let left = self.free.fetch_sub(req, Ordering::Relaxed).saturating_sub(req);
            ROOM_LOW.fetch_min(u64::from(left), Ordering::Relaxed);
            let after = if first + n >= hi { lo } else { first + n } as u32;
            if in_big {
                self.free_big.fetch_sub(req, Ordering::Relaxed);
                self.next_big.store(after, Ordering::Relaxed);
            } else {
                *next = after;
            }
            return Some(first as u32);
        }
        None
    }

    /// Allocates `want` (falling back to `min_n` if `want > min_n`) contiguous
    /// relative slots under one lock acquisition, first returning any leftover
    /// tail from the calling thread's slab for this same pool; `big`: for a
    /// table longer than [`SMALL_TABLE`], made in the big zone first.
    fn alloc_rel(
        &self,
        min_n: u32,
        want: u32,
        return_rel: Option<(u32, u32)>,
        big: bool,
    ) -> Option<(u32, u32)> {
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((rel, rem)) = return_rel
            && rem > 0
        {
            self.release_rel_locked(&mut guard, rel, rem);
        }
        let (next, taken) = &mut *guard;
        if big {
            self.kept_for_long();
            self.long_asked.fetch_add(min_n, Ordering::Relaxed);
        }
        let free = self.free.load(Ordering::Relaxed);
        let shortest = if big { &self.too_long_big } else { &self.too_long };
        let too_long = shortest.load(Ordering::Relaxed);
        let enough = |req: u32| free >= req && req < too_long;
        if want > min_n {
            if enough(want)
                && let Some(first) = self.take_locked(next, taken, want, big)
            {
                return Some((first, want));
            }
            if free >= want && want < too_long {
                shortest.fetch_min(want, Ordering::Relaxed);
            }
        }
        if enough(min_n)
            && let Some(first) = self.take_locked(next, taken, min_n, big)
        {
            return Some((first, min_n));
        }
        if free >= min_n && min_n < too_long {
            shortest.fetch_min(min_n, Ordering::Relaxed);
        }
        None
    }
}

impl DynamicPool {
    /// A short table's last try ([`last_resort`]): exactly `n` slots, where
    /// the big zone has them beyond a third of what is kept for the long
    /// tables; the "shortest not found" marks are not trusted (a short table
    /// refused for the long tables' reserve set them).
    fn alloc_last(&self, n: u32) -> Option<u32> {
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        if n > SMALL_TABLE || self.free.load(Ordering::Relaxed) < n {
            return None;
        }
        self.take_locked_as(next, taken, n, false, true)
    }
}

/// Whether a short table that finds no room even after the lists in the air
/// have run may take slots kept for the long tables, down to a third of
/// them (`VICTORY_DYNAMIC_LAST_RESORT=0`: not). By the trees beside the
/// deck 87 short tables a frame (964 slots) were not made with 36,600 slots
/// free, all kept for long tables (steer-18): 58 draws a frame dropped. There,
/// in one run, switched on and off: 39 and 86 draws a frame dropped with it,
/// 258 without; on the deck still none (steer-21). Not all: the pool is then
/// held by lists the title has recorded and not yet submitted.
pub(crate) fn last_resort() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_DYNAMIC_LAST_RESORT").is_none_or(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    if on {
        return !last_switched_off();
    }
    on
}

/// A test switch of diagnostics builds: while the file
/// `VICTORY_LAST_SWITCH` names exists, [`last_resort`] is off (looked at
/// once a second; each change logged), so both are measured at one place.
#[cfg(feature = "diagnostics")]
fn last_switched_off() -> bool {
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicBool;
    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LOOKED: AtomicU64 = AtomicU64::new(0);
    static OFF: AtomicBool = AtomicBool::new(false);
    let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_LAST_SWITCH").map(Into::into)) else {
        return false;
    };
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1000;
    let last = LOOKED.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 1000 && LOOKED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let off = path.exists();
        if OFF.swap(off, Ordering::Relaxed) != off {
            tracing::info!(off, "last-resort switch: short tables may take long tables' kept slots: {}", if off { "OFF" } else { "ON" });
        }
    }
    OFF.load(Ordering::Relaxed)
}

/// Per-worker thread-local bump slab of contiguous dynamic descriptor slots.
struct DynamicSlab {
    pool: Option<std::sync::Weak<DynamicPool>>,
    heap_id: u64,
    next_rel: u32,
    remaining: u32,
}

impl DynamicSlab {
    const fn empty() -> Self {
        DynamicSlab {
            pool: None,
            heap_id: 0,
            next_rel: 0,
            remaining: 0,
        }
    }

    fn flush(&mut self) {
        let rem = std::mem::replace(&mut self.remaining, 0);
        let rel = self.next_rel;
        self.heap_id = 0;
        if let Some(weak) = self.pool.take()
            && rem > 0
            && let Some(pool) = weak.upgrade()
        {
            pool.release_rel(rel, rem);
        }
    }
}

impl Drop for DynamicSlab {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static DYNAMIC_SLAB: std::cell::RefCell<DynamicSlab> = const { std::cell::RefCell::new(DynamicSlab::empty()) };
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Key for a bounded raw SRV/UAV cached persistently in a [`HostHeap`]'s dynamic range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RootViewKey {
    pub(crate) shadow_id: u64,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) is_uav: bool,
}

struct RootViewEntry {
    slot: u32,
    /// Last frame (`crate::frame::current()`) a command list referenced this slot.
    last_frame: AtomicU64,
    /// Submission begun (`crate::host::submissions().0`) when last referenced.
    last_sub: AtomicU64,
}

/// Cap on persistently cached bounded root SRV/UAV descriptors per [`HostHeap`].
/// Gameplay prison frames use ~935 unique root views (~1.5% of the 262,144 dynamic pool).
const ROOT_VIEW_CACHE_CAP: usize = 4096;
/// Minimum idle frames before an entry may be reused on miss (well past in-flight recording/GPU work).
const ROOT_VIEW_REUSE_IDLE_FRAMES: u64 = 16;
/// Idle frames before periodic sweep frees the slot and releases `kept[slot]` for `shadow::let_go_idle()`.
const ROOT_VIEW_SWEEP_IDLE_FRAMES: u64 = 64;

pub(crate) struct HostHeap {
    /// Identity of this host heap instance, checked by [`release`] so a stale
    /// list resetting after a title heap was replaced at the same address does
    /// not free slots belonging to the new heap.
    id: u64,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// Writes of the title's threads left to the holders of their slots'
    /// locks ([`mirror_owe`]).
    owed: Owed,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    /// Dynamic slot bitset and free counters, shared by `Weak` with
    /// per-worker thread-local bump slabs ([`DYNAMIC_SLAB`]).
    pool: std::sync::Arc<DynamicPool>,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]). Sharded 16-way by slot
    /// index so concurrent recording, heap-sync, and texture-pass threads
    /// rarely contend on the same shard lock.
    textures: TextureQueue,
    /// What `textures` holds, read without its lock ([`QueueMarks`]).
    marks: std::sync::Arc<QueueMarks>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
    /// Cross-list, cross-frame cache of bounded raw SRV/UAV dynamic slots.
    /// Cache hits only acquire a shared `RwLock::read()` and stamp relaxed atomics.
    root_view_cache: std::sync::RwLock<
        std::collections::HashMap<
            RootViewKey,
            RootViewEntry,
            std::hash::BuildHasherDefault<crate::host::AddressHash>,
        >,
    >,
    /// Lazy sentinel dynamic slots for null raw SRV (`[0]`) and null raw UAV (`[1]`);
    /// `u32::MAX` until allocated on first use.
    null_raw_slots: [std::sync::atomic::AtomicU32; 2],
    null_raw_init: Mutex<()>,
    /// Dedicated tail region `(base_slot, cap)` reserved just before the null
    /// clamp slot for [`crate::host::CardBatch`] (`2 * 8192 = 16,384` slots),
    /// disjoint from title `[0..count)` and dynamic `[count..count + dynamic)`.
    card_tail: Option<(u32, u32)>,
    /// Dedicated tail region `(base_slot, cap)` reserved immediately before
    /// `card_tail` for plane-composition passes (`compose.rs`, `2048` slots),
    /// disjoint from title, dynamic, and `card_tail` ranges.
    plane_tail: Option<(u32, u32)>,
}

/// Dedicated descriptor slots reserved immediately before the null clamp slot
/// in every shader-visible view [`HostHeap`] for [`crate::host::CardBatch`]
/// (`[0..8192)` raw SRVs for `nows[]`, `[8192..16384)` raw UAVs for `hashes[]`).
/// Binding this shared title heap in `CardWork::sync` and `CardWork::check`
/// eliminates NVIDIA Ada full-GPU WFI flushes on `SetDescriptorHeaps` switches.
pub(crate) const CARD_BATCH_RESERVED_SLOTS: u32 = 16_384;

/// Dedicated descriptor slots reserved immediately before
/// [`CARD_BATCH_RESERVED_SLOTS`] in every shader-visible view [`HostHeap`]
/// (when sufficient headroom exists) for plane composition passes (`compose.rs`).
/// Binding the title's shared heap pair eliminates full-GPU WFI flushes on
/// `SetDescriptorHeaps` switches at present time.
pub(crate) const PLANE_PASS_RESERVED_SLOTS: u32 = 2048;

/// Shared descriptor-heap binding info for [`crate::host::CardBatch`] pointing
/// at the reserved tail of the title's primary shader-visible view [`HostHeap`]
/// (paired with the title's primary shader-visible sampler heap when present so
/// `SetDescriptorHeaps` binds the exact same pair as title command lists).
#[derive(Clone)]
pub(crate) struct CardBatchTail {
    pub(crate) heap_id: u64,
    pub(crate) sampler_id: u64,
    pub(crate) heap: ID3D12DescriptorHeap,
    pub(crate) sampler_heap: Option<ID3D12DescriptorHeap>,
    pub(crate) base_slot: u32,
    pub(crate) cap: u32,
    pub(crate) cpu: usize,
    pub(crate) gpu: u64,
    pub(crate) step: u32,
}

/// Shared descriptor-heap binding info for plane-composition passes (`compose.rs`)
/// pointing at the reserved [`PLANE_PASS_RESERVED_SLOTS`] tail slice of the
/// title's primary shader-visible view [`HostHeap`] paired with the primary
/// shader-visible sampler heap when present.
#[derive(Clone)]
pub(crate) struct PlanePassTail {
    pub(crate) heap: ID3D12DescriptorHeap,
    pub(crate) sampler_heap: Option<ID3D12DescriptorHeap>,
    pub(crate) cpu: usize,
    pub(crate) gpu: u64,
    pub(crate) step: u32,
    pub(crate) cap: u32,
}

/// Result of querying the active primary view heap's `CardBatch` tail.
pub(crate) enum ActiveCardTail {
    /// Active primary view heap and sampler heap match the cached IDs.
    Unchanged,
    /// Active primary view heap has a reserved tail ready to bind.
    Ready(CardBatchTail),
    /// No active primary view heap with a reserved tail (fall back to private heap).
    None,
}

/// Live shader-visible sampler heaps `(host_heap_id, count, heap)` tracked so
/// shared descriptor-heap helpers can bind the exact same `(view, sampler)` heap
/// pair as title command lists. Written only at heap creation/teardown and read
/// concurrently across worker threads.
static ACTIVE_SAMPLER_HEAPS: RwLock<Vec<(u64, u32, ID3D12DescriptorHeap)>> =
    RwLock::new(Vec::new());

impl Drop for HostHeap {
    fn drop(&mut self) {
        if self.sampler {
            let mut samplers = ACTIVE_SAMPLER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
            samplers.retain(|(id, _, _)| *id != self.id);
        }
    }
}

/// Returns the title's primary shader-visible sampler descriptor heap (the
/// largest live sampler heap), matching [`active_cbv_srv_uav_heap_tail`].
pub(crate) fn primary_sampler_heap() -> Option<ID3D12DescriptorHeap> {
    let samplers = ACTIVE_SAMPLER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    samplers
        .iter()
        .max_by_key(|(_, count, _)| *count)
        .map(|(_, _, h)| h.clone())
}

/// Returns the title's primary shader-visible CBV/SRV/UAV descriptor heap
/// (the largest live view heap).
pub(crate) fn primary_view_heap() -> Option<ID3D12DescriptorHeap> {
    super::with_view_heap(|h| h.heap.clone())
}

/// Queries the title's primary shader-visible view [`HostHeap`] for its
/// reserved plane-pass tail slice paired with [`primary_sampler_heap`].
pub(crate) fn active_plane_pass_tail() -> Option<PlanePassTail> {
    let (heap, cpu, gpu, step, cap) = super::with_view_heap(|host| {
        let (base_slot, cap) = host.plane_tail?;
        Some((
            host.heap.clone(),
            host.cpu + (base_slot as usize) * (host.step as usize),
            host.gpu + u64::from(base_slot) * u64::from(host.step),
            host.step,
            cap,
        ))
    })??;
    Some(PlanePassTail {
        heap,
        sampler_heap: primary_sampler_heap(),
        cpu,
        gpu,
        step,
        cap,
    })
}

/// Queries the title's primary shader-visible view [`HostHeap`] for its
/// reserved `CardBatch` tail region. Returns [`ActiveCardTail::Unchanged`]
/// without cloning any COM interfaces when `(cached_view_id, cached_sampler_id)`
/// still match the active heaps.
pub(crate) fn active_cbv_srv_uav_heap_tail(
    cached_view_id: u64,
    cached_sampler_id: u64,
) -> ActiveCardTail {
    let Some(res) = super::with_view_heap(|host| {
        let Some((base_slot, cap)) = host.card_tail else {
            return ActiveCardTail::None;
        };
        let samplers = ACTIVE_SAMPLER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let primary_sampler = samplers.iter().max_by_key(|(_, count, _)| *count);
        let sampler_id = primary_sampler.map_or(0, |(id, _, _)| *id);
        if cached_view_id != 0 && host.id == cached_view_id && cached_sampler_id == sampler_id {
            return ActiveCardTail::Unchanged;
        }
        let sampler_heap = primary_sampler.map(|(_, _, h)| h.clone());
        drop(samplers);
        ActiveCardTail::Ready(CardBatchTail {
            heap_id: host.id,
            sampler_id,
            heap: host.heap.clone(),
            sampler_heap,
            base_slot,
            cap,
            cpu: host.cpu + (base_slot as usize) * (host.step as usize),
            gpu: host.gpu + u64::from(base_slot) * u64::from(host.step),
            step: host.step,
        })
    }) else {
        return ActiveCardTail::None;
    };
    res
}

/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=1`;
/// off by default: its lock is taken for every write, as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7 (on by default there).
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (their run city4, timeline
/// 113). What is done is the same: forgetting a slot that is not there does
/// nothing.
fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_some_and(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
    bump_view_cache_gen();
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER=1`; off: at once, as before). Also an A/B switch
/// in diag builds (`VICTORY_AB`).
///
/// Ported from Belobug/VIctory-Belobug-AMD 4cd2d13 and 91018a5, where it is
/// on by default: [`show_after`] leaves out slots made "at once" from a
/// draw's table, the texture pass's paths that are no upload of theirs, and
/// the heap's own look at buffer views; that fork's device losses with the
/// texture pool (steps-ab2, start-3, a user's play-1125-2107 without ray
/// tracing) were all page faults at the first byte of a texture in a block
/// made that millisecond, its slot changed "at once" while lists sent before
/// read that slot by index. `HostHeap::mirror` then holds such a slot on what
/// it showed (or the neutral texture) and flips it when every submission
/// begun before the texture was made has finished.
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_some_and(|v| v == "1"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record. (A slot
/// held back is held once, not again at each draw that reads it.)
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run (`crate::pool::begun_before`), plus
/// the resolved `View::Shader` if `placed_texture` was evaluated (avoiding a
/// duplicate lookup in `make_twinned`).
fn begun_before_resolved(view: &View) -> (Option<u64>, Option<View>) {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let (resolved, resource) = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => {
            let Some(shader) = placed_texture(view) else {
                return (None, None);
            };
            let View::Shader(r, _) = shader else {
                return (None, Some(shader));
            };
            (Some(shader), r)
        }
        &View::Shader(r, _) => (None, r),
        _ => return (None, None),
    };
    let after = match crate::resource::castable_alias_source(resource as crate::object::This) {
        Some((_, copy)) => crate::pool::begun_before(&copy.texture),
        None => crate::resource::host_resource(resource as crate::object::This).and_then(crate::pool::begun_before),
    };
    (after, resolved)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// A 1x1 gray texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: the buffer's mapping; plain creation and recording,
            // waited for before what it names goes.
            unsafe {
                std::ptr::write_bytes(data, 0x80, 256);
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                // (Without an event: this waits.)
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Makes the descriptor of [`neutral`] for a slot of `view` at `at`, if the
/// view is a 2D texture's or an array's; else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let desc = match dimension {
        TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        },
        TEXTURE2D_ARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            },
        },
        _ => {
            null_for(view, at);
            return None;
        }
    };
    let (Some(texture), Some(host)) = (neutral(), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture.clone())
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in before sampling them.
pub(crate) struct PendingListFlip {
    id: u64,
    pub(crate) origin: (usize, u64),
    flip: Flip,
}

impl PendingListFlip {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }
}

static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_LIST_FLIPS: Mutex<Vec<PendingListFlip>> = Mutex::new(Vec::new());
static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_pending_list_flip(id: u64) -> Option<Flip> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = pending.iter().position(|p| p.id == id)?;
    let entry = pending.swap_remove(pos);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some(entry.flip)
}

fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
type SlotHashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: SlotHashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: SlotHashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: SlotHashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `VICTORY_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the start, slots a newer view of other memory made stale
/// ([`HostHeap::unmake_stale`]): made null at once, of them read through a
/// table in that frame or the two before (a list the card has not run may
/// still read them); left for later (`VICTORY_STALE_AFTER=1`), of them read
/// so lately; made null later; remade meanwhile (left as they were).
pub(crate) static STALE_NULLS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A stale slot left for later ([`HostHeap::stale_nulls_due`]): its heap,
/// the record its host slot was made from, the frame it went stale in, and
/// once two frames have passed, the submissions to finish first.
struct StaleNull {
    heap: usize,
    slot: u32,
    key: u64,
    frame: u64,
    after: Option<u64>,
}

static STALE_LATER: std::sync::Mutex<Vec<StaleNull>> = std::sync::Mutex::new(Vec::new());

/// `VICTORY_STALE_AFTER=1` (test switch, off by default): a slot a newer
/// view of other memory makes stale is made null only once the card has
/// finished what was recorded and in the air then (the console's views of
/// memory that now holds another texture still read it for the frames in
/// flight; the host's null read nothing - one-frame dark skin and leaves
/// were seen at bursts of such slots); off: at once, as before.
fn stale_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STALE_AFTER").is_ok_and(|v| v.trim() == "1"))
}

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Whether a slot's table stamp ([`HostHeap::tabled`]: the frame a draw's
/// table last showed it, plus one, in 31 bits; 0 never) is later than frame
/// `cutoff`, seen from frame `frame`. A stamp without [`TABLED_READ`] counts
/// too (a table showed the slot; whether the shader read it then is not
/// known): the answer errs toward "used". For slot eviction
/// (`crate::resource::slot_evict`; memory stack by skornuta,
/// skornuta/victory-memory-stack 57fb136, GPL-3.0).
pub(crate) fn seen_since(stamp: u32, cutoff: u64, frame: u64) -> bool {
    let stamp = stamp & !TABLED_READ;
    if stamp == 0 {
        return false;
    }
    let mask = !TABLED_READ;
    let now = (frame as u32).wrapping_add(1) & mask;
    let cut = (cutoff as u32).wrapping_add(1) & mask;
    // Ages back from now, in the stamps' 31 bits.
    let age = now.wrapping_sub(stamp) & mask;
    let limit = now.wrapping_sub(cut) & mask;
    age < limit
}

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table; of the latter, those a draw read again in the
/// frame of their first read ([`tabled_reread`]).
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// Whether a table read of a slot the queue holds leaves it out also when
/// the slot was read through a table before in the same frame
/// (`VICTORY_TABLED_REREAD=1`; off: once a frame, as before).
///
/// A slot leaves the queue at its first table read of a frame only. The
/// title rewrites tables' slots while it records (a table per draw), so a
/// slot written after that read waits in the queue `TABLED_GRACE` frames
/// for a draw, and the draws that read it in the same frame do not take it
/// out: the pass takes it 8 frames later and finds it uploaded by those
/// draws, or nothing to do (17,000-58,000 slots in 5 s of a cutscene,
/// coolfox-20261126-223059; analysis 6.6). On, such a read takes it out
/// (asked by the queue's marks: needs `VICTORY_QUEUE_MARKS` on), and the
/// draw's gate for records it told of already (`Listed::tabled`) lets a
/// slot the queue holds through. Off by default: what a shader that picks
/// such a slot by index sees then comes from the draw's making of it, not
/// the pass's 8 frames later (a candidate of the flicker at scene loads,
/// analysis 6.12).
pub(crate) fn tabled_reread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_REREAD").is_some_and(|v| v == "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

/// Which title slots the queue of textures picked by index holds, readable
/// without its lock: for each slot the write number of its entry (0: none).
/// Changed only by the queue itself, under its lock; read without it by the
/// places that would change nothing if they took it: a slot's record noted
/// that takes out a slot the queue does not hold, or keeps one it holds
/// (`seen`); a table read or a stale view that takes out a slot it does not
/// hold. Whoever reads a mark while the queue changes it sees the slot as
/// it was just before or just after: as if it had taken the lock a moment
/// earlier or later, which it may always have done.
///
/// The recording threads, the heaps' records thread and the draws note
/// every slot record they make here: the line split by place (18ff932) says
/// how many of the lock's takings changed nothing, and how long everyone
/// waited for it (33-44 s of other threads in a run of 150 s before, against
/// 3.8-5.2 s of the pass: coolfox-20261126-232343, -233017).
/// `VICTORY_QUEUE_MARKS=0`: the lock is taken every time, as before.
#[derive(Default)]
pub(crate) struct QueueMarks(Box<[std::sync::atomic::AtomicU64]>);

impl QueueMarks {
    fn new(count: usize) -> Self {
        QueueMarks((0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    /// Under the queue's lock: slot `index` holds the entry of write
    /// `write` (0: none).
    fn set(&self, index: u32, write: u64) {
        if let Some(mark) = self.0.get(index as usize) {
            mark.store(write, std::sync::atomic::Ordering::Release);
        }
    }

    /// The write of slot `index`'s entry (0: none); `None`: not known here
    /// (past the marks), the queue knows.
    fn get(&self, index: u32) -> Option<u64> {
        Some(self.0.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// Whether the queue's marks ([`QueueMarks`]) spare its lock
/// (`VICTORY_QUEUE_MARKS=0`: not).
fn queue_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_MARKS").is_none_or(|v| v != "0"))
}

/// The queue's lock was not taken at place `site` (`super::queue_site`), as
/// nothing would have changed: counted in `super::QUEUE_LOCK`, by the
/// thread in batches (these happen hundreds of thousands of times in five
/// seconds, on many threads at once).
fn not_taken(site: usize) {
    use super::queue_site::COUNT;
    const BATCH: u32 = 64;
    thread_local! {
        static NOT_TAKEN: std::cell::Cell<[u32; COUNT]> = const { std::cell::Cell::new([0; COUNT]) };
    }
    NOT_TAKEN.with(|n| {
        let mut counts = n.get();
        counts[site] += 1;
        if counts[site] >= BATCH {
            super::QUEUE_LOCK[3][site].fetch_add(u64::from(counts[site]), std::sync::atomic::Ordering::Relaxed);
            counts[site] = 0;
        }
        n.set(counts);
    });
}

/// Whether a slot's record of a texture object the host renders to or writes
/// (a target, depth or unordered access texture: not `resource::title_fills`)
/// is queued for the pass over textures picked by index, as any texture
/// (`VICTORY_QUEUE_HOST_TEXTURES=0`: it is not; the slot leaves the queue as
/// a buffer view's would).
///
/// The pass takes such a slot and finds nothing to bring up to date: it
/// neither makes nor uploads anything for it, and takes it out
/// (`draw.rs` `heap_textures`, the first of its "nothing to bring up to
/// date"). The title writes such views into its tables' slots every frame,
/// so they are queued again and again, take the queue's lock, and stand
/// among the slots due (58,978 of 90,699 slots the pass took in 5 s of a
/// cutscene found nothing to do, coolfox-20261126-233017 18:02:23; the line
/// of 18ff932 says how many of those were such views). Off by default: the
/// slots due are fewer, so a pass reaches others sooner, the catch-up budget
/// (`VICTORY_TEXTURE_CATCHUP`, by the count due) starts less often, and a
/// bake's pass is asked less often (the queue's write count).
pub(crate) fn queue_host_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_HOST_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records of textures the host writes left out of the queue
/// ([`queue_host_textures`]) since the start, counted by each thread in
/// batches.
pub(crate) static HOST_TEXTURES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_texture_left_out() {
    const BATCH: u32 = 64;
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let now = n.get() + 1;
        if now >= BATCH {
            HOST_TEXTURES_LEFT_OUT.fetch_add(u64::from(now), std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

/// Number of independent shards in [`TextureQueue`], indexed by
/// `(index as usize) & (QUEUE_SHARDS - 1)`.
const QUEUE_SHARDS: usize = 16;

#[derive(Default)]
struct QueueShard {
    slots: std::collections::BTreeMap<u32, Waiting>,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
}

/// Cache-line padded mutex so neighbouring queue shards never false-share
/// across recording, heap-sync, and texture-pass threads.
#[repr(align(64))]
#[derive(Default)]
struct PaddedQueueShard(Mutex<QueueShard>);

/// One shard of [`TextureQueue`], locked by place `site` (`super::queue_site`):
/// for the places that hold it for many slots at a time, how long it was held
/// is counted when it is let go.
struct ShardGuard<'a> {
    shard: std::sync::MutexGuard<'a, QueueShard>,
    held: Option<(usize, std::time::Instant)>,
}

impl std::ops::Deref for ShardGuard<'_> {
    type Target = QueueShard;
    fn deref(&self) -> &QueueShard {
        &self.shard
    }
}

impl std::ops::DerefMut for ShardGuard<'_> {
    fn deref_mut(&mut self) -> &mut QueueShard {
        &mut self.shard
    }
}

impl Drop for ShardGuard<'_> {
    fn drop(&mut self) {
        if let Some((site, since)) = self.held {
            super::QUEUE_LOCK[2][site].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

impl QueueShard {
    /// Slot `index` holds `waiting` now.
    fn put(&mut self, marks: &QueueMarks, index: u32, waiting: Waiting) {
        marks.set(index, waiting.write);
        self.slots.insert(index, waiting);
    }

    /// Slot `index` leaves the queue; whether it was there.
    fn take_out(
        &mut self,
        marks: &QueueMarks,
        held_count: &std::sync::atomic::AtomicUsize,
        index: u32,
    ) -> bool {
        let was = self.slots.remove(&index).is_some();
        if was {
            marks.set(index, 0);
        }
        if self.held.remove(&index).is_some() {
            held_count.fetch_sub(1, Ordering::AcqRel);
        }
        was
    }

    fn written_in(
        &mut self,
        marks: &QueueMarks,
        writes: &AtomicU64,
        index: u32,
        frame: u64,
        due: u64,
        seen: bool,
    ) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        let write = writes.fetch_add(1, Ordering::AcqRel) + 1;
        self.put(marks, index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    fn changed_in(
        &mut self,
        marks: &QueueMarks,
        writes: &AtomicU64,
        index: u32,
        frame: u64,
        due: u64,
    ) {
        let write = writes.fetch_add(1, Ordering::AcqRel) + 1;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.put(marks, index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    fn done(
        &mut self,
        marks: &QueueMarks,
        held_count: &std::sync::atomic::AtomicUsize,
        index: u32,
        write: u64,
    ) {
        if self.same(index, write).is_some() {
            self.take_out(marks, held_count, index);
        }
    }

    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    fn hold(
        &mut self,
        held_count: &std::sync::atomic::AtomicUsize,
        index: u32,
        write: u64,
        due: u64,
    ) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            if self.held.insert(index, write).is_none() {
                held_count.fetch_add(1, Ordering::Release);
            }
        }
    }

    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    fn note_served(&self, index: u32, write: u64, frame: u64) {
        let Some(w) = self.slots.get(&index).filter(|w| w.write == write) else {
            return;
        };
        if w.mapped > 0 || w.checked.2 != 0 {
            return;
        }
        let (which, frames) = if w.looks == 0 {
            (0, frame.saturating_sub(w.due.max(w.written)))
        } else {
            (3, frame.saturating_sub(w.written))
        };
        SERVED[which].fetch_add(1, Ordering::Relaxed);
        SERVED[which + 1].fetch_add(frames, Ordering::Relaxed);
        SERVED[which + 2].fetch_max(frames, Ordering::Relaxed);
    }
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
/// Sharded 16-way by `(index as usize) & 15` with lock-free write counter
/// and held-slot counter.
pub(crate) struct TextureQueue {
    shards: [PaddedQueueShard; QUEUE_SHARDS],
    writes: AtomicU64,
    held_count: std::sync::atomic::AtomicUsize,
    /// What `shards` hold, for reading without a lock (the host heap
    /// keeps the same; none in tests made without a heap).
    marks: std::sync::Arc<QueueMarks>,
}

impl Default for TextureQueue {
    fn default() -> Self {
        Self::with_marks(std::sync::Arc::default())
    }
}

impl TextureQueue {
    /// An empty queue whose marks are `marks`.
    fn with_marks(marks: std::sync::Arc<QueueMarks>) -> Self {
        TextureQueue {
            shards: std::array::from_fn(|_| PaddedQueueShard::default()),
            writes: AtomicU64::new(0),
            held_count: std::sync::atomic::AtomicUsize::new(0),
            marks,
        }
    }

    #[inline]
    fn shard_index(index: u32) -> usize {
        (index as usize) & (QUEUE_SHARDS - 1)
    }

    fn shard_at(&self, shard_idx: usize, site: usize) -> ShardGuard<'_> {
        use super::queue_site::{DUE, MADE_DUE, STALE};
        let mutex = &self.shards[shard_idx].0;
        let shard = match mutex.try_lock() {
            Ok(shard) => shard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let shard = mutex.lock().unwrap_or_else(|e| e.into_inner());
                super::QUEUE_LOCK[1][site].fetch_add(super::waited(0, started), Ordering::Relaxed);
                shard
            }
        };
        super::QUEUE_LOCK[0][site].fetch_add(1, Ordering::Relaxed);
        let held = matches!(site, DUE | MADE_DUE | STALE).then(|| (site, std::time::Instant::now()));
        ShardGuard { shard, held }
    }

    #[inline]
    fn shard(&self, index: u32, site: usize) -> ShardGuard<'_> {
        self.shard_at(Self::shard_index(index), site)
    }

    /// Lock-free monotonic write counter for [`HostHeap::texture_news`].
    #[inline]
    fn writes(&self) -> u64 {
        self.writes.load(Ordering::Acquire)
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them.
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (due, _) = self.due_and_census(frame);
        due.order(max)
    }

    #[cfg(test)]
    fn due_and_census(&self, frame: u64) -> (Due, [u64; 6]) {
        self.due_and_census_at(super::queue_site::DUE, frame)
    }

    /// [`TextureQueue::due`]'s slots, not in order yet, and
    /// [`TextureQueue::census`], scanning each of the 16 shards independently
    /// so no single lock is held across the entire 40,000-slot queue.
    fn due_and_census_at(&self, site: usize, frame: u64) -> (Due, [u64; 6]) {
        let mut due = Due::default();
        let mut c = [0u64; 6];
        for s in 0..QUEUE_SHARDS {
            let shard = self.shard_at(s, site);
            c[0] += shard.slots.len() as u64;
            for (&index, w) in &shard.slots {
                let again = w.checked.2 != 0;
                if w.mapped > 0 {
                    c[3] += 1;
                } else if again {
                    c[5] += 1;
                } else if w.looks > 0 {
                    c[2] += 1;
                }
                if w.due <= frame {
                    c[1] += 1;
                    if !again {
                        c[4] = c[4].max(frame.saturating_sub(w.written));
                    }
                    if w.looks > 0 || w.mapped > 0 {
                        // (Only these can wait for a look again: `recheck`
                        // leaves a look, `partly` some bytes mapped.)
                        due.again.push((w.written, index, w.write, Some(w.checked).filter(|c| c.2 != 0)));
                    } else {
                        due.fresh.push((w.written, index, w.write));
                    }
                }
            }
        }
        (due, c)
    }

    /// All slots due across all 16 shards (`HostHeap::texture_slots_all_due`).
    fn all_due(&self, site: usize, frame: u64) -> Vec<(u32, bool)> {
        let mut out = Vec::new();
        for s in 0..QUEUE_SHARDS {
            let shard = self.shard_at(s, site);
            out.extend(
                shard
                    .slots
                    .iter()
                    .filter(|(_, w)| w.due <= frame)
                    .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0)),
            );
        }
        out
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns immediately
    /// without locking any shard when no slots are held.
    fn room_at(&self, site: usize, frame: u64) -> usize {
        if self.held_count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut back = 0;
        for s in 0..QUEUE_SHARDS {
            let mut shard = self.shard_at(s, site);
            if (*shard).held.is_empty() {
                continue;
            }
            let held = std::mem::take(&mut (*shard).held);
            self.held_count.fetch_sub(held.len(), Ordering::AcqRel);
            for (index, write) in held {
                if let Some(w) = shard.same(index, write) {
                    w.due = w.due.min(frame);
                    back += 1;
                }
            }
        }
        back
    }

    /// Marks `slots` as changed from `due`, grouping by shard so each touched
    /// shard lock is acquired once.
    fn changed_many(&self, site: usize, slots: &[u32], frame: u64, due: u64) {
        if slots.is_empty() {
            return;
        }
        if slots.len() == 1 {
            let slot = slots[0];
            let mut shard = self.shard(slot, site);
            shard.changed_in(&self.marks, &self.writes, slot, frame, due);
            return;
        }
        let mut buckets: [Vec<u32>; QUEUE_SHARDS] = std::array::from_fn(|_| Vec::new());
        for &slot in slots {
            buckets[Self::shard_index(slot)].push(slot);
        }
        for (s, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut shard = self.shard_at(s, site);
            for &slot in bucket {
                shard.changed_in(&self.marks, &self.writes, slot, frame, due);
            }
        }
    }

    /// Removes `slots` from the queue, grouping by shard so each touched shard
    /// lock is acquired once.
    fn remove_many(&self, site: usize, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        if slots.len() == 1 {
            let slot = slots[0];
            let mut shard = self.shard(slot, site);
            shard.take_out(&self.marks, &self.held_count, slot);
            return;
        }
        let mut buckets: [Vec<u32>; QUEUE_SHARDS] = std::array::from_fn(|_| Vec::new());
        for &slot in slots {
            buckets[Self::shard_index(slot)].push(slot);
        }
        for (s, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut shard = self.shard_at(s, site);
            for &slot in bucket {
                shard.take_out(&self.marks, &self.held_count, slot);
            }
        }
    }

    /// Removes `index` from its shard, returning whether it was queued.
    fn take_out_at(&self, site: usize, index: u32) -> bool {
        self.shard(index, site).take_out(&self.marks, &self.held_count, index)
    }

    /// Records a write to `index` in its shard.
    fn written_at(&self, site: usize, index: u32, frame: u64, due: u64, seen: bool) {
        self.shard(index, site)
            .written_in(&self.marks, &self.writes, index, frame, due, seen);
    }

    /// Applies a batch of `(index, keeps, due)` write updates (`seen = false`),
    /// acquiring each touched shard lock at most once.
    fn apply_writes(&self, site: usize, ops: &mut [(u32, bool, u64)], frame: u64) {
        if ops.is_empty() {
            return;
        }
        ops.sort_by_key(|op| Self::shard_index(op.0));
        let mut i = 0;
        while i < ops.len() {
            let s = Self::shard_index(ops[i].0);
            let mut end = i + 1;
            while end < ops.len() && Self::shard_index(ops[end].0) == s {
                end += 1;
            }
            let mut shard = self.shard_at(s, site);
            for &(index, keeps, due) in &ops[i..end] {
                if keeps {
                    shard.written_in(&self.marks, &self.writes, index, frame, due, false);
                } else {
                    shard.take_out(&self.marks, &self.held_count, index);
                }
            }
            i = end;
        }
    }
}

/// What [`TextureQueue::recheck`] noted of a slot uploaded whole: where its
/// memory is (address, bytes), its fingerprint, the looks that found it
/// unchanged, the frame of the upload.
pub(crate) type Checked = (u64, u64, u64, u8, u64);

/// What the pass over textures picked by index found of a slot it took, as
/// told to the queue ([`HostHeap::texture_slots_told`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Told {
    /// Up to date ([`HostHeap::texture_slot_done`]): due again from frame
    /// `.0` with `.1` bytes of its memory there, or not until written.
    Done(Option<(u64, u64)>),
    /// Uploaded whole, looked at again ([`HostHeap::texture_slot_recheck`]):
    /// from frame, memory (address, bytes), fingerprint, looks, upload frame.
    Recheck(u64, (u64, u64), u64, u8, u64),
    /// Nothing to upload now ([`HostHeap::texture_slot_later`]): frame, most.
    Later(u64, u64),
    /// No room on the card ([`HostHeap::texture_slot_held`]): until frame.
    Held(u64),
}

/// The slots due, taken from the queue ([`TextureQueue::due_and_census`]):
/// (frame written, slot, write number) of those looked at before, with what
/// [`TextureQueue::checked`] says of them, and of the others.
#[derive(Default)]
struct Due {
    again: Vec<(u64, u32, u64, Option<Checked>)>,
    fresh: Vec<(u64, u32, u64)>,
}

impl Due {
    /// Up to `max` of them, in the order [`TextureQueue::due`] serves them.
    #[cfg(test)]
    fn order(self, max: usize) -> Vec<(u32, u64)> {
        self.ordered(max).0
    }

    /// [`Due::order`], and beside it what [`TextureQueue::checked`] said of
    /// each when they were taken.
    fn ordered(self, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let Due { mut again, mut fresh } = self;
        // By the number of the write, counted over the run.
        again.sort_unstable_by_key(|e| std::cmp::Reverse(e.2));
        fresh.sort_unstable_by_key(|e| std::cmp::Reverse(e.2));
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write, _)| (index, write)).collect();
        let mut known: Vec<Option<Checked>> = again.iter().map(|a| a.3).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        known.resize(order.len(), None);
        (order, known)
    }
}

#[cfg(test)]
impl TextureQueue {
    fn written(&self, index: u32, frame: u64, due: u64, seen: bool) {
        self.written_at(super::queue_site::WRITE, index, frame, due, seen);
    }

    fn remove(&self, index: u32) {
        self.take_out_at(super::queue_site::WRITE, index);
    }

    fn take_out(&self, index: u32) -> bool {
        self.take_out_at(super::queue_site::WRITE, index)
    }

    fn done(&self, index: u32, write: u64) {
        self.shard(index, super::queue_site::TELL)
            .done(&self.marks, &self.held_count, index, write);
    }

    fn later(&self, index: u32, write: u64, frame: u64, most: u64) {
        self.shard(index, super::queue_site::TELL)
            .later(index, write, frame, most);
    }

    fn hold(&self, index: u32, write: u64, due: u64) {
        self.shard(index, super::queue_site::TELL)
            .hold(&self.held_count, index, write, due);
    }

    fn room(&self, frame: u64) -> usize {
        self.room_at(super::queue_site::MADE_DUE, frame)
    }

    fn partly(&self, index: u32, write: u64, due: u64, mapped: u64) {
        self.shard(index, super::queue_site::TELL)
            .partly(index, write, due, mapped);
    }

    #[allow(clippy::too_many_arguments)]
    fn recheck(&self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        self.shard(index, super::queue_site::TELL)
            .recheck(index, write, due, at, print, looks, uploaded);
    }

    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.shard(index, super::queue_site::TELL).checked(index)
    }

    fn changed(&self, index: u32, frame: u64, due: u64) {
        self.shard(index, super::queue_site::MADE_DUE)
            .changed_in(&self.marks, &self.writes, index, frame, due);
    }

    fn mapped(&self, index: u32) -> u64 {
        self.shard(index, super::queue_site::TELL).mapped(index)
    }

    fn census(&self, frame: u64) -> [u64; 6] {
        let mut c = [0u64; 6];
        for s in 0..QUEUE_SHARDS {
            let shard = self.shard_at(s, super::queue_site::OTHER);
            c[0] += shard.slots.len() as u64;
            for w in shard.slots.values() {
                let again = w.checked.2 != 0;
                if w.mapped > 0 {
                    c[3] += 1;
                } else if again {
                    c[5] += 1;
                } else if w.looks > 0 {
                    c[2] += 1;
                }
                if w.due <= frame {
                    c[1] += 1;
                    if !again {
                        c[4] = c[4].max(frame.saturating_sub(w.written));
                    }
                }
            }
        }
        c
    }
}

/// Slots of textures picked by index the pass served for the first time,
/// since the last 5-second line: at their first look, with the frames they
/// had been due before the pass took them (in all, and the most); after
/// looks that found their memory not there, with the frames since their
/// write (in all, and the most). ([`TextureQueue::note_served`].)
pub(crate) static SERVED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// FirstElement is a 64-bit dword index. Only NumElements can be shortened.
#[derive(Clone, Copy)]
struct RawRange {
    first: u64,
    elements: u32,
}

/// Why a request lost part of its range, for the counters below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The start is at a position with no complete dword left.
    Past,
    /// The buffer width or the 32-bit element count shortened the view.
    Length,
    /// The title named less than a dword: one element, as before this guard.
    Short,
    /// The start is not on the 16 bytes a raw view needs.
    Unaligned,
}

fn raw_range(size: u64, offset: u64, len: u64) -> (Option<RawRange>, Option<Cut>) {
    let words = size / 4;
    if !offset.is_multiple_of(16) {
        return (None, Some(Cut::Unaligned));
    }
    let asked = offset / 4;
    if asked >= words {
        return (None, Some(Cut::Past));
    }
    let avail = words - asked;
    // A length under a dword made one element before this guard. The floor is
    // kept because nothing was gathered about why the title would ask for less
    // than a dword; the buffer's end still caps it.
    let want = (len / 4).max(1);
    let elements = want.min(avail).min(u64::from(u32::MAX));
    let cut = if elements < want {
        Some(Cut::Length)
    } else if len < 4 {
        Some(Cut::Short)
    } else {
        None
    };
    (
        Some(RawRange {
            first: asked,
            elements: elements as u32,
        }),
        cut,
    )
}

// Since launch, in Cut order: past the end, shortened, sub-dword, unaligned.
static RAW_SRV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RAW_UAV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn raw_view_counts() -> [[u64; 4]; 2] {
    [&RAW_SRV_CUTS, &RAW_UAV_CUTS].map(|cuts| cuts.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

fn raw_view_range(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
    counts: &[AtomicU64; 4],
) -> Option<RawRange> {
    if !raw_view_clamp() {
        return Some(RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    // SAFETY: buffer is a live resource.
    let size = unsafe { buffer.GetDesc() }.Width;
    let (range, cut) = raw_range(size, offset, len);
    if let Some(cut) = cut {
        counts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }
    range
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else if let Some((base, cap)) = host.card_tail
            && index >= base
            && index < base + cap
        {
            format!("card-batch tail slot {}", index - base)
        } else {
            let slot_idx = (index - host.count) as usize;
            let taken = (slot_idx < host.dynamic as usize).then(|| {
                let guard = host.pool.next.lock().unwrap_or_else(|e| e.into_inner());
                (guard.1[slot_idx / 64] >> (slot_idx % 64)) & 1 != 0
            });
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a 4M-view heap
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Medium-tier raw-twin offset for 2M-view heaps (`2,097,152` total views):
/// primary title slots, dynamic pool, reserved `CardBatch` tail, and null slot
/// live in `[0..1_048_576)`, with raw SRV twins in `[1_048_576..2_097_152)`.
const RAW_TWINS_MEDIUM: u32 = 1 << 20;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Uses a 4M-view heap when
/// supported (`raw_offset = 1 << 21`), falling back to a 2M-view heap
/// (`raw_offset = 1 << 20`) when the driver caps heaps at `2,097,152` views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Pure tier selector for [`probe_view_limit`]: returns `(views, raw_offset)`
/// where `views - 1` is the null clamp slot and `raw_offset` is `0` (no twins)
/// or a power of two `>= views` with total heap size `2 * raw_offset`.
///
/// Tier order when `want_twins` is true:
/// 1. `2 * RAW_TWINS` (`4,194,304` total) -> `(1 << 21, 1 << 21)`
/// 2. `2 * RAW_TWINS_MEDIUM` (`2,097,152` total) -> `(1 << 20, 1 << 20)`
/// 3. Fallback -> `(PORTABLE_VIEWS, 0)` (`1,000,000` total)
fn select_view_heap_tier(want_twins: bool, mut fits: impl FnMut(u32) -> bool) -> (u32, u32) {
    if want_twins {
        if fits(2 * RAW_TWINS) {
            return (RAW_TWINS, RAW_TWINS);
        }
        if fits(2 * RAW_TWINS_MEDIUM) {
            return (RAW_TWINS_MEDIUM, RAW_TWINS_MEDIUM);
        }
        return (PORTABLE_VIEWS, 0);
    }
    if fits(UNCAPPED_VIEWS) {
        (UNCAPPED_VIEWS, 0)
    } else {
        (PORTABLE_VIEWS, 0)
    }
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        // (The twins lie past the null slot.)
        let (views, raw_offset) = select_view_heap_tier(raw_twins(), fits);
        if raw_offset != 0 {
            victory_shader::emit::set_raw_views(raw_offset);
        }
        let total = if raw_offset == 0 { views } else { 2 * raw_offset };
        tracing::info!(
            views,
            raw_twins = raw_offset != 0,
            raw_offset,
            total_views = total,
            "host view heaps hold {views} primary views ({total} total, raw twins at {raw_offset}); view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most). 2^18 ran out in the title's bigger places (session
/// play-1125-0127: 27,000 to 35,000 tables a frame, up to 3,285 of them
/// refused, with 2,639 indirect draws and dispatches).
fn dynamic_slots(count: u32, null: u32) -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DYNAMIC << 2)
    });
    if null < PORTABLE_VIEWS {
        return DYNAMIC;
    }
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

/// Computes `(fitted_title_slots, dynamic_slots, card_batch_tail, plane_pass_tail)`
/// inside a view heap whose null clamp slot is `null` (`null > 0`).
///
/// Preserves the exact title-slot capacity (`count.min(null - extra)`) so capped
/// 1,000,000-descriptor NVIDIA heaps keep all 737,855 title slots intact, placing
/// the dedicated `card_reserve`-slot `CardBatch` tail immediately before `null`
/// (`[null - card_reserve .. null)`) and the dedicated `plane_reserve`-slot
/// `PlanePass` tail immediately before `CardBatch` (only when sufficient headroom
/// exists), trimming only any overlap from the dynamic pool while requiring at
/// least `DYNAMIC / 2` dynamic slots to remain so small test heaps stay unaffected.
fn compute_view_heap_layout(
    count: u32,
    extra: u32,
    null: u32,
    card_reserve: u32,
    plane_reserve: u32,
) -> (u32, u32, Option<(u32, u32)>, Option<(u32, u32)>) {
    let fitted = if count.saturating_add(extra) <= null {
        count
    } else {
        null.saturating_sub(extra)
    };
    let mut cursor = null;
    let mut dynamic = extra;
    let card_tail = if card_reserve > 0 && cursor > card_reserve {
        let usable = cursor - card_reserve;
        if fitted.saturating_add(dynamic) <= usable {
            cursor = usable;
            Some((usable, card_reserve))
        } else if usable > fitted && usable - fitted >= DYNAMIC / 2 {
            dynamic = usable - fitted;
            cursor = usable;
            Some((usable, card_reserve))
        } else {
            None
        }
    } else {
        None
    };
    let plane_tail = if plane_reserve > 0 && cursor > plane_reserve {
        let usable = cursor - plane_reserve;
        if fitted.saturating_add(dynamic) <= usable {
            Some((usable, plane_reserve))
        } else if usable > fitted && usable - fitted >= DYNAMIC / 2 {
            dynamic = usable - fitted;
            Some((usable, plane_reserve))
        } else {
            None
        }
    } else {
        None
    };
    (fitted, dynamic, card_tail, plane_tail)
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then the reserved PlanePass tail
        // (`PLANE_PASS_RESERVED_SLOTS`), then the reserved CardBatch tail
        // (`[null - CARD_BATCH_RESERVED_SLOTS .. null)`), then the null slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let wanted_extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, extra, size, card_tail, plane_tail) = if null == 0 {
            match make(count + wanted_extra) {
                Ok(heap) => (heap, count, wanted_extra, count + wanted_extra, None, None),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let card_reserve = if sampler { 0 } else { CARD_BATCH_RESERVED_SLOTS };
            let plane_reserve = if sampler { 0 } else { PLANE_PASS_RESERVED_SLOTS };
            let (fitted, extra, card_tail, plane_tail) =
                compute_view_heap_layout(count, wanted_extra, null, card_reserve, plane_reserve);
            debug_assert!(
                raw == 0 || (fitted + extra <= null && null < raw && size == 2 * raw),
                "view heap layout must stay strictly disjoint from null and raw twins"
            );
            debug_assert!(
                card_tail.is_none_or(|(base, cap)| fitted + extra <= base && base + cap <= null),
                "CardBatch tail must stay disjoint from title/dynamic slots and before null"
            );
            debug_assert!(
                plane_tail.is_none_or(|(base, cap)| {
                    fitted + extra <= base
                        && base + cap <= card_tail.map_or(null, |(c_base, _)| c_base)
                }),
                "PlanePass tail must stay disjoint from title/dynamic slots and CardBatch tail"
            );
            if count.saturating_add(wanted_extra) > null {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
            }
            match make(size) {
                Ok(heap) => (heap, fitted, extra, size, card_tail, plane_tail),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let marks = std::sync::Arc::new(QueueMarks::new(if sampler { 0 } else { count as usize }));
        let h = HostHeap {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            gpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            owed: Owed::new(),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept: (0..count + extra).map(|_| Mutex::new(None)).collect(),
            pool: std::sync::Arc::new(DynamicPool::new(extra)),
            strides,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: TextureQueue::with_marks(marks.clone()),
            marks,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
            root_view_cache: std::sync::RwLock::new(Default::default()),
            null_raw_slots: [
                std::sync::atomic::AtomicU32::new(u32::MAX),
                std::sync::atomic::AtomicU32::new(u32::MAX),
            ],
            null_raw_init: Mutex::new(()),
            card_tail,
            plane_tail,
        };
        if sampler {
            ACTIVE_SAMPLER_HEAPS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .push((h.id, count, h.heap.clone()));
        }
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// Scans `bits` for the first contiguous run of `n` zero bits inside `from..to`.
fn scan_free_range(bits: &[u64], from: usize, to: usize, n: usize) -> Option<usize> {
    if n == 0 || from + n > to {
        return None;
    }
    if n == 1 {
        let mut i = from;
        while i < to {
            let word_idx = i / 64;
            let bit = i % 64;
            let valid_bits = (to - word_idx * 64).min(64);
            let valid_mask = if valid_bits == 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
            let free = (!bits[word_idx]) & valid_mask & (u64::MAX << bit);
            if free != 0 {
                return Some(word_idx * 64 + free.trailing_zeros() as usize);
            }
            i = (word_idx + 1) * 64;
        }
        return None;
    }
    let mut run = 0usize;
    let first_word = from / 64;
    let last_word = (to - 1) / 64;
    for word_idx in first_word..=last_word {
        let lo = if word_idx == first_word { from % 64 } else { 0 };
        let hi = (to - word_idx * 64).min(64);
        let w = bits[word_idx];
        if lo == 0 && hi == 64 {
            if w == 0 {
                run += 64;
                if run >= n {
                    return Some(word_idx * 64 + 64 - run);
                }
                continue;
            }
            if w == u64::MAX {
                run = 0;
                continue;
            }
        }
        let len = hi - lo;
        let mut pos = 0usize;
        let mut cur = w >> lo;
        while pos < len {
            let z = (cur.trailing_zeros() as usize).min(len - pos);
            if z > 0 {
                run += z;
                if run >= n {
                    return Some(word_idx * 64 + lo + pos + z - run);
                }
                pos += z;
                if pos >= len {
                    break;
                }
                cur >>= z;
            }
            run = 0;
            let o = (cur.trailing_ones() as usize).min(len - pos);
            pos += o;
            if pos >= len {
                break;
            }
            cur >>= o;
        }
    }
    None
}

/// Searches `bits` (of length `end` bits) for `n` consecutive free slots
/// starting at `cursor` and wrapping around `0` without crossing `end`
/// ([`find_free_run_in`] for the whole pool; the reference of its test).
#[cfg(test)]
fn find_free_run(bits: &[u64], end: usize, cursor: usize, n: usize) -> Option<usize> {
    scan_free_range(bits, cursor, end, n)
        .or_else(|| scan_free_range(bits, 0, cursor.saturating_add(n.saturating_sub(1)).min(end), n))
}

/// Marks bits `first..first + n` as taken (1).
fn set_bits(bits: &mut [u64], first: usize, n: usize) {
    let end = first + n;
    let mut i = first;
    while i < end {
        let word_idx = i / 64;
        let bit = i % 64;
        let count = (64 - bit).min(end - i);
        let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << bit };
        bits[word_idx] |= mask;
        i += count;
    }
}

/// Marks bits `first..first + n` as free (0), returning how many were set.
fn clear_bits(bits: &mut [u64], first: usize, n: usize) -> u32 {
    let end = first + n;
    let mut i = first;
    let mut cleared = 0u32;
    while i < end {
        let word_idx = i / 64;
        let bit = i % 64;
        let count = (64 - bit).min(end - i);
        let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << bit };
        cleared += (bits[word_idx] & mask).count_ones();
        bits[word_idx] &= !mask;
        i += count;
    }
    cleared
}

impl HostHeap {
    /// Whether the queue holds title slot `index`, by its marks
    /// ([`QueueMarks`]), without its lock; `None`: ask the queue (the marks
    /// are not used, or do not reach the slot).
    fn queued(&self, index: u32) -> Option<bool> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index).map(|write| write != 0)
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        // Grab a 512-slot per-worker bump slab when the request is small/medium
        // and plenty of headroom remains (>= 8192 free slots), eliminating
        // 8-thread contention on `pool.next` Mutex.
        const SLAB_SIZE: u32 = 512;
        const SLAB_MAX_REQ: u32 = SMALL_TABLE;
        const SLAB_MIN_FREE: u32 = SLAB_SIZE * 16;

        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);

        let mut fast_hit: Option<u32> = None;
        let mut return_same: Option<(u32, u32)> = None;
        let tls_ok = DYNAMIC_SLAB
            .try_with(|cell| {
                let mut slab = cell.borrow_mut();
                if slab.heap_id == self.id && slab.remaining >= n {
                    let rel = slab.next_rel;
                    slab.next_rel += n;
                    slab.remaining -= n;
                    fast_hit = Some(self.count + rel);
                } else if slab.heap_id == self.id && slab.remaining > 0 {
                    // Return the leftover tail under the same `pool.next` lock below.
                    return_same = Some((slab.next_rel, slab.remaining));
                    slab.remaining = 0;
                    slab.heap_id = 0;
                    slab.pool = None;
                } else if slab.remaining > 0 {
                    slab.flush();
                }
            })
            .is_ok();

        if let Some(first) = fast_hit {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
            return Some(first);
        }

        let want = if tls_ok
            && n <= SLAB_MAX_REQ
            && self.pool.free.load(Ordering::Relaxed) >= SLAB_MIN_FREE
        {
            SLAB_SIZE.min(self.dynamic)
        } else {
            n
        };

        let big = n > SMALL_TABLE;
        #[cfg(feature = "diagnostics")]
        if big {
            crate::copystat::add(crate::copystat::C::BigTables, 1);
            crate::copystat::add(crate::copystat::C::BigTableSlots, u64::from(n));
        }
        let Some((first_rel, got)) = self.pool.alloc_rel(n, want, return_same, big) else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicRefusedSlots, u64::from(n));
                add(C::DynamicFreeAtRefusal, u64::from(self.pool.free.load(Ordering::Relaxed)));
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };

        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicSlots, u64::from(got));
        if got > n {
            let leftover = got - n;
            let stored = DYNAMIC_SLAB
                .try_with(|cell| {
                    let mut slab = cell.borrow_mut();
                    slab.pool = Some(std::sync::Arc::downgrade(&self.pool));
                    slab.heap_id = self.id;
                    slab.next_rel = first_rel + n;
                    slab.remaining = leftover;
                })
                .is_ok();
            if !stored {
                self.pool.release_rel(first_rel + n, leftover);
            }
        }

        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        Some(self.count + first_rel)
    }

    /// [`HostHeap::dynamic`]'s last try for a short table ([`last_resort`]):
    /// exactly `n` slots, which may come from those kept for long tables.
    pub(crate) fn dynamic_last(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let first = self.pool.alloc_last(n)?;
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::DynamicSlots, u64::from(n));
            crate::copystat::add(crate::copystat::C::TablesLastResort, 1);
        }
        Some(self.count + first)
    }

    /// Free dynamic slots.
    pub(crate) fn dynamic_free(&self) -> u32 {
        self.pool.free.load(Ordering::Relaxed)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    #[cfg(test)]
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 6]) {
        let (due, census) = self.textures.due_and_census_at(super::queue_site::DUE, frame);
        (if max == 0 { Vec::new() } else { due.order(max) }, census)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]); beside each slot what
    /// [`TextureQueue::checked`] said of it then, read in the same take of
    /// the lock (the pass asked it slot by slot, under the lock each time);
    /// and the queue's counts ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due_known(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        let (due, census) = self.textures.due_and_census_at(super::queue_site::DUE, frame);
        let (order, known) = if max == 0 { (Vec::new(), Vec::new()) } else { due.ordered(max) };
        (order, known, census)
    }

    /// The write of the entry the queue holds for title slot `index`, by its
    /// marks (0: none; [`QueueMarks`]); `None`: not known so (ask the queue).
    pub(crate) fn texture_slot_write(&self, index: u32) -> Option<u64> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index)
    }

    /// What the pass found of slots it took, each with the write it was
    /// handed and the frame it was found in, grouped by shard so each touched
    /// shard lock is acquired at most once. Leaves `told` empty.
    pub(crate) fn texture_slots_told(&self, told: &mut Vec<(u32, u64, u64, Told)>) {
        if told.is_empty() {
            return;
        }
        told.sort_by_key(|t| TextureQueue::shard_index(t.0));
        let mut i = 0;
        while i < told.len() {
            let s = TextureQueue::shard_index(told[i].0);
            let mut end = i + 1;
            while end < told.len() && TextureQueue::shard_index(told[end].0) == s {
                end += 1;
            }
            let mut shard = self.textures.shard_at(s, super::queue_site::TELL);
            for &(index, write, frame, what) in &told[i..end] {
                match what {
                    Told::Done(again) => {
                        shard.note_served(index, write, frame);
                        match again {
                            Some((due, mapped)) => shard.partly(index, write, due, mapped),
                            None => shard.done(&self.textures.marks, &self.textures.held_count, index, write),
                        }
                    }
                    Told::Recheck(due, at, print, looks, uploaded) => {
                        shard.note_served(index, write, frame);
                        shard.recheck(index, write, due, at, print, looks, uploaded);
                    }
                    Told::Later(at, most) => shard.later(index, write, at, most),
                    Told::Held(due) => shard.hold(&self.textures.held_count, index, write, due),
                }
            }
            i = end;
        }
        told.clear();
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.writes();
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        self.textures.all_due(super::queue_site::OTHER, frame)
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut shard = self.textures.shard(index, super::queue_site::TELL);
        shard.note_served(index, write, crate::frame::current());
        match again {
            Some((frame, mapped)) => shard.partly(index, write, frame, mapped),
            None => shard.done(&self.textures.marks, &self.textures.held_count, index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut shard = self.textures.shard(index, super::queue_site::TELL);
        shard.note_served(index, write, crate::frame::current());
        shard.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.shard(index, super::queue_site::TELL).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        self.textures
            .shard(index, super::queue_site::TELL)
            .later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures
            .shard(index, super::queue_site::TELL)
            .hold(&self.textures.held_count, index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.room_at(super::queue_site::MADE_DUE, frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.shard(index, super::queue_site::TELL).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        self.textures.changed_many(super::queue_site::MADE_DUE, &slots, frame, frame + 1);
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        self.textures.changed_many(super::queue_site::MADE_DUE, &slots, frame, frame + 1);
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut buckets: [Vec<u32>; QUEUE_SHARDS] = std::array::from_fn(|_| Vec::new());
        for slot in slots {
            buckets[TextureQueue::shard_index(slot)].push(slot);
        }
        let mut woken = 0usize;
        for (s, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut shard = self.textures.shard_at(s, super::queue_site::MADE_DUE);
            for &slot in bucket {
                if shard.slots.get(&slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0) {
                    shard.changed_in(&self.textures.marks, &self.textures.writes, slot, frame, frame);
                    woken += 1;
                }
            }
        }
        woken
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut buckets: [Vec<u32>; QUEUE_SHARDS] = std::array::from_fn(|_| Vec::new());
        for slot in slots {
            buckets[TextureQueue::shard_index(slot)].push(slot);
        }
        let mut uploaded = 0usize;
        for (s, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut shard = self.textures.shard_at(s, super::queue_site::MADE_DUE);
            for &slot in bucket {
                // Uploaded before: out of the queue, or in it after an upload (in
                // part, or whole and being looked at again).
                if shard.slots.get(&slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0) {
                    uploaded += 1;
                    if due {
                        shard.changed_in(&self.textures.marks, &self.textures.writes, slot, frame, frame + PAGE_WRITE_AFTER);
                    }
                }
            }
        }
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(uploaded as u64, Relaxed);
        if !due {
            return [held, uploaded, 0];
        }
        [held, uploaded, uploaded]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        self.textures.changed_many(super::queue_site::MADE_DUE, &slots, frame, frame + 1);
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        if remade > 0 {
            bump_view_cache_gen();
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let late = Some(crate::frame::current());
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::castable_alias_source(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
            pending.drain(..).partition(|p| p.flip.heap == own);
        *pending = rest;
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.put(index);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.keep(index, kept);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        // Held back by `show_new_later`: no longer once flipped.
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut late_flipped = 0;
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// For `crate::resource::slot_evict` (`VICTORY_SLOT_EVICT=1`; memory
    /// stack by skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0):
    /// every slot (title or dynamic) showing one of the host textures `raws`
    /// (raw pointers), as (index, raw, whether letting it go is safe, whether
    /// a draw's table showed it after frame `cutoff`). Safe: a title slot a
    /// draw read through a table lately, which that draw makes again by
    /// itself (`HostHeap::mirror_after`). Slots only shaders pick by index
    /// (nothing would make them again) and dynamic ones (a list not yet
    /// reset) are not. The second answer is the slot's table stamp
    /// ([`seen_since`]): a texture a draw reads through a table every frame
    /// never asks for its host copy again, so its last use says nothing of
    /// that.
    pub(crate) fn slots_showing(
        &self,
        raws: &std::collections::HashSet<usize>,
        frame: u64,
        cutoff: u64,
    ) -> Vec<(u32, usize, bool, bool)> {
        self.kept
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                // (A lock to a slot: see `kept`.)
                let raw = {
                    let r = slot.lock().unwrap_or_else(|e| e.into_inner());
                    windows::core::Interface::as_raw(r.as_ref()?) as usize
                };
                raws.contains(&raw).then(|| {
                    let i = i as u32;
                    let ok = i < self.count && !self.sampler && self.tabled_lately(i, frame);
                    (i, raw, ok, seen_since(self.tabled_stamp(i), cutoff, frame))
                })
            })
            .collect()
    }

    /// Title slot `index` goes back to null at once, its host copy about to
    /// be let go by `crate::resource::slot_evict` (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0): as
    /// [`HostHeap::texture_slot_gone`] without its wait, for the copy is
    /// there and goes now. True if the slot was made.
    pub(crate) fn texture_slot_evicted(&self, index: u32) -> bool {
        let _made = self.made.lock(index);
        if self.made.get(index).is_none_or(|key| key == 0) {
            return false;
        }
        // (A wait of `texture_slot_gone` begun for this slot is over.)
        self.texture_slot_here(index);
        self.unmake(index);
        bump_view_cache_gen();
        true
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        let mut retired = Vec::new();
        self.unmake_into(index, &mut retired);
        if let Some(old) = retired.pop() {
            crate::host::retire_resource(old);
        }
    }

    /// Like [`HostHeap::unmake`], collecting any replaced resource into `retired`.
    fn unmake_into(&self, index: u32, retired: &mut Vec<ID3D12Resource>) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep_into(index, None, retired);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        use std::sync::atomic::Ordering::Relaxed;
        let later = stale_after();
        let frame = crate::frame::current();
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) != Some(key) {
                continue;
            }
            // Read through a table in this frame or the two before: a list
            // the card has not run yet may read it.
            let stamp = self.tabled_stamp(slot) & !TABLED_READ;
            let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
            let lately = stamp != 0 && now.wrapping_sub(stamp) <= 2;
            if later {
                STALE_NULLS[2].fetch_add(1, Relaxed);
                if lately {
                    STALE_NULLS[3].fetch_add(1, Relaxed);
                }
                let heap = std::ptr::from_ref(self) as usize;
                STALE_LATER.lock().unwrap_or_else(|e| e.into_inner()).push(StaleNull { heap, slot, key, frame, after: None });
            } else {
                STALE_NULLS[0].fetch_add(1, Relaxed);
                if lately {
                    STALE_NULLS[1].fetch_add(1, Relaxed);
                }
                self.unmake(slot);
            }
        }
    }

    /// The stale slots [`HostHeap::unmake_stale`] left for later
    /// (`VICTORY_STALE_AFTER=1`) that are due: two frames on (the lists
    /// recorded when they went stale are in the line by then), and the card
    /// has finished every submission that was in the air or in the line
    /// then. Each becomes null if it is still made from the same record.
    pub(crate) fn stale_nulls_due(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let heap = std::ptr::from_ref(self) as usize;
        let due: Vec<StaleNull> = {
            let mut later = STALE_LATER.lock().unwrap_or_else(|e| e.into_inner());
            if later.is_empty() {
                return 0;
            }
            let frame = crate::frame::current();
            let (started, finished) = crate::host::submissions();
            let line = started + crate::queue::queued();
            for s in later.iter_mut().filter(|s| s.heap == heap && s.after.is_none() && frame >= s.frame + 2) {
                s.after = Some(line);
            }
            let (due, wait): (Vec<StaleNull>, Vec<StaleNull>) =
                later.drain(..).partition(|s| s.heap == heap && s.after.is_some_and(|a| a <= finished));
            *later = wait;
            due
        };
        let mut nulled = 0;
        for s in due {
            let _made = self.made.lock(s.slot);
            if self.made.get(s.slot) == Some(s.key) {
                self.unmake(s.slot);
                nulled += 1;
                STALE_NULLS[4].fetch_add(1, Relaxed);
            } else {
                STALE_NULLS[5].fetch_add(1, Relaxed);
            }
        }
        nulled
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in_as(index, read, frame, tabled_reread());
    }

    /// [`HostHeap::tabled_in`], with [`tabled_reread`] as `reread` says.
    fn tabled_in_as(&self, index: u32, read: bool, frame: u64, reread: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                // Not in the queue: nothing to take out.
                if self.queued(index) == Some(false) {
                    not_taken(super::queue_site::TABLE);
                    return;
                }
                if self.textures.take_out_at(super::queue_site::TABLE, index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        } else if tabled_out() && reread && self.queued(index) == Some(true) {
            // Read again in the frame of its first read, and queued since
            // that read (the title wrote it again, due `TABLED_GRACE` frames
            // on): this draw brought it up to date too. Asked by the marks
            // alone (without them, every read would take the lock).
            if self.textures.take_out_at(super::queue_site::TABLE, index) {
                TABLED_WRITES[1].fetch_add(1, Relaxed);
                TABLED_WRITES[2].fetch_add(1, Relaxed);
            }
        }
    }

    /// Whether title slot `index` is in the queue of textures picked by
    /// index, by its marks ([`QueueMarks`]; false if they are not used).
    pub(crate) fn texture_slot_queued(&self, index: u32) -> bool {
        self.queued(index) == Some(true)
    }

    /// Whether title slot `index` may be in `TextureQueue` (returns `false`
    /// only when lock-free [`QueueMarks`] definitely show it is not queued).
    #[inline]
    pub(crate) fn texture_slot_maybe_queued(&self, index: u32) -> bool {
        self.queued(index) != Some(false)
    }

    /// Removes `slots` from `TextureQueue` in a shard-grouped batch.
    pub(crate) fn dequeue_textures(&self, slots: &[u32]) {
        if !slots.is_empty() && !self.sampler {
            self.textures.remove_many(super::queue_site::WRITE, slots);
        }
    }

    /// Returns `true` if every slot in `first..first + count` is recently
    /// tabled (`copied_tabled`), shows no host descriptor (`shows_none`),
    /// and is definitely not in `TextureQueue` — meaning `sync_heaps` can
    /// skip reading and diffing the entire span with zero side effects.
    pub(crate) fn span_all_tabled_empty(&self, first: u32, count: u32, frame: u64) -> bool {
        if self.sampler || !self.copied_waits() || count == 0 || !queue_marks() {
            return false;
        }
        let start = first as usize;
        let end = start.saturating_add(count as usize);
        let Some(stamps) = self.tabled.get(start..end) else {
            return false;
        };
        let Some(marks) = self.marks.0.get(start..end) else {
            return false;
        };
        let Some(keys) = self.made.keys.get(start..end) else {
            return false;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // Fast check on tabled stamps first (exits on slot 0 for non-tabled pages).
        for stamp in stamps {
            let s = stamp.load(Ordering::Relaxed) & !TABLED_READ;
            if s == 0 || (now.wrapping_sub(s) & !TABLED_READ) > COPIED_FRAMES {
                return false;
            }
        }
        // Check `QueueMarks`: every slot must be unqueued (write == 0).
        for mark in marks {
            if mark.load(Ordering::Acquire) != 0 {
                return false;
            }
        }
        // Check that every host slot in the span is currently null (`made == 0`).
        for key in keys {
            if key.load(Ordering::Acquire) != 0 {
                return false;
            }
        }
        true
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let keeps = texture && !read_now;
        // Nothing changes when a slot made (not written) is one the queue
        // holds: it stays as it is (`TextureQueue::written`); or when the
        // slot is to leave a queue that does not hold it. (A write always
        // changes the queue.)
        let unchanged_if_queued = match (keeps, seen) {
            (true, true) => Some(true),
            (true, false) => None,
            (false, _) => Some(false),
        };
        if unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
            not_taken(super::queue_site::WRITE);
            return;
        }
        if keeps {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            self.textures.written_at(super::queue_site::WRITE, index, frame, due, seen);
        } else {
            self.textures.take_out_at(super::queue_site::WRITE, index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// Batched [`HostHeap::slot_tabled`] for a contiguous table range
    /// `first..first + n`: loads `crate::frame::current()` once, skips
    /// `tabled_reread()` and per-slot bounds checks, and avoids dirtying
    /// cache lines for slots already stamped for this frame.
    pub(crate) fn slots_tabled_range(&self, first: u32, n: u32) {
        if self.sampler || n == 0 {
            return;
        }
        let start = first as usize;
        let end = start.saturating_add(n as usize).min(self.tabled.len());
        if start >= end {
            return;
        }
        let now = (crate::frame::current() as u32).wrapping_add(1) & !TABLED_READ;
        for stamp in &self.tabled[start..end] {
            if stamp.load(Ordering::Relaxed) & !TABLED_READ != now {
                stamp.store(now, Ordering::Relaxed);
            }
        }
    }

    /// Batched [`HostHeap::slot_tabled`] for sparse offsets `k < limit` in a
    /// large table starting at `base`: loads `crate::frame::current()` once.
    pub(crate) fn slots_tabled_indices(&self, base: u32, offsets: &[(u32, usize)], limit: u32) {
        if self.sampler || offsets.is_empty() {
            return;
        }
        let now = (crate::frame::current() as u32).wrapping_add(1) & !TABLED_READ;
        for &(k, _) in offsets {
            if k < limit
                && let Some(stamp) = self.tabled.get((base + k) as usize)
                && stamp.load(Ordering::Relaxed) & !TABLED_READ != now
            {
                stamp.store(now, Ordering::Relaxed);
            }
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all(|slot| slot % parts == part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // A texture the host renders to or writes: nothing for the
                // pass to bring up to date ([`queue_host_textures`]).
                queue_host_textures() || crate::resource::title_fills(*r as crate::object::This) || {
                    host_texture_left_out();
                    false
                }
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // Only the ones the queue may hold.
            let queued: Vec<u32> = stale.iter().map(|&(slot, _)| slot).filter(|&slot| self.queued(slot) != Some(false)).collect();
            if queued.is_empty() {
                not_taken(super::queue_site::STALE);
            } else {
                self.textures.remove_many(super::queue_site::STALE, &queued);
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table.
    #[inline]
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Identity of this host heap instance (see [`release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this host heap.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        self.release_many(id, &[(first, n)]);
    }

    /// Batched version of [`HostHeap::release`]: frees all `(first, n)` ranges
    /// belonging to this host heap instance under a single lock acquisition.
    pub(crate) fn release_many(&self, id: u64, ranges: &[(u32, u32)]) {
        if id != self.id || ranges.is_empty() {
            return;
        }
        let mut guard = self.pool.next.lock().unwrap_or_else(|e| e.into_inner());
        let mut given = 0u32;
        for &(first, n) in ranges {
            let Some(at) = first.checked_sub(self.count) else {
                continue;
            };
            let end = at.saturating_add(n).min(self.dynamic) as usize;
            if (at as usize) < end {
                let cleared = clear_bits(&mut guard.1, at as usize, end - at as usize);
                self.pool.gave_back(at as usize, cleared);
                given += cleared;
            }
        }
        if given > 0 {
            self.pool.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.pool.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            self.pool.too_long_big.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let mut retired = Vec::new();
        self.make_at_into(index, view, &mut retired);
        if let Some(old) = retired.pop() {
            crate::host::retire_resource(old);
        }
    }

    /// Like [`HostHeap::make_at`], collecting any replaced resource into `retired`.
    pub(crate) fn make_at_into(&self, index: u32, view: &View, retired: &mut Vec<ID3D12Resource>) {
        let staged_at = staged(self.sampler, 0);
        let at_cpu_only = staged_at.is_some();
        let at = staged_at.unwrap_or_else(|| self.cpu(index));
        let kept = make_twinned_in(view, at, self.twin(index), at_cpu_only);
        if kept.is_none() {
            null_for(view, at);
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        self.write_stride(index, if kept.is_some() { view_stride_word(view) } else { 0 });
        self.keep_into(index, kept.flatten(), retired);
    }

    /// Batched version of [`HostHeap::make_listed`] for a whole descriptor
    /// table (`first..first + records.len()`): borrows `LIST_VIEWS` once,
    /// copies all cached descriptors via a single `CopyDescriptors` call (and
    /// one for raw twins when `self.raw != 0`), and appends replaced resources
    /// into `retired`.
    pub(crate) fn make_listed_batch(
        &self,
        recording: u64,
        first: u32,
        records: &[[u32; 3]],
        out: &mut [Option<Listed>],
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if self.sampler || records.is_empty() {
            return;
        }
        let Some(host) = host() else { return };
        let has_raw = self.raw != 0;
        let stride: u32 = if has_raw { 2 } else { 1 };
        let frame = crate::frame::current();
        let epoch = view_cache_epoch();
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = ListViews::new();
            }
            let Some(views) = views.as_mut() else {
                return;
            };
            // Keep cached CPU descriptors across command lists within the same
            // frame and invalidation epoch; wipe on frame rollover, resource
            // invalidation, raw-twin mode change, or capacity overflow at a
            // new recording boundary.
            let need_clear = views.epoch != epoch
                || views.frame != frame
                || views.has_raw != has_raw
                || (views.recording != recording
                    && stride.saturating_mul(views.made.len() as u32 + records.len() as u32)
                        > ListViews::SLOTS);
            if need_clear {
                views.made.clear();
                views.epoch = epoch;
                views.frame = frame;
                views.has_raw = has_raw;
            }
            views.recording = recording;
            let (heap_start, heap_step) = (views.start, views.step);
            debug_assert!(!windows::core::Interface::as_raw(&views._heap).is_null());
            let slot_at = |i: u32| ListViews::slot_at(heap_start, heap_step, i);
            let mut dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(records.len());
            let mut srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(records.len());
            let mut twin_dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::new();
            let mut twin_srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::new();
            #[cfg(feature = "diagnostics")]
            let now_ms = (!self.written.is_empty()).then(|| crate::host::coarse_ms() as u32);
            for (k, &words) in records.iter().enumerate() {
                if words[0] != VIEW_TAG {
                    continue;
                }
                let index = first + k as u32;
                let twins = has_raw && self.twins.get(index as usize).is_some();
                let made = if let Some(made) = views.made.get_mut(&words) {
                    // Per-recording `ready` / `tabled` MUST reset when a cached
                    // descriptor is reused in a different command list so each
                    // list emits its own `Step::Refresh` / transitions / `tabled`.
                    if made.ready_recording != recording {
                        made.listed.ready = (0, 0, false);
                        made.listed.tabled = None;
                        made.ready_recording = recording;
                    }
                    made
                } else {
                    let Some(view) = super::view_at(words[1], words[2]) else {
                        continue;
                    };
                    let at = stride * views.made.len() as u32;
                    if at + stride > ListViews::SLOTS || matches!(view, View::Constant(..)) {
                        continue;
                    }
                    let twin = has_raw && twinned(&view);
                    let twin_slot = twin.then(|| slot_at(at + 1));
                    let Some(kept) = make_twinned_in(&view, slot_at(at), twin_slot, true) else {
                        continue;
                    };
                    let stride_word = view_stride_word(&view);
                    let listed = Listed {
                        kind: crate::draw::view_kind(&view),
                        texture: is_texture_view(&view),
                        ready: (0, 0, false),
                        tabled: None,
                    };
                    views.made.entry(words).or_insert(ListView {
                        view,
                        at,
                        twin,
                        stride_word,
                        kept,
                        listed,
                        ready_recording: recording,
                    })
                };
                dsts.push(self.cpu(index));
                srcs.push(slot_at(made.at));
                #[cfg(feature = "diagnostics")]
                if let (Some(ms), Some(w)) = (now_ms, self.written.get(index as usize)) {
                    w.store(ms, std::sync::atomic::Ordering::Relaxed);
                }
                if made.twin && twins {
                    let twin_index = self.raw + index;
                    twin_dsts.push(self.cpu(twin_index));
                    twin_srcs.push(slot_at(made.at + 1));
                    #[cfg(feature = "diagnostics")]
                    if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_index as usize)) {
                        w.store(ms, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                } else if has_raw {
                    self.clear_twin(index);
                }
                self.write_stride(index, made.stride_word);
                self.keep_ref_into(index, made.kept.as_ref(), retired);
                out[k] = Some(made.listed);
            }
            let copy_all = |dst: &[D3D12_CPU_DESCRIPTOR_HANDLE], src: &[D3D12_CPU_DESCRIPTOR_HANDLE]| {
                match dst.len() {
                    0 => {}
                    1 => {
                        // SAFETY: single slot in our heap from this thread's CPU heap.
                        unsafe {
                            host.device.CopyDescriptorsSimple(
                                1,
                                dst[0],
                                src[0],
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    n => {
                        // SAFETY: `n` 1-slot ranges in our heap from this thread's CPU heap.
                        unsafe {
                            host.device.CopyDescriptors(
                                n as u32,
                                dst.as_ptr(),
                                None,
                                n as u32,
                                src.as_ptr(),
                                None,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                }
            };
            copy_all(&dsts, &srcs);
            copy_all(&twin_dsts, &twin_srcs);
        });
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        let mut out = [None];
        let mut retired = Vec::new();
        self.make_listed_batch(recording, index, &[words], &mut out, &mut retired);
        if let Some(old) = retired.pop() {
            crate::host::retire_resource(old);
        }
        out[0]
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        let mut retired = Vec::new();
        self.make_null_into(index, &mut retired);
        if let Some(old) = retired.pop() {
            crate::host::retire_resource(old);
        }
    }

    /// Like [`HostHeap::make_null`], collecting any replaced resource into `retired`.
    pub(crate) fn make_null_into(&self, index: u32, retired: &mut Vec<ID3D12Resource>) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.at(index));
            self.put(index);
            self.write_stride(index, 0);
        }
        self.clear_twin(index);
        self.keep_into(index, None, retired);
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            write_null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if let Some(old) = self.swap_kept(index, resource) {
            crate::host::retire_resource(old);
        }
    }

    /// Like [`HostHeap::keep`], appending any replaced resource to `retired`
    /// so callers can batch and deduplicate retirements under one lock.
    pub(crate) fn keep_into(&self, index: u32, resource: Option<ID3D12Resource>, retired: &mut Vec<ID3D12Resource>) {
        if let Some(old) = self.swap_kept(index, resource) {
            retired.push(old);
        }
    }

    /// Like [`HostHeap::keep`], borrowing `resource` and skipping COM
    /// `AddRef`/`Release` when the slot already keeps the same COM object.
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        if let Some(old) = self.swap_kept_ref(index, resource) {
            crate::host::retire_resource(old);
        }
    }

    /// Like [`HostHeap::keep_into`], borrowing `resource` and only cloning (COM
    /// `AddRef`) when the slot holds a different COM object.
    pub(crate) fn keep_ref_into(
        &self,
        index: u32,
        resource: Option<&ID3D12Resource>,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if let Some(old) = self.swap_kept_ref(index, resource) {
            retired.push(old);
        }
    }

    fn swap_kept(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        let slot = self.kept.get(index as usize)?;
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        // The same again: nothing to retire.
        if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
            return None;
        }
        std::mem::replace(&mut *slot, resource)
    }

    fn swap_kept_ref(&self, index: u32, resource: Option<&ID3D12Resource>) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        let slot = self.kept.get(index as usize)?;
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        // The same again: zero `AddRef`, zero `Release`, nothing to retire.
        if slot.as_ref().map(Interface::as_raw) == resource.map(Interface::as_raw) {
            return None;
        }
        std::mem::replace(&mut *slot, resource.cloned())
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep_ref(index, Some(buffer));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Returns a permanent null raw SRV (`is_uav == false`) or null raw UAV (`is_uav == true`)
    /// dynamic slot in this heap, allocating and initializing it once on first use.
    pub(crate) fn null_raw_slot(&self, is_uav: bool) -> Option<u32> {
        let idx = usize::from(is_uav);
        let slot = self.null_raw_slots[idx].load(Ordering::Acquire);
        if slot != u32::MAX {
            return Some(slot);
        }
        let _g = self.null_raw_init.lock().unwrap_or_else(|e| e.into_inner());
        let slot = self.null_raw_slots[idx].load(Ordering::Relaxed);
        if slot != u32::MAX {
            return Some(slot);
        }
        let slot = self.dynamic(1)?;
        if is_uav {
            self.null_raw_uav_at(slot);
        } else {
            self.null_raw_at(slot);
        }
        self.null_raw_slots[idx].store(slot, Ordering::Release);
        Some(slot)
    }

    /// Looks up or creates a persistently cached bounded raw SRV/UAV descriptor slot.
    /// Returns `None` ONLY when the cache is full of active (`< 16`-frame-old) entries
    /// or the dynamic pool is exhausted — callers then fall back to per-list `alloc_dynamic(1)`.
    pub(crate) fn cached_root_view(&self, key: RootViewKey, buffer: &ID3D12Resource) -> Option<u32> {
        let frame = crate::frame::current();
        let subs = crate::host::submissions();
        self.cached_root_view_with(key, buffer, frame, subs, ROOT_VIEW_CACHE_CAP)
    }

    fn cached_root_view_with(
        &self,
        key: RootViewKey,
        buffer: &ID3D12Resource,
        frame: u64,
        (begun, finished): (u64, u64),
        cap: usize,
    ) -> Option<u32> {
        // Fast path: shared read lock (~15 ns, zero contention across recording threads).
        // Avoid dirtying the cache line when the entry already carries current stamps.
        {
            let map = self.root_view_cache.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = map.get(&key) {
                if entry.last_frame.load(Ordering::Relaxed) < frame {
                    entry.last_frame.store(frame, Ordering::Relaxed);
                }
                if entry.last_sub.load(Ordering::Relaxed) < begun {
                    entry.last_sub.store(begun, Ordering::Relaxed);
                }
                return Some(entry.slot);
            }
        }
        // Slow path: write lock + double-check.
        let mut map = self.root_view_cache.write().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&key) {
            if entry.last_frame.load(Ordering::Relaxed) < frame {
                entry.last_frame.store(frame, Ordering::Relaxed);
            }
            if entry.last_sub.load(Ordering::Relaxed) < begun {
                entry.last_sub.store(begun, Ordering::Relaxed);
            }
            return Some(entry.slot);
        }
        let slot = if map.len() < cap {
            self.dynamic(1)?
        } else {
            // Only recycle a slot untouched for >= 16 frames AND whose last submission completed.
            // Never force-evict an active slot (caller falls back to per-list dynamic slot).
            let victim = map
                .iter()
                .filter(|(_, e)| {
                    frame.saturating_sub(e.last_frame.load(Ordering::Relaxed)) >= ROOT_VIEW_REUSE_IDLE_FRAMES
                        && finished > e.last_sub.load(Ordering::Relaxed)
                })
                .min_by_key(|(_, e)| e.last_frame.load(Ordering::Relaxed))
                .map(|(&k, _)| k)?;
            map.remove(&victim)?.slot
        };
        if key.is_uav {
            self.raw_uav_at(slot, buffer, key.offset, key.len);
        } else {
            self.raw_at(slot, buffer, key.offset, key.len);
        }
        map.insert(
            key,
            RootViewEntry {
                slot,
                last_frame: AtomicU64::new(frame),
                last_sub: AtomicU64::new(begun),
            },
        );
        Some(slot)
    }

    /// Evicts cached root-view slots untouched for >= 64 frames whose last submission finished,
    /// releasing their `kept[slot]` COM refs (so `shadow::let_go_idle()` can free idle 4 MiB
    /// loose windows) and returning their dynamic slots to `self.pool`.
    pub(crate) fn sweep_root_view_cache(&self) -> usize {
        let frame = crate::frame::current();
        let (_, finished) = crate::host::submissions();
        self.sweep_root_view_cache_at(frame, finished)
    }

    fn sweep_root_view_cache_at(&self, frame: u64, finished: u64) -> usize {
        let freed_slots: Vec<u32> = {
            let mut map = self.root_view_cache.write().unwrap_or_else(|e| e.into_inner());
            if map.is_empty() {
                return 0;
            }
            let expired: Vec<RootViewKey> = map
                .iter()
                .filter(|(_, e)| {
                    frame.saturating_sub(e.last_frame.load(Ordering::Relaxed)) >= ROOT_VIEW_SWEEP_IDLE_FRAMES
                        && finished > e.last_sub.load(Ordering::Relaxed)
                })
                .map(|(&k, _)| k)
                .collect();
            expired
                .into_iter()
                .filter_map(|k| map.remove(&k).map(|e| e.slot))
                .collect()
        }; // Drop `root_view_cache` lock BEFORE `kept`/`retire_resources`/`release_many`.
        if freed_slots.is_empty() {
            return 0;
        }
        let mut retired = Vec::with_capacity(freed_slots.len());
        let mut ranges = Vec::with_capacity(freed_slots.len());
        for &slot in &freed_slots {
            self.keep_into(slot, None, &mut retired);
            ranges.push((slot, 1));
        }
        self.release_many(self.id, &ranges);
        if !retired.is_empty() {
            crate::host::retire_resources(retired);
        }
        freed_slots.len()
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        let mut retired = Vec::new();
        self.constant_at_into(index, buffer, gpu, size, &mut retired);
        if let Some(old) = retired.pop() {
            crate::host::retire_resource(old);
        }
    }

    /// Like [`HostHeap::constant_at`], collecting any replaced resource into `retired`.
    pub(crate) fn constant_at_into(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        gpu: u64,
        size: u32,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let mut made_twin = false;
        if let Some(twin) = self.twin(index)
            && desc.SizeInBytes > 0
        {
            // SAFETY: a live buffer that holds the range.
            let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
            if let Some(offset) = gpu.checked_sub(base)
                && let Some((first, elements)) = cbv_raw_twin_range(offset, desc.SizeInBytes, width)
            {
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: elements,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                // SAFETY: live buffer covering `[first * 4, (first + elements) * 4)`
                // and a valid slot of our heaps.
                unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
                made_twin = true;
            }
        }
        self.twin_made(index, made_twin);
        self.write_stride(index, 0);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep_ref_into(index, holds.then_some(buffer), retired);
    }

    /// Batched version of [`HostHeap::constant_at_into`]: stages up to 256 CBVs
    /// (and raw twin SRVs when present) in a thread-local CPU-only heap, copies
    /// each chunk in one `CopyDescriptors` call per kind, avoids per-slot
    /// `GetGPUVirtualAddress()` calls via caller-provided `buf_base_gpu`, and
    /// skips COM `AddRef`/`Release` when a slot already keeps the same buffer.
    ///
    /// Each tuple is `(slot, buffer, buf_base_gpu, gpu, size)`.
    pub(crate) fn constant_batch_into(
        &self,
        items: &[(u32, &ID3D12Resource, u64, u64, u32)],
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if self.sampler || items.is_empty() {
            return;
        }
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let has_twins = !self.twins.is_empty();
        #[cfg(feature = "diagnostics")]
        let now_ms = (!self.written.is_empty()).then(|| crate::host::coarse_ms() as u32);

        struct ConstBatch<'a> {
            cbv_dsts: [D3D12_CPU_DESCRIPTOR_HANDLE; CONST_BATCH],
            cbv_srcs: [D3D12_CPU_DESCRIPTOR_HANDLE; CONST_BATCH],
            cbv_slots: [u32; CONST_BATCH],
            twin_dsts: [D3D12_CPU_DESCRIPTOR_HANDLE; CONST_BATCH],
            twin_srcs: [D3D12_CPU_DESCRIPTOR_HANDLE; CONST_BATCH],
            kept_bufs: [Option<&'a ID3D12Resource>; CONST_BATCH],
            bloom: [u64; 32],
            n: usize,
            tn: usize,
        }

        impl<'a> ConstBatch<'a> {
            fn new() -> Self {
                Self {
                    cbv_dsts: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); CONST_BATCH],
                    cbv_srcs: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); CONST_BATCH],
                    cbv_slots: [0u32; CONST_BATCH],
                    twin_dsts: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); CONST_BATCH],
                    twin_srcs: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); CONST_BATCH],
                    kept_bufs: [None; CONST_BATCH],
                    bloom: [0u64; 32],
                    n: 0,
                    tn: 0,
                }
            }

            fn flush(&mut self, heap: &HostHeap, device: &ID3D12Device, retired: &mut Vec<ID3D12Resource>) {
                let count = self.n;
                if count == 0 {
                    return;
                }
                match count {
                    1 => {
                        // SAFETY: single slot in our heap from this thread's CPU staging heap.
                        unsafe {
                            device.CopyDescriptorsSimple(
                                1,
                                self.cbv_dsts[0],
                                self.cbv_srcs[0],
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    c => {
                        // SAFETY: `c` unique 1-slot destinations from this thread's CPU staging heap.
                        unsafe {
                            device.CopyDescriptors(
                                c as u32,
                                self.cbv_dsts.as_ptr(),
                                None,
                                c as u32,
                                self.cbv_srcs.as_ptr(),
                                None,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                }
                match self.tn {
                    0 => {}
                    1 => {
                        // SAFETY: single twin slot in our heap from this thread's CPU staging heap.
                        unsafe {
                            device.CopyDescriptorsSimple(
                                1,
                                self.twin_dsts[0],
                                self.twin_srcs[0],
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    tc => {
                        // SAFETY: `tc` unique 1-slot twin destinations from this thread's CPU staging heap.
                        unsafe {
                            device.CopyDescriptors(
                                tc as u32,
                                self.twin_dsts.as_ptr(),
                                None,
                                tc as u32,
                                self.twin_srcs.as_ptr(),
                                None,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                }
                // After the descriptors are visible: update strides and retained COM refs.
                for (&idx, &kept) in self.cbv_slots[..count].iter().zip(&self.kept_bufs[..count]) {
                    heap.write_stride(idx, 0);
                    heap.keep_ref_into(idx, kept, retired);
                }
                self.n = 0;
                self.tn = 0;
                self.bloom.fill(0);
            }
        }

        let ran = CONST_STAGE
            .try_with(|cell| {
                let mut slot = cell.borrow_mut();
                let stage = slot.get_or_insert_with(ConstStage::new);
                let Some(stage) = stage.as_ref() else {
                    return false;
                };
                let mut batch = ConstBatch::new();
                let mut cached_buf_raw: usize = 0;
                let mut cached_buf_width: u64 = 0;
                for &(index, buffer, buf_base_gpu, gpu, size) in items {
                    let word = ((index >> 6) & 31) as usize;
                    let bit = 1u64 << (index & 63);
                    if batch.n == CONST_BATCH
                        || ((batch.bloom[word] & bit) != 0 && batch.cbv_slots[..batch.n].contains(&index))
                    {
                        batch.flush(self, &host.device, retired);
                    }
                    batch.bloom[word] |= bit;
                    let size_in_bytes = constant_bytes(size);
                    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                        BufferLocation: gpu,
                        SizeInBytes: size_in_bytes,
                    };
                    let n = batch.n;
                    let cbv_src = stage.cbv_slot(n);
                    // SAFETY: a slot of this thread's CPU staging heap; memory is the caller's.
                    unsafe { host.device.CreateConstantBufferView(Some(&desc), cbv_src) };
                    batch.cbv_dsts[n] = self.cpu(index);
                    batch.cbv_srcs[n] = cbv_src;
                    batch.cbv_slots[n] = index;
                    batch.kept_bufs[n] = holds.then_some(buffer);
                    #[cfg(feature = "diagnostics")]
                    if let (Some(ms), Some(w)) = (now_ms, self.written.get(index as usize)) {
                        w.store(ms, Ordering::Relaxed);
                    }
                    if has_twins && let Some(twin_flag) = self.twins.get(index as usize) {
                        let twin_range = if size_in_bytes > 0 {
                            debug_assert!(gpu >= buf_base_gpu);
                            let buf_raw = windows::core::Interface::as_raw(buffer) as usize;
                            let buf_width = if buf_raw == cached_buf_raw {
                                cached_buf_width
                            } else {
                                // SAFETY: a live buffer resource.
                                let w = unsafe { buffer.GetDesc() }.Width;
                                cached_buf_raw = buf_raw;
                                cached_buf_width = w;
                                w
                            };
                            gpu.checked_sub(buf_base_gpu)
                                .and_then(|offset| cbv_raw_twin_range(offset, size_in_bytes, buf_width))
                        } else {
                            None
                        };
                        if let Some((first, elements)) = twin_range {
                            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: DXGI_FORMAT_R32_TYPELESS,
                                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_SRV {
                                        FirstElement: first,
                                        NumElements: elements,
                                        StructureByteStride: 0,
                                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                                    },
                                },
                            };
                            let tn = batch.tn;
                            let twin_src = stage.twin_slot(tn);
                            // SAFETY: live buffer covering `[first * 4, (first + elements) * 4)`
                            // and a slot of this thread's staging heap.
                            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin_src) };
                            let twin_idx = self.raw + index;
                            batch.twin_dsts[tn] = self.cpu(twin_idx);
                            batch.twin_srcs[tn] = twin_src;
                            batch.tn = tn + 1;
                            twin_flag.store(true, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                                w.store(ms, Ordering::Relaxed);
                            }
                        } else if twin_flag.swap(false, Ordering::Relaxed) {
                            let tn = batch.tn;
                            let twin_idx = self.raw + index;
                            batch.twin_dsts[tn] = self.cpu(twin_idx);
                            batch.twin_srcs[tn] = stage.null_buffer_view();
                            batch.tn = tn + 1;
                            #[cfg(feature = "diagnostics")]
                            if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                                w.store(ms, Ordering::Relaxed);
                            }
                        }
                    }
                    batch.n = n + 1;
                }
                batch.flush(self, &host.device, retired);
                true
            })
            .unwrap_or(false);

        if !ran {
            // In-place fallback (`VICTORY_VIEW_COPY=0` or thread teardown): still avoids
            // `GetGPUVirtualAddress()` and COM `AddRef`/`Release` churn.
            let mut cached_buf_raw: usize = 0;
            let mut cached_buf_width: u64 = 0;
            for &(index, buffer, buf_base_gpu, gpu, size) in items {
                let size_in_bytes = constant_bytes(size);
                let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    BufferLocation: gpu,
                    SizeInBytes: size_in_bytes,
                };
                // SAFETY: slot of our heap; memory is the caller's.
                unsafe { host.device.CreateConstantBufferView(Some(&desc), self.cpu(index)) };
                #[cfg(feature = "diagnostics")]
                if let (Some(ms), Some(w)) = (now_ms, self.written.get(index as usize)) {
                    w.store(ms, Ordering::Relaxed);
                }
                if has_twins && let Some(twin_flag) = self.twins.get(index as usize) {
                    let twin_range = if size_in_bytes > 0 {
                        debug_assert!(gpu >= buf_base_gpu);
                        let buf_raw = windows::core::Interface::as_raw(buffer) as usize;
                        let buf_width = if buf_raw == cached_buf_raw {
                            cached_buf_width
                        } else {
                            // SAFETY: a live buffer resource.
                            let w = unsafe { buffer.GetDesc() }.Width;
                            cached_buf_raw = buf_raw;
                            cached_buf_width = w;
                            w
                        };
                        gpu.checked_sub(buf_base_gpu)
                            .and_then(|offset| cbv_raw_twin_range(offset, size_in_bytes, buf_width))
                    } else {
                        None
                    };
                    if let Some((first, elements)) = twin_range {
                        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: DXGI_FORMAT_R32_TYPELESS,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV {
                                    FirstElement: first,
                                    NumElements: elements,
                                    StructureByteStride: 0,
                                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                                },
                            },
                        };
                        let twin_idx = self.raw + index;
                        // SAFETY: live buffer covering `[first * 4, (first + elements) * 4)`
                        // and twin slot of our heap.
                        unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), self.cpu(twin_idx)) };
                        twin_flag.store(true, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                            w.store(ms, Ordering::Relaxed);
                        }
                    } else if twin_flag.swap(false, Ordering::Relaxed) {
                        let twin_idx = self.raw + index;
                        write_null_buffer_view(self.cpu(twin_idx));
                        #[cfg(feature = "diagnostics")]
                        if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                            w.store(ms, Ordering::Relaxed);
                        }
                    }
                }
                self.write_stride(index, 0);
                self.keep_ref_into(index, holds.then_some(buffer), retired);
            }
        }
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        // For 32-byte view slots, only the 12-byte `[tag, i, generation]`
        // header is meaningful; storing 16 bytes per slot halves the buffer
        // footprint (23.6 MB -> 11.8 MB) and keeps it L3-resident.
        let seen_step = if step == 32 { 16 } else { step };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * seen_step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, seen_step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        if !out.is_empty() {
            out.sort_unstable();
            out.dedup();
        }
        out
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        self.mirror_words(index, handle, words, for_draw)
    }

    /// Like [`HostHeap::mirror`], using already-read record `words`
    /// (`[tag, i, generation]`) so fused `sync_heaps` avoids re-reading title
    /// memory.
    pub(crate) fn mirror_words(&self, index: u32, handle: u64, words: [u32; 3], for_draw: bool) -> Option<View> {
        if index >= self.count {
            return None;
        }
        if let Some(view) = self.quick_view(index, words) {
            return Some(view);
        }
        let held = self.lock_slot(index);
        let (view, stale) = self.mirror_held(index, handle, words, for_draw);
        drop(held);
        self.unmake_stale(index, stale);
        view
    }

    /// The view of record `words` (`[tag, i, generation]`) if slot `index`
    /// is made from it and nothing has changed it since: nothing to do.
    ///
    /// Most of the asks, from five recording threads, behind one lock while
    /// another held it to make a descriptor (15 % of a recording thread's
    /// time in the opening, profile cpu-1).
    fn quick_view(&self, index: u32, words: [u32; 3]) -> Option<View> {
        let [tag, i, generation] = words;
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
        {
            return view_at(i, generation);
        }
        None
    }

    /// [`HostHeap::mirror_words`] past its quick look, under slot `index`'s
    /// lock, which the caller holds and keeps: the view, and the slots the
    /// write made stale, which the caller makes null when it has let go of
    /// the lock ([`HostHeap::unmake_stale`]).
    fn mirror_held(&self, index: u32, handle: u64, words: [u32; 3], for_draw: bool) -> (Option<View>, Vec<(u32, u64)>) {
        let [tag, i, generation] = words;
        let key = u64::from(generation) << 32 | u64::from(i);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return (None, Vec::new());
        };
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer(index, Some(&view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return (Some(view), stale);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    if kept {
                        return (Some(view), stale);
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            let mut resolved_view: Option<View> = None;
            if !later && !self.sampler && show_new_later() && is_texture_view(&view) {
                let (after, resolved) = begun_before_resolved(&view);
                if let Some(after) = after {
                    // Asked again (each draw that reads the slot, each pass)
                    // while it waits: nothing more to do.
                    let own = (std::ptr::from_ref(self) as usize, index, key);
                    if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                        return (Some(view), stale);
                    }
                    let old = view_at(shown as u32, (shown >> 32) as u32);
                    let kept = old.is_some_and(|old| match kin(&old, &view) {
                        Kin::Same => true,
                        kin => kin.kept(keep_shown()),
                    });
                    if shown == 0 || !kept {
                        #[cfg(feature = "diagnostics")]
                        note_before(index, shown, "neutral, new texture");
                        self.quick_is(index, 0);
                        self.made.set(index, 0);
                        let kept = neutral_for(&view, self.at(index));
                        self.put(index);
                        self.clear_twin(index);
                        self.keep(index, kept);
                    }
                    let late = Some(crate::frame::current());
                    let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late };
                    FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                    NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return (Some(view), stale);
                }
                resolved_view = resolved;
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            let staged_at = staged(self.sampler, 0);
            let at_cpu_only = staged_at.is_some();
            let at = staged_at.unwrap_or_else(|| self.cpu(index));
            let kept = if later {
                None
            } else {
                make_twinned_in(resolved_view.as_ref().unwrap_or(&view), at, self.twin(index), at_cpu_only)
            };
            if kept.is_none() && !self.sampler {
                null_for(&view, at);
            }
            if kept.is_some() || !self.sampler {
                self.put(index);
            }
            self.twin_made(index, kept.is_some() && twinned(&view));
            self.keep(index, kept.flatten());
            self.quick_is(index, if later { 0 } else { key });
            return (Some(view), stale);
        }
        (Some(view), Vec::new())
    }

    /// Slot `index`'s lock ([`Made`]), with the title's writes owed to that
    /// slot ([`mirror_owe`]) made first, as if the thread that wrote them
    /// had taken the lock before this one.
    fn lock_slot(&self, index: u32) -> SlotHeld<'_> {
        let id = Made::lock_id(index);
        let guard = self.made.lock_by_id(id);
        self.held_settled(id, guard, Some(index))
    }

    /// Lock `id`, held (`guard`), with the title's writes owed under it made
    /// (`only`: those of that slot), each from the record its slot holds
    /// now: a later write of the slot is never undone by an earlier one.
    fn held_settled<'a>(&'a self, id: usize, guard: std::sync::MutexGuard<'a, ()>, only: Option<u32>) -> SlotHeld<'a> {
        let mut held = SlotHeld { heap: self, guard: Some(guard), stale: Vec::new() };
        let owed = self.owed.take(id, only);
        if owed.is_empty() {
            return held;
        }
        OWED[if only.is_some() { 1 } else { 2 }].fetch_add(owed.len() as u64, Ordering::Relaxed);
        for (index, handle) in owed {
            let mut record = [0u8; 12];
            if !crate::host::read_into(handle as *const u8, &mut record) {
                continue;
            }
            let word = |n: usize| u32::from_le_bytes([record[4 * n], record[4 * n + 1], record[4 * n + 2], record[4 * n + 3]]);
            let (_, stale) = self.mirror_held(index, handle, [word(0), word(1), word(2)], false);
            if !stale.is_empty() {
                held.stale.push((index, stale));
            }
        }
        held
    }

    /// [`HostHeap::mirror`] of a view the title's own thread wrote at
    /// `handle` (made or copied there by a call). With [`mirror_owe`], when
    /// a helper holds the slot's lock the write is left to whoever takes the
    /// lock next for that slot, or to [`HostHeap::settle_owed`], and the
    /// title's thread goes on: it needs nothing back.
    pub(crate) fn mirror_or_owe(&self, index: u32, handle: u64) {
        if self.owed.shards.is_empty() || index >= self.count {
            self.mirror(index, handle, false);
            return;
        }
        // SAFETY: the handle is a descriptor slot in title memory, just
        // written by the title.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if self.quick_view(index, words).is_some() {
            return;
        }
        let id = Made::lock_id(index);
        let Some(guard) = self.made.try_lock_by_id(id) else {
            self.owed.push(id, index, handle);
            OWED[0].fetch_add(1, Ordering::Relaxed);
            // Let go of meanwhile: made here after all.
            if let Some(guard) = self.made.try_lock_by_id(id) {
                drop(self.held_settled(id, guard, None));
            }
            return;
        };
        // (With those other threads of the title's left under this lock.)
        let held = self.held_settled(id, guard, None);
        let (_, stale) = self.mirror_held(index, handle, words, false);
        drop(held);
        self.unmake_stale(index, stale);
    }

    /// The title's writes owed in this heap ([`mirror_owe`]) are made, each
    /// under its lock (waited for): before our threads read what the title
    /// wrote ahead of the work they do for it.
    pub(crate) fn settle_owed(&self) {
        if self.owed.count.load(Ordering::Acquire) == 0 {
            return;
        }
        for (id, shard) in self.owed.shards.iter().enumerate() {
            if shard.any.load(Ordering::Acquire) {
                drop(self.held_settled(id, self.made.lock_by_id(id), None));
            }
        }
    }

    /// How many of the title's writes wait in this heap ([`mirror_owe`]).
    #[cfg(test)]
    fn owed_count(&self) -> u64 {
        self.owed.count.load(Ordering::Acquire)
    }

    /// Batched version of [`HostHeap::mirror_words`] for `sync_heaps` (`for_draw = false`):
    /// stages up to [`SYNC_BATCH`] descriptors into this thread's CPU-only staging
    /// heap, commits metadata under canonically ordered `Made` locks with a single
    /// `placed` lock, shard-grouped `TextureQueue` updates, coalesced
    /// `CopyDescriptors`/`CopyDescriptorsSimple` calls, and collects replaced
    /// resources into `retired` for batched retirement.
    pub(crate) fn mirror_words_batch(
        &self,
        items: &[(u32, u64, [u32; 3])],
        frame: u64,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if items.is_empty() {
            return;
        }
        if items.len() > SYNC_BATCH {
            for chunk in items.chunks(SYNC_BATCH) {
                self.mirror_words_batch(chunk, frame, retired);
            }
            return;
        }
        // Single-slot batches or non-monotonic indices fall back cleanly.
        let unique = items.len() >= 2 && items.windows(2).all(|w| w[0].0 < w[1].0);
        let Some(host) = unique.then(host).flatten() else {
            for &(index, handle, words) in items {
                self.mirror_words(index, handle, words, false);
            }
            return;
        };

        struct PlacedSpan {
            resource: [u32; 14],
            start: u64,
            first: u32,
            held: u64,
        }

        struct Prepared {
            index: u32,
            handle: u64,
            words: [u32; 3],
            old_shown: u64,
            key: u64,
            view: Option<View>,
            waiting_tex: Option<usize>,
            later: bool,
            src_ptr: usize,
            copy_main: bool,
            twin_src_ptr: Option<usize>,
            kept: Option<ID3D12Resource>,
        }

        let mut fallbacks: Vec<(u32, u64, [u32; 3])> = Vec::new();
        let ran = SYNC_STAGE
            .try_with(|cell| {
                let mut slot = cell.borrow_mut();
                let stage = slot.get_or_insert_with(SyncStage::new);
                let Some(stage) = stage.as_ref() else {
                    return false;
                };

                // Phase 1: pre-filter unchanged slots and build descriptors into
                // this thread's private CPU staging heap without holding `Made` locks.
                let mut prepared: Vec<Prepared> = Vec::with_capacity(items.len());
                let mut stale_unqueue: Vec<u32> = Vec::new();
                let mut main_used = 0usize;
                for &(index, handle, words) in items {
                    if index >= self.count {
                        continue;
                    }
                    let [tag, i, generation] = words;
                    let key = u64::from(generation) << 32 | u64::from(i);
                    if tag == VIEW_TAG
                        && quick_mirror()
                        && self
                            .quick
                            .get(index as usize)
                            .is_some_and(|k| k.load(Ordering::Acquire) == key)
                        && super::view_alive(i, generation)
                    {
                        continue;
                    }
                    let old_shown = self.made.get(index).unwrap_or(0);
                    let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
                    let Some(view) = view else {
                        if old_shown == 0 {
                            // Even when the host slot is already null, a slot
                            // overwritten with non-view bytes or a stale view
                            // must leave `TextureQueue` immediately.
                            if !self.sampler && self.queued(index) != Some(false) {
                                stale_unqueue.push(index);
                            }
                            continue;
                        }
                        prepared.push(Prepared {
                            index,
                            handle,
                            words,
                            old_shown,
                            key: 0,
                            view: None,
                            waiting_tex: None,
                            later: false,
                            src_ptr: if self.sampler {
                                stage.null_sampler().ptr
                            } else {
                                stage.null_view().ptr
                            },
                            copy_main: true,
                            twin_src_ptr: None,
                            kept: None,
                        });
                        continue;
                    };
                    if old_shown == key {
                        if !self.sampler
                            && self.queued(index) != Some(false)
                            && !is_texture_view(&view)
                        {
                            stale_unqueue.push(index);
                        }
                        continue;
                    }
                    let waiting_tex = view.waiting_texture();
                    let later = view.is_buffer() || waiting_tex.is_some();
                    let mut resolved_view: Option<View> = None;
                    if !later && !self.sampler && show_new_later() && is_texture_view(&view) {
                        let (after, resolved) = begun_before_resolved(&view);
                        if after.is_some() {
                            fallbacks.push((index, handle, words));
                            continue;
                        }
                        resolved_view = resolved;
                    }
                    if later {
                        if !self.sampler {
                            // When `keep_views()` may retain `old_shown` in Phase 2,
                            // skip resolving/creating a null view in Phase 1; otherwise
                            // point directly at a pre-created `NullCache` descriptor
                            // (zero COM view creations).
                            let src_ptr = if keep_views() && old_shown != 0 && waiting_tex.is_none() {
                                0
                            } else if let Some(h) = null_for_handle(&view) {
                                h.ptr
                            } else {
                                let k = main_used;
                                main_used += 1;
                                let at = stage.view_slot(k);
                                null_for(&view, at);
                                at.ptr
                            };
                            prepared.push(Prepared {
                                index,
                                handle,
                                words,
                                old_shown,
                                key,
                                view: Some(view),
                                waiting_tex,
                                later: true,
                                src_ptr,
                                copy_main: true,
                                twin_src_ptr: None,
                                kept: None,
                            });
                        } else {
                            prepared.push(Prepared {
                                index,
                                handle,
                                words,
                                old_shown,
                                key,
                                view: Some(view),
                                waiting_tex,
                                later: true,
                                src_ptr: 0,
                                copy_main: false,
                                twin_src_ptr: None,
                                kept: None,
                            });
                        }
                    } else {
                        let k = main_used;
                        main_used += 1;
                        let at = if self.sampler {
                            stage.sampler_slot(k)
                        } else {
                            stage.view_slot(k)
                        };
                        let want_twin = !self.sampler && (index as usize) < self.twins.len();
                        let twin_at = want_twin.then(|| stage.twin_slot(k));
                        let kept = make_twinned_in(resolved_view.as_ref().unwrap_or(&view), at, twin_at, true);
                        let src_ptr = if kept.is_none() && !self.sampler {
                            if let Some(h) = null_for_handle(&view) {
                                h.ptr
                            } else {
                                null_for(&view, at);
                                at.ptr
                            }
                        } else {
                            at.ptr
                        };
                        let copy_main = kept.is_some() || !self.sampler;
                        let twin_src_ptr = (kept.is_some() && twinned(&view) && want_twin)
                            .then(|| stage.twin_slot(k).ptr);
                        prepared.push(Prepared {
                            index,
                            handle,
                            words,
                            old_shown,
                            key,
                            view: Some(view),
                            waiting_tex: None,
                            later: false,
                            src_ptr,
                            copy_main,
                            twin_src_ptr,
                            kept: kept.flatten(),
                        });
                    }
                }

                if !stale_unqueue.is_empty() {
                    self.textures.remove_many(super::queue_site::WRITE, &stale_unqueue);
                }
                if prepared.is_empty() {
                    return true;
                }

                // Phase 2: acquire the touched `Made` locks (in ascending index
                // order, or none held while waiting for one: `Made::lock_all`)
                // so concurrent batches and single-slot callers can never
                // deadlock, then commit metadata and copy all staged slots in
                // one coalesced `CopyDescriptors` / `CopyDescriptorsSimple` call.
                let mut lock_ids: Vec<usize> = prepared.iter().map(|p| Made::lock_id(p.index)).collect();
                lock_ids.sort_unstable();
                lock_ids.dedup();
                let made_guards = self.made.lock_all(&lock_ids);

                let mut main_dsts: Vec<usize> = Vec::with_capacity(prepared.len());
                let mut main_srcs: Vec<usize> = Vec::with_capacity(prepared.len());
                let mut twin_dsts: Vec<usize> = Vec::new();
                let mut twin_srcs: Vec<usize> = Vec::new();
                let mut quick_updates: Vec<(u32, u64)> = Vec::with_capacity(prepared.len());
                let mut queue_ops: Vec<(u32, bool, u64)> = Vec::new();
                let mut placed_ops: Vec<(u32, Option<PlacedSpan>)> = Vec::new();
                let mut written_slots: Vec<u32> = Vec::with_capacity(prepared.len());
                let mut stale_all: Vec<(u32, u32, u64)> = Vec::new();
                let now_stamp = (frame as u32).wrapping_add(1) & !TABLED_READ;
                #[cfg(feature = "diagnostics")]
                let now_ms = (!self.written.is_empty()).then(|| crate::host::coarse_ms() as u32);
                let in_spans = |index: u32| {
                    let bit = 1u64 << (index % 64);
                    self.spanned
                        .0
                        .get(index as usize / 64)
                        .is_none_or(|w| w.load(Ordering::Acquire) & bit != 0)
                };

                for p in &mut prepared {
                    let shown = self.made.get(p.index).unwrap_or(0);
                    let Some(view) = p.view.as_ref() else {
                        if shown == 0 {
                            continue;
                        }
                        if shown != p.old_shown {
                            fallbacks.push((p.index, p.handle, p.words));
                            continue;
                        }
                        written_slots.push(p.index);
                        self.quick_is(p.index, 0);
                        self.made.set(p.index, 0);
                        main_dsts.push(self.cpu(p.index).ptr);
                        main_srcs.push(p.src_ptr);
                        #[cfg(feature = "diagnostics")]
                        if let (Some(ms), Some(w)) = (now_ms, self.written.get(p.index as usize)) {
                            w.store(ms, Ordering::Relaxed);
                        }
                        if self
                            .twins
                            .get(p.index as usize)
                            .is_some_and(|t| t.swap(false, Ordering::Relaxed))
                        {
                            let twin_idx = self.raw + p.index;
                            twin_dsts.push(self.cpu(twin_idx).ptr);
                            twin_srcs.push(stage.null_buffer_view().ptr);
                            #[cfg(feature = "diagnostics")]
                            if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                                w.store(ms, Ordering::Relaxed);
                            }
                        }
                        if !self.sampler {
                            self.write_stride(p.index, 0);
                            if self.queued(p.index) == Some(false) {
                                not_taken(super::queue_site::WRITE);
                            } else {
                                queue_ops.push((p.index, false, 0));
                            }
                            if !in_spans(p.index) && spans_quick() {
                                SPANS_QUICK[0].fetch_add(1, Ordering::Relaxed);
                            } else {
                                SPANS_QUICK[1].fetch_add(1, Ordering::Relaxed);
                                placed_ops.push((p.index, None));
                            }
                            if self.buffers.remove(p.index) {
                                self.changed.put(p.index);
                            }
                        }
                        self.keep_into(p.index, None, retired);
                        continue;
                    };

                    if shown == p.key {
                        continue;
                    }
                    // Guard Phase 1 against TOCTOU races with concurrent writers,
                    // resource release (`descriptor::forget`), lazy texture
                    // creation (`texture_made`), and newly pooled textures.
                    if shown != p.old_shown || !super::view_alive(p.words[1], p.words[2]) {
                        fallbacks.push((p.index, p.handle, p.words));
                        continue;
                    }
                    if let Some(tex) = p.waiting_tex {
                        if !crate::resource::host_waits(tex as crate::object::This) {
                            fallbacks.push((p.index, p.handle, p.words));
                            continue;
                        }
                        super::wait_for(tex, p.handle);
                    } else if !p.later
                        && !self.sampler
                        && show_new_later()
                        && p.kept.as_ref().and_then(crate::pool::begun_before).is_some()
                    {
                        fallbacks.push((p.index, p.handle, p.words));
                        continue;
                    }
                    written_slots.push(p.index);

                    // Record texture-queue, spans, stride, and buffer-set metadata
                    // (matching `note_buffer(index, Some(view), false)`).
                    if !self.sampler {
                        let texture = match view {
                            View::Placed(false, resource, _) if resource[0] != 1 => {
                                PLACED_TEXTURE_SLOTS.fetch_add(1, Ordering::Relaxed);
                                true
                            }
                            View::Shader(r, _)
                                if crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
                            {
                                OBJECT_TEXTURE_SLOTS.fetch_add(1, Ordering::Relaxed);
                                queue_host_textures()
                                    || crate::resource::title_fills(*r as crate::object::This)
                                    || {
                                        host_texture_left_out();
                                        false
                                    }
                            }
                            _ => false,
                        };
                        let stamp = if tabled_out() { self.tabled_stamp(p.index) } else { 0 };
                        let lately =
                            stamp != 0 && u64::from(now_stamp.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
                        // Ported from `queue_texture`: never re-enqueue a texture slot
                        // that `tables()` already read and removed in this frame.
                        let read_now = stamp == now_stamp | TABLED_READ;
                        let keeps = texture && !read_now;
                        if !keeps && self.queued(p.index) == Some(false) {
                            not_taken(super::queue_site::WRITE);
                        } else {
                            let due = if keeps && lately {
                                TABLED_WRITES[0].fetch_add(1, Ordering::Relaxed);
                                frame + TABLED_GRACE
                            } else {
                                0
                            };
                            queue_ops.push((p.index, keeps, due));
                        }
                        let placed_view = match view {
                            View::Placed(false, resource, desc)
                                if resource[0] != 1 && !self.tabled_lately(p.index, frame) =>
                            {
                                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                let held = crate::resource::placed_bytes_from(
                                    resource,
                                    crate::resource::first_mip(desc),
                                );
                                Some(PlacedSpan {
                                    resource: *resource,
                                    start: at,
                                    first: desc[4],
                                    held: held.map_or(u64::MAX, |held| at.saturating_add(held)),
                                })
                            }
                            _ => None,
                        };
                        if placed_view.is_none() && !in_spans(p.index) && spans_quick() {
                            SPANS_QUICK[0].fetch_add(1, Ordering::Relaxed);
                        } else {
                            SPANS_QUICK[1].fetch_add(1, Ordering::Relaxed);
                            placed_ops.push((p.index, placed_view));
                        }
                        let (stride, kind) = view_stride_and_kind(view);
                        self.write_stride(p.index, stride.unwrap_or(0) | kind);
                        let was = if stride.is_some() {
                            self.buffers.put(p.index);
                            true
                        } else {
                            self.buffers.remove(p.index)
                        };
                        if was {
                            self.changed.put(p.index);
                        }
                    }

                    if p.later
                        && keep_views()
                        && shown != 0
                        && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
                    {
                        let kin = kin(&old, view);
                        if kin == Kin::Same {
                            KEPT_VIEWS.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        if is_texture_view(&old) {
                            let kept_old = kin.kept(keep_shown());
                            rewritten(kin, kept_old);
                            if kept_old {
                                continue;
                            }
                        }
                    }

                    #[cfg(feature = "diagnostics")]
                    if !self.sampler && is_texture_view(view) {
                        note_before(p.index, shown, if p.later { "null, waits" } else { "at once" });
                    }
                    self.quick_is(p.index, 0);
                    self.made.set(p.index, if p.later { 0 } else { p.key });
                    if p.copy_main {
                        let src_ptr = if p.src_ptr != 0 {
                            p.src_ptr
                        } else if let Some(h) = null_for_handle(view) {
                            h.ptr
                        } else {
                            let at = stage.view_slot(main_used);
                            main_used += 1;
                            null_for(view, at);
                            at.ptr
                        };
                        main_dsts.push(self.cpu(p.index).ptr);
                        main_srcs.push(src_ptr);
                        #[cfg(feature = "diagnostics")]
                        if let (Some(ms), Some(w)) = (now_ms, self.written.get(p.index as usize)) {
                            w.store(ms, Ordering::Relaxed);
                        }
                    }
                    match p.twin_src_ptr {
                        Some(twin_src) => {
                            let twin_idx = self.raw + p.index;
                            twin_dsts.push(self.cpu(twin_idx).ptr);
                            twin_srcs.push(twin_src);
                            #[cfg(feature = "diagnostics")]
                            if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                                w.store(ms, Ordering::Relaxed);
                            }
                            self.twins[p.index as usize].store(true, Ordering::Relaxed);
                        }
                        None => {
                            if self
                                .twins
                                .get(p.index as usize)
                                .is_some_and(|t| t.swap(false, Ordering::Relaxed))
                            {
                                let twin_idx = self.raw + p.index;
                                twin_dsts.push(self.cpu(twin_idx).ptr);
                                twin_srcs.push(stage.null_buffer_view().ptr);
                                #[cfg(feature = "diagnostics")]
                                if let (Some(ms), Some(w)) = (now_ms, self.written.get(twin_idx as usize)) {
                                    w.store(ms, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    self.keep_into(p.index, p.kept.take(), retired);
                    if !p.later {
                        quick_updates.push((p.index, p.key));
                    }
                }

                // Update `placed` once for the whole batch.
                // First forget every batch slot's old span BEFORE noting any
                // new span, so an earlier slot `A < B` reusing memory once held
                // by `B` never marks `B` stale against `B`'s new view in this
                // same batch.
                if !placed_ops.is_empty() {
                    let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                    for &(idx, _) in &placed_ops {
                        placed.forget(idx);
                        self.spanned.remove(idx);
                    }
                    for (idx, pv) in placed_ops {
                        let span = pv.and_then(|s| {
                            Some((s.start, s.start.saturating_add(placed.bytes(&s.resource)?), s.first, s.held))
                        });
                        if let Some((start, end, first, held)) = span {
                            SPANNED[0].fetch_min(start, Ordering::Relaxed);
                            SPANNED[1].fetch_max(end, Ordering::Relaxed);
                            placed.rule = stale_rule();
                            self.spanned.put(idx);
                            let stale = placed.note(idx, start, end, true);
                            placed.shows(idx, first, held);
                            for slot in stale {
                                // Never evict a slot overwritten in this same
                                // batch: its own write supersedes its old view
                                // (and `self.made` already holds its new key).
                                if written_slots.binary_search(&slot).is_ok() {
                                    continue;
                                }
                                stale_all.push((idx, slot, self.made.get(slot).unwrap_or(0)));
                            }
                        }
                    }
                }

                // Apply shard-grouped TextureQueue writes and stale removals.
                self.textures.apply_writes(super::queue_site::WRITE, &mut queue_ops, frame);
                if !stale_all.is_empty() {
                    STALE[0].fetch_add(stale_all.len() as u64, Ordering::Relaxed);
                    let queued: Vec<u32> = stale_all
                        .iter()
                        .map(|&(_, slot, _)| slot)
                        .filter(|&slot| self.queued(slot) != Some(false))
                        .collect();
                    if queued.is_empty() {
                        not_taken(super::queue_site::STALE);
                    } else {
                        self.textures.remove_many(super::queue_site::STALE, &queued);
                    }
                }

                // Copy all staged descriptors into the shader-visible heap in
                // one coalesced call per heap kind.
                let kind = if self.sampler {
                    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
                } else {
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                };
                copy_descriptor_batch(
                    &host.device,
                    &main_dsts,
                    &main_srcs,
                    self.step as usize,
                    stage.step(self.sampler),
                    kind,
                );
                copy_descriptor_batch(
                    &host.device,
                    &twin_dsts,
                    &twin_srcs,
                    self.step as usize,
                    stage.step(false),
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );

                // Publish quick keys only after the GPU descriptors are written.
                for (index, key) in quick_updates {
                    self.quick_is(index, key);
                }

                drop(made_guards);
                drop(prepared);

                // Phase 3: clear stale slots now that no `Made` locks are held.
                for (writer_index, slot, key) in stale_all {
                    if slot == writer_index || key == 0 {
                        continue;
                    }
                    let _made = self.made.lock(slot);
                    if self.made.get(slot) == Some(key) {
                        self.unmake_into(slot, retired);
                    }
                }
                true
            })
            .unwrap_or(false);

        if !ran {
            for &(index, handle, words) in items {
                self.mirror_words(index, handle, words, false);
            }
            return;
        }
        for (index, handle, words) in fallbacks {
            self.mirror_words(index, handle, words, false);
        }
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let shard = self.textures.shard(index, super::queue_site::OTHER);
        match shard.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Maximum descriptors staged and copied per [`HostHeap::mirror_words_batch`] chunk.
pub(crate) const SYNC_BATCH: usize = 64;

/// Per-thread CPU-only staging heaps for batched [`HostHeap::mirror_words_batch`]
/// descriptor copies (`CopyDescriptors` / `CopyDescriptorsSimple`).
struct SyncStage {
    _heaps: [ID3D12DescriptorHeap; 2],
    starts: [usize; 2],
    steps: [usize; 2],
}

impl SyncStage {
    const VIEW_SLOTS: u32 = (SYNC_BATCH as u32) * 2 + 2;
    const NULL_VIEW_SLOT: usize = SYNC_BATCH * 2;
    const NULL_BUF_SLOT: usize = SYNC_BATCH * 2 + 1;
    const SAMPLER_SLOTS: u32 = (SYNC_BATCH as u32) + 1;
    const NULL_SAMPLER_SLOT: usize = SYNC_BATCH;

    fn new() -> Option<Self> {
        if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
            return None;
        }
        let host = host()?;
        let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32| -> Option<ID3D12DescriptorHeap> {
            // SAFETY: plain CPU-only descriptor heap creation.
            unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count,
                    ..Default::default()
                })
            }
            .ok()
        };
        let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
        let heaps = [make(kinds[0], Self::VIEW_SLOTS)?, make(kinds[1], Self::SAMPLER_SLOTS)?];
        // SAFETY: live heaps, plain queries.
        let (starts, steps) = unsafe {
            (
                [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
            )
        };
        let stage = SyncStage { _heaps: heaps, starts, steps };
        null_view(stage.null_view());
        null_buffer_view(stage.null_buffer_view());
        null_sampler(stage.null_sampler());
        Some(stage)
    }

    #[inline]
    fn view_slot(&self, k: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(k < SYNC_BATCH);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.starts[0] + k * self.steps[0] }
    }

    #[inline]
    fn twin_slot(&self, k: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(k < SYNC_BATCH);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.starts[0] + (SYNC_BATCH + k) * self.steps[0] }
    }

    #[inline]
    fn sampler_slot(&self, k: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(k < SYNC_BATCH);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.starts[1] + k * self.steps[1] }
    }

    #[inline]
    fn null_view(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.starts[0] + Self::NULL_VIEW_SLOT * self.steps[0] }
    }

    #[inline]
    fn null_buffer_view(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.starts[0] + Self::NULL_BUF_SLOT * self.steps[0] }
    }

    #[inline]
    fn null_sampler(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.starts[1] + Self::NULL_SAMPLER_SLOT * self.steps[1] }
    }

    #[inline]
    fn step(&self, sampler: bool) -> usize {
        self.steps[usize::from(sampler)]
    }
}

thread_local! {
    static SYNC_STAGE: std::cell::RefCell<Option<Option<SyncStage>>> = const { std::cell::RefCell::new(None) };
    static CONST_STAGE: std::cell::RefCell<Option<Option<ConstStage>>> = const { std::cell::RefCell::new(None) };
}

/// Maximum CBVs (+ optional raw twins) staged per [`HostHeap::constant_batch_into`] chunk.
const CONST_BATCH: usize = 256;

/// Per-thread CPU-only staging heap for [`HostHeap::constant_batch_into`].
struct ConstStage {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

impl ConstStage {
    /// 256 CBV slots + 256 twin SRV slots + 1 pre-populated null raw buffer SRV.
    const SLOTS: u32 = (CONST_BATCH as u32) * 2 + 1;
    const NULL_BUF_SLOT: usize = CONST_BATCH * 2;

    fn new() -> Option<Self> {
        if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
            return None;
        }
        let host = host()?;
        // SAFETY: plain CPU-only descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: Self::SLOTS,
                ..Default::default()
            })
        }
        .ok()?;
        // SAFETY: live heap, plain queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        let stage = ConstStage { _heap: heap, start, step };
        null_buffer_view(stage.null_buffer_view());
        Some(stage)
    }

    #[inline]
    fn cbv_slot(&self, k: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(k < CONST_BATCH);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + k * self.step }
    }

    #[inline]
    fn twin_slot(&self, k: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(k < CONST_BATCH);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + (CONST_BATCH + k) * self.step }
    }

    #[inline]
    fn null_buffer_view(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + Self::NULL_BUF_SLOT * self.step }
    }
}

/// Coalesces `(dst_ptr, src_ptr)` pairs into contiguous descriptor copy ranges
/// `(dst_start, src_start, count)` where both handles advance by their
/// respective increment steps.
fn coalesce_copy_ranges(
    dsts: &[usize],
    srcs: &[usize],
    dst_step: usize,
    src_step: usize,
    out: &mut [(usize, usize, u32)],
) -> usize {
    let n = dsts.len();
    debug_assert_eq!(n, srcs.len());
    let mut ranges = 0usize;
    let mut i = 0usize;
    while i < n {
        let d0 = dsts[i];
        let s0 = srcs[i];
        let mut len = 1usize;
        while i + len < n
            && dsts[i + len] == d0 + len * dst_step
            && srcs[i + len] == s0 + len * src_step
        {
            len += 1;
        }
        out[ranges] = (d0, s0, len as u32);
        ranges += 1;
        i += len;
    }
    ranges
}

fn copy_descriptor_batch(
    device: &ID3D12Device,
    dsts: &[usize],
    srcs: &[usize],
    dst_step: usize,
    src_step: usize,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    if dsts.is_empty() {
        return;
    }
    debug_assert!(dsts.len() <= SYNC_BATCH);
    let mut ranges_buf = [(0usize, 0usize, 0u32); SYNC_BATCH];
    let count = coalesce_copy_ranges(dsts, srcs, dst_step, src_step, &mut ranges_buf);
    if count == 1 {
        let (d0, s0, len) = ranges_buf[0];
        // SAFETY: single contiguous range in our heap from this thread's CPU staging heap.
        unsafe {
            device.CopyDescriptorsSimple(
                len,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: d0 },
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: s0 },
                kind,
            );
        }
    } else {
        let mut d_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); SYNC_BATCH];
        let mut s_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); SYNC_BATCH];
        let mut sizes = [0u32; SYNC_BATCH];
        for (k, &(d, s, len)) in ranges_buf[..count].iter().enumerate() {
            d_starts[k] = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: d };
            s_starts[k] = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: s };
            sizes[k] = len;
        }
        // SAFETY: `count` valid disjoint destination ranges from this thread's CPU staging heap.
        unsafe {
            device.CopyDescriptors(
                count as u32,
                d_starts.as_ptr(),
                Some(sizes.as_ptr()),
                count as u32,
                s_starts.as_ptr(),
                Some(sizes.as_ptr()),
                kind,
            );
        }
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    at_cpu_only: bool,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((twin_first, twin_count, by)) = window {
            let can_move = by == 0 || staged(false, 1).is_some_and(|s| s.ptr == twin.ptr);
            if !can_move {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                write_null_buffer_view(twin);
            } else if by == 0
                && at_cpu_only
                && raw
                && desc.Format == DXGI_FORMAT_R32_TYPELESS
                && twin_first == first
                && twin_count == count
            {
                // Primary view is already an identical raw R32_TYPELESS SRV in
                // a CPU-only heap: copy instead of invoking a second COM call.
                // SAFETY: `at` is a CPU-only slot, `twin` is a valid slot of our heap.
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        twin,
                        at,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            } else {
                desc.Format = DXGI_FORMAT_R32_TYPELESS;
                desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                    FirstElement: twin_first,
                    NumElements: twin_count,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                };
                // SAFETY: a live buffer and a slot of our heap.
                let start = unsafe {
                    host.device
                        .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                    shadow.buffer.GetGPUVirtualAddress() + twin_first * 4
                };
                if by > 0 && !move_raw(twin, start, twin_count.saturating_mul(4), by) {
                    TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    write_null_buffer_view(twin);
                }
            }
        } else {
            write_null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    at_cpu_only: bool,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let start = address + own.FirstElement * unit;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = view_home(shadow.clone(), start, u64::from(own.NumElements) * unit, kind);
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((twin_first, twin_count, by)) = window {
            let can_move = by == 0 || staged(false, 1).is_some_and(|s| s.ptr == twin.ptr);
            if !can_move {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                write_null_buffer_view(twin);
            } else if by == 0
                && at_cpu_only
                && raw
                && desc.Format == DXGI_FORMAT_R32_TYPELESS
                && twin_first == first
                && twin_count == count
            {
                // Primary view is already an identical raw R32_TYPELESS UAV in
                // a CPU-only heap: copy instead of invoking a second COM call.
                // SAFETY: `at` is a CPU-only slot, `twin` is a valid slot of our heap.
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        twin,
                        at,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            } else {
                desc.Format = DXGI_FORMAT_R32_TYPELESS;
                desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                    FirstElement: twin_first,
                    NumElements: twin_count,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                };
                // SAFETY: a live buffer and a slot of our heap.
                let start = unsafe {
                    host.device
                        .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                    shadow.buffer.GetGPUVirtualAddress() + twin_first * 4
                };
                if by > 0 && !move_raw(twin, start, twin_count.saturating_mul(4), by) {
                    TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    write_null_buffer_view(twin);
                }
            }
        } else {
            write_null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(
    texture: &ID3D12Resource,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
    allow_r9g9b9e5: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // Relaxed format casting (`CreateCommittedResource3`): keep the requested
    // `R9G9B9E5_SHAREDEXP` (67) view format on castable R32 textures.
    if allow_r9g9b9e5 && !unordered && view == 67 && matches!(own, 39 | 42) {
        return true;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        crate::resource::note_cast(
            if unordered { "unordered access" } else { "shader resource" },
            own,
            view,
        );
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Computes `(FirstElement, NumElements)` for a `DXGI_FORMAT_R32_TYPELESS`
/// raw SRV twin mirroring a CBV of `cbv_bytes` bytes at byte `offset` inside
/// a host buffer of total byte size `width`.
///
/// Always guarantees `FirstElement * 4 == offset`, `offset % 16 == 0`,
/// `NumElements >= 1`, and `(FirstElement + NumElements) * 4 <= width`, even
/// when `constant_bytes(size)` rounded up past the end of `buffer`.
/// Returns `None` when the twin must be a null raw buffer SRV.
#[inline]
fn cbv_raw_twin_range(offset: u64, cbv_bytes: u32, width: u64) -> Option<(u64, u32)> {
    if !offset.is_multiple_of(16) {
        return None;
    }
    let avail = width.saturating_sub(offset) & !3;
    let raw_bytes = u64::from(cbv_bytes).min(avail) as u32;
    if raw_bytes < 4 {
        return None;
    }
    Some((offset / 4, raw_bytes / 4))
}

/// Synthesizes an explicit `R9G9B9E5_SHAREDEXP` SRV description for a default
/// (`None`) SRV of a placed `R9G9B9E5` alias backed by a castable `R32` source
/// texture.
fn default_r9g9b9e5_srv_desc(own: &D3D12_RESOURCE_DESC) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    const DEFAULT_MAPPING: u32 = 5768;
    let (view_dim, anon) = match own.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if own.DepthOrArraySize > 1 {
                (
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                            MostDetailedMip: 0,
                            MipLevels: u32::MAX,
                            FirstArraySlice: 0,
                            ArraySize: u32::from(own.DepthOrArraySize),
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )
            } else {
                (
                    D3D12_SRV_DIMENSION_TEXTURE1D,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture1D: D3D12_TEX1D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: u32::MAX,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            if own.DepthOrArraySize > 1 {
                (
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                            MostDetailedMip: 0,
                            MipLevels: u32::MAX,
                            FirstArraySlice: 0,
                            ArraySize: u32::from(own.DepthOrArraySize),
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )
            } else {
                (
                    D3D12_SRV_DIMENSION_TEXTURE2D,
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: u32::MAX,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                )
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: u32::MAX,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        _ => return None,
    };
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: view_dim,
        Shader4ComponentMapping: DEFAULT_MAPPING,
        Anonymous: anon,
    })
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned_in(view, at, None, false)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; constant buffers get a raw `R32_TYPELESS` SRV of the same
/// bytes so shaders can read CBVs and buffer SRVs uniformly via `rawBufferLoad`,
/// other non-buffer views have none). `at_cpu_only`: whether `at` lies in a
/// non-shader-visible CPU heap (allowing `CopyDescriptorsSimple` from `at` -> `twin`).
fn make_twinned_in(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    at_cpu_only: bool,
) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slot of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
            }
            if let Some(twin) = twin {
                let offset = shadow.offset(address);
                if let Some((first, elements)) =
                    cbv_raw_twin_range(offset, desc.SizeInBytes, shadow.width())
                {
                    let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: first,
                                NumElements: elements,
                                StructureByteStride: 0,
                                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            },
                        },
                    };
                    // SAFETY: `shadow.buffer` is live and covers
                    // `[first * 4, (first + elements) * 4)`; `twin` is a valid slot of our heap.
                    unsafe {
                        device.CreateShaderResourceView(&shadow.buffer, Some(&raw), twin);
                    }
                } else {
                    write_null_buffer_view(twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            // Zero-copy castable alias: if this placed R9G9B9E5_SHAREDEXP view
            // aliases a host texture created with relaxed format casting, bind
            // the SRV directly on the source resource (both for explicit and
            // default-desc SRVs) instead of allocating an empty duplicate.
            let (castable_source, copy) = match crate::resource::castable_alias_source(resource) {
                Some((source, copy)) => (Some(source), Some(copy)),
                None => (None, crate::resource::host_copy(resource)),
            };
            if let Some(copy) = copy {
                let allow_r9g9b9e5 = castable_source.is_some();
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    if matches!(own.Format.0, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own.Format.0, *desc)) {
                            seen.push((own.Format.0, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own.Format.0,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if allow_r9g9b9e5 {
                    match desc.as_mut() {
                        Some(d) if d.Format.0 == 0 => {
                            d.Format = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
                        }
                        Some(_) => {}
                        None => {
                            // Default-desc SRV on a castable R32 source: build
                            // an explicit `R9G9B9E5_SHAREDEXP` SRV matching the
                            // source texture's dimension and slice count.
                            // SAFETY: a live resource.
                            let own = unsafe { texture.GetDesc() };
                            desc = default_r9g9b9e5_srv_desc(&own);
                            if desc.is_none() {
                                return None;
                            }
                        }
                    }
                }
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false, allow_r9g9b9e5) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if !allow_r9g9b9e5
                    && let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    // SAFETY: a live resource.
                    let levels = u32::from(unsafe { texture.GetDesc() }.MipLevels);
                    if !from_base(desc, copy.base, levels) {
                        once!(dimension = desc.ViewDimension.0, "a view of a host copy without its largest levels not made");
                        return None;
                    }
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::resource::mark_twin_shader_srv(resource);
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin, at_cpu_only)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin, at_cpu_only)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true, false) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin, at_cpu_only)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin, at_cpu_only)
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`) that has `levels` levels. What it
/// shows of larger ones, if any, is left out. `false`: a view that cannot
/// show such a copy (not of a two-dimensional texture), made of none.
///
/// The copy may begin after the level a view starts at: one of the
/// smallest levels made for a slot held back for room
/// (`crate::resource::tail_base`), or a view written after the copy was
/// made. Views of one layer of an array (the title views some textures of
/// one layer so) are moved as plain ones are; until 4 Dec they were not, and
/// such a view of a copy of the smallest levels asked for levels the copy
/// lacks: Direct3D 12 takes an invalid view for an invalid call and removes
/// the device (blur-on-1 and blur-dred-1, 48 s in, at the first slots held
/// back for room).
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, levels: u32) -> bool {
    let levels = levels.max(1);
    let fit = |most: &mut u32, mips: &mut u32, clamp: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base);
        if *mips != u32::MAX {
            *mips = mips.saturating_sub(lost).max(1);
        }
        *clamp = (*clamp - base as f32).max(0.0);
        // Within the copy's levels, whatever the title's view said.
        *most = (*most).min(levels - 1);
        if *mips != u32::MAX {
            *mips = (*mips).min(levels - *most);
        }
        *clamp = clamp.min((levels - 1) as f32);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            fit(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
            true
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            fit(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
            true
        }
        _ => false,
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    seen_step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let count = (records.len() / self.step).min(self.len.saturating_sub(first as usize * self.seen_step) / self.seen_step);
        if count == 0 {
            return;
        }
        let at = first as usize * self.seen_step;
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), count * self.seen_step) };
        if self.step == 32 && self.seen_step == 16 {
            changed_headers_12_slice(last, &records[..count * 32], count, first, out);
        } else {
            changed_records(last, &records[..count * self.step], self.step, first, out);
        }
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed_headers_12`]); `bits` is room. False
    /// when a page of them could not be read: those before it are done, the
    /// others stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.seen_step;
        let count = count.min(self.len.saturating_sub(at) / self.seen_step);
        if self.step != 32 || self.seen_step != 16 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed_headers_12(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `[tag, i, generation]` record header last seen at slot `index`.
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has slot `index`.
    pub(crate) unsafe fn seen_words(&self, index: u32) -> [u32; 3] {
        let at = index as usize * self.seen_step;
        if at + 12 > self.len {
            return [0; 3];
        }
        // SAFETY: within `self.len`, disjoint per worker.
        unsafe { self.at.add(at).cast::<[u32; 3]>().read_unaligned() }
    }
}

/// Compares 12-byte descriptor headers from 32-byte title records against
/// 16-byte compact seen entries, updating `last` and appending changed slot
/// indices to `out`. Dispatches to 4-record-per-iteration AVX2 when available.
fn changed_headers_12_slice(
    last: &mut [u8],
    records: &[u8],
    count: usize,
    first: u32,
    out: &mut Vec<u32>,
) {
    #[cfg(target_arch = "x86_64")]
    if count >= 4 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support just verified via runtime CPUID check; lengths checked below.
        unsafe { changed_headers_12_avx2(last, records, count, first, out) };
        return;
    }
    changed_headers_12_scalar(last, records, count, first, out);
}

fn changed_headers_12_scalar(
    last: &mut [u8],
    records: &[u8],
    count: usize,
    first: u32,
    out: &mut Vec<u32>,
) {
    for n in 0..count {
        let old = &mut last[n * 16..n * 16 + 12];
        let new = &records[n * 32..n * 32 + 12];
        if old != new {
            old.copy_from_slice(new);
            last[n * 16 + 12..n * 16 + 16].fill(0);
            out.push(first + n as u32);
        }
    }
}

/// AVX2-accelerated 4-slot-per-iteration (128B title / 64B seen) 12-byte
/// record-header diff.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_headers_12_avx2(
    last: &mut [u8],
    records: &[u8],
    count: usize,
    first: u32,
    out: &mut Vec<u32>,
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_castsi128_si256,
        _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_inserti128_si256, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_or_si256, _mm256_setr_epi32, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm256_testz_si256, _mm256_xor_si256,
    };
    let count = count.min(last.len() / 16).min(records.len() / 32);
    let mask = _mm256_setr_epi32(-1, -1, -1, 0, -1, -1, -1, 0);
    let zero = _mm256_setzero_si256();
    let last_ptr = last.as_mut_ptr();
    let rec_ptr = records.as_ptr();
    let mut n = 0usize;
    while n + 4 <= count {
        // SAFETY: `n + 4 <= count`, so `rec_ptr.add(n * 32 + 96 + 16) <= rec_ptr.add(count * 32)`
        // and `last_ptr.add(n * 16 + 64) <= last_ptr.add(count * 16)`.
        let (r0, r1, r2, r3, old0_raw, old1_raw) = unsafe {
            let r = rec_ptr.add(n * 32);
            let l = last_ptr.add(n * 16);
            (
                _mm_loadu_si128(r.cast::<__m128i>()),
                _mm_loadu_si128(r.add(32).cast::<__m128i>()),
                _mm_loadu_si128(r.add(64).cast::<__m128i>()),
                _mm_loadu_si128(r.add(96).cast::<__m128i>()),
                _mm256_loadu_si256(l.cast::<__m256i>()),
                _mm256_loadu_si256(l.add(32).cast::<__m256i>()),
            )
        };
        let v0 = _mm256_and_si256(
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r1),
            mask,
        );
        let v1 = _mm256_and_si256(
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r2), r3),
            mask,
        );
        let old0 = _mm256_and_si256(old0_raw, mask);
        let old1 = _mm256_and_si256(old1_raw, mask);
        let d0 = _mm256_xor_si256(v0, old0);
        let d1 = _mm256_xor_si256(v1, old1);
        let any = _mm256_or_si256(d0, d1);
        if _mm256_testz_si256(any, any) == 0 {
            // SAFETY: `last_ptr.add(n * 16 + 64)` is in bounds.
            unsafe {
                let l = last_ptr.add(n * 16);
                _mm256_storeu_si256(l.cast::<__m256i>(), v0);
                _mm256_storeu_si256(l.add(32).cast::<__m256i>(), v1);
            }
            let m0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d0, zero))) ^ 0xff;
            let m1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d1, zero))) ^ 0xff;
            if (m0 & 0x0f) != 0 {
                out.push(first + n as u32);
            }
            if (m0 & 0xf0) != 0 {
                out.push(first + (n + 1) as u32);
            }
            if (m1 & 0x0f) != 0 {
                out.push(first + (n + 2) as u32);
            }
            if (m1 & 0xf0) != 0 {
                out.push(first + (n + 3) as u32);
            }
        }
        n += 4;
    }
    if n < count {
        changed_headers_12_scalar(
            &mut last[n * 16..],
            &records[n * 32..],
            count - n,
            first + n as u32,
            out,
        );
    }
}

/// AVX2 32-byte-vectorized full-record diff for 16-byte (sampler) and 32-byte
/// descriptor records.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_records_avx2(
    last: &mut [u8],
    records: &[u8],
    step: usize,
    first: u32,
    out: &mut Vec<u32>,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256, _mm256_testz_si256,
        _mm256_xor_si256,
    };
    let len = last.len().min(records.len());
    let mut byte_off = 0usize;
    let last_ptr = last.as_mut_ptr();
    let rec_ptr = records.as_ptr();
    // Fast 128-byte (4x32B) skip loop across unchanged blocks.
    while byte_off + 128 <= len {
        // SAFETY: `byte_off + 128 <= len`.
        let (a0, a1, a2, a3, b0, b1, b2, b3) = unsafe {
            (
                _mm256_loadu_si256(last_ptr.add(byte_off).cast::<__m256i>()),
                _mm256_loadu_si256(last_ptr.add(byte_off + 32).cast::<__m256i>()),
                _mm256_loadu_si256(last_ptr.add(byte_off + 64).cast::<__m256i>()),
                _mm256_loadu_si256(last_ptr.add(byte_off + 96).cast::<__m256i>()),
                _mm256_loadu_si256(rec_ptr.add(byte_off).cast::<__m256i>()),
                _mm256_loadu_si256(rec_ptr.add(byte_off + 32).cast::<__m256i>()),
                _mm256_loadu_si256(rec_ptr.add(byte_off + 64).cast::<__m256i>()),
                _mm256_loadu_si256(rec_ptr.add(byte_off + 96).cast::<__m256i>()),
            )
        };
        let d0 = _mm256_xor_si256(a0, b0);
        let d1 = _mm256_xor_si256(a1, b1);
        let d2 = _mm256_xor_si256(a2, b2);
        let d3 = _mm256_xor_si256(a3, b3);
        let any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
        if _mm256_testz_si256(any, any) == 0 {
            if step == 32 {
                let base_slot = first + (byte_off / 32) as u32;
                let diffs = [(d0, b0, 0usize), (d1, b1, 32), (d2, b2, 64), (d3, b3, 96)];
                for (k, (d, b, off)) in diffs.into_iter().enumerate() {
                    if _mm256_testz_si256(d, d) == 0 {
                        // SAFETY: `byte_off + off + 32 <= len`.
                        unsafe { _mm256_storeu_si256(last_ptr.add(byte_off + off).cast::<__m256i>(), b) };
                        out.push(base_slot + k as u32);
                    }
                }
            } else {
                let base_slot = first + (byte_off / step) as u32;
                let block_last = &mut last[byte_off..byte_off + 128];
                let block_rec = &records[byte_off..byte_off + 128];
                for (k, (old, new)) in block_last
                    .chunks_exact_mut(step)
                    .zip(block_rec.chunks_exact(step))
                    .enumerate()
                {
                    if old != new {
                        old.copy_from_slice(new);
                        out.push(base_slot + k as u32);
                    }
                }
            }
        }
        byte_off += 128;
    }
    if byte_off < len {
        let base_slot = first + (byte_off / step) as u32;
        for (k, (old, new)) in last[byte_off..len]
            .chunks_exact_mut(step)
            .zip(records[byte_off..len].chunks_exact(step))
            .enumerate()
        {
            if old != new {
                old.copy_from_slice(new);
                out.push(base_slot + k as u32);
            }
        }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at in AVX2 128-byte
/// blocks when available, or sixteen records at a time otherwise.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    #[cfg(target_arch = "x86_64")]
    if (step == 16 || step == 32)
        && last.len().min(records.len()) >= 128
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: AVX2 verified via runtime CPUID; `step` divides 128.
        unsafe { changed_records_avx2(last, records, step, first, out) };
        return;
    }
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::{changed_records, clear_bits, find_free_run, set_bits};

    #[test]
    fn bitset_allocator_matches_reference() {
        fn ref_find(taken: &[bool], cursor: usize, n: usize) -> Option<usize> {
            let end = taken.len();
            let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
            let mut run = 0;
            let mut last = usize::MAX;
            for at in (cursor..end).chain(0..second_end) {
                if at != last.wrapping_add(1) {
                    run = 0;
                }
                last = at;
                run = if taken[at] { 0 } else { run + 1 };
                if run == n {
                    return Some(at + 1 - n);
                }
            }
            None
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for end in [1usize, 7, 63, 64, 65, 191, 256, 300] {
            let mut ref_taken = vec![false; end];
            let mut bits = vec![0u64; end.div_ceil(64)];
            let mut cursor = 0usize;
            let mut allocs: Vec<(usize, usize)> = Vec::new();
            for _ in 0..800 {
                if !allocs.is_empty() && next() % 3 == 0 {
                    let i = next() % allocs.len();
                    let (first, n) = allocs.swap_remove(i);
                    let ref_cleared = ref_taken[first..first + n].iter().filter(|t| **t).count() as u32;
                    ref_taken[first..first + n].fill(false);
                    assert_eq!(clear_bits(&mut bits, first, n), ref_cleared);
                } else {
                    let n = 1 + (next() % end.min(80));
                    let expected = ref_find(&ref_taken, cursor, n);
                    let got = find_free_run(&bits, end, cursor, n);
                    assert_eq!(got, expected, "end={end} cursor={cursor} n={n}");
                    if let Some(first) = got {
                        ref_taken[first..first + n].fill(true);
                        set_bits(&mut bits, first, n);
                        cursor = (first + n) % end;
                        allocs.push((first, n));
                    }
                }
            }
        }
    }

    /// Long tables are made in the big zone while the small one is cut up
    /// by slabs, and each zone lends the other its room when full.
    #[test]
    fn long_tables_find_room_in_the_big_zone() {
        let pool = super::DynamicPool::with_split(1 << 16, 1 << 15);
        // Slabs of 128 with 100 kept and 28 given back fill the small zone.
        let mut slabs = 0;
        while let Some((first, got)) = pool.alloc_rel(128, 128, None, false) {
            if first >= 1 << 15 {
                pool.release_rel(first, got);
                break;
            }
            pool.release_rel(first + 100, 28);
            slabs += 1;
        }
        assert_eq!(slabs, (1 << 15) / 128);
        // No run of 200 in the small zone; the big zone has them.
        let (first, _) = pool.alloc_rel(200, 200, None, true).expect("a long table");
        assert!(first >= 1 << 15);
        // A small request takes the small zone's holes first.
        let (first, _) = pool.alloc_rel(20, 20, None, false).expect("a short table");
        assert!(first < 1 << 15);
        // The small zone full of runs too short: a slab goes to the big zone
        // while more stay free there than three times what the long tables
        // asked for lately (600), not after.
        let (first, _) = pool.alloc_rel(128, 128, None, false).expect("a slab");
        assert!(first >= 1 << 15);
        let mut spilled = 1;
        while pool.alloc_rel(128, 128, None, false).is_some() {
            spilled += 1;
        }
        // (32,568 free after the long table; each slab needs 128 + 600.)
        assert_eq!(spilled, 249);
        // Long tables find what was kept for them: 696 slots, as runs of 128
        // (where the first loop's probe slab was) and 568 (the zone's end).
        assert_eq!(pool.free_big.load(std::sync::atomic::Ordering::Relaxed), 696);
        assert!(pool.alloc_rel(568, 568, None, true).is_some());
        assert!(pool.alloc_rel(129, 129, None, true).is_none());
        // Many long tables lately: half the big zone is theirs, no more.
        let pool = super::DynamicPool::with_split(1 << 16, 1 << 15);
        for _ in 0..8 {
            let (first, got) = pool.alloc_rel(2000, 2000, None, true).expect("a long table");
            pool.release_rel(first, got);
        }
        assert_eq!(pool.kept_for_long(), 1 << 14);
        let mut slabs = 0;
        while pool.alloc_rel(128, 128, None, false).is_some() {
            slabs += 1;
        }
        // The whole small zone (256 slabs), then 128 in the big zone.
        assert_eq!(slabs, 256 + 128);
        assert!(pool.alloc_rel(16_000, 16_000, None, true).is_some());
        // One zone, as before, for pools too small to share or no share.
        assert_eq!(super::zone_split(1 << 15, 40), 1 << 15);
        assert_eq!(super::zone_split(1 << 18, 0), 1 << 18);
        assert_eq!(super::zone_split(1 << 18, 40), (1 << 18) - 104_857);
    }

    #[test]
    fn a_short_tables_last_try_takes_part_of_the_long_tables_reserve() {
        use std::sync::atomic::Ordering::Relaxed;
        let pool = super::DynamicPool::with_split(1 << 16, 1 << 15);
        let (first, got) = pool.alloc_rel(2000, 2000, None, true).expect("a long table");
        pool.release_rel(first, got);
        assert_eq!(pool.kept_for_long(), 6000);
        // Slabs fill the small zone, then the big one down to what is kept.
        let mut slabs = 0;
        while pool.alloc_rel(128, 128, None, false).is_some() {
            slabs += 1;
        }
        assert_eq!(slabs, 256 + 209);
        assert_eq!(pool.free_big.load(Relaxed), 6016);
        assert!(pool.alloc_rel(100, 100, None, false).is_none());
        // The last try leaves the long tables a third: 2,000.
        let mut last = 0;
        while pool.alloc_last(100).is_some() {
            last += 1;
        }
        assert_eq!(last, 40);
        assert_eq!(pool.free_big.load(Relaxed), 2016);
        assert!(pool.alloc_last(129).is_none());
        assert!(pool.alloc_rel(2000, 2000, None, true).is_some());
    }

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }

    #[test]
    fn changed_headers_12_matches_scalar_and_ignores_tail_padding() {
        for count in [0usize, 1, 3, 4, 5, 17, 128, 255, 2048] {
            let mut seed = 0xfeed_face_u64 ^ count as u64;
            let mut next = || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                (seed >> 33) as u8
            };
            let mut last_simd = vec![0u8; count * 16];
            let mut records = vec![0u8; count * 32];
            for slot in 0..count {
                for b in 0..12 {
                    let v = next();
                    last_simd[slot * 16 + b] = v;
                    records[slot * 32 + b] = v;
                }
                // Fill title bytes 12..31 with random garbage that must be ignored.
                for b in 12..32 {
                    records[slot * 32 + b] = next();
                }
            }
            let mut last_scalar = last_simd.clone();
            let mut expected = Vec::new();
            for slot in 0..count {
                if slot % 7 == 0 || slot % 13 == 3 {
                    records[slot * 32 + (slot % 12)] ^= 0x5a;
                    expected.push(500 + slot as u32);
                }
            }
            let mut out_simd = Vec::new();
            let mut out_scalar = Vec::new();
            super::changed_headers_12_slice(&mut last_simd, &records, count, 500, &mut out_simd);
            super::changed_headers_12_scalar(&mut last_scalar, &records, count, 500, &mut out_scalar);
            assert_eq!(out_simd, expected, "count={count}");
            assert_eq!(out_simd, out_scalar, "count={count}");
            assert_eq!(last_simd, last_scalar, "count={count}");
            // Mutate only padding bytes 12..31: must report zero changes.
            for slot in 0..count {
                records[slot * 32 + 12] ^= 0xff;
                records[slot * 32 + 31] ^= 0xaa;
            }
            out_simd.clear();
            super::changed_headers_12_slice(&mut last_simd, &records, count, 500, &mut out_simd);
            assert!(out_simd.is_empty(), "padding bytes must not trigger diffs (count={count})");
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// Pre-created read-only CPU descriptor heap holding all 18 distinct null
/// CBV/SRV/UAV descriptors that [`null_for`] can produce, eliminating thousands
/// of per-frame COM `CreateShaderResourceView` / `CreateUnorderedAccessView` /
/// `CreateConstantBufferView` calls in favor of `CopyDescriptorsSimple` (or
/// direct batched `CopyDescriptors` source handles).
struct NullCache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

// SAFETY: D3D12 CPU-only descriptor heaps are immutable once populated and
// safe to read concurrently via `CopyDescriptors` / `CopyDescriptorsSimple`.
unsafe impl Send for NullCache {}
// SAFETY: as above.
unsafe impl Sync for NullCache {}

impl NullCache {
    const SLOT_VIEW_2D: usize = 0;
    const SLOT_BUF_SRV: usize = 1;
    const SLOT_CBV: usize = 2;
    const SLOT_BUF_UAV: usize = 3;
    const SLOT_UAV_2D: usize = 4;
    const SLOT_UAV_1D: usize = 5;
    const SLOT_UAV_1D_ARRAY: usize = 6;
    const SLOT_UAV_2D_ARRAY: usize = 7;
    const SLOT_UAV_3D: usize = 8;
    /// Texture SRV dimensions `2..=10` mapped directly to `9 + (dim - 2)`.
    const SLOT_SRV_DIM_BASE: usize = 9;
    const COUNT: u32 = 18;

    fn get() -> Option<&'static Self> {
        static CACHE: std::sync::OnceLock<Option<NullCache>> = std::sync::OnceLock::new();
        CACHE.get_or_init(Self::new).as_ref()
    }

    fn new() -> Option<Self> {
        let host = host()?;
        // SAFETY: plain CPU-only descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: Self::COUNT,
                ..Default::default()
            })
        }
        .ok()?;
        // SAFETY: live heap, plain queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
            )
        };
        let cache = NullCache { _heap: heap, start, step };
        null_view(cache.slot(Self::SLOT_VIEW_2D));
        null_buffer_view(cache.slot(Self::SLOT_BUF_SRV));
        let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
        // SAFETY: CPU-only slot of our heap; zero location makes a null CBV.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&cbv_desc), cache.slot(Self::SLOT_CBV));
        }
        let buf_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        };
        // SAFETY: CPU-only slots of our heap; null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&buf_uav),
                cache.slot(Self::SLOT_BUF_UAV),
            );
        }
        for (slot_idx, dim) in [
            (Self::SLOT_UAV_2D, None),
            (Self::SLOT_UAV_1D, Some(D3D12_UAV_DIMENSION_TEXTURE1D.0 as u32)),
            (Self::SLOT_UAV_1D_ARRAY, Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY.0 as u32)),
            (Self::SLOT_UAV_2D_ARRAY, Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32)),
            (Self::SLOT_UAV_3D, Some(D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32)),
        ] {
            let desc = null_uav_desc(dim);
            // SAFETY: CPU-only slot of our heap.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    cache.slot(slot_idx),
                );
            }
        }
        for dim in 2..=10u32 {
            let mut w = [0u32; 10];
            w[1] = dim;
            null_like(&w, cache.slot(Self::SLOT_SRV_DIM_BASE + (dim - 2) as usize));
        }
        Some(cache)
    }

    #[inline]
    fn slot(&self, idx: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(idx < Self::COUNT as usize);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + idx * self.step }
    }

    #[inline]
    fn uav_dim(&self, dim: Option<u32>) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let idx = match dim.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
            Some(D3D12_UAV_DIMENSION_TEXTURE1D) => Self::SLOT_UAV_1D,
            Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => Self::SLOT_UAV_1D_ARRAY,
            Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => Self::SLOT_UAV_2D_ARRAY,
            Some(D3D12_UAV_DIMENSION_TEXTURE3D) => Self::SLOT_UAV_3D,
            _ => Self::SLOT_UAV_2D,
        };
        self.slot(idx)
    }

    #[inline]
    fn srv_dim(&self, dim: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        if (2..=10).contains(&dim) {
            self.slot(Self::SLOT_SRV_DIM_BASE + (dim - 2) as usize)
        } else {
            self.slot(Self::SLOT_VIEW_2D)
        }
    }
}

/// Returns a pre-created CPU descriptor handle matching [`null_for`] for `view`.
fn null_for_handle(view: &View) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    let cache = NullCache::get()?;
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    Some(match view {
        View::Unordered(r, _, desc) => {
            if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) {
                cache.slot(NullCache::SLOT_BUF_UAV)
            } else {
                cache.uav_dim(desc.map(|d| d[1]))
            }
        }
        View::Placed(true, resource, desc) => {
            if resource[0] == 1 {
                cache.slot(NullCache::SLOT_BUF_UAV)
            } else {
                cache.uav_dim(Some(desc[1]))
            }
        }
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            cache.slot(NullCache::SLOT_BUF_SRV)
        }
        View::Placed(false, resource, _) if resource[0] == 1 => {
            cache.slot(NullCache::SLOT_BUF_SRV)
        }
        View::Shader(_, Some(desc)) => cache.srv_dim(desc[1]),
        View::Placed(false, _, desc) => cache.srv_dim(desc[1]),
        View::Constant(..) => cache.slot(NullCache::SLOT_CBV),
        _ => cache.slot(NullCache::SLOT_VIEW_2D),
    })
}

/// Writes a null raw buffer SRV into `at` via `CopyDescriptorsSimple` from
/// [`NullCache`] when available, falling back to [`null_buffer_view`].
#[inline]
fn write_null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if let (Some(host), Some(cache)) = (host(), NullCache::get()) {
        // SAFETY: source is immutable CPU-only slot in `NullCache`; `at` is a valid slot.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1,
                at,
                cache.slot(NullCache::SLOT_BUF_SRV),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        return;
    }
    null_buffer_view(at);
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    if let Some(src) = null_for_handle(view) {
        // SAFETY: source is immutable CPU-only slot in `NullCache`; `at` is a valid slot.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1,
                at,
                src,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        return;
    }
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rr(size: u64, offset: u64, len: u64) -> (Option<(u64, u32)>, Option<Cut>) {
        let (range, cut) = raw_range(size, offset, len);
        (range.map(|v| (v.first, v.elements)), cut)
    }

    fn range(size: u64, offset: u64, len: u64) -> Option<(u64, u32)> {
        rr(size, offset, len).0
    }

    /// The table of the first review, plus the counterexample it found: 100
    /// bytes of buffer, an offset of 112 — the clamp this replaced viewed bytes
    /// 96 to 99, which the request had asked nothing about.
    #[test]
    fn the_range_stays_inside_the_buffer() {
        assert_eq!(range(1024, 0, 256), Some((0, 64)));
        assert_eq!(range(1024, 768, 512), Some((192, 64)));
        assert_eq!(range(1024, 1024, 16), None, "a start at the end");
        assert_eq!(range(1024, 1040, 16), None, "a start past the end");
        assert_eq!(range(100, 112, 16), None, "no intersection: never the tail");
        assert_eq!(range(100, 96, 16), Some((24, 1)), "the last dword");
        assert_eq!(range(100, 96, 4), Some((24, 1)));
        assert_eq!(range(0, 0, 16), None, "an empty buffer");
        assert_eq!(range(3, 0, 16), None, "no whole dword");
        assert_eq!(range(1024, 0, 0), Some((0, 1)), "the floor of one element stands");
        assert_eq!(range(1024, 0, 1), Some((0, 1)), "as does a length under a dword");
        assert_eq!(range(1024, 3, 16), None, "not on 16 bytes");
        assert_eq!(range(1024, u64::MAX, 16), None, "no wrap, no clamp back");
        assert_eq!(range(1024, 0, u64::MAX), Some((0, 256)), "the length is cut");
    }

    /// Why a request was refused or cut, which is what the counters report.
    #[test]
    fn the_cause_is_the_one_the_counters_would_report() {
        assert_eq!(rr(100, 112, 16), (None, Some(Cut::Past)));
        assert_eq!(rr(1024, 3, 16), (None, Some(Cut::Unaligned)));
        assert_eq!(rr(1024, 0, 0), (Some((0, 1)), Some(Cut::Short)));
        assert_eq!(rr(1024, 768, 512), (Some((192, 64)), Some(Cut::Length)));
        // Nothing cut, nothing refused: no counter is touched at all.
        assert_eq!(rr(1024, 0, 256), (Some((0, 64)), None));
        assert_eq!(rr(1024, 0, 1020), (Some((0, 255)), None), "255 of 256 dwords");
    }

    /// `FirstElement` is 64-bit: a start past the 32-bit element index is kept
    /// as it is, not narrowed to `u32::MAX`.
    #[test]
    fn a_start_past_32_bits_is_kept() {
        let size = 1u64 << 40;
        let offset = (u64::from(u32::MAX) + 10) * 16;
        let range = range(size, offset, 64).expect("inside the buffer");
        assert_eq!(range.0, offset / 4);
        assert!(range.0 > u64::from(u32::MAX));
        assert_eq!(range.1, 16);
    }

    /// `NumElements` is 32-bit: the length alone is cut at `u32::MAX`.
    #[test]
    fn the_length_is_cut_at_32_bits() {
        let size = 1u64 << 40;
        assert_eq!(range(size, 0, u64::MAX), Some((0, u32::MAX)));
    }

    /// An aligned start far past a buffer is still refused: alignment is not a
    /// reason to accept a request, and the check is not reached by the
    /// unaligned case first.
    #[test]
    fn an_aligned_start_past_the_buffer_is_refused() {
        let size = 1u64 << 40;
        assert_eq!(rr(size, 1u64 << 60, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size - 16, 64), (Some((size / 4 - 4, 4)), Some(Cut::Length)));
    }

    /// Every accepted range holds the four things the patch promises, and no
    /// request that the input rules allow is turned away for no reason.
    #[test]
    fn accepted_ranges_hold_their_invariant() {
        let sizes = [0u64, 1, 3, 4, 100, 1024, 4096, 1 << 30];
        let offsets = [0u64, 4, 16, 48, 96, 112, 1024, 1040, 4096, u64::MAX];
        let lens = [0u64, 1, 3, 4, 16, 512, 1 << 20, u64::MAX];
        for size in sizes {
            for offset in offsets {
                for len in lens {
                    let (range, _) = raw_range(size, offset, len);
                    let aligned = offset.is_multiple_of(16);
                    let inside = offset / 4 < size / 4;
                    match range {
                        Some(range) => {
                            assert!(range.elements > 0, "{size} {offset} {len}");
                            assert_eq!(
                                range.first,
                                offset / 4,
                                "{size} {offset} {len}: the start moved"
                            );
                            assert_eq!(range.first % 4, 0, "a raw view starts on 16 bytes");
                            assert!(
                                range.first + u64::from(range.elements) <= size / 4,
                                "{size} {offset} {len}: {} + {} past the buffer",
                                range.first,
                                range.elements
                            );
                        }
                        None => assert!(
                            !(aligned && inside),
                            "{size} {offset} {len}: refused though the rules allow it"
                        ),
                    }
                }
            }
        }
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        // A copy of a texture of 9 levels from its level 3 on: 6 levels.
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            assert!(from_base(&mut desc, 3, 6));
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
        // All 9 levels: the copy's 6.
        assert_eq!(view(0, 9, 0.0), (0, 6, 0.0));
        // Never past the copy's levels, whatever the title's view says.
        assert_eq!(view(4, 9, 12.0), (1, 5, 5.0));
        assert_eq!(view(11, 1, 0.0), (5, 1, 0.0));
    }

    /// A view of one layer of an array is moved as a plain one (blur-on-1
    /// and blur-dred-1, 4 Dec: such a view of all 9 levels on a copy of 6
    /// was an invalid view, and the device was removed).
    #[test]
    fn array_views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels| {
            let mut desc = srv_desc(&[71, 5, 5768, 0, first, levels, 0, 1, 0, 0]);
            assert!(from_base(&mut desc, 3, 6));
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2DArray };
            (t.MostDetailedMip, t.MipLevels, t.FirstArraySlice, t.ArraySize)
        };
        assert_eq!(view(0, 9), (0, 6, 0, 1));
        assert_eq!(view(0, u32::MAX), (0, u32::MAX, 0, 1));
        assert_eq!(view(5, 2), (2, 2, 0, 1));
        // Other dimensions are not shown from such a copy.
        let mut cube = srv_desc(&[71, 9, 5768, 0, 0, 9, 0, 0, 0, 0]);
        assert!(!from_base(&mut cube, 3, 6));
    }

    /// 2D textures and arrays have a neutral stand-in, others a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |dimension| View::Shader(0, Some([98, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            assert!(neutral_for(&view(4), at).is_some());
            assert!(neutral_for(&view(5), at).is_some());
            assert!(neutral_for(&view(9), at).is_none());
            assert!(neutral_for(&view(8), at).is_none());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        assert_eq!(slot, beside, "copied as it was made");
        heap.null_raw_at(index);
        assert_ne!(bytes(heap.cpu(index)), slot, "another view since");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4));
        assert!(!off_elements(0, 0, true, 4));
        assert!(!off_elements(48, 0, true, 4));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0));
        assert!(!off_elements(32, 456, false, 0));
        assert!(off_elements(100, 456, false, 0));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12));
        assert!(!off_elements(48, 0, false, 12));
        assert!(!off_elements(12, 0, false, 4));
        assert!(off_elements(12, 0, false, 8));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8, 0]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        // The census made with the slots due is the census.
        for at in [0, 9, frame, u64::MAX] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// A slot uploaded whole that waits for a look again is counted apart:
    /// not as waiting for its memory, and not as the oldest due slot.
    #[test]
    fn slots_waiting_for_a_look_again_are_not_waiting_for_their_memory() {
        let q = TextureQueue::default();
        q.written(1, 1, 0, false);
        q.written(2, 5, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w1, w2) = (write(&q, 1), write(&q, 2));
        // Slot 1 uploaded whole at frame 10, looked at again from frame 14;
        // slot 2's memory not there at frame 10.
        q.recheck(1, w1, 14, (0x1_0000, 4096), 7, 0, 10);
        q.later(2, w2, 10, 4);
        let c = q.census(20);
        assert_eq!((c[2], c[5]), (1, 1));
        assert_eq!(c[4], 15, "the oldest is slot 2's write, not slot 1's");
        for at in [0, 12, 20] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(|_| true).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(|_| true).is_empty());
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(|_| true), [0, 63, 64, 130, 199]);
        assert_eq!(set.all(|slot| slot % 2 == 0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
        // Notes that change nothing (taken out of a queue that does not
        // hold the slot, made as the queue holds it) leave it as it is,
        // and its marks say what it holds.
        let marks = |heap: &HostHeap| (0..8).map(|i| heap.queued(i)).collect::<Vec<_>>();
        let held = |queued: &[u32]| (0..8).map(|i| queue_marks().then_some(queued.contains(&i))).collect::<Vec<_>>();
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(5, false, false, frame + 4 + TABLED_FRAMES);
        heap.queue_texture(2, true, true, frame + 4 + TABLED_FRAMES);
        heap.tabled_in(6, true, frame + 4 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), [2]);
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(2, false, false, frame + 5 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), []);
        assert_eq!(marks(&heap), held(&[]));
    }

    /// A slot written after its first table read of a frame waits for its
    /// grace frames; a later read in that frame takes it out only with
    /// `VICTORY_TABLED_REREAD=1` (`tabled_in_as`'s `reread`).
    #[test]
    fn a_slot_written_after_its_read_leaves_at_the_next_read_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        if !tabled_out() || !queue_marks() {
            return;
        }
        let frame = 200;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        heap.tabled_in_as(4, true, frame, true);
        heap.queue_texture(4, true, false, frame);
        assert_eq!(slots(frame + TABLED_GRACE - 1), []);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // Read again in that frame, as before: it stays.
        heap.tabled_in_as(4, true, frame, false);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // With the re-read: out, and counted.
        let before = TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed);
        heap.tabled_in_as(4, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
        assert!(TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed) > before);
        assert!(!heap.texture_slot_queued(4));
        // A slot not queued: nothing to take out.
        heap.tabled_in_as(5, true, frame, true);
        heap.tabled_in_as(5, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
    }

    /// The slots due come in their order with what the queue knew of each
    /// (a slot uploaded whole and waiting for a look again), as asked slot
    /// by slot.
    #[test]
    fn the_slots_due_come_with_what_is_known_of_them() {
        let q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(30 + i, 1, 0, false);
        }
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w31 = write(&q, 31);
        q.recheck(31, w31, 5, (0x2000, 4096), 9, 0, 2);
        let w32 = write(&q, 32);
        q.later(32, w32, 2, 4);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(100);
        assert_eq!(order, q.due(u64::MAX, 100));
        assert_eq!(known.len(), order.len());
        for (&(index, _), knew) in order.iter().zip(&known) {
            assert_eq!(*knew, q.checked(index));
        }
        assert_eq!(known.iter().filter(|k| k.is_some()).count(), 1);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(1);
        assert_eq!((order.len(), known.len()), (1, 1));
    }

    /// What the pass tells of several slots under one take of the lock ends
    /// as told slot by slot.
    #[test]
    fn slots_told_together_end_as_told_one_at_a_time() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return; // no host GPU
        };
        for heap in [&a, &b] {
            for i in 0..6 {
                heap.queue_texture(i, true, false, 10);
            }
        }
        let due = |heap: &HostHeap, at: u64| heap.texture_slots_due(at, 8).0;
        let handed = due(&a, u64::MAX);
        assert_eq!(handed, due(&b, u64::MAX));
        let w = |i: u32| handed.iter().find(|d| d.0 == i).unwrap().1;
        let what = [
            (0, Told::Done(None)),
            (1, Told::Done(Some((12, 4096)))),
            (2, Told::Recheck(14, (0x1000, 64), 7, 0, 10)),
            (3, Told::Later(10, 4)),
            (4, Told::Held(30)),
            // A write the queue does not hold any more: dropped.
            (5, Told::Done(None)),
        ];
        let mut told: Vec<_> = what.iter().map(|&(i, t)| (i, if i == 5 { 0 } else { w(i) }, 10, t)).collect();
        a.texture_slots_told(&mut told);
        assert!(told.is_empty());
        b.texture_slot_done(0, w(0), None);
        b.texture_slot_done(1, w(1), Some((12, 4096)));
        b.texture_slot_recheck(2, w(2), 14, (0x1000, 64), 7, 0, 10);
        b.texture_slot_later(3, w(3), 10, 4);
        b.texture_slot_held(4, w(4), 30);
        b.texture_slot_done(5, 0, None);
        for at in [10, 11, 12, 14, 30, u64::MAX] {
            assert_eq!(due(&a, at), due(&b, at), "due at {at}");
        }
        for i in 0..6 {
            assert_eq!(a.texture_slot_checked(i), b.texture_slot_checked(i));
            assert_eq!(a.texture_slot_mapped(i), b.texture_slot_mapped(i));
            assert_eq!(a.texture_slot_write(i).map(|w| w != 0), b.texture_slot_write(i).map(|w| w != 0));
        }
    }

    /// The queue's marks say which slots it holds, by the write of each
    /// entry: set by writes and memory made due, kept by looks, uploads in
    /// part and makes of a slot it holds, cleared when the slot leaves.
    #[test]
    fn the_texture_queue_marks_what_it_holds() {
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let q = TextureQueue::with_marks(marks.clone());
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        q.written(1, 1, 0, false);
        q.written(2, 1, 0, false);
        let w1 = write(&q, 1);
        assert_eq!(marks.get(1), Some(w1));
        // Made as it is held: the entry and its mark stay.
        q.written(1, 2, 0, true);
        assert_eq!(marks.get(1), Some(w1));
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(0));
        // Written again; a done of the old write changes nothing.
        q.written(1, 3, 0, false);
        let w1b = write(&q, 1);
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(w1b));
        // Made due by memory: the new write is marked.
        q.changed(1, 4, 5);
        assert_eq!(marks.get(1), Some(write(&q, 1)));
        assert_ne!(marks.get(1), Some(w1b));
        // Looks, uploads in part and looks again keep entry and mark.
        let w2 = write(&q, 2);
        q.later(2, w2, 4, 4);
        q.partly(2, w2, 6, 4096);
        q.recheck(2, w2, 8, (0x1000, 4096), 7, 0, 6);
        q.hold(2, w2, 9);
        assert_eq!(marks.get(2), Some(w2));
        q.remove(2);
        assert_eq!(marks.get(2), Some(0));
        assert!(q.take_out(1));
        assert!(!q.take_out(1));
        assert_eq!(marks.get(1), Some(0));
        // Past the marks: not known.
        assert_eq!(marks.get(32), None);
        // A queue made without marks works as one with them.
        let plain = TextureQueue::default();
        plain.written(40, 1, 0, false);
        assert!(plain.take_out(40));
    }

    #[test]
    fn sharded_texture_queue_tracks_writes_and_held_count_across_all_shards() {
        let q = TextureQueue::default();
        assert_eq!(q.writes(), 0);
        assert_eq!(q.room(1), 0);
        for slot in 0..64u32 {
            q.written(slot, 1, 0, false);
        }
        assert_eq!(q.writes(), 64);
        let due = q.due(1, 100);
        assert_eq!(due.len(), 64);
        // Hold one slot from every shard.
        for &(slot, write) in due.iter().filter(|&&(s, _)| s < 16) {
            q.hold(slot, write, 100);
        }
        assert_eq!(q.held_count.load(Ordering::Acquire), 16);
        // Removing a held slot decrements held_count immediately.
        assert!(q.take_out(0));
        assert_eq!(q.held_count.load(Ordering::Acquire), 15);
        // Restoring room releases the remaining 15 held slots and resets held_count to 0.
        assert_eq!(q.room(2), 15);
        assert_eq!(q.held_count.load(Ordering::Acquire), 0);
        assert_eq!(q.room(3), 0);
    }

    #[test]
    fn coalesce_copy_ranges_merges_contiguous_runs_only() {
        let dsts = [100, 132, 164, 300, 332, 400];
        let srcs = [1000, 1032, 1064, 2000, 2000, 1096];
        let mut out = [(0usize, 0usize, 0u32); 6];
        let count = coalesce_copy_ranges(&dsts, &srcs, 32, 32, &mut out);
        assert_eq!(
            &out[..count],
            &[
                (100, 1000, 3),
                (300, 2000, 1),
                (332, 2000, 1),
                (400, 1096, 1),
            ]
        );
    }

    /// The heap with its dynamic slots as one zone, as these tests of the
    /// search inside a zone expect (the zones: `long_tables_find_room_in_the_big_zone`).
    fn one_zone(mut heap: HostHeap) -> HostHeap {
        heap.pool = std::sync::Arc::new(DynamicPool::with_split(heap.dynamic, heap.dynamic));
        heap
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4).map(one_zone) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 4), HostHeap::new(false, 4)) else {
            return; // no host GPU
        };
        assert_ne!(a.id(), b.id());
        let first = a.dynamic(2).unwrap();
        let after_alloc = a.pool.free.load(std::sync::atomic::Ordering::Relaxed);
        a.release(b.id(), first, 2);
        assert_eq!(
            a.pool.free.load(std::sync::atomic::Ordering::Relaxed),
            after_alloc,
            "releasing with another heap's identity must not free slots"
        );
        a.release(a.id(), first, 2);
        assert_eq!(a.pool.free.load(std::sync::atomic::Ordering::Relaxed), after_alloc + 2);
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4).map(one_zone) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(heap.id(), left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(heap.id(), left, 2);
        heap.release(heap.id(), right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(heap.id(), first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(heap.id(), last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn dynamic_slots_populate_and_clear_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.strides else {
            panic!("view heap should allocate strides table");
        };
        let read_stride = |slot: u32| -> u32 {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.strides`.
            unsafe { *(data as *const u32).add(slot as usize) }
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let placed_typed = |uav: bool, dxgi_fmt: u32, elems: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            // [format, dim=1 (buffer), mapping/pad, ..., num_elements @6, stride @7, flags @8]
            let words = if uav {
                [dxgi_fmt, 1, 0, 0, elems, 0, 0, 0, 0, 0]
            } else {
                [dxgi_fmt, 1, 5768, 0, 0, 0, elems, 0, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(uav, resource, desc)
        };

        let s0 = heap.dynamic(4).unwrap();
        // R16G16B16A16_UINT (12): 8 bytes + VIEW_INTEGER
        let u16x4 = placed_typed(true, 12, 64);
        heap.make_at(s0, &u16x4);
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);

        // R16_SINT (59): 2 bytes + VIEW_INTEGER | VIEW_SIGNED
        let s16 = placed_typed(false, 59, 64);
        heap.make_at(s0 + 1, &s16);
        assert_eq!(read_stride(s0 + 1), 2 | VIEW_INTEGER | VIEW_SIGNED);

        // R16G16B16A16_FLOAT (10): 8 bytes, no integer bits
        let f16x4 = placed_typed(true, 10, 64);
        heap.make_at(s0 + 2, &f16x4);
        assert_eq!(read_stride(s0 + 2), 8);

        // Clearing / nulling / raw views overwrite stale bits cleanly.
        heap.make_null(s0);
        assert_eq!(read_stride(s0), 0);
        heap.null_raw_at(s0 + 1);
        assert_eq!(read_stride(s0 + 1), 0);
        heap.null_raw_uav_at(s0 + 2);
        assert_eq!(read_stride(s0 + 2), 0);

        // `make_listed` (both cold creation and cached copy hit) must populate strides.
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, u16x4);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        assert!(heap.make_listed(0x1234, rec, s0).is_some());
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);
        heap.make_null(s0 + 3);
        assert_eq!(read_stride(s0 + 3), 0);
        assert!(heap.make_listed(0x1234, rec, s0 + 3).is_some());
        assert_eq!(read_stride(s0 + 3), 8 | VIEW_INTEGER);
    }

    /// Reproduces Bug-Hunt 3 Bug 1: in `mirror_words_batch`, when slot `B`
    /// previously held a placed texture view at `addr1`, and a single batch
    /// writes slot `A < B` with a new placed view reusing `addr1` (different
    /// size) while overwriting slot `B` with a brand-new `View::Shader` whose
    /// host texture already exists (`later == false`), `A` must NOT self-evict
    /// `B`'s new descriptor or queue entry, while an external stale slot `E`
    /// still holding `old_b` MUST be evicted.
    #[test]
    fn mirror_words_batch_does_not_self_evict_same_batch_overwrite() {
        let Some(heap) = HostHeap::new(false, 16) else {
            return; // no host GPU
        };
        let backing = vec![0u64; 32 * 1024]; // 256 KiB committed backing
        let addr1 = (backing.as_ptr() as u64).next_multiple_of(65_536);
        let addr2 = addr1 + 65_536;

        let placed_tex = |addr: u64, width: u32, height: u32| -> View {
            // 2D R8G8B8A8_UNORM (28), linear layout (1), 1 mip, 1 slice.
            let resource: [u32; 14] = [3, 0, 0, 0, width, 0, height, 1 | (1 << 16), 28, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            // TEXTURE2D SRV: format=28, dim=4, mapping=5768, MostDetailedMip=0, MipLevels=1.
            desc[0] = 28;
            desc[1] = 4;
            desc[2] = 5768;
            desc[5] = 1;
            desc[10] = addr as u32;
            desc[11] = (addr >> 32) as u32;
            View::Placed(false, resource, desc)
        };
        let record_words = |slot_mem: &mut [u32; 8], view: View| -> (u64, [u32; 3]) {
            let handle = slot_mem.as_mut_ptr() as u64;
            crate::descriptor::record(handle, view);
            (handle, [slot_mem[0], slot_mem[1], slot_mem[2]])
        };

        // Brand-new `title_fills` texture with an existing `HostTexture` so
        // `View::Shader(tex_b, None)` commits immediately (`later == false`)
        // and enters `TextureQueue` inside `mirror_words_batch`.
        let res_b: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | (1 << 16), 28, 1, 0, 1, 0, 0];
        let tex_b = crate::resource::texture_at(addr2, &res_b).expect("texture_at for tex_b");
        assert!(
            crate::resource::host_copy(tex_b).is_some(),
            "host_copy must exist so View::Shader commits immediately"
        );

        let mut mem_a = [0u32; 8];
        let mut mem_b = [0u32; 8];
        let mut mem_e = [0u32; 8];

        // Pre-populate slot B=5 and external slot E=9 with old_b at addr1 (64x64),
        // registered in `self.placed` (for_draw=false) and made (for_draw=true).
        let (handle_b, words_old_b) = record_words(&mut mem_b, placed_tex(addr1, 64, 64));
        let (handle_e, words_old_e) = record_words(&mut mem_e, placed_tex(addr1, 64, 64));
        heap.mirror_words(5, handle_b, words_old_b, false);
        heap.mirror_words(5, handle_b, words_old_b, true);
        heap.mirror_words(9, handle_e, words_old_e, false);
        heap.mirror_words(9, handle_e, words_old_e, true);
        assert!(heap.made(5), "slot B initially made");
        assert!(heap.made(9), "external slot E initially made");

        // Same batch with A=2 < B=5: A reuses addr1 with a different size
        // (128x128), while B is overwritten with `View::Shader(tex_b, None)`.
        let (handle_a, words_new_a) = record_words(&mut mem_a, placed_tex(addr1, 128, 128));
        let (handle_b2, words_new_b) = record_words(&mut mem_b, View::Shader(tex_b as usize, None));
        let mut retired = Vec::new();
        heap.mirror_words_batch(
            &[(2, handle_a, words_new_a), (5, handle_b2, words_new_b)],
            10,
            &mut retired,
        );

        assert!(heap.texture_slot_queued(2), "slot A must be queued");
        assert!(
            heap.made(5),
            "slot B overwritten in the same batch must NOT be self-evicted to NULL"
        );
        assert!(
            heap.texture_slot_queued(5),
            "slot B must remain in TextureQueue after same-batch overwrite"
        );
        if stale_rule() != Rule::Never {
            assert!(!heap.made(9), "external stale slot E must be evicted to NULL");
            assert!(
                !heap.texture_slot_queued(9),
                "external stale slot E must be removed from TextureQueue"
            );
        }
        drop(backing);
    }

    /// A batch of the heaps' records that finds one of its slot locks held
    /// holds none of the others while it waits for it (`Made::lock_all`):
    /// the title's threads, which take one of them to write a view, go on.
    /// When the held one is let go, the batch holds all of them.
    #[test]
    fn made_lock_all_holds_nothing_while_it_waits() {
        if !made_backoff() {
            return; // VICTORY_MADE_BACKOFF=0: in order, as before
        }
        let made = Made::new(1024);
        let ids = [1usize, 2, 5, 7];
        let busy = made.lock_by_id(5);
        let (got_tx, got_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|s| {
            let (made, ids) = (&made, &ids);
            s.spawn(move || {
                let all = made.lock_all(ids);
                got_tx.send(all.len()).unwrap();
                go_rx.recv().unwrap();
                drop(all);
            });
            // While the batch waits for lock 5, its lower locks are free
            // (taken in order and waited for one by one, 1 and 2 were held).
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(got_rx.try_recv().is_err(), "the batch cannot have lock 5 yet");
            for id in [1usize, 2, 7] {
                let mut free = false;
                for _ in 0..200 {
                    if let Some(guard) = made.try_lock_by_id(id) {
                        drop(guard);
                        free = true;
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                assert!(free, "lock {id} held by a batch that waits for another");
            }
            drop(busy);
            assert_eq!(got_rx.recv().unwrap(), ids.len(), "the batch holds all its locks");
            for &id in ids {
                assert!(made.try_lock_by_id(id).is_none(), "lock {id} held by the batch");
            }
            go_tx.send(()).unwrap();
        });
        for id in ids {
            assert!(made.try_lock_by_id(id).is_some(), "lock {id} let go with the batch");
        }
    }

    /// `VICTORY_MIRROR_OWE=1`: a view the title's thread writes into a slot
    /// whose lock is held is not waited for. It is owed, and made from what
    /// the slot holds when it is made: by a settle, by that slot's next
    /// mirror, or by the title's next write under a free lock, before what
    /// they do; never from an earlier record over a later one.
    #[test]
    fn title_write_under_a_held_lock_is_owed_then_made_in_order() {
        let Some(mut heap) = HostHeap::new(true, 1024) else {
            return; // no host GPU
        };
        heap.owed = Owed::with(true);
        let sampler = |filter: u32| -> View {
            // Filter, address U/V/W wrap, bias, anisotropy, comparison
            // never, border colour, min/max level.
            View::Sampler([filter, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff])
        };
        let mut mem = [0u32; 8];
        let handle = mem.as_mut_ptr() as u64;
        let write = |view: View| -> u64 {
            crate::descriptor::record(handle, view);
            // SAFETY: the slot just written.
            let [_, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            u64::from(generation) << 32 | u64::from(i)
        };
        let index = 3u32;
        let id = Made::lock_id(index);

        // Held by a helper: the writes are owed, the title's thread goes on.
        let a = write(sampler(0));
        let held = heap.made.lock_by_id(id);
        heap.mirror_or_owe(index, handle);
        assert!(!heap.made(index), "a write under a held lock is not made at once");
        assert_eq!(heap.owed_count(), 1);
        let b = write(sampler(0x15));
        assert_ne!(a, b);
        heap.mirror_or_owe(index, handle);
        assert_eq!(heap.owed_count(), 2);
        drop(held);
        // Made once, from what the slot holds now (`b`), not `a` over it.
        heap.settle_owed();
        assert_eq!(heap.owed_count(), 0);
        assert_eq!(heap.made.get(index), Some(b));

        // The slot's next mirror makes what is owed to it before its own.
        let held = heap.made.lock_by_id(id);
        let c = write(sampler(0x55));
        heap.mirror_or_owe(index, handle);
        assert_eq!(heap.made.get(index), Some(b));
        drop(held);
        // (As a draw that reads the slot through a table would.)
        // SAFETY: the slot just written.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        assert!(heap.mirror_words(index, handle, words, true).is_some());
        assert_eq!(heap.owed_count(), 0);
        assert_eq!(heap.made.get(index), Some(c));

        // Another slot under the same lock waits for a settle or the next
        // write there; the title's next write under the free lock makes it.
        let other = index + Made::LOCKS as u32;
        let mut other_mem = [0u32; 8];
        let other_handle = other_mem.as_mut_ptr() as u64;
        crate::descriptor::record(other_handle, sampler(0x01));
        let held = heap.made.lock_by_id(id);
        heap.mirror_or_owe(other, other_handle);
        drop(held);
        let d = write(sampler(0x14));
        assert!(!heap.made(other));
        heap.mirror_or_owe(index, handle);
        assert_eq!(heap.owed_count(), 0);
        assert!(heap.made(other), "the owed slot under that lock is made by the next write there");
        assert_eq!(heap.made.get(index), Some(d));
    }

    /// Thread-local dynamic bump slabs amortize `DynamicPool::next` locks and
    /// return unused tail slots automatically when a worker thread exits.
    #[test]
    fn dynamic_slab_amortizes_and_flushes_on_thread_exit() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let total = heap.dynamic;
        let (a, b) = std::thread::scope(|s| {
            s.spawn(|| {
                let first = heap.dynamic(1).unwrap();
                let free_after_first = heap.pool.free.load(std::sync::atomic::Ordering::Relaxed);
                let second = heap.dynamic(3).unwrap();
                let free_after_second = heap.pool.free.load(std::sync::atomic::Ordering::Relaxed);
                // Second small allocation came straight out of the TLS slab (no pool decrement).
                assert_eq!(second, first + 1);
                assert_eq!(free_after_first, free_after_second);
                assert!(total - free_after_first >= 4);
                (first, second)
            })
            .join()
            .unwrap()
        });
        // After the worker thread exits, `DynamicSlab::drop` returned all unused slab slots.
        assert_eq!(
            heap.pool.free.load(std::sync::atomic::Ordering::Relaxed),
            total - 4
        );
        heap.release(heap.id(), a, 1);
        heap.release(heap.id(), b, 3);
        assert_eq!(
            heap.pool.free.load(std::sync::atomic::Ordering::Relaxed),
            total
        );
    }

    #[test]
    fn root_view_cache_hits_evicts_only_idle_completed_and_sweeps() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let buf = host.uav_buffer(4096).expect("uav buffer");

        // Permanent null raw SRV / UAV sentinel slots are allocated once and stay stable.
        let null_srv = heap.null_raw_slot(false).expect("null srv slot");
        let null_uav = heap.null_raw_slot(true).expect("null uav slot");
        assert_ne!(null_srv, null_uav);
        assert_eq!(heap.null_raw_slot(false), Some(null_srv));
        assert_eq!(heap.null_raw_slot(true), Some(null_uav));

        let k1 = RootViewKey { shadow_id: 1, offset: 0, len: 256, is_uav: false };
        let k2 = RootViewKey { shadow_id: 1, offset: 0, len: 256, is_uav: true };
        let k3 = RootViewKey { shadow_id: 2, offset: 16, len: 512, is_uav: false };

        // Cold insert + hit returns the identical slot.
        let s1 = heap.cached_root_view_with(k1, &buf, 100, (10, 10), 2).expect("s1");
        assert_eq!(heap.cached_root_view_with(k1, &buf, 100, (10, 10), 2), Some(s1));
        let s2 = heap.cached_root_view_with(k2, &buf, 100, (10, 10), 2).expect("s2");
        assert_ne!(s1, s2);

        // Cap overflow with active entries (< 16 frames idle) returns None without force-evicting.
        assert_eq!(heap.cached_root_view_with(k3, &buf, 115, (11, 11), 2), None);
        // Idle >= 16 frames, but submission NOT finished (`finished <= last_sub`): still None.
        assert_eq!(heap.cached_root_view_with(k3, &buf, 120, (11, 10), 2), None);

        // Touch k1 so k2 is strictly older, then evict k2 once >= 16 frames idle AND completed.
        assert_eq!(heap.cached_root_view_with(k1, &buf, 120, (12, 11), 2), Some(s1));
        let s3 = heap.cached_root_view_with(k3, &buf, 120, (12, 11), 2).expect("recycle s2");
        assert_eq!(s3, s2, "oldest idle completed slot should be recycled");
        assert_eq!(heap.cached_root_view_with(k1, &buf, 120, (12, 11), 2), Some(s1));

        // Sweep: < 64 frames idle -> 0 evicted.
        assert_eq!(heap.sweep_root_view_cache_at(183, 20), 0);
        // Sweep: >= 64 frames idle, but `finished <= last_sub` -> 0 evicted.
        assert_eq!(heap.sweep_root_view_cache_at(184, 12), 0);

        // Sweep: >= 64 frames idle AND `finished > last_sub` -> frees both slots to DynamicPool
        // and releases `kept[slot]` COM refs.
        let free_before = heap.pool.free.load(Ordering::Relaxed);
        assert!(heap.kept_in(s1).is_some());
        assert!(heap.kept_in(s3).is_some());
        assert_eq!(heap.sweep_root_view_cache_at(184, 13), 2);
        assert_eq!(heap.pool.free.load(Ordering::Relaxed), free_before + 2);
        assert!(heap.kept_in(s1).is_none());
        assert!(heap.kept_in(s3).is_none());
        assert_eq!(heap.sweep_root_view_cache_at(250, 99), 0);
    }

    #[test]
    fn constant_batch_into_handles_duplicate_slots_and_reuses_kept_ref() {
        use windows::core::Interface;
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let buf_a = host.uav_buffer(4096).expect("buf_a");
        let buf_b = host.uav_buffer(4096).expect("buf_b");
        // SAFETY: live buffers.
        let (gpu_a, gpu_b) = unsafe { (buf_a.GetGPUVirtualAddress(), buf_b.GetGPUVirtualAddress()) };
        let first = heap.dynamic(3).expect("3 dynamic slots");
        let mut retired = Vec::new();
        heap.constant_batch_into(
            &[
                (first, &buf_a, gpu_a, gpu_a, 256),
                (first + 1, &buf_a, gpu_a, gpu_a + 256, 512),
                (first + 2, &buf_a, gpu_a, gpu_a + 768, 256),
                // Overwrite `first` in the same batch: must flush in order so `buf_b` wins.
                (first, &buf_b, gpu_b, gpu_b, 256),
            ],
            &mut retired,
        );
        assert_eq!(heap.kept_in(first).map(|r| r.as_raw()), Some(buf_b.as_raw()));
        assert_eq!(heap.kept_in(first + 1).map(|r| r.as_raw()), Some(buf_a.as_raw()));
        assert_eq!(heap.kept_in(first + 2).map(|r| r.as_raw()), Some(buf_a.as_raw()));
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].as_raw(), buf_a.as_raw());

        // Rewriting the same buffers produces zero retirements (and zero COM AddRef/Release).
        retired.clear();
        heap.constant_batch_into(
            &[
                (first, &buf_b, gpu_b, gpu_b + 256, 256),
                (first + 1, &buf_a, gpu_a, gpu_a + 512, 256),
                (first + 2, &buf_a, gpu_a, gpu_a + 1024, 256),
            ],
            &mut retired,
        );
        assert!(retired.is_empty());
        heap.release(heap.id(), first, 3);
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

/// Monotonic invalidation epoch for cross-list [`ListViews`] descriptor caches.
/// Bumped whenever a descriptor entry is forgotten/freed, a tiled texture's
/// visible mip level changes, or a texture slot is evicted.
pub(crate) static VIEW_CACHE_GEN: AtomicU64 = AtomicU64::new(1);

/// Invalidates all cross-list [`ListViews`] caches on next use.
#[inline]
pub(crate) fn bump_view_cache_gen() {
    VIEW_CACHE_GEN.fetch_add(1, Ordering::Release);
}

/// Combined invalidation tuple covering explicit descriptor invalidations
/// (`VIEW_CACHE_GEN`), placed-texture mip-base upgrades (`resource::HELD[2]`),
/// and idle host texture evictions (`resource::KINDS[2]`).
#[inline]
fn view_cache_epoch() -> (u64, u64, u64) {
    (
        VIEW_CACHE_GEN.load(Ordering::Acquire),
        crate::resource::HELD[2].load(Ordering::Relaxed),
        crate::resource::KINDS[2].load(Ordering::Relaxed),
    )
}

struct ListView {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next
    /// (only when `has_raw == true`).
    at: u32,
    twin: bool,
    stride_word: u32,
    kept: Kept,
    listed: Listed,
    /// The `recording` that last populated `listed.ready` and `listed.tabled`.
    ready_recording: u64,
}

/// The descriptors a thread made in the current frame & invalidation epoch,
/// keyed by the `[u32; 3]` record they were made from, in a CPU-only heap.
///
/// Reused across command lists within the same frame (`frame`) and invalidation
/// epoch (`epoch`) so identical descriptors across ~114–204 command lists/frame
/// copy directly from CPU heap with zero COM `Create*View` calls, while
/// per-command-list `Listed.ready` / `Listed.tabled` reset cleanly via
/// `ListView.ready_recording` and kept `ID3D12Resource` COM references drop
/// immediately on frame rollover or invalidation.
pub(crate) struct ListViews {
    recording: u64,
    frame: u64,
    epoch: (u64, u64, u64),
    has_raw: bool,
    _heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

// SAFETY: D3D12 descriptor heaps and resources are free-threaded; a `ListViews`
// is exclusively owned by one translating worker thread or one idle `Recording`
// / pool entry at a time.
unsafe impl Send for ListViews {}

impl ListViews {
    const SLOTS: u32 = 8192;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews {
                recording: 0,
                frame: crate::frame::current(),
                epoch: view_cache_epoch(),
                has_raw: victory_shader::emit::raw_views() != 0,
                _heap: heap,
                step,
                start,
                made: Default::default(),
            })
        }
    }

    #[inline]
    fn slot_at(start: usize, step: usize, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step }
    }
}

/// Pooled [`ListViews`] instances recycled across `VICTORY_THIN=1` recordings
/// so each recording owns its view cache across worker chunk migrations and
/// reuses warm descriptors across command lists within the same frame/epoch.
static LIST_VIEWS_POOL: Mutex<Vec<ListViews>> = Mutex::new(Vec::new());

/// Takes a recycled [`ListViews`] from [`LIST_VIEWS_POOL`] or creates a new one.
/// Clears stale entries from any pooled cache belonging to a prior frame or
/// invalidated epoch so kept `ID3D12Resource` COM references never leak past
/// their frame.
pub(crate) fn take_list_views() -> Option<ListViews> {
    let frame = crate::frame::current();
    let epoch = view_cache_epoch();
    let mut pool = LIST_VIEWS_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut chosen = pool.pop();
    for v in pool.iter_mut() {
        if !v.made.is_empty() && (v.frame != frame || v.epoch != epoch) {
            v.made.clear();
            v.recording = 0;
        }
    }
    drop(pool);
    if let Some(ref mut v) = chosen {
        if v.frame != frame || v.epoch != epoch {
            v.made.clear();
        }
        v.recording = 0;
        return chosen;
    }
    ListViews::new()
}

/// Returns `views` to [`LIST_VIEWS_POOL`] for reuse. Retains warm cached
/// descriptors across command lists within the same frame and invalidation
/// epoch; clears stale entries immediately on frame rollover or invalidation.
pub(crate) fn give_list_views(mut views: ListViews) {
    let frame = crate::frame::current();
    let epoch = view_cache_epoch();
    if views.frame != frame || views.epoch != epoch {
        views.made.clear();
    }
    views.recording = 0;
    let mut pool = LIST_VIEWS_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for v in pool.iter_mut() {
        if !v.made.is_empty() && (v.frame != frame || v.epoch != epoch) {
            v.made.clear();
            v.recording = 0;
        }
    }
    if pool.len() < 64 {
        pool.push(views);
    }
}

/// Installs `views` into this thread's [`LIST_VIEWS`] slot for the duration of
/// `f`, restoring the previous slot and storing the (possibly updated) views
/// back into `views` on return or unwind.
pub(crate) fn with_list_views<R>(views: &mut Option<ListViews>, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        slot: &'a mut Option<ListViews>,
        prev: Option<ListViews>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            *self.slot = LIST_VIEWS.with(|cell| cell.replace(self.prev.take()));
        }
    }
    let prev = LIST_VIEWS.with(|cell| cell.replace(views.take()));
    let _guard = Guard { slot: views, prev };
    f()
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views
            .made
            .get(&words)
            .filter(|m| m.ready_recording == recording)
            .map(|m| m.view.clone())
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
            made.ready_recording = recording;
        }
    });
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

#[cfg(test)]
mod bake_flip_tests {
    use super::*;

    #[test]
    fn pending_list_flips_promote_once_and_clean_up() {
        let heap = 0xdead_beefusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id: id1,
                origin: (1, 1),
                flip: Flip { after: 0, heap, index: 7, handle: 0, key: 11, late: Some(1) },
            });
            pending.push(PendingListFlip {
                id: id2,
                origin: (2, 1),
                flip: Flip { after: 0, heap, index: 8, handle: 0, key: 12, late: Some(1) },
            });
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        let taken = take_pending_list_flip(id1).expect("id1 should be present");
        assert_eq!(taken.index, 7);
        assert!(take_pending_list_flip(id1).is_none(), "second take must be a no-op");
        remove_pending_list_flip(id2);
        assert!(take_pending_list_flip(id2).is_none(), "removed entry must be gone");
    }

    #[test]
    fn deferred_flip_closure_keeps_pending_entry_alive_until_called_or_dropped() {
        let heap = 0xcafe_babeusize;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            for (id, idx) in [(id1, 10), (id2, 11)] {
                pending.push(PendingListFlip {
                    id,
                    origin: (3, 1),
                    flip: Flip { after: 0, heap, index: idx, handle: 0, key: 20, late: Some(1) },
                });
            }
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        struct TestGuard(u64);
        impl TestGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for TestGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let make_cb = |id: u64| -> Box<dyn Fn() -> Option<u32> + Send + 'static> {
            let guard = TestGuard(id);
            Box::new(move || take_pending_list_flip(guard.id()).map(|f| f.index))
        };
        let cb1 = make_cb(id1);
        let cb2 = make_cb(id2);
        // Must still be present after make_cb returns (guard moved, not dropped).
        assert_eq!(cb1(), Some(10));
        assert_eq!(cb1(), None);
        drop(cb2);
        assert!(take_pending_list_flip(id2).is_none(), "dropping uncalled closure cleans up entry");
    }

    #[test]
    fn slots_tabled_range_and_span_all_tabled_empty_work() {
        let Some(heap) = HostHeap::new(false, 64) else {
            return; // no host GPU
        };
        let frame = crate::frame::current();
        assert!(!heap.span_all_tabled_empty(8, 16, frame), "untabled span must not skip");
        heap.slots_tabled_range(8, 16);
        for slot in 8..24 {
            assert!(heap.copied_tabled(slot, frame), "slot {slot} should be tabled");
        }
        assert!(!heap.copied_tabled(7, frame));
        assert!(!heap.copied_tabled(24, frame));
        if queue_marks() && heap.copied_waits() {
            assert!(heap.span_all_tabled_empty(8, 16, frame));
            // Queueing one slot in the span must prevent skipping.
            heap.queue_texture(12, true, false, frame);
            assert!(!heap.span_all_tabled_empty(8, 16, frame));
            heap.dequeue_textures(&[12]);
            assert!(heap.span_all_tabled_empty(8, 16, frame));
        }
    }

    #[test]
    fn list_views_preserves_cache_across_recordings_and_resets_ready_and_epoch() {
        let Some(heap) = HostHeap::new(false, 16) else {
            return; // no host GPU
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let r: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut d = [0u32; 16];
        d[..10].copy_from_slice(&[42, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        (d[10], d[11]) = (addr as u32, (addr >> 32) as u32);
        let view = View::Placed(false, r, d);
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, view);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        let s0 = heap.dynamic(2).unwrap();
        let mut views = take_list_views();
        with_list_views(&mut views, || {
            let l1 = heap.make_listed(101, rec, s0).expect("cold create");
            assert_eq!(l1.ready, (0, 0, false));
            let mut noted = l1;
            noted.ready = (7, 0x1000, true);
            noted.tabled = Some((5, true));
            note_listed(101, rec, noted);
            // Same recording sees recorded `ready` / `tabled`.
            let l1_again = heap.make_listed(101, rec, s0 + 1).expect("same recording hit");
            assert_eq!(l1_again.ready, (7, 0x1000, true));
            assert_eq!(l1_again.tabled, Some((5, true)));
            // Different recording in the SAME frame reuses cached descriptor slot
            // (`at == 0`) while resetting per-recording `ready` & `tabled`!
            let l2 = heap.make_listed(102, rec, s0).expect("cross-list hit");
            assert_eq!(l2.ready, (0, 0, false));
            assert_eq!(l2.tabled, None);
            assert!(listed_view(102, rec).is_some());
            // Bumping `VIEW_CACHE_GEN` invalidates cached entries cleanly.
            bump_view_cache_gen();
            let l3 = heap.make_listed(103, rec, s0).expect("post-invalidation rebuild");
            assert_eq!(l3.ready, (0, 0, false));
        });
        if let Some(v) = views {
            give_list_views(v);
        }
    }

    #[test]
    fn card_batch_tail_layout_preserves_title_slots_and_stays_disjoint() {
        // Capped NVIDIA 1,000,000-slot view heap (null = 999,999), oversized title request:
        // title capacity stays at 737,855, dynamic pool trims minimally to 245,760,
        // and the 16,384-slot CardBatch tail sits cleanly right before `null`.
        let (fitted, dyn_n, tail, plane) =
            compute_view_heap_layout(1_048_576, DYNAMIC, 999_999, CARD_BATCH_RESERVED_SLOTS, 0);
        assert_eq!(fitted, 999_999 - DYNAMIC);
        assert_eq!(dyn_n, DYNAMIC - CARD_BATCH_RESERVED_SLOTS);
        assert_eq!(tail, Some((999_999 - CARD_BATCH_RESERVED_SLOTS, CARD_BATCH_RESERVED_SLOTS)));
        assert_eq!(plane, None);
        assert_eq!(fitted + dyn_n, tail.unwrap().0);
        assert_eq!(tail.unwrap().0 + tail.unwrap().1, 999_999);

        // Capped NVIDIA heap where title count leaves headroom (720,000): ZERO dynamic trim!
        let (fitted2, dyn2, tail2, plane2) =
            compute_view_heap_layout(720_000, DYNAMIC, 999_999, CARD_BATCH_RESERVED_SLOTS, 0);
        assert_eq!(fitted2, 720_000);
        assert_eq!(dyn2, DYNAMIC);
        assert_eq!(tail2, Some((999_999 - CARD_BATCH_RESERVED_SLOTS, CARD_BATCH_RESERVED_SLOTS)));
        assert_eq!(plane2, None);
        assert!(fitted2 + dyn2 <= tail2.unwrap().0);

        // 2M-view medium tier (`raw = 1 << 20`, `null = 1_048_575`, total = 2,097,152):
        // 720k title slots + >=262k dynamic + 16k CardBatch tail + null stay strictly
        // inside `[0..1M)`, with raw twins disjoint in `[1M..2M)`.
        let null_med = RAW_TWINS_MEDIUM - 1;
        let dyn_med = dynamic_slots(720_000, null_med);
        let (fitted_m1, dyn_m1, tail_m1, _) =
            compute_view_heap_layout(720_000, dyn_med, null_med, CARD_BATCH_RESERVED_SLOTS, 0);
        assert_eq!(fitted_m1, 720_000);
        assert!(dyn_m1 >= DYNAMIC);
        assert_eq!(tail_m1, Some((null_med - CARD_BATCH_RESERVED_SLOTS, CARD_BATCH_RESERVED_SLOTS)));
        assert!(fitted_m1 + dyn_m1 <= tail_m1.unwrap().0);
        assert_eq!(tail_m1.unwrap().0 + tail_m1.unwrap().1, null_med);
        assert!(null_med < RAW_TWINS_MEDIUM);
        assert!(RAW_TWINS_MEDIUM + fitted_m1 + dyn_m1 < 2 * RAW_TWINS_MEDIUM);

        // 2M-view medium tier with oversized 1M title request: caps cleanly with
        // 786,431 title slots, 245,760 dynamic slots, and disjoint tail + raw twins.
        let dyn_med_over = dynamic_slots(1_048_576, null_med);
        let (fitted_m2, dyn_m2, tail_m2, _) =
            compute_view_heap_layout(1_048_576, dyn_med_over, null_med, CARD_BATCH_RESERVED_SLOTS, 0);
        assert_eq!(fitted_m2, null_med - DYNAMIC);
        assert_eq!(dyn_m2, DYNAMIC - CARD_BATCH_RESERVED_SLOTS);
        assert_eq!(tail_m2, Some((null_med - CARD_BATCH_RESERVED_SLOTS, CARD_BATCH_RESERVED_SLOTS)));
        assert_eq!(fitted_m2 + dyn_m2, tail_m2.unwrap().0);
        assert_eq!(tail_m2.unwrap().0 + tail_m2.unwrap().1, null_med);
        assert!(RAW_TWINS_MEDIUM + fitted_m2 + dyn_m2 < 2 * RAW_TWINS_MEDIUM);

        // Uncapped 4M-view tier (`raw = 1 << 21`, `null = 2_097_151`): title slots
        // intact, >768k dynamic slots, tail before null, raw twins in `[2M..4M)`.
        let null_big = UNCAPPED_VIEWS - 1;
        let dyn_big = dynamic_slots(1_048_576, null_big);
        let (fitted3, dyn3, tail3, _) =
            compute_view_heap_layout(1_048_576, dyn_big, null_big, CARD_BATCH_RESERVED_SLOTS, 0);
        assert_eq!(fitted3, 1_048_576);
        assert!(dyn3 >= DYNAMIC * 3);
        assert_eq!(tail3, Some((null_big - CARD_BATCH_RESERVED_SLOTS, CARD_BATCH_RESERVED_SLOTS)));
        assert!(fitted3 + dyn3 <= tail3.unwrap().0);
        assert!(RAW_TWINS + fitted3 + dyn3 < 2 * RAW_TWINS);

        // Real HostHeap (if D3D12/WARP device available): view heap reserves disjoint
        // CardBatch + PlanePass tails, sampler heap reserves neither.
        if let Some(view) = HostHeap::new(false, 16) {
            let (base, cap) = view.card_tail.expect("view heap must reserve CardBatch tail");
            assert_eq!(cap, CARD_BATCH_RESERVED_SLOTS);
            let (p_base, p_cap) = view.plane_tail.expect("view heap must reserve PlanePass tail");
            assert_eq!(p_cap, PLANE_PASS_RESERVED_SLOTS);
            assert!(view.count + view.dynamic <= p_base);
            assert!(p_base + p_cap <= base);
            assert!(base + cap <= victory_shader::emit::view_heap_limit());
            if view.raw != 0 {
                assert!(victory_shader::emit::view_heap_limit() < view.raw);
                assert_eq!(view.twins.len() as u32, view.count + view.dynamic);
                assert!(view.raw + view.count + view.dynamic < 2 * view.raw);
            }
        }
        if let Some(sampler) = HostHeap::new(true, 16) {
            assert!(sampler.card_tail.is_none());
            assert!(sampler.plane_tail.is_none());
        }
    }

    #[test]
    fn plane_pass_tail_layout_is_disjoint_and_preserves_small_heaps() {
        // 1M capped tier with oversized title request: title, dynamic, plane_tail,
        // card_tail, and null are strictly contiguous and non-overlapping.
        let (fitted, dyn_n, card, plane) = compute_view_heap_layout(
            1_048_576,
            DYNAMIC,
            999_999,
            CARD_BATCH_RESERVED_SLOTS,
            PLANE_PASS_RESERVED_SLOTS,
        );
        let (c_base, c_cap) = card.expect("card_tail");
        let (p_base, p_cap) = plane.expect("plane_tail");
        assert_eq!(fitted, 999_999 - DYNAMIC);
        assert_eq!(c_cap, CARD_BATCH_RESERVED_SLOTS);
        assert_eq!(p_cap, PLANE_PASS_RESERVED_SLOTS);
        assert_eq!(fitted + dyn_n, p_base);
        assert_eq!(p_base + p_cap, c_base);
        assert_eq!(c_base + c_cap, 999_999);
        assert!(dyn_n >= DYNAMIC / 2);

        // 2M medium tier (`null = RAW_TWINS_MEDIUM - 1`) and 4M uncapped tier (`null = UNCAPPED_VIEWS - 1`).
        for (title_req, null) in [
            (720_000, RAW_TWINS_MEDIUM - 1),
            (1_048_576, RAW_TWINS_MEDIUM - 1),
            (1_048_576, UNCAPPED_VIEWS - 1),
        ] {
            let wanted = dynamic_slots(title_req, null);
            let (f, d, c, p) = compute_view_heap_layout(
                title_req,
                wanted,
                null,
                CARD_BATCH_RESERVED_SLOTS,
                PLANE_PASS_RESERVED_SLOTS,
            );
            let (cb, cc) = c.expect("card_tail");
            let (pb, pc) = p.expect("plane_tail");
            assert_eq!(cc, CARD_BATCH_RESERVED_SLOTS);
            assert_eq!(pc, PLANE_PASS_RESERVED_SLOTS);
            assert!(f + d <= pb, "title + dynamic must not overlap plane_tail");
            assert_eq!(pb + pc, cb, "plane_tail sits immediately before card_tail");
            assert_eq!(cb + cc, null, "card_tail sits immediately before null");
            assert!(d >= DYNAMIC / 2);
        }

        // Small test heaps without sufficient headroom are left completely untouched.
        let (sf, sd, sc, sp) = compute_view_heap_layout(
            64,
            64,
            512,
            CARD_BATCH_RESERVED_SLOTS,
            PLANE_PASS_RESERVED_SLOTS,
        );
        assert_eq!((sf, sd, sc, sp), (64, 64, None, None));

        let (sf2, sd2, sc2, sp2) = compute_view_heap_layout(
            2000,
            1000,
            4096,
            CARD_BATCH_RESERVED_SLOTS,
            PLANE_PASS_RESERVED_SLOTS,
        );
        assert_eq!((sf2, sd2, sc2, sp2), (2000, 1000, None, None));
    }

    #[test]
    fn tiered_raw_twins_probe_selects_4m_2m_and_1m_tiers() {
        // Tier 1: driver accepts 4M views -> raw twins at 2M (`1 << 21`), 4M total.
        assert_eq!(
            select_view_heap_tier(true, |n| n <= 2 * RAW_TWINS),
            (RAW_TWINS, RAW_TWINS)
        );
        // Tier 2: driver caps heaps at 2M views (`2,097,152`) -> raw twins at 1M (`1 << 20`), 2M total.
        assert_eq!(
            select_view_heap_tier(true, |n| n <= 2 * RAW_TWINS_MEDIUM),
            (RAW_TWINS_MEDIUM, RAW_TWINS_MEDIUM)
        );
        // Tier 3: driver caps heaps at 1M views -> portable 1M heap, no raw twins.
        assert_eq!(
            select_view_heap_tier(true, |n| n <= PORTABLE_VIEWS),
            (PORTABLE_VIEWS, 0)
        );
        // `VICTORY_RAW_VIEWS=0`: keeps 2M primary heap when supported, else 1M, raw_offset = 0.
        assert_eq!(
            select_view_heap_tier(false, |n| n <= UNCAPPED_VIEWS),
            (UNCAPPED_VIEWS, 0)
        );
        assert_eq!(
            select_view_heap_tier(false, |n| n <= PORTABLE_VIEWS),
            (PORTABLE_VIEWS, 0)
        );
    }

    #[test]
    fn cbv_raw_twin_range_clamps_to_buffer_width_and_validates_alignment() {
        // Normal CBV inside buffer.
        assert_eq!(cbv_raw_twin_range(256, 512, 4096), Some((64, 128)));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 64, 128, 0, true, 4096));

        // `constant_bytes(160)` rounds up to 256 near end of a 4000-byte buffer:
        // raw SRV twin must clamp `NumElements` so `(first + count) * 4 <= width`.
        let rounded = constant_bytes(160);
        assert_eq!(rounded, 256);
        let (first, count) = cbv_raw_twin_range(3840, rounded, 4000).expect("clamped range");
        assert_eq!((first, count), (960, 40));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4000));

        // Non-dword tail width truncates down to whole dwords.
        assert_eq!(cbv_raw_twin_range(3840, 256, 4002), Some((960, 40)));

        // Zero-size, past-end, < 4 bytes remaining, and unaligned offsets return `None`
        // (signaling the caller to write a null raw buffer SRV into the twin slot).
        assert_eq!(cbv_raw_twin_range(0, 0, 4096), None);
        assert_eq!(cbv_raw_twin_range(4096, 256, 4096), None);
        assert_eq!(cbv_raw_twin_range(4096 - 16, 256, 4096 - 13), None);
        assert_eq!(cbv_raw_twin_range(8, 256, 4096), None);

        // Buffers >= 4 GiB must never suffer `u64 -> u32` truncation.
        assert_eq!(cbv_raw_twin_range(256, 65536, 1u64 << 33), Some((64, 16384)));

        // Live D3D12 verification (when device is available): `make_twinned_in`,
        // `constant_at_into`, and `constant_batch_into` with normal, near-end,
        // and zero-size CBVs leave the device alive and maintain `twins` flags.
        let (Some(host), Some(heap)) = (host(), HostHeap::new(false, 8)) else {
            return;
        };
        let (buf, _) = host.upload_buffer(4000).expect("upload buffer");
        // SAFETY: live upload buffer.
        let buf_gpu = unsafe { buf.GetGPUVirtualAddress() };
        let memory = vec![0u8; 2 << 16];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let s0 = heap.dynamic(3).expect("3 dynamic slots");
        let mut retired = Vec::new();
        // Title-style CBV via `make_at_into` -> `make_twinned_in` (valid + zero-size).
        heap.make_at_into(s0, &View::Constant(addr, 512), &mut retired);
        heap.make_at_into(s0 + 1, &View::Constant(addr, 0), &mut retired);
        // Near-end CBV where `constant_bytes(160) == 256` rounds up past `buffer.Width == 4000`.
        heap.constant_at_into(s0 + 2, &buf, buf_gpu + 3840, 160, &mut retired);
        heap.constant_batch_into(
            &[
                (s0, &buf, buf_gpu, buf_gpu + 3840, 160),
                (s0 + 1, &buf, buf_gpu, buf_gpu, 0),
            ],
            &mut retired,
        );
        if heap.raw != 0 {
            assert!(heap.twins[s0 as usize].load(Ordering::Relaxed));
            assert!(!heap.twins[(s0 + 1) as usize].load(Ordering::Relaxed));
            assert!(heap.twins[(s0 + 2) as usize].load(Ordering::Relaxed));
        }
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        heap.release(heap.id(), s0, 3);
    }
}
