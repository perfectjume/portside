//! What shaders wrote goes into title memory on a few threads
//! (`VICTORY_LAND`, on by default; `=0` merges piece by piece on the thread
//! that lands flights, as before).
//!
//! The relay's thread (`crate::host::relay`) was 58-60 ms of a 104 ms frame
//! landing (run record-1): some 1,500 pieces of 64 KiB, 98 MB, fetched from
//! copies in the card's memory, and each of them searched from both ends,
//! cleared room for, read from title memory, copied, merged and compared
//! again while it was put, one after the other; a lock and a protection
//! call to open the guard of each, and the kernel's fault on the first
//! write to each 4 KiB page of memory just made writable again.
//!
//! Here a piece is merged in one pass ([`crate::safecopy::merge`]): what
//! the card holds is compared with what it held 32 bytes at a time, title
//! memory is read only where they differ, just before the dwords that
//! change are stored. The pieces of a landing are cut into jobs for a few
//! threads kept for it ([`Pool`]).
//!
//! What stays in order: pieces in the same 64 KiB of title memory are in
//! one job, in the order they were given (two copies may hold the same
//! title memory); a landing's copies in the card's memory come before its
//! other copies; a landing is done, whole, before the title is told
//! anything and before the next one starts (`Host::relay_land`).
//!
//! With `VICTORY_LAND_BESIDE` (on by default) title memory that is a view of
//! the title's physical pages is written through a view of our own of the
//! same pages ([`crate::inplace::beside`]). The guards (`crate::watch`) are
//! read-only title views: they stay as they are, no protection changes, and
//! [`crate::watch::landed_beside`] notes the blocks written afterwards, so
//! that the next refresh takes them as before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// The unit pieces are cut in (of title memory), and the guards' blocks.
pub(crate) const BLOCK: usize = 64 << 10;
/// The unit title memory is there or not in.
const PAGE: usize = 4096;
/// About this many bytes to a job.
const JOB: usize = 256 << 10;

/// See the file.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LAND").is_none_or(|v| v != "0") && crate::safecopy::on() && crate::shadow::exact_back()
    })
}

/// How many threads land, the relay's own counted (`VICTORY_LAND_THREADS`).
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_LAND_THREADS").ok().and_then(|v| v.trim().parse().ok());
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 4).clamp(1, 8)).clamp(1, 16)
    })
}

/// Whether views of the title's pages are written through one of ours.
fn beside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

/// Whether pieces an earlier fetch holds as they are now are left out
/// ([`Had`]; on by default, `VICTORY_LAND_SKIP=0` to disable: counted either way).
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_SKIP").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line; microseconds first.
pub(crate) mod stat {
    /// Which pieces to fetch; their list recorded and sent.
    pub(crate) const GATHER: usize = 0;
    /// Looking for what shaders wrote to copies in the PC's memory, the part
    /// done while the fetch was on its way.
    pub(crate) const SCAN_BESIDE: usize = 1;
    /// The same, with nothing else to wait for.
    pub(crate) const SCAN: usize = 2;
    /// Merging what was fetched: until the last job is done, and the jobs'
    /// time on all threads.
    pub(crate) const CARD: usize = 3;
    pub(crate) const CARD_ALL: usize = 4;
    /// Merging what the scan found.
    pub(crate) const BACK: usize = 5;
    pub(crate) const BACK_ALL: usize = 6;
    /// In the jobs: waiting for the lock against the title's bytes going in.
    pub(crate) const LOCK: usize = 7;
    /// In the jobs: guards opened before a write, or noted after one.
    pub(crate) const NOTES: usize = 8;
    /// The flights' ranges done with; reading back, resets; what the title
    /// is told; the rest (the line's account).
    pub(crate) const DONE: usize = 9;
    pub(crate) const READ_BACKS: usize = 10;
    pub(crate) const TOLD: usize = 11;
    pub(crate) const REST: usize = 12;
    /// Counts: pieces merged, those with a new byte, their 4 KiB pages,
    /// those with a new byte, blocks of 32 bytes with a new byte, dwords put.
    pub(crate) const PIECES: usize = 13;
    pub(crate) const NEW_PIECES: usize = 14;
    pub(crate) const PAGES: usize = 15;
    pub(crate) const NEW_PAGES: usize = 16;
    pub(crate) const NEW_BLOCKS: usize = 17;
    pub(crate) const DWORDS: usize = 18;
    /// Pieces put through a view of ours, through the title's; pages where
    /// title memory was not there.
    pub(crate) const BESIDE: usize = 19;
    pub(crate) const DIRECT: usize = 20;
    pub(crate) const MISSING: usize = 21;
    /// Bytes asked for twice in a landing (fetched once); pieces and bytes
    /// an earlier fetch held already.
    pub(crate) const TWICE: usize = 22;
    pub(crate) const HAD: usize = 23;
    pub(crate) const HAD_BYTES: usize = 24;
    /// Jobs.
    pub(crate) const JOBS: usize = 25;
    pub(crate) const COUNT: usize = 26;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(crate) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(crate) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// For the frame-rate line: where landing went, per frame.
pub(crate) fn log(frames: f64) {
    let t: Vec<f64> = TAKEN.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if t[0] > 0.0 {
        tracing::info!(
            "blocks landed in beside the guards per frame: {:.0}, {:.0} of them held by the copy they were landed through, which takes \
             them no more (VICTORY_LAND_TAKEN={})",
            t[0],
            t[1],
            u8::from(taken()),
        );
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s[stat::PIECES] == 0.0 && s[stat::REST] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "landing per frame (VICTORY_LAND={}, {} threads): which pieces to fetch {:.2} ms, then the fetches (the relay's line); \
         looking through copies in the PC's memory {:.2} ms beside them and {:.2} ms more; merging what was fetched {:.2} ms \
         ({:.2} ms on all threads, {:.0} jobs), merging the others {:.2} ms ({:.2} on all threads); of the threads' time \
         {:.2} ms waiting for the title's bytes going in, {:.2} ms opening or noting guards; then ranges done with {:.2} ms, \
         read-backs and lists {:.2}, the title told {:.2}, the rest {:.2}",
        u8::from(on()),
        threads(),
        ms(stat::GATHER),
        ms(stat::SCAN_BESIDE),
        ms(stat::SCAN),
        ms(stat::CARD),
        ms(stat::CARD_ALL),
        s[stat::JOBS],
        ms(stat::BACK),
        ms(stat::BACK_ALL),
        ms(stat::LOCK),
        ms(stat::NOTES),
        ms(stat::DONE),
        ms(stat::READ_BACKS),
        ms(stat::TOLD),
        ms(stat::REST),
    );
    tracing::info!(
        "landed per frame: {:.0} pieces, {:.0} with a new byte; of their {:.0} pages of 4 KiB {:.0} with a new byte ({:.1} MB), \
         {:.1} MB in blocks of 32 bytes with one, {:.2} MB put as dwords; {:.0} pieces through a view of ours \
         (VICTORY_LAND_BESIDE={}), {:.0} through the title's; {:.0} pages not there; asked for twice in a landing {:.1} MB; \
         held already by an earlier fetch {:.0} pieces {:.1} MB (VICTORY_LAND_SKIP={})",
        s[stat::PIECES],
        s[stat::NEW_PIECES],
        s[stat::PAGES],
        s[stat::NEW_PAGES],
        mb(s[stat::NEW_PAGES] * PAGE as f64),
        mb(s[stat::NEW_BLOCKS] * 32.0),
        mb(s[stat::DWORDS] * 4.0),
        s[stat::BESIDE],
        u8::from(beside_on()),
        s[stat::DIRECT],
        s[stat::MISSING],
        mb(s[stat::TWICE]),
        s[stat::HAD],
        mb(s[stat::HAD_BYTES]),
        u8::from(skip_on()),
    );
}

/// Brief adaptive spin budget before parking on a `Condvar`, so back-to-back
/// landing/sync batches wake helpers (and release the barrier) in nanoseconds
/// instead of ~40 us OS condvar wakeup jitter.
const POOL_SPIN_ITERS: u32 = 300;

/// Threads kept for landing, and the work they are at.
struct Pool {
    state: Mutex<State>,
    /// Next item index claimed lock-free by the caller and helpers.
    next: std::sync::atomic::AtomicUsize,
    /// Lock-free mirror of `state.round`, published with `Release` under
    /// `state` so helpers can spin briefly without holding the mutex.
    round: AtomicU64,
    /// Lock-free mirror of `state.running`, updated with `Release` under
    /// `state` so `each` can spin briefly before parking on `idle`.
    active: std::sync::atomic::AtomicUsize,
    more: Condvar,
    idle: Condvar,
    /// One batch at a time.
    turn: Mutex<()>,
    threads: usize,
}

struct State {
    /// What to do with each number below `count`.
    work: Option<Work>,
    /// Monotonic batch generation so helpers enter each batch at most once.
    round: u64,
    count: usize,
    /// Helpers inside a call.
    running: usize,
    panicked: bool,
}

#[derive(Clone, Copy)]
struct Work(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure may be called from any thread (`Sync`), and
// `Pool::each` keeps it alive until no helper is inside a call.
unsafe impl Send for Work {}

/// CPU-set preference for a worker thread in [`Pool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolAffinity {
    Fast,
    All,
    Slow,
}

/// Selects the core-class preference for helper index `helper_index` (`1..threads`)
/// of pool `name`.
///
/// - `victory-views`: slow E-cores so background view passes do not crowd
///   `title-main`, `victory-submit`, or `victory-wide` on P-cores.
/// - `victory-under`: first 5 helpers (`1..6`) on fast P-cores (synchronous
///   on the submit critical path), spilling extras onto all cores.
/// - `victory-records`: first 3 helpers (`1..=3`) on fast P-cores alongside
///   `victory-heap-sync` so descriptor creation avoids E-core straggler tails
///   in `max_make_ns` without crowding title threads, spilling helpers `4+`
///   onto all cores.
/// - `victory-land` and others: all cores so Windows uses idle P-cores when
///   available without trapping workers on E-cores.
fn pool_affinity(name: &str, helper_index: usize) -> PoolAffinity {
    match name {
        "victory-views" => PoolAffinity::Slow,
        "victory-under" if helper_index < 6 => PoolAffinity::Fast,
        "victory-records" if helper_index <= 3 => PoolAffinity::Fast,
        _ => PoolAffinity::All,
    }
}

impl Pool {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn new(name: &'static str, threads: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State { work: None, round: 0, count: 0, running: 0, panicked: false }),
            next: std::sync::atomic::AtomicUsize::new(0),
            round: AtomicU64::new(0),
            active: std::sync::atomic::AtomicUsize::new(0),
            more: Condvar::new(),
            idle: Condvar::new(),
            turn: Mutex::new(()),
            threads,
        }));
        for i in 1..threads {
            // (A helper that is not there is only missed.)
            let _ = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                match pool_affinity(name, i) {
                    PoolAffinity::Slow => crate::cores::keep_on_slow_cores(name),
                    PoolAffinity::Fast => crate::cores::keep_helper_on_fast_cores(name),
                    PoolAffinity::All => crate::cores::keep_on_all_cores(name),
                }
                pool.help()
            });
        }
        pool
    }

    fn help(&self) {
        // (The thread that calls `each` waits for this one's share.)
        let mut priority = crate::cores::Priority::new();
        let mut seen = 0u64;
        let mut warmed = false;
        let mut state = self.state();
        loop {
            if state.work.is_none() || state.round == seen {
                if warmed {
                    drop(state);
                    for _ in 0..POOL_SPIN_ITERS {
                        if self.round.load(Ordering::Acquire) != seen {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    state = self.state();
                }
                while state.work.is_none() || state.round == seen {
                    state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
            let work = state.work.expect("checked above");
            let count = state.count;
            seen = state.round;
            warmed = true;
            let mut i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                continue;
            }
            state.running += 1;
            self.active.store(state.running, Ordering::Release);
            drop(state);
            let working = crate::timeline::span("a landing's job");
            // SAFETY: counted in `running`, so `each` has not returned.
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loop {
                    // SAFETY: `i < count` and `each` waits for `running == 0`.
                    unsafe { (*work.0)(i) };
                    i = self.next.fetch_add(1, Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                }
            }));
            if ran.is_err() {
                self.next.fetch_max(count, Ordering::Relaxed);
            }
            working.end();
            priority.keep();
            state = self.state();
            state.running -= 1;
            self.active.store(state.running, Ordering::Release);
            state.panicked |= ran.is_err();
            if state.running == 0 {
                self.idle.notify_all();
            }
        }
    }

    /// Calls `f` with every number below `count`, on the pool's threads and
    /// this one, and returns when every call has.
    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _spread = crate::timeline::span("landing: spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the lifetime is left out only until this call returns, and
        // it does not before no helper is inside `f` and none can enter.
        let work = Work(unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f) });
        self.next.store(0, Ordering::Relaxed);
        let mut state = self.state();
        let next_round = state.round.wrapping_add(1);
        state.round = next_round;
        (state.work, state.count, state.panicked) = (Some(work), count, false);
        self.round.store(next_round, Ordering::Release);
        drop(state);
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        if ran.is_err() {
            self.next.fetch_max(count, Ordering::Relaxed);
        }
        let mut state = self.state();
        // (After a panic here: nothing more is begun.)
        state.work = None;
        if state.running > 0 {
            drop(state);
            for _ in 0..POOL_SPIN_ITERS {
                if self.active.load(Ordering::Acquire) == 0 {
                    break;
                }
                std::hint::spin_loop();
            }
            state = self.state();
        }
        while state.running > 0 {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of landing panicked");
    }
}

/// [`Pool::each`] on the threads kept for landing.
pub(crate) fn each(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new("victory-land", threads())).each(count, f);
}

/// [`Pool::each`] on threads kept for the title's bytes under flights' writes
/// (`VICTORY_UNDER_THREADS`, 6 with this one).
pub(crate) fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("VICTORY_UNDER_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6usize);
        Pool::new("victory-under", threads.clamp(1, 16))
    })
    .each(count, f);
}

/// Calls `f` with every number below `count`, on this thread and on threads
/// kept for making descriptors (`VICTORY_VIEW_THREADS`, 4 with this one, 6 for records; 1:
/// on this one alone). Those for `records`, the heaps' records copied as
/// bytes, are others than those for the views picked by index: submissions
/// wait for the first, lists for the second, and each kept the other waiting.
pub(crate) fn each_view(records: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOLS: [OnceLock<&'static Pool>; 2] = [const { OnceLock::new() }; 2];
    POOLS[usize::from(records)]
        .get_or_init(|| {
            let threads = std::env::var("VICTORY_VIEW_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if records { 6usize } else { 4 });
            Pool::new(if records { "victory-records" } else { "victory-views" }, threads.clamp(1, 16))
        })
        .each(count, f);
}

/// A piece to land: the copy's number, the title address, its bytes.
pub(crate) type Piece = (u64, usize, usize);

/// `pieces` in the order they are landed: by the 64 KiB block of title
/// memory they lie in, those in one block in the order given (each is
/// within one block). Where one copy alone has pieces in a block, those
/// that overlap or touch are one piece: a landing's flights declare parts
/// of the same memory, and what overlapped came down and was merged twice.
/// Each with the number of the piece given that it begins with.
pub(crate) fn ordered(pieces: &[Piece]) -> Vec<(usize, usize, usize)> {
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| pieces[i].1 / BLOCK);
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(order.len());
    let mut sorted: Vec<usize> = Vec::new();
    for group in order.chunk_by(|&a, &b| pieces[a].1 / BLOCK == pieces[b].1 / BLOCK) {
        let alone = group.len() > 1 && group.iter().all(|&i| pieces[i].0 == pieces[group[0]].0);
        if !alone {
            out.extend(group.iter().map(|&i| (i, pieces[i].1, pieces[i].2)));
            continue;
        }
        sorted.clear();
        sorted.extend_from_slice(group);
        sorted.sort_unstable_by_key(|&i| pieces[i].1);
        let begun = out.len();
        for &i in &sorted {
            let (_, at, len) = pieces[i];
            match out[begun..].last_mut() {
                Some(last) if at <= last.1 + last.2 => {
                    let end = (last.1 + last.2).max(at + len);
                    count(stat::TWICE, (last.2 + len - (end - last.1)) as u64);
                    last.2 = end - last.1;
                }
                _ => out.push((i, at, len)),
            }
        }
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs: runs of
/// about [`JOB`] bytes that end where a block ends.
pub(crate) fn jobs(pieces: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &(at, len)) in pieces.iter().enumerate() {
        let new_block = i == 0 || pieces[i - 1].0 / BLOCK != at / BLOCK;
        if bytes >= JOB && new_block {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += len;
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// What earlier fetches brought, for as long as a flight they ran behind
/// has not landed: per fetch, the value the host's fence had been given
/// behind the last flight sent before it, and by copy (its number) and
/// piece the offsets it brought.
///
/// A fetch on the drawing queue runs behind everything sent before it, so
/// it brings what those flights' shaders wrote too, and the merge of it put
/// that into title memory. Their own landings flag the same pieces and
/// fetched them again, to find every byte merged. A piece that a fetch held
/// whole, behind the flight that flags it, has nothing more of that flight.
/// (Bytes left out of that merge, the title's that went up behind the
/// fetch, went up behind that flight too, and stand over what it wrote.)
#[derive(Default)]
pub(crate) struct Had(Vec<(u64, std::collections::HashMap<(u64, usize), (usize, usize)>)>);

impl Had {
    /// Flights from the one behind which `fence` is signalled on are landed
    /// next: what is of no use to them is dropped.
    pub(crate) fn landing(&mut self, fence: u64) {
        self.0.retain(|had| had.0 >= fence);
    }

    /// A fetch that ran behind every flight up to `fence` brought (copy,
    /// title address, bytes) `pieces`. They are merged before the next ask.
    pub(crate) fn fetched(&mut self, fence: u64, pieces: impl Iterator<Item = Piece>) {
        let mut all = std::collections::HashMap::new();
        for (copy, at, len) in pieces {
            // (Two parts of a block that do not touch: the longer one.)
            let had = all.entry((copy, at / BLOCK)).or_insert((at, at + len));
            if len > had.1 - had.0 {
                *had = (at, at + len);
            }
        }
        self.0.push((fence, all));
    }

    /// Whether a fetch behind the flight of `fence` brought all of the
    /// piece.
    pub(crate) fn holds(&self, fence: u64, (copy, at, len): Piece) -> bool {
        self.0.iter().any(|(behind, all)| {
            *behind >= fence && all.get(&(copy, at / BLOCK)).is_some_and(|had| had.0 <= at && at + len <= had.1)
        })
    }
}

/// Whether a piece is put through a view of ours while the runtime changes
/// a mapping too (`VICTORY_LAND_ANYTIME=0`: through the title's address, as
/// before).
///
/// While the world streams a change is under way nearly all the time (pages
/// are mapped in groups, eight threads side by side: 28 of 1,620 pieces a
/// frame went through a view of ours in run textures-4, 630 in run n03). Put
/// through the title's address a piece opens the guards of its blocks, 5,000
/// changes of protection a frame, which wait for the address-space lock the
/// mapping wants as well, and every refresh guards them again: the frame went
/// from 105 to 140 ms. The record names a run of a section only while it is
/// mapped there (it is taken out before a view goes and put in when one is
/// there), so the change is one of other memory, or one the title makes of
/// memory its shaders are writing at that moment, which it may not (its
/// fences are signalled after the landing).
fn anytime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// Cached `beside` view translation valid while [`Notes::reading`] holds the
/// `title_memory_reading` lock (preventing any mapping changes).
#[derive(Clone, Copy)]
struct BesideCache {
    /// Contiguous title-memory address range `[start, end)` mapped as one run
    /// of a section.
    start: usize,
    end: usize,
    /// `beside_address = title.wrapping_add(delta)`.
    delta: usize,
    /// True once two consecutive 64 KiB blocks share the same `delta`, so the
    /// next miss probes a full [`JOB`] window (256 KiB) in one lookup.
    contiguous: bool,
}

/// What a job wrote beside the guards, to be noted ([`Notes::flush`]).
#[derive(Default)]
pub(crate) struct Notes {
    /// Pages of 4 KiB, by number.
    pages: Vec<usize>,
    /// Per piece, from the first such page to the last: address, bytes.
    spans: Vec<(usize, usize)>,
    /// Per piece put beside the guards, all of it: its 64 KiB block and the
    /// copy it was landed through (which the job holds until the flush).
    landed: Vec<(usize, *const crate::shadow::Shadow)>,
    /// Hoisted `title_memory_reading_now` guard held across contiguous beside
    /// pieces of one job; released on `flush`, on drop, or before any direct
    /// (non-beside) fallback.
    reading: Option<crate::watch::Reading>,
    /// Last `(block/stretch, beside_base)` translation while `reading` is held.
    beside_cache: Option<BesideCache>,
}

/// Whether a copy a landing went through is noted as up to date with it
/// (`VICTORY_LAND_TAKEN=0`: it is not, and the next refresh copies the 64
/// KiB again and sends them up to the card, as before).
///
/// What a landing puts into title memory the copy holds already: the card
/// wrote it there, and a copy in the card's memory was given it on the CPU's
/// side by the same merge. But the block counted as written, for that copy
/// as for every other one, so the next refresh copied the whole block, sent
/// it up and had the card hash it again: some 900 blocks a frame landed
/// beside the guards, of the 103 MB a frame that went up (run record-1).
///
/// Why it may be left out ([`crate::shadow::Shadow::landed`]): the copy held
/// title memory's bytes of the block before the landing, if it had taken it
/// after the block's last noted write and no write was to be noted (the
/// block's bit, `crate::watch::block_published`), and the landing put the
/// same bytes into both. Only where one copy alone landed in the block.
fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: blocks landed in beside the guards, and
/// those of them the copy was noted as up to date with.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Notes {
    /// Drops any hoisted mapping read guard and invalidates the cached
    /// beside-view translation.
    pub(crate) fn release_reading(&mut self) {
        self.beside_cache = None;
        self.reading = None;
    }

    /// Resolves `crate::inplace::beside(title, end)` using the hoisted
    /// `title_memory_reading_now` guard and cached `(block, beside_base)`
    /// translation across contiguous pieces of the same job.
    fn beside(&mut self, title: usize, end: usize) -> Option<usize> {
        if self.reading.is_none() {
            self.beside_cache = None;
            self.reading = crate::watch::title_memory_reading_now();
        }
        if self.reading.is_none() {
            // A mapping change is under way: do not cache across pieces.
            return if anytime() { crate::inplace::beside(title, end) } else { None };
        }
        let piece_end = title.saturating_add(end);
        if let Some(cache) = self.beside_cache
            && cache.start <= title
            && piece_end <= cache.end
        {
            return Some(title.wrapping_add(cache.delta));
        }
        let block_start = title & !(BLOCK - 1);
        let block_end = block_start.saturating_add(BLOCK);
        if piece_end <= block_end {
            // If prior adjacent blocks were contiguous in the same section,
            // probe a full `JOB` (256 KiB) span in one `VIEWS.read()` lookup.
            if self.beside_cache.is_some_and(|prev| prev.contiguous && prev.end == block_start)
                && let Some(job_end) = block_start.checked_add(JOB)
                && let Some(base) = crate::inplace::beside(block_start, JOB)
            {
                let delta = base.wrapping_sub(block_start);
                self.beside_cache = Some(BesideCache {
                    start: block_start,
                    end: job_end,
                    delta,
                    contiguous: true,
                });
                return Some(title.wrapping_add(delta));
            }
            if let Some(base) = crate::inplace::beside(block_start, BLOCK) {
                let delta = base.wrapping_sub(block_start);
                let contiguous = self
                    .beside_cache
                    .is_some_and(|prev| prev.end == block_start && prev.delta == delta);
                self.beside_cache = Some(BesideCache {
                    start: block_start,
                    end: block_end,
                    delta,
                    contiguous,
                });
                return Some(title.wrapping_add(delta));
            }
            // If a synthetic sub-64 KiB view covers only `[title, piece_end)`,
            // check the exact piece without caching the whole block.
            if title != block_start || end != BLOCK {
                return crate::inplace::beside(title, end);
            }
            return None;
        }
        crate::inplace::beside(title, end)
    }

    /// At the end of a job: what it wrote beside the guards is noted.
    #[allow(dead_code)]
    pub(crate) fn flush(&mut self) {
        self.release_reading();
        if self.pages.is_empty() {
            return;
        }
        let mut pending = PendingNotes::default();
        self.drain_into(&mut pending);
        // SAFETY: caller upholds `Notes::flush`'s contract that all shadow pointers stay alive.
        unsafe { pending.flush() };
    }

    /// True if nothing was written beside the guards during this job.
    pub(crate) fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Releases any hoisted mapping read lock on the owning thread and moves
    /// accumulated write records into `pending` so multiple worker jobs can be
    /// flushed in a single `JOURNAL.write()` call after `land::each` returns.
    pub(crate) fn drain_into(&mut self, pending: &mut PendingNotes) {
        self.release_reading();
        if self.pages.is_empty() {
            self.spans.clear();
            self.landed.clear();
            return;
        }
        pending.pages.extend_from_slice(&self.pages);
        pending.spans.extend_from_slice(&self.spans);
        pending.landed.extend(self.landed.iter().map(|&(block, ptr)| (block, ptr as usize)));
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
    }
}

/// Thread-transferable batch of beside-the-guards write notes collected across
/// `land::each` jobs and flushed once while the caller's shadow `Arc`s remain live.
#[derive(Default)]
pub(crate) struct PendingNotes {
    pages: Vec<usize>,
    spans: Vec<(usize, usize)>,
    landed: Vec<(usize, usize)>,
}

impl PendingNotes {
    /// Notes all accumulated beside-the-guards writes under a single journal flush.
    ///
    /// # Safety
    /// Every `Shadow` recorded via [`Notes::drain_into`] must remain alive for the
    /// duration of this call.
    pub(crate) unsafe fn flush(&mut self) {
        if self.pages.is_empty() {
            return;
        }
        let noting = std::time::Instant::now();
        let (now, blocks) = crate::watch::landed_beside(&self.pages, &self.spans);
        TAKEN[0].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        if taken() && !blocks.is_empty() && !self.landed.is_empty() {
            self.landed.sort_unstable_by_key(|l| l.0);
            for (block, before) in blocks {
                let start = self.landed.partition_point(|l| l.0 < block);
                let mut through = self.landed[start..].iter().take_while(|l| l.0 == block).map(|l| l.1);
                let Some(copy) = through.next() else {
                    continue;
                };
                if copy != 0 && through.all(|other| other == copy) {
                    // SAFETY: caller guarantees every recorded `Shadow` stays alive until flush finishes.
                    let copy = unsafe { &*(copy as *const crate::shadow::Shadow) };
                    TAKEN[1].fetch_add(u64::from(copy.landed(block, before, now)), Ordering::Relaxed);
                }
            }
        }
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
        spent(stat::NOTES, noting);
    }
}

/// Lands one piece: `parts` (offsets from and to) of the bytes at `now`,
/// which the card wrote, go into title memory from `title` on and into
/// `held` ([`crate::safecopy::merge`] says how, and what `take` is). The
/// piece lies in one 64 KiB block of title memory. Returns the bytes put.
///
/// # Safety
/// `now` and `held` are ours from 0 to the last part's end, and nothing but
/// the card writes `now` there, nothing but this call `held`.
pub(crate) unsafe fn piece(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    // SAFETY: the caller's.
    unsafe { piece_at(title, now, held, parts, take, notes, beside_on(), copy) }
}

/// [`piece`], and whether a view of ours is looked for.
///
/// # Safety
/// [`piece`]'s.
#[allow(clippy::too_many_arguments)]
unsafe fn piece_at(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    beside: bool,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    let Some(end) = parts.last().map(|p| p.1) else {
        return 0;
    };
    // From here until the job flushes (or falls back to direct writes) the
    // runtime changes no mapping: our view's address stays where the title
    // sees `title`, and contiguous pieces reuse the hoisted lock and cached
    // `(block, beside_base)` translation. Not waited for: if a change is under
    // way, what the record of the views says now does ([`anytime`]), or the
    // title's own address.
    let beside = if beside {
        notes.beside(title, end)
    } else {
        notes.release_reading();
        None
    };
    count(stat::PIECES, 1);
    count(if beside.is_some() { stat::BESIDE } else { stat::DIRECT }, 1);
    // When writing directly through title addresses without a `beside` view:
    // - If any overlapping block is guarded (`any_guarded`), pre-scan with
    //   `safecopy::differ` so unchanged pieces leave read-only guards intact
    //   and changed pieces open the guard once via `watch::landing`.
    // - If no overlapping block is guarded (the ~86% `VirtualAlloc` direct
    //   path), skip the redundant `differ` pass and run single-pass
    //   `safecopy::merge` directly, noting only the actually-modified 4 KiB
    //   pages and span via `watch::landed_unguarded` afterwards.
    let mut differing = [false; BLOCK / PAGE + 1];
    let base = title / PAGE;
    let pre_opened = beside.is_none() && crate::watch::any_guarded(title, title.saturating_add(end));
    if beside.is_none() {
        notes.release_reading();
        if pre_opened {
            for_pages(title, parts, |from, n| {
                // SAFETY: the caller's.
                if unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
                    differing[(title + from) / PAGE - base] = true;
                }
            });
            let Some(first) = differing.iter().position(|&d| d) else {
                for_pages(title, parts, |_, _| count(stat::PAGES, 1));
                return 0;
            };
            let last = differing.iter().rposition(|&d| d).unwrap_or(first);
            let (from, to) = (((base + first) * PAGE).max(title), ((base + last + 1) * PAGE).min(title.saturating_add(end)));
            let opening = std::time::Instant::now();
            crate::watch::landing(from, to - from);
            spent(stat::NOTES, opening);
        }
    }
    let into = beside.unwrap_or(title);
    let since = crate::watch::changes();
    let (mut pages, mut new_pages, mut blocks, mut dwords, mut missing) = (0, 0u64, 0, 0, 0);
    let mut span: Option<(usize, usize)> = None;
    let mut direct_pages = [0usize; BLOCK / PAGE + 1];
    let mut direct_pages_len = 0usize;
    let mut direct_span: Option<(usize, usize)> = None;
    for_pages(title, parts, |from, n| {
        pages += 1;
        if pre_opened && !differing[(title + from) / PAGE - base] {
            return;
        }
        // `VICTORY_LANDED_NOT_UP=1` / `VICTORY_AIR_KEEP=2`: what this puts into title memory is
        // noted for other copies of it, before it is put there (`crate::shadow::landed_noted`).
        if crate::shadow::landed_noted() {
            // SAFETY: the caller's: `now` and `held` are ours over the part, and the merge
            // below has not written `held` there yet.
            let (was, put) = unsafe {
                (std::slice::from_raw_parts(held.add(from).cast_const(), n), std::slice::from_raw_parts(now.add(from), n))
            };
            crate::shadow::note_landed_dwords(title + from, was, put, copy as usize);
        }
        // SAFETY: the caller's; title memory, by an address that shows it
        // (`beside`) or the title's own.
        let merge = |take| unsafe { crate::safecopy::merge(into.wrapping_add(from) as *mut u8, now.add(from), held.add(from), n, take) };
        let mut done = merge(take && beside.is_some());
        if !done.there && beside.is_none() {
            // Away only while the runtime changes a mapping beside it: the
            // rest of it when that is done. What is still not there then is
            // taken as the caller says.
            let mut put = done.dwords;
            let again = crate::watch::again_after_change(since, || {
                done = merge(false);
                put += done.dwords;
                done.there
            });
            if !again && take {
                done = merge(true);
                put += done.dwords;
            }
            done.dwords = put;
            // (What was new to the first try was new.)
            done.new = done.new.max(1);
        }
        blocks += done.new;
        dwords += done.dwords;
        missing += u64::from(!done.there);
        if done.new > 0 {
            new_pages += 1;
            if beside.is_some() {
                let page = (title + from) / PAGE;
                // (Two parts in one page.)
                if notes.pages.last() != Some(&page) {
                    notes.pages.push(page);
                }
                let s = span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            } else if !pre_opened {
                let page = (title + from) / PAGE;
                if (direct_pages_len == 0 || direct_pages[direct_pages_len - 1] != page)
                    && direct_pages_len < direct_pages.len()
                {
                    direct_pages[direct_pages_len] = page;
                    direct_pages_len += 1;
                }
                let s = direct_span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            }
        }
    });
    if let Some((from, to)) = direct_span {
        let noting = std::time::Instant::now();
        crate::watch::landed_unguarded(&direct_pages[..direct_pages_len], from, to - from);
        spent(stat::NOTES, noting);
    }
    if let Some((from, to)) = span {
        notes.spans.push((from, to - from));
        // Not through a copy that is not to be noted, if that is asked: the
        // block then has two.
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.landed.push((title / BLOCK, through));
    }
    count(stat::NEW_PIECES, u64::from(new_pages > 0));
    count(stat::PAGES, pages);
    count(stat::NEW_PAGES, new_pages);
    count(stat::NEW_BLOCKS, blocks);
    count(stat::DWORDS, dwords);
    count(stat::MISSING, missing);
    crate::shadow::PUT[0].fetch_add(u64::from(dwords > 0), Ordering::Relaxed);
    crate::shadow::PUT[2].fetch_add(dwords * 4, Ordering::Relaxed);
    dwords * 4
}

/// `parts` of a piece that begins at `title`, cut where 4 KiB pages of title
/// memory end: offset and bytes.
fn for_pages(title: usize, parts: &[(usize, usize)], mut f: impl FnMut(usize, usize)) {
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (PAGE - (title + at) % PAGE).min(to - at);
            f(at, n);
            at += n;
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod fast_path_tests {
    use super::*;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn pool_affinity_pins_first_three_records_helpers_to_fast_cores() {
        for i in 1..=8 {
            assert_eq!(pool_affinity("victory-views", i), PoolAffinity::Slow);
            assert_eq!(pool_affinity("victory-land", i), PoolAffinity::All);
            assert_eq!(
                pool_affinity("victory-under", i),
                if i < 6 { PoolAffinity::Fast } else { PoolAffinity::All }
            );
            assert_eq!(
                pool_affinity("victory-records", i),
                if i <= 3 { PoolAffinity::Fast } else { PoolAffinity::All }
            );
        }
    }

    #[test]
    fn unguarded_direct_piece_merges_single_pass_and_guarded_preserves_guard() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert!(crate::safecopy::on());

        // 1. Non-section write-watched `VirtualAlloc` (DIRECT unguarded path).
        // SAFETY: fresh write-watched block, freed before returning.
        let ww = unsafe {
            VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(ww, 0);
        assert!(!crate::watch::any_guarded(ww, ww + BLOCK));

        let mut held = vec![0x11u8; BLOCK];
        let mut now = held.clone();
        // Seed title memory with distinct bytes so untouched title writes survive merge.
        // SAFETY: committed block of ours.
        unsafe { std::ptr::write_bytes(ww as *mut u8, 0x22, BLOCK) };
        let (baseline, _) = crate::watch::writes(ww, ww + BLOCK, false).expect("watched");

        // Unchanged `now == held`: single-pass merge touches nothing and returns 0.
        let mut notes = Notes::default();
        // SAFETY: valid `BLOCK`-byte buffers.
        let put = unsafe { piece(ww, now.as_ptr(), held.as_mut_ptr(), &[(0, BLOCK)], true, &mut notes, std::ptr::null()) };
        assert_eq!(put, 0);
        let (_, written_unchanged) = crate::watch::writes(ww, ww + BLOCK, false).expect("watched");
        assert!(
            written_unchanged.iter().all(|&(_, at)| at <= baseline),
            "unchanged single-pass direct merge must not dirty write-watched title memory"
        );

        // Mutate bytes on 4 KiB page 0 and page 3 (with page 1 & 2 unchanged, and an excluded gap).
        now[16..24].copy_from_slice(&[0xAA; 8]);
        now[3 * PAGE + 64..3 * PAGE + 72].copy_from_slice(&[0xBB; 8]);
        now[5 * PAGE..5 * PAGE + 8].copy_from_slice(&[0xCC; 8]); // excluded from `parts`
        let parts = [(0, 4 * PAGE)];
        // SAFETY: valid `BLOCK`-byte buffers.
        let put = unsafe { piece(ww, now.as_ptr(), held.as_mut_ptr(), &parts, true, &mut notes, std::ptr::null()) };
        assert_eq!(put, 16);
        // SAFETY: committed block of ours.
        let title_bytes = unsafe { std::slice::from_raw_parts(ww as *const u8, BLOCK) };
        assert_eq!(&title_bytes[16..24], &[0xAA; 8]);
        assert_eq!(&title_bytes[3 * PAGE + 64..3 * PAGE + 72], &[0xBB; 8]);
        assert_eq!(&title_bytes[0..16], &[0x22; 16], "untouched title bytes preserved");
        assert_eq!(&title_bytes[5 * PAGE..5 * PAGE + 8], &[0x22; 8], "bytes outside parts untouched");
        assert_eq!(&held[16..24], &[0xAA; 8]);
        assert_eq!(&held[3 * PAGE + 64..3 * PAGE + 72], &[0xBB; 8]);
        assert_eq!(&held[5 * PAGE..5 * PAGE + 8], &[0x11; 8]);
        // Only the actually-modified 4 KiB pages are recorded in `LANDED`, and hardware write-watch saw the write.
        assert!(crate::watch::landed_lately(ww, PAGE, 1));
        assert!(crate::watch::landed_lately(ww + 3 * PAGE, PAGE, 1));
        let (_, written_after) = crate::watch::writes(ww, ww + BLOCK, false).expect("watched");
        assert!(written_after.iter().any(|&(p, at)| p == ww / BLOCK && at > baseline));

        crate::watch::title_memory_freed(ww, BLOCK);
        // SAFETY: our write-watched allocation.
        unsafe { VirtualFree(ww as *mut _, 0, MEM_RELEASE) };

        // 2. Guarded view with `beside = false`: unchanged piece keeps guard intact; changed piece opens and merges.
        // SAFETY: fresh 1-block pagefile view, unmapped before returning.
        let (section, view) = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK);
            assert!(!view.Value.is_null());
            (section, view)
        };
        let at = view.Value as usize;
        assert!(crate::watch::writes(at, at + BLOCK, true).is_some());
        assert!(crate::watch::any_guarded(at, at + BLOCK));

        let mut v_held = vec![0x33u8; BLOCK];
        let mut v_now = v_held.clone();
        // SAFETY: valid `BLOCK`-byte buffers; `beside = false` forces direct guarded path.
        let put0 = unsafe { piece_at(at, v_now.as_ptr(), v_held.as_mut_ptr(), &[(0, BLOCK)], true, &mut notes, false, std::ptr::null()) };
        assert_eq!(put0, 0);
        assert!(crate::watch::any_guarded(at, at + BLOCK), "unchanged piece must keep guard intact");

        v_now[40..48].copy_from_slice(&[0xDD; 8]);
        // SAFETY: valid `BLOCK`-byte buffers.
        let put1 = unsafe { piece_at(at, v_now.as_ptr(), v_held.as_mut_ptr(), &[(0, BLOCK)], true, &mut notes, false, std::ptr::null()) };
        assert_eq!(put1, 8);
        assert!(!crate::watch::any_guarded(at, at + BLOCK), "changed direct piece opens guard");
        // SAFETY: our mapped view.
        assert_eq!(unsafe { std::slice::from_raw_parts((at + 40) as *const u8, 8) }, &[0xDD; 8]);

        crate::watch::title_memory_unmapping(at, BLOCK);
        // SAFETY: our view and section handle.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ });
            CloseHandle(section);
        }
    }
}
