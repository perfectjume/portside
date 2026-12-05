//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

thread_local! {
    /// Set while this thread runs the pass over textures picked by index
    /// (`crate::draw::State::heap_textures`): its waits for the locks below
    /// are counted apart from other threads' ([`LOCK_WAITS`]).
    pub(crate) static IN_TEXTURE_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Nanoseconds threads waited for a lock another thread held, since the
/// last 5-second line: the queue of textures picked by index's
/// (`host::TextureQueue`) by the texture pass's thread and by the others
/// (the threads that note slot writes in it), then the table of views'
/// ([`VIEWS`]) likewise. Only waits are counted: a lock taken at once costs
/// nothing here (`try_lock` first).
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A wait for lock `which` (0: the texture queue's, 1: the views table's)
/// that began at `started` is over: counted in [`LOCK_WAITS`].
pub(crate) fn waited(which: usize, started: std::time::Instant) -> u64 {
    let other = usize::from(!IN_TEXTURE_PASS.get());
    let ns = started.elapsed().as_nanos() as u64;
    LOCK_WAITS[2 * which + other].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    ns
}

/// The places that take the lock of the queue of textures picked by index
/// (`host::TextureQueue`), counted apart in [`QUEUE_LOCK`].
pub(crate) mod queue_site {
    /// The pass asks what is known of a slot, or tells what came of it.
    pub(crate) const TELL: usize = 0;
    /// The pass takes the slots due and the queue's counts.
    pub(crate) const DUE: usize = 1;
    /// Slots made due by memory mapped, unmapped or written, by room on
    /// the card again, by levels waiting for it.
    pub(crate) const MADE_DUE: usize = 2;
    /// A slot's record made, copied in or made by a draw or the pass: the
    /// slot queued, kept, or taken out.
    pub(crate) const WRITE: usize = 3;
    /// A draw read the slot through a table: taken out.
    pub(crate) const TABLE: usize = 4;
    /// Slots made stale by a newer view of other memory: taken out.
    pub(crate) const STALE: usize = 5;
    /// Anything else (counts for the lines, the bakes' news).
    pub(crate) const OTHER: usize = 6;
    pub(crate) const COUNT: usize = 7;
}

/// Since the last 5-second line, by [`queue_site`]: the times the texture
/// queue's lock was taken; the nanoseconds threads waited for it; the
/// nanoseconds it was held by the places that hold it for many slots at a
/// time (the slots due, slots made due, stale views); and the times it was
/// not taken because what was asked would have changed nothing
/// (`host::QueueMarks`).
pub(crate) static QUEUE_LOCK: [[std::sync::atomic::AtomicU64; queue_site::COUNT]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; queue_site::COUNT] }; 4];

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    mirror_in_heap(heap, handle);
}

#[cfg(windows)]
fn mirror_in_heap(heap: &Heap, handle: u64) {
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Fast path: once `Heap::host()` has initialized the `OnceLock` (after
    // draining `pending`), skip locking `heap.pending` completely.
    // (The title's own write: with `host::mirror_owe`, not waited for when a
    // helper holds the slot's lock.)
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            host.mirror_or_owe(index, handle);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror_or_owe(index, handle);
            }
        }
    }
}

/// The title's writes of views left to the holders of their slots' locks
/// (`PORTSIDE_MIRROR_OWE=1`, [`host::mirror_owe`]) are made, in every heap:
/// where our threads begin work for what the title sent after them (a chunk
/// of a list's translation, a round of the heaps' records, a submission's
/// preparing). One load when none is owed.
#[cfg(windows)]
pub(crate) fn settle_owed() {
    if !host::owed_any() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live while the lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            host.settle_owed();
        }
    }
}

/// Whether [`sync_heaps`] is done (`PORTSIDE_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`PORTSIDE_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("PORTSIDE_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`PORTSIDE_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("PORTSIDE_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: `(asked, begun, done)` with `done <= begun <= asked`.
/// Any caller arriving while `asked > begun` shares the queued unbegun round
/// instead of scheduling redundant back-to-back rounds.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64, u64)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0, 0)), std::sync::Condvar::new());

/// Lock-free mirror of `SYNC_ROUNDS.0.2` (the highest completed sync round),
/// published with `Release` immediately before waking `SYNC_ROUNDS.1` so
/// [`SyncedHeaps::drop`] returns without locking when the round is already done.
#[cfg(windows)]
static DONE_ROUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Maximum spin iterations (~15-30 us) in [`SyncedHeaps::drop`] before
/// taking `SYNC_ROUNDS.0.lock()` and sleeping on `SYNC_ROUNDS.1`.
#[cfg(windows)]
const SYNC_DROP_SPIN_ITERS: u32 = 200;

/// Sub-page granularity (4 KiB = 128 × 32-byte view slots) used to skip
/// `TABLED`-and-empty regions inside a dirty 64 KiB heap page.
#[cfg(windows)]
const SYNC_SUBPAGE_SLOTS: u32 = 128;

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("portside-heap-sync".into()).spawn(|| {
            // Run on fast P-cores: the submitting thread synchronously waits for
            // `portside-heap-sync` rounds during `preparing` (`SyncedHeaps::drop`).
            crate::cores::keep_on_fast_cores("portside-heap-sync");
            let mut priority = crate::cores::Priority::new();
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A coalesced round up to `target` is over, however it ends.
            struct Over(u64);
            impl Drop for Over {
                fn drop(&mut self) {
                    let mut r = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                    let done = r.2.max(self.0);
                    r.2 = done;
                    DONE_ROUND.store(done, std::sync::atomic::Ordering::Release);
                    drop(r);
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            let mut last_cleaned_frame = 0u64;
            loop {
                let mut r = rounds();
                let mut asked = r.0 > r.2;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 > r.2;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 > r.2;
                    if over.timed_out() {
                        break;
                    }
                }
                let target = if asked {
                    let t = r.0;
                    r.1 = t;
                    t
                } else {
                    0
                };
                drop(r);
                priority.keep();
                {
                    let _over = asked.then(|| {
                        last = std::time::Instant::now();
                        Over(target)
                    });
                    let _round = crate::timeline::span(if asked {
                        "the heaps' records, for a submission"
                    } else {
                        "the heaps' records, early"
                    });
                    let _ = std::panic::catch_unwind(sync_heaps_pages);
                }
                // Reclaim 4-frame-old deferred copies asynchronously after `Over`
                // has published `DONE_ROUND` and woken `portside-submit`, and only
                // once per frame advancement instead of on every submission round.
                let frame = crate::frame::current();
                if frame > last_cleaned_frame {
                    last_cleaned_frame = frame;
                    let _clean = crate::timeline::span("the heaps' records, deferred");
                    let _ = std::panic::catch_unwind(|| sync_copied_before(frame));
                }
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    let (mine, notify) = if rounds.0 > rounds.1 {
        (rounds.0, false)
    } else {
        rounds.0 += 1;
        (rounds.0, true)
    };
    drop(rounds);
    if notify {
        SYNC_ROUNDS.1.notify_all();
    }
    SyncedHeaps(Some(mine))
}

/// [`begin_sync_heaps`] for a submission that needs round `mark` (one that
/// began after what it reads was written, `crate::heap_marks`): asked for if
/// it has not been. 0: as [`begin_sync_heaps`]. Ported from
/// Belobug/Portside-Belobug-AMD 673be0e and a609a2f.
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.2 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    use crate::heap_marks::{EARLY_ROUNDS, LATE_ROUNDS, STATS};
    if asked {
        SYNC_ROUNDS.1.notify_all();
        STATS[LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        STATS[EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// The number of a round of the heaps' records that begins after this call,
/// asked for if none is waiting to begin (at the title's submit: the round
/// runs while the submission waits in the line). 0 if the records are not
/// synced by a thread of their own (or it has not started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.2 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::heap_marks::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::heap_marks::STATS[crate::heap_marks::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// The number of the first round that begins after this call, not asked for
/// ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.2 == 0 && rounds.0 == 0 {
        return 0;
    }
    if rounds.0 > rounds.1 { rounds.0 } else { rounds.0 + 1 }
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

/// Waits until `done` reaches at least `mine`, taking a lock-free `Acquire`
/// fast-path first, then spinning briefly before blocking on `rounds`.
/// Returns elapsed microseconds spent waiting (`0` on immediate fast-path hit).
#[cfg(windows)]
fn wait_sync_round(
    mine: u64,
    done: &std::sync::atomic::AtomicU64,
    rounds: &(std::sync::Mutex<(u64, u64, u64)>, std::sync::Condvar),
) -> u64 {
    use std::sync::atomic::Ordering::Acquire;
    if done.load(Acquire) >= mine {
        return 0;
    }
    let began = std::time::Instant::now();
    for _ in 0..SYNC_DROP_SPIN_ITERS {
        std::hint::spin_loop();
        if done.load(Acquire) >= mine {
            return began.elapsed().as_micros() as u64;
        }
    }
    let mut guard = rounds.0.lock().unwrap_or_else(|e| e.into_inner());
    while guard.2 < mine {
        guard = rounds.1.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
    drop(guard);
    began.elapsed().as_micros() as u64
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let waited = wait_sync_round(mine, &DONE_ROUND, &SYNC_ROUNDS);
        if waited > 0 {
            SYNCED[6].fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Partitions `[first, first + span_count)` into contiguous non-skipped runs
/// at `subpage_slots` granularity (4 KiB = 128 × 32-byte view slots),
/// coalescing adjacent active sub-pages so non-tabled pages stay a single
/// read/compare pass. Returns the total count of skipped slots.
#[cfg(windows)]
fn collect_active_subpage_runs(
    first: u32,
    span_count: u32,
    subpage_slots: u32,
    out: &mut Vec<(u32, u32)>,
    mut is_empty: impl FnMut(u32, u32) -> bool,
) -> u64 {
    out.clear();
    if span_count == 0 {
        return 0;
    }
    let chunk = subpage_slots.max(1);
    let mut skipped = 0u64;
    let mut off = 0u32;
    while off < span_count {
        let len = (span_count - off).min(chunk);
        let sub_first = first + off;
        if is_empty(sub_first, len) {
            skipped += u64::from(len);
        } else if let Some(last) = out.last_mut()
            && last.0 + last.1 == sub_first
        {
            last.1 += len;
        } else {
            out.push((sub_first, len));
        }
        off += len;
    }
    skipped
}

/// Mirrors records copied directly into placed shader-visible heaps (dirty
/// write-watch pages plus any deferred records whose grace window expired).
/// Calls to `Create*View` are already mirrored by [`mirror`]; raw CPU copies
/// leave only write-watch pages to reveal which slots changed.
///
/// Upstream Portside 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `PORTSIDE_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_pages();
    sync_copied_before(crate::frame::current());
}

/// Mirrors or cleans deferred raw-copied slots from several frames ago
/// (`HostHeap::copied_before`) that no draw read through a table in the
/// interim. On the background `portside-heap-sync` thread this runs
/// asynchronously after `Over` has already woken `portside-submit`, and only
/// once per frame advancement.
#[cfg(windows)]
fn sync_copied_before(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut mirrored, mut tabled, mut of_nothing_total, mut before_mirrored_total) =
        (0u64, 0u64, 0u64, 0u64);
    let mut touched = false;
    let (_, records_a_job) = sync_jobs();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(_), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        // `HostHeap::copied_before` already returns sorted, deduplicated indices.
        let before = host.copied_before(frame);
        if before.is_empty() {
            continue;
        }
        touched = true;
        let step = u64::from(step);
        let samplers = heap.samplers();
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        let of_nothing = std::sync::atomic::AtomicU64::new(0);
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            let mut batch: Vec<(u32, u64, [u32; 3])> = Vec::with_capacity(host::SYNC_BATCH);
            let mut dequeue: Vec<u32> = Vec::new();
            let mut retired: Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = Vec::new();
            for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                    if !samplers && host.texture_slot_maybe_queued(index) {
                        let handle = start + u64::from(index) * step;
                        // SAFETY: `index < mirrored_count` lies within this heap's descriptor memory.
                        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                        if words[0] != VIEW_TAG
                            || words[2] >> KIND_SHIFT == CONSTANT
                            || view_at(words[1], words[2]).is_none_or(|v| !host::is_texture_view(&v))
                        {
                            dequeue.push(index);
                        }
                    }
                } else {
                    let handle = start + u64::from(index) * step;
                    // SAFETY: `index < mirrored_count` lies within this heap's descriptor memory.
                    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    // Pre-filter zeroed/non-view slots that already show nothing so we
                    // avoid entering `mirror_words_batch` and immediately clear stale
                    // TextureQueue entries.
                    if words[0] != VIEW_TAG && host.shows_none(index) {
                        of_nothing.fetch_add(1, Relaxed);
                        if !samplers && host.texture_slot_maybe_queued(index) {
                            dequeue.push(index);
                        }
                        continue;
                    }
                    batch.push((index, handle, words));
                    if batch.len() >= host::SYNC_BATCH {
                        host.mirror_words_batch(&batch, frame, &mut retired);
                        batch.clear();
                    }
                }
            }
            if !batch.is_empty() {
                host.mirror_words_batch(&batch, frame, &mut retired);
            }
            if !dequeue.is_empty() {
                host.dequeue_textures(&dequeue);
            }
            if !retired.is_empty() {
                crate::host::retire_resources(retired);
            }
        });
        let of_tables = of_tables.into_inner();
        let of_nothing = of_nothing.into_inner();
        tabled += of_tables;
        of_nothing_total += of_nothing;
        let before_mirrored = (before.len() as u64).saturating_sub(of_tables + of_nothing);
        mirrored += before_mirrored;
        before_mirrored_total += before_mirrored;
    }
    drop(heaps);
    if touched {
        let micros = started.elapsed().as_micros() as u64;
        SYNCED[2].fetch_add(mirrored, Relaxed);
        SYNCED[3].fetch_add(micros, Relaxed);
        SYNCED[4].fetch_add(tabled, Relaxed);
        SYNCED_KINDS[0].fetch_add(of_nothing_total, Relaxed);
        SYNCED_KINDS[4].fetch_add(before_mirrored_total, Relaxed);
    }
}

/// Scans dirty write-watch pages of placed shader-visible heaps and mirrors
/// changed descriptor records onto their host heaps (the synchronous round
/// awaited by `portside-submit`).
#[cfg(windows)]
fn sync_heaps_pages() {
    use std::sync::atomic::Ordering::Relaxed;
    // What the title's threads left to the slots' locks, before the round
    // reads the slots it finds written.
    settle_owed();
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let (pages_a_job, _) = sync_jobs();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    SYNC_STATE.with(|state_cell| {
        let mut state = state_cell.borrow_mut();
        for &(start, end, at) in heaps.iter() {
            // SAFETY: registered heaps are live (removed when dropped).
            let heap = unsafe { &*(at as *const Heap) };
            let (Some(Some(host)), Some(written), Some(step)) =
                (heap.host.get(), &heap.written, increment(heap.desc.kind))
            else {
                continue;
            };
            let step = u64::from(step);
            let samplers = heap.samplers();
            // Capped host heaps have no counterparts for the title slots reserved
            // for per-draw tables; raw writes there must not be mirrored.
            let mirrored_count = heap.desc.count.min(host.count());
            // Only query the mirrored prefix of the heap (rounded up to a
            // `watch::PAGE` boundary so `Tracked::seen` cleans the final page),
            // skipping unmirrored per-draw tail churn on capped NVIDIA heaps.
            let mirrored_end = (start + u64::from(mirrored_count) * step) as usize;
            let take_end = mirrored_end.next_multiple_of(crate::watch::PAGE).min(end as usize);
            let began = std::time::Instant::now();
            let taken = written.take(start as usize, take_end);
            spent[0] += since(began);
            state.parts.clear();
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    state
                        .parts
                        .push((page.max(range_from), (page + crate::watch::PAGE).min(range_end)));
                    page += crate::watch::PAGE;
                }
            }
            if state.parts.is_empty() {
                continue;
            }
            // A few pages a thread at a time: read, compared with what was last
            // seen there, sorted out, and mirrored in one fused pass (eliminating
            // the second `each_view` barrier and duplicate title-memory reads).
            let began = std::time::Instant::now();
            let copied = host.copied_begin(step as usize);
            let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
            let jobs = state.parts.len().div_ceil(pages_a_job);
            if state.slots.len() < jobs {
                state.slots.resize_with(jobs, SyncSlot::default);
            }
            for slot in &mut state.slots[..jobs] {
                slot.0.get_mut().clear();
            }
            {
                let parts: &[(usize, usize)] = &state.parts;
                let slots = SyncSlots(&state.slots[..jobs]);
                crate::land::each_view(true, jobs, &|n| {
                    SYNC_SCRATCH.with(|scratch_cell| {
                        let mut scratch = scratch_cell.borrow_mut();
                        let scratch = &mut *scratch;
                        scratch.batch.clear();
                        scratch.dequeue.clear();
                        if scratch.batch.capacity() < host::SYNC_BATCH {
                            scratch.batch.reserve(host::SYNC_BATCH);
                        }
                        let mut retired: Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource> =
                            Vec::new();
                        // SAFETY: `crate::land::each_view` invokes each `n` in `0..jobs` at
                        // most once across all threads and joins before `slots` drops.
                        unsafe {
                            slots.with_slot_mut(n, |out| {
                                for &(from, to) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                                    let slot_range =
                                        changed_slots(from, to, start as usize, step, mirrored_count);
                                    // A record that straddles the range's ends is left
                                    // to the range that holds its first byte.
                                    let first = ((from - start as usize) as u64)
                                        .div_ceil(step)
                                        .max(slot_range.start);
                                    let lead = (start + first * step) as usize;
                                    let span_count = if lead <= to {
                                        ((to - lead) as u64 / step)
                                            .min(slot_range.end.saturating_sub(first))
                                    } else {
                                        0
                                    };
                                    if span_count == 0 {
                                        continue;
                                    }
                                    // Skip known-TABLED 4 KiB (128-slot) sub-pages whose host
                                    // slots are all null and unqueued: neither `VIEW_TAG` nor
                                    // non-`VIEW_TAG` records there can trigger mirror or queue
                                    // work. Adjacent active sub-pages coalesce into a single run.
                                    let skipped = if !samplers && host.copied_waits() {
                                        collect_active_subpage_runs(
                                            first as u32,
                                            span_count as u32,
                                            SYNC_SUBPAGE_SLOTS,
                                            &mut scratch.active_runs,
                                            |sub_first, sub_len| {
                                                host.span_all_tabled_empty(sub_first, sub_len, frame)
                                            },
                                        )
                                    } else {
                                        scratch.active_runs.clear();
                                        scratch.active_runs.push((first as u32, span_count as u32));
                                        0
                                    };
                                    if scratch.active_runs.is_empty() {
                                        out.pages += 1;
                                        out.views += u64::from(crate::watch::guarded(from, to));
                                        out.looked += skipped;
                                        out.tabled += skipped;
                                        continue;
                                    }
                                    scratch.changed.clear();
                                    if in_place {
                                        // Read where they are, each record once, and compared
                                        // as it is read (`host::Copied::changes_in_place`).
                                        let mut whole = true;
                                        let mut read_bytes = 0u64;
                                        let mut read_slots = 0u64;
                                        for &(run_first, run_count) in &scratch.active_runs {
                                            let run_addr =
                                                (start + u64::from(run_first) * step) as usize;
                                            // SAFETY: `parts` are disjoint ranges and each run
                                            // lies whole inside this range; title memory is read
                                            // by `safecopy` which fails where a page is unmapped.
                                            if !copied.changes_in_place(
                                                run_first,
                                                run_addr as *const u8,
                                                run_count as usize,
                                                &mut scratch.bits,
                                                &mut scratch.changed,
                                            ) {
                                                whole = false;
                                            }
                                            read_slots += u64::from(run_count);
                                            read_bytes += u64::from(run_count) * step;
                                        }
                                        out.pages += 1;
                                        out.views += u64::from(crate::watch::guarded(from, to));
                                        out.bytes += read_bytes;
                                        out.looked += skipped + read_slots;
                                        out.tabled += skipped;
                                        out.short += u64::from(!whole);
                                    } else {
                                        // The active runs are read through the kernel into a
                                        // copy: a page the title unmaps meanwhile fails the read
                                        // where 2,048 reads in place would fault.
                                        let mut any_read = false;
                                        let mut read_bytes = 0u64;
                                        let mut read_slots = 0u64;
                                        for &(run_first, run_count) in &scratch.active_runs {
                                            let run_addr =
                                                (start + u64::from(run_first) * step) as usize;
                                            let run_len = (u64::from(run_count) * step) as usize;
                                            scratch.page_bytes.resize(run_len, 0);
                                            if !crate::host::read_into(
                                                run_addr as *const u8,
                                                &mut scratch.page_bytes,
                                            ) {
                                                continue;
                                            }
                                            any_read = true;
                                            read_slots += u64::from(run_count);
                                            read_bytes += run_len as u64;
                                            // SAFETY: `parts` are disjoint heap ranges, and every
                                            // run is a disjoint sub-range of whole records inside
                                            // this range.
                                            copied.changes(
                                                run_first,
                                                &scratch.page_bytes,
                                                &mut scratch.changed,
                                            );
                                        }
                                        if !any_read && skipped == 0 {
                                            continue;
                                        }
                                        out.pages += 1;
                                        out.views += u64::from(crate::watch::guarded(from, to));
                                        out.bytes += read_bytes;
                                        out.looked += skipped + read_slots;
                                        out.tabled += skipped;
                                    }
                                    if scratch.changed.is_empty() {
                                        continue;
                                    }
                                    let make_started = std::time::Instant::now();
                                    scratch.batch.clear();
                                    for &index in &scratch.changed {
                                        // SAFETY: `index` belongs exclusively to this worker's range.
                                        let words = copied.seen_words(index);
                                        if !samplers && words[0] == VIEW_TAG {
                                            // A draw's own table: the draw makes what it
                                            // reads of it (`draw.rs` `tables`).
                                            if host.copied_tabled(index, frame) {
                                                if host.texture_slot_maybe_queued(index)
                                                    && (words[2] >> KIND_SHIFT == CONSTANT
                                                        || view_at(words[1], words[2])
                                                            .is_none_or(|v| !host::is_texture_view(&v)))
                                                {
                                                    scratch.dequeue.push(index);
                                                }
                                                out.tabled += 1;
                                                continue;
                                            }
                                            // Buffer views and placed textures get no host
                                            // slot from this anyway, they wait for a draw
                                            // or a pass: noted some frames on, unless a
                                            // draw's table turns out to hold them.
                                            if matches!(words[2] >> KIND_SHIFT, CONSTANT | PLACED)
                                                && host.copied_waits()
                                            {
                                                if host.texture_slot_maybe_queued(index)
                                                    && (words[2] >> KIND_SHIFT == CONSTANT
                                                        || view_at(words[1], words[2])
                                                            .is_none_or(|v| !host::is_texture_view(&v)))
                                                {
                                                    scratch.dequeue.push(index);
                                                }
                                                out.wait.push(index);
                                                continue;
                                            }
                                        }
                                        // No view, in a slot that shows none: nothing to make or
                                        // unmake (32,000 of 41,000 a frame on the water, run
                                        // b2-water), but evict any stale TextureQueue entry.
                                        if words[0] != VIEW_TAG && host.shows_none(index) {
                                            if !samplers && host.texture_slot_maybe_queued(index) {
                                                scratch.dequeue.push(index);
                                            }
                                            out.nothing += 1;
                                            continue;
                                        }
                                        scratch
                                            .batch
                                            .push((index, start + u64::from(index) * step, words));
                                        out.mirrored += 1;
                                        out.kinds[if samplers {
                                            3
                                        } else if words[0] != VIEW_TAG {
                                            0
                                        } else if words[2] >> KIND_SHIFT == 0 {
                                            1
                                        } else {
                                            2
                                        }] += 1;
                                        if scratch.batch.len() >= host::SYNC_BATCH {
                                            host.mirror_words_batch(
                                                &scratch.batch,
                                                frame,
                                                &mut retired,
                                            );
                                            scratch.batch.clear();
                                        }
                                    }
                                    if !scratch.batch.is_empty() {
                                        host.mirror_words_batch(
                                            &scratch.batch,
                                            frame,
                                            &mut retired,
                                        );
                                        scratch.batch.clear();
                                    }
                                    out.make_ns += make_started.elapsed().as_nanos() as u64;
                                }
                            });
                        }
                        if !scratch.dequeue.is_empty() {
                            host.dequeue_textures(&scratch.dequeue);
                            scratch.dequeue.clear();
                        }
                        if !retired.is_empty() {
                            crate::host::retire_resources(retired);
                        }
                    });
                });
            }
            drop(copied);
            let wall = since(began);
            let mut max_make_ns = 0u64;
            for slot in &mut state.slots[..jobs] {
                let part = slot.0.get_mut();
                pages += part.pages;
                views += part.views;
                bytes += part.bytes;
                looked += part.looked;
                short += part.short;
                tabled += part.tabled;
                kinds[0] += part.nothing;
                later += part.wait.len() as u64;
                mirrored += part.mirrored;
                max_make_ns = max_make_ns.max(part.make_ns);
                wait.extend_from_slice(&part.wait);
                part.wait.clear();
                for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                    *kind += n;
                }
            }
            let making = max_make_ns.min(wall);
            spent[1] += wall - making;
            spent[2] += making;
            if !wait.is_empty() {
                host.copied_wait(frame, std::mem::take(&mut wait));
            }
        }
        if state.slots.len() > 256 {
            state.slots.truncate(256);
        }
    });
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`PORTSIDE_SYNC_IN_PLACE=1`; off by default: into a copy of the page
/// first, through the kernel, then compared, as before).
///
/// Ported from Belobug/Portside-Belobug-AMD 15ab94e (measured there: the copy
/// and the compare were each a pass over all of the page, 7.4 and 5.3 ms a
/// frame of the six threads for 35 MB, run heapsync-ab1; on by default there
/// since 8822ed4). Here the round's "reading and comparing" was 2.6-3.1 ms a
/// frame (release run 233354), and the submitting thread waits for the
/// round. A page the title unmaps meanwhile fails where the copy failed; the
/// records before the place are taken as they were read.
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("PORTSIDE_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_SYNC_IN_PLACE").is_some_and(|v| v != "0"))
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps_pages`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    mirrored: u64,
    make_ns: u64,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

#[cfg(windows)]
impl SyncPart {
    /// Resets per-job counters while preserving `wait`'s heap capacity.
    fn clear(&mut self) {
        self.pages = 0;
        self.views = 0;
        self.bytes = 0;
        self.looked = 0;
        self.tabled = 0;
        self.nothing = 0;
        self.mirrored = 0;
        self.make_ns = 0;
        self.wait.clear();
        self.kinds = [0; 5];
        self.short = 0;
    }
}

/// Cache-line-padded per-job output slot eliminating per-chunk `Mutex`
/// overhead and false sharing across `portside-records` workers.
#[cfg(windows)]
#[repr(align(64))]
struct SyncSlot(std::cell::UnsafeCell<SyncPart>);

#[cfg(windows)]
impl Default for SyncSlot {
    fn default() -> Self {
        SyncSlot(std::cell::UnsafeCell::new(SyncPart::default()))
    }
}

/// Shared view over a slice of [`SyncSlot`]s partitioned strictly by job index
/// inside [`crate::land::each_view`].
#[cfg(windows)]
struct SyncSlots<'a>(&'a [SyncSlot]);

// SAFETY: `crate::land::each_view(true, self.0.len(), f)` hands out each index
// `n` in `0..self.0.len()` via `AtomicUsize::fetch_add(1)` at most once across
// all threads and joins every worker (`Release`/`Acquire`) before returning.
#[cfg(windows)]
unsafe impl Sync for SyncSlots<'_> {}

#[cfg(windows)]
impl SyncSlots<'_> {
    /// Calls `f` with a unique mutable reference to job slot `n`.
    ///
    /// # Safety
    /// `n < self.0.len()`, and no other thread or reference concurrently
    /// accesses slot `n` for the duration of `f`.
    #[inline]
    unsafe fn with_slot_mut<R>(&self, n: usize, f: impl FnOnce(&mut SyncPart) -> R) -> R {
        debug_assert!(n < self.0.len());
        // SAFETY: caller guarantees `n` is in bounds and uniquely owned for `f`.
        f(unsafe { &mut *self.0[n].0.get() })
    }
}

/// Reusable per-calling-thread state for [`sync_heaps_pages`], eliminating
/// per-round `Vec<Mutex<SyncPart>>` and `parts` allocations.
#[cfg(windows)]
struct SyncState {
    parts: Vec<(usize, usize)>,
    slots: Vec<SyncSlot>,
}

/// Reusable per-worker scratch buffers for [`sync_heaps_pages`] jobs (POD
/// vectors only; holds no COM references).
#[cfg(windows)]
struct SyncScratch {
    page_bytes: Vec<u8>,
    changed: Vec<u32>,
    bits: Vec<u64>,
    batch: Vec<(u32, u64, [u32; 3])>,
    dequeue: Vec<u32>,
    active_runs: Vec<(u32, u32)>,
}

#[cfg(windows)]
thread_local! {
    static SYNC_STATE: std::cell::RefCell<SyncState> = const {
        std::cell::RefCell::new(SyncState {
            parts: Vec::new(),
            slots: Vec::new(),
        })
    };

    static SYNC_SCRATCH: std::cell::RefCell<SyncScratch> = const {
        std::cell::RefCell::new(SyncScratch {
            page_bytes: Vec::new(),
            changed: Vec::new(),
            bits: Vec::new(),
            batch: Vec::new(),
            dequeue: Vec::new(),
            active_runs: Vec::new(),
        })
    };
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// With `PORTSIDE_SYNC_FINE=1`: pages and records [`sync_heaps`] gives a thread
/// at a time.
#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;
#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`PORTSIDE_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// off by default: [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// Ported from Belobug/Portside-Belobug-AMD a284ca7: a round for a submission
/// finds a dozen pages or so; by eight a job that was two jobs, on two of the
/// six threads, while the submission waited for the round (2 to 3.4 ms at a
/// time, their run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    #[cfg(feature = "diagnostics")]
    if let Some(fine) = crate::ab::pick("PORTSIDE_SYNC_FINE") {
        return if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) };
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("PORTSIDE_SYNC_FINE").is_some_and(|v| v != "0")) {
        (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE)
    } else {
        (SYNC_PAGES, SYNC_AT_A_TIME)
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (PORTSIDE_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let backoffs = host::MADE_BACKOFFS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames;
    let owed = [0, 1, 2].map(|i| host::OWED[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if backoffs > 0.0 || owed[0] > 0.0 {
        tracing::info!(
            "slot locks per frame: {backoffs:.1} times a batch of the heaps' records let go of the ones it held to wait for \
             one (PORTSIDE_MADE_BACKOFF=0: held them); {:.1} views the title's threads wrote left to the lock's holder \
             (PORTSIDE_MIRROR_OWE=1), {:.1} made by that slot's next mirror, {:.1} by a settle or a later write",
            owed[0],
            owed[1],
            owed[2]
        );
    }
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if quick[0] > 0.0 || sync_jobs().0 == SYNC_PAGES_FINE {
        tracing::info!(
            "writes of view slots per frame (PORTSIDE_SPANS_QUICK=1): {:.0} leaving the placed views' spans alone, {:.0} under \
             their lock; the heaps' records in jobs of {} pages (PORTSIDE_SYNC_FINE)",
            quick[0],
            quick[1],
            sync_jobs().0
        );
    }
    if pages == 0 {
        return;
    }
    if sync_in_place() {
        tracing::info!(
            "the heaps' records read where they are (PORTSIDE_SYNC_IN_PLACE=1): {:.1} pages per frame, {short} of them not all \
             there since the last line",
            pages as f64 / frames
        );
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (PORTSIDE_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `PORTSIDE_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that host heap instance (`id`) still exists.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    release_dynamic_many(&[(heap, id, first, n)]);
}

/// Batched version of [`release_dynamic`]: holds `SHADER_HEAPS.read()` once
/// and groups consecutive ranges belonging to the same `(heap, id)` into one
/// [`host::HostHeap::release_many`] call.
#[cfg(windows)]
pub(crate) fn release_dynamic_many(items: &[(usize, u64, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let (heap, id, first, n) = items[i];
        ranges.clear();
        ranges.push((first, n));
        i += 1;
        while i < items.len() && items[i].0 == heap && items[i].1 == id {
            ranges.push((items[i].2, items[i].3));
            i += 1;
        }
        if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            host.release_many(id, &ranges);
        }
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Evicts idle cached bounded root SRV/UAV slots across all live shader-visible
/// view heaps so `shadow::let_go_idle()` can reclaim idle host copies.
#[cfg(windows)]
pub(crate) fn sweep_root_view_caches() {
    let Ok(heaps) = SHADER_HEAPS.try_read() else {
        return;
    };
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed on drop).
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers()
            && let Some(Some(host)) = heap.host.get()
        {
            host.sweep_root_view_cache();
        }
    }
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

/// Batched version of [`constant_slot`]: holds `SHADER_HEAPS.read()` once for
/// the whole slice, groups consecutive entries targeting the same heap into
/// [`host::HostHeap::constant_batch_into`] (staging and copying CBVs/twins in
/// chunks without per-slot `GetGPUVirtualAddress` calls), and retires replaced
/// COM references in one deduplicated batch outside the heap lock.
///
/// Each tuple is `(heap, index, buffer, buf_base_gpu, gpu, size)`.
#[cfg(windows)]
pub(crate) fn constant_slots(
    slots: &[(usize, u32, &windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64, u64, u32)],
) {
    if slots.is_empty() {
        return;
    }
    let mut retired = Vec::new();
    {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        let mut batch: Vec<(u32, &windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64, u64, u32)> =
            Vec::with_capacity(slots.len().min(256));
        let mut i = 0;
        while i < slots.len() {
            let heap = slots[i].0;
            let host = if heaps.iter().any(|&(_, _, h)| h == heap) {
                // SAFETY: registered heaps are live while `SHADER_HEAPS.read()` is held.
                unsafe { &*(heap as *const Heap) }.host.get().and_then(Option::as_ref)
            } else {
                None
            };
            batch.clear();
            while i < slots.len() && slots[i].0 == heap {
                let (_, index, buffer, buf_base_gpu, gpu, size) = slots[i];
                if host.is_some() {
                    batch.push((index, buffer, buf_base_gpu, gpu, size));
                }
                i += 1;
            }
            if let Some(host) = host {
                host.constant_batch_into(&batch, &mut retired);
            }
        }
    }
    if !retired.is_empty() {
        crate::host::retire_resources(retired);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    pub(crate) described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `PORTSIDE_VIEW_INLINE=0`: every view is an entry, as before.
#[derive(Default)]
struct ViewHash(u64);

impl std::hash::Hasher for ViewHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_ne_bytes(buf));
        }
    }
    fn write_u64(&mut self, n: u64) {
        let h = (self.0.rotate_left(5) ^ n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
}

type ViewMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<ViewHash>>;

#[derive(Default)]
struct Views {
    list: Vec<(View, u32)>,
    index: ViewMap<View, u32>,
    by_resource: ViewMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: ViewMap<Shape, u32>,
    /// Entries of views that no resource releases (constant buffer views
    /// and views of placed memory that did not fit a record), oldest first,
    /// with the generation each was made at: past [`ownerless_cap`] the
    /// oldest is freed, so they cannot grow for the whole run.
    ownerless: std::collections::VecDeque<(u32, u32)>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::LazyLock<std::sync::RwLock<Views>> =
    std::sync::LazyLock::new(|| std::sync::RwLock::new(Views::default()));

/// Append-only lock-free slab mirroring [`Views::shapes`] so `view_at` for
/// `PLACED` views reads shapes with zero locks or atomic RMWs.
const SHAPE_CHUNK: usize = 4096;
const SHAPE_CHUNKS: usize = SHAPES / SHAPE_CHUNK;
const EMPTY_SHAPE: Shape = (false, [0; 14], [0; 14]);

struct ShapeSlab {
    chunks: [std::sync::atomic::AtomicPtr<[Shape; SHAPE_CHUNK]>; SHAPE_CHUNKS],
    len: std::sync::atomic::AtomicUsize,
}

impl ShapeSlab {
    const fn new() -> Self {
        Self {
            chunks: [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; SHAPE_CHUNKS],
            len: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Appends `shape` at `idx`. Caller must hold `VIEWS.write()`.
    fn push(&self, idx: u32, shape: Shape) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let idx = idx as usize;
        let chunk_idx = idx / SHAPE_CHUNK;
        let slot_idx = idx % SHAPE_CHUNK;
        let mut ptr = self.chunks[chunk_idx].load(Acquire);
        if ptr.is_null() {
            ptr = Box::into_raw(Box::new([EMPTY_SHAPE; SHAPE_CHUNK]));
            self.chunks[chunk_idx].store(ptr, Release);
        }
        // SAFETY: `VIEWS.write()` serializes writers; `slot_idx < self.len`
        // is only published after this write completes.
        unsafe { (*ptr)[slot_idx] = shape };
        self.len.store(idx + 1, Release);
    }

    /// Lock-free lookup of shape `idx`.
    fn get(&self, idx: usize) -> Option<Shape> {
        use std::sync::atomic::Ordering::Acquire;
        if idx >= self.len.load(Acquire) {
            return None;
        }
        let ptr = self.chunks[idx / SHAPE_CHUNK].load(Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: published with Release after initialization and never freed.
        Some(unsafe { (*ptr)[idx % SHAPE_CHUNK] })
    }

    /// Lock-free existence check matching `self.get(idx).is_some()`.
    #[inline]
    fn has(&self, idx: usize) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        idx < self.len.load(Acquire) && !self.chunks[idx / SHAPE_CHUNK].load(Acquire).is_null()
    }
}

static SHAPE_SLAB: ShapeSlab = ShapeSlab::new();

/// Lock-free chunked slab mirroring [`Views::list`] so `view_at`, `view_from_words`,
/// and `view_alive` across all recording & heap-sync threads never contend on `VIEWS.read()`.
///
/// Uses an atomic-word seqlock (zero data races in the Rust memory model, zero
/// `View` payload UB/padding transmutes): writers hold `VIEWS.write()`, store an
/// odd `state`, issue a `Release` fence, write the variant's `AtomicU32` words
/// with `Relaxed`, and publish an even `state` encoding `(version << 32) | (gen << 1)`
/// with `Release`. Readers load `state` (`Acquire`), read only the variant's
/// needed words (`Relaxed`), issue an `Acquire` fence, and re-verify `state`.
const VIEW_CHUNK: usize = 1024;
const VIEW_CHUNKS: usize = 4096;
const VIEW_SLAB_MAX: usize = VIEW_CHUNK * VIEW_CHUNKS;

struct ViewSlot {
    /// Bit 0: writing in progress (odd). Bits 1..31: live generation (0 = free).
    /// Bits 32..63: monotonic write version counter.
    state: std::sync::atomic::AtomicU64,
    words: [std::sync::atomic::AtomicU32; 32],
}

impl ViewSlot {
    fn new() -> Self {
        Self {
            state: std::sync::atomic::AtomicU64::new(0),
            words: std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
        }
    }

    fn write(&self, generation: u32, view: &View) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let prev = self.state.load(Relaxed);
        let ver = (prev >> 32).wrapping_add(1);
        // Mark writing in progress before mutating payload words.
        self.state.store((ver << 32) | 1, Relaxed);
        std::sync::atomic::fence(Release);
        pack_view(view, &self.words);
        let published = (ver << 32) | (u64::from(generation & GENERATIONS) << 1);
        self.state.store(published, Release);
    }

    fn invalidate(&self) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let prev = self.state.load(Relaxed);
        let ver = (prev >> 32).wrapping_add(1);
        self.state.store(ver << 32, Release);
    }
}

fn pack_view(view: &View, out: &[std::sync::atomic::AtomicU32; 32]) {
    use std::sync::atomic::Ordering::Relaxed;
    match view {
        &View::Constant(address, size) => {
            out[0].store(1, Relaxed);
            out[1].store(address as u32, Relaxed);
            out[2].store((address >> 32) as u32, Relaxed);
            out[3].store(size, Relaxed);
        }
        View::Shader(res, desc) => {
            let r = *res as u64;
            out[0].store(2 | (u32::from(desc.is_some()) << 8), Relaxed);
            out[1].store(r as u32, Relaxed);
            out[2].store((r >> 32) as u32, Relaxed);
            if let Some(d) = desc {
                for (dst, &w) in out[3..13].iter().zip(d.iter()) {
                    dst.store(w, Relaxed);
                }
            }
        }
        View::Unordered(res, counter, desc) => {
            let r = *res as u64;
            let c = *counter as u64;
            out[0].store(3 | (u32::from(desc.is_some()) << 8), Relaxed);
            out[1].store(r as u32, Relaxed);
            out[2].store((r >> 32) as u32, Relaxed);
            out[3].store(c as u32, Relaxed);
            out[4].store((c >> 32) as u32, Relaxed);
            if let Some(d) = desc {
                for (dst, &w) in out[5..15].iter().zip(d.iter()) {
                    dst.store(w, Relaxed);
                }
            }
        }
        View::Sampler(d) => {
            out[0].store(4, Relaxed);
            for (dst, &w) in out[1..14].iter().zip(d.iter()) {
                dst.store(w, Relaxed);
            }
        }
        View::ConsoleSampler(d) => {
            out[0].store(5, Relaxed);
            for (dst, &w) in out[1..28].iter().zip(d.iter()) {
                dst.store(w, Relaxed);
            }
        }
        View::Placed(unordered, res, desc) => {
            out[0].store(6 | (u32::from(*unordered) << 8), Relaxed);
            for (dst, &w) in out[1..15].iter().zip(res.iter()) {
                dst.store(w, Relaxed);
            }
            for (dst, &w) in out[15..31].iter().zip(desc.iter()) {
                dst.store(w, Relaxed);
            }
        }
    }
}

/// Decodes a `View` from atomic payload words. Tolerates arbitrary torn values
/// without panicking (caller verifies seqlock stability before trusting output).
fn unpack_view(header: u32, src: &[std::sync::atomic::AtomicU32; 32]) -> Option<View> {
    use std::sync::atomic::Ordering::Relaxed;
    match header & 0xff {
        1 => {
            let lo = src[1].load(Relaxed);
            let hi = src[2].load(Relaxed);
            let size = src[3].load(Relaxed);
            Some(View::Constant(u64::from(lo) | (u64::from(hi) << 32), size))
        }
        2 => {
            let lo = src[1].load(Relaxed);
            let hi = src[2].load(Relaxed);
            let res = (u64::from(lo) | (u64::from(hi) << 32)) as usize;
            let desc = ((header & 0x100) != 0)
                .then(|| std::array::from_fn(|k| src[3 + k].load(Relaxed)));
            Some(View::Shader(res, desc))
        }
        3 => {
            let r_lo = src[1].load(Relaxed);
            let r_hi = src[2].load(Relaxed);
            let c_lo = src[3].load(Relaxed);
            let c_hi = src[4].load(Relaxed);
            let res = (u64::from(r_lo) | (u64::from(r_hi) << 32)) as usize;
            let counter = (u64::from(c_lo) | (u64::from(c_hi) << 32)) as usize;
            let desc = ((header & 0x100) != 0)
                .then(|| std::array::from_fn(|k| src[5 + k].load(Relaxed)));
            Some(View::Unordered(res, counter, desc))
        }
        4 => Some(View::Sampler(std::array::from_fn(|k| src[1 + k].load(Relaxed)))),
        5 => Some(View::ConsoleSampler(std::array::from_fn(|k| {
            src[1 + k].load(Relaxed)
        }))),
        6 => {
            let unordered = (header & 0x100) != 0;
            let res = std::array::from_fn(|k| src[1 + k].load(Relaxed));
            let desc = std::array::from_fn(|k| src[15 + k].load(Relaxed));
            Some(View::Placed(unordered, res, desc))
        }
        _ => None,
    }
}

struct ViewSlab {
    chunks: [std::sync::atomic::AtomicPtr<ViewSlot>; VIEW_CHUNKS],
    len: std::sync::atomic::AtomicUsize,
}

impl ViewSlab {
    const fn new() -> Self {
        Self {
            chunks: [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; VIEW_CHUNKS],
            len: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline]
    fn slot(&self, idx: usize) -> Option<&ViewSlot> {
        use std::sync::atomic::Ordering::Acquire;
        if idx >= VIEW_SLAB_MAX || idx >= self.len.load(Acquire) {
            return None;
        }
        let ptr = self.chunks[idx / VIEW_CHUNK].load(Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: chunk holds `VIEW_CHUNK` heap-allocated `ViewSlot`s published
        // with `Release` and never freed.
        Some(unsafe { &*ptr.add(idx % VIEW_CHUNK) })
    }

    /// Publishes `(generation, view)` at `idx`. Caller must hold `VIEWS.write()`.
    fn store(&self, idx: u32, generation: u32, view: &View) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let idx = idx as usize;
        if idx >= VIEW_SLAB_MAX {
            return;
        }
        let chunk_idx = idx / VIEW_CHUNK;
        let slot_idx = idx % VIEW_CHUNK;
        let mut ptr = self.chunks[chunk_idx].load(Acquire);
        if ptr.is_null() {
            let mut buf = Vec::with_capacity(VIEW_CHUNK);
            buf.resize_with(VIEW_CHUNK, ViewSlot::new);
            ptr = Box::into_raw(buf.into_boxed_slice()).cast::<ViewSlot>();
            self.chunks[chunk_idx].store(ptr, Release);
        }
        // SAFETY: `VIEWS.write()` serializes writers; `ptr` points to `VIEW_CHUNK` initialized slots.
        unsafe { (*ptr.add(slot_idx)).write(generation, view) };
        if idx + 1 > self.len.load(Relaxed) {
            self.len.store(idx + 1, Release);
        }
    }

    /// Marks `idx` invalidated/free. Caller must hold `VIEWS.write()`.
    fn invalidate(&self, idx: u32) {
        if let Some(slot) = self.slot(idx as usize) {
            slot.invalidate();
        }
    }

    /// Lock-free liveness check matching `view_at(i, generation).is_some()` for kind 0.
    fn alive(&self, i: u32, generation: u32) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if generation == 0 {
            return false;
        }
        let idx = i as usize;
        if idx >= VIEW_SLAB_MAX {
            let views = views_read();
            return views.list.get(idx).is_some_and(|(_, g)| *g == generation);
        }
        let Some(slot) = self.slot(idx) else {
            return false;
        };
        let s = slot.state.load(Acquire);
        if (s & 1) == 0 {
            return ((s >> 1) as u32 & GENERATIONS) == generation;
        }
        // Writer is mid-update on this exact slot: fall back to RwLock.
        let views = views_read();
        views.list.get(idx).is_some_and(|(_, g)| *g == generation)
    }

    /// Lock-free read matching `views.list.get(i)` generation check.
    fn get(&self, i: u32, generation: u32) -> Option<View> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if generation == 0 {
            return None;
        }
        let idx = i as usize;
        if idx >= VIEW_SLAB_MAX {
            let views = views_read();
            let (view, current) = views.list.get(idx)?;
            return (*current == generation).then(|| view.clone());
        }
        let slot = self.slot(idx)?;
        for _ in 0..8 {
            let s1 = slot.state.load(Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if ((s1 >> 1) as u32 & GENERATIONS) != generation {
                return None;
            }
            let header = slot.words[0].load(Relaxed);
            let view = unpack_view(header, &slot.words);
            std::sync::atomic::fence(Acquire);
            let s2 = slot.state.load(Relaxed);
            if s1 == s2 {
                return view;
            }
            std::hint::spin_loop();
        }
        let views = views_read();
        let (view, current) = views.list.get(idx)?;
        (*current == generation).then(|| view.clone())
    }
}

static VIEW_SLAB: ViewSlab = ViewSlab::new();

/// Monotonic log of resources released via [`forget`], allowing incremental
/// [`crate::draw::BufferSweep`] to evict stale buffer slots immediately even
/// with a longer `HEAP_ROUND` sweep interval.
const FORGOT_LOG_CAP: usize = 4096;
static FORGOT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FORGOT_LOG: std::sync::Mutex<(u64, std::collections::VecDeque<(u64, usize)>)> =
    std::sync::Mutex::new((0, std::collections::VecDeque::new()));

/// Current monotonic sequence counter of [`forget`] resource releases.
#[cfg(windows)]
#[inline]
pub(crate) fn forgot_seq() -> u64 {
    FORGOT_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// Returns `(latest_seq, forgotten_resources)` since `since`, or `None` if
/// more than [`FORGOT_LOG_CAP`] resources were released since `since` (caller
/// should perform a full resweep).
#[cfg(windows)]
pub(crate) fn forgot_since(since: u64) -> Option<(u64, Vec<usize>)> {
    let guard = FORGOT_LOG.lock().unwrap_or_else(|e| e.into_inner());
    let latest = guard.0;
    if latest == since {
        return Some((latest, Vec::new()));
    }
    if let Some(&(oldest, _)) = guard.1.front()
        && since + 1 < oldest
    {
        return None;
    }
    let out = guard
        .1
        .iter()
        .filter(|&&(seq, _)| seq > since)
        .map(|&(_, res)| res)
        .collect();
    Some((latest, out))
}

fn note_forgot(resource: usize) {
    let mut guard = FORGOT_LOG.lock().unwrap_or_else(|e| e.into_inner());
    guard.0 += 1;
    let seq = guard.0;
    if guard.1.len() >= FORGOT_LOG_CAP {
        guard.1.pop_front();
    }
    guard.1.push_back((seq, resource));
    FORGOT_SEQ.store(seq, std::sync::atomic::Ordering::Release);
}

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures: 4,194,304
/// after half an hour of play), every placed view it writes becomes such an
/// entry, some 15,000 a second: kept for the run they took 16.7 GB after 70
/// minutes and the frame rate fell by half. A descriptor names the view it
/// was written with for a frame or a few, so the oldest of a million are
/// long out of use; one naming a freed entry reads as stale (no view).
/// `PORTSIDE_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("PORTSIDE_OWNERLESS_VIEWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1 << 20)
    })
}
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `PORTSIDE_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// Diagnostics: which words of placed views' shapes vary. Each new shape's
/// 29 words (unordered, the resource's 14, the view's 14 without its
/// address) go into a set per word, of at most 4,096 values; at 1,000 shapes
/// and then every 50,000 the distinct values per word are logged, with the
/// last shape's words. (Shapes were meant to be as many as the title has
/// kinds of textures and buffers; run leak1 filled all 4,194,304.)
#[cfg(all(windows, feature = "diagnostics"))]
fn shape_census(shape: &Shape, count: usize) {
    use std::collections::HashSet;
    static SEEN: std::sync::Mutex<Vec<HashSet<u32>>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.is_empty() {
        seen.resize_with(29, HashSet::new);
    }
    let (unordered, resource, rest) = shape;
    let words: Vec<u32> = std::iter::once(u32::from(*unordered)).chain(resource.iter().copied()).chain(rest.iter().copied()).collect();
    for (set, &w) in seen.iter_mut().zip(&words) {
        if set.len() < 4096 {
            set.insert(w);
        }
    }
    if count == 1000 || (count > 0 && count % 50_000 == 0) {
        let distinct: Vec<String> = seen.iter().map(|s| s.len().to_string()).collect();
        let last: Vec<String> = words.iter().map(|w| format!("{w:x}")).collect();
        tracing::info!(
            shapes = count,
            "placed view shapes, distinct values per word (0 unordered, 1-14 the resource, 15-24 the view's words 0-9, 25-28 its words 12-15): {}; the last: {}",
            distinct.join(" "),
            last.join(" ")
        );
    }
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        shape_census(&shape, self.shapes.len());
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry, keeping at most `cap`
    /// entries of views without a resource (0: all).
    #[cfg(test)]
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        self.entry_kept_with(view, cap, |_| {}).0
    }

    /// Like [`entry_kept`](Self::entry_kept), also returning whether the entry
    /// was freshly inserted/reused and invoking `on_freed(index)` for any
    /// ownerless entry evicted to maintain `cap`.
    fn entry_kept_with(
        &mut self,
        view: View,
        cap: usize,
        mut on_freed: impl FnMut(u32),
    ) -> ([u32; 2], bool) {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let fresh = !self.index.contains_key(&view);
        let words = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                if self.free_ownerless(i, generation) {
                    on_freed(i);
                }
            }
        }
        (words, fresh)
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    /// Returns `true` if `i` was actually freed.
    fn free_ownerless(&mut self, i: u32, generation: u32) -> bool {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return false;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return false;
        }
        self.index.remove(&view);
        self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        self.free.push(i);
        true
    }

    fn entry_made(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| {
                        let mut views = views_write();
                        let prev = views.shapes.len();
                        let id = views.shape(shape)?;
                        if views.shapes.len() > prev {
                            SHAPE_SLAB.push(id, shape);
                        }
                        Some(id)
                    });
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    let mut views = views_write();
    let mut freed_any = false;
    let ([i, generation], fresh) = views.entry_kept_with(view.clone(), ownerless_cap(), |freed_i| {
        VIEW_SLAB.invalidate(freed_i);
        freed_any = true;
    });
    if fresh {
        VIEW_SLAB.store(i, generation, &view);
    }
    drop(views);
    #[cfg(windows)]
    if freed_any {
        host::bump_view_cache_gen();
    }
    [i, generation]
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    match VIEWS.try_read() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            views
        }
    }
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    match VIEWS.try_write() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            views
        }
    }
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `PORTSIDE_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) => {
                // Zero-copy castable R9G9B9E5 aliases bind directly onto their
                // source texture's `HostTexture` and never allocate their own,
                // so never park them in `WAITING` for `texture_made(placed)`.
                if crate::resource::castable_alias_source(r as This).is_some() {
                    return None;
                }
                crate::resource::host_waits(r as This).then_some(r)
            }
            View::Unordered(r, _, _) if crate::resource::host_waits(r as This) => Some(r),
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
static MADE_LATE_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
    MADE_LATE_ANY.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    if !MADE_LATE_ANY.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    if made.is_empty() {
        return;
    }
    let mut work: Vec<(usize, Vec<u64>)> = Vec::new();
    {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        if !waiting.is_empty() {
            for resource in made {
                if let Some(handles) = waiting.remove(&resource)
                    && !handles.is_empty()
                {
                    work.push((resource, handles));
                }
            }
        }
    }
    if work.is_empty() {
        return;
    }
    // Hold `SHADER_HEAPS.read()` once for the whole batch of waiting slots.
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for (resource, handles) in work {
        for handle in handles {
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

// Slot eviction (`PORTSIDE_SLOT_EVICT=1`, `crate::resource::slot_evict`): memory stack by
// skornuta (skornuta/portside-memory-stack 57fb136, GPL-3.0), patch 06 and its base.

/// For `crate::resource::slot_evict`: of the host textures `raws` (raw
/// pointer to title texture), those shown only by title slots a draw makes
/// again by itself (`HostHeap::slots_showing`), with those slots as (heap,
/// index). A texture any other slot shows is left out (the third result
/// counts them). So is one any of whose slots a draw's table showed after
/// frame `cutoff` (the second result counts them): a texture drawn through
/// a table every frame never asks for its host copy again, so its last use
/// is old although it is on screen.
#[cfg(windows)]
#[allow(clippy::type_complexity)]
pub(crate) fn evictable_slots(
    raws: &std::collections::HashMap<usize, usize>,
    frame: u64,
    cutoff: u64,
) -> (std::collections::HashMap<usize, Vec<(usize, u32)>>, u64, u64) {
    let set: std::collections::HashSet<usize> = raws.keys().copied().collect();
    let mut by_texture: std::collections::HashMap<usize, Vec<(usize, u32)>> = std::collections::HashMap::new();
    let mut blocked = std::collections::HashSet::new();
    let mut seen = std::collections::HashSet::new();
    {
        // (The heaps stay while the lock is held: `mirror`.)
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        for &(_, _, at) in heaps.iter() {
            // SAFETY: a registered heap, live while the lock is held.
            let Some(Some(host)) = unsafe { &*(at as *const Heap) }.host.get() else {
                continue;
            };
            for (index, raw, ok, lately) in host.slots_showing(&set, frame, cutoff) {
                if lately {
                    seen.insert(raw);
                }
                if ok {
                    by_texture.entry(raw).or_default().push((at, index));
                } else {
                    blocked.insert(raw);
                }
            }
        }
    }
    let kept = seen.iter().filter(|raw| !blocked.contains(raw)).count() as u64;
    by_texture.retain(|raw, _| !blocked.contains(raw) && !seen.contains(raw));
    (
        by_texture.into_iter().filter_map(|(raw, slots)| Some((*raws.get(&raw)?, slots))).collect(),
        kept,
        blocked.len() as u64,
    )
}

/// Puts the slots of title texture `resource` back to waiting for its host
/// copy ([`evictable_slots`]): null now, made again when the texture is
/// ([`make_waiting`]) or after the draw that reads them through a table.
/// Returns how many were made. Called before the host copy is let go.
#[cfg(windows)]
pub(crate) fn evict_slots(resource: usize, slots: &[(usize, u32)]) -> u64 {
    let mut n = 0;
    for &(at, index) in slots {
        // (The heap stays while the lock is held: `mirror`.)
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(_, _, h)| h == at) {
            continue;
        }
        // SAFETY: a registered heap, live while the lock is held.
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(handle), Some(Some(host))) = (heap.handle(index), heap.host.get()) else {
            continue;
        };
        if host.texture_slot_evicted(index) {
            drop(heaps);
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let handles = waiting.entry(resource).or_default();
            if !handles.contains(&handle) {
                handles.push(handle);
            }
            n += 1;
        }
    }
    if n > 0 {
        host::bump_view_cache_gen();
    }
    n
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    let mut freed_any = false;
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        VIEW_SLAB.invalidate(i);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        freed_any = true;
    }
    drop(views);
    if freed_any {
        #[cfg(windows)]
        host::bump_view_cache_gen();
        note_forgot(resource);
    }
}

/// Zero-clone lock-free liveness check matching `view_at(i, generation).is_some()`.
/// Instant `true` without touching any lock for `CONSTANT` and lock-free atomic
/// loads for `PLACED` and table entries.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn view_alive(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => VIEW_SLAB.alive(i, generation),
        CONSTANT => true,
        PLACED => {
            let payload = payload(i, generation);
            SHAPE_SLAB.has((payload >> PLACED_ADDRESS_BITS) as usize)
        }
        _ => false,
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => VIEW_SLAB.get(i, generation),
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            let payload = payload(i, generation);
            let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
            let (unordered, resource, rest) = SHAPE_SLAB.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&rest[..10]);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            desc[12..].copy_from_slice(&rest[10..]);
            Some(View::Placed(unordered, resource, desc))
        }
        _ => None,
    }
}

/// The view named by raw descriptor record words `[tag, i, generation]`,
/// if they hold a valid view record (and its resource is alive).
pub(crate) fn view_from_words(words: [u32; 3]) -> Option<View> {
    if words[0] != VIEW_TAG {
        return None;
    }
    view_at(words[1], words[2])
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    view_from_words(words)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(false, resource, desc);
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = normal_placed(true, resource, desc);
        record(handle, View::Placed(true, resource, desc));
    }
}

/// A placed view as the title gives it carries bytes no view reads: the
/// padding of the resource description (words 1 and 13), of a shader
/// resource view's description (word 3), and the union's words past the
/// member of the view's dimension. The title leaves them as its stack held
/// them, so nearly every view of placed memory was a shape of its own: run
/// leak1 filled the 4,194,304 shapes the records can name in 20 minutes on
/// the water, then made 5.6 million table entries that nothing lets go
/// (3.3 GB), and the frame time doubled; the reported slow-down, white
/// picture and stuttering sound after long play. Those bytes are cleared.
/// With `PORTSIDE_PLACED_FOLD=1`, a buffer view's first element is folded
/// into its address and its buffer's width made the view's own length, so
/// views of one ring of buffers at many offsets are one shape (off: it
/// swapped clothing for single frames).
/// `PORTSIDE_PLACED_NORMAL=0`: kept as the title gave them, as before.
/// `PORTSIDE_PLACED_FOLD=1`: [`normal_placed`] also folds a buffer view's
/// first element into its address.
fn placed_fold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PLACED_FOLD").is_some_and(|v| v == "1"))
}

fn normal_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_PLACED_NORMAL").is_none_or(|v| v != "0")) {
        return (resource, desc);
    }
    resource[1] = 0;
    resource[13] = 0;
    // The union's first word, and the words of the dimension's member
    // (unknown dimensions keep all of them).
    let (start, used) = if unordered {
        (2, match desc[1] {
            1 => 7,
            2 => 1,
            3 => 3,
            4 => 2,
            5 => 4,
            6 => 1,
            7 => 2,
            8 => 3,
            _ => 8,
        })
    } else {
        desc[3] = 0;
        (4, match desc[1] {
            1 => 5,
            2 => 3,
            3 => 5,
            4 => 4,
            5 => 6,
            6 => 1,
            7 => 2,
            8 => 3,
            9 => 3,
            10 => 5,
            11 => 2,
            _ => 6,
        })
    };
    for w in &mut desc[(start + used).min(10)..10] {
        *w = 0;
    }
    // A buffer view of a buffer: its first element into its address
    // (`PORTSIDE_PLACED_FOLD=1`; off by default). With it on, characters'
    // clothing and caps changed to other variants of theirs for single frames
    // in cutscenes (the boat ride, RTX 5070, 2026-11-27): views the title
    // keeps apart were taken for one. `PORTSIDE_PLACED_NORMAL=0` (no
    // clearing either) had it gone too; the clearing above alone was our
    // own before this merge, and keeps the shapes from leaking.
    if resource[0] == 1 && desc[1] == 1 && placed_fold() {
        let (count, stride, flags) = if unordered { (desc[4], desc[5], desc[8]) } else { (desc[6], desc[7], desc[8]) };
        // (Raw: a flag of 1 in both kinds of view.)
        let element = if stride > 0 {
            u64::from(stride)
        } else if flags & 1 != 0 {
            4
        } else {
            crate::resource::element(desc[0]).map_or(0, |(bytes, _)| bytes)
        };
        if element > 0 {
            let first = u64::from(desc[start]) | u64::from(desc[start + 1]) << 32;
            let address = (u64::from(desc[10]) | u64::from(desc[11]) << 32).wrapping_add(first.wrapping_mul(element));
            let len = u64::from(count) * element;
            (desc[start], desc[start + 1]) = (0, 0);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            (resource[4], resource[5]) = (len as u32, (len >> 32) as u32);
        }
    }
    (resource, desc)
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 && count > 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let end = dst.saturating_add(len);
            if let Some(&(_, _, at)) = heaps.iter().find(|&&(h_start, h_end, _)| dst >= h_start && end <= h_end) {
                // SAFETY: registered heap stays live while `SHADER_HEAPS.read()` is held.
                let heap = unsafe { &*(at as *const Heap) };
                for i in 0..u64::from(count) {
                    mirror_in_heap(heap, dst + i * step);
                }
            } else if heaps.iter().any(|&(h_start, h_end, _)| dst < h_end && h_start < end) {
                drop(heaps);
                for i in 0..u64::from(count) {
                    mirror(dst + i * step);
                }
            }
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() || dst_ranges == 0 || src_ranges == 0 {
        return;
    }
    let read_range = |i: usize, starts: *const u64, sizes: *const u32| -> (u64, u32) {
        // SAFETY: the title passes `n` starts and sizes (or null sizes).
        unsafe { (*starts.add(i), if sizes.is_null() { 1 } else { *sizes.add(i) }) }
    };
    let mut dst_i = 0usize;
    let (mut to, mut room) = (0u64, 0u32);
    for src_i in 0..src_ranges as usize {
        let (mut from, mut left) = read_range(src_i, src_starts, src_sizes);
        while left > 0 {
            while room == 0 {
                if dst_i >= dst_ranges as usize {
                    return;
                }
                (to, room) = read_range(dst_i, dst_starts, dst_sizes);
                dst_i += 1;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// Two placed views alike but for the words their kind does not use
    /// (the padding after the component mapping, the union's unused tail)
    /// are one record; a used word still tells them apart.
    #[test]
    fn placed_views_ignore_unused_view_words() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let null = std::ptr::null();
        let resource = [1, 0, 0, 0, 0x4000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        // A structured buffer view: words 4-5 first element, 6 count, 7
        // stride, 8 flags; 3 and 9 are not used.
        let srv = [0, 1, 0x1688, 0, 16, 0, 64, 16, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        // An unordered buffer view: words 2-3 first element, 4 count, 5
        // stride, 6-7 counter offset, 8 flags; 9 is not used.
        let uav = [0, 1, 16, 0, 64, 16, 0, 0, 0, 0, 0x1000, 0x6, 0, 0, 0, 0];
        for (unordered, create, desc, unused, used) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _), srv, [3usize, 9], 6usize),
            (true, create_placed_uav, uav, [9, 9], 4),
        ] {
            create(null, &resource, &desc, handle);
            let first = slot;
            // Kept as `normal_placed` makes it (a buffer view's first element folded into its address).
            let (r, d) = normal_placed(unordered, resource, desc);
            assert_eq!(view(handle), Some(View::Placed(unordered, r, d)));
            let mut noisy = desc;
            for w in unused {
                noisy[w] = 0xdead_beef;
            }
            create(null, &resource, &noisy, handle);
            assert_eq!(slot, first, "unused words left out");
            let mut other = desc;
            other[used] += 1;
            create(null, &resource, &other, handle);
            assert_ne!(slot, first, "a used word counts");
        }
        // A 2D texture view uses four words of the union (4-7): 8 and 9 go.
        let mut tex = [28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x2000, 0x6, 0, 0, 0, 0];
        create_placed_srv(null, &resource, &tex, handle);
        tex[3] = 0;
        (tex[8], tex[9]) = (0, 0);
        assert_eq!(view(handle), Some(View::Placed(false, resource, tex)));
    }

    #[test]
    fn placed_views_share_resources_across_description_padding() {
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let view_desc = [0u32; 16];
        let null = std::ptr::null();
        let mut resource = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
        let expected = resource;
        for (unordered, create) in [
            (false, create_placed_srv as extern "system" fn(_, _, _, _)),
            (true, create_placed_uav),
        ] {
            create(null, &expected, &view_desc, handle);
            let first = slot;
            resource[1] = 0xaaaa_aaaa;
            resource[13] = 0xbbbb_bbbb;
            create(null, &resource, &view_desc, handle);
            assert_eq!(slot, first);
            assert_eq!(
                view(handle),
                Some(View::Placed(unordered, expected, view_desc))
            );
            let mut other = resource;
            other[12] = 4;
            create(null, &other, &view_desc, handle);
            assert_ne!(slot, first);
        }
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// Entries of views no resource releases stay under their cap: the
    /// oldest go stale, the newest still name their views, entries are
    /// reused rather than added, and views of resources are never dropped.
    #[test]
    fn ownerless_entries_are_capped() {
        let mut views = Views::default();
        let placed = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let named = |views: &Views, words: [u32; 2], view: &View| {
            views.list.get(words[0] as usize).is_some_and(|(v, g)| *g == words[1] && v == view)
        };
        let words: Vec<[u32; 2]> = (0..10).map(|n| views.entry_kept(placed(n), 4)).collect();
        assert_eq!(views.index.len(), 4, "four kept");
        assert!(views.list.len() <= 5, "entries reused, not added: {}", views.list.len());
        for n in 0..6 {
            assert!(!named(&views, words[n], &placed(n as u32)), "entry {n} stale");
        }
        for n in 6..10 {
            assert!(named(&views, words[n], &placed(n as u32)), "entry {n} kept");
        }
        // The same view written again keeps its words.
        assert_eq!(views.entry_kept(placed(9), 4), words[9]);
        // A view of a resource is freed with the resource only.
        let shader = View::Shader(0x1234, None);
        let kept = views.entry_kept(shader.clone(), 4);
        for n in 10..40 {
            views.entry_kept(placed(n), 4);
        }
        assert!(named(&views, kept, &shader));
        assert!(views.list.len() <= 6);
        // 0 keeps them all.
        for n in 40..60 {
            views.entry_kept(placed(n), 0);
        }
        assert_eq!(views.index.len(), 1 + 4 + 20);
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn buffer_views_differing_in_padding_are_one_shape_and_offsets_stay_apart() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A raw buffer view of 17 dwords (format 0x27, raw flag), its
        // resource 0x1_0000 bytes wide; padding as a stack might leave it.
        let resource = |junk: u32, width: u32| -> [u32; 14] {
            [1, junk, 0, 0, width, 0, 1, 0x10001, 0, 1, 0, 1, 0, junk ^ 0x5a5a]
        };
        let view_desc = |junk: u32, first: u32, address: u64| -> [u32; 16] {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[0x27, 1, 0x1688, junk, first, 0, 17, 0, 1, junk.rotate_left(7)]);
            (d[10], d[11]) = (address as u32, (address >> 32) as u32);
            d[12] = 0x16;
            d
        };
        let base = 0xd_7771_0000u64;
        let kept: [u32; 14] = [1, 0, 0, 0, 0x1_0000, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut seen = Vec::new();
        for n in 0..500u32 {
            // Other padding every time, seven offsets into one ring.
            create_placed_srv(null, &resource(n.wrapping_mul(0x9e37_79b9), 0x1_0000), &view_desc(n.wrapping_mul(0x85eb_ca6b), n % 7, base), at);
            let Some(View::Placed(false, r, d)) = view(at) else { panic!("a placed view") };
            // Padding cleared; the first element and the address kept as given
            // (folding them is PORTSIDE_PLACED_FOLD=1, off: it swapped clothing).
            assert_eq!(u64::from(d[10]) | u64::from(d[11]) << 32, base);
            assert_eq!((d[4], d[5], d[6], r), (n % 7, 0, 17, kept));
            assert_eq!((r[1], r[13], d[3], d[9]), (0, 0, 0, 0));
            seen.push((r, d[..10].to_vec()));
        }
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 7, "one shape for each offset, whatever the padding");
    }

    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses; words 1 and
        // 13 are the description's padding, which placed views keep as zero.
        let resource: [u32; 14] = std::array::from_fn(|k| if k == 1 || k == 13 { 0 } else { 0x5ee0_0000 + k as u32 });
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        // (As views are kept: their padding cleared, `normal_placed`.)
        let kept = normal_placed(false, resource, desc).0;
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == kept,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == kept).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            let (r, d) = normal_placed(false, resource, desc);
            assert_eq!(view(at), Some(View::Placed(false, r, d)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        let (r, d) = normal_placed(true, resource, desc);
        assert_eq!(view(at), Some(View::Placed(true, r, d)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        let (r, d) = normal_placed(false, resource, desc);
        assert_eq!(view(at), Some(View::Placed(false, r, d)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    /// Lock-free `VIEW_SLAB` round-trips every `View` variant, matches
    /// `view_alive`, invalidates cleanly on `forget`, and handles concurrent
    /// readers/writers without torn reads.
    #[test]
    fn view_slab_round_trips_all_variants_and_forgets_concurrently() {
        let samples = [
            // Non-inline constant (>47-bit address forces table entry).
            View::Constant((1u64 << 48) + 0x100, 512),
            View::Shader(0x5555_0001, None),
            View::Shader(0x5555_0002, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
            View::Unordered(0x5555_0003, 0, None),
            View::Unordered(0x5555_0004, 0x5555_0005, Some([10, 9, 8, 7, 6, 5, 4, 3, 2, 1])),
            View::Sampler([11; 13]),
            View::ConsoleSampler(std::array::from_fn(|k| 100 + k as u32)),
            // Non-inline placed (>40-bit address forces table entry).
            View::Placed(true, std::array::from_fn(|k| 200 + k as u32), {
                let mut d = std::array::from_fn(|k| 300 + k as u32);
                d[10] = 0x1000;
                d[11] = 0x200;
                d
            }),
        ];
        let mut recs = Vec::new();
        for v in &samples {
            let [i, g] = words_for(v.clone());
            assert_eq!(g >> KIND_SHIFT, 0, "sample must use table entry");
            assert!(view_alive(i, g));
            assert_eq!(view_at(i, g).as_ref(), Some(v));
            recs.push((i, g, v.clone()));
        }
        // `view_alive` for inline CONSTANT is lock-free and true.
        if let Some([ci, cg]) = constant_words(0x1000, 256) {
            assert!(view_alive(ci, cg));
        }
        // Forgetting a resource invalidates its entry and records in `forgot_since`.
        #[cfg(windows)]
        let seq_before = forgot_seq();
        forget(0x5555_0002);
        assert!(!view_alive(recs[2].0, recs[2].1));
        assert_eq!(view_at(recs[2].0, recs[2].1), None);
        #[cfg(windows)]
        {
            let (seq_after, list) = forgot_since(seq_before).expect("within forgot log cap");
            assert!(seq_after > seq_before);
            assert!(list.contains(&0x5555_0002));
        }
        // Multi-threaded concurrent read + insert + forget stress test.
        let base = 0x5556_0000usize;
        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for iter in 0..200usize {
                        let r = base + t * 1024 + (iter % 16);
                        let desc = [iter as u32; 10];
                        let v = View::Shader(r, Some(desc));
                        let [i, g] = words_for(v.clone());
                        assert!(view_alive(i, g));
                        assert_eq!(view_at(i, g), Some(v));
                        if iter % 3 == 0 {
                            forget(r);
                            assert!(!view_alive(i, g));
                            assert_eq!(view_at(i, g), None);
                        }
                    }
                });
            }
        });
        for r in base..base + 4 * 1024 {
            forget(r);
        }
        for r in [0x5555_0001, 0x5555_0003, 0x5555_0004, 0x5555_0005] {
            forget(r);
        }
    }

    /// 4 KiB (128-slot) sub-page skip partitions a 64 KiB page cleanly: skips
    /// all-tabled sub-pages even when a single slot elsewhere on the page is
    /// non-tabled, and coalesces adjacent active sub-pages into single runs.
    #[cfg(windows)]
    #[test]
    fn subpage_skip_coalesces_active_runs_and_skips_4kib_chunks() {
        let base = 4096u32;
        let full_page = 2048u32;
        let mut runs = Vec::new();

        // Entire 64 KiB page tabled-empty -> zero active runs, all 2,048 skipped.
        let skipped = collect_active_subpage_runs(base, full_page, SYNC_SUBPAGE_SLOTS, &mut runs, |_, _| true);
        assert_eq!(skipped, 2048);
        assert!(runs.is_empty());

        // Single non-tabled slot in sub-page 7 -> 15 of 16 sub-pages (1,920 slots) skipped,
        // only 128-slot (4 KiB) sub-page 7 stays active.
        let hot_slot = base + 7 * SYNC_SUBPAGE_SLOTS + 13;
        let skipped = collect_active_subpage_runs(base, full_page, SYNC_SUBPAGE_SLOTS, &mut runs, |sub_first, sub_len| {
            !(sub_first..sub_first + sub_len).contains(&hot_slot)
        });
        assert_eq!(skipped, 1920);
        assert_eq!(runs, vec![(base + 7 * SYNC_SUBPAGE_SLOTS, SYNC_SUBPAGE_SLOTS)]);

        // Multiple active sub-pages coalesce when adjacent and split across skipped gaps.
        let active_subpages = [2u32, 3, 4, 14, 15];
        let skipped = collect_active_subpage_runs(base, full_page, SYNC_SUBPAGE_SLOTS, &mut runs, |sub_first, _| {
            let sub_idx = (sub_first - base) / SYNC_SUBPAGE_SLOTS;
            !active_subpages.contains(&sub_idx)
        });
        assert_eq!(skipped, 11 * u64::from(SYNC_SUBPAGE_SLOTS));
        assert_eq!(
            runs,
            vec![
                (base + 2 * SYNC_SUBPAGE_SLOTS, 3 * SYNC_SUBPAGE_SLOTS),
                (base + 14 * SYNC_SUBPAGE_SLOTS, 2 * SYNC_SUBPAGE_SLOTS),
            ]
        );

        // Zero sub-pages skipped -> coalesces into a single full-page run.
        let skipped = collect_active_subpage_runs(base, full_page, SYNC_SUBPAGE_SLOTS, &mut runs, |_, _| false);
        assert_eq!(skipped, 0);
        assert_eq!(runs, vec![(base, full_page)]);

        // Non-multiple-of-128 tail handles the remainder chunk without truncation.
        let skipped = collect_active_subpage_runs(base, 300, SYNC_SUBPAGE_SLOTS, &mut runs, |sub_first, _| {
            sub_first == base + SYNC_SUBPAGE_SLOTS
        });
        assert_eq!(skipped, u64::from(SYNC_SUBPAGE_SLOTS));
        assert_eq!(runs, vec![(base, SYNC_SUBPAGE_SLOTS), (base + 2 * SYNC_SUBPAGE_SLOTS, 44)]);

        // Empty span is a no-op.
        let skipped = collect_active_subpage_runs(base, 0, SYNC_SUBPAGE_SLOTS, &mut runs, |_, _| {
            panic!("empty span must not invoke predicate")
        });
        assert_eq!(skipped, 0);
        assert!(runs.is_empty());
    }

    /// `wait_sync_round` takes a 0-lock `Acquire` fast-path when `DONE_ROUND`
    /// already reached `mine`, sees `Release`-published writes on spin wakeup,
    /// and cleanly falls back to `Condvar::wait` for longer waits.
    #[cfg(windows)]
    #[test]
    fn done_round_fast_path_avoids_mutex_and_wakes_via_spin_and_condvar() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Condvar, Mutex};

        let done = Arc::new(AtomicU64::new(5));
        let rounds = Arc::new((Mutex::new((5u64, 5u64, 5u64)), Condvar::new()));

        // Fast-path test: hold `rounds.0` on THIS thread. Taking the mutex inside
        // `wait_sync_round` would deadlock, proving 0 mutex locks are taken.
        {
            let _held = rounds.0.lock().unwrap();
            assert_eq!(wait_sync_round(5, &done, &rounds), 0);
            assert_eq!(wait_sync_round(3, &done, &rounds), 0);
        }

        // Spin + Release/Acquire visibility test.
        let payload = Arc::new(AtomicU64::new(0));
        let (d2, r2, p2) = (done.clone(), rounds.clone(), payload.clone());
        let t1 = std::thread::spawn(move || {
            p2.store(0xCAFE_BABE, Ordering::Relaxed);
            let mut g = r2.0.lock().unwrap();
            g.2 = 9;
            d2.store(9, Ordering::Release);
            drop(g);
            r2.1.notify_all();
        });
        let _ = wait_sync_round(9, &done, &rounds);
        assert_eq!(payload.load(Ordering::Relaxed), 0xCAFE_BABE);
        t1.join().unwrap();

        // Condvar fallback test (sleep well past 200 spin iterations).
        let (d3, r3, p3) = (done.clone(), rounds.clone(), payload.clone());
        let t2 = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            p3.store(0xDEAD_BEEF, Ordering::Relaxed);
            let mut g = r3.0.lock().unwrap();
            g.2 = 12;
            d3.store(12, Ordering::Release);
            drop(g);
            r3.1.notify_all();
        });
        let _ = wait_sync_round(12, &done, &rounds);
        assert_eq!(payload.load(Ordering::Relaxed), 0xDEAD_BEEF);
        t2.join().unwrap();
    }

    /// Reusable `SyncSlot` array collects per-job outputs across `each_view`
    /// without per-chunk mutexes and cleanly resets while retaining capacity.
    #[cfg(windows)]
    #[test]
    fn sync_slots_collect_disjoint_jobs_in_parallel() {
        let jobs = 32usize;
        let mut storage: Vec<SyncSlot> = (0..jobs).map(|_| SyncSlot::default()).collect();
        for round in 1..=2u64 {
            for slot in &mut storage {
                slot.0.get_mut().clear();
            }
            {
                let slots = SyncSlots(&storage);
                crate::land::each_view(true, jobs, &|n| {
                    // SAFETY: `each_view` visits each `n` in `0..jobs` at most once.
                    unsafe {
                        slots.with_slot_mut(n, |out| {
                            out.pages = 1;
                            out.looked = (n as u64 + 1) * round;
                            out.wait.push(n as u32);
                        });
                    }
                });
            }
            let total_pages: u64 = storage.iter_mut().map(|s| s.0.get_mut().pages).sum();
            let total_looked: u64 = storage.iter_mut().map(|s| s.0.get_mut().looked).sum();
            let mut waited: Vec<u32> = storage
                .iter_mut()
                .flat_map(|s| s.0.get_mut().wait.iter().copied())
                .collect();
            waited.sort_unstable();
            assert_eq!(total_pages, jobs as u64);
            assert_eq!(total_looked, ((jobs * (jobs + 1)) as u64 / 2) * round);
            assert_eq!(waited, (0..jobs as u32).collect::<Vec<_>>());
        }
    }
}
