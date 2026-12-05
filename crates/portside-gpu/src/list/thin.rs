//! List calls that only write down their arguments (`PORTSIDE_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.
//!
//! When translation begins: a list small enough to be joined with its
//! neighbours of the submission onto one host list (`PORTSIDE_COALESCE_LISTS`)
//! is kept until it is submitted, since only then is it known which lists it
//! goes with; one that grew past [`COALESCE_MAX_WORDS`] is handed over while
//! the title still records. With `PORTSIDE_THIN_AT_CLOSE=1` ([`at_close`]) a
//! list is handed over whole at its Close instead, onto a host list of its
//! own, so that it is translated (mostly) by the time the title submits it:
//! the title records a frame's lists and submits them in a burst at the end,
//! and the translations behind the submissions ran meanwhile with the card
//! idle. Nothing a translation needs is known only at the submission: the
//! host list's engine is the list's type (not the queue's), the order of the
//! lists and the queue are the line's ([`submitted`] gives the recordings in
//! the submission's order whatever their translation's), and textures'
//! states and what title memory the card reads are settled when the
//! submission is prepared. A list submitted twice without a reset runs once
//! and one never submitted is let go of, as with streams handed over before.
//! What differs from translating at the submission: what the translation
//! itself reads of title memory (a draw's tables' records, a few constants)
//! is read as it is at the Close, not at the submit (still later than at the
//! call, where lists without `PORTSIDE_THIN` read it); a list closed and then
//! reset or released unsubmitted may have been translated (and its slots
//! made) all the same; and such lists are no longer joined with others.
//! Lists with work of ours in them ([`put_external`]) stay at the submit.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream chunk rolls over (or hands over when streaming).
const CHUNK: usize = 4096;

/// Maximum recorded `u64` words combined into one coalesced batch so large
/// submissions (e.g. 88 lists) stay parallel across multiple `portside-list`
/// workers.
const COALESCE_MAX_WORDS: usize = 65_536;

/// Bit flags tracked branchlessly on [`Front::op_flags`] per recorded op.
const FLAG_GPU: u8 = 1 << 0;
const FLAG_CPU: u8 = 1 << 1;
const FLAG_WAIT: u8 = 1 << 2;
const FLAG_SEAL_AFTER: u8 = 1 << 3;
const FLAG_WRITE_VALUE: u8 = 1 << 4;
const FLAG_OWNED_BOX: u8 = 1 << 5;
/// Work of ours (`EXTERNAL`): such a list is translated at its submission
/// even with [`at_close`].
const FLAG_EXTERNAL: u8 = 1 << 6;

/// Whether list calls are only written down (`PORTSIDE_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_THIN").is_some_and(|v| v == "1"))
}

/// Whether pure state-only recordings (zero GPU work and zero CPU-side side
/// effects) are dropped early at submission (`PORTSIDE_THIN_DROP_EMPTY`,
/// default ON; `0` disables).
fn drop_empty_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_THIN_DROP_EMPTY").is_none_or(|v| v != "0"))
}

/// Whether consecutive non-empty title recordings within one submission are
/// replayed onto a single host command list (`PORTSIDE_COALESCE_LISTS`,
/// default ON; `0` disables).
fn coalesce_lists_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_COALESCE_LISTS").is_none_or(|v| v != "0"))
}

/// Maximum number of non-empty title recordings coalesced into one host
/// command list (`PORTSIDE_COALESCE_MAX_LISTS`, default `16`).
fn coalesce_max_lists() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("PORTSIDE_COALESCE_MAX_LISTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16)
            .max(1)
    })
}

/// Whether per-list GPU timing is enabled (`PORTSIDE_GPU_TIMING`), which
/// requires keeping each title list on its own host list.
fn gpu_timing_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("PORTSIDE_GPU_TIMING"))
}

/// Effective coalescing limit per batch: `1` when coalescing is disabled or
/// `PORTSIDE_GPU_TIMING` is active.
#[inline]
fn effective_max_lists() -> usize {
    if !coalesce_lists_on() || gpu_timing_on() {
        1
    } else {
        coalesce_max_lists()
    }
}

/// Whether a list's translation begins at its Close, on a host list of its
/// own, rather than at its submission (`PORTSIDE_THIN_AT_CLOSE=1`; off by
/// default), and from how many recorded words on
/// (`PORTSIDE_THIN_AT_CLOSE_WORDS=<n>`, default `0`: every list; smaller ones
/// stay to be joined at the submission as before): `None` when off. Lists
/// with work of ours in them, and pure state-only ones that are dropped at
/// the submission, are left to it. What changes, and why it is all right,
/// is in the module's documentation. Read once.
fn at_close() -> Option<usize> {
    static AT: OnceLock<Option<usize>> = OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var_os("PORTSIDE_THIN_AT_CLOSE")
            .is_some_and(|v| v == "1")
            .then(|| {
                std::env::var("PORTSIDE_THIN_AT_CLOSE_WORDS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0)
            })
    })
}

/// Whether a list closed with `op_flags` and `total_words` recorded words
/// is handed over to be translated at its Close: when coalescing is off
/// (`max_lists == 1`, as before), or with `at_close` (the fewest words) for a
/// list without work of ours; never a pure state-only list that `drop_empty`
/// drops at the submission.
fn begins_at_close(
    op_flags: u8,
    total_words: usize,
    drop_empty: bool,
    max_lists: usize,
    at_close: Option<usize>,
) -> bool {
    if drop_empty && op_flags & (FLAG_GPU | FLAG_CPU) == 0 {
        return false;
    }
    if max_lists == 1 {
        return true;
    }
    at_close.is_some_and(|fewest| op_flags & FLAG_EXTERNAL == 0 && total_words >= fewest)
}

/// Mirrors `list::value_written`'s `PORTSIDE_CUT_WRITES=1` switch (off by
/// default): when set, seal coalesced batches after `WRITE32`/`WRITE64`.
fn cut_writes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_CUT_WRITES").is_some_and(|v| v == "1"))
}

/// Drops any owned heap boxes (`UPLOAD`, `EXTERNAL`) embedded in an unrun word
/// stream so abandoned or discarded recordings never leak memory.
fn drop_owned_boxes(stream: &[u64]) {
    let mut i = 0;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let next = i + 1 + len;
        if next > stream.len() {
            break;
        }
        if op == UPLOAD && len >= 1 {
            // SAFETY: created by `allocate_upload` via `Box::into_raw`, owned exclusively here.
            let _ = unsafe { Box::from_raw(stream[i + 1] as *mut Upload) };
        } else if op == EXTERNAL && len >= 1 {
            // SAFETY: created by `put_external` via `Box::into_raw`, owned exclusively here.
            let _ = unsafe { Box::from_raw(stream[i + 1] as *mut super::External) };
        }
        i = next;
    }
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    /// Completed `CHUNK`-sized word buffers kept locally until either eager
    /// streaming begins or `submitted()` coalesces them into a batch.
    buffered: Vec<Vec<u64>>,
    words: Vec<u64>,
    kind: u32,
    initial_pipeline: usize,
    total_words: usize,
    op_flags: u8,
    active: bool,
    streamed: bool,
    closed: bool,
    submitted: bool,
    /// Temporary per-call marker used inside [`submitted`] to detect duplicate
    /// title list pointers in a single `ExecuteCommandLists` slice in O(1).
    in_submit: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    #[inline]
    fn is_open(&self) -> bool {
        !self.closed && (self.active || self.recording.is_some())
    }

    #[inline]
    fn has_gpu_op(&self) -> bool {
        (self.op_flags & FLAG_GPU) != 0
    }

    #[inline]
    fn has_cpu_op(&self) -> bool {
        (self.op_flags & FLAG_CPU) != 0
    }

    #[inline]
    fn is_pure_empty(&self) -> bool {
        !self.has_gpu_op() && !self.has_cpu_op()
    }

    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        if (self.op_flags & FLAG_OWNED_BOX) != 0 {
            for chunk in &self.buffered {
                drop_owned_boxes(chunk);
            }
            drop_owned_boxes(&self.words);
        }
        if !self.buffered.is_empty() {
            give_back(std::mem::take(&mut self.buffered));
        }
        self.words.clear();
        self.active = false;
        self.streamed = false;
        self.op_flags = 0;
        self.total_words = 0;
        self.initial_pipeline = 0;
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.kind = kind;
        self.initial_pipeline = pipeline as usize;
        self.active = true;
        self.streamed = false;
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if !self.is_open() {
            return;
        }
        self.op_flags |= op_flags(op);
        let added = 1 + args.len();
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        self.total_words += added;
        if self.words.len() >= CHUNK {
            self.on_chunk_full();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if !self.is_open() {
            return;
        }
        self.op_flags |= op_flags(op);
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let added = self.words.len() - at;
        let len = (added - 1) as u64;
        self.words[at] = op | len << 16;
        self.total_words += added;
        if self.words.len() >= CHUNK {
            self.on_chunk_full();
        }
    }

    fn on_chunk_full(&mut self) {
        if self.streamed {
            self.hand_over();
            return;
        }
        if !self.active && self.recording.is_some() {
            // Legacy test harness that populated `recording` directly without `begin()`.
            self.streamed = true;
            self.hand_over();
            return;
        }
        let should_stream = WORKERS_STARTED.load(Acquire)
            && (!drop_empty_on() || !self.is_pure_empty())
            && (effective_max_lists() == 1 || self.total_words >= COALESCE_MAX_WORDS);
        if should_stream {
            self.promote_to_streamed();
        } else {
            let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
            let words = std::mem::replace(&mut self.words, fresh);
            self.buffered.push(words);
        }
    }

    /// Promotes a buffered recording to an eagerly-streamed standalone
    /// [`Recording`] and schedules all buffered chunks on [`READY`].
    fn promote_to_streamed(&mut self) {
        let rec = self
            .recording
            .get_or_insert_with(|| Arc::new(Recording::new(self.kind)))
            .clone();
        self.streamed = true;
        let tail = if !self.words.is_empty() {
            let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
            Some(std::mem::replace(&mut self.words, fresh))
        } else {
            None
        };
        let mut chunks_added = 0u64;
        let schedule = {
            let mut inner = held(&rec.inner);
            for chunk in self.buffered.drain(..) {
                if !chunk.is_empty() {
                    inner.chunks.push_back(chunk);
                    chunks_added += 1;
                }
            }
            if let Some(words) = tail {
                inner.chunks.push_back(words);
                chunks_added += 1;
            }
            chunks_added > 0 && !std::mem::replace(&mut inner.scheduled, true)
        };
        if chunks_added > 0 {
            CHUNKS.fetch_add(chunks_added, Relaxed);
        }
        if schedule {
            held(&READY).push_back(rec);
            WORK.notify_one();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        // When coalescing is disabled (`effective_max_lists() == 1`), or with
        // `PORTSIDE_THIN_AT_CLOSE=1`, and worker threads are running, stream
        // non-empty closed lists immediately so translation overlaps with
        // title recording before submission. Pure-empty lists (under
        // `drop_empty_on()`), lists with work of ours under the switch, and
        // coalescable lists stay buffered locally until `submitted()`.
        let now = WORKERS_STARTED.load(Acquire)
            && begins_at_close(
                self.op_flags,
                self.total_words,
                drop_empty_on(),
                effective_max_lists(),
                at_close(),
            );
        self.close_with(now);
    }

    /// [`Self::close`], the recording handed over to be translated now if
    /// `now` (and it was begun), else kept for [`submitted`].
    fn close_with(&mut self, now: bool) {
        if self.closed {
            return;
        }
        if self.streamed {
            self.put(CLOSE, &[]);
            self.closed = true;
            self.hand_over();
            return;
        }
        self.closed = true;
        if self.active && now {
            self.hand_over_at_close();
        }
    }

    /// Hands the whole of a closed, buffered recording over to be translated
    /// now, as one stream ending in its `CLOSE`, onto a host list of its own.
    fn hand_over_at_close(&mut self) {
        self.words.push(CLOSE);
        self.total_words += 1;
        self.promote_to_streamed();
        AT_CLOSE.fetch_add(1, Relaxed);
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
static WORKERS_STARTED: AtomicBool = AtomicBool::new(false);
/// Lists of ours nobody uses, closed, split by host list engine:
/// `[0]` = DIRECT (`D3D12_COMMAND_LIST_TYPE_DIRECT`),
/// `[1]` = COMPUTE (`D3D12_COMMAND_LIST_TYPE_COMPUTE`, used only when
/// `PORTSIDE_ASYNC_QUEUE=1` / `real`).
static BACKS: [Mutex<Vec<usize>>; 2] = [const { Mutex::new(Vec::new()) }; 2];
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Early-drop and coalescing counters since the last frame-rate line.
static DROPPED_EMPTY: AtomicU64 = AtomicU64::new(0);
static COALESCED_IN: AtomicU64 = AtomicU64::new(0);
static COALESCED_OUT: AtomicU64 = AtomicU64::new(0);
/// Recordings handed over whole at their Close since the last frame-rate line.
static AT_CLOSE: AtomicU64 = AtomicU64::new(0);

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording (or coalesced batch of recordings) of title lists: what was
/// written of it and not translated yet, and the host list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
    /// Per-recording cached descriptor views so chunk migration across workers
    /// never wipes `ListViews::made`.
    views: Option<crate::descriptor::host::ListViews>,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
        }
    }

    fn new_batch(kind: u32, chunks: VecDeque<Vec<u64>>) -> Self {
        Recording {
            kind,
            inner: Mutex::new(Inner {
                chunks,
                scheduled: true,
                ..Inner::default()
            }),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self) {
        let mut views: Option<crate::descriptor::host::ListViews> = None;
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    if let Some(v) = views.take() {
                        inner.views = Some(v);
                    }
                    inner.scheduled = false;
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                if views.is_none() {
                    views = inner.views.take().or_else(|| {
                        crate::descriptor::host::list_views()
                            .then(crate::descriptor::host::take_list_views)
                            .flatten()
                    });
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            // Views the title's threads wrote before these calls and left to
            // the slots' locks (`PORTSIDE_MIRROR_OWE=1`): made before the
            // calls that may read them are.
            crate::descriptor::settle_owed();
            let (calls, closed) = crate::descriptor::host::with_list_views(&mut views, || {
                translate(back, &chunk, || self.abandoned.load(Acquire))
            });
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let finished = inner.chunks.is_empty();
                if finished {
                    inner.scheduled = false;
                }
                let kept = std::mem::take(&mut inner.kept);
                let done_views = views.take().or_else(|| inner.views.take());
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                if let Some(v) = done_views {
                    crate::descriptor::host::give_list_views(v);
                }
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
                if finished {
                    return;
                }
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(views) = inner.views.take() {
            crate::descriptor::host::give_list_views(views);
        }
        // Only untranslated chunks can still hold unconsumed `UPLOAD`/`EXTERNAL` boxes.
        for chunk in &inner.chunks {
            drop_owned_boxes(chunk);
        }
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            // SAFETY: `inner.back` is a `List` owned exclusively by this
            // recording until pushed back into its matching engine pool.
            let kind = unsafe { (*(inner.back as *const List)).kind };
            let slot = back_slot(kind);
            held(&BACKS[slot]).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 512 && s.capacity() <= 8 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// Pool slot in [`BACKS`] for a list of title type `kind`: `1` (compute) only
/// when `two_queues::real()` is enabled and `kind == COMPUTE`, else `0`
/// (direct). Keeps `DIRECT` and `COMPUTE` host command lists strictly separate.
#[inline]
fn back_slot_for(kind: u32, real: bool) -> usize {
    usize::from(kind == crate::host::two_queues::COMPUTE && real)
}

#[inline]
fn back_slot(kind: u32) -> usize {
    back_slot_for(kind, crate::host::two_queues::real())
}

/// Engine identity for batch partitioning: keeps `COMPUTE` and `DIRECT`
/// recordings strictly separated across coalesced batches.
#[inline]
fn batch_engine(kind: u32) -> u8 {
    u8::from(kind == crate::host::two_queues::COMPUTE)
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    let slot = back_slot(kind);
    if let Some(back) = held(&BACKS[slot]).pop() {
        // SAFETY: a list of ours nobody uses, from the matching engine pool.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

/// Number of `portside-list` workers kept on fast/default P-cores before
/// overflow workers span all cores (`keep_on_all_cores`) on hybrid CPUs so
/// straggler chunks can finish on free P-cores instead of dragging tail
/// latency on E-cores.
const FAST_WORKERS: usize = 6;

/// Default `PORTSIDE_THIN` worker count when `PORTSIDE_THIN_THREADS` is unset:
/// 14 on high-core hybrid CPUs (`available_parallelism >= 20`, e.g. i9-13900K's
/// 8P+16E = 32T), else 8.
fn default_threads(parallelism: usize, hybrid: bool) -> usize {
    if parallelism >= 20 && hybrid { 14 } else { 8 }
}

fn start() {
    let default = default_threads(
        std::thread::available_parallelism().map_or(8, usize::from),
        crate::cores::is_hybrid(),
    );
    let threads = std::env::var("PORTSIDE_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
        .clamp(1, 32);
    // `PORTSIDE_THIN_FAST=<n>`: how many of them stay on the fast cores (default [`FAST_WORKERS`]).
    let fast_workers = std::env::var("PORTSIDE_THIN_FAST")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(FAST_WORKERS);
    WORKERS_STARTED.store(true, Release);
    for i in 0..threads {
        let worker = move || {
            if i < fast_workers {
                crate::cores::keep_many_on_fast_cores("portside-list");
            } else {
                crate::cores::keep_on_all_cores("portside-list-all");
            }
            // `PORTSIDE_LIST_PRIORITY=below|lowest`: these threads under normal priority, so the
            // title's job threads take the P-cores first while both are ready (unset: normal).
            #[cfg(windows)]
            {
                static PRIORITY: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
                let p = *PRIORITY.get_or_init(|| match std::env::var("PORTSIDE_LIST_PRIORITY").as_deref() {
                    Ok("below") => windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
                    Ok("lowest") => windows_sys::Win32::System::Threading::THREAD_PRIORITY_LOWEST,
                    _ => 0,
                });
                if p != 0 {
                    // SAFETY: this thread's own priority.
                    unsafe {
                        windows_sys::Win32::System::Threading::SetThreadPriority(
                            windows_sys::Win32::System::Threading::GetCurrentThread(),
                            p,
                        )
                    };
                }
            }
            crate::queue::no_drain_here();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("portside-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(
        threads,
        fast = threads.min(FAST_WORKERS),
        all_cores = threads.saturating_sub(FAST_WORKERS),
        drop_empty = drop_empty_on(),
        coalesce_max_lists = effective_max_lists(),
        coalesce_max_words = COALESCE_MAX_WORDS,
        "list calls are written down and translated by threads of ours (PORTSIDE_THIN=1)"
    );
}

/// Summary of one non-empty submitted recording used by [`partition_batches`].
#[derive(Clone, Copy, Debug)]
struct BatchItem {
    /// Engine slot (`0` = direct, `1` = compute) — batches never mix engines.
    engine: u8,
    /// Number of recorded `u64` words in this recording.
    words: usize,
    /// Bitmask of `FLAG_*` accumulated for this recording.
    op_flags: u8,
    /// True when the recording already started eager streaming on its own
    /// standalone [`Recording`] and cannot merge with neighbors.
    standalone: bool,
}

/// Partitioning policy for [`partition_batches`].
#[derive(Clone, Copy, Debug)]
struct BatchPolicy {
    max_lists: usize,
    max_words: usize,
    seal_after_write: bool,
}

/// Partitions non-empty submission items into contiguous ranges `start..end`,
/// each replayed onto one shared [`HostList`].
fn partition_batches(items: &[BatchItem], policy: BatchPolicy) -> Vec<std::ops::Range<usize>> {
    let max_lists = policy.max_lists.max(1);
    let mut batches = Vec::with_capacity(items.len().div_ceil(max_lists).max(1));
    let mut open: Option<(usize, usize, usize, u8)> = None; // (start, count, words, engine)

    for (idx, &item) in items.iter().enumerate() {
        if item.standalone {
            if let Some((start, ..)) = open.take() {
                batches.push(start..idx);
            }
            batches.push(idx..idx + 1);
            continue;
        }
        let seal_before = (item.op_flags & FLAG_WAIT) != 0;
        let seal_after = (item.op_flags & FLAG_SEAL_AFTER) != 0
            || (policy.seal_after_write && (item.op_flags & FLAG_WRITE_VALUE) != 0);

        if let Some((start, count, words, engine)) = open {
            let can_join = !seal_before
                && engine == item.engine
                && count < max_lists
                && words.saturating_add(item.words) <= policy.max_words;
            if !can_join {
                batches.push(start..idx);
                open = None;
            }
        }

        let (start, count, words, engine) = match open {
            Some((start, count, words, engine)) => {
                (start, count + 1, words.saturating_add(item.words), engine)
            }
            None => (idx, 1, item.words, item.engine),
        };

        if seal_after || count >= max_lists || words >= policy.max_words {
            batches.push(start..idx + 1);
            open = None;
        } else {
            open = Some((start, count, words, engine));
        }
    }

    if let Some((start, ..)) = open {
        batches.push(start..items.len());
    }
    batches
}

/// Appends a buffered recording from `front` into a coalesced batch's chunk
/// queue, patching its leading `RESET` to `CONTINUE_RESET` when
/// `is_continuation` is true so host D3D12 state caches carry across lists.
fn append_front_to_batch(
    front: &mut Front,
    is_continuation: bool,
    chunks: &mut VecDeque<Vec<u64>>,
    tail: &mut Option<Vec<u64>>,
) {
    let mut patched = !is_continuation;
    if is_continuation {
        let first_word = if let Some(first_chunk) = front.buffered.first_mut() {
            first_chunk.first_mut()
        } else {
            front.words.first_mut()
        };
        if let Some(word) = first_word
            && (*word & 0xffff) == RESET
        {
            *word = CONTINUE_RESET | (*word & !0xffff);
            patched = true;
        }
    }
    if !patched {
        // Defensive fallback if a synthetic recording had no leading `RESET`.
        let buf = tail.get_or_insert_with(|| {
            held(&WORDS)
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(CHUNK + 256))
        });
        if buf.len() + 2 > CHUNK {
            let fresh = held(&WORDS)
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
            let flushed = std::mem::replace(buf, fresh);
            chunks.push_back(flushed);
        }
        buf.push(CONTINUE_RESET | (1u64 << 16));
        buf.push(front.initial_pipeline as u64);
    }
    if !front.buffered.is_empty() {
        if let Some(flushed) = tail.take()
            && !flushed.is_empty()
        {
            chunks.push_back(flushed);
        }
        for chunk in front.buffered.drain(..) {
            if !chunk.is_empty() {
                chunks.push_back(chunk);
            }
        }
    }
    if !front.words.is_empty() {
        if let Some(buf) = tail.as_mut()
            && buf.len() + front.words.len() <= CHUNK
        {
            buf.extend_from_slice(&front.words);
            front.words.clear();
        } else if tail.is_none() && front.words.len() <= CHUNK / 2 {
            let mut buf = held(&WORDS)
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
            buf.extend_from_slice(&front.words);
            front.words.clear();
            *tail = Some(buf);
        } else {
            if let Some(flushed) = tail.take()
                && !flushed.is_empty()
            {
                chunks.push_back(flushed);
            }
            let words = std::mem::take(&mut front.words);
            chunks.push_back(words);
        }
    }
    front.submitted = true;
    front.active = false;
    front.streamed = false;
    front.op_flags = 0;
    front.total_words = 0;
}

/// Flushes any packed tail buffer and appends the single terminal `CLOSE` op
/// for a coalesced batch.
fn finish_batch_chunks(chunks: &mut VecDeque<Vec<u64>>, tail: &mut Option<Vec<u64>>) {
    if let Some(flushed) = tail.take()
        && !flushed.is_empty()
    {
        chunks.push_back(flushed);
    }
    if let Some(last) = chunks.back_mut() {
        last.push(CLOSE);
    } else {
        let mut one = held(&WORDS)
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        one.push(CLOSE);
        chunks.push_back(one);
    }
}

/// Discards a pure-empty buffered recording in place without waking workers or
/// allocating a `Recording` / `HostList`.
fn drop_pure_empty(front: &mut Front) {
    if !front.buffered.is_empty() {
        give_back(std::mem::take(&mut front.buffered));
    }
    front.words.clear();
    front.recording = None;
    front.submitted = true;
    front.active = false;
    front.streamed = false;
    front.op_flags = 0;
    front.total_words = 0;
    DROPPED_EMPTY.fetch_add(1, Relaxed);
}

/// Schedules newly-built batch recordings onto [`READY`] under one lock
/// acquisition and wakes up to `batches.len()` workers.
fn schedule_batches(batches: Vec<Arc<Recording>>) {
    let pushed = batches.len();
    if pushed == 0 {
        return;
    }
    {
        let mut ready = held(&READY);
        ready.extend(batches);
    }
    for _ in 0..pushed.min(32) {
        WORK.notify_one();
    }
}

/// RAII guard clearing [`Front::in_submit`] across `lists` on exit.
struct ClearInSubmit<'a>(&'a [This]);
impl Drop for ClearInSubmit<'_> {
    fn drop(&mut self) {
        for &l in self.0 {
            if !l.is_null() {
                // SAFETY: the title passes its lists, which nobody records into now.
                unsafe { (*l.cast_mut().cast::<List>()).thin.in_submit = false };
            }
        }
    }
}

/// Uncoalesced fallback when a single `ExecuteCommandLists` slice names the
/// same title list pointer more than once: each unique non-empty list gets its
/// own standalone [`Recording`] and duplicate entries share its `Arc` so
/// `list::detach` replays it in exact `order`.
fn submitted_with_duplicates(lists: &[This], drop_empty: bool) -> Arc<[Arc<Recording>]> {
    let mut out: Vec<Arc<Recording>> = Vec::with_capacity(lists.len());
    let mut to_schedule: Vec<Arc<Recording>> = Vec::new();
    let mut non_empty_in = 0u64;
    for &l in lists {
        if l.is_null() {
            continue;
        }
        // SAFETY: the title passes its lists, which nobody records into now.
        let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
        front.close();
        if front.submitted {
            if let Some(rec) = &front.recording {
                out.push(rec.clone());
            }
            continue;
        }
        if !front.active && front.recording.is_none() {
            continue;
        }
        if front.streamed {
            front.submitted = true;
            front.active = false;
            front.streamed = false;
            front.op_flags = 0;
            front.total_words = 0;
            if let Some(rec) = front.recording.clone() {
                non_empty_in += 1;
                out.push(rec);
            }
            continue;
        }
        if drop_empty && front.is_pure_empty() {
            drop_pure_empty(front);
            continue;
        }
        let kind = front.kind;
        let mut chunks = VecDeque::new();
        let mut tail = None;
        append_front_to_batch(front, false, &mut chunks, &mut tail);
        finish_batch_chunks(&mut chunks, &mut tail);
        CHUNKS.fetch_add(chunks.len() as u64, Relaxed);
        let rec = Arc::new(Recording::new_batch(kind, chunks));
        front.recording = Some(rec.clone());
        non_empty_in += 1;
        to_schedule.push(rec.clone());
        out.push(rec);
    }
    // Clear cached handles so a subsequent submission without `Reset` runs empty.
    for &l in lists {
        if !l.is_null() {
            // SAFETY: the title passes its lists, which nobody records into now.
            unsafe { (*l.cast_mut().cast::<List>()).thin.recording = None };
        }
    }
    if non_empty_in > 0 {
        COALESCED_IN.fetch_add(non_empty_in, Relaxed);
        COALESCED_OUT.fetch_add(out.len() as u64, Relaxed);
    }
    schedule_batches(to_schedule);
    Arc::from(out)
}

/// The recordings of submitted lists, in order: unbegun lists and pure-empty
/// state-only lists (when `PORTSIDE_THIN_DROP_EMPTY` is enabled) are dropped
/// immediately, and consecutive non-empty lists are coalesced into shared host
/// command lists when `PORTSIDE_COALESCE_LISTS` is enabled.
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    if lists.is_empty() {
        return Arc::from(Vec::new());
    }
    let drop_empty = drop_empty_on();
    let _clear_in_submit = ClearInSubmit(lists);
    let mut has_dup = false;
    for &l in lists {
        if l.is_null() {
            continue;
        }
        // SAFETY: the title passes its lists, which nobody records into now.
        let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
        if front.in_submit {
            has_dup = true;
        } else {
            front.in_submit = true;
        }
    }
    if has_dup {
        return submitted_with_duplicates(lists, drop_empty);
    }

    let mut candidates: Vec<This> = Vec::with_capacity(lists.len().min(64));
    let mut items: Vec<BatchItem> = Vec::with_capacity(lists.len().min(64));
    for &l in lists {
        if l.is_null() {
            continue;
        }
        // SAFETY: the title passes its lists, which nobody records into now.
        let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
        front.close();
        if front.submitted || (!front.active && front.recording.is_none()) {
            continue;
        }
        if front.streamed {
            candidates.push(l);
            items.push(BatchItem {
                engine: batch_engine(front.kind),
                words: front.total_words,
                op_flags: front.op_flags,
                standalone: true,
            });
            continue;
        }
        if drop_empty && front.is_pure_empty() {
            drop_pure_empty(front);
            continue;
        }
        candidates.push(l);
        items.push(BatchItem {
            engine: batch_engine(front.kind),
            words: front.total_words,
            op_flags: front.op_flags,
            standalone: false,
        });
    }

    if candidates.is_empty() {
        return Arc::from(Vec::new());
    }

    let policy = BatchPolicy {
        max_lists: effective_max_lists(),
        max_words: COALESCE_MAX_WORDS,
        seal_after_write: cut_writes_on(),
    };
    let ranges = partition_batches(&items, policy);
    let mut out: Vec<Arc<Recording>> = Vec::with_capacity(ranges.len());
    let mut to_schedule: Vec<Arc<Recording>> = Vec::with_capacity(ranges.len());

    for range in ranges {
        if range.len() == 1 && items[range.start].standalone {
            let l = candidates[range.start];
            // SAFETY: unique non-null title list in this submission.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.submitted = true;
            front.active = false;
            front.streamed = false;
            front.op_flags = 0;
            front.total_words = 0;
            if let Some(rec) = front.recording.take() {
                out.push(rec);
            }
            continue;
        }
        let first = candidates[range.start];
        // SAFETY: unique non-null title list in this submission.
        let kind = unsafe { (*first.cast::<List>()).thin.kind };
        let mut chunks = VecDeque::new();
        let mut tail = None;
        for (pos, &l) in candidates[range].iter().enumerate() {
            // SAFETY: unique non-null title list in this submission.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            append_front_to_batch(front, pos > 0, &mut chunks, &mut tail);
            front.recording = None;
        }
        finish_batch_chunks(&mut chunks, &mut tail);
        CHUNKS.fetch_add(chunks.len() as u64, Relaxed);
        let rec = Arc::new(Recording::new_batch(kind, chunks));
        to_schedule.push(rec.clone());
        out.push(rec);
    }

    COALESCED_IN.fetch_add(candidates.len() as u64, Relaxed);
    COALESCED_OUT.fetch_add(out.len() as u64, Relaxed);
    schedule_batches(to_schedule);
    Arc::from(out)
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    let dropped = DROPPED_EMPTY.swap(0, Relaxed) as f64 / frames;
    let coal_in = COALESCED_IN.swap(0, Relaxed) as f64 / frames;
    let coal_out = COALESCED_OUT.swap(0, Relaxed) as f64 / frames;
    let at_close = AT_CLOSE.swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "list calls translated by threads of ours per frame (PORTSIDE_THIN): {:.0} in {:.1} ms (all threads), {:.1} host lists (coalesced {:.1} -> {:.1}, {:.1} empty dropped, {:.1} begun at their Close), {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        coal_in,
        coal_out,
        dropped,
        at_close,
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);
/// Internal coalesced-batch boundary: resets title-logical `draw::State` to
/// the next recording's initial pipeline while preserving live host D3D12
/// command-list bindings, caches, and resource-state tracking.
const CONTINUE_RESET: u64 = after(18);

/// Compile-time lookup table mapping every thin opcode to its [`FLAG_*`]
/// classification. Any unlisted slot defaults conservatively to
/// `FLAG_GPU | FLAG_CPU` so no unknown op can ever be dropped.
const fn build_op_flags() -> [u8; 64] {
    let mut t = [FLAG_GPU | FLAG_CPU; 64];

    // Pure state, binding, and lifecycle ops (zero cross-list GPU or CPU effect):
    t[Plain::TOPOLOGY as usize] = 0;
    t[Plain::STENCIL_REF as usize] = 0;
    t[Plain::DEPTH_BOUNDS as usize] = 0;
    t[Plain::COMPUTE_TABLE as usize] = 0;
    t[Plain::GRAPHICS_TABLE as usize] = 0;
    t[Plain::COMPUTE_CONSTANT as usize] = 0;
    t[Plain::GRAPHICS_CONSTANT as usize] = 0;
    t[Plain::COMPUTE_VIEW as usize] = 0;
    t[Plain::GRAPHICS_VIEW as usize] = 0;
    t[Plain::SET_PIPELINE as usize] = 0;
    t[RESET as usize] = 0;
    t[CLOSE as usize] = 0;
    t[VIEWPORTS as usize] = 0;
    t[SCISSORS as usize] = 0;
    t[BLEND_FACTOR as usize] = 0;
    t[HEAPS as usize] = 0;
    t[COMPUTE_CONSTANTS as usize] = 0;
    t[GRAPHICS_CONSTANTS as usize] = 0;
    t[INDEX_BUFFER as usize] = 0;
    t[VERTEX_BUFFERS as usize] = 0;
    t[TARGETS as usize] = 0;
    t[CONTINUE_RESET as usize] = 0;

    // Pure GPU execution / sync ops (never dropped; coalesceable):
    t[Plain::DRAW as usize] = FLAG_GPU;
    t[Plain::DRAW_INDEXED as usize] = FLAG_GPU;
    t[Plain::DISPATCH as usize] = FLAG_GPU;
    t[Plain::DISPATCH_X as usize] = FLAG_GPU;
    t[Plain::DISPATCH_MESH as usize] = FLAG_GPU;
    t[Plain::DISPATCH_MESH_X as usize] = FLAG_GPU;
    t[Plain::EXECUTE_INDIRECT as usize] = FLAG_GPU;
    t[Plain::SYNC as usize] = FLAG_GPU;

    // GPU + cross-list texture/barrier state (never dropped; coalesceable):
    t[BARRIER as usize] = FLAG_GPU | FLAG_CPU;
    t[BARRIER_GROUPS as usize] = FLAG_GPU | FLAG_CPU;
    t[CLEAR_RTV as usize] = FLAG_GPU | FLAG_CPU;

    // CPU-side deferred writes / owned upload memory (never dropped):
    t[Plain::RESOLVE_QUERIES as usize] = FLAG_CPU;
    t[Plain::WRITE32 as usize] = FLAG_CPU | FLAG_WRITE_VALUE;
    t[Plain::WRITE64 as usize] = FLAG_CPU | FLAG_WRITE_VALUE;
    t[UPLOAD as usize] = FLAG_CPU | FLAG_OWNED_BOX;

    // Memory-value waits (never dropped; seal coalesced batch BEFORE):
    t[Plain::WAIT_VALUE as usize] = FLAG_CPU | FLAG_WAIT;
    t[Plain::WAIT_VALUE64 as usize] = FLAG_CPU | FLAG_WAIT;

    // Placed copies / depth-twin dirtying / read-backs / external work
    // (never dropped; seal coalesced batch AFTER so `card_steps::cut_for`
    // and `twins_to_depth` stay exact):
    t[Plain::COPY_BUFFER as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[Plain::COPY_RESOURCE as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[Plain::COPY_RESOURCE_X as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[Plain::COPY_MEMORY as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[Plain::RESOLVE as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[CLEAR_DSV as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[COPY_TEXTURE as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER;
    t[EXTERNAL as usize] = FLAG_GPU | FLAG_CPU | FLAG_SEAL_AFTER | FLAG_OWNED_BOX | FLAG_EXTERNAL;

    t
}

const OP_FLAGS: [u8; 64] = build_op_flags();
const _: () = assert!((CONTINUE_RESET as usize) < OP_FLAGS.len());

#[inline]
fn op_flags(op: u64) -> u8 {
    OP_FLAGS
        .get(op as usize)
        .copied()
        .unwrap_or(FLAG_GPU | FLAG_CPU)
}

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if !front.is_open() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// A typed slice stored inside a stream starting at `w[from]` (empty if absent).
fn slice<'a, T>(w: &'a [u64], from: usize, count: usize) -> &'a [T] {
    let p: *const T = at(w, from, count);
    if p.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: `put_with` copied `count` items of `T` into `w[from..]`.
        unsafe { std::slice::from_raw_parts(p, count) }
    }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if !front.is_open() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if count > 0 && !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
/// Stack-parses `Barrier(count, groups)` with zero heap allocation and writes
/// compact 32-byte [`BarrierAction`] records into `front`, skipping stream
/// insertion entirely when there are zero actionable barriers.
fn record_barrier_groups(front: &mut Front, count: u32, groups: *const u8) {
    if count == 0 || !front.is_open() {
        return;
    }
    let mut actions = [BarrierAction::ZERO; MAX_BARRIER_ACTIONS];
    let n = crate::list::parse_barrier_groups(count, groups, &mut actions);
    if n == 0 {
        return;
    }
    front.put_with(
        BARRIER_GROUPS,
        &[u64::from(count), n as u64],
        &[bytes_of(actions.as_ptr(), n)],
    );
}
#[cfg(test)]
pub(super) fn record_barrier_groups_for_test(count: u32, groups: *const u8) -> Vec<u64> {
    let mut f = Front::default();
    f.recording = Some(Arc::new(Recording::new(0)));
    record_barrier_groups(&mut f, count, groups);
    let words = std::mem::take(&mut f.words);
    f.recording = None;
    words
}
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    record_barrier_groups(front(this), count, groups);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Hoisted host-list reference and locked draw state shared across consecutive
/// state/binding/draw commands in a translated chunk.
type HeldState<'a> = (
    &'a crate::host::HostList,
    std::sync::MutexGuard<'a, crate::draw::State>,
);

/// Lazily acquires and borrows the hoisted `(HostList, draw::State)` pair for `list`.
#[inline]
fn ensure_held<'a, 'b>(
    list: This,
    held: &'b mut Option<HeldState<'a>>,
) -> Option<(&'a crate::host::HostList, &'b mut crate::draw::State)> {
    if held.is_none() {
        *held = super::lock_state(list);
    }
    held.as_mut().map(|(host, state)| (*host, &mut **state))
}

/// Runs state, binding, and draw `Plain` ops directly against the hoisted
/// `(HostList, MutexGuard<draw::State>)`, avoiding per-command mutex locking.
/// Returns `false` for non-state `Plain` ops (which drop `held` and delegate
/// to [`run_plain`]).
#[inline]
fn run_held_plain<'a>(
    op: u64,
    list: This,
    w: &[u64],
    held: &mut Option<HeldState<'a>>,
) -> bool {
    let word = |idx: usize| w.get(idx).copied().unwrap_or(0);
    match op {
        n if n == Plain::TOPOLOGY as u64 => {
            if let Some((host, state)) = ensure_held(list, held) {
                state.set_topology(host, Word::unword(word(0)));
            }
        }
        n if n == Plain::STENCIL_REF as u64 => {
            if let Some((host, state)) = ensure_held(list, held) {
                state.set_stencil_ref(host, Word::unword(word(0)));
            }
        }
        n if n == Plain::DEPTH_BOUNDS as u64 => {
            if let Some((host, state)) = ensure_held(list, held) {
                state.set_depth_bounds(host, Word::unword(word(0)), Word::unword(word(1)));
            }
        }
        n if n == Plain::COMPUTE_TABLE as u64 => {
            if let Some((_, state)) = ensure_held(list, held) {
                state.set_table(true, Word::unword(word(0)), Word::unword(word(1)));
            }
        }
        n if n == Plain::GRAPHICS_TABLE as u64 => {
            if let Some((_, state)) = ensure_held(list, held) {
                state.set_table(false, Word::unword(word(0)), Word::unword(word(1)));
            }
        }
        n if n == Plain::COMPUTE_CONSTANT as u64 => {
            if let Some((_, state)) = ensure_held(list, held) {
                let value: u32 = Word::unword(word(1));
                state.set_constants(true, Word::unword(word(0)), &[value], Word::unword(word(2)));
            }
        }
        n if n == Plain::GRAPHICS_CONSTANT as u64 => {
            if let Some((_, state)) = ensure_held(list, held) {
                let value: u32 = Word::unword(word(1));
                state.set_constants(false, Word::unword(word(0)), &[value], Word::unword(word(2)));
            }
        }
        n if n == Plain::COMPUTE_VIEW as u64 => {
            if let Some((_, state)) = ensure_held(list, held) {
                state.set_view(true, Word::unword(word(0)), Word::unword(word(1)));
            }
        }
        n if n == Plain::GRAPHICS_VIEW as u64 => {
            if let Some((_, state)) = ensure_held(list, held) {
                state.set_view(false, Word::unword(word(0)), Word::unword(word(1)));
            }
        }
        n if n == Plain::SET_PIPELINE as u64 => {
            let pipeline: This = Word::unword(word(0));
            crate::pipeline::bound(pipeline);
            if let Some((_, state)) = ensure_held(list, held) {
                state.set_pipeline(pipeline);
            }
        }
        n if n == Plain::DRAW as u64 => {
            super::count_draw();
            if let Some((host, state)) = ensure_held(list, held) {
                host.title_call();
                state.draw(
                    host,
                    Word::unword(word(0)),
                    Word::unword(word(1)),
                    Word::unword(word(2)),
                    Word::unword(word(3)),
                );
            }
        }
        n if n == Plain::DRAW_INDEXED as u64 => {
            super::count_draw();
            if let Some((host, state)) = ensure_held(list, held) {
                host.title_call();
                state.draw_indexed(
                    host,
                    Word::unword(word(0)),
                    Word::unword(word(1)),
                    Word::unword(word(2)),
                    Word::unword(word(3)),
                    Word::unword(word(4)),
                );
            }
        }
        n if n == Plain::DISPATCH as u64 => {
            super::count_dispatch();
            if let Some((host, state)) = ensure_held(list, held) {
                host.title_call();
                state.dispatch(host, Word::unword(word(0)), Word::unword(word(1)), Word::unword(word(2)), 0);
            }
        }
        n if n == Plain::DISPATCH_X as u64 => {
            super::count_dispatch();
            if let Some((host, state)) = ensure_held(list, held) {
                host.title_call();
                state.dispatch(
                    host,
                    Word::unword(word(0)),
                    Word::unword(word(1)),
                    Word::unword(word(2)),
                    Word::unword(word(3)),
                );
            }
        }
        n if n == Plain::DISPATCH_MESH as u64 => {
            super::count_draw();
            let (x, y, z): (u32, u32, u32) = (Word::unword(word(0)), Word::unword(word(1)), Word::unword(word(2)));
            if y * z != 1 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
            }
            if let Some((host, state)) = ensure_held(list, held) {
                host.title_call();
                state.dispatch_mesh(host, x);
            }
        }
        n if n == Plain::DISPATCH_MESH_X as u64 => {
            super::count_draw();
            let x: u32 = Word::unword(word(0));
            let indirect: u64 = Word::unword(word(2));
            if indirect != 0 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            } else if let Some((host, state)) = ensure_held(list, held) {
                host.title_call();
                state.dispatch_mesh(host, x);
            }
        }
        n if n == Plain::EXECUTE_INDIRECT as u64 => {
            if let Some((host, state)) = ensure_held(list, held) {
                super::execute_indirect_with(
                    host,
                    state,
                    Word::unword(word(0)),
                    Word::unword(word(1)),
                    Word::unword(word(2)),
                    Word::unword(word(3)),
                    Word::unword(word(4)),
                    Word::unword(word(5)),
                );
            } else {
                super::count_draw();
            }
        }
        _ => return false,
    }
    true
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
/// Hoists the `Mutex<draw::State>` lock across consecutive state/binding/draw
/// ops in the chunk, dropping it before any non-state `super::*` op.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    let mut held_state: Option<HeldState<'_>> = None;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            held_state = None;
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if op == EXTERNAL {
            held_state = None;
            // SAFETY: made by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            // (A recording let go of drops it unrun.)
            if !skip {
                super::run_external(list, work);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_held_plain(op, list, w, &mut held_state) {
            continue;
        }
        if op < Plain::END as u64 {
            held_state = None;
            let _ = run_plain(op, list, w);
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            VIEWPORTS => {
                if let Some((host, state)) = ensure_held(list, &mut held_state) {
                    state.set_viewports(host, slice(w, 1, n));
                }
            }
            SCISSORS => {
                if let Some((host, state)) = ensure_held(list, &mut held_state) {
                    state.set_scissors(host, slice(w, 1, n));
                }
            }
            BLEND_FACTOR => {
                if let Some((host, state)) = ensure_held(list, &mut held_state) {
                    // SAFETY: `put_with` wrote one `[f32; 4]` if `n != 0`, else null.
                    state.set_blend_factor(host, unsafe { at::<[f32; 4]>(w, 1, n).as_ref() });
                }
            }
            HEAPS => {
                if let Some((_, state)) = ensure_held(list, &mut held_state) {
                    state.set_heaps(slice(w, 1, n));
                }
            }
            COMPUTE_CONSTANTS => {
                if let Some((_, state)) = ensure_held(list, &mut held_state) {
                    state.set_constants(
                        true,
                        w[0] as u32,
                        slice(w, 2, w[1] as usize),
                        (w[0] >> 32) as u32,
                    );
                }
            }
            GRAPHICS_CONSTANTS => {
                if let Some((_, state)) = ensure_held(list, &mut held_state) {
                    state.set_constants(
                        false,
                        w[0] as u32,
                        slice(w, 2, w[1] as usize),
                        (w[0] >> 32) as u32,
                    );
                }
            }
            INDEX_BUFFER => {
                if let Some((_, state)) = ensure_held(list, &mut held_state) {
                    // SAFETY: `put_with` wrote one `IndexView` if `n != 0`, else null.
                    state.set_index_buffer(unsafe { at::<IndexView>(w, 1, n).as_ref() });
                }
            }
            VERTEX_BUFFERS => {
                if let Some((_, state)) = ensure_held(list, &mut held_state) {
                    let start = w[0] as u32;
                    let count = (w[0] >> 32) as u32;
                    if w[1] != 0 {
                        let views = if count == 0 {
                            &[][..]
                        } else {
                            // SAFETY: `put_with` copied `count` `VertexView`s at `w[2..]`.
                            unsafe { std::slice::from_raw_parts(at_or::<VertexView>(w, 2), count as usize) }
                        };
                        state.set_vertex_buffers(start, views);
                    } else {
                        state.clear_vertex_buffers(start, count);
                    }
                }
            }
            TARGETS => {
                if let Some((host, state)) = ensure_held(list, &mut held_state) {
                    let count = n.min(8);
                    let mut handles = [0u64; 8];
                    let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                    for (k, h) in handles.iter_mut().enumerate().take(count) {
                        if w[1] >> k & 1 != 0 {
                            *h = place(k);
                        }
                    }
                    let depth = if w[2] != 0 { place(n) } else { 0 };
                    state.set_targets(host, &handles[..count], depth);
                }
            }
            RESET => {
                held_state = None;
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CONTINUE_RESET => {
                // Coalesced title-list boundary: reset title-logical draw state
                // to the next recording's initial pipeline while keeping the
                // host command list open and its state caches warm.
                let pipeline: This = Word::unword(w.first().copied().unwrap_or(0));
                crate::pipeline::bound(pipeline);
                if let Some((_, state)) = ensure_held(list, &mut held_state) {
                    state.reset_title_keep_host(pipeline as usize);
                }
            }
            CLOSE => {
                held_state = None;
                super::close(list);
                closed = true;
            }
            BARRIER => {
                held_state = None;
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                held_state = None;
                let max_actions =
                    w.len().saturating_sub(2) * size_of::<u64>() / size_of::<BarrierAction>();
                let action_count = (w.get(1).copied().unwrap_or(0) as usize).min(max_actions);
                let actions: &[BarrierAction] = slice(w, 2, action_count);
                crate::list::apply_barrier_actions(list, n as u32, actions);
            }
            CLEAR_RTV => {
                held_state = None;
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                held_state = None;
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                held_state = None;
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    drop(held_state);
    #[cfg(feature = "diagnostics")]
    if calls > 0 {
        crate::copystat::recorded(started);
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// Work of ours written down in a stream is taken out of it once: run
    /// on the list the stream is translated on, or dropped unrun when the
    /// recording was let go of (or there is no host list).
    #[test]
    fn external_work_is_taken_out_once() {
        use std::sync::atomic::AtomicUsize;
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |_| {
                let _kept = &guard;
                ran.fetch_add(1, Relaxed);
                true
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        let (calls, closed) = translate(std::ptr::null(), &s, || true);
        assert_eq!((calls, closed), (3, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 2));
        // Not let go of, but without a host list behind it: dropped unrun.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 3));
        f.recording = None;
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        std::hint::black_box(&mut slot)[1] = 99;
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    /// `BARRIER_GROUPS` skips stream insertion on zero actionable barriers and
    /// serializes compact 32-byte `BarrierAction` entries inline with no heap
    /// allocation for actionable barriers.
    #[test]
    fn barrier_groups_records_actions_and_elides_empty() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));

        // Non-actionable read-only global barrier is elided completely (0 words).
        let noop_global: [[u32; 4]; 1] = [[128, 128, 128, 128]];
        let g_noop = [RawBarrierGroup {
            kind: 0,
            num_barriers: 1,
            barriers: noop_global.as_ptr().cast(),
        }];
        record_barrier_groups(&mut f, 1, g_noop.as_ptr().cast());
        assert!(f.words.is_empty(), "zero-actionable barrier group must not enqueue");

        // Actionable global compute->compute UAV barrier serializes 1 BarrierAction (4 words).
        let uav_global: [[u32; 4]; 1] = [[128, 128, 16, 144]];
        let g_uav = [RawBarrierGroup {
            kind: 0,
            num_barriers: 1,
            barriers: uav_global.as_ptr().cast(),
        }];
        record_barrier_groups(&mut f, 1, g_uav.as_ptr().cast());
        let s = std::mem::take(&mut f.words);
        let action_words = size_of::<BarrierAction>() / size_of::<u64>();
        assert_eq!(s.len(), 1 + 2 + action_words);
        assert_eq!(
            (s[0] & 0xffff, s[0] >> 16, s[1], s[2]),
            (BARRIER_GROUPS, (2 + action_words) as u64, 1, 1)
        );
        let decoded: &[BarrierAction] = slice(&s[1..], 2, 1);
        assert_eq!(
            decoded[0],
            BarrierAction {
                kind: BARRIER_ACTION_GLOBAL,
                sync_before: 128,
                sync_after: 128,
                access_before: 16,
                access_after: 144,
                _pad: 0,
                resource: 0,
            }
        );
        assert_eq!(translate(std::ptr::null(), &s, || false), (1, false));
        f.recording = None;
    }

    #[test]
    fn default_thin_threads_scales_on_high_core_hybrid_cpus() {
        // High-core hybrid CPUs (e.g. i9-13900K 8P+16E = 32T) scale to 14 workers
        // (6 fast/default P-core + 8 all-core overflow).
        assert_eq!(default_threads(32, true), 14);
        assert_eq!(default_threads(20, true), 14);
        // Smaller hybrid CPUs or homogeneous CPUs keep the default 8 workers.
        assert_eq!(default_threads(16, true), 8);
        assert_eq!(default_threads(32, false), 8);
        assert_eq!(default_threads(12, false), 8);
    }

    #[test]
    fn back_pool_splits_compute_only_when_async_queue_is_real() {
        let compute = crate::host::two_queues::COMPUTE;
        // When `two_queues::real()` is false, all list kinds use slot 0 (DIRECT).
        assert_eq!(back_slot_for(0, false), 0);
        assert_eq!(back_slot_for(compute, false), 0);
        assert_eq!(back_slot_for(3, false), 0);
        // When `two_queues::real()` is true, COMPUTE uses slot 1; DIRECT & COPY stay on slot 0.
        assert_eq!(back_slot_for(0, true), 0);
        assert_eq!(back_slot_for(compute, true), 1);
        assert_eq!(back_slot_for(3, true), 0);
    }

    /// Pure state-only recordings (`RESET` + state/binding setters + `CLOSE`)
    /// have neither GPU nor CPU side effects and are dropped early at
    /// `submitted()`; any draw, dispatch, barrier, clear, copy, resolve,
    /// write_value, wait_value, upload, or external op is NEVER dropped.
    #[test]
    fn pure_empty_state_only_recordings_are_dropped_while_work_is_kept() {
        use std::sync::atomic::AtomicUsize;

        // 1. State-only recording exercising every pure state/binding setter.
        let mut list = super::super::boxed(0, std::ptr::null(), true);
        list.thin.begin(0, std::ptr::null());
        list.thin.put(Plain::SET_PIPELINE as u64, &[0]);
        list.thin.put(Plain::TOPOLOGY as u64, &[4]);
        list.thin.put(Plain::STENCIL_REF as u64, &[1]);
        list.thin.put(Plain::DEPTH_BOUNDS as u64, &[Word::word(0.0f32), Word::word(1.0f32)]);
        list.thin.put(Plain::COMPUTE_TABLE as u64, &[0, 0x1000]);
        list.thin.put(Plain::GRAPHICS_TABLE as u64, &[1, 0x2000]);
        list.thin.put(Plain::COMPUTE_CONSTANT as u64, &[0, 42, 0]);
        list.thin.put(Plain::GRAPHICS_CONSTANT as u64, &[1, 99, 0]);
        list.thin.put(Plain::COMPUTE_VIEW as u64, &[2, 0x3000]);
        list.thin.put(Plain::GRAPHICS_VIEW as u64, &[3, 0x4000]);
        let viewport = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
        list.thin.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        let scissor = [0i32, 0, 1920, 1080];
        list.thin.put_with(SCISSORS, &[1], &[bytes_of(scissor.as_ptr(), 4)]);
        let blend = [1.0f32; 4];
        list.thin.put_with(BLEND_FACTOR, &[1], &[bytes_of(blend.as_ptr(), 4)]);
        list.thin.put_with(HEAPS, &[0], &[]);
        list.thin.put_with(COMPUTE_CONSTANTS, &[0, 1], &[bytes_of([7u32].as_ptr(), 1)]);
        list.thin.put_with(GRAPHICS_CONSTANTS, &[0, 1], &[bytes_of([8u32].as_ptr(), 1)]);
        list.thin.put_with(INDEX_BUFFER, &[0], &[]);
        list.thin.put_with(VERTEX_BUFFERS, &[0, 0], &[]);
        list.thin.put_with(TARGETS, &[0, 0, 0], &[]);
        list.thin.close();

        assert!(!list.thin.has_gpu_op());
        assert!(!list.thin.has_cpu_op());
        assert!(list.thin.is_pure_empty());

        if drop_empty_on() {
            let ptr: This = std::ptr::from_mut(&mut *list).cast_const().cast();
            let recs = submitted(&[ptr]);
            assert!(recs.is_empty(), "pure state-only recording must be dropped at submitted()");
            assert!(list.thin.submitted);
            assert!(list.thin.words.is_empty());
        }

        // 2. Recordings with any GPU or CPU side-effect op are NEVER pure-empty.
        let gpu_only_ops = [
            Plain::DRAW as u64,
            Plain::DRAW_INDEXED as u64,
            Plain::DISPATCH as u64,
            Plain::DISPATCH_X as u64,
            Plain::DISPATCH_MESH as u64,
            Plain::DISPATCH_MESH_X as u64,
            Plain::EXECUTE_INDIRECT as u64,
            Plain::SYNC as u64,
        ];
        for op in gpu_only_ops {
            let mut f = Front::default();
            f.begin(0, std::ptr::null());
            f.put(Plain::SET_PIPELINE as u64, &[0]);
            f.put(op, &[0]);
            f.close();
            assert!(f.has_gpu_op(), "op {op} must set has_gpu_op");
            assert!(!f.is_pure_empty(), "op {op} must never be dropped");
        }

        let cpu_only_ops = [
            Plain::RESOLVE_QUERIES as u64,
            Plain::WRITE32 as u64,
            Plain::WRITE64 as u64,
            Plain::WAIT_VALUE as u64,
            Plain::WAIT_VALUE64 as u64,
        ];
        for op in cpu_only_ops {
            let mut f = Front::default();
            f.begin(0, std::ptr::null());
            f.put(op, &[0]);
            f.close();
            assert!(f.has_cpu_op(), "op {op} must set has_cpu_op");
            assert!(!f.is_pure_empty(), "op {op} must never be dropped");
        }

        let gpu_and_cpu_ops = [
            Plain::COPY_BUFFER as u64,
            Plain::COPY_RESOURCE as u64,
            Plain::COPY_RESOURCE_X as u64,
            Plain::COPY_MEMORY as u64,
            Plain::RESOLVE as u64,
            BARRIER,
            BARRIER_GROUPS,
            CLEAR_RTV,
            CLEAR_DSV,
            COPY_TEXTURE,
        ];
        for op in gpu_and_cpu_ops {
            let mut f = Front::default();
            f.begin(0, std::ptr::null());
            f.put(op, &[0]);
            f.close();
            assert!(f.has_gpu_op() && f.has_cpu_op(), "op {op} must set both GPU and CPU flags");
            assert!(!f.is_pure_empty(), "op {op} must never be dropped");
        }

        // `UPLOAD` owns upload memory (must set CPU + OWNED_BOX and never be dropped).
        assert_eq!(op_flags(UPLOAD), FLAG_CPU | FLAG_OWNED_BOX);

        // `EXTERNAL` sets GPU + CPU + SEAL_AFTER + OWNED_BOX, and abandoning `Front`
        // drops its boxed closure without leaking.
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        {
            let mut f = Front::default();
            f.begin(0, std::ptr::null());
            let g = Guard(dropped.clone());
            let work: super::super::External = Box::new(move |_| {
                let _keep = &g;
                false
            });
            f.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
            assert!(f.has_gpu_op() && f.has_cpu_op());
            assert!(!f.is_pure_empty());
        }
        assert_eq!(dropped.load(Relaxed), 1, "abandoned Front must drop owned External box");
    }

    /// Coalesced batch partitioning enforces `max_lists`, the `65_536`-word
    /// cap, engine boundaries (`direct` vs `compute`), seal-before on
    /// `WAIT_VALUE*`, seal-after on placed-copy/depth-twin/external ops,
    /// optional `PORTSIDE_CUT_WRITES` seal-after, standalone streamed lists,
    /// and `max_lists == 1` disabled mode.
    #[test]
    fn coalesced_batch_partitioning_respects_limits_engines_and_seals() {
        let mk = |engine: u8, words: usize, op_flags: u8| BatchItem {
            engine,
            words,
            op_flags,
            standalone: false,
        };
        let default_policy = BatchPolicy {
            max_lists: 16,
            max_words: COALESCE_MAX_WORDS,
            seal_after_write: false,
        };

        // Empty input produces empty batches.
        assert!(partition_batches(&[], default_policy).is_empty());

        // 1. `max_lists` cap (20 small direct draw lists -> 16 + 4).
        let twenty: Vec<BatchItem> = (0..20).map(|_| mk(0, 128, FLAG_GPU)).collect();
        assert_eq!(partition_batches(&twenty, default_policy), vec![0..16, 16..20]);

        // Disabled coalescing (`max_lists = 1`) keeps every recording separate.
        let one_each = BatchPolicy {
            max_lists: 1,
            ..default_policy
        };
        assert_eq!(
            partition_batches(&twenty[..4], one_each),
            vec![0..1, 1..2, 2..3, 3..4]
        );

        // 2. Word cap (`65_536` words): splits before overflowing, packs exact fit,
        //    and isolates oversized single recordings cleanly.
        let word_items = [
            mk(0, 40_000, FLAG_GPU),
            mk(0, 30_000, FLAG_GPU), // 40k + 30k > 65_536 -> new batch
            mk(0, 35_536, FLAG_GPU), // 30k + 35_536 == 65_536 -> fits & seals
            mk(0, 80_000, FLAG_GPU), // single item > cap -> own batch & seals
            mk(0, 500, FLAG_GPU),
            mk(0, 500, FLAG_GPU),
        ];
        assert_eq!(
            partition_batches(&word_items, default_policy),
            vec![0..1, 1..3, 3..4, 4..6]
        );

        // 3. Engine boundary (`direct = 0` vs `compute = 1`).
        let engine_items = [
            mk(0, 200, FLAG_GPU),
            mk(0, 200, FLAG_GPU),
            mk(1, 200, FLAG_GPU),
            mk(1, 200, FLAG_GPU),
            mk(0, 200, FLAG_GPU),
        ];
        assert_eq!(
            partition_batches(&engine_items, default_policy),
            vec![0..2, 2..4, 4..5]
        );

        // 4. `WAIT_VALUE` / `WAIT_VALUE64` seals BEFORE the waiting recording,
        //    while non-waiting lists behind it coalesce into the same gated batch.
        let wait_items = [
            mk(0, 100, FLAG_GPU),
            mk(0, 100, FLAG_GPU),
            mk(0, 100, op_flags(Plain::WAIT_VALUE as u64) | FLAG_GPU),
            mk(0, 100, FLAG_GPU),
            mk(0, 100, op_flags(Plain::WAIT_VALUE64 as u64) | FLAG_GPU),
            mk(0, 100, FLAG_GPU),
        ];
        assert_eq!(
            partition_batches(&wait_items, default_policy),
            vec![0..2, 2..4, 4..6]
        );

        // 5. `PLACED` copy / depth-twin dirtying ops seal AFTER the recording.
        let seal_after_items = [
            mk(0, 100, FLAG_GPU),
            mk(0, 100, op_flags(Plain::COPY_BUFFER as u64)),
            mk(0, 100, FLAG_GPU),
            mk(0, 100, op_flags(CLEAR_DSV)),
            mk(0, 100, op_flags(COPY_TEXTURE)),
            mk(0, 100, FLAG_GPU),
        ];
        assert_eq!(
            partition_batches(&seal_after_items, default_policy),
            vec![0..2, 2..4, 4..5, 5..6]
        );

        // 6. Combined `WAIT_VALUE` + `PLACED` seals both before and after.
        let both_seals = [
            mk(0, 100, FLAG_GPU),
            mk(0, 100, op_flags(Plain::WAIT_VALUE as u64) | op_flags(Plain::COPY_MEMORY as u64)),
            mk(0, 100, FLAG_GPU),
        ];
        assert_eq!(
            partition_batches(&both_seals, default_policy),
            vec![0..1, 1..2, 2..3]
        );

        // 7. `WRITE32`/`WRITE64` coalesces by default, and seals after when
        //    `PORTSIDE_CUT_WRITES=1` (`seal_after_write = true`).
        let write_items = [
            mk(0, 100, FLAG_GPU | op_flags(Plain::WRITE32 as u64)),
            mk(0, 100, FLAG_GPU | op_flags(Plain::WRITE64 as u64)),
            mk(0, 100, FLAG_GPU),
        ];
        assert_eq!(partition_batches(&write_items, default_policy), vec![0..3]);
        assert_eq!(
            partition_batches(
                &write_items,
                BatchPolicy {
                    seal_after_write: true,
                    ..default_policy
                }
            ),
            vec![0..1, 1..2, 2..3]
        );

        // 8. Standalone eagerly-streamed recordings act as 1-list barriers.
        let standalone_items = [
            mk(0, 100, FLAG_GPU),
            BatchItem {
                engine: 0,
                words: 70_000,
                op_flags: FLAG_GPU,
                standalone: true,
            },
            mk(0, 100, FLAG_GPU),
        ];
        assert_eq!(
            partition_batches(&standalone_items, default_policy),
            vec![0..1, 1..2, 2..3]
        );
    }

    /// `PORTSIDE_THIN_AT_CLOSE`: a list is handed over at its Close only when
    /// asked for (or with coalescing off, as before), with enough words, and
    /// without work of ours; a pure state-only list never (it is dropped at
    /// the submission).
    #[test]
    fn begins_at_close_only_when_asked_and_safe() {
        let draw = op_flags(Plain::DRAW as u64);
        let external = op_flags(EXTERNAL);
        assert_ne!(external & FLAG_EXTERNAL, 0);
        assert_eq!(op_flags(UPLOAD) & FLAG_EXTERNAL, 0);
        // Off, with coalescing: at the submission, as before.
        assert!(!begins_at_close(draw, 10_000, true, 16, None));
        // Coalescing off: at the Close, as before (work of ours too).
        assert!(begins_at_close(draw, 10, true, 1, None));
        assert!(begins_at_close(draw | external, 10, true, 1, None));
        // On: from the fewest words on, without work of ours.
        assert!(begins_at_close(draw, 10, true, 16, Some(0)));
        assert!(begins_at_close(draw, 4096, true, 16, Some(4096)));
        assert!(!begins_at_close(draw, 4095, true, 16, Some(4096)));
        assert!(!begins_at_close(draw | external, 10_000, true, 16, Some(0)));
        // Pure state-only lists are dropped at the submission either way,
        // unless dropping is off.
        assert!(!begins_at_close(0, 10_000, true, 16, Some(0)));
        assert!(!begins_at_close(0, 10_000, true, 1, None));
        assert!(begins_at_close(0, 10_000, false, 16, Some(0)));
    }

    /// A list handed over at its Close is one stream from its `RESET` to its
    /// `CLOSE`, given to the submission as it is (not joined with others);
    /// submitted again without a reset it runs no more, and reset before it
    /// was submitted it is let go of.
    #[test]
    fn a_list_handed_over_at_its_close_is_its_submissions_recording() {
        // Takes `rec` out of the work for the threads that translate (none
        // run in tests): what it was given to translate.
        let take = |rec: &Arc<Recording>| -> Vec<u64> {
            held(&READY).retain(|r| !Arc::ptr_eq(r, rec));
            let inner = held(&rec.inner);
            assert!(inner.scheduled);
            inner.chunks.iter().flatten().copied().collect()
        };
        let ops_of = |stream: &[u64]| {
            let mut ops = Vec::new();
            let mut i = 0;
            while i < stream.len() {
                ops.push(stream[i] & 0xffff);
                i += 1 + (stream[i] >> 16) as usize;
            }
            ops
        };

        let mut list = super::super::boxed(0, std::ptr::null(), true);
        let ptr: This = std::ptr::from_mut(&mut *list).cast_const().cast();
        list.thin.begin(0, std::ptr::null());
        list.thin.put(Plain::TOPOLOGY as u64, &[4]);
        // More than a chunk: what was buffered goes along, in order.
        for _ in 0..(CHUNK / 5 + 10) {
            list.thin.put(Plain::DRAW as u64, &[3, 1, 0, 0]);
        }
        list.thin.close_with(true);
        assert!(list.thin.closed && list.thin.streamed && list.thin.buffered.is_empty());
        let rec = list
            .thin
            .recording
            .clone()
            .expect("handed over at its Close");
        let stream = take(&rec);
        let ops = ops_of(&stream);
        assert_eq!(ops.first(), Some(&RESET));
        assert_eq!(ops.last(), Some(&CLOSE));
        assert_eq!(
            ops.iter().filter(|&&op| op == Plain::DRAW as u64).count(),
            CHUNK / 5 + 10
        );
        assert_eq!(ops.iter().filter(|&&op| op == CLOSE).count(), 1);
        // A second Close changes nothing.
        list.thin.close_with(true);
        assert!(held(&rec.inner).chunks.iter().flatten().eq(stream.iter()));

        // The submission names it as it is; one again without a reset, nothing.
        let recs = submitted(&[ptr]);
        assert_eq!(recs.len(), 1);
        assert!(Arc::ptr_eq(&recs[0], &rec));
        assert!(list.thin.submitted && list.thin.recording.is_none());
        assert!(submitted(&[ptr]).is_empty());
        assert!(!rec.abandoned.load(Acquire));

        // Its stream translates to its end.
        let mut target = super::super::boxed(0, std::ptr::null(), true);
        let target_ptr: This = std::ptr::from_mut(&mut *target).cast_const().cast();
        assert_eq!(
            translate(target_ptr, &stream, || false),
            (ops.len() as u64, true)
        );

        // Closed and reset again before any submission: let go of.
        list.thin.begin(0, std::ptr::null());
        list.thin.put(Plain::DRAW as u64, &[3, 1, 0, 0]);
        list.thin.close_with(true);
        let unsent = list
            .thin
            .recording
            .clone()
            .expect("handed over at its Close");
        let _ = take(&unsent);
        list.thin.begin(0, std::ptr::null());
        assert!(unsent.abandoned.load(Acquire));
        // Not handed over at its Close: kept for the submission.
        list.thin.put(Plain::DRAW as u64, &[3, 1, 0, 0]);
        list.thin.close_with(false);
        assert!(
            !list.thin.streamed && list.thin.recording.is_none() && !list.thin.words.is_empty()
        );
        list.thin.leave();
    }

    /// Assembling multiple buffered recordings into a single coalesced batch
    /// preserves `RESET` on recording 0, patches recordings 1..N to
    /// `CONTINUE_RESET`, appends a single terminal `CLOSE`, and translates
    /// cleanly end-to-end.
    #[test]
    fn coalesced_batch_assembly_patches_continuation_resets_and_closes_once() {
        let mut fronts: [Front; 3] = Default::default();
        for f in &mut fronts {
            f.begin(0, std::ptr::null());
            f.put(Plain::TOPOLOGY as u64, &[4]);
            f.put(Plain::DRAW as u64, &[3, 1, 0, 0]);
            f.close();
        }

        let mut chunks = VecDeque::new();
        let mut tail = None;
        for (pos, f) in fronts.iter_mut().enumerate() {
            append_front_to_batch(f, pos > 0, &mut chunks, &mut tail);
        }
        finish_batch_chunks(&mut chunks, &mut tail);

        assert_eq!(chunks.len(), 1, "3 small recordings pack into 1 contiguous chunk");
        let stream = &chunks[0];
        let mut ops = Vec::new();
        let mut i = 0;
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            ops.push(op);
            i += 1 + len;
        }
        assert_eq!(
            ops,
            vec![
                RESET,
                Plain::TOPOLOGY as u64,
                Plain::DRAW as u64,
                CONTINUE_RESET,
                Plain::TOPOLOGY as u64,
                Plain::DRAW as u64,
                CONTINUE_RESET,
                Plain::TOPOLOGY as u64,
                Plain::DRAW as u64,
                CLOSE,
            ]
        );

        let mut target = super::super::boxed(0, std::ptr::null(), true);
        let target_ptr: This = std::ptr::from_mut(&mut *target).cast_const().cast();
        let (calls, closed) = translate(target_ptr, stream, || false);
        assert_eq!(calls, 10);
        assert!(closed);
    }
}
