//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`PORTSIDE_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/portside-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.
//!
//! While nothing in the line is free to run, our thread may work ahead on
//! what does not depend on the next submission ([`Work::idle`]): with
//! `PORTSIDE_SUBMIT_EARLY` it asks the write watch about the memory the
//! submissions' askings found written lately (`crate::watch::idle_every`).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Fast, lock-free readiness check usable while holding the lane mutex:
    /// - `Some(true)`  -> definitely free to go right now (takes no locks)
    /// - `Some(false)` -> definitely NOT free to go yet (takes no locks)
    /// - `None`        -> unknown; fall back to [`Work::ask`] + [`Work::met`]
    ///   outside the lane mutex.
    fn try_ready_fast(&self) -> Option<bool> {
        None
    }
    /// Whether this entry may try to coalesce subsequent entries of its queue
    /// via [`Work::take_along`].
    fn can_take_along(&self) -> bool {
        self.runs()
    }
    /// Whether this entry may also coalesce head entries of *other* title
    /// queues into the same single-engine flight (`PORTSIDE_JOIN_CROSS_QUEUE`,
    /// only when `!crate::host::two_queues::real()`).
    fn can_take_along_cross_queue(&self) -> bool {
        false
    }
    /// Fast, lock-free pre-filter usable while holding the lane mutex before
    /// popping `next` from the line for [`Work::take_along`]. Returning `false`
    /// guarantees `next` cannot be taken along right now, avoiding a remove and
    /// re-insert round-trip under the lock.
    fn maybe_take_along(&self, _next: &Self) -> bool {
        true
    }
    /// Whether this entry is a fence signal that an active CPU waiter may be
    /// waiting on, so coalescing must stop immediately and never cross it.
    fn blocks_coalesce_for_waiter(&self) -> bool {
        false
    }
    /// Whether this entry already accumulated a fence signal that a CPU thread
    /// is now actively waiting on, so coalescing must stop and submit at once.
    fn holds_waited_signal(&self) -> bool {
        false
    }
    /// Max bounded lookahead wait budget in microseconds for an already-queued
    /// folded entry (`Job::Lists`) waiting on translation (`0`: do not wait —
    /// mandatory whenever the GPU is idle, a CPU thread is actively waiting on
    /// a fence, or the flight has reached its join cap).
    fn lookahead_wait_us(&self) -> u64 {
        0
    }
    /// Lock-free re-check inside the lookahead wait loop; returning `false`
    /// aborts the wait immediately (e.g. GPU went idle or a CPU waiter arrived).
    fn lookahead_still_ok(&self) -> bool {
        self.lookahead_wait_us() > 0
    }
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// A mark taken when an entry that runs is put in the line (by the thread
    /// that puts it, before the line's lock): the round of the heaps' records
    /// begun after that (`crate::heap_marks`). 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// How often, while nothing in the line is free to run, [`Work::idle`]
    /// is done (`None`: never).
    fn idle_every() -> Option<Duration> {
        None
    }
    /// Work ahead that does not depend on what comes into the line next,
    /// done on our thread between entries (never during one): it ends soon
    /// after `stop` says that something came.
    fn idle(_stop: &dyn Fn() -> bool) {}
}

/// While nothing in the line is free to run: when [`Work::idle`] was last
/// done, and an entry.
struct Ahead {
    every: Option<Duration>,
    round: Instant,
    done: Instant,
}

/// No rounds of [`Work::idle`] longer than this after an entry was done
/// (the title stopped submitting).
const AHEAD_FOR: Duration = Duration::from_millis(100);

impl Ahead {
    fn new(every: Option<Duration>) -> Self {
        let now = Instant::now();
        Ahead { every, round: now, done: now }
    }

    /// The time between rounds, if one may be done now.
    fn every(&self) -> Option<Duration> {
        self.every.filter(|_| self.done.elapsed() < AHEAD_FOR)
    }

    /// Whether a round is due: as long since the last one, and since an
    /// entry was done (not between the parts of a frame being sent).
    fn due(&self) -> bool {
        self.every().is_some_and(|every| self.round.elapsed().min(self.done.elapsed()) >= every)
    }

    /// How long to wait for something to come before a round is due (`None`:
    /// for good).
    fn wait(&self) -> Option<Duration> {
        let every = self.every()?;
        let since = self.round.elapsed().min(self.done.elapsed());
        Some(every.saturating_sub(since).max(Duration::from_micros(100)))
    }

    fn entry_done(&mut self) {
        if self.every.is_some() {
            self.done = Instant::now();
        }
    }
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue(s) whose entries are being done right now (no longer in
    /// `items`; what any of those queues is given stays behind them all the
    /// same, including secondary queues joined into a single-engine flight).
    running: Vec<usize>,
    /// The last `Lane::asked` value that a whole look has followed.
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Threads currently waiting on `Lane::moved` (avoids spurious `notify_all`
    /// when nobody is waiting).
    moved_waiters: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

struct Head<A> {
    number: u64,
    ask: Option<A>,
    shows: bool,
}

/// Reusable scratch buffers owned by the single `portside-submit` thread (or a
/// `look` call) so stepping through the line makes zero per-step heap
/// allocations.
struct StepScratch<W: Work> {
    heads: Vec<Head<W::Ask>>,
    seen_overflow: Vec<usize>,
    pending: VecDeque<W>,
    /// True when the last `step()` encountered a queue head whose readiness
    /// could not be decided lock-free (`try_ready_fast() == None`, e.g.
    /// `Job::Value` polled against title memory without a `wake()` call).
    polled_extern: bool,
    /// Queues whose head was rejected due to an unmet wait during Phase 3
    /// cross-queue coalescing; cleared whenever another queue contributes a
    /// `Run` or `Signal` that may satisfy the wait.
    rejected_wait_queues: Vec<usize>,
    /// Queues whose head was rejected for a non-wait reason during Phase 3
    /// (incompatibility, list limit, or unready translation); never retried
    /// within the same flight.
    rejected_hard_queues: Vec<usize>,
    /// Per-queue `heap_marks` floors raised by waits taken along in this step.
    raised_floors: Vec<(usize, u64)>,
    /// Pending folded queue heads (`Job::Lists` still translating) eligible
    /// for the bounded GPU-busy lookahead wait (`PORTSIDE_JOIN_WAIT_US`).
    pending_waits: Vec<W::Ask>,
}

impl<W: Work> Default for StepScratch<W> {
    fn default() -> Self {
        Self {
            heads: Vec::new(),
            seen_overflow: Vec::new(),
            pending: VecDeque::new(),
            polled_extern: false,
            rejected_wait_queues: Vec::new(),
            rejected_hard_queues: Vec::new(),
            raised_floors: Vec::new(),
            pending_waits: Vec::new(),
        }
    }
}

#[inline]
fn raise_local_floor(floors: &mut Vec<(usize, u64)>, queue: usize, mark: u64) {
    match floors.iter_mut().find(|f| f.0 == queue) {
        Some(f) => f.1 = f.1.max(mark),
        None => floors.push((queue, mark)),
    }
}

/// Brief spin-yield count before entering backoff sleeps when blocked entries
/// may be satisfied by a CPU memory write (e.g. `Job::Value`) without calling
/// [`Lane::wake`].
const POLL_SPIN_YIELDS: usize = 8;
/// Upper bound on the yield-poll phase for external-memory waits (`Job::Value`)
/// before parking in `Condvar::wait_timeout`, ensuring `< 50 µs` wake latency
/// even on Windows where `WaitOnAddress` rounds sub-millisecond timeouts up to
/// `1 ms`.
const POLL_EXTERN_YIELD_BUDGET: Duration = Duration::from_micros(40);
/// Progressive condvar poll timeouts once the initial spin/yield window
/// elapses, settling at `1 ms` for genuinely idle waits with zero CPU burn.
const POLL_TIMEOUTS: [Duration; 5] = [
    Duration::from_micros(50),
    Duration::from_micros(100),
    Duration::from_micros(250),
    Duration::from_micros(500),
    Duration::from_millis(1),
];

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Times a look at the line was asked for; atomic so [`Lane::wake`] never
    /// contends on `self.state` while the submit thread is already active.
    asked: AtomicU64,
    /// Mirrors `!state.items.is_empty()` under `self.state` so [`Lane::wake`]
    /// exits lock-free when the line is empty.
    has_items: AtomicBool,
    /// True only while [`Lane::serve`] is sleeping in `self.work.wait*`.
    waiting: AtomicBool,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: Vec::new(),
                served: 0,
                presents: 0,
                runs: 0,
                moved_waiters: 0,
                floors: Vec::new(),
            }),
            asked: AtomicU64::new(0),
            has_items: AtomicBool::new(false),
            waiting: AtomicBool::new(false),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Zero-allocation fast path for adding a single entry to the line.
    pub(super) fn push_one(&self, queue: usize, what: W) {
        let mark = if what.runs() { W::mark_now() } else { 0 };
        let wake = {
            let mut state = self.lock();
            Self::put(&mut state, queue, what, mark);
            self.has_items.store(true, SeqCst);
            self.asked.fetch_add(1, SeqCst);
            self.waiting.load(Relaxed)
        };
        if wake {
            self.work.notify_one();
        }
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let wake = {
            let mut state = self.lock();
            for what in what {
                Self::put(&mut state, queue, what, mark);
            }
            if !state.items.is_empty() {
                self.has_items.store(true, SeqCst);
            }
            self.asked.fetch_add(1, SeqCst);
            self.waiting.load(Relaxed)
        };
        if wake {
            self.work.notify_one();
        }
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let wake = {
            let mut state = self.lock();
            if always || state.running.contains(&queue) || state.items.iter().any(|e| e.queue == queue) {
                Self::put(&mut state, queue, what, 0);
                self.has_items.store(true, SeqCst);
            } else {
                now();
            }
            self.asked.fetch_add(1, SeqCst);
            self.waiting.load(Relaxed)
        };
        if wake {
            self.work.notify_one();
        }
    }

    /// Has the line looked at: something an entry stands at may have moved.
    /// Lock-free unless the submit thread is currently asleep in `self.work`.
    pub(super) fn wake(&self) {
        if !self.has_items.load(SeqCst) {
            return;
        }
        self.asked.fetch_add(1, SeqCst);
        if self.waiting.load(SeqCst) {
            // Take the mutex before notifying so `serve()` cannot miss the
            // signal between setting `waiting = true` and entering `wait`.
            let _state = self.lock();
            self.work.notify_one();
        }
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_empty() {
            return;
        }
        let folded: Vec<W::Ask> = state
            .items
            .iter()
            .filter(|e| e.what.folded())
            .filter_map(|e| e.what.ask())
            .collect();
        if !folded.is_empty() {
            drop(state);
            folded.iter().for_each(W::settle);
            state = self.lock();
            if state.items.is_empty() && state.running.is_empty() {
                return;
            }
        }
        let ticket = self.asked.fetch_add(1, SeqCst) + 1;
        if self.waiting.load(Relaxed) {
            self.work.notify_one();
        }
        state.moved_waiters += 1;
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.moved_waiters -= 1;
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        if state.presents <= most {
            return;
        }
        state.moved_waiters += 1;
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.moved_waiters -= 1;
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        if state.runs <= most || state.served >= self.asked.load(Acquire) {
            return;
        }
        state.moved_waiters += 1;
        while state.runs > most && state.served < self.asked.load(Acquire) {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.moved_waiters -= 1;
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        let mut scratch = StepScratch::default();
        let mut poll_step: usize = 0;
        let mut extern_spin_until: Option<Instant> = None;
        let mut last_next: u64 = 0;
        let mut ahead = Ahead::new(W::idle_every());
        loop {
            let (asked, limit, served_before) = {
                let mut state = self.lock();
                loop {
                    if state.next != last_next {
                        last_next = state.next;
                        poll_step = 0;
                        extern_spin_until = None;
                    }
                    let asked = self.asked.load(SeqCst);
                    if asked != state.served {
                        break (asked, state.next, state.served);
                    }
                    if state.items.is_empty() {
                        poll_step = 0;
                        extern_spin_until = None;
                        // Nothing to prepare: work ahead, until something comes.
                        if ahead.due() {
                            drop(state);
                            self.idle_round(asked, &mut ahead);
                            state = self.lock();
                            continue;
                        }
                        // Dekker handshake: publish `waiting = true` before
                        // re-checking `asked` so concurrent `wake()` never misses.
                        self.waiting.store(true, SeqCst);
                        let asked = self.asked.load(SeqCst);
                        if asked != state.served {
                            self.waiting.store(false, Relaxed);
                            break (asked, state.next, state.served);
                        }
                        state = match ahead.wait() {
                            Some(timeout) => self.work.wait_timeout(state, timeout).unwrap_or_else(|e| e.into_inner()).0,
                            None => self.work.wait(state).unwrap_or_else(|e| e.into_inner()),
                        };
                        self.waiting.store(false, Relaxed);
                        continue;
                    }

                    // Non-empty line with all queue heads blocked: it may stand
                    // at a `Job::Value` the CPU writes without calling `wake()`.
                    if poll_step == 0 {
                        let limit = state.next;
                        let served = state.served;
                        drop(state);
                        for _ in 0..POLL_SPIN_YIELDS {
                            std::hint::spin_loop();
                        }
                        poll_step = 1;
                        break (asked, limit, served);
                    }
                    if poll_step == 1 && scratch.polled_extern {
                        let now = Instant::now();
                        let deadline = *extern_spin_until
                            .get_or_insert_with(|| now + POLL_EXTERN_YIELD_BUDGET);
                        if now < deadline {
                            let limit = state.next;
                            let served = state.served;
                            drop(state);
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            std::thread::yield_now();
                            break (asked, limit, served);
                        }
                        extern_spin_until = None;
                        poll_step = 2;
                    }

                    // What the heads stand at is told (`wake`), not only
                    // written in memory, which is looked at quickly
                    // (`polled_extern`): work ahead meanwhile.
                    if !scratch.polled_extern && ahead.due() {
                        drop(state);
                        self.idle_round(asked, &mut ahead);
                        state = self.lock();
                        continue;
                    }

                    // Dekker handshake: publish `waiting = true` before
                    // re-checking `asked` so concurrent `wake()` never misses.
                    self.waiting.store(true, SeqCst);
                    let asked = self.asked.load(SeqCst);
                    if asked != state.served {
                        self.waiting.store(false, Relaxed);
                        break (asked, state.next, state.served);
                    }
                    let timeout_idx = if scratch.polled_extern {
                        poll_step.saturating_sub(2)
                    } else {
                        poll_step.saturating_sub(1)
                    }
                    .min(POLL_TIMEOUTS.len() - 1);
                    let timeout = POLL_TIMEOUTS[timeout_idx];
                    let (back, out) = self
                        .work
                        .wait_timeout(state, timeout)
                        .unwrap_or_else(|e| e.into_inner());
                    state = back;
                    self.waiting.store(false, Relaxed);
                    if out.timed_out() {
                        poll_step = poll_step.saturating_add(1);
                        break (self.asked.load(SeqCst), state.next, state.served);
                    }
                }
            };
            let progressed = self.look_with(limit, &mut scratch);
            if progressed {
                poll_step = 0;
                extern_spin_until = None;
                ahead.entry_done();
            }
            if progressed || asked > served_before {
                let notify = {
                    let mut state = self.lock();
                    state.served = state.served.max(asked);
                    state.moved_waiters > 0
                };
                if notify {
                    self.moved.notify_all();
                }
            }
        }
    }

    /// A round of [`Work::idle`] with the line as it was when `asked` was
    /// read (nothing free to run, everything asked for looked at): it stops
    /// once anything is asked for again (an entry put in, a wake, a drain).
    fn idle_round(&self, asked: u64, ahead: &mut Ahead) {
        W::idle(&|| self.asked.load(SeqCst) != asked);
        ahead.round = Instant::now();
    }

    /// Does what is free to run of the entries before number `limit`.
    #[cfg(test)]
    fn look(&self, limit: u64) {
        let mut scratch = StepScratch::default();
        let _ = self.look_with(limit, &mut scratch);
    }

    fn look_with(&self, limit: u64, scratch: &mut StepScratch<W>) -> bool {
        let mut progressed = false;
        while self.step(limit, scratch) {
            progressed = true;
        }
        progressed
    }

    /// Inserts unfolded `parts` (replacing `old_runs` from a removed folded
    /// entry) in their exact sequence-number position while holding `state`.
    fn insert_unfolded(
        &self,
        state: &mut State<W>,
        number: u64,
        queue: usize,
        old_runs: usize,
        mark: u64,
        parts: impl IntoIterator<Item = W>,
    ) {
        let mut at = state
            .items
            .iter()
            .position(|e| e.number >= number)
            .unwrap_or(state.items.len());
        state.runs -= old_runs;
        for what in parts {
            state.presents += usize::from(what.shows());
            state.runs += usize::from(what.runs());
            state.items.insert(at, Entry { number, queue, what, mark });
            at += 1;
        }
        if !state.items.is_empty() {
            self.has_items.store(true, SeqCst);
        }
    }

    /// Runs `entry.what.unfold()` outside the lane mutex so title threads can
    /// keep enqueuing work while lists are detached.
    fn unfold_entry(entry: Entry<W>) -> (u64, usize, usize, u64, Vec<W>) {
        let began = Instant::now();
        let (number, queue, runs, mark) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
        let parts = entry.what.unfold();
        STATS[UNFOLDING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        (number, queue, runs, mark, parts)
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64, scratch: &mut StepScratch<W>) -> bool {
        scratch.heads.clear();
        scratch.seen_overflow.clear();
        scratch.pending.clear();
        scratch.rejected_wait_queues.clear();
        scratch.rejected_hard_queues.clear();
        scratch.raised_floors.clear();
        scratch.pending_waits.clear();
        scratch.polled_extern = false;
        let mut seen_inline = [0usize; 16];
        let mut seen_len = 0usize;
        // Whether one of the queue heads stands for others not known yet.
        let mut folded = false;
        let mut has_show = false;
        let first: u64;
        let forces = super::forces();

        // Phase 1: Single-lock fast path — evaluate lock-free `try_ready_fast`
        // directly while scanning queue heads and pop on hit in O(1) at front,
        // simultaneously capturing `state.floor(queue)` under the same lock.
        let picked = {
            let mut state = self.lock();
            let Some(front) = state.items.front() else {
                return false;
            };
            if front.number >= limit {
                return false;
            }
            first = front.number;
            let mut fast_idx: Option<usize> = None;
            let mut unknown_head = false;
            for (idx, e) in state.items.iter().enumerate() {
                if e.number >= limit {
                    break;
                }
                has_show |= e.what.shows();
                let seen = seen_inline[..seen_len].contains(&e.queue)
                    || scratch.seen_overflow.contains(&e.queue);
                if seen {
                    continue;
                }
                if seen_len < seen_inline.len() {
                    seen_inline[seen_len] = e.queue;
                    seen_len += 1;
                } else {
                    scratch.seen_overflow.push(e.queue);
                }
                folded |= e.what.folded();
                if !unknown_head {
                    match e.what.try_ready_fast() {
                        Some(true) => {
                            let ready = !e.what.shows() || e.number == first || !forces;
                            if ready {
                                fast_idx = Some(idx);
                                break;
                            }
                            continue;
                        }
                        Some(false) => continue,
                        None => {
                            unknown_head = true;
                            scratch.polled_extern = true;
                        }
                    }
                }
                scratch.heads.push(Head {
                    number: e.number,
                    ask: e.what.ask(),
                    shows: e.what.shows(),
                });
            }
            if let Some(idx) = fast_idx {
                let entry = if idx == 0 {
                    state.items.pop_front()
                } else {
                    state.items.remove(idx)
                };
                if state.items.is_empty() {
                    self.has_items.store(false, SeqCst);
                }
                entry.map(|entry| {
                    let floor = state.floor(entry.queue);
                    state.running.clear();
                    state.running.push(entry.queue);
                    (entry, false, floor)
                })
            } else if scratch.heads.is_empty() {
                if !folded && forces && has_show {
                    let entry = state.items.pop_front();
                    if state.items.is_empty() {
                        self.has_items.store(false, SeqCst);
                    }
                    entry.map(|entry| {
                        let floor = state.floor(entry.queue);
                        state.running.clear();
                        state.running.push(entry.queue);
                        (entry, true, floor)
                    })
                } else {
                    return false;
                }
            } else {
                None
            }
        };

        let (mut entry, forced, floor) = match picked {
            Some(p) => p,
            None => {
                let ready = scratch.heads.iter().find(|head| match &head.ask {
                    Some(ask) => W::met(ask),
                    // A present comes behind everything given before it.
                    None => !head.shows || head.number == first || !forces,
                });
                let chosen = match ready {
                    Some(head) => Some((head.number, false)),
                    None => (!folded && forces && has_show).then_some((first, true)),
                };
                // Drop cloned `Ask` handles before re-acquiring the mutex.
                scratch.heads.clear();
                let Some((number, forced)) = chosen else {
                    return false;
                };
                let mut state = self.lock();
                let Some(at) = state.items.iter().position(|e| e.number == number) else {
                    return false;
                };
                let Some(entry) = (if at == 0 {
                    state.items.pop_front()
                } else {
                    state.items.remove(at)
                }) else {
                    return false;
                };
                if state.items.is_empty() {
                    self.has_items.store(false, SeqCst);
                }
                let floor = state.floor(entry.queue);
                state.running.clear();
                state.running.push(entry.queue);
                (entry, forced, floor)
            }
        };

        let mut state_shows_held = usize::from(entry.what.shows());
        let mut state_runs_held = usize::from(entry.what.runs());
        // The highest mark of what it is made of (`crate::heap_marks`).
        let mut mark = entry.mark.max(floor);

        // Phase 2: Unfold outside `self.state`. When the first unfolded part
        // is already ready to run (the 99% `Job::Run` case), execute it
        // directly without round-tripping through `state.items` or waking
        // waiters early.
        if entry.what.folded() {
            let (number, queue, old_runs, old_mark, parts) = Self::unfold_entry(entry);
            let mut iter = parts.into_iter();
            let Some(first_part) = iter.next() else {
                let notify = {
                    let mut state = self.lock();
                    state.running.clear();
                    state.presents -= state_shows_held;
                    state.runs -= old_runs;
                    state.moved_waiters > 0
                };
                if notify {
                    self.moved.notify_all();
                }
                return true;
            };
            let first_ready = !first_part.folded()
                && !first_part.shows()
                && match first_part.try_ready_fast() {
                    Some(r) => r,
                    None => first_part.ask().is_none_or(|ask| W::met(&ask)),
                };
            if !first_ready {
                let notify = {
                    let mut state = self.lock();
                    state.running.clear();
                    state.presents -= state_shows_held;
                    self.insert_unfolded(
                        &mut state,
                        number,
                        queue,
                        old_runs,
                        old_mark,
                        std::iter::once(first_part).chain(iter),
                    );
                    state.moved_waiters > 0
                };
                if notify {
                    self.moved.notify_all();
                }
                return true;
            }
            scratch.pending.extend(iter);
            entry = Entry {
                number,
                queue,
                what: first_part,
                mark: old_mark,
            };
            mark = old_mark.max(floor);
            state_runs_held = old_runs;
        }

        if entry.what.ask().is_some() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            mark = mark.max(later);
            raise_local_floor(&mut scratch.raised_floors, entry.queue, later);
        }

        // Phase 3: Coalesce what follows (`take_along`), trying any remaining
        // unfolded parts from `entry` first and peeking under the lock via
        // `maybe_take_along` before removing from `state.items`. When
        // single-engine cross-queue joining is enabled
        // (`can_take_along_cross_queue`), heads of other queues are also
        // eligible while strictly preserving per-queue FIFO order, dependency
        // order, `Present` boundaries, and active CPU fence-waiter boundaries.
        let mut can_continue = entry.what.can_take_along() && !forced;
        let can_cross = can_continue && entry.what.can_take_along_cross_queue();
        let mut waited_this_flight = Duration::ZERO;

        if can_continue {
            let mut pending_rejected: Option<W> = None;
            while let Some(what) = scratch.pending.pop_front() {
                if entry.what.holds_waited_signal() || what.blocks_coalesce_for_waiter() {
                    pending_rejected = Some(what);
                    can_continue = false;
                    break;
                }
                let waits = what.ask().is_some() && what.raises();
                match entry.what.take_along(what) {
                    Ok(_run) => {
                        if waits {
                            let later = W::mark_later();
                            mark = mark.max(later);
                            raise_local_floor(&mut scratch.raised_floors, entry.queue, later);
                        }
                    }
                    Err(rejected) => {
                        pending_rejected = Some(rejected);
                        break;
                    }
                }
            }
            if let Some(rejected) = pending_rejected {
                let is_wait = rejected.ask().is_some() && !rejected.folded();
                scratch.pending.push_front(rejected);
                if can_continue && can_cross {
                    if is_wait {
                        scratch.rejected_wait_queues.push(entry.queue);
                    } else {
                        scratch.rejected_hard_queues.push(entry.queue);
                    }
                } else {
                    can_continue = false;
                }
            }
        }
        if !scratch.pending.is_empty() {
            let mut state = self.lock();
            self.insert_unfolded(
                &mut state,
                entry.number,
                entry.queue,
                0,
                entry.mark,
                scratch.pending.drain(..),
            );
        }

        while can_continue {
            if entry.what.holds_waited_signal() {
                break;
            }
            scratch.pending_waits.clear();
            let lookahead_budget_us = entry.what.lookahead_wait_us();
            let can_lookahead = lookahead_budget_us > 0
                && waited_this_flight < Duration::from_micros(lookahead_budget_us);

            let picked_next = {
                let mut state = self.lock();
                scratch.seen_overflow.clear();
                let mut seen_inline = [0usize; 16];
                let mut seen_len = 0usize;
                let mut found: Option<usize> = None;

                for (idx, e) in state.items.iter().enumerate() {
                    if e.number >= limit {
                        break;
                    }
                    // NEVER cross `Job::Present` or a `Job::Signal` when a CPU
                    // thread is actively waiting on a fence.
                    if e.what.shows() || e.what.blocks_coalesce_for_waiter() {
                        break;
                    }
                    // NEVER reorder within a single queue: only inspect the
                    // head (earliest remaining entry) of each queue.
                    let seen = seen_inline[..seen_len].contains(&e.queue)
                        || scratch.seen_overflow.contains(&e.queue);
                    if seen {
                        continue;
                    }
                    if seen_len < seen_inline.len() {
                        seen_inline[seen_len] = e.queue;
                        seen_len += 1;
                    } else {
                        scratch.seen_overflow.push(e.queue);
                    }

                    if !can_cross && e.queue != entry.queue {
                        continue;
                    }
                    if scratch.rejected_hard_queues.contains(&e.queue)
                        || scratch.rejected_wait_queues.contains(&e.queue)
                    {
                        continue;
                    }
                    if entry.what.maybe_take_along(&e.what) {
                        found = Some(idx);
                        break;
                    }
                    // Bounded GPU-busy lookahead candidate: queue head is an
                    // already-submitted folded entry (`Job::Lists`) waiting
                    // only on `thin` translation.
                    if can_lookahead
                        && e.what.folded()
                        && e.what.try_ready_fast() == Some(false)
                        && let Some(ask) = e.what.ask()
                    {
                        scratch.pending_waits.push(ask);
                    }
                }

                match found {
                    Some(at) => {
                        let item = if at == 0 {
                            state.items.pop_front()
                        } else {
                            state.items.remove(at)
                        };
                        if state.items.is_empty() {
                            self.has_items.store(false, SeqCst);
                        }
                        item.map(|item| {
                            if !state.running.contains(&item.queue) {
                                state.running.push(item.queue);
                            }
                            let q_floor = state.floor(item.queue);
                            (item, q_floor)
                        })
                    }
                    None => None,
                }
            };

            let Some((next, next_floor)) = picked_next else {
                if !scratch.pending_waits.is_empty() && can_lookahead {
                    let max_wait = Duration::from_micros(lookahead_budget_us);
                    let remaining = max_wait.saturating_sub(waited_this_flight);
                    if !remaining.is_zero() {
                        let wait_started = Instant::now();
                        let deadline = wait_started + remaining;
                        let mut any_ready = false;
                        loop {
                            if scratch.pending_waits.iter().any(W::met) {
                                any_ready = true;
                                break;
                            }
                            if !entry.what.lookahead_still_ok() || Instant::now() >= deadline {
                                break;
                            }
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            std::thread::yield_now();
                        }
                        waited_this_flight += wait_started.elapsed();
                        scratch.pending_waits.clear();
                        if any_ready {
                            STATS[LOOKAHEAD_HITS].fetch_add(1, Relaxed);
                            continue;
                        }
                    } else {
                        scratch.pending_waits.clear();
                    }
                } else {
                    scratch.pending_waits.clear();
                }
                break;
            };
            // Drop any cloned `Ask` handles collected before `found` hit.
            scratch.pending_waits.clear();

            if next.what.folded() {
                let free = match next.what.try_ready_fast() {
                    Some(r) => r,
                    None => next.what.ask().is_none_or(|ask| W::met(&ask)),
                };
                if !free {
                    let next_queue = next.queue;
                    let mut state = self.lock();
                    let at = state
                        .items
                        .iter()
                        .position(|e| e.number >= next.number)
                        .unwrap_or(state.items.len());
                    state.items.insert(at, next);
                    self.has_items.store(true, SeqCst);
                    if can_cross {
                        scratch.rejected_hard_queues.push(next_queue);
                        continue;
                    }
                    break;
                }
                let next_shows = usize::from(next.what.shows());
                let (number, queue, old_runs, theirs, parts) = Self::unfold_entry(next);
                let mut iter = parts.into_iter();
                let mut stopped: Option<W> = None;
                let mut took_progress = false;
                for what in &mut iter {
                    if entry.what.holds_waited_signal() || what.blocks_coalesce_for_waiter() {
                        stopped = Some(what);
                        can_continue = false;
                        break;
                    }
                    let waits = what.ask().is_some() && what.raises();
                    let is_run_or_signal = what.runs() || what.ask().is_none();
                    match entry.what.take_along(what) {
                        Ok(run) => {
                            if run {
                                mark = mark.max(theirs).max(next_floor);
                                if queue != entry.queue {
                                    STATS[CROSS_JOINED].fetch_add(1, Relaxed);
                                }
                            } else {
                                mark = mark.max(theirs);
                            }
                            if is_run_or_signal {
                                took_progress = true;
                            }
                            if waits {
                                let later = W::mark_later();
                                mark = mark.max(later);
                                raise_local_floor(&mut scratch.raised_floors, queue, later);
                            }
                        }
                        Err(rejected) => {
                            stopped = Some(rejected);
                            break;
                        }
                    }
                }
                if took_progress {
                    scratch.rejected_wait_queues.clear();
                }
                if let Some(rejected) = stopped {
                    let is_wait = rejected.ask().is_some() && !rejected.folded();
                    let mut state = self.lock();
                    state.presents -= next_shows;
                    self.insert_unfolded(
                        &mut state,
                        number,
                        queue,
                        old_runs,
                        theirs,
                        std::iter::once(rejected).chain(iter),
                    );
                    if can_continue && can_cross {
                        if is_wait {
                            scratch.rejected_wait_queues.push(queue);
                        } else {
                            scratch.rejected_hard_queues.push(queue);
                        }
                        continue;
                    }
                    break;
                }
                state_shows_held += next_shows;
                state_runs_held += old_runs;
                continue;
            }
            let Entry {
                number,
                queue,
                what,
                mark: theirs,
            } = next;
            let next_shows = usize::from(what.shows());
            let next_runs = usize::from(what.runs());
            let waits = what.ask().is_some() && what.raises();
            let is_run_or_signal = what.runs() || what.ask().is_none();
            match entry.what.take_along(what) {
                Ok(run) => {
                    state_shows_held += next_shows;
                    state_runs_held += next_runs;
                    if run {
                        mark = mark.max(theirs).max(next_floor);
                        if queue != entry.queue {
                            STATS[CROSS_JOINED].fetch_add(1, Relaxed);
                        }
                    } else {
                        mark = mark.max(theirs);
                    }
                    if is_run_or_signal {
                        scratch.rejected_wait_queues.clear();
                    }
                    if waits {
                        let later = W::mark_later();
                        mark = mark.max(later);
                        raise_local_floor(&mut scratch.raised_floors, queue, later);
                    }
                }
                Err(what) => {
                    let is_wait = what.ask().is_some() && !what.folded();
                    let stop_for_waiter =
                        what.blocks_coalesce_for_waiter() || entry.what.holds_waited_signal();
                    let mut state = self.lock();
                    let at = state
                        .items
                        .iter()
                        .position(|e| e.number >= number)
                        .unwrap_or(state.items.len());
                    state.items.insert(
                        at,
                        Entry {
                            number,
                            queue,
                            what,
                            mark: theirs,
                        },
                    );
                    self.has_items.store(true, SeqCst);
                    if can_cross && !stop_for_waiter {
                        if is_wait {
                            scratch.rejected_wait_queues.push(queue);
                        } else {
                            scratch.rejected_hard_queues.push(queue);
                        }
                        continue;
                    }
                    break;
                }
            }
        }

        if entry.what.runs() {
            entry.what.marked(mark);
        }
        entry.what.go(forced);
        let notify = {
            let mut state = self.lock();
            state.running.clear();
            for (q, q_floor) in scratch.raised_floors.drain(..) {
                state.raise(q, q_floor);
            }
            state.presents -= state_shows_held;
            state.runs -= state_runs_held;
            state.moved_waiters > 0
        };
        if notify {
            self.moved.notify_all();
        }
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission to the queue (its address) waits for a memory
    /// value.
    Value(usize, crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, the signals given behind them, and (once another
    /// `Run` is checked for joining) the sorted, coalesced ranges written by
    /// all lists already in this job so joining stays O(P) instead of O(P²).
    Joined(
        usize,
        Vec<crate::list::Detached>,
        Vec<usize>,
        Vec<usize>,
        Vec<(usize, u64)>,
        Option<Vec<(usize, usize)>>,
    ),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

thread_local! {
    /// Reusable sorted/coalesced written-range scratch buffer recycled across
    /// `Job::Joined` executions on the single `portside-submit` thread.
    static WRITTEN_POOL: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn take_written() -> Vec<(usize, usize)> {
    WRITTEN_POOL.with(|pool| {
        let mut buf = std::mem::take(&mut *pool.borrow_mut());
        buf.clear();
        buf
    })
}

#[inline]
fn recycle_written(mut buf: Vec<(usize, usize)>) {
    buf.clear();
    if buf.capacity() <= 4096 {
        WRITTEN_POOL.with(|pool| {
            let mut slot = pool.borrow_mut();
            if buf.capacity() > slot.capacity() {
                *slot = buf;
            }
        });
    }
}

/// Calls `f` with the `&HostList` slice in `order` without heap allocation when
/// `order.len() <= 16` (the common case for submissions).
#[inline]
fn with_host_lists<R>(
    lists: &[crate::list::Detached],
    order: &[usize],
    f: impl FnOnce(&[&crate::host::HostList]) -> R,
) -> R {
    let Some(&first_idx) = order.first() else {
        return f(&[]);
    };
    if order.len() <= 16 {
        let mut stack = [lists[first_idx].host(); 16];
        for (dst, &i) in stack.iter_mut().zip(order).skip(1) {
            *dst = lists[i].host();
        }
        f(&stack[..order.len()])
    } else {
        let heap: Vec<&crate::host::HostList> = order.iter().map(|&i| lists[i].host()).collect();
        f(&heap)
    }
}

fn check_value_along(
    queue: usize,
    lists: &[crate::list::Detached],
    order: &[usize],
    wait: &crate::list::ValueWait,
) -> bool {
    let met = wait.met();
    let ahead = !met && crate::host::late_met_known(wait) == Some(true);
    let will_meet = || {
        order
            .iter()
            .rev()
            .any(|&i| crate::host::will_meet(lists[i].host(), wait))
    };
    if !met && !ahead && !will_meet() {
        return false;
    }
    // Met by a flight in the air: on a queue of its own the submission would
    // wait for it.
    if ahead && crate::host::two_queues::on() && !will_meet() {
        crate::host::two_queues::value_passed(queue, wait);
    }
    true
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(_, wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    #[inline]
    fn try_ready_fast(&self) -> Option<bool> {
        match self {
            Job::Lists(_, recordings) => Some(recordings.iter().all(|r| r.done())),
            &Job::Wait(fence, value) => Some(crate::fence::completed(fence as This) >= value),
            // `super::value_met` may call `host::late_met`; evaluate outside the lane mutex.
            Job::Value(..) => None,
            _ => Some(true),
        }
    }

    #[inline]
    fn can_take_along(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..)) && join_limits().0 >= 2
    }

    #[inline]
    fn can_take_along_cross_queue(&self) -> bool {
        self.can_take_along() && join_cross_queue() && !crate::host::two_queues::real()
    }

    #[inline]
    fn blocks_coalesce_for_waiter(&self) -> bool {
        matches!(
            self,
            &Job::Signal(fence, _)
                if crate::fence::fence_has_waiters(fence) || crate::fence::has_active_waiters()
        )
    }

    #[inline]
    fn holds_waited_signal(&self) -> bool {
        match self {
            Job::Joined(_, _, _, _, signals, _) if !signals.is_empty() => {
                crate::fence::has_active_waiters()
                    || signals
                        .iter()
                        .any(|&(f, _)| crate::fence::fence_has_waiters(f))
            }
            _ => false,
        }
    }

    #[inline]
    fn lookahead_wait_us(&self) -> u64 {
        let us = join_wait_us();
        if us == 0 {
            return 0;
        }
        // CRITICAL GUARD: if the GPU is idle OR any title CPU thread is
        // actively waiting on a fence, submit IMMEDIATELY with zero added
        // lookahead latency.
        if !crate::host::awake::gpu_busy() || crate::fence::has_active_waiters() {
            return 0;
        }
        let (most, most_lists) = join_limits();
        let (count, cur_lists) = match self {
            Job::Run(_, _, cur) => (1, cur.len()),
            Job::Joined(_, _, cur, parts, _, _) => (1 + parts.len(), cur.len()),
            _ => return 0,
        };
        if count < most && cur_lists < most_lists {
            us
        } else {
            0
        }
    }

    #[inline]
    fn maybe_take_along(&self, next: &Job) -> bool {
        if self.holds_waited_signal() {
            return false;
        }
        match next {
            Job::Present(..) | Job::Joined(..) => false,
            Job::Lists(_, recordings) => {
                let (most, most_lists) = join_limits();
                let (count, cur_lists) = match self {
                    Job::Run(_, _, cur) => (1, cur.len()),
                    Job::Joined(_, _, cur, parts, _, _) => (1 + parts.len(), cur.len()),
                    _ => return false,
                };
                count < most && cur_lists < most_lists && recordings.iter().all(|r| r.done())
            }
            &Job::Wait(fence, value) => {
                crate::fence::completed(fence as This) >= value
                    || matches!(
                        self,
                        Job::Joined(_, _, _, _, signals, _)
                            if signals.iter().any(|&(f, v)| f == fence && v >= value)
                    )
            }
            Job::Run(_, _, order) => {
                let (most, most_lists) = join_limits();
                if most < 2 {
                    return false;
                }
                let (count, cur_lists) = match self {
                    Job::Run(_, _, cur) => (1, cur.len()),
                    Job::Joined(_, _, cur, parts, _, _) => (1 + parts.len(), cur.len()),
                    _ => return false,
                };
                count < most && cur_lists + order.len() <= most_lists
            }
            &Job::Signal(fence, _) => {
                !crate::fence::fence_has_waiters(fence) && !crate::fence::has_active_waiters()
            }
            Job::Value(..) => true,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let jobs = if recordings.len() <= 16 {
            let mut lists = [std::ptr::null(); 16];
            for (dst, r) in lists.iter_mut().zip(recordings.iter()) {
                *dst = r.back();
            }
            jobs_of(queue as This, &lists[..recordings.len()])
        } else {
            let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
            jobs_of(queue as This, &lists)
        };
        // It stood for one submission not begun. Avoid touching `QUEUED` when
        // the net delta is zero (the common 1-run case).
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        if runs > 1 {
            QUEUED.fetch_add(runs - 1, Relaxed);
        } else if runs == 0 {
            QUEUED.fetch_sub(1, Relaxed);
        }
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the line does what is before
        // the part behind the wait.)
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::heap_marks::on() {
            return true;
        }
        match self {
            Job::Value(_, wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::heap_marks::set_mark(mark);
    }

    /// `PORTSIDE_SUBMIT_EARLY` (`crate::watch::idle_every`, where it is read).
    fn idle_every() -> Option<Duration> {
        crate::watch::idle_every()
    }

    /// The write watch asked ahead: what the title wrote since the
    /// submissions' last askings is in the journal when the next one asks
    /// (`crate::watch::ask_idle`, which says why nothing is lost by it).
    fn idle(stop: &dyn Fn() -> bool) {
        let began = Instant::now();
        let (asked, found, cut) = {
            let _round = crate::timeline::span("the line: asking the write watch ahead");
            crate::watch::ask_idle(stop)
        };
        STATS[AHEAD_ROUNDS].fetch_add(1, Relaxed);
        STATS[AHEAD_ASKED].fetch_add(asked, Relaxed);
        STATS[AHEAD_FOUND].fetch_add(found, Relaxed);
        STATS[AHEAD_CUT].fetch_add(u64::from(cut), Relaxed);
        STATS[AHEAD_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = join_limits();
        if most < 2
            || !matches!(self, Job::Run(..) | Job::Joined(..))
            || self.holds_waited_signal()
        {
            return Err(next);
        }
        // Check eligibility and update accumulated `written` ranges in a single
        // pass without allocating temporary `Vec<&HostList>` buffers or
        // building `runs` twice.
        let mut next_written: Option<Vec<(usize, usize)>> = None;
        let can_merge = match self {
            Job::Run(queue, lists, order) => {
                let queue = *queue;
                match &next {
                    Job::Value(_, wait) => check_value_along(queue, lists, order, wait),
                    &Job::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
                    &Job::Signal(fence, _) => {
                        !crate::fence::fence_has_waiters(fence)
                            && !crate::fence::has_active_waiters()
                    }
                    Job::Run(_, more, more_order) => {
                        if order.len() + more_order.len() > most_lists {
                            false
                        } else {
                            let mut written = take_written();
                            with_host_lists(lists, order, |ahead| {
                                crate::host::written_ranges_of(ahead, &mut written);
                            });
                            let ok = with_host_lists(more, more_order, |runs| {
                                if crate::host::joinable_with_written(&written, runs) {
                                    crate::host::written_ranges_of(runs, &mut written);
                                    true
                                } else {
                                    false
                                }
                            });
                            if ok {
                                next_written = Some(written);
                            } else {
                                recycle_written(written);
                            }
                            ok
                        }
                    }
                    Job::Joined(..) | Job::Present(..) | Job::Lists(..) => false,
                }
            }
            Job::Joined(queue, lists, order, parts, signals, written_slot) => {
                let queue = *queue;
                let count = 1 + parts.len();
                match &next {
                    Job::Value(_, wait) => check_value_along(queue, lists, order, wait),
                    &Job::Wait(fence, value) => {
                        crate::fence::completed(fence as This) >= value
                            || signals.iter().any(|&(f, v)| f == fence && v >= value)
                    }
                    &Job::Signal(fence, _) => {
                        !crate::fence::fence_has_waiters(fence)
                            && !crate::fence::has_active_waiters()
                    }
                    Job::Run(_, more, more_order) => {
                        if count >= most || order.len() + more_order.len() > most_lists {
                            false
                        } else {
                            let written = written_slot.get_or_insert_with(|| {
                                let mut w = take_written();
                                with_host_lists(lists, order, |ahead| {
                                    crate::host::written_ranges_of(ahead, &mut w);
                                });
                                w
                            });
                            with_host_lists(more, more_order, |runs| {
                                if crate::host::joinable_with_written(written, runs) {
                                    crate::host::written_ranges_of(runs, written);
                                    true
                                } else {
                                    false
                                }
                            })
                        }
                    }
                    Job::Joined(..) | Job::Present(..) | Job::Lists(..) => false,
                }
            }
            _ => false,
        };
        if !can_merge {
            return Err(next);
        }
        let run = matches!(next, Job::Run(..));
        // Mutate `Job::Joined` in place without swapping through a dummy `Job`.
        if let Job::Joined(_, lists, order, parts, signals, _) = self {
            match next {
                Job::Run(_, more, then) => {
                    parts.push(order.len());
                    let base = lists.len();
                    order.extend(then.into_iter().map(|i| i + base));
                    lists.extend(more);
                    STATS[JOINED].fetch_add(1, Relaxed);
                }
                Job::Signal(fence, value) => signals.push((fence, value)),
                _ => {}
            }
            return Ok(run);
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let Job::Run(queue, mut lists, mut order) = taken else {
            *self = taken;
            return Err(next);
        };
        let mut parts = Vec::new();
        let mut signals = Vec::new();
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                let base = lists.len();
                order.extend(then.into_iter().map(|i| i + base));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals, next_written);
        Ok(run)
    }

    fn go(self, forced: bool) {
        if matches!(self, Job::Run(..) | Job::Joined(..)) {
            line_card_sync_wait();
        }
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Lists(..) => {}
            Job::Value(queue, wait) => {
                if !forced {
                    crate::host::two_queues::value_passed(queue, &wait);
                }
            }
            Job::Run(queue, lists, order) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                let after = crate::host::two_queues::take_after(queue);
                crate::host::two_queues::for_title(super::kind_of(queue), after, || match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                });
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals, written) => {
                if let Some(w) = written {
                    recycle_written(w);
                }
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                let after = crate::host::two_queues::take_after(queue);
                crate::host::two_queues::for_title(super::kind_of(queue), after, || match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                });
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    super::show_planes(&texture.texture, state, over, shown);
                }
                // (For `PORTSIDE_PRESENT_GPU_LAG`: what the card must finish for this present.)
                let sent = PRESENTS_SENT.load(Relaxed) + 1;
                PRESENT_MARKS[(sent % 64) as usize].store(crate::host::submissions().0, Release);
                PRESENTS_SENT.store(sent, Release);
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone.)
        crate::heap_marks::set_mark(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present; parts joined; what our thread spent taking the
/// lists of submissions whose translation was done out of the line.
static STATS: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Microseconds of [`Lane::unfold_entry`] (the lists detached, new host lists
/// given to the title's lists), run off-lock and counted separately from [`BUSY`].
const UNFOLDING: usize = 11;
/// Parts merged across distinct title queues on a single host engine
/// (`PORTSIDE_JOIN_CROSS_QUEUE`).
const CROSS_JOINED: usize = 12;
/// Bounded GPU-busy lookahead waits (`PORTSIDE_JOIN_WAIT_US`) that caught a
/// translating `Job::Lists` in time to merge it into the current flight.
const LOOKAHEAD_HITS: usize = 13;
/// Rounds of asking the write watch ahead while the line was idle
/// (`PORTSIDE_SUBMIT_EARLY`), the spans they asked about, those found
/// written, the rounds cut short by something coming, and their microseconds.
const AHEAD_ROUNDS: usize = 14;
const AHEAD_ASKED: usize = 15;
const AHEAD_FOUND: usize = 16;
const AHEAD_CUT: usize = 17;
const AHEAD_US: usize = 18;

/// Default joined-part and joined-list caps used when joining is enabled in
/// `crate::host::joins()` and the corresponding env var is not explicitly set.
const DEFAULT_JOIN_PARTS: usize = 16;
const DEFAULT_JOIN_LISTS: usize = 192;
/// Default bounded GPU-busy lookahead wait in microseconds for an already-queued
/// `Job::Lists` waiting on `thin` translation (`PORTSIDE_JOIN_WAIT_US`).
const DEFAULT_JOIN_WAIT_US: u64 = 300;

fn parse_join_limits_inner(
    host_limits: (usize, usize),
    parts_env: Option<usize>,
    lists_env: Option<usize>,
) -> (usize, usize) {
    let (host_parts, host_lists) = host_limits;
    // Never join when `crate::host::joins()` reports `< 2` (disabled or
    // `!ahead_of_writes()`), because `host::refresh_front()` relies on it.
    if host_parts < 2 {
        return (1, 1);
    }
    let parts = parts_env
        .map(|n| n.max(1))
        .unwrap_or_else(|| host_parts.max(DEFAULT_JOIN_PARTS));
    let lists = lists_env
        .map(|n| n.max(1))
        .unwrap_or_else(|| host_lists.max(DEFAULT_JOIN_LISTS));
    (parts, lists)
}

#[cfg(test)]
fn parse_join_limits(
    host_limits: (usize, usize),
    parts_env: Option<&str>,
    lists_env: Option<&str>,
) -> (usize, usize) {
    let parse = |raw: Option<&str>| raw.and_then(|v| v.trim().parse::<usize>().ok());
    parse_join_limits_inner(host_limits, parse(parts_env), parse(lists_env))
}

/// Effective `(max_parts, max_lists)` for flight coalescing, raising unset
/// defaults to `(16, 192)` while preserving explicit `PORTSIDE_JOIN_PARTS` /
/// `PORTSIDE_JOIN_LISTS` env overrides and `crate::host::joins()` gating.
#[inline]
fn join_limits() -> (usize, usize) {
    let host_limits = crate::host::joins();
    if host_limits.0 < 2 {
        return (1, 1);
    }
    static ENV_OVERRIDES: OnceLock<(Option<usize>, Option<usize>)> = OnceLock::new();
    let &(parts_env, lists_env) = ENV_OVERRIDES
        .get_or_init(|| (number("PORTSIDE_JOIN_PARTS"), number("PORTSIDE_JOIN_LISTS")));
    parse_join_limits_inner(host_limits, parts_env, lists_env)
}

fn parse_join_cross_queue(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF")
    )
}

/// Whether single-engine cross-title-queue joining is enabled
/// (`PORTSIDE_JOIN_CROSS_QUEUE`, default ON = `1`; `0` disables).
#[inline]
fn join_cross_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_join_cross_queue(std::env::var("PORTSIDE_JOIN_CROSS_QUEUE").ok().as_deref())
    })
}

fn parse_join_wait_us(raw: Option<&str>) -> u64 {
    match raw {
        Some(v) => v.trim().parse::<u64>().unwrap_or(DEFAULT_JOIN_WAIT_US),
        None => DEFAULT_JOIN_WAIT_US,
    }
}

/// Bounded lookahead wait in microseconds for an already-queued `Job::Lists`
/// waiting on `thin` translation while the GPU is busy
/// (`PORTSIDE_JOIN_WAIT_US`, default `300`; `0` disables).
#[inline]
fn join_wait_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| parse_join_wait_us(std::env::var("PORTSIDE_JOIN_WAIT_US").ok().as_deref()))
}

/// How many submissions may be in the line when a submit call returns
/// (`PORTSIDE_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("PORTSIDE_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`PORTSIDE_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("PORTSIDE_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`PORTSIDE_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("PORTSIDE_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("PORTSIDE_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("PORTSIDE_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("portside-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("portside-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (PORTSIDE_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push_one(queue, Job::Lists(queue, recordings));
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    if first == lists.len() {
        if first == 0 {
            return Vec::new();
        }
        let (taken, order) = crate::list::detach(lists);
        return vec![Job::Run(queue, taken, order)];
    }
    let mut jobs: Vec<Job> = Vec::with_capacity(2);
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
        jobs.extend(waits.into_iter().map(|wait| Job::Value(queue, wait)));
        jobs.push(Job::Run(queue, taken, order));
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push_one(this as usize, Job::Present(texture, overlay, shown));
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    let asked = PRESENTS_ASKED.fetch_add(1, Relaxed) + 1;
    if let Some(lag) = present_gpu_lag() {
        wait_card_behind(asked, lag);
    } else if present_gpu_sync() {
        // The frame's own present: nothing of the next frame is made while the card runs this one.
        wait_card_behind(asked, 0);
    } else if let Some(percent) = room_wait() {
        let low = crate::descriptor::host::take_room_low_percent();
        if low < percent {
            let began = Instant::now();
            wait_card_behind(asked, room_wait_lag());
            ROOM_WAITS[0].fetch_add(1, Relaxed);
            ROOM_WAITS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
    }
    if lag_hist() {
        note_card_lag(asked);
    }
}

/// `PORTSIDE_ROOM_WAIT=<percent>` (test switch; unset or 0: off): a present of the title waits
/// (as `PORTSIDE_PRESENT_GPU_LAG` = [`room_wait_lag`]) when the dynamic descriptor pool had fewer
/// than that percent of its slots free at some time since the present before, or a table was
/// not made or made only after waiting. The title's present returns with 2 presents still to
/// run on the card (with or without the line sync, `PORTSIDE_LAG_HIST`), and those lists hold
/// their tables' slots until they have run; by the big tree beside the deck its leaves were left
/// out of single frames (jlong, 5 Dec: mid-shot 11 in 73,000 frames with the sync off, 5 in
/// 97,000 with it on; more right after camera cuts) - whether for tables not made is what this
/// switch tests. Waiting only then would keep the frame rate elsewhere.
fn room_wait() -> Option<u64> {
    static P: OnceLock<Option<u64>> = OnceLock::new();
    *P.get_or_init(|| {
        let p = number("PORTSIDE_ROOM_WAIT").map(|n| (n as u64).min(90)).filter(|&p| p > 0);
        if let Some(p) = p {
            tracing::info!(percent = p, lag = room_wait_lag(), "a present waits for the card when the dynamic descriptor slots run low (PORTSIDE_ROOM_WAIT)");
        }
        p
    })
}

/// `PORTSIDE_ROOM_WAIT_LAG=<k>` (default 1): how many presents the card may still have to run
/// when a [`room_wait`] present returns.
fn room_wait_lag() -> u64 {
    static K: OnceLock<u64> = OnceLock::new();
    *K.get_or_init(|| number("PORTSIDE_ROOM_WAIT_LAG").map_or(1, |n| n as u64))
}

/// Presents that waited for room ([`room_wait`]), and the microseconds they waited.
static ROOM_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `PORTSIDE_LAG_HIST=1` (diagnostics; off by default): when the title's present returns, how many
/// of its presents the card has not finished yet (the title then writes the next frame's memory
/// while the card may still read that many frames'), counted for the frame-rate line.
fn lag_hist() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_LAG_HIST").is_some_and(|v| v == "1"))
}

/// Presents the card has finished (all begun before each was sent has run), as last looked at.
static PRESENTS_DONE: AtomicU64 = AtomicU64::new(0);
/// Times the title's present returned with 0, 1, ... 7+ of its presents not finished by the card.
static LAG_HIST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static LAG_MOST: AtomicU64 = AtomicU64::new(0);

fn note_card_lag(asked: u64) {
    let (_, finished) = crate::host::submissions();
    let sent = PRESENTS_SENT.load(Acquire);
    let mut done = PRESENTS_DONE.load(Relaxed);
    while done < sent && PRESENT_MARKS[((done + 1) % 64) as usize].load(Acquire) <= finished {
        done += 1;
    }
    PRESENTS_DONE.fetch_max(done, Relaxed);
    let lag = asked.saturating_sub(done);
    LAG_HIST[(lag as usize).min(7)].fetch_add(1, Relaxed);
    LAG_MOST.fetch_max(lag, Relaxed);
}

/// `PORTSIDE_PRESENT_GPU_SYNC=1` (F1: CHARACTER GLITCH FIX; off by default): the title's present
/// returns only once the card has run everything sent up to and including this present (at most
/// 200 ms), so the title records no frame while the card runs the one before. Removes characters'
/// one-frame dark blocks and stretched parts that come from frames overlapping on the card (Jason's
/// house: 25-38 per 1000 frames -> 0 in 5 of 5 runs, 2026-12-01) at about a third of the frame rate
/// there (~30 -> ~20 fps). `PORTSIDE_PRESENT_GPU_LAG`, when set, comes first.
fn present_gpu_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("PORTSIDE_PRESENT_GPU_SYNC").is_some_and(|v| v == "1");
        if on {
            tracing::info!("presents wait until the card has run their own frame (PORTSIDE_PRESENT_GPU_SYNC=1)");
        }
        on
    })
}

/// `PORTSIDE_PRESENT_GPU_LAG=<k>`: the title's present of frame `n` returns only once the card
/// has run everything sent up to its present of frame `n - k` (unset or 0: not waited for).
/// On the console the title's frame pacing follows the display, and a title that reuses its
/// per-frame memory every `k + 1` frames finds the card done with it; our frame clock does
/// not wait for the card, so at high frame rates the title can write a frame's memory while
/// the card still reads it (characters' clothes black for one frame above ~38 fps, 2026-11-30).
fn present_gpu_lag() -> Option<u64> {
    static LAG: OnceLock<Option<u64>> = OnceLock::new();
    *LAG.get_or_init(|| {
        let lag = number("PORTSIDE_PRESENT_GPU_LAG").map(|n| n as u64).filter(|&n| n > 0);
        tracing::info!(?lag, "presents wait for the card (PORTSIDE_PRESENT_GPU_LAG)");
        lag
    })
}

/// `PORTSIDE_LINE_CARD_SYNC=1` (F1: CHARACTER GLITCH FIX; off by default): the line sends
/// nothing of a new frame to the card until the card has run (and landed) everything begun by
/// the last present the line sent (at most 200 ms); the title itself is not held. When the card
/// is behind, some CPU step of ours for the next frame overtakes the frame the card still draws
/// and characters get one-frame dark blocks. Which step is open: waiting for flights before the
/// submissions with the title's buffer copies out of in-place memory (`PORTSIDE_PORT_STEPS_WAIT=1`,
/// experiments) also clears them, but doing those copies on the card (`PORTSIDE_PORT_CARD_COPIES`)
/// did not, and few of them are made while flights are in the air. Jason's house,
/// 2026-12-01: dark blocks per run 0/0/0 at 24.8/26.1/26.3 fps against 18/10/19 at
/// 26.3/29.3/30.1 without it (`PORTSIDE_PRESENT_GPU_SYNC` also clears them, at ~20 fps).
fn line_card_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var_os("PORTSIDE_LINE_CARD_SYNC").is_some_and(|v| v == "1");
        if on {
            tracing::info!("the line sends a new frame once the card has run the last (PORTSIDE_LINE_CARD_SYNC=1)");
        }
        on
    });
    on && !line_sync_switched_off()
}

/// A test switch: while the file `PORTSIDE_LINE_SYNC_SWITCH` names exists, [`line_card_sync`] is
/// off (looked at once a second; each change logged), so both ways are measured in one run at
/// the same places. Unset: the setting alone decides, as before.
fn line_sync_switched_off() -> bool {
    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static START: OnceLock<Instant> = OnceLock::new();
    static LOOKED: AtomicU64 = AtomicU64::new(0);
    static OFF: AtomicBool = AtomicBool::new(false);
    let Some(path) = PATH.get_or_init(|| std::env::var_os("PORTSIDE_LINE_SYNC_SWITCH").map(Into::into)) else {
        return false;
    };
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1000;
    let last = LOOKED.load(Relaxed);
    if now.saturating_sub(last) >= 1000 && LOOKED.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let off = path.exists();
        if OFF.swap(off, Relaxed) != off {
            tracing::info!(off, "line sync switch: the line sends a new frame once the card has run the last: {}", if off { "OFF" } else { "ON" });
        }
    }
    OFF.load(Relaxed)
}

/// `PORTSIDE_LINE_CARD_SYNC_SLACK=<k>` (test switch; unset or 0: none): [`line_card_sync`] lets
/// the card still run the last `k` submissions begun before the last present while the line
/// sends the new frame (those are the frame's end: post-processing, the interface, the present).
fn line_sync_slack() -> u64 {
    static K: OnceLock<u64> = OnceLock::new();
    *K.get_or_init(|| {
        let k = number("PORTSIDE_LINE_CARD_SYNC_SLACK").map(|n| n as u64).unwrap_or(0);
        if k > 0 {
            tracing::info!(k, "the line sync leaves the card the last submissions of a frame (PORTSIDE_LINE_CARD_SYNC_SLACK)");
        }
        k
    })
}

/// The last present the line waited behind, and how often the wait ran out (200 ms).
static LINE_SYNCED: AtomicU64 = AtomicU64::new(0);
static LINE_SYNC_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

fn line_card_sync_wait() {
    if !line_card_sync() {
        return;
    }
    let sent = PRESENTS_SENT.load(Acquire);
    if sent == 0 || LINE_SYNCED.load(Relaxed) >= sent {
        return;
    }
    let mark = PRESENT_MARKS[(sent % 64) as usize].load(Acquire).saturating_sub(line_sync_slack());
    let began = Instant::now();
    let _waiting = crate::timeline::span("the line waits for the card before a new frame");
    loop {
        let (_, finished) = crate::host::submissions();
        if finished >= mark {
            break;
        }
        if began.elapsed() > Duration::from_millis(200) {
            let n = LINE_SYNC_TIMEOUTS.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(n, mark, finished, "PORTSIDE_LINE_CARD_SYNC: the card did not finish in 200 ms");
            }
            break;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    LINE_SYNCED.store(sent, Relaxed);
}

/// Presents the title made, and presents our line has sent (with the newest submission begun
/// when it was, by present number in a ring).
static PRESENTS_ASKED: AtomicU64 = AtomicU64::new(0);
static PRESENTS_SENT: AtomicU64 = AtomicU64::new(0);
static PRESENT_MARKS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

/// Waits (at most 200 ms) until present `asked - lag` was sent and the card finished all that
/// was begun by then.
fn wait_card_behind(asked: u64, lag: u64) {
    let Some(target) = asked.checked_sub(lag).filter(|&t| t > 0) else { return };
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the card");
    loop {
        let sent = PRESENTS_SENT.load(Acquire);
        if sent >= target {
            let mark = PRESENT_MARKS[(target % 64) as usize].load(Acquire);
            let (_, finished) = crate::host::submissions();
            if finished >= mark {
                break;
            }
        }
        if began.elapsed() > Duration::from_millis(200) {
            break;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (PORTSIDE_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms, and {:.2} ms more taking translated lists out of the \
         line (under its lock); threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (PORTSIDE_JOIN_PARTS; {:.1} cross-queue, {:.1} after lookahead)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(UNFOLDING),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames,
        s[CROSS_JOINED] / frames,
        s[LOOKAHEAD_HITS] / frames
    );
    if lag_hist() {
        let h: Vec<u64> = LAG_HIST.iter().map(|c| c.swap(0, Relaxed)).collect();
        tracing::info!(
            "presents the card had not finished when the title's present returned (PORTSIDE_LAG_HIST): 0: {}, 1: {}, 2: {},              3: {}, 4: {}, 5: {}, 6: {}, 7+: {}; most {} (since the last line)",
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
            h[6],
            h[7],
            LAG_MOST.swap(0, Relaxed)
        );
    }
    if room_wait().is_some() {
        let waits = ROOM_WAITS[0].swap(0, Relaxed) as f64;
        let us = ROOM_WAITS[1].swap(0, Relaxed) as f64;
        tracing::info!(
            "presents that waited for descriptor room (PORTSIDE_ROOM_WAIT): {:.2} a frame, {:.2} ms a frame",
            waits / frames,
            us / 1000.0 / frames
        );
    }
    if s[AHEAD_ROUNDS] > 0.0 {
        tracing::info!(
            "the write watch asked ahead while the line was idle, per frame (PORTSIDE_SUBMIT_EARLY): {:.1} rounds, \
             {:.0} spans asked, {:.0} found written, {:.1} rounds cut short by work, {:.2} ms",
            s[AHEAD_ROUNDS] / frames,
            s[AHEAD_ASKED] / frames,
            s[AHEAD_FOUND] / frames,
            s[AHEAD_CUT] / frames,
            ms(AHEAD_US)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// (Ported from Belobug/Portside-Belobug-AMD 673be0e.) A submission is
    /// done with the mark taken when it was put in the line, or, behind a
    /// wait of its queue, at least the one taken when that wait went (what
    /// is behind a wait may be written only before it is met); one taken
    /// along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_empty() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }

    /// Folded entries unfold directly into execution and `take_along`,
    /// preserving exact FIFO order across partial multi-part coalescing,
    /// empty unfolds, unmet waits, `push_one`, and lock-free `wake`.
    #[test]
    fn folded_direct_unfold_coalesces_and_preserves_order() {
        enum F {
            Folded(Arc<AtomicBool>, Vec<F>),
            Wait(usize, u64),
            Group(Vec<&'static str>, Log),
            Present(&'static str, Log),
        }

        impl Work for F {
            type Ask = (Option<Arc<AtomicBool>>, Option<(usize, u64)>);

            fn ask(&self) -> Option<Self::Ask> {
                match self {
                    F::Folded(done, _) => Some((Some(done.clone()), None)),
                    &F::Wait(f, v) => Some((None, Some((f, v)))),
                    _ => None,
                }
            }

            fn met(ask: &Self::Ask) -> bool {
                match ask {
                    (Some(done), _) => done.load(Acquire),
                    (_, Some((f, v))) => crate::fence::completed(*f as This) >= *v,
                    _ => true,
                }
            }

            fn try_ready_fast(&self) -> Option<bool> {
                match self {
                    F::Folded(done, _) => Some(done.load(Acquire)),
                    &F::Wait(f, v) => Some(crate::fence::completed(f as This) >= v),
                    _ => Some(true),
                }
            }

            fn maybe_take_along(&self, next: &Self) -> bool {
                match next {
                    F::Present(..) => false,
                    F::Folded(done, _) => done.load(Acquire),
                    &F::Wait(f, v) => crate::fence::completed(f as This) >= v,
                    F::Group(..) => matches!(self, F::Group(names, _) if names.len() < 2),
                }
            }

            fn shows(&self) -> bool {
                matches!(self, F::Present(..))
            }

            fn runs(&self) -> bool {
                matches!(self, F::Folded(..) | F::Group(..))
            }

            fn folded(&self) -> bool {
                matches!(self, F::Folded(..))
            }

            fn unfold(self) -> Vec<Self> {
                match self {
                    F::Folded(_, parts) => parts,
                    other => vec![other],
                }
            }

            fn take_along(&mut self, next: Self) -> Result<bool, Self> {
                let F::Group(names, _) = self else {
                    return Err(next);
                };
                match next {
                    F::Group(more, _) if names.len() < 2 => {
                        names.extend(more);
                        Ok(true)
                    }
                    F::Wait(f, v) if crate::fence::completed(f as This) >= v => Ok(false),
                    other => Err(other),
                }
            }

            fn go(self, _forced: bool) {
                match self {
                    F::Group(names, log) => log.lock().unwrap().push(names.join("+")),
                    F::Present(name, log) => log.lock().unwrap().push(name.into()),
                    F::Wait(..) | F::Folded(..) => {}
                }
            }
        }

        let lane: &'static Lane<F> = Box::leak(Box::new(Lane::new()));
        let log: Log = Default::default();
        let f = fence();
        let ready = Arc::new(AtomicBool::new(true));
        let later = Arc::new(AtomicBool::new(false));

        let grp = |name| F::Group(vec![name], log.clone());
        // Single-part folded + folded 3-part (first taken along to hit cap 2,
        // remaining 2 must stay in exact FIFO order [c, d]) + empty folded +
        // unmet-first folded ([Wait, e]) + present.
        lane.push_one(1, F::Folded(ready.clone(), vec![grp("a")]));
        lane.push_one(1, F::Folded(ready.clone(), vec![grp("b"), grp("c"), grp("d")]));
        lane.push_one(1, F::Folded(ready.clone(), Vec::new()));
        lane.push_one(1, F::Folded(later.clone(), vec![F::Wait(f, 3), grp("e")]));

        let limit = lane.lock().next;
        lane.look(limit);
        // `a+b` coalesced directly, `c+d` coalesced next in exact order, empty
        // folded vanished cleanly, and `later` holds `e` back.
        assert_eq!(*log.lock().unwrap(), ["a+b", "c+d"]);
        {
            let state = lane.lock();
            assert_eq!((state.runs, state.presents), (1, 0));
        }

        // Now mark `later` done and run on the serve thread via lock-free `wake()`.
        std::thread::spawn(|| lane.serve());
        later.store(true, std::sync::atomic::Ordering::Release);
        lane.wake();
        lane.drain();
        // `later` unfolded into `[Wait(f, 3), grp("e")]`; the unmet fence wait still holds `e`.
        assert_eq!(*log.lock().unwrap(), ["a+b", "c+d"]);
        assert_eq!(lane.lock().runs, 1);

        // Meet the fence, wake lock-free, and follow with a present via `push_one`.
        crate::fence::set(f as This, 3);
        lane.wake();
        lane.push_one(1, F::Present("p", log.clone()));
        lane.wait_presents(0);
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["a+b", "c+d", "e", "p"]);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// Unnotified external-memory waits (`try_ready_fast() == None`, as
    /// `Job::Value`) wake cleanly both during the fast spin/yield backoff
    /// window and after settling into the timed condvar backoff ladder.
    #[test]
    fn unnotified_value_wait_wakes_across_adaptive_backoff() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();

        // 1. Meet shortly after submission without calling `lane.wake()`:
        //    exercises the fast spin/yield tier.
        lane.push(1, [T::Wait(f, 1), T::Run("fast", log.clone())]);
        lane.drain();
        assert!(log.lock().unwrap().is_empty());
        crate::fence::set(f as This, 1);
        while log.lock().unwrap().is_empty() {
            std::thread::yield_now();
        }
        assert_eq!(*log.lock().unwrap(), ["fast"]);

        // 2. Wait long enough for the backoff to settle into timed
        //    `wait_timeout` tiers, then meet without calling `lane.wake()`:
        //    verifies no stall and backoff resets cleanly when work advances.
        lane.push(1, [T::Wait(f, 2), T::Run("settled", log.clone())]);
        lane.drain();
        std::thread::sleep(Duration::from_millis(3));
        assert_eq!(*log.lock().unwrap(), ["fast"]);
        crate::fence::set(f as This, 2);
        while log.lock().unwrap().len() < 2 {
            std::thread::yield_now();
        }
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["fast", "settled"]);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// Cross-queue single-engine coalescing collapses `Q_gfx <-> Q_comp`
    /// ping-pong while strictly preserving per-queue FIFO order, stopping at
    /// unmet waits, `Present`, and active CPU fence waiters.
    #[test]
    fn cross_queue_joining_preserves_fifo_dependencies_and_stops_at_boundaries() {
        /// Synthetic cross-queue `Work` mirroring `Job` with fence signals,
        /// waits, folded recordings, presents, and configurable lookahead.
        enum X {
            Folded(Arc<AtomicBool>, Vec<X>),
            Wait(usize, u64),
            Signal(usize, u64, Log),
            Group {
                names: Vec<&'static str>,
                log: Log,
                signals: Vec<(usize, u64)>,
                max_parts: usize,
                incompatible: bool,
                wait_us: u64,
                gpu_busy: Option<Arc<AtomicBool>>,
            },
            Present(&'static str, Log),
        }

        impl X {
            fn group(name: &'static str, log: &Log, max_parts: usize) -> Self {
                X::Group {
                    names: vec![name],
                    log: log.clone(),
                    signals: Vec::new(),
                    max_parts,
                    incompatible: false,
                    wait_us: 0,
                    gpu_busy: None,
                }
            }
        }

        impl Work for X {
            type Ask = (Option<Arc<AtomicBool>>, Option<(usize, u64)>);

            fn ask(&self) -> Option<Self::Ask> {
                match self {
                    X::Folded(done, _) => Some((Some(done.clone()), None)),
                    &X::Wait(f, v) => Some((None, Some((f, v)))),
                    _ => None,
                }
            }

            fn met(ask: &Self::Ask) -> bool {
                match ask {
                    (Some(done), _) => done.load(Acquire),
                    (_, Some((f, v))) => crate::fence::completed(*f as This) >= *v,
                    _ => true,
                }
            }

            fn try_ready_fast(&self) -> Option<bool> {
                match self {
                    X::Folded(done, _) => Some(done.load(Acquire)),
                    &X::Wait(f, v) => Some(crate::fence::completed(f as This) >= v),
                    _ => Some(true),
                }
            }

            fn can_take_along(&self) -> bool {
                matches!(self, X::Group { .. })
            }

            fn can_take_along_cross_queue(&self) -> bool {
                self.can_take_along()
            }

            fn blocks_coalesce_for_waiter(&self) -> bool {
                matches!(self, &X::Signal(f, _, _) if crate::fence::fence_has_waiters(f))
            }

            fn holds_waited_signal(&self) -> bool {
                match self {
                    X::Group { signals, .. } => signals
                        .iter()
                        .any(|&(f, _)| crate::fence::fence_has_waiters(f)),
                    _ => false,
                }
            }

            fn lookahead_wait_us(&self) -> u64 {
                match self {
                    X::Group {
                        names,
                        max_parts,
                        wait_us,
                        gpu_busy,
                        ..
                    } if *wait_us > 0
                        && names.len() < *max_parts
                        && gpu_busy.as_ref().is_none_or(|b| b.load(Acquire)) =>
                    {
                        *wait_us
                    }
                    _ => 0,
                }
            }

            fn maybe_take_along(&self, next: &Self) -> bool {
                if self.holds_waited_signal() {
                    return false;
                }
                let X::Group {
                    names,
                    signals,
                    max_parts,
                    ..
                } = self
                else {
                    return false;
                };
                match next {
                    X::Present(..) => false,
                    X::Folded(done, _) => names.len() < *max_parts && done.load(Acquire),
                    &X::Wait(f, v) => {
                        crate::fence::completed(f as This) >= v
                            || signals.iter().any(|&(sf, sv)| sf == f && sv >= v)
                    }
                    &X::Signal(f, _, _) => !crate::fence::fence_has_waiters(f),
                    X::Group { .. } => names.len() < *max_parts,
                }
            }

            fn shows(&self) -> bool {
                matches!(self, X::Present(..))
            }

            fn runs(&self) -> bool {
                matches!(self, X::Folded(..) | X::Group { .. })
            }

            fn folded(&self) -> bool {
                matches!(self, X::Folded(..))
            }

            fn unfold(self) -> Vec<Self> {
                match self {
                    X::Folded(_, parts) => parts,
                    other => vec![other],
                }
            }

            fn take_along(&mut self, next: Self) -> Result<bool, Self> {
                if self.holds_waited_signal() {
                    return Err(next);
                }
                let X::Group {
                    names,
                    signals,
                    max_parts,
                    ..
                } = self
                else {
                    return Err(next);
                };
                match next {
                    X::Group {
                        names: more,
                        incompatible,
                        ..
                    } if !incompatible && names.len() + more.len() <= *max_parts => {
                        names.extend(more);
                        Ok(true)
                    }
                    X::Wait(f, v)
                        if crate::fence::completed(f as This) >= v
                            || signals.iter().any(|&(sf, sv)| sf == f && sv >= v) =>
                    {
                        Ok(false)
                    }
                    X::Signal(f, v, _) if !crate::fence::fence_has_waiters(f) => {
                        signals.push((f, v));
                        Ok(false)
                    }
                    other => Err(other),
                }
            }

            fn go(self, _forced: bool) {
                match self {
                    X::Group {
                        names,
                        log,
                        signals,
                        ..
                    } => {
                        log.lock().unwrap().push(names.join("+"));
                        for (f, v) in signals {
                            crate::fence::set(f as This, v);
                        }
                    }
                    X::Signal(f, v, log) => {
                        log.lock().unwrap().push(format!("sig {v}"));
                        crate::fence::set(f as This, v);
                    }
                    X::Present(name, log) => log.lock().unwrap().push(name.into()),
                    X::Wait(..) | X::Folded(..) => {}
                }
            }
        }

        // 1. Q_gfx <-> Q_comp ping-pong with cross-queue fences & folded entries
        //    collapses into ONE single flight while preserving FIFO order.
        {
            let lane: Lane<X> = Lane::new();
            let log: Log = Default::default();
            let f_gc = fence();
            let f_cg = fence();
            let ready = Arc::new(AtomicBool::new(true));
            lane.push_one(1, X::Folded(ready.clone(), vec![X::group("g1", &log, 16)]));
            lane.push(1, [X::Signal(f_gc, 1, log.clone())]);
            lane.push(2, [X::Wait(f_gc, 1)]);
            lane.push_one(2, X::Folded(ready.clone(), vec![X::group("c1", &log, 16)]));
            lane.push(2, [X::Signal(f_cg, 1, log.clone())]);
            lane.push(1, [X::Wait(f_cg, 1)]);
            lane.push_one(1, X::Folded(ready, vec![X::group("g2", &log, 16)]));
            let limit = lane.lock().next;
            lane.look(limit);
            assert_eq!(*log.lock().unwrap(), ["g1+c1+g2"]);
            assert_eq!((value(f_gc), value(f_cg)), (1, 1));
            let state = lane.lock();
            assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
        }

        // 2. Per-queue FIFO & unmet waits: Q2's entry behind an unmet wait MUST
        //    NOT be pulled out of order, while Q3's ready head still merges.
        {
            let lane: Lane<X> = Lane::new();
            let log: Log = Default::default();
            let f_unmet = fence();
            lane.push(1, [X::group("q1_a", &log, 16)]);
            lane.push(2, [X::Wait(f_unmet, 5), X::group("q2_behind_wait", &log, 16)]);
            lane.push(3, [X::group("q3_free", &log, 16)]);
            lane.push(1, [X::group("q1_b", &log, 16)]);
            let limit = lane.lock().next;
            lane.look(limit);
            assert_eq!(*log.lock().unwrap(), ["q1_a+q3_free+q1_b"]);
            assert_eq!(lane.lock().runs, 1, "q2 stays blocked behind unmet wait");
            crate::fence::set(f_unmet as This, 5);
            let limit = lane.lock().next;
            lane.look(limit);
            assert_eq!(*log.lock().unwrap(), ["q1_a+q3_free+q1_b", "q2_behind_wait"]);
        }

        // 3. Present boundary: work submitted on ANOTHER queue AFTER Present
        //    belongs to the next frame and MUST NOT be pulled across Present.
        {
            let lane: Lane<X> = Lane::new();
            let log: Log = Default::default();
            lane.push(1, [X::group("frame1_gfx", &log, 16)]);
            lane.push(2, [X::group("frame1_comp", &log, 16)]);
            lane.push(1, [X::Present("present1", log.clone())]);
            lane.push(2, [X::group("frame2_comp", &log, 16)]);
            lane.push(1, [X::group("frame2_gfx", &log, 16)]);
            let limit = lane.lock().next;
            lane.look(limit);
            assert_eq!(
                *log.lock().unwrap(),
                ["frame1_gfx+frame1_comp", "present1", "frame2_comp+frame2_gfx"]
            );
        }

        // 4. Active CPU fence waiter boundary: coalescing MUST stop at a
        //    Signal for a fence with an active CPU waiter and NEVER cross it.
        {
            let lane: Lane<X> = Lane::new();
            let log: Log = Default::default();
            let f_waited = fence();
            lane.push(1, [X::group("before_sig", &log, 16)]);
            lane.push(1, [X::Signal(f_waited, 1, log.clone())]);
            lane.push(2, [X::group("after_sig_q2", &log, 16)]);
            lane.push(1, [X::group("after_sig_q1", &log, 16)]);
            crate::fence::with_active_waiter_for_test(f_waited, || {
                let limit = lane.lock().next;
                lane.look(limit);
            });
            assert_eq!(
                *log.lock().unwrap(),
                ["before_sig", "sig 1", "after_sig_q2+after_sig_q1"]
            );
            assert_eq!(value(f_waited), 1);
        }

        // 5. Hard-rejected incompatible Run on Q1 does not loop or block Q2.
        {
            let lane: Lane<X> = Lane::new();
            let log: Log = Default::default();
            lane.push(1, [X::group("q1_head", &log, 16)]);
            lane.push(
                1,
                [X::Group {
                    names: vec!["q1_incompat"],
                    log: log.clone(),
                    signals: Vec::new(),
                    max_parts: 16,
                    incompatible: true,
                    wait_us: 0,
                    gpu_busy: None,
                }],
            );
            lane.push(2, [X::group("q2_ok", &log, 16)]);
            let limit = lane.lock().next;
            lane.look(limit);
            assert_eq!(*log.lock().unwrap(), ["q1_head+q2_ok", "q1_incompat"]);
        }

        // 6. Bounded GPU-busy lookahead wait merges translating folded entry
        //    when GPU is busy, and skips immediately when GPU is idle (`wait_us == 0`).
        {
            let lane: Lane<X> = Lane::new();
            let log: Log = Default::default();
            let busy = Arc::new(AtomicBool::new(true));
            let done_later = Arc::new(AtomicBool::new(false));
            lane.push(
                1,
                [X::Group {
                    names: vec!["base"],
                    log: log.clone(),
                    signals: Vec::new(),
                    max_parts: 16,
                    incompatible: false,
                    wait_us: 50_000,
                    gpu_busy: Some(busy.clone()),
                }],
            );
            lane.push_one(
                2,
                X::Folded(done_later.clone(), vec![X::group("translated_q2", &log, 16)]),
            );
            let finisher = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(2));
                done_later.store(true, std::sync::atomic::Ordering::Release);
            });
            let limit = lane.lock().next;
            lane.look(limit);
            finisher.join().unwrap();
            assert_eq!(*log.lock().unwrap(), ["base+translated_q2"]);

            // GPU idle (`busy == false`) -> lookahead skipped immediately!
            log.lock().unwrap().clear();
            busy.store(false, std::sync::atomic::Ordering::Release);
            let still_translating = Arc::new(AtomicBool::new(false));
            lane.push(
                1,
                [X::Group {
                    names: vec!["idle_base"],
                    log: log.clone(),
                    signals: Vec::new(),
                    max_parts: 16,
                    incompatible: false,
                    wait_us: 50_000,
                    gpu_busy: Some(busy),
                }],
            );
            lane.push_one(
                2,
                X::Folded(still_translating, vec![X::group("not_ready", &log, 16)]),
            );
            let started = Instant::now();
            let limit = lane.lock().next;
            lane.look(limit);
            assert!(
                started.elapsed() < Duration::from_millis(20),
                "GPU-idle lookahead must submit immediately with zero wait"
            );
            assert_eq!(*log.lock().unwrap(), ["idle_base"]);
        }
    }

    /// Env parsers for `PORTSIDE_JOIN_CROSS_QUEUE`, `PORTSIDE_JOIN_WAIT_US`, and
    /// `PORTSIDE_JOIN_PARTS` / `PORTSIDE_JOIN_LISTS` preserve defaults and overrides.
    #[test]
    fn join_env_parsers_handle_defaults_and_overrides() {
        assert!(parse_join_cross_queue(None));
        assert!(parse_join_cross_queue(Some("1")));
        assert!(parse_join_cross_queue(Some(" 1 ")));
        assert!(!parse_join_cross_queue(Some("0")));
        assert!(!parse_join_cross_queue(Some(" 0 ")));
        assert!(!parse_join_cross_queue(Some("false")));
        assert!(!parse_join_cross_queue(Some("off")));

        assert_eq!(parse_join_wait_us(None), 300);
        assert_eq!(parse_join_wait_us(Some("0")), 0);
        assert_eq!(parse_join_wait_us(Some(" 450 ")), 450);
        assert_eq!(parse_join_wait_us(Some("not-a-number")), 300);

        // Disabled when `host::joins().0 < 2` (never violates `refresh_front`).
        assert_eq!(parse_join_limits((1, 48), None, None), (1, 1));
        assert_eq!(parse_join_limits((1, 48), Some("16"), Some("192")), (1, 1));
        // Enabled without explicit env overrides -> raised defaults (16, 192).
        assert_eq!(parse_join_limits((8, 48), None, None), (16, 192));
        // Explicit `PORTSIDE_JOIN_PARTS=8` without `PORTSIDE_JOIN_LISTS` -> (8, 192).
        assert_eq!(parse_join_limits((8, 48), Some("8"), None), (8, 192));
        // Explicit overrides respected.
        assert_eq!(parse_join_limits((16, 96), Some("12"), Some("128")), (12, 128));
    }

    /// While nothing in the line is free to run, empty or standing at a
    /// wait that is told, the thread works ahead ([`Work::idle`]), never
    /// while an entry is being done; what comes meanwhile cuts the round
    /// short and is done right after it, in order; and after [`AHEAD_FOR`]
    /// with nothing done, no more rounds come.
    #[test]
    fn the_thread_works_ahead_while_idle_and_stops_for_what_comes() {
        enum I {
            Run(&'static str, Log),
            /// Stands until the flag is up (told by `wake`).
            Hold(Arc<AtomicBool>, Log),
        }
        static LINE: OnceLock<&'static Lane<I>> = OnceLock::new();
        static ROUNDS: AtomicU64 = AtomicU64::new(0);
        static STOPPED: AtomicU64 = AtomicU64::new(0);
        /// A round is under way, and whether the line held anything when it began.
        static IN_ROUND: AtomicBool = AtomicBool::new(false);
        static STANDING: AtomicBool = AtomicBool::new(false);
        /// How long a round goes on unless cut short.
        static ROUND_MS: AtomicU64 = AtomicU64::new(60_000);
        impl Work for I {
            type Ask = Arc<AtomicBool>;
            fn ask(&self) -> Option<Self::Ask> {
                match self {
                    I::Hold(up, _) => Some(up.clone()),
                    I::Run(..) => None,
                }
            }
            fn met(up: &Self::Ask) -> bool {
                up.load(SeqCst)
            }
            fn try_ready_fast(&self) -> Option<bool> {
                Some(self.ask().is_none_or(|up| Self::met(&up)))
            }
            fn shows(&self) -> bool {
                false
            }
            fn runs(&self) -> bool {
                matches!(self, I::Run(..))
            }
            fn go(self, _forced: bool) {
                let (name, log) = match self {
                    I::Run(name, log) => (name, log),
                    I::Hold(_, log) => ("hold", log),
                };
                let during = if IN_ROUND.load(SeqCst) { " during a round" } else { "" };
                log.lock().unwrap().push(format!("{name}{during}"));
            }
            fn idle_every() -> Option<Duration> {
                Some(Duration::from_millis(1))
            }
            fn idle(stop: &dyn Fn() -> bool) {
                assert!(!IN_ROUND.swap(true, SeqCst), "two rounds at once");
                STANDING.store(LINE.get().is_some_and(|line| !line.lock().items.is_empty()), SeqCst);
                ROUNDS.fetch_add(1, SeqCst);
                let began = Instant::now();
                while began.elapsed() < Duration::from_millis(ROUND_MS.load(SeqCst)) {
                    if stop() {
                        STOPPED.fetch_add(1, SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(100));
                }
                IN_ROUND.store(false, SeqCst);
            }
        }
        let until = |what: &str, done: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !done() {
                assert!(Instant::now() < deadline, "{what}");
                std::thread::sleep(Duration::from_micros(100));
            }
        };
        let lane: &'static Lane<I> = Box::leak(Box::new(Lane::new()));
        assert!(LINE.set(lane).is_ok());
        let log: Log = Default::default();
        // Standing at a wait that is told: a round comes (the line held
        // something when it began), and goes on until the wait is met and
        // told; then what stood goes, in order, after the round.
        let up = Arc::new(AtomicBool::new(false));
        lane.push(1, [I::Hold(up.clone(), log.clone()), I::Run("first", log.clone())]);
        std::thread::spawn(|| lane.serve());
        until("no round while the line stood", &|| IN_ROUND.load(SeqCst) && STANDING.load(SeqCst));
        assert!(log.lock().unwrap().is_empty());
        up.store(true, SeqCst);
        lane.wake();
        until("what stood did not go", &|| log.lock().unwrap().len() == 2);
        assert_eq!(*log.lock().unwrap(), ["hold", "first"]);
        assert_eq!(STOPPED.load(SeqCst), 1);
        // The line empty: a round comes, and a submission cuts it short.
        until("no round while the line was empty", &|| IN_ROUND.load(SeqCst) && !STANDING.load(SeqCst));
        lane.push(1, [I::Run("second", log.clone())]);
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["hold", "first", "second"]);
        assert_eq!(STOPPED.load(SeqCst), 2);
        // Nothing done for a while: the rounds end.
        ROUND_MS.store(5, SeqCst);
        std::thread::sleep(AHEAD_FOR * 4);
        let rounds = ROUNDS.load(SeqCst);
        std::thread::sleep(AHEAD_FOR * 2);
        assert_eq!(ROUNDS.load(SeqCst), rounds);
        assert!(!IN_ROUND.load(SeqCst));
        assert!(rounds >= 3);
    }
}
