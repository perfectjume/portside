//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `PORTSIDE_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_state_on(host_list(this), this, f);
}

/// As [`with_state`], without eagerly counting a title call or flushing a
/// held indirect execution: the callee calls [`crate::host::HostList::title_call`]
/// only when it actually records a host command (deduplicated fixed-function
/// setters leave consecutive indirect executions free to merge).
#[cfg(windows)]
fn with_state_held(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_state_on(host_list_held(this), this, f);
}

/// Acquires the host list (without counting a title call) and the draw-state
/// mutex of `this` once so [`thin::translate`] can amortize locking across
/// consecutive state, binding, and draw commands in a chunk.
#[cfg(windows)]
pub(super) fn lock_state<'a>(
    this: This,
) -> Option<(&'a crate::host::HostList, std::sync::MutexGuard<'a, crate::draw::State>)> {
    let list = host_list_held(this)?;
    // SAFETY: the title passes one of our lists; `state` lives as long as `this`.
    let state = unsafe { &(*this.cast::<List>()).state };
    Some((list, state.lock().unwrap_or_else(|e| e.into_inner())))
}

/// As [`with_state`], for a call that only changes what the next draw or
/// dispatch binds, which records nothing until then: not counted as a title
/// call ([`crate::host::HostList::title_call`]); an indirect execution held
/// back may still be joined if the binding stays as it was
/// ([`crate::indirect::merge`]).
#[cfg(windows)]
fn with_binding(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    with_state_on(host_list_held(this), this, |_, s| f(s));
}

/// As [`with_state`], with `list`, the host list of `this` as it was taken.
#[cfg(windows)]
fn with_state_on(
    list: Option<&crate::host::HostList>,
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = list else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Work of ours at a place in a title list (DLSS in place of the title's
/// FidelityFX upscaling, `crate::streamline`): it is given the host list
/// there and says whether it recorded into it; if it did, what the title set
/// is set again before the title's next draw or dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `PORTSIDE_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    if host_list(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// [`external`]'s work on the list that records `this`'s calls.
#[cfg(windows)]
fn run_external(this: This, work: External) {
    with_state(this, |host, state| {
        host.before_gpu_work();
        if work(host) {
            host.mark_gpu_cmd();
            host.mark_uav_dirty();
            state.replay(host);
        }
    });
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU, for a call
/// that records into it: counted as a title call, which records an
/// indirect execution held back first ([`crate::host::HostList::title_call`]).
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let list = host_list_held(this)?;
    list.title_call();
    Some(list)
}

/// As [`host_list`], not counted as a title call and recording nothing:
/// for an indirect execution, which may join the one held back
/// ([`crate::indirect::merge`]), and for calls that only change the binding
/// ([`with_binding`]).
#[cfg(windows)]
fn host_list_held<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and when it was put there ([`idle_trim`]).
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
/// Host lists kept idle after recycling, partitioned by command-list type
/// (`[0] = DIRECT`, `[1] = COMPUTE`).
#[cfg(windows)]
static IDLE: [std::sync::Mutex<(Vec<Idle>, u64)>; 2] =
    [const { std::sync::Mutex::new((Vec::new(), 0)) }; 2];

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `PORTSIDE_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

// Idle-list trim: memory stack by skornuta (skornuta/portside-memory-stack 57fb136, GPL-3.0),
// patch 13 (and the idle trim of its base).

/// Idle lists destroyed by [`idle_trim`] since the start.
#[cfg(windows)]
pub(crate) static TRIMMED_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// After how many seconds an idle list nobody took is destroyed, with its
/// command allocators: `PORTSIDE_LIST_POOL_IDLE_S=<seconds>`, or with
/// `PORTSIDE_ALLOCATOR_TRIM=1` its time (`crate::host::allocator_trim`);
/// neither: never, as before. The pool is last in, first out, so the
/// oldest entries are the surplus of a spike.
#[cfg(windows)]
fn idle_trim() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("PORTSIDE_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&s| s > 0)
            .or_else(crate::host::allocator_trim)
    })
}

/// How many of the first of `pushed_at` (oldest first) are older than
/// `max_age` at `now`.
#[cfg(windows)]
fn stale(pushed_at: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    pushed_at.take_while(|&t| now.saturating_sub(t) > max_age).count()
}

/// Whether host lists that have run are used again (on by default;
/// `PORTSIDE_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one matching title list type `kind`.
#[cfg(windows)]
fn fresh_list(kind: u32) -> Option<crate::host::HostList> {
    let compute = kind == crate::host::two_queues::COMPUTE && crate::host::two_queues::real();
    let slot = usize::from(compute);
    let idle = {
        let mut idle = IDLE[slot].lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list_typed(compute).ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i) {
            continue;
        }
        let slot = usize::from(host.is_compute());
        if IDLE[slot].lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
            // Its submission has run: its prelude serves another list.
            host.give_prelude();
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE[slot].lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            let now = crate::host::now_ms();
            idle.0.push(Idle(host, bytes, now));
            idle.1 += bytes;
            // With `PORTSIDE_ALLOCATOR_TRIM=1` (memory stack by skornuta,
            // skornuta/portside-memory-stack 57fb136, GPL-3.0): lists the
            // frames did not need for that long are destroyed, with their
            // allocators. Their submissions have run, as every idle list's.
            if let Some(secs) = idle_trim() {
                let n = stale(idle.0.iter().map(|i| i.2), now, secs * 1000);
                let gone: Vec<Idle> = idle.0.drain(..n).collect();
                idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
                TRIMMED_LISTS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                drop(idle);
                drop(gone);
            }
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list(list.kind) else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
        host.mark_d3d_cmd();
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: `kind` is immutable.
        let kind = unsafe { (*this.cast::<List>()).kind };
        let Some(fresh) = fresh_list(kind) else {
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which finds it so (or wants it closed).
        fresh.leave_open();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        // (Submitted again without a reset: it runs closed, empty.)
        host.close_if_left_open();
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        #[allow(unused_mut)]
        let mut state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        #[cfg(feature = "diagnostics")]
        state.sent();
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: `kind` is immutable.
        let kind = unsafe { (*this.cast::<List>()).kind };
        let Some(fresh) = fresh_list(kind) else {
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which finds it so (or wants it closed).
        fresh.leave_open();
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = (*list).host.replace(fresh) else {
                continue;
            };
            // (Submitted again without a reset: it runs closed, empty.)
            host.close_if_left_open();
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            #[allow(unused_mut)]
            let mut state =
                std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()));
            #[cfg(feature = "diagnostics")]
            state.sent();
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: crate::host::host().filter(|_| !thin).and_then(|h| {
            let compute = kind == crate::host::two_queues::COMPUTE && crate::host::two_queues::real();
            match h.new_list_typed(compute) {
                Ok(list) => Some(list),
                Err(e) => {
                    tracing::warn!(error = %e, "no host command list");
                    None
                }
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        // Return any unused tail slots of this list's dynamic descriptor slab
        // before the list is submitted.
        // SAFETY: the title passes one of our lists.
        let state = unsafe { &(*this.cast::<List>()).state };
        state.lock().unwrap_or_else(|e| e.into_inner()).trim_dynamic_slab();
        host.close();
    }
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    if VALUE_WAIT_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
        let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        waits.retain(|&(list, _)| list != this as usize);
        VALUE_WAIT_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    }
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
    }
    #[cfg(windows)]
    // Use `with_state_held` so `reset()` does not increment `title_calls` right
    // before `host.reset()` checks `still_left_open()` (`PORTSIDE_FRESH_OPEN`).
    with_state_held(this, |host, state| {
        host.reset();
        state.reset(pipeline);
    });
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let mut wanted = crate::host::texture_state(b.last as u32);
            if list.is_compute() {
                wanted &= crate::host::two_queues::COMPUTE_STATES;
            }
            let alias = crate::resource::castable_alias_source(b.first);
            let target = alias.as_ref().map_or(b.first, |(held, _)| held.get());
            let (texture, before) = list.transition(target, wanted)?;
            let mut after = crate::host::legal_state(texture, wanted);
            if list.is_compute() {
                after &= crate::host::two_queues::COMPUTE_STATES;
            }
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(after),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                let alias = crate::resource::castable_alias_source(b.first);
                let target = alias.as_ref().map_or(b.first, |(held, _)| held.get());
                host(target)?
            },
            second: if b.second == 0 {
                0
            } else {
                let raw = b.second as This;
                let alias = crate::resource::castable_alias_source(raw);
                let target = alias.as_ref().map_or(raw, |(held, _)| held.get());
                host(target)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                let alias = crate::resource::castable_alias_source(b.first);
                let target = alias.as_ref().map_or(b.first, |(held, _)| held.get());
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(target) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(target)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// Whether a legacy `ResourceBarrier` on a buffer actually synchronizes prior
/// shader/copy/target writes (and therefore needs a global UAV barrier).
/// Skips `BEGIN_ONLY` split-barrier halves and pure read-to-read transitions.
#[cfg(any(windows, test))]
fn barrier_needs_buffer_uav(b: &Barrier) -> bool {
    const BEGIN_ONLY: u32 = 1;
    // D3D12_RESOURCE_STATES write bits (PC mask 0x01ff_ffff):
    // RENDER_TARGET (0x4), UNORDERED_ACCESS (0x8), DEPTH_WRITE (0x10),
    // STREAM_OUT (0x100), COPY_DEST (0x400), RESOLVE_DEST (0x1000),
    // RAYTRACING_ACCELERATION_STRUCTURE (0x400000).
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x400000;
    if b.flags & BEGIN_ONLY != 0 {
        return false;
    }
    match b.kind {
        0 => {
            let state_before = ((b.second >> 32) as u32) & 0x01ff_ffff;
            let state_after = (b.last as u32) & 0x01ff_ffff;
            state_before == 0
                || (state_before & WRITE_STATES) != 0
                || state_after == 0
                || (state_after & WRITE_STATES) != 0
        }
        1 | 2 => true,
        _ => false,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
#[cfg(windows)]
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    // Use `host_list_held`: `queue_barriers` / `request_uav_barrier` already call
    // `note_gpu_barrier()` (flushing held indirect runs) whenever a real GPU
    // barrier is emitted, so no-op/suppressed barriers do not break merge runs.
    if count > 0
        && !barriers.is_null()
        && let Some(list) = host_list_held(this)
    {
        with_state_held(this, |_, state| state.synced());
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        const STACK: usize = 16;
        let mut stack = [UAV_BARRIER; STACK];
        let mut stack_len = 0usize;
        let mut overflow: Vec<Barrier> = Vec::new();
        let mut need_global_uav = false;
        let mut buffer_uav_stat = false;
        let batch_on = crate::host::barrier_batch_on();

        for b in barriers {
            if b.kind == 2 && b.first.is_null() {
                need_global_uav = true;
                continue;
            }
            let is_buffer = (!b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some())
                || (b.kind == 1
                    && b.second != 0
                    && crate::resource::buffer_bytes(b.second as This).is_some());
            if is_buffer {
                // Buffers have host copies, not resources the barrier can name:
                // a write/UAV/aliasing barrier on one waits for shader writes
                // before it, while split BEGIN_ONLY and pure read-to-read
                // transitions are skipped.
                let needs = if batch_on {
                    barrier_needs_buffer_uav(b)
                } else {
                    b.kind != 1
                };
                if needs {
                    need_global_uav = true;
                    buffer_uav_stat = true;
                }
                continue;
            }
            if let Some(hb) = host_barrier(list, b) {
                if overflow.is_empty() && stack_len < STACK {
                    stack[stack_len] = hb;
                    stack_len += 1;
                } else {
                    if overflow.is_empty() {
                        overflow.reserve(barriers.len());
                        overflow.extend_from_slice(&stack[..stack_len]);
                    }
                    overflow.push(hb);
                }
            }
        }
        let host_slice: &[Barrier] = if overflow.is_empty() {
            &stack[..stack_len]
        } else {
            &overflow
        };
        if !host_slice.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host_slice.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host_slice.len(),
                )
            };
            list.queue_barriers(host);
        }
        if need_global_uav {
            #[cfg(feature = "diagnostics")]
            if buffer_uav_stat {
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = buffer_uav_stat;
            list.request_uav_barrier(None);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, count, barriers);
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let state = if list.is_compute() {
        state & crate::host::two_queues::COMPUTE_STATES
    } else {
        state
    };
    if let Some((texture, before)) = list.transition(resource, state) {
        let mut after = crate::host::legal_state(texture, state);
        if list.is_compute() {
            after &= crate::host::two_queues::COMPUTE_STATES;
        }
        let barrier = crate::host::transition(texture, State(before as i32), State(after as i32));
        list.note_gpu_barrier();
        list.queue_transition(barrier);
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    // The list's write sequence around the copy: what it moved is the
    // copy's, which waits for itself (`State::copied_between`).
    let before = list.shadow_write_seq();
    if list.place_copy(to as usize, from as usize, len) {
        let after = list.shadow_write_seq();
        list.mark_gpu_cmd();
        with_state(this, |_, state| state.copied_between(before, after));
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use_sub(dst, false, true, crate::resource::TwinSubresources::All);
            list.twin_use_sub(src, false, false, crate::resource::TwinSubresources::All);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::host_written(dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            list.before_gpu_work();
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
            list.mark_gpu_cmd();
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `PORTSIDE_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let mut _upload = None; // keeps upload staging buffer alive while this call records it
        let mut placed_between = None; // keeps pooled place_source buffer alive until released
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let (buffer, is_placed) = match list.place_source_pooled(data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => (buffer, true),
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    (buffer, false)
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            if is_placed {
                placed_between = Some(buffer);
            } else {
                _upload = Some(buffer);
            }
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use_sub(
                src.resource,
                false,
                false,
                crate::resource::TwinSubresources::Index(src.footprint.offset as u32),
            );
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        let dst_sub = if dst.kind == FOOTPRINT {
            crate::resource::TwinSubresources::All
        } else {
            crate::resource::TwinSubresources::Index(dst.footprint.offset as u32)
        };
        list.twin_use_sub(dst.resource, false, true, dst_sub);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`PORTSIDE_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("PORTSIDE_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    list.before_gpu_work();
                    crate::texture::zeros(list, host, to);
                    list.mark_gpu_cmd();
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
                // (Done before the title's copy writes over it.)
                if list.used(dst.resource as usize) {
                    ensure_state(list, dst.resource, COPY_SOURCE);
                }
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        list.before_gpu_work();
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        list.mark_gpu_cmd();
        if let Some(between) = &placed_between {
            list.finish_place_source(between);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use_sub(
        src.resource,
        false,
        false,
        crate::resource::TwinSubresources::Index(src.footprint.offset as u32),
    );
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    list.before_gpu_work();
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.mark_gpu_cmd();
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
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

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use_sub(dst, false, true, crate::resource::TwinSubresources::Index(dst_sub));
        list.twin_use_sub(src, false, false, crate::resource::TwinSubresources::Index(src_sub));
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        list.before_gpu_work();
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        let emitted = unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
                true
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
                true
            } else {
                false
            }
        };
        if emitted {
            list.mark_gpu_cmd();
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        ensure_state(list, record.resource, RENDER_TARGET);
        list.before_gpu_work();
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
        list.mark_gpu_cmd();
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// Whether a `ClearDepthStencilView` call overwrites every texel of the
/// subresources and plane(s) selected by `dsv_sub`, letting
/// `HostList::twin_use_sub_ex` skip wasted pre-clear `twin -> depth` copies.
#[cfg(any(windows, test))]
fn clear_dsv_overwrite(
    num_rects: u32,
    rects_is_null: bool,
    flags: u32,
    has_stencil: bool,
    dsv_sub: crate::resource::TwinSubresources,
) -> bool {
    const CLEAR_DEPTH: u32 = 1;
    const CLEAR_STENCIL: u32 = 2;
    // Any explicit clear rect is a partial clear; keep pre-clear sync.
    if num_rects != 0 && !rects_is_null {
        return false;
    }
    let crate::resource::TwinSubresources::Range { planes, .. } = dsv_sub else {
        return false;
    };
    let clear_flags = flags & (CLEAR_DEPTH | CLEAR_STENCIL);
    if has_stencil {
        clear_flags != 0 && planes == clear_flags as u8
    } else {
        (clear_flags & CLEAR_DEPTH) != 0
    }
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects_is_null = rects.is_null();
        let rects = (count > 0 && !rects_is_null).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: sync what they wrote first unless
        // a full-subresource clear completely overwrites the cleared plane(s).
        let depth_desc = record.depth_desc();
        let dsv_sub = crate::resource::dsv_twin_subresources(
            record.key().1[0],
            depth_desc.as_ref(),
            Some(flags),
        );
        let has_stencil = crate::resource::depth_has_stencil(record.resource);
        let overwrite = clear_dsv_overwrite(count, rects_is_null, flags, has_stencil, dsv_sub);
        list.twin_use_sub_ex(record.resource, false, true, dsv_sub, overwrite);
        ensure_state(list, record.resource, DEPTH_WRITE);
        list.before_gpu_work();
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, depth_desc.as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
        list.mark_gpu_cmd();
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        let before = list.shadow_write_seq();
        if list.place_copy(dst as usize, src as usize, len) {
            let after = list.shadow_write_seq();
            list.mark_gpu_cmd();
            with_state(this, |_, state| state.copied_between(before, after));
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_binding(this, |state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    // Use `host_list_held`: `request_sync_uav_barrier` calls `note_gpu_barrier()`
    // (flushing held indirect runs) only when a real GPU barrier is emitted, so
    // suppressed syncs do not break held indirect merge runs.
    if let Some(list) = host_list_held(this) {
        with_state_held(this, |_, state| state.synced());
        #[cfg(feature = "diagnostics")]
        {
            // The shapes of the title's calls, each once.
            static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let shape = (flags, control, address == 0);
            if seen.len() < 64 && !seen.contains(&shape) {
                seen.push(shape);
                tracing::info!(
                    flags = format_args!("{flags:#x}"),
                    control = format_args!("{control:#x}"),
                    address = format_args!("{address:#x}"),
                    size = format_args!("{size:#x}"),
                    "a pipeline sync"
                );
            }
            crate::copystat::add(crate::copystat::C::WaitsForSync, 1);
        }
        // Emit a stage-scoped Enhanced global barrier covering only the concrete
        // shader stages with unsynchronized UAV writes (avoiding stalls on clean
        // graphics stages and ROPs), or fall back to legacy `UAV(None)` when
        // Enhanced Barriers are unavailable.
        list.request_sync_uav_barrier();
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_binding, with_state, with_state_held};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state_held(this, |list, s| {
            list.mark_d3d_cmd();
            s.set_topology(list, topology);
        });
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state_held(this, |list, s| {
            list.mark_d3d_cmd();
            s.set_viewports(list, items(viewports, count));
        });
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state_held(this, |list, s| {
            list.mark_d3d_cmd();
            s.set_scissors(list, items(rects, count));
        });
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state_held(this, |list, s| {
            list.mark_d3d_cmd();
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() });
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state_held(this, |list, s| {
            list.mark_d3d_cmd();
            s.set_stencil_ref(list, reference);
        });
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state_held(this, |list, s| {
            list.mark_d3d_cmd();
            s.set_depth_bounds(list, min, max);
        });
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_binding(this, |s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_binding(this, |s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_binding(this, |s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_binding(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(true, slot, items(values, count), offset));
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_binding(this, |s| s.set_constants(false, slot, items(values, count), offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_binding(this, |s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_binding(this, |s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            let n = count as usize;
            if n <= 8 {
                let mut stack = [0u64; 8];
                for (i, slot) in stack[..n].iter_mut().enumerate() {
                    *slot = first + 128 * i as u64;
                }
                with_state_held(this, |list, s| {
                    list.mark_d3d_cmd();
                    s.set_targets(list, &stack[..n], depth);
                });
            } else {
                let vec: Vec<u64> = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                with_state_held(this, |list, s| {
                    list.mark_d3d_cmd();
                    s.set_targets(list, &vec, depth);
                });
            }
        } else {
            let slice = items(handles, count);
            with_state_held(this, |list, s| {
                list.mark_d3d_cmd();
                s.set_targets(list, slice, depth);
            });
        }
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DRAWS_EVER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every draw recorded since the start (the warm-up start watches it).
static DRAWS_EVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws recorded since the start, any kind ([`take_counts`] empties its own count).
pub(crate) fn draws_ever() -> u64 {
    DRAWS_EVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_indirect_with(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        ran = state.execute_indirect(list, (kind, stride, max), address, counter);
    } else {
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    note_indirect_dropped(signature, stride, args, max, address, !count.is_null());
}

fn note_indirect_dropped(
    signature: This,
    stride: u32,
    args: &[[u32; 4]],
    max: u32,
    address: Option<u64>,
    counted: bool,
) {
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted,
            "indirect execution dropped (first time for this signature)"
        );
    }
}

extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    #[cfg(windows)]
    if let Some(host) = host_list_held(this) {
        with_state_on(Some(host), this, |list, s| {
            execute_indirect_with(list, s, signature, max, arguments, offset, count, count_offset);
        });
        return;
    }
    #[cfg(not(windows))]
    let _ = (this, count_offset);
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    note_indirect_dropped(signature, stride, args, max, address, !count.is_null());
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `PORTSIDE_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("PORTSIDE_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());
static VALUE_WAIT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    if VALUE_WAIT_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    VALUE_WAIT_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    if VALUE_WAIT_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return vec![Vec::new(); lists.len()];
    }
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    VALUE_WAIT_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    by
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    waits.push((this as usize, wait));
    VALUE_WAIT_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// Binary layout of `D3D12_BARRIER_GROUP` (`Type`, `NumBarriers`, `pBarriers`).
#[cfg(any(windows, test))]
#[repr(C)]
#[derive(Clone, Copy)]
struct RawBarrierGroup {
    kind: u32,
    num_barriers: u32,
    barriers: *const u8,
}

#[cfg(any(windows, test))]
pub(crate) const BARRIER_ACTION_GLOBAL: u32 = 0;
#[cfg(any(windows, test))]
pub(crate) const BARRIER_ACTION_TEXTURE: u32 = 1;
#[cfg(any(windows, test))]
pub(crate) const BARRIER_ACTION_BUFFER: u32 = 2;
#[cfg(any(windows, test))]
pub(crate) const BARRIER_ACTION_FALLBACK_ALL: u32 = 3;
#[cfg(any(windows, test))]
pub(crate) const MAX_BARRIER_ACTIONS: usize = 128;

/// Compact 32-byte parsed enhanced-barrier entry serialized inline into the
/// [`thin`] stream without heap allocation.
#[cfg(any(windows, test))]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BarrierAction {
    /// `0` = Global, `1` = Texture (`resource` = title `This`),
    /// `2` = Buffer (`resource` = title `This`), `3` = FallbackGlobalAll.
    pub(crate) kind: u32,
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    pub(crate) _pad: u32,
    /// Title `This` pointer (`0` for Global / FallbackGlobalAll), valid until
    /// the command list has run.
    pub(crate) resource: usize,
}

#[cfg(any(windows, test))]
impl BarrierAction {
    pub(crate) const ZERO: Self = Self {
        kind: 0,
        sync_before: 0,
        sync_after: 0,
        access_before: 0,
        access_after: 0,
        _pad: 0,
        resource: 0,
    };

    pub(crate) const fn fallback_all() -> Self {
        Self {
            kind: BARRIER_ACTION_FALLBACK_ALL,
            sync_before: BARRIER_SYNC_ALL,
            sync_after: BARRIER_SYNC_ALL,
            access_before: BARRIER_ACCESS_COMMON,
            access_after: BARRIER_ACCESS_COMMON,
            _pad: 0,
            resource: 0,
        }
    }
}

#[cfg(all(any(windows, test), target_pointer_width = "64"))]
const _: () = {
    assert!(size_of::<BarrierAction>() == 32);
    assert!(align_of::<BarrierAction>() == 8);
};

// D3D12_BARRIER_SYNC constants (verified against windows::Win32::Graphics::Direct3D12).
#[cfg(any(windows, test))]
const BARRIER_SYNC_NONE: u32 = 0;
#[cfg(any(windows, test))]
const BARRIER_SYNC_ALL: u32 = 1 << 0;
#[cfg(any(windows, test))]
const BARRIER_SYNC_DRAW: u32 = 1 << 1;
#[cfg(any(windows, test))]
const BARRIER_SYNC_INDEX_INPUT: u32 = 1 << 2;
#[cfg(any(windows, test))]
const BARRIER_SYNC_VERTEX_SHADING: u32 = 1 << 3;
#[cfg(any(windows, test))]
const BARRIER_SYNC_PIXEL_SHADING: u32 = 1 << 4;
#[cfg(any(windows, test))]
const BARRIER_SYNC_DEPTH_STENCIL: u32 = 1 << 5;
#[cfg(any(windows, test))]
const BARRIER_SYNC_RENDER_TARGET: u32 = 1 << 6;
#[cfg(any(windows, test))]
const BARRIER_SYNC_COMPUTE_SHADING: u32 = 1 << 7;
#[cfg(any(windows, test))]
const BARRIER_SYNC_RAYTRACING: u32 = 1 << 8;
#[cfg(any(windows, test))]
const BARRIER_SYNC_COPY: u32 = 1 << 9;
#[cfg(any(windows, test))]
const BARRIER_SYNC_RESOLVE: u32 = 1 << 10;
#[cfg(any(windows, test))]
const BARRIER_SYNC_EXECUTE_INDIRECT: u32 = 1 << 11;
#[cfg(any(windows, test))]
const BARRIER_SYNC_ALL_SHADING: u32 = 1 << 12;
#[cfg(any(windows, test))]
const BARRIER_SYNC_NON_PIXEL_SHADING: u32 = 1 << 13;
#[cfg(any(windows, test))]
const BARRIER_SYNC_EMIT_RT_POSTBUILD: u32 = 1 << 14;
#[cfg(any(windows, test))]
const BARRIER_SYNC_CLEAR_UAV: u32 = 1 << 15;
#[cfg(any(windows, test))]
const BARRIER_SYNC_BUILD_RT_AS: u32 = 1 << 23;
#[cfg(any(windows, test))]
const BARRIER_SYNC_COPY_RT_AS: u32 = 1 << 24;
#[cfg(any(windows, test))]
const BARRIER_SYNC_SPLIT: u32 = 1 << 31;

/// All `D3D12_BARRIER_SYNC` bits legal on a DIRECT command list (excluding VIDEO_* and SPLIT).
#[cfg(any(windows, test))]
const VALID_BARRIER_SYNC_DIRECT: u32 = BARRIER_SYNC_ALL
    | BARRIER_SYNC_DRAW
    | BARRIER_SYNC_INDEX_INPUT
    | BARRIER_SYNC_VERTEX_SHADING
    | BARRIER_SYNC_PIXEL_SHADING
    | BARRIER_SYNC_DEPTH_STENCIL
    | BARRIER_SYNC_RENDER_TARGET
    | BARRIER_SYNC_COMPUTE_SHADING
    | BARRIER_SYNC_RAYTRACING
    | BARRIER_SYNC_COPY
    | BARRIER_SYNC_RESOLVE
    | BARRIER_SYNC_EXECUTE_INDIRECT
    | BARRIER_SYNC_ALL_SHADING
    | BARRIER_SYNC_NON_PIXEL_SHADING
    | BARRIER_SYNC_EMIT_RT_POSTBUILD
    | BARRIER_SYNC_CLEAR_UAV
    | BARRIER_SYNC_BUILD_RT_AS
    | BARRIER_SYNC_COPY_RT_AS;

/// Console RT sync bits executed as compute shaders on the PC host.
#[cfg(any(windows, test))]
const BARRIER_SYNC_RT_COMPUTE: u32 =
    BARRIER_SYNC_RAYTRACING | BARRIER_SYNC_BUILD_RT_AS | BARRIER_SYNC_EMIT_RT_POSTBUILD;

// D3D12_BARRIER_ACCESS constants (verified against windows::Win32::Graphics::Direct3D12).
#[cfg(any(windows, test))]
const BARRIER_ACCESS_COMMON: u32 = 0;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_VERTEX_BUFFER: u32 = 1 << 0;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_CONSTANT_BUFFER: u32 = 1 << 1;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_INDEX_BUFFER: u32 = 1 << 2;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_RENDER_TARGET: u32 = 1 << 3;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_UNORDERED_ACCESS: u32 = 1 << 4;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_DEPTH_STENCIL_WRITE: u32 = 1 << 5;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_DEPTH_STENCIL_READ: u32 = 1 << 6;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_SHADER_RESOURCE: u32 = 1 << 7;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_STREAM_OUTPUT: u32 = 1 << 8;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_INDIRECT_ARGUMENT: u32 = 1 << 9;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_COPY_DEST: u32 = 1 << 10;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_COPY_SOURCE: u32 = 1 << 11;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_RESOLVE_DEST: u32 = 1 << 12;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_RESOLVE_SOURCE: u32 = 1 << 13;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_RT_AS_READ: u32 = 1 << 14;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_RT_AS_WRITE: u32 = 1 << 15;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_SHADING_RATE_SOURCE: u32 = 1 << 16;
#[cfg(any(windows, test))]
const BARRIER_ACCESS_NO_ACCESS: u32 = 1 << 31;

/// Buffer-legal `D3D12_BARRIER_ACCESS` bits (excludes texture-only RT/DSV/Resolve/ShadingRate and VIDEO_*).
#[cfg(any(windows, test))]
const VALID_BARRIER_ACCESS_BUFFER: u32 = BARRIER_ACCESS_VERTEX_BUFFER
    | BARRIER_ACCESS_CONSTANT_BUFFER
    | BARRIER_ACCESS_INDEX_BUFFER
    | BARRIER_ACCESS_UNORDERED_ACCESS
    | BARRIER_ACCESS_SHADER_RESOURCE
    | BARRIER_ACCESS_STREAM_OUTPUT
    | BARRIER_ACCESS_INDIRECT_ARGUMENT
    | BARRIER_ACCESS_COPY_DEST
    | BARRIER_ACCESS_COPY_SOURCE
    | BARRIER_ACCESS_RT_AS_READ
    | BARRIER_ACCESS_RT_AS_WRITE;

/// Global-legal `D3D12_BARRIER_ACCESS` bits on a DIRECT list (all non-video access bits).
#[cfg(any(windows, test))]
const VALID_BARRIER_ACCESS_GLOBAL: u32 = VALID_BARRIER_ACCESS_BUFFER
    | BARRIER_ACCESS_RENDER_TARGET
    | BARRIER_ACCESS_DEPTH_STENCIL_WRITE
    | BARRIER_ACCESS_DEPTH_STENCIL_READ
    | BARRIER_ACCESS_RESOLVE_DEST
    | BARRIER_ACCESS_RESOLVE_SOURCE
    | BARRIER_ACCESS_SHADING_RATE_SOURCE;

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(size_of::<RawBarrierGroup>() == size_of::<D3D12_BARRIER_GROUP>());
    assert!(size_of::<D3D12_GLOBAL_BARRIER>() == 16);
    assert!(size_of::<D3D12_TEXTURE_BARRIER>() == 64);
    assert!(size_of::<D3D12_BUFFER_BARRIER>() == 40);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, pResource) == 16);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, pResource) == 24);
    assert!(D3D12_BARRIER_TYPE_GLOBAL.0 == 0);
    assert!(D3D12_BARRIER_TYPE_TEXTURE.0 == 1);
    assert!(D3D12_BARRIER_TYPE_BUFFER.0 == 2);
    assert!(D3D12_BARRIER_SYNC_NONE.0 as u32 == BARRIER_SYNC_NONE);
    assert!(D3D12_BARRIER_SYNC_ALL.0 as u32 == BARRIER_SYNC_ALL);
    assert!(D3D12_BARRIER_SYNC_DRAW.0 as u32 == BARRIER_SYNC_DRAW);
    assert!(D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32 == BARRIER_SYNC_INDEX_INPUT);
    assert!(D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32 == BARRIER_SYNC_VERTEX_SHADING);
    assert!(D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32 == BARRIER_SYNC_PIXEL_SHADING);
    assert!(D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32 == BARRIER_SYNC_DEPTH_STENCIL);
    assert!(D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32 == BARRIER_SYNC_RENDER_TARGET);
    assert!(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32 == BARRIER_SYNC_COMPUTE_SHADING);
    assert!(D3D12_BARRIER_SYNC_RAYTRACING.0 as u32 == BARRIER_SYNC_RAYTRACING);
    assert!(D3D12_BARRIER_SYNC_COPY.0 as u32 == BARRIER_SYNC_COPY);
    assert!(D3D12_BARRIER_SYNC_RESOLVE.0 as u32 == BARRIER_SYNC_RESOLVE);
    assert!(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32 == BARRIER_SYNC_EXECUTE_INDIRECT);
    assert!(D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32 == BARRIER_SYNC_ALL_SHADING);
    assert!(D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32 == BARRIER_SYNC_NON_PIXEL_SHADING);
    assert!(
        D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32
            == BARRIER_SYNC_EMIT_RT_POSTBUILD
    );
    assert!(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32 == BARRIER_SYNC_CLEAR_UAV);
    assert!(
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
            == BARRIER_SYNC_BUILD_RT_AS
    );
    assert!(
        D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
            == BARRIER_SYNC_COPY_RT_AS
    );
    assert!(D3D12_BARRIER_SYNC_SPLIT.0 as u32 == BARRIER_SYNC_SPLIT);
    assert!(D3D12_BARRIER_ACCESS_COMMON.0 as u32 == BARRIER_ACCESS_COMMON);
    assert!(D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32 == BARRIER_ACCESS_VERTEX_BUFFER);
    assert!(D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32 == BARRIER_ACCESS_CONSTANT_BUFFER);
    assert!(D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32 == BARRIER_ACCESS_INDEX_BUFFER);
    assert!(D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32 == BARRIER_ACCESS_RENDER_TARGET);
    assert!(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32 == BARRIER_ACCESS_UNORDERED_ACCESS);
    assert!(
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32 == BARRIER_ACCESS_DEPTH_STENCIL_WRITE
    );
    assert!(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32 == BARRIER_ACCESS_DEPTH_STENCIL_READ);
    assert!(D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32 == BARRIER_ACCESS_SHADER_RESOURCE);
    assert!(D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32 == BARRIER_ACCESS_STREAM_OUTPUT);
    assert!(D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32 == BARRIER_ACCESS_INDIRECT_ARGUMENT);
    assert!(D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32 == BARRIER_ACCESS_COPY_DEST);
    assert!(D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32 == BARRIER_ACCESS_COPY_SOURCE);
    assert!(D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32 == BARRIER_ACCESS_RESOLVE_DEST);
    assert!(D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32 == BARRIER_ACCESS_RESOLVE_SOURCE);
    assert!(
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32
            == BARRIER_ACCESS_RT_AS_READ
    );
    assert!(
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32
            == BARRIER_ACCESS_RT_AS_WRITE
    );
    assert!(
        D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32 == BARRIER_ACCESS_SHADING_RATE_SOURCE
    );
    assert!(D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32 == BARRIER_ACCESS_NO_ACCESS);
};

/// Returns whether every bit set in `access` has at least one compatible
/// pipeline stage bit set in `sync` per D3D12 Enhanced Barrier validation rules.
#[cfg(any(windows, test))]
fn sync_compatible_with_access(sync: u32, access: u32) -> bool {
    const SYNC_SHADER_ANY: u32 = BARRIER_SYNC_DRAW
        | BARRIER_SYNC_VERTEX_SHADING
        | BARRIER_SYNC_PIXEL_SHADING
        | BARRIER_SYNC_COMPUTE_SHADING
        | BARRIER_SYNC_ALL_SHADING
        | BARRIER_SYNC_NON_PIXEL_SHADING;
    let check = |acc_bits: u32, ok_sync: u32| (access & acc_bits) == 0 || (sync & ok_sync) != 0;
    check(
        BARRIER_ACCESS_VERTEX_BUFFER | BARRIER_ACCESS_STREAM_OUTPUT,
        BARRIER_SYNC_DRAW | BARRIER_SYNC_VERTEX_SHADING,
    ) && check(BARRIER_ACCESS_CONSTANT_BUFFER, SYNC_SHADER_ANY)
        && check(
            BARRIER_ACCESS_INDEX_BUFFER,
            BARRIER_SYNC_DRAW | BARRIER_SYNC_INDEX_INPUT,
        )
        && check(
            BARRIER_ACCESS_RENDER_TARGET,
            BARRIER_SYNC_DRAW | BARRIER_SYNC_RENDER_TARGET,
        )
        && check(
            BARRIER_ACCESS_UNORDERED_ACCESS,
            SYNC_SHADER_ANY | BARRIER_SYNC_CLEAR_UAV,
        )
        && check(
            BARRIER_ACCESS_DEPTH_STENCIL_WRITE | BARRIER_ACCESS_DEPTH_STENCIL_READ,
            BARRIER_SYNC_DRAW | BARRIER_SYNC_DEPTH_STENCIL,
        )
        && check(BARRIER_ACCESS_SHADER_RESOURCE, SYNC_SHADER_ANY)
        && check(BARRIER_ACCESS_INDIRECT_ARGUMENT, BARRIER_SYNC_EXECUTE_INDIRECT)
        && check(
            BARRIER_ACCESS_COPY_DEST | BARRIER_ACCESS_COPY_SOURCE,
            BARRIER_SYNC_COPY,
        )
        && check(
            BARRIER_ACCESS_RESOLVE_DEST | BARRIER_ACCESS_RESOLVE_SOURCE,
            BARRIER_SYNC_RESOLVE,
        )
        && check(
            BARRIER_ACCESS_SHADING_RATE_SOURCE,
            BARRIER_SYNC_DRAW | BARRIER_SYNC_PIXEL_SHADING,
        )
}

/// Sanitizes one `(sync, access)` side of a D3D12 Enhanced Barrier so it always
/// satisfies DIRECT command-list validation rules:
/// - `SYNC_NONE` always pairs with `ACCESS_NO_ACCESS`.
/// - `ACCESS_COMMON` always pairs with `SYNC_ALL`.
/// - `SYNC_SPLIT` promotes to `(SYNC_ALL, ACCESS_COMMON)` (never emits an unpaired split).
/// - Console RT sync/access bits translate to compute/copy shader accesses that
///   match how `portside-gpu` executes translated RT/BVH workloads on host buffers.
/// - Unknown/video bits or mismatched `(sync, access)` pairs widen `sync` to `SYNC_ALL`.
#[cfg(any(windows, test))]
fn sanitize_side_for(mut sync: u32, mut access: u32, is_buffer: bool, is_compute: bool) -> (u32, u32) {
    const SYNC_GFX_SHADING: u32 = BARRIER_SYNC_DRAW
        | BARRIER_SYNC_VERTEX_SHADING
        | BARRIER_SYNC_PIXEL_SHADING
        | BARRIER_SYNC_ALL_SHADING
        | BARRIER_SYNC_NON_PIXEL_SHADING;
    const SYNC_GFX_NON_SHADING: u32 = BARRIER_SYNC_INDEX_INPUT
        | BARRIER_SYNC_DEPTH_STENCIL
        | BARRIER_SYNC_RENDER_TARGET
        | BARRIER_SYNC_RESOLVE;
    const VALID_BARRIER_ACCESS_COMPUTE: u32 = BARRIER_ACCESS_CONSTANT_BUFFER
        | BARRIER_ACCESS_UNORDERED_ACCESS
        | BARRIER_ACCESS_SHADER_RESOURCE
        | BARRIER_ACCESS_INDIRECT_ARGUMENT
        | BARRIER_ACCESS_COPY_DEST
        | BARRIER_ACCESS_COPY_SOURCE;

    if sync & BARRIER_SYNC_SPLIT != 0 {
        return (BARRIER_SYNC_ALL, BARRIER_ACCESS_COMMON);
    }
    if sync == BARRIER_SYNC_NONE {
        return (BARRIER_SYNC_NONE, BARRIER_ACCESS_NO_ACCESS);
    }
    if sync & !VALID_BARRIER_SYNC_DIRECT != 0 {
        sync = BARRIER_SYNC_ALL;
    }
    let had_copy_rt = (sync & BARRIER_SYNC_COPY_RT_AS) != 0;
    if sync & BARRIER_SYNC_RT_COMPUTE != 0 {
        sync = (sync & !BARRIER_SYNC_RT_COMPUTE) | BARRIER_SYNC_COMPUTE_SHADING;
    }
    if had_copy_rt {
        sync = (sync & !BARRIER_SYNC_COPY_RT_AS) | BARRIER_SYNC_COMPUTE_SHADING | BARRIER_SYNC_COPY;
    }
    if is_compute && sync != BARRIER_SYNC_ALL {
        if (sync & SYNC_GFX_SHADING) != 0 {
            sync = (sync & !SYNC_GFX_SHADING) | BARRIER_SYNC_COMPUTE_SHADING;
        }
        sync &= !SYNC_GFX_NON_SHADING;
        if sync == 0 {
            sync = BARRIER_SYNC_ALL;
        }
    }
    if sync & BARRIER_SYNC_ALL != 0 {
        sync = BARRIER_SYNC_ALL;
    }

    if access == BARRIER_ACCESS_NO_ACCESS {
        return (sync, BARRIER_ACCESS_NO_ACCESS);
    }
    if access & BARRIER_ACCESS_NO_ACCESS != 0 {
        return (BARRIER_SYNC_ALL, BARRIER_ACCESS_COMMON);
    }
    if access == BARRIER_ACCESS_COMMON {
        return (BARRIER_SYNC_ALL, BARRIER_ACCESS_COMMON);
    }
    if access & !VALID_BARRIER_ACCESS_GLOBAL != 0 {
        return (BARRIER_SYNC_ALL, BARRIER_ACCESS_COMMON);
    }
    if access & BARRIER_ACCESS_RT_AS_WRITE != 0 {
        access = (access & !BARRIER_ACCESS_RT_AS_WRITE) | BARRIER_ACCESS_UNORDERED_ACCESS;
        if had_copy_rt {
            access |= BARRIER_ACCESS_COPY_DEST;
        }
    }
    if access & BARRIER_ACCESS_RT_AS_READ != 0 {
        access = (access & !BARRIER_ACCESS_RT_AS_READ) | BARRIER_ACCESS_SHADER_RESOURCE;
        if had_copy_rt {
            access |= BARRIER_ACCESS_COPY_SOURCE;
        }
    }
    if is_compute {
        access &= VALID_BARRIER_ACCESS_COMPUTE;
        if access == 0 {
            return (BARRIER_SYNC_ALL, BARRIER_ACCESS_COMMON);
        }
    } else if is_buffer {
        access &= VALID_BARRIER_ACCESS_BUFFER;
        if access == 0 {
            return (BARRIER_SYNC_ALL, BARRIER_ACCESS_COMMON);
        }
    }
    if sync != BARRIER_SYNC_ALL && !sync_compatible_with_access(sync, access) {
        sync = BARRIER_SYNC_ALL;
    }
    (sync, access)
}

/// Sanitizes console `(SyncBefore, SyncAfter, AccessBefore, AccessAfter)` masks
/// into a D3D12 Enhanced Barrier tuple guaranteed valid on a PC DIRECT list
/// (or a PC COMPUTE list when `is_compute` is true).
#[cfg(any(windows, test))]
pub(crate) fn sanitize_enhanced_pair_for(
    sb: u32,
    sa: u32,
    ab: u32,
    aa: u32,
    is_buffer: bool,
    is_compute: bool,
) -> (u32, u32, u32, u32) {
    let (sb, ab) = sanitize_side_for(sb, ab, is_buffer, is_compute);
    let (sa, aa) = sanitize_side_for(sa, aa, is_buffer, is_compute);
    (sb, sa, ab, aa)
}

/// Sanitizes console `(SyncBefore, SyncAfter, AccessBefore, AccessAfter)` masks
/// into a D3D12 Enhanced Barrier tuple guaranteed valid on a PC DIRECT list.
#[cfg(any(windows, test))]
pub(crate) fn sanitize_enhanced_pair(
    sb: u32,
    sa: u32,
    ab: u32,
    aa: u32,
    is_buffer: bool,
) -> (u32, u32, u32, u32) {
    sanitize_enhanced_pair_for(sb, sa, ab, aa, is_buffer, false)
}

/// Accumulates a stage-scoped bitwise union of actionable enhanced barriers
/// when a single `Barrier(count, groups)` call exceeds [`MAX_BARRIER_ACTIONS`].
/// Preserves `BARRIER_ACCESS_COMMON (0)` explicitly (since `0 | x` would drop
/// it) and never poisons real access bits with `BARRIER_ACCESS_NO_ACCESS`.
#[cfg(any(windows, test))]
#[derive(Default)]
struct BarrierUnion {
    sb: u32,
    sa: u32,
    ab: u32,
    aa: u32,
    ab_common: bool,
    aa_common: bool,
}

#[cfg(any(windows, test))]
impl BarrierUnion {
    fn fold(&mut self, kind: u32, sb: u32, sa: u32, ab: u32, aa: u32) {
        let is_buffer = kind == BARRIER_ACTION_BUFFER;
        let (mut sb, mut sa, mut ab, mut aa) = sanitize_enhanced_pair(sb, sa, ab, aa, is_buffer);
        if is_buffer {
            (sb, sa, ab, aa) = widen_buffer_host_access(sb, sa, ab, aa);
        }
        if sb != BARRIER_SYNC_NONE {
            self.sb |= sb;
            if ab == BARRIER_ACCESS_COMMON {
                self.ab_common = true;
            } else if ab != BARRIER_ACCESS_NO_ACCESS {
                self.ab |= ab;
            }
        }
        if sa != BARRIER_SYNC_NONE {
            self.sa |= sa;
            if aa == BARRIER_ACCESS_COMMON {
                self.aa_common = true;
            } else if aa != BARRIER_ACCESS_NO_ACCESS {
                self.aa |= aa;
            }
        }
    }

    fn into_action(self) -> BarrierAction {
        let sb = if self.ab_common || (self.sb & BARRIER_SYNC_ALL) != 0 {
            BARRIER_SYNC_ALL
        } else {
            self.sb
        };
        let ab = if sb == BARRIER_SYNC_NONE {
            BARRIER_ACCESS_NO_ACCESS
        } else if self.ab_common {
            BARRIER_ACCESS_COMMON
        } else if self.ab != 0 {
            self.ab
        } else {
            BARRIER_ACCESS_NO_ACCESS
        };
        let sa = if self.aa_common || (self.sa & BARRIER_SYNC_ALL) != 0 {
            BARRIER_SYNC_ALL
        } else {
            self.sa
        };
        let aa = if sa == BARRIER_SYNC_NONE {
            BARRIER_ACCESS_NO_ACCESS
        } else if self.aa_common {
            BARRIER_ACCESS_COMMON
        } else if self.aa != 0 {
            self.aa
        } else {
            BARRIER_ACCESS_NO_ACCESS
        };
        BarrierAction {
            kind: BARRIER_ACTION_GLOBAL,
            sync_before: sb,
            sync_after: sa,
            access_before: ab,
            access_after: aa,
            _pad: 0,
            resource: 0,
        }
    }
}

/// Stack-parses a title `ID3D12GraphicsCommandList7::Barrier(count, groups)`
/// call with zero heap allocation into `out`, returning the number of actionable
/// [`BarrierAction`] entries written (`0` when all barriers are read-only or
/// non-UAV texture transitions handled by [`ensure_state`]).
///
/// - For `GLOBAL` (0) and `BUFFER` (2) groups: records entries whose
///   `SyncBefore != SYNC_NONE` and either `AccessBefore` is `COMMON (0)` or
///   intersects a write access, or (`SyncAfter != SYNC_NONE` and `AccessAfter`
///   is `COMMON (0)` or intersects a write access, covering WAR barriers).
/// - For `TEXTURE` (1) groups: records entries whose `SyncBefore != SYNC_NONE`
///   and `AccessBefore` is `COMMON (0)` or intersects `UNORDERED_ACCESS`, or
///   (`SyncAfter != SYNC_NONE` and `AccessAfter` is `COMMON (0)` or intersects
///   `UNORDERED_ACCESS`).
/// - On `> MAX_BARRIER_ACTIONS` actionable entries, folds every actionable
///   entry in the call into a single stage-scoped `BARRIER_ACTION_GLOBAL` union
///   (avoiding legacy `UAV(NULL)` full-GPU drains).
/// - Conservatively writes a single [`BarrierAction::fallback_all`] on null
///   group/barrier pointers or unknown group types.
#[cfg(any(windows, test))]
pub(crate) fn parse_barrier_groups(
    count: u32,
    groups: *const u8,
    out: &mut [BarrierAction; MAX_BARRIER_ACTIONS],
) -> usize {
    const TYPE_GLOBAL: u32 = 0;
    const TYPE_TEXTURE: u32 = 1;
    const TYPE_BUFFER: u32 = 2;
    const GLOBAL_STRIDE: usize = 16;
    const BUFFER_STRIDE: usize = 40;
    const TEXTURE_STRIDE: usize = 64;
    const ACCESS_WRITE: u32 = BARRIER_ACCESS_RENDER_TARGET
        | BARRIER_ACCESS_UNORDERED_ACCESS
        | BARRIER_ACCESS_DEPTH_STENCIL_WRITE
        | BARRIER_ACCESS_STREAM_OUTPUT
        | BARRIER_ACCESS_COPY_DEST
        | BARRIER_ACCESS_RESOLVE_DEST
        | BARRIER_ACCESS_RT_AS_WRITE;

    #[inline]
    fn record_action(
        out: &mut [BarrierAction; MAX_BARRIER_ACTIONS],
        n: &mut usize,
        overflow: &mut bool,
        union: &mut BarrierUnion,
        action: BarrierAction,
    ) {
        if *overflow {
            union.fold(
                action.kind,
                action.sync_before,
                action.sync_after,
                action.access_before,
                action.access_after,
            );
        } else if *n == out.len() {
            *overflow = true;
            for existing in &out[..*n] {
                union.fold(
                    existing.kind,
                    existing.sync_before,
                    existing.sync_after,
                    existing.access_before,
                    existing.access_after,
                );
            }
            union.fold(
                action.kind,
                action.sync_before,
                action.sync_after,
                action.access_before,
                action.access_after,
            );
        } else {
            out[*n] = action;
            *n += 1;
        }
    }

    if count == 0 {
        return 0;
    }
    if groups.is_null() {
        out[0] = BarrierAction::fallback_all();
        return 1;
    }

    let mut n = 0usize;
    let mut overflow = false;
    let mut union = BarrierUnion::default();
    let group_ptr = groups.cast::<RawBarrierGroup>();
    for i in 0..count as usize {
        // SAFETY: title passes `count` valid `D3D12_BARRIER_GROUP` entries.
        let group = unsafe { group_ptr.add(i).read_unaligned() };
        if group.num_barriers == 0 {
            continue;
        }
        if group.barriers.is_null() {
            out[0] = BarrierAction::fallback_all();
            return 1;
        }
        match group.kind {
            TYPE_GLOBAL => {
                for j in 0..group.num_barriers as usize {
                    // SAFETY: `group.barriers` holds `num_barriers` 16-byte
                    // `D3D12_GLOBAL_BARRIER` entries.
                    let head = unsafe {
                        group
                            .barriers
                            .add(j * GLOBAL_STRIDE)
                            .cast::<[u32; 4]>()
                            .read_unaligned()
                    };
                    let (sb, sa, ab, aa) = (head[0], head[1], head[2], head[3]);
                    let before_writes = sb != BARRIER_SYNC_NONE
                        && (ab == BARRIER_ACCESS_COMMON || (ab & ACCESS_WRITE) != 0);
                    let after_writes = sb != BARRIER_SYNC_NONE
                        && sa != BARRIER_SYNC_NONE
                        && (aa == BARRIER_ACCESS_COMMON || (aa & ACCESS_WRITE) != 0);
                    if before_writes || after_writes {
                        record_action(
                            out,
                            &mut n,
                            &mut overflow,
                            &mut union,
                            BarrierAction {
                                kind: BARRIER_ACTION_GLOBAL,
                                sync_before: sb,
                                sync_after: sa,
                                access_before: ab,
                                access_after: aa,
                                _pad: 0,
                                resource: 0,
                            },
                        );
                    }
                }
            }
            TYPE_BUFFER => {
                for j in 0..group.num_barriers as usize {
                    // SAFETY: `group.barriers` holds `num_barriers` 40-byte
                    // `D3D12_BUFFER_BARRIER` entries with `pResource` at +16.
                    let (head, resource) = unsafe {
                        let base = group.barriers.add(j * BUFFER_STRIDE);
                        (
                            base.cast::<[u32; 4]>().read_unaligned(),
                            base.add(16).cast::<usize>().read_unaligned(),
                        )
                    };
                    let (sb, sa, ab, aa) = (head[0], head[1], head[2], head[3]);
                    let before_writes = sb != BARRIER_SYNC_NONE
                        && (ab == BARRIER_ACCESS_COMMON || (ab & ACCESS_WRITE) != 0);
                    let after_writes = sb != BARRIER_SYNC_NONE
                        && sa != BARRIER_SYNC_NONE
                        && (aa == BARRIER_ACCESS_COMMON || (aa & ACCESS_WRITE) != 0);
                    if before_writes || after_writes {
                        record_action(
                            out,
                            &mut n,
                            &mut overflow,
                            &mut union,
                            BarrierAction {
                                kind: BARRIER_ACTION_BUFFER,
                                sync_before: sb,
                                sync_after: sa,
                                access_before: ab,
                                access_after: aa,
                                _pad: 0,
                                resource,
                            },
                        );
                    }
                }
            }
            TYPE_TEXTURE => {
                for j in 0..group.num_barriers as usize {
                    // SAFETY: `group.barriers` holds `num_barriers` 64-byte
                    // `D3D12_TEXTURE_BARRIER` entries with `pResource` at +24.
                    let (head, resource) = unsafe {
                        let base = group.barriers.add(j * TEXTURE_STRIDE);
                        (
                            base.cast::<[u32; 4]>().read_unaligned(),
                            base.add(24).cast::<usize>().read_unaligned(),
                        )
                    };
                    let (sb, sa, ab, aa) = (head[0], head[1], head[2], head[3]);
                    let uav_before = sb != BARRIER_SYNC_NONE
                        && (ab == BARRIER_ACCESS_COMMON
                            || (ab & BARRIER_ACCESS_UNORDERED_ACCESS) != 0);
                    let uav_after = sb != BARRIER_SYNC_NONE
                        && sa != BARRIER_SYNC_NONE
                        && (aa == BARRIER_ACCESS_COMMON
                            || (aa & BARRIER_ACCESS_UNORDERED_ACCESS) != 0);
                    if uav_before || uav_after {
                        record_action(
                            out,
                            &mut n,
                            &mut overflow,
                            &mut union,
                            BarrierAction {
                                kind: BARRIER_ACTION_TEXTURE,
                                sync_before: sb,
                                sync_after: sa,
                                access_before: ab,
                                access_after: aa,
                                _pad: 0,
                                resource,
                            },
                        );
                    }
                }
            }
            _ => {
                out[0] = BarrierAction::fallback_all();
                return 1;
            }
        }
    }
    if overflow {
        out[0] = union.into_action();
        return 1;
    }
    n
}

#[cfg(test)]
fn barrier_groups_need_uav(count: u32, groups: *const u8) -> bool {
    let mut actions = [BarrierAction::ZERO; MAX_BARRIER_ACTIONS];
    parse_barrier_groups(count, groups, &mut actions) > 0
}

/// Whether enhanced `barrier_groups` translate into targeted per-resource /
/// stage-scoped barriers (on by default; `PORTSIDE_TARGETED_BARRIERS=0` forces
/// the legacy blanket `UAV(NULL)` path).
#[cfg(windows)]
fn targeted_barriers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_TARGETED_BARRIERS").is_none_or(|v| v != "0"))
}

/// Resolves a title texture (honoring `castable_alias_source` and depth twins)
/// and queues targeted UAV barrier(s) only on UAV-capable host textures
/// (skipping non-UAV and unmaterialized textures without triggering global
/// stalls). When Enhanced Barriers are active and the host texture is proven
/// to be in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`, emits a stage-scoped
/// Enhanced `D3D12_TEXTURE_BARRIER` (`UAV -> UAV`) so it merges with buffer
/// barriers into one `list7.Barrier` call. Returns `false` if `title_res` is
/// null or unresolved.
#[cfg(windows)]
fn request_texture_uav_barrier(
    list: &crate::host::HostList,
    enhanced: bool,
    action: &BarrierAction,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let title_res = action.resource as This;
    if title_res.is_null() {
        return false;
    }
    let alias = crate::resource::castable_alias_source(title_res);
    let (target, copy) = match alias.as_ref() {
        Some((held, copy)) => (held.get(), Some(copy.clone())),
        None => (title_res, crate::resource::made_copy(title_res)),
    };
    let Some(copy) = copy else {
        // Valid title texture never materialized on host: no host GPU command
        // has touched it, so skip without eager allocation or global fallback.
        return crate::resource::texture_memory(target).is_some();
    };
    if let Some(colour) = crate::resource::twin_resource(target) {
        list.request_uav_barrier(Some(colour));
        if let Some(plane) = crate::resource::twin_plane_resource(target) {
            list.request_uav_barrier(Some(plane));
        }
        return true;
    }
    if crate::resource::depth_and_unordered(target) {
        // Depth+UAV texture without a twin (e.g. MSAA or `PORTSIDE_DEPTH_TWINS=0`):
        // host depth resource has no UAV flag, so no shader UAV wrote it.
        return true;
    }
    if (copy.flags() & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32)) != 0 {
        if enhanced
            && action.sync_before != BARRIER_SYNC_NONE
            && action.sync_after != BARRIER_SYNC_NONE
            && list.is_texture_in_uav_state(std::sync::Arc::as_ptr(&copy) as usize)
        {
            list.request_enhanced_texture_uav(&copy.texture, action.sync_before, action.sync_after);
        } else {
            list.request_uav_barrier(Some(&copy.texture));
        }
    }
    true
}

/// Resolves a title buffer handle to its title address range `[title_from, title_to)`
/// and every overlapping live host `Shadow` (`BUFFERS` + `LOOSE` windows) so a
/// barrier on an outer or placed buffer never misses an overlapping sub-buffer
/// or loose window bound by shaders.
#[cfg(windows)]
fn resolve_buffer_shadows(
    title_res: This,
    out: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
) -> Option<(u64, u64)> {
    out.clear();
    if title_res.is_null() {
        return None;
    }
    let (data, size) = crate::resource::buffer_bytes(title_res)?;
    if size == 0 {
        return None;
    }
    let title_from = data as u64;
    let title_to = title_from.saturating_add(size);
    crate::shadow::peek_overlapping(title_from, size, out);
    Some((title_from, title_to))
}

/// Widens a sanitized buffer barrier's `(sync, access)` masks to match the host
/// access paths Portside uses for translated buffers while preserving stage scope:
/// - `EXECUTE_INDIRECT` / `INDIRECT_ARGUMENT` may be pre-clamped by a compute
///   shader reading the indirect buffer as `SHADER_RESOURCE` (adds
///   `COMPUTE_SHADING` + `SHADER_RESOURCE`, never `ALL_SHADING`).
/// - Shader/IA buffer reads (`VERTEX_BUFFER`, `CONSTANT_BUFFER`, `INDEX_BUFFER`,
///   `SHADER_RESOURCE`) may be read via bounded raw SRVs (`SHADER_RESOURCE`) or
///   `crate::memory` raw-address `RWByteAddressBuffer` (`UNORDERED_ACCESS`).
///   When `*sync` is already a shader stage (`COMPUTE_SHADING`, `PIXEL_SHADING`,
///   `VERTEX_SHADING`, `NON_PIXEL_SHADING`, `DRAW`, `ALL_SHADING`), `*sync` is
///   preserved verbatim so `COMPUTE -> COMPUTE` barriers never drain graphics!
#[cfg(any(windows, test))]
fn widen_buffer_host_access_for(
    mut sb: u32,
    mut sa: u32,
    mut ab: u32,
    mut aa: u32,
    is_compute: bool,
) -> (u32, u32, u32, u32) {
    const SHADER_READ_ALIAS: u32 = BARRIER_ACCESS_VERTEX_BUFFER
        | BARRIER_ACCESS_CONSTANT_BUFFER
        | BARRIER_ACCESS_INDEX_BUFFER
        | BARRIER_ACCESS_SHADER_RESOURCE;
    const IA_READ_ALIAS: u32 = BARRIER_ACCESS_VERTEX_BUFFER | BARRIER_ACCESS_INDEX_BUFFER;
    const HAS_SHADER_SYNC: u32 = BARRIER_SYNC_ALL
        | BARRIER_SYNC_DRAW
        | BARRIER_SYNC_VERTEX_SHADING
        | BARRIER_SYNC_PIXEL_SHADING
        | BARRIER_SYNC_COMPUTE_SHADING
        | BARRIER_SYNC_ALL_SHADING
        | BARRIER_SYNC_NON_PIXEL_SHADING
        | BARRIER_SYNC_RT_COMPUTE
        | BARRIER_SYNC_COPY_RT_AS;
    let widen = |sync: &mut u32, access: &mut u32, is_after: bool| {
        if *sync == BARRIER_SYNC_NONE
            || *access == BARRIER_ACCESS_NO_ACCESS
            || *access == BARRIER_ACCESS_COMMON
        {
            return;
        }
        let had_shader_read = (*access & SHADER_READ_ALIAS) != 0;
        let had_shader_sync = (*sync & HAS_SHADER_SYNC) != 0;
        if (*sync & BARRIER_SYNC_EXECUTE_INDIRECT) != 0
            || (*access & BARRIER_ACCESS_INDIRECT_ARGUMENT) != 0
        {
            if *sync != BARRIER_SYNC_ALL {
                *sync |= BARRIER_SYNC_COMPUTE_SHADING;
            }
            *access |= BARRIER_ACCESS_SHADER_RESOURCE;
        }
        if had_shader_read {
            // Only add `UNORDERED_ACCESS` on the `after` side (for raw-address
            // `crate::memory` reads); adding `UNORDERED_ACCESS` to a read-only
            // `before` (WAR) barrier forces an unnecessary L2 writeback flush.
            *access |= if is_after {
                BARRIER_ACCESS_SHADER_RESOURCE | BARRIER_ACCESS_UNORDERED_ACCESS
            } else {
                BARRIER_ACCESS_SHADER_RESOURCE
            };
            if !had_shader_sync {
                if is_compute {
                    *sync |= BARRIER_SYNC_COMPUTE_SHADING;
                } else if (*sync & BARRIER_SYNC_INDEX_INPUT) != 0 || (*access & IA_READ_ALIAS) != 0 {
                    *sync |= BARRIER_SYNC_VERTEX_SHADING;
                } else {
                    *sync |= BARRIER_SYNC_ALL_SHADING;
                }
            }
        }
    };
    widen(&mut sb, &mut ab, false);
    widen(&mut sa, &mut aa, true);
    (sb, sa, ab, aa)
}

#[cfg(any(windows, test))]
#[inline]
fn widen_buffer_host_access(sb: u32, sa: u32, ab: u32, aa: u32) -> (u32, u32, u32, u32) {
    widen_buffer_host_access_for(sb, sa, ab, aa, false)
}

/// Emits a sanitized stage-scoped `D3D12_GLOBAL_BARRIER` when enhanced barriers
/// are active on `list`, or falls back to a legacy global `UAV(None)` barrier.
#[cfg(windows)]
fn emit_global_action(list: &crate::host::HostList, enhanced: bool, action: &BarrierAction) {
    if enhanced {
        let (sb, sa, ab, aa) = sanitize_enhanced_pair_for(
            action.sync_before,
            action.sync_after,
            action.access_before,
            action.access_after,
            false,
            list.is_compute(),
        );
        list.request_enhanced_global(sb, sa, ab, aa);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BarrierGroupsScoped, 1);
    } else {
        list.request_uav_barrier(None);
    }
}

/// Applies stack-parsed [`BarrierAction`] entries from
/// `ID3D12GraphicsCommandList7::Barrier(count, groups)` to `this`.
#[cfg(windows)]
pub(crate) fn apply_barrier_actions(this: This, count: u32, actions: &[BarrierAction]) {
    if count == 0 || actions.is_empty() {
        return;
    }
    // Diagnostics: counted, and left out under `PORTSIDE_BARRIER_TEST=groups`.
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    // Use `host_list_held`: every real emitted barrier calls `note_gpu_barrier()`
    // (flushing held indirect runs), so suppressed/no-op barriers do not break
    // indirect merge runs.
    let Some(list) = host_list_held(this) else {
        return;
    };
    with_state_held(this, |_, state| state.synced());

    if !targeted_barriers_on() {
        list.request_uav_barrier(None);
        return;
    }

    let enhanced = list.enhanced_barriers_on();
    let is_compute = list.is_compute();
    let mut need_fallback_all = false;
    let mut buf_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::new();
    for action in actions {
        match action.kind {
            BARRIER_ACTION_TEXTURE => {
                if request_texture_uav_barrier(list, enhanced, action) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::BarrierGroupsTargeted, 1);
                } else {
                    emit_global_action(list, enhanced, action);
                }
            }
            BARRIER_ACTION_BUFFER => {
                let title_range = resolve_buffer_shadows(action.resource as This, &mut buf_shadows);
                if !buf_shadows.is_empty() {
                    if let Some((title_from, title_to)) = title_range {
                        list.note_shadow_barrier(title_from, title_to);
                    }
                    if enhanced {
                        let (ssb, ssa, sab, saa) = sanitize_enhanced_pair_for(
                            action.sync_before,
                            action.sync_after,
                            action.access_before,
                            action.access_after,
                            true,
                            is_compute,
                        );
                        let (sb, sa, ab, aa) =
                            widen_buffer_host_access_for(ssb, ssa, sab, saa, is_compute);
                        for shadow in &buf_shadows {
                            list.request_enhanced_buffer(&shadow.buffer, sb, sa, ab, aa);
                        }
                    } else {
                        for shadow in &buf_shadows {
                            list.request_uav_barrier(Some(&shadow.buffer));
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::BarrierGroupsTargeted, 1);
                } else {
                    emit_global_action(list, enhanced, action);
                }
            }
            BARRIER_ACTION_GLOBAL => {
                emit_global_action(list, enhanced, action);
            }
            _ => {
                need_fallback_all = true;
            }
        }
    }
    if need_fallback_all {
        list.request_uav_barrier(None);
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only write-synchronizing groups queue targeted/scoped barriers.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(windows)]
    {
        if count == 0 {
            return;
        }
        let mut actions = [BarrierAction::ZERO; MAX_BARRIER_ACTIONS];
        let n = parse_barrier_groups(count, groups, &mut actions);
        if n > 0 {
            apply_barrier_actions(this, count, &actions[..n]);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `PORTSIDE_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list_held(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list(list.kind) else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
            host.mark_d3d_cmd();
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    // `defer_write` records no GPU command on the list (it runs on CPU once the
    // list completes), so use `host_list_held` to avoid breaking indirect merges.
    if let Some(list) = host_list_held(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Only the oldest idle lists, those past the age, are stale (memory
    /// stack by skornuta, skornuta/portside-memory-stack 57fb136, GPL-3.0).
    #[cfg(windows)]
    #[test]
    fn only_the_oldest_idle_lists_are_stale() {
        assert_eq!(stale([10, 20, 900, 950].into_iter(), 1000, 100), 2);
        assert_eq!(stale([950u64].into_iter(), 1000, 100), 0);
        assert_eq!(stale(std::iter::empty(), 1000, 100), 0);
        // A clock that reads earlier than a push does not make it stale.
        assert_eq!(stale([2000u64].into_iter(), 1000, 100), 0);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    #[test]
    fn barrier_needs_buffer_uav_filters_split_and_read_only() {
        let make = |kind: u32, flags: u32, state_before: u32, state_after: u32| Barrier {
            kind,
            flags,
            first: std::ptr::null(),
            second: 0xffff_ffff | (u64::from(state_before) << 32),
            last: u64::from(state_after),
        };
        // BEGIN_ONLY split barrier is skipped for all barrier kinds.
        assert!(!barrier_needs_buffer_uav(&make(0, 1, 0x8, 0x40)));
        assert!(!barrier_needs_buffer_uav(&make(2, 1, 0, 0)));
        // Pure read-to-read transitions need no UAV flush.
        assert!(!barrier_needs_buffer_uav(&make(0, 0, 0x40, 0x80))); // NON_PIXEL_SRV -> PIXEL_SRV
        assert!(!barrier_needs_buffer_uav(&make(0, 0, 0xAC3, 0x800))); // GENERIC_READ -> COPY_SOURCE
        assert!(!barrier_needs_buffer_uav(&make(0, 0, 0x200, 0x40))); // INDIRECT_ARG -> NON_PIXEL_SRV
        // Write / COMMON transitions (including END_ONLY and console high bits) require sync.
        assert!(barrier_needs_buffer_uav(&make(0, 0, 0x0, 0x40))); // COMMON -> SRV
        assert!(barrier_needs_buffer_uav(&make(0, 0, 0x8000_0000, 0x40))); // console bits + COMMON
        assert!(barrier_needs_buffer_uav(&make(0, 0, 0x8, 0x40))); // UAV -> SRV
        assert!(barrier_needs_buffer_uav(&make(0, 2, 0x8, 0x40))); // END_ONLY UAV -> SRV
        assert!(barrier_needs_buffer_uav(&make(0, 0, 0x400, 0x40))); // COPY_DEST -> SRV
        assert!(barrier_needs_buffer_uav(&make(0, 0, 0x4, 0x40))); // RENDER_TARGET -> SRV
        // Aliasing (1) and UAV (2) barriers require sync.
        assert!(barrier_needs_buffer_uav(&make(1, 0, 0, 0)));
        assert!(barrier_needs_buffer_uav(&make(2, 0, 0, 0)));
    }

    #[test]
    fn barrier_groups_need_uav_parses_all_group_types() {
        const SYNC_NONE: u32 = 0;
        const SYNC_ALL: u32 = 1;
        const SYNC_COMPUTE: u32 = 128;
        const SYNC_COPY: u32 = 512;
        const SYNC_ALL_SHADING: u32 = 4096;
        const ACCESS_COMMON: u32 = 0;
        const ACCESS_RT: u32 = 8;
        const ACCESS_UAV: u32 = 16;
        const ACCESS_DS_WRITE: u32 = 32;
        const ACCESS_SRV: u32 = 128;
        const ACCESS_COPY_DEST: u32 = 1024;
        const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

        // Edge & conservative fallback cases.
        assert!(!barrier_groups_need_uav(0, std::ptr::null()));
        assert!(barrier_groups_need_uav(1, std::ptr::null()));

        let empty = [RawBarrierGroup {
            kind: 2,
            num_barriers: 0,
            barriers: std::ptr::null(),
        }];
        assert!(!barrier_groups_need_uav(1, empty.as_ptr().cast()));

        let null_payload = [RawBarrierGroup {
            kind: 2,
            num_barriers: 1,
            barriers: std::ptr::null(),
        }];
        assert!(barrier_groups_need_uav(1, null_payload.as_ptr().cast()));

        let dummy_word = 0u32;
        let unknown_kind = [RawBarrierGroup {
            kind: 99,
            num_barriers: 1,
            barriers: (&raw const dummy_word).cast(),
        }];
        assert!(barrier_groups_need_uav(1, unknown_kind.as_ptr().cast()));

        // GLOBAL barriers (16-byte stride).
        let global_noop: [[u32; 4]; 3] = [
            [SYNC_NONE, SYNC_ALL, ACCESS_COMMON, ACCESS_SRV],
            [SYNC_COMPUTE, SYNC_COMPUTE, ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
            [SYNC_ALL, SYNC_ALL, ACCESS_SRV, ACCESS_SRV],
        ];
        let g_noop = [RawBarrierGroup {
            kind: 0,
            num_barriers: global_noop.len() as u32,
            barriers: global_noop.as_ptr().cast(),
        }];
        assert!(!barrier_groups_need_uav(1, g_noop.as_ptr().cast()));

        let global_common: [[u32; 4]; 1] = [[SYNC_ALL_SHADING, SYNC_COMPUTE, ACCESS_COMMON, ACCESS_SRV]];
        let g_common = [RawBarrierGroup {
            kind: 0,
            num_barriers: 1,
            barriers: global_common.as_ptr().cast(),
        }];
        assert!(barrier_groups_need_uav(1, g_common.as_ptr().cast()));

        // BUFFER barriers (40-byte stride: 10 u32s each).
        let mut buf_pair = [[0u32; 10]; 2];
        buf_pair[0][0] = SYNC_ALL;
        buf_pair[0][2] = ACCESS_SRV;
        buf_pair[1][0] = SYNC_COPY;
        buf_pair[1][2] = ACCESS_COPY_DEST;
        let g_buf_read_only = [RawBarrierGroup {
            kind: 2,
            num_barriers: 1,
            barriers: buf_pair.as_ptr().cast(),
        }];
        assert!(!barrier_groups_need_uav(1, g_buf_read_only.as_ptr().cast()));
        let g_buf_second_write = [RawBarrierGroup {
            kind: 2,
            num_barriers: 2,
            barriers: buf_pair.as_ptr().cast(),
        }];
        assert!(barrier_groups_need_uav(1, g_buf_second_write.as_ptr().cast()));

        // TEXTURE barriers (64-byte stride: 16 u32s each).
        let mut tex_pair = [[0u32; 16]; 2];
        tex_pair[0][0] = SYNC_ALL;
        tex_pair[0][2] = ACCESS_RT | ACCESS_DS_WRITE; // non-UAV texture write handled by ensure_state
        tex_pair[1][0] = SYNC_COMPUTE;
        tex_pair[1][2] = ACCESS_UAV;
        let g_tex_non_uav = [RawBarrierGroup {
            kind: 1,
            num_barriers: 1,
            barriers: tex_pair.as_ptr().cast(),
        }];
        assert!(!barrier_groups_need_uav(1, g_tex_non_uav.as_ptr().cast()));
        let g_tex_uav = [RawBarrierGroup {
            kind: 1,
            num_barriers: 2,
            barriers: tex_pair.as_ptr().cast(),
        }];
        assert!(barrier_groups_need_uav(1, g_tex_uav.as_ptr().cast()));

        // Multi-group: read-only texture group followed by UAV global group -> true.
        let global_uav: [[u32; 4]; 1] = [[SYNC_COMPUTE, SYNC_COMPUTE, ACCESS_UAV, ACCESS_UAV]];
        let multi = [
            g_tex_non_uav[0],
            RawBarrierGroup {
                kind: 0,
                num_barriers: 1,
                barriers: global_uav.as_ptr().cast(),
            },
        ];
        assert!(barrier_groups_need_uav(2, multi.as_ptr().cast()));
    }

    #[test]
    fn barrier_action_parse_and_sanitize() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<BarrierAction>(), 32);

        // 1. Multi-group stack parsing (GLOBAL + BUFFER + TEXTURE) with mixed
        //    non-actionable and actionable entries, verifying resource offsets.
        let global_entries: [[u32; 4]; 2] = [
            [
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_SHADER_RESOURCE,
                BARRIER_ACCESS_SHADER_RESOURCE,
            ],
            [
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE | BARRIER_ACCESS_UNORDERED_ACCESS,
            ],
        ];
        let fake_buf: usize = 0x1122_3344_5566_7788u64 as usize;
        let mut buf_raw = [[0u8; 40]; 2];
        // Entry 0: read-only (skipped).
        buf_raw[0][0..4].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        buf_raw[0][8..12].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        // Entry 1: compute UAV -> ExecuteIndirect indirect-arg, pResource at +16.
        buf_raw[1][0..4].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        buf_raw[1][4..8].copy_from_slice(&BARRIER_SYNC_EXECUTE_INDIRECT.to_ne_bytes());
        buf_raw[1][8..12].copy_from_slice(&BARRIER_ACCESS_UNORDERED_ACCESS.to_ne_bytes());
        buf_raw[1][12..16].copy_from_slice(&BARRIER_ACCESS_INDIRECT_ARGUMENT.to_ne_bytes());
        buf_raw[1][16..16 + size_of::<usize>()].copy_from_slice(&fake_buf.to_ne_bytes());

        let fake_tex: usize = 0x2233_4455_6677_8899u64 as usize;
        let mut tex_raw = [[0u8; 64]; 2];
        // Entry 0: RT -> SRV texture barrier (handled by ensure_state -> skipped).
        tex_raw[0][0..4].copy_from_slice(&BARRIER_SYNC_RENDER_TARGET.to_ne_bytes());
        tex_raw[0][4..8].copy_from_slice(&BARRIER_SYNC_PIXEL_SHADING.to_ne_bytes());
        tex_raw[0][8..12].copy_from_slice(&BARRIER_ACCESS_RENDER_TARGET.to_ne_bytes());
        tex_raw[0][12..16].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        // Entry 1: compute UAV -> pixel SRV texture barrier, pResource at +24.
        tex_raw[1][0..4].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        tex_raw[1][4..8].copy_from_slice(&BARRIER_SYNC_PIXEL_SHADING.to_ne_bytes());
        tex_raw[1][8..12].copy_from_slice(&BARRIER_ACCESS_UNORDERED_ACCESS.to_ne_bytes());
        tex_raw[1][12..16].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        tex_raw[1][24..24 + size_of::<usize>()].copy_from_slice(&fake_tex.to_ne_bytes());

        let groups = [
            RawBarrierGroup {
                kind: 0,
                num_barriers: 2,
                barriers: global_entries.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 2,
                num_barriers: 2,
                barriers: buf_raw.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 1,
                num_barriers: 2,
                barriers: tex_raw.as_ptr().cast(),
            },
        ];
        let mut actions = [BarrierAction::ZERO; MAX_BARRIER_ACTIONS];
        let n = parse_barrier_groups(groups.len() as u32, groups.as_ptr().cast(), &mut actions);
        assert_eq!(n, 3);
        assert_eq!(
            actions[0],
            BarrierAction {
                kind: BARRIER_ACTION_GLOBAL,
                sync_before: BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: BARRIER_SYNC_COMPUTE_SHADING,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: BARRIER_ACCESS_SHADER_RESOURCE | BARRIER_ACCESS_UNORDERED_ACCESS,
                _pad: 0,
                resource: 0,
            }
        );
        assert_eq!(
            actions[1],
            BarrierAction {
                kind: BARRIER_ACTION_BUFFER,
                sync_before: BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: BARRIER_SYNC_EXECUTE_INDIRECT,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT,
                _pad: 0,
                resource: fake_buf,
            }
        );
        assert_eq!(
            actions[2],
            BarrierAction {
                kind: BARRIER_ACTION_TEXTURE,
                sync_before: BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: BARRIER_SYNC_PIXEL_SHADING,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: BARRIER_ACCESS_SHADER_RESOURCE,
                _pad: 0,
                resource: fake_tex,
            }
        );

        // 2. Zero-actionable groups parse to 0 AND enqueue 0 words in thin.rs.
        let noop_groups = [
            RawBarrierGroup {
                kind: 0,
                num_barriers: 1,
                barriers: global_entries.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 2,
                num_barriers: 1,
                barriers: buf_raw.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 1,
                num_barriers: 1,
                barriers: tex_raw.as_ptr().cast(),
            },
        ];
        assert_eq!(
            parse_barrier_groups(noop_groups.len() as u32, noop_groups.as_ptr().cast(), &mut actions),
            0
        );
        #[cfg(windows)]
        {
            assert!(
                thin::record_barrier_groups_for_test(
                    noop_groups.len() as u32,
                    noop_groups.as_ptr().cast(),
                )
                .is_empty(),
                "thin stream must skip enqueueing BARRIER_GROUPS when 0 barriers are actionable"
            );
            let encoded = thin::record_barrier_groups_for_test(
                groups.len() as u32,
                groups.as_ptr().cast(),
            );
            assert_eq!(encoded.len(), 1 + 2 + 3 * (size_of::<BarrierAction>() / size_of::<u64>()));
        }

        // 3. Stack overflow (>128 actionable) folds into a stage-scoped union;
        //    null pointers and unknown kind still produce FallbackGlobalAll.
        assert_eq!(MAX_BARRIER_ACTIONS, 128);
        let mut exact_max_plus_noop = [[0u32; 4]; MAX_BARRIER_ACTIONS + 2];
        for e in &mut exact_max_plus_noop[..MAX_BARRIER_ACTIONS] {
            *e = [
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE,
            ];
        }
        // Trailing non-actionable entries must NOT trigger overflow.
        exact_max_plus_noop[MAX_BARRIER_ACTIONS] = [
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_ACCESS_SHADER_RESOURCE,
            BARRIER_ACCESS_SHADER_RESOURCE,
        ];
        exact_max_plus_noop[MAX_BARRIER_ACTIONS + 1] = [
            BARRIER_SYNC_NONE,
            BARRIER_SYNC_ALL,
            BARRIER_ACCESS_COMMON,
            BARRIER_ACCESS_COMMON,
        ];
        let g_exact = [RawBarrierGroup {
            kind: 0,
            num_barriers: exact_max_plus_noop.len() as u32,
            barriers: exact_max_plus_noop.as_ptr().cast(),
        }];
        assert_eq!(
            parse_barrier_groups(1, g_exact.as_ptr().cast(), &mut actions),
            MAX_BARRIER_ACTIONS
        );

        let overflow_129 = [[
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_ACCESS_UNORDERED_ACCESS,
            BARRIER_ACCESS_SHADER_RESOURCE,
        ]; MAX_BARRIER_ACTIONS + 1];
        let g_overflow = [RawBarrierGroup {
            kind: 0,
            num_barriers: overflow_129.len() as u32,
            barriers: overflow_129.as_ptr().cast(),
        }];
        assert_eq!(parse_barrier_groups(1, g_overflow.as_ptr().cast(), &mut actions), 1);
        assert_eq!(
            actions[0],
            BarrierAction {
                kind: BARRIER_ACTION_GLOBAL,
                sync_before: BARRIER_SYNC_COMPUTE_SHADING,
                sync_after: BARRIER_SYNC_COMPUTE_SHADING,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS,
                access_after: BARRIER_ACCESS_SHADER_RESOURCE,
                _pad: 0,
                resource: 0,
            }
        );

        assert_eq!(parse_barrier_groups(1, std::ptr::null(), &mut actions), 1);
        assert_eq!(actions[0], BarrierAction::fallback_all());

        let unknown = [RawBarrierGroup {
            kind: 99,
            num_barriers: 1,
            barriers: global_entries.as_ptr().cast(),
        }];
        assert_eq!(parse_barrier_groups(1, unknown.as_ptr().cast(), &mut actions), 1);
        assert_eq!(actions[0], BarrierAction::fallback_all());

        // 4. `sanitize_enhanced_pair` D3D12 Enhanced Barrier validation rules.
        // ACCESS_COMMON requires SYNC_ALL.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_COMMON,
                BARRIER_ACCESS_SHADER_RESOURCE,
                false,
            ),
            (
                BARRIER_SYNC_ALL,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_COMMON,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_PIXEL_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_COMMON,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_ALL,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_COMMON,
            )
        );

        // SYNC_NONE pairs cleanly with ACCESS_NO_ACCESS.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_NONE,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_COMMON,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_NONE,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_NO_ACCESS,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_NONE,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_NO_ACCESS,
                false,
            ),
            (
                BARRIER_SYNC_NONE,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_NO_ACCESS,
                BARRIER_ACCESS_NO_ACCESS,
            )
        );

        // Valid stage-scoped pairs pass through unchanged.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_EXECUTE_INDIRECT,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_EXECUTE_INDIRECT,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING | BARRIER_SYNC_COPY,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_SHADER_RESOURCE,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING | BARRIER_SYNC_COPY,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );

        // Mismatched (sync, access) widens sync to SYNC_ALL.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_DRAW,
                BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
                true,
            ),
            (
                BARRIER_SYNC_ALL,
                BARRIER_SYNC_ALL,
                BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
            )
        );

        // Buffer barriers strip texture-only accesses; global barriers retain them.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_DRAW,
                BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_RENDER_TARGET,
                BARRIER_ACCESS_RENDER_TARGET,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_ALL,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_COMMON,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_DRAW,
                BARRIER_SYNC_PIXEL_SHADING,
                BARRIER_ACCESS_RENDER_TARGET,
                BARRIER_ACCESS_SHADER_RESOURCE,
                false,
            ),
            (
                BARRIER_SYNC_DRAW,
                BARRIER_SYNC_PIXEL_SHADING,
                BARRIER_ACCESS_RENDER_TARGET,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );

        // Split barriers, video/unknown sync bits, unknown/mixed access bits widen safely.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_SPLIT,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_NO_ACCESS,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_ALL,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_COMMON,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                0x0010_0000, // VIDEO_DECODE (invalid on DIRECT list)
                0x0008_0000, // unknown bit
                BARRIER_ACCESS_UNORDERED_ACCESS,
                0x0400_0000, // unknown access bit
                false,
            ),
            (
                BARRIER_SYNC_ALL,
                BARRIER_SYNC_ALL,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_COMMON,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_NO_ACCESS | BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE,
                true,
            ),
            (
                BARRIER_SYNC_ALL,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_COMMON,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );

        // Console RT sync/access bits map to host compute/copy stages on Shadow buffers.
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_BUILD_RT_AS,
                BARRIER_SYNC_RAYTRACING,
                BARRIER_ACCESS_RT_AS_WRITE,
                BARRIER_ACCESS_RT_AS_READ,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );
        assert_eq!(
            sanitize_enhanced_pair(
                BARRIER_SYNC_COPY_RT_AS,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_RT_AS_WRITE,
                BARRIER_ACCESS_SHADER_RESOURCE,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING | BARRIER_SYNC_COPY,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );
    }

    #[test]
    fn war_barriers_and_texture_common_preserved() {
        let mut actions = [BarrierAction::ZERO; MAX_BARRIER_ACTIONS];

        // 1. Buffer WAR barriers (`SRV -> UAV` and `VERTEX_BUFFER -> UAV`) are kept.
        let mut bufs = [[0u8; 40]; 2];
        let b0: usize = 0x1000;
        let b1: usize = 0x2000;
        // Entry 0: COMPUTE SRV -> COMPUTE UAV (WAR).
        bufs[0][0..4].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        bufs[0][4..8].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        bufs[0][8..12].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        bufs[0][12..16].copy_from_slice(&BARRIER_ACCESS_UNORDERED_ACCESS.to_ne_bytes());
        bufs[0][16..16 + size_of::<usize>()].copy_from_slice(&b0.to_ne_bytes());
        // Entry 1: VERTEX_SHADING VERTEX_BUFFER -> COMPUTE UAV (WAR).
        bufs[1][0..4].copy_from_slice(&BARRIER_SYNC_VERTEX_SHADING.to_ne_bytes());
        bufs[1][4..8].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        bufs[1][8..12].copy_from_slice(&BARRIER_ACCESS_VERTEX_BUFFER.to_ne_bytes());
        bufs[1][12..16].copy_from_slice(&BARRIER_ACCESS_UNORDERED_ACCESS.to_ne_bytes());
        bufs[1][16..16 + size_of::<usize>()].copy_from_slice(&b1.to_ne_bytes());

        let g_buf = [RawBarrierGroup {
            kind: 2,
            num_barriers: 2,
            barriers: bufs.as_ptr().cast(),
        }];
        assert_eq!(parse_barrier_groups(1, g_buf.as_ptr().cast(), &mut actions), 2);
        assert_eq!(actions[0].kind, BARRIER_ACTION_BUFFER);
        assert_eq!(actions[0].resource, b0);
        assert_eq!(actions[1].kind, BARRIER_ACTION_BUFFER);
        assert_eq!(actions[1].resource, b1);

        // 2. Texture WAR (`SRV -> UAV`) and `ACCESS_COMMON` (before or after) are preserved;
        //    `SYNC_NONE` with `ACCESS_COMMON` remains non-actionable.
        let mut tex = [[0u8; 64]; 4];
        let t0: usize = 0x3000;
        let t1: usize = 0x4000;
        let t2: usize = 0x5000;
        // Entry 0: PIXEL SRV -> COMPUTE UAV (texture WAR).
        tex[0][0..4].copy_from_slice(&BARRIER_SYNC_PIXEL_SHADING.to_ne_bytes());
        tex[0][4..8].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
        tex[0][8..12].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        tex[0][12..16].copy_from_slice(&BARRIER_ACCESS_UNORDERED_ACCESS.to_ne_bytes());
        tex[0][24..24 + size_of::<usize>()].copy_from_slice(&t0.to_ne_bytes());
        // Entry 1: ALL COMMON -> PIXEL SRV (before COMMON).
        tex[1][0..4].copy_from_slice(&BARRIER_SYNC_ALL.to_ne_bytes());
        tex[1][4..8].copy_from_slice(&BARRIER_SYNC_PIXEL_SHADING.to_ne_bytes());
        tex[1][8..12].copy_from_slice(&BARRIER_ACCESS_COMMON.to_ne_bytes());
        tex[1][12..16].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        tex[1][24..24 + size_of::<usize>()].copy_from_slice(&t1.to_ne_bytes());
        // Entry 2: PIXEL SRV -> ALL COMMON (after COMMON).
        tex[2][0..4].copy_from_slice(&BARRIER_SYNC_PIXEL_SHADING.to_ne_bytes());
        tex[2][4..8].copy_from_slice(&BARRIER_SYNC_ALL.to_ne_bytes());
        tex[2][8..12].copy_from_slice(&BARRIER_ACCESS_SHADER_RESOURCE.to_ne_bytes());
        tex[2][12..16].copy_from_slice(&BARRIER_ACCESS_COMMON.to_ne_bytes());
        tex[2][24..24 + size_of::<usize>()].copy_from_slice(&t2.to_ne_bytes());
        // Entry 3: SYNC_NONE COMMON -> ALL COMMON (discard/init, must be skipped).
        tex[3][0..4].copy_from_slice(&BARRIER_SYNC_NONE.to_ne_bytes());
        tex[3][4..8].copy_from_slice(&BARRIER_SYNC_ALL.to_ne_bytes());
        tex[3][8..12].copy_from_slice(&BARRIER_ACCESS_COMMON.to_ne_bytes());
        tex[3][12..16].copy_from_slice(&BARRIER_ACCESS_COMMON.to_ne_bytes());

        let g_tex = [RawBarrierGroup {
            kind: 1,
            num_barriers: 4,
            barriers: tex.as_ptr().cast(),
        }];
        assert_eq!(parse_barrier_groups(1, g_tex.as_ptr().cast(), &mut actions), 3);
        assert_eq!((actions[0].kind, actions[0].resource), (BARRIER_ACTION_TEXTURE, t0));
        assert_eq!((actions[1].kind, actions[1].resource), (BARRIER_ACTION_TEXTURE, t1));
        assert_eq!((actions[2].kind, actions[2].resource), (BARRIER_ACTION_TEXTURE, t2));
    }

    #[test]
    fn widen_buffer_host_access_preserves_stage_scope() {
        // Pure COMPUTE -> COMPUTE (`UAV -> SRV`) must NEVER widen to `ALL_SHADING`.
        assert_eq!(
            widen_buffer_host_access(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE | BARRIER_ACCESS_UNORDERED_ACCESS,
            )
        );

        // COMPUTE -> PIXEL (`UAV -> SRV | CBV`) stays `COMPUTE -> PIXEL`.
        assert_eq!(
            widen_buffer_host_access(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_PIXEL_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE | BARRIER_ACCESS_CONSTANT_BUFFER,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_PIXEL_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE
                    | BARRIER_ACCESS_CONSTANT_BUFFER
                    | BARRIER_ACCESS_UNORDERED_ACCESS,
            )
        );

        // VERTEX -> COMPUTE WAR (`VERTEX_BUFFER -> UAV`) stays `VERTEX -> COMPUTE`
        // without adding `UNORDERED_ACCESS` on the read-only `before` side.
        assert_eq!(
            widen_buffer_host_access(
                BARRIER_SYNC_VERTEX_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_VERTEX_BUFFER,
                BARRIER_ACCESS_UNORDERED_ACCESS,
            ),
            (
                BARRIER_SYNC_VERTEX_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_VERTEX_BUFFER | BARRIER_ACCESS_SHADER_RESOURCE,
                BARRIER_ACCESS_UNORDERED_ACCESS,
            )
        );

        // COMPUTE -> EXECUTE_INDIRECT (`UAV -> INDIRECT_ARGUMENT`) adds only
        // `COMPUTE_SHADING` + `SHADER_RESOURCE` for our clamp CS (no `ALL_SHADING`, no `UAV`).
        assert_eq!(
            widen_buffer_host_access(
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_EXECUTE_INDIRECT,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDIRECT_ARGUMENT,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_EXECUTE_INDIRECT | BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDIRECT_ARGUMENT | BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );

        // Non-shader `INDEX_INPUT` (`INDEX_BUFFER`) widens only to `INDEX_INPUT | VERTEX_SHADING`.
        let (sb, sa, ab, aa) = widen_buffer_host_access(
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_SYNC_INDEX_INPUT,
            BARRIER_ACCESS_UNORDERED_ACCESS,
            BARRIER_ACCESS_INDEX_BUFFER,
        );
        assert_eq!(
            (sb, sa, ab, aa),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_INDEX_INPUT | BARRIER_SYNC_VERTEX_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_INDEX_BUFFER
                    | BARRIER_ACCESS_SHADER_RESOURCE
                    | BARRIER_ACCESS_UNORDERED_ACCESS,
            )
        );
        assert!(sync_compatible_with_access(sa, aa));

        // Combined `EXECUTE_INDIRECT | INDEX_INPUT` adds both `COMPUTE_SHADING` and `VERTEX_SHADING`.
        let (_, sa_both, _, aa_both) = widen_buffer_host_access(
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_SYNC_EXECUTE_INDIRECT | BARRIER_SYNC_INDEX_INPUT,
            BARRIER_ACCESS_UNORDERED_ACCESS,
            BARRIER_ACCESS_INDIRECT_ARGUMENT | BARRIER_ACCESS_INDEX_BUFFER,
        );
        assert_eq!(
            sa_both,
            BARRIER_SYNC_EXECUTE_INDIRECT
                | BARRIER_SYNC_INDEX_INPUT
                | BARRIER_SYNC_COMPUTE_SHADING
                | BARRIER_SYNC_VERTEX_SHADING
        );
        assert!(sync_compatible_with_access(sa_both, aa_both));
    }

    #[test]
    fn barrier_overflow_produces_stage_scoped_union() {
        let mut actions = [BarrierAction::ZERO; MAX_BARRIER_ACTIONS];

        // 1. 128 COMPUTE buffer barriers (`UAV -> INDIRECT_ARGUMENT`) + 1 COMPUTE global
        //    barrier (`UAV -> SRV`) + 1 COPY buffer barrier (`COPY_DEST -> SRV`, `SYNC_NONE` after):
        //    must produce 1 stage-scoped `BARRIER_ACTION_GLOBAL` without `ALL_SHADING` or `SYNC_ALL`,
        //    preserving indirect clamp widening and avoiding `NO_ACCESS` poisoning!
        let mut bufs = [[0u8; 40]; MAX_BARRIER_ACTIONS];
        for entry in &mut bufs {
            entry[0..4].copy_from_slice(&BARRIER_SYNC_COMPUTE_SHADING.to_ne_bytes());
            entry[4..8].copy_from_slice(&BARRIER_SYNC_EXECUTE_INDIRECT.to_ne_bytes());
            entry[8..12].copy_from_slice(&BARRIER_ACCESS_UNORDERED_ACCESS.to_ne_bytes());
            entry[12..16].copy_from_slice(&BARRIER_ACCESS_INDIRECT_ARGUMENT.to_ne_bytes());
        }
        let trailing_globals: [[u32; 4]; 2] = [
            [
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE,
            ],
            [
                BARRIER_SYNC_COPY,
                BARRIER_SYNC_NONE,
                BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_NO_ACCESS,
            ],
        ];
        let groups = [
            RawBarrierGroup {
                kind: 2,
                num_barriers: bufs.len() as u32,
                barriers: bufs.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 0,
                num_barriers: trailing_globals.len() as u32,
                barriers: trailing_globals.as_ptr().cast(),
            },
        ];
        assert_eq!(parse_barrier_groups(2, groups.as_ptr().cast(), &mut actions), 1);
        assert_eq!(
            actions[0],
            BarrierAction {
                kind: BARRIER_ACTION_GLOBAL,
                sync_before: BARRIER_SYNC_COMPUTE_SHADING | BARRIER_SYNC_COPY,
                sync_after: BARRIER_SYNC_EXECUTE_INDIRECT | BARRIER_SYNC_COMPUTE_SHADING,
                access_before: BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_COPY_DEST,
                access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT | BARRIER_ACCESS_SHADER_RESOURCE,
                _pad: 0,
                resource: 0,
            }
        );

        // 2. Overflow where ANY entry has `ACCESS_COMMON (0)` must preserve `COMMON`
        //    (promoted with `SYNC_ALL`) instead of losing `0` under bitwise OR.
        let trailing_common: [[u32; 4]; 1] = [[
            BARRIER_SYNC_COMPUTE_SHADING,
            BARRIER_SYNC_PIXEL_SHADING,
            BARRIER_ACCESS_COMMON,
            BARRIER_ACCESS_SHADER_RESOURCE,
        ]];
        let groups_common = [
            RawBarrierGroup {
                kind: 2,
                num_barriers: bufs.len() as u32,
                barriers: bufs.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 0,
                num_barriers: 1,
                barriers: trailing_common.as_ptr().cast(),
            },
        ];
        assert_eq!(
            parse_barrier_groups(2, groups_common.as_ptr().cast(), &mut actions),
            1
        );
        assert_eq!(
            actions[0],
            BarrierAction {
                kind: BARRIER_ACTION_GLOBAL,
                sync_before: BARRIER_SYNC_ALL,
                sync_after: BARRIER_SYNC_EXECUTE_INDIRECT
                    | BARRIER_SYNC_COMPUTE_SHADING
                    | BARRIER_SYNC_PIXEL_SHADING,
                access_before: BARRIER_ACCESS_COMMON,
                access_after: BARRIER_ACCESS_INDIRECT_ARGUMENT | BARRIER_ACCESS_SHADER_RESOURCE,
                _pad: 0,
                resource: 0,
            }
        );

        // 3. Unknown group after overflow still falls back conservatively to `fallback_all`.
        let groups_unknown = [
            RawBarrierGroup {
                kind: 2,
                num_barriers: bufs.len() as u32,
                barriers: bufs.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 0,
                num_barriers: 1,
                barriers: trailing_globals.as_ptr().cast(),
            },
            RawBarrierGroup {
                kind: 99,
                num_barriers: 1,
                barriers: trailing_globals.as_ptr().cast(),
            },
        ];
        assert_eq!(
            parse_barrier_groups(3, groups_unknown.as_ptr().cast(), &mut actions),
            1
        );
        assert_eq!(actions[0], BarrierAction::fallback_all());
    }

    #[test]
    fn compute_enhanced_barrier_sanitization_and_widening() {
        // Graphics shading stages map to COMPUTE_SHADING and graphics access bits strip cleanly.
        assert_eq!(
            sanitize_enhanced_pair_for(
                BARRIER_SYNC_ALL_SHADING | BARRIER_SYNC_PIXEL_SHADING,
                BARRIER_SYNC_VERTEX_SHADING | BARRIER_SYNC_INDEX_INPUT,
                BARRIER_ACCESS_UNORDERED_ACCESS | BARRIER_ACCESS_RENDER_TARGET,
                BARRIER_ACCESS_SHADER_RESOURCE | BARRIER_ACCESS_VERTEX_BUFFER | BARRIER_ACCESS_INDEX_BUFFER,
                false,
                true,
            ),
            (
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_UNORDERED_ACCESS,
                BARRIER_ACCESS_SHADER_RESOURCE,
            )
        );
        // Pure graphics-only access/sync promotes cleanly to (SYNC_ALL, ACCESS_COMMON).
        assert_eq!(
            sanitize_enhanced_pair_for(
                BARRIER_SYNC_RENDER_TARGET,
                BARRIER_SYNC_DEPTH_STENCIL,
                BARRIER_ACCESS_RENDER_TARGET,
                BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                false,
                true,
            ),
            (
                BARRIER_SYNC_ALL,
                BARRIER_SYNC_ALL,
                BARRIER_ACCESS_COMMON,
                BARRIER_ACCESS_COMMON,
            )
        );
        // Buffer widening on a compute list adds COMPUTE_SHADING (never VERTEX_SHADING / ALL_SHADING).
        assert_eq!(
            widen_buffer_host_access_for(
                BARRIER_SYNC_COPY,
                BARRIER_SYNC_COPY,
                BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_CONSTANT_BUFFER | BARRIER_ACCESS_COPY_SOURCE,
                true,
            ),
            (
                BARRIER_SYNC_COPY,
                BARRIER_SYNC_COPY | BARRIER_SYNC_COMPUTE_SHADING,
                BARRIER_ACCESS_COPY_DEST,
                BARRIER_ACCESS_CONSTANT_BUFFER
                    | BARRIER_ACCESS_COPY_SOURCE
                    | BARRIER_ACCESS_SHADER_RESOURCE
                    | BARRIER_ACCESS_UNORDERED_ACCESS,
            )
        );
    }

    #[test]
    fn clear_dsv_overwrite_predicate_handles_rects_planes_and_formats() {
        use crate::resource::TwinSubresources;

        let range = |planes: u8| TwinSubresources::Range {
            first_mip: 0,
            mip_count: 1,
            first_slice: 0,
            slice_count: 1,
            planes,
        };

        // Full clears on depth-only textures overwrite iff D3D12_CLEAR_FLAG_DEPTH (1) is set.
        assert!(clear_dsv_overwrite(0, true, 1, false, range(1)));
        assert!(clear_dsv_overwrite(0, false, 1, false, range(1)));
        assert!(clear_dsv_overwrite(2, true, 1, false, range(1)));
        assert!(clear_dsv_overwrite(0, true, 3, false, range(3)));
        assert!(clear_dsv_overwrite(0, true, 0x101, false, range(1)));
        assert!(!clear_dsv_overwrite(0, true, 2, false, range(2)));
        assert!(!clear_dsv_overwrite(0, true, 0, false, range(0)));

        // Full clears on depth+stencil textures overwrite the cleared plane(s) only:
        // DEPTH (1) -> plane 0, STENCIL (2) -> plane 1, DEPTH|STENCIL (3) -> both.
        assert!(clear_dsv_overwrite(0, true, 1, true, range(1)));
        assert!(clear_dsv_overwrite(0, true, 2, true, range(2)));
        assert!(clear_dsv_overwrite(0, true, 3, true, range(3)));
        assert!(!clear_dsv_overwrite(0, true, 0, true, range(0)));
        // Mismatched `dsv_sub.planes` must not claim overwrite on an un-cleared plane.
        assert!(!clear_dsv_overwrite(0, true, 1, true, range(3)));
        assert!(!clear_dsv_overwrite(0, true, 2, true, range(3)));

        // Partial rect clears (`num_rects > 0 && !rects.is_null()`) NEVER overwrite.
        assert!(!clear_dsv_overwrite(1, false, 1, false, range(1)));
        assert!(!clear_dsv_overwrite(1, false, 3, true, range(3)));
        assert!(!clear_dsv_overwrite(4, false, 2, true, range(2)));

        // Non-`Range` subresource selections stay conservative (`overwrite = false`).
        assert!(!clear_dsv_overwrite(0, true, 1, false, TwinSubresources::All));
        assert!(!clear_dsv_overwrite(0, true, 3, true, TwinSubresources::All));
        assert!(!clear_dsv_overwrite(0, true, 1, false, TwinSubresources::Index(0)));
    }
}
