//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::Context;
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_OBJECT_0, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough (4096 for 8-worker thin safety).
const RTV_RING: u32 = 4096;

/// Number of pre-recorded immutable joint-barrier command lists for coalescing
/// joined submission parts into one `ExecuteCommandLists` call.
const JOINT_POOL_LEN: usize = 32;

/// Size of the shared persistent zeroed upload buffer for texture zeroing.
const ZERO_UPLOAD_BYTES: u64 = 16 << 20;

/// Small read-back buffers (<= 64 KiB, e.g. per-frame exposure metering) are
/// pooled on [`Host`] and recycled after fence completion.
const READBACK_POOL_BYTES: u64 = 64 << 10;
const READBACK_POOL_MAX: usize = 64;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// Optional dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue and fence
    /// created when `VICTORY_ASYNC_QUEUE=1` / `real` (`two_queues::real()`).
    compute_queue: Option<ID3D12CommandQueue>,
    compute_fence: Option<ID3D12Fence>,
    /// Auxiliary fence for internal cross-queue synchronization (compute twin
    /// handoffs and defensive queue-type bridges) that must not advance the
    /// primary `[Direct, Compute]` fence counters tracked by `two_queues::Plan`.
    aux_fence: Option<ID3D12Fence>,
    aux_sent: std::sync::atomic::AtomicU64,
    /// Recycled Direct-queue handoff preludes tagged with `(use_aux_fence, signal_value)`
    /// so allocators are only reset after the GPU finishes executing them.
    handoff_preludes: Mutex<std::collections::VecDeque<(Prelude, bool, u64)>>,
    /// The last value signalled on `[fence (Direct), compute_fence (Compute)]`,
    /// behind the submission lock.
    submitted: Mutex<[u64; 2]>,
    event: HANDLE,
    /// Kept alive for cached [`Self::rtv_base`].
    #[allow(dead_code)]
    rtvs: ID3D12DescriptorHeap,
    rtv_base: usize,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`; kept alive for [`Self::dsv_base`].
    #[allow(dead_code)]
    dsvs: ID3D12DescriptorHeap,
    dsv_base: usize,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// Shared persistent 16 MiB zeroed upload buffer (`Host::zero_upload`).
    zero_upload: OnceLock<Option<ID3D12Resource>>,
    /// Recycled 64 KiB read-back buffers returned after GPU fence completion.
    readback_pool: Mutex<Vec<ID3D12Resource>>,
    /// Pre-recorded immutable Direct joint-barrier command lists (1 shared allocator,
    /// never reset after creation) inserted between overlapping joined parts.
    joint_barriers: OnceLock<Option<(ID3D12CommandAllocator, Vec<ID3D12CommandList>)>>,
    /// Pre-recorded immutable Compute joint-barrier command lists for async compute
    /// submissions (`VICTORY_ASYNC_QUEUE=1`).
    compute_joint_barriers: OnceLock<Option<(ID3D12CommandAllocator, Vec<ID3D12CommandList>)>>,
    /// Whether D3D12 Enhanced Barriers (`OPTIONS12::EnhancedBarriersSupported`)
    /// are supported and enabled (`VICTORY_TARGETED_BARRIERS != "0"`).
    enhanced_barriers: bool,
}

/// Monotonic frame sequence counter incremented on every present (starts at `1`
/// so `0` is never a valid GPU-side stamp for `ambient` deduplication).
static PRESENT_SEQ: AtomicU32 = AtomicU32::new(1);

/// Current monotonic present sequence number (never `0`).
#[inline]
pub(crate) fn present_seq() -> u32 {
    PRESENT_SEQ.load(Ordering::Relaxed)
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang). Only [`bury`] locks it: what is retired is put
/// into [`RETIRING`] and taken over from there.
static RETIRED: Mutex<std::collections::VecDeque<(u64, Retired)>> = Mutex::new(std::collections::VecDeque::new());

/// What [`retire`] and its kin were given and [`bury`] has not taken over
/// into [`RETIRED`] yet, in lanes by the thread that gave it ([`retire_lane`]).
/// Each thread puts into its own lane (threads share lanes only past
/// [`retire_lanes`]), so threads letting go of objects at the same time wait
/// neither for each other nor for [`bury`]: with one lock for all (and
/// descriptor slots' old resources alone retired 20,000 times a frame), the
/// threads that translate lists (`crate::list::thin`) queued on it, behind
/// each other and behind [`bury`], and were woken up to 0.4 ms late (thread
/// timeline of 2026-11-30). What is retired waits for the same submissions
/// as before, and is dropped no earlier.
static RETIRING: [RetireLane; RETIRE_LANES] = [const { RetireLane(Mutex::new(Vec::new())) }; RETIRE_LANES];
const RETIRE_LANES: usize = 16;
/// A lane of [`RETIRING`], on a cache line of its own.
#[repr(align(64))]
struct RetireLane(Mutex<Vec<(u64, Retired)>>);

/// How many of [`RETIRING`]'s lanes threads are spread over
/// (`VICTORY_RETIRE_LANES=<n>`, 1 to 16, default 16; `1`: all threads put
/// into one, one lock for all as before). Read once.
fn retire_lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| {
        std::env::var("VICTORY_RETIRE_LANES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(RETIRE_LANES)
            .clamp(1, RETIRE_LANES)
    })
}

/// The calling thread's lane of [`RETIRING`], locked.
fn retire_lane() -> std::sync::MutexGuard<'static, Vec<(u64, Retired)>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static LANE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    let lane = LANE
        .try_with(|lane| {
            if lane.get() == usize::MAX {
                lane.set(NEXT.fetch_add(1, Ordering::Relaxed) % retire_lanes());
            }
            lane.get()
        })
        .unwrap_or(0);
    RETIRING[lane].0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Takes over what [`RETIRING`]'s lanes hold into `retired` (locked by the
/// caller), by the submission count each waits for (in the order given for
/// equal counts of a lane): as near to that order as [`RETIRED`] was.
fn take_retiring(retired: &mut std::collections::VecDeque<(u64, Retired)>) {
    take_retiring_from(&RETIRING, retired);
}

/// [`take_retiring`] from `lanes`.
fn take_retiring_from(lanes: &[RetireLane], retired: &mut std::collections::VecDeque<(u64, Retired)>) {
    let mut taken: Vec<(u64, Retired)> = Vec::with_capacity(256);
    for lane in lanes {
        let mut held = lane.0.lock().unwrap_or_else(|e| e.into_inner());
        if !held.is_empty() {
            // (The lane keeps its room for what comes next.)
            taken.append(&mut held);
        }
    }
    if taken.is_empty() {
        return;
    }
    taken.sort_by_key(|(at, _)| *at);
    retired.extend(taken);
}
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    vram_keep_below(budget, used, budget / 100 * 90)
}

/// [`vram_keep`] around the texture queue's line `line` (`crate::resource::room_line`)
/// instead of 90 % of the budget: none go while `used` is 2 % of the budget
/// under it or more, those idle 5 s go down to 5 % under it while it is
/// under 5 % over it, those idle 1.5 s above that. (At a line of 90 %: 88,
/// 85 and 95 %, as [`vram_keep`] was.)
pub(crate) fn vram_keep_below(budget: u64, used: u64, line: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let step = budget / 100;
    let aim = line.saturating_sub(5 * step);
    if used < line.saturating_sub(2 * step) {
        (KEPT_MS, u64::MAX)
    } else if used < line + 5 * step {
        (IDLE_MS, used.saturating_sub(aim))
    } else {
        (SHORT_MS, used.saturating_sub(aim))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        if a.fence.GetCompletedValue() < a.value {
            a.fence.SetEventOnCompletion(a.value, a.event)?;
            WaitForSingleObject(a.event, INFINITE);
        }
    }
    let us = started.elapsed().as_micros() as u64;
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    Ok(())
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(effective, keep_freed() && !crate::residency::limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    if crate::residency::pressured() {
        trim_spare_chunks();
    }
    crate::pool::room(host().and_then(|h| h.video_memory()));
    crate::pipeline::trim_library();
    crate::descriptor::sweep_root_view_caches();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    let retired = (started, Retired::Any(Box::new(object)));
    retire_lane().push(retired);
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retire_lane().push((started, Retired::Resource(object)));
}

/// Batched [`retire_resource`]: deduplicates repeated references to the same
/// COM resource before acquiring the thread's [`RETIRING`] lane once.
pub(crate) fn retire_resources(mut objects: Vec<ID3D12Resource>) {
    if objects.is_empty() {
        return;
    }
    if objects.len() > 1 {
        objects.sort_unstable_by_key(|r| r.as_raw() as usize);
        objects.dedup_by_key(|r| r.as_raw() as usize);
    }
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    let count = objects.len() as u64;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(count, Ordering::Relaxed);
        drop(objects);
        return;
    }
    RETIREMENTS[1].fetch_add(count, Ordering::Relaxed);
    retire_lane().extend(objects.into_iter().map(|object| (started, Retired::Resource(object))));
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 16 } else { 64 };
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
fn bury(finished: u64) {
    let finished = finished.saturating_sub(bury_lag());
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        take_retiring(&mut retired);
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n == 0 {
            return;
        }
        retired.drain(..n).collect()
    };
    drop(done);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Latest fence values signalled on `[Direct, Compute]` host queues, shared
/// with [`awake::attach_fences`] so the watchdog reads real GPU progress
/// directly off the host fences without extra `Signal` calls.
static CARD_TARGET: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// What [`CARD_CLOCK_US`] is measured with. Reuses the host's primary
/// `[Direct, Compute]` fences directly so [`Host::card_sent`] never emits a
/// duplicate `ID3D12CommandQueue::Signal`.
struct CardClock {
    direct_fence: ID3D12Fence,
    compute_fence: Option<ID3D12Fence>,
    /// Highest fence values signalled on `[Direct, Compute]` so far; and,
    /// while the card has reached both of them, since when and what
    /// [`worked`] said then.
    state: Mutex<([u64; 2], Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: D3D12 fences (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest direct/compute fence values sent
/// and notes when the card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    crate::cores::keep_on_slow_cores("victory-card-clock");
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = [0u64; 2];
    loop {
        let targets = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the host's direct/compute fences and this thread's event.
        unsafe {
            if targets[0] > seen[0] {
                let cur = clock.direct_fence.GetCompletedValue();
                if cur != u64::MAX
                    && cur < targets[0]
                    && clock.direct_fence.SetEventOnCompletion(targets[0], event).is_ok()
                {
                    WaitForSingleObject(event, INFINITE);
                }
            }
            if targets[1] > seen[1]
                && let Some(cf) = clock.compute_fence.as_ref()
            {
                let cur = cf.GetCompletedValue();
                if cur != u64::MAX
                    && cur < targets[1]
                    && cf.SetEventOnCompletion(targets[1], event).is_ok()
                {
                    WaitForSingleObject(event, INFINITE);
                }
            }
        }
        seen = targets;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == targets && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
#[cfg(feature = "diagnostics")]
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
/// The most of the card's memory taken as this process's budget, in bytes, whatever the system
/// gives (`VICTORY_VRAM_BUDGET_MB=<n>`, 2048 at least; not given: the system's budget). The
/// texture queue's line, the card copies of title buffers and what is kept for render targets
/// are all sized from the budget, so a smaller one leaves the rest of the card to other
/// programs, and keeps a card with little memory from being filled to the point where the
/// system moves its memory into the PC's.
fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
        let mb = mb.max(2048);
        tracing::info!(mb, "the card's memory: no more than this is taken as the budget (VICTORY_VRAM_BUDGET_MB)");
        Some(mb << 20)
    })
}

/// The host if it has been made (never makes it).
pub(crate) fn host_made() -> Option<&'static Host> {
    HOST.get().and_then(|h| h.as_ref())
}

pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %format_args!("{e:#}"), "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> anyhow::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter().context("selecting the WARP adapter")?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                .context("D3D12CreateDevice(WARP, FL 12_0, ID3D12Device)")?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            // The card the monitor is on, else the one with the most memory (or the one
            // VICTORY_ADAPTER names), not Windows' first adapter, which is
            // often an integrated GPU.
            if let Some((adapter, name, own)) = victory_shader::emit::host::hardware_adapter()
                && D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .inspect_err(|e| tracing::warn!(adapter = %name, error = %e, "D3D12CreateDevice(selected adapter, FL 12_0, ID3D12Device) failed"))
                    .is_ok()
            {
                tracing::info!(adapter = %name, own_memory_mb = own >> 20, "host device on the card the monitor is on, else the one with the most memory of its own (VICTORY_ADAPTER names another)");
            }
            if device.is_none() {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .context("D3D12CreateDevice(default adapter, FL 12_0, ID3D12Device)")?;
            }
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device
            .ok_or_else(windows::core::Error::empty)
            .context("D3D12CreateDevice returned an empty device")?;
        require_direct_heaps(&device);
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // Before anything else has a static sampler (`pipeline::samplers`): the
        // first thing made with the device, in the run as in the tools. Made
        // after Streamline had the device (DLSS loaded, in the run only), the
        // run drew a white-painted material black with the pipelines `victory
        // warm` had compiled (launcher run rel4, 2026-11-27).
        crate::pipeline::samplers::prime(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            if let Ok(desc) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
            {
                victory_shader::emit::set_host_vendor(desc.VendorId);
            }
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        // Every translated shader is SM 6.6: below it each pipeline is refused (E_INVALIDARG),
        // and the title falls over within seconds (Windows 10's own D3D12, 2026-11-27).
        match crate::streamline::device_shader_model(&device) {
            Some(sm) if sm >= crate::streamline::SHADER_MODEL_NEEDED => {
                let runtime = crate::streamline::d3d12_core_path().map(|p| p.display().to_string());
                tracing::info!(model = %format!("{}.{}", sm.0, sm.1), ?runtime, "host shader model");
            }
            sm => tracing::error!(
                model = %sm.map_or("unknown".to_owned(), |sm| format!("{}.{}", sm.0, sm.1)),
                "host shader model below 6.6: no translated shader can run here. On Windows 10, \
                 `victory play` fetches Microsoft's newer Direct3D 12 runtime (D3D12\\D3D12Core.dll \
                 beside victory.exe); otherwise update the graphics driver"
            ),
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Streamline is given the device (DLSS, `VICTORY_DLSS`); for frame
        // generation (`VICTORY_FRAMEGEN`) the direct queue is made through
        // its device proxy.
        let queue: ID3D12CommandQueue = match crate::streamline::device_made(&device) {
            Some(queue) => queue,
            None => device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .context("CreateCommandQueue(DIRECT)")?,
        };
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .context("CreateFence")?;
        let (compute_queue, compute_fence, aux_fence) = if two_queues::real() {
            let made: windows::core::Result<(ID3D12CommandQueue, ID3D12Fence, ID3D12Fence)> = (|| {
                let cq: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                })?;
                let cf: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let af: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                Ok((cq, cf, af))
            })();
            match made {
                Ok((cq, cf, af)) => {
                    tracing::info!("host D3D12 async compute queue ready (VICTORY_ASYNC_QUEUE=1)");
                    (Some(cq), Some(cf), Some(af))
                }
                Err(e) => {
                    tracing::warn!(error = %e, "failed to create host async compute queue; falling back to direct queue");
                    (None, None, None)
                }
            }
        } else {
            (None, None, None)
        };
        let event = CreateEventW(None, false, false, None).context("CreateEventW")?;
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(RTV)")?;
        let rtv_base = rtvs.GetCPUDescriptorHandleForHeapStart().ptr;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(DSV)")?;
        let dsv_base = dsvs.GetCPUDescriptorHandleForHeapStart().ptr;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        let enhanced_supported = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o12).cast(),
                size_of_val(&o12) as u32,
            )
            .is_ok()
            && o12.EnhancedBarriersSupported.as_bool();
        let enhanced_barriers = enhanced_supported && targeted_barriers_env();
        tracing::info!(
            supported = enhanced_supported,
            enabled = enhanced_barriers,
            "host enhanced barriers (VICTORY_TARGETED_BARRIERS=0: legacy)"
        );
        tracing::info!("host D3D12 device ready");
        awake::attach_fences(
            fence.clone(),
            &CARD_TARGET[0],
            compute_fence.clone().map(|f| (f, &CARD_TARGET[1])),
        );
        crate::upload::reserve_early();
        Ok(Host {
            device,
            queue,
            fence,
            compute_queue,
            compute_fence,
            aux_fence,
            aux_sent: std::sync::atomic::AtomicU64::new(0),
            handoff_preludes: Mutex::new(std::collections::VecDeque::new()),
            submitted: Mutex::new([0, 0]),
            event,
            rtvs,
            rtv_base,
            rtv_size,
            dsvs,
            dsv_base,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            zero_upload: OnceLock::new(),
            readback_pool: Mutex::new(Vec::new()),
            joint_barriers: OnceLock::new(),
            compute_joint_barriers: OnceLock::new(),
            enhanced_barriers,
        })
    }
}

impl Host {
    /// Whether targeted/scoped D3D12 Enhanced Barriers are supported and enabled.
    #[inline]
    pub(crate) fn enhanced_barriers_on(&self) -> bool {
        self.enhanced_barriers
    }

    /// Whether a real host `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue and fence are active.
    #[inline]
    pub(crate) fn has_compute(&self) -> bool {
        self.compute_queue.is_some() && self.compute_fence.is_some()
    }

    /// Host command queue for `engine` (falls back to Direct if compute queue is absent).
    #[inline]
    fn queue_of(&self, engine: two_queues::Engine) -> &ID3D12CommandQueue {
        match engine {
            two_queues::Engine::Compute => self.compute_queue.as_ref().unwrap_or(&self.queue),
            two_queues::Engine::Direct => &self.queue,
        }
    }

    /// Host fence for `engine` (falls back to Direct if compute fence is absent).
    #[inline]
    fn fence_of(&self, engine: two_queues::Engine) -> &ID3D12Fence {
        match engine {
            two_queues::Engine::Compute => self.compute_fence.as_ref().unwrap_or(&self.fence),
            two_queues::Engine::Direct => &self.fence,
        }
    }

    /// Takes an idle Direct-queue handoff prelude whose prior GPU execution has
    /// completed, or allocates a new Direct prelude.
    fn take_handoff_prelude(&self) -> Option<Prelude> {
        let mut pool = self.handoff_preludes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, use_aux, val)) = pool.front() {
            let fence = if use_aux {
                self.aux_fence.as_ref().unwrap_or(&self.fence)
            } else {
                &self.fence
            };
            // SAFETY: plain fence query.
            let completed = unsafe { fence.GetCompletedValue() };
            if fence_reached(completed, val)
                && let Some((prelude, _, _)) = pool.pop_front()
            {
                return Some(prelude);
            }
        }
        drop(pool);
        self.make_prelude_cached(false)
    }

    /// Returns a Direct-queue handoff prelude to the recycle ring after its
    /// signalling fence value `val` has been queued.
    fn return_handoff_prelude(&self, prelude: Prelude, use_aux: bool, val: u64) {
        let mut pool = self.handoff_preludes.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 32 {
            pool.push_back((prelude, use_aux, val));
        } else {
            drop(pool);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    /// What the lanes of retired objects hold is taken over whole, ordered
    /// by the submission count each waits for (a lane's own order kept for
    /// equal counts), behind what was taken before; the lanes keep their
    /// room; nothing is dropped by the taking.
    #[test]
    fn retired_lanes_are_taken_over_in_submission_order() {
        use super::{RetireLane, Retired, take_retiring_from};
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use std::sync::{Arc, Mutex};
        struct Mark(u32, Arc<AtomicUsize>);
        impl Drop for Mark {
            fn drop(&mut self) {
                self.1.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let mark = |at: u64, n: u32| (at, Retired::Any(Box::new(Mark(n, dropped.clone()))));
        let lanes = [const { RetireLane(Mutex::new(Vec::new())) }; 3];
        lanes[0].0.lock().unwrap().extend([mark(5, 0), mark(7, 1), mark(7, 2)]);
        lanes[2].0.lock().unwrap().extend([mark(4, 3), mark(7, 4), mark(9, 5)]);
        let mut retired = std::collections::VecDeque::from([mark(3, 6)]);
        take_retiring_from(&lanes, &mut retired);
        let order: Vec<(u64, u32)> = retired
            .iter()
            .map(|(at, r)| match r {
                Retired::Any(any) => (*at, any.downcast_ref::<Mark>().map_or(u32::MAX, |m| m.0)),
                Retired::Resource(_) => (*at, u32::MAX),
            })
            .collect();
        assert_eq!(order, [(3, 6), (4, 3), (5, 0), (7, 1), (7, 2), (7, 4), (9, 5)]);
        assert_eq!(dropped.load(Relaxed), 0);
        for lane in &lanes {
            assert!(lane.0.lock().unwrap().is_empty());
        }
        assert!(lanes[0].0.lock().unwrap().capacity() >= 3);
        // Empty lanes: nothing changes.
        take_retiring_from(&lanes, &mut retired);
        assert_eq!(retired.len(), 7);
        drop(retired);
        assert_eq!(dropped.load(Relaxed), 7);
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    /// placeholders to the host: their bytes are read from their pages,
    /// beside memory read as before and memory that is not there (zeros),
    /// and they count as committed.
    #[test]
    fn views_in_the_books_alone_are_read_from_their_pages() {
        use crate::watch::test_books::{IN_BOOKS, books};
        use windows_sys::Win32::System::Memory::*;
        const K: usize = 64 << 10;
        books();
        let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
        // SAFETY: a reservation of ours, of which the first block is
        // committed and written; the second and the fourth are views in the
        // books, the third is not there.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(0x11, K);
            let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
            IN_BOOKS.lock().unwrap().extend(views);
            let expected = |from: usize| match from / K {
                0 => 0x11,
                1 => 0x22,
                3 => 0x33,
                _ => 0,
            };
            // All there, from inside a page into the view in the books.
            let mut out = vec![0xeeu8; 2 * K - 0x300];
            assert!(super::read_into(at.add(0x300), &mut out));
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
            // Over the block that is not there: no whole read; the copy has
            // zeros there and the bytes around it, the views' from the pages.
            let mut out = vec![0xeeu8; 4 * K];
            assert!(!super::read_into(at, &mut out));
            let mut out = vec![0xeeu8; 4 * K - 54];
            super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
            for (i, &b) in out.iter().enumerate() {
                assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
            }
            let mut out = vec![0xeeu8; 4 * K];
            assert_eq!(super::read_there(at, &mut out), 3 * K);
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
            // Committed, as far as the title goes; the hole is not.
            assert!(crate::texture::committed(at, 2 * K));
            assert!(crate::texture::committed(at.add(K + 5), K - 5));
            assert!(!crate::texture::committed(at, 3 * K));
            assert!(crate::texture::committed(at.add(3 * K), K));
            IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// Whether per-list transition & UAV barrier batching is enabled
/// (`VICTORY_BARRIER_BATCH=0` to disable; enabled by default).
pub(crate) fn barrier_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BARRIER_BATCH").is_none_or(|v| v != "0"))
}

/// Whether targeted/scoped D3D12 Enhanced Barriers are enabled when supported
/// by the host adapter (`VICTORY_TARGETED_BARRIERS=0` to disable; default ON).
fn targeted_barriers_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGETED_BARRIERS").is_none_or(|v| v != "0"))
}

const UAV_SYNC_VERTEX: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
const UAV_SYNC_PIXEL: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
const UAV_SYNC_COMPUTE: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
const UAV_SYNC_RAYTRACING: u32 = D3D12_BARRIER_SYNC_RAYTRACING.0 as u32;
const UAV_SYNC_ALL_STAGES: u32 =
    UAV_SYNC_VERTEX | UAV_SYNC_PIXEL | UAV_SYNC_COMPUTE | UAV_SYNC_RAYTRACING;

/// 4-bit compact producer-stage mask (`VS=1, PS=2, CS=4, RT=8`) used inside the
/// 4×10 per-consumer [`HostList::uav_dirty_matrix`] bitfield.
const UAV_PROD_VS: u32 = 1 << 0;
const UAV_PROD_PS: u32 = 1 << 1;
const UAV_PROD_CS: u32 = 1 << 2;
const UAV_PROD_RT: u32 = 1 << 3;
const UAV_PROD_ALL: u32 = UAV_PROD_VS | UAV_PROD_PS | UAV_PROD_CS | UAV_PROD_RT;

/// Consumer-lane multiplier broadcasting a 4-bit producer mask across all 10
/// consumer lanes of [`HostList::uav_dirty_matrix`]:
/// - lanes 0..=3 (shifts  0,  4,  8, 12): `{VS, PS, CS, RT}` `SHADER_RESOURCE`
/// - lanes 4..=7 (shifts 16, 20, 24, 28): `{VS, PS, CS, RT}` `UNORDERED_ACCESS`
/// - lane  8     (shift  32): `LIST_SYNC_AFTER_STAGES` non-SRV/UAV consumers
///   (`CBV | VB | IB | INDIRECT | COPY | RT_AS`)
/// - lane  9     (shift  36): `OTHER` (`RT | DSV | RESOLVE | SHADING_RATE | COMMON | SYNC_ALL`)
const UAV_LANES_BROADCAST_ALL: u64 = 0x11_1111_1111;
/// Mask covering lanes 0..=8 (all 8 shader SRV/UAV lanes plus `SYNC_CONSUMERS`).
const UAV_LANES_SYNC_MASK: u64 = 0x0F_FFFF_FFFF;
/// Mask covering compute-reachable sync lanes (2, 3, 6, 7, 8: `{CS, RT}` SRV/UAV
/// plus `SYNC_CONSUMERS`) so compute lists suppress redundant `list::sync` barriers
/// without waiting on unreachable `VS`/`PS` lanes.
const UAV_LANES_SYNC_COMPUTE_MASK: u64 =
    (0xF << 8) | (0xF << 12) | (0xF << 24) | (0xF << 28) | (0xF << 32);
/// Initial/reset state of [`HostList::uav_dirty_matrix`]: all 4 producers dirty
/// for all 10 consumer buckets (conservative cross-list hazard safety).
const UAV_MATRIX_ALL_DIRTY: u64 = (UAV_PROD_ALL as u64) * UAV_LANES_BROADCAST_ALL;
/// Initial/reset state of [`HostList::uav_dirty_matrix`] on `COMPUTE` lists:
/// only `CS | RT` producers can execute on a compute queue.
const UAV_MATRIX_COMPUTE_DIRTY: u64 = ((UAV_PROD_CS | UAV_PROD_RT) as u64) * UAV_LANES_BROADCAST_ALL;

/// Legal D3D12 Enhanced Barrier `SyncAfter` / `AccessAfter` pair used by
/// stage-scoped `list::sync` barriers: covers every shader stage, vertex/index
/// input, `ExecuteIndirect`, `Copy`, and RT acceleration-structure builder
/// without stalling color/depth ROPs (`RENDER_TARGET` / `DEPTH_STENCIL`).
const LIST_SYNC_AFTER_STAGES: u32 = (D3D12_BARRIER_SYNC_ALL_SHADING.0
    | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
    | D3D12_BARRIER_SYNC_INDEX_INPUT.0
    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
    | D3D12_BARRIER_SYNC_COPY.0
    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;
const LIST_SYNC_AFTER_ACCESS: u32 = (D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
    | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
    | D3D12_BARRIER_ACCESS_COPY_DEST.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32;

/// Compute-queue-legal equivalent of [`LIST_SYNC_AFTER_STAGES`] /
/// [`LIST_SYNC_AFTER_ACCESS`] (strips graphics shading, IA vertex/index stages,
/// and vertex/index buffer accesses forbidden on `D3D12_COMMAND_LIST_TYPE_COMPUTE`).
const LIST_SYNC_AFTER_STAGES_COMPUTE: u32 = (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
    | D3D12_BARRIER_SYNC_RAYTRACING.0
    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
    | D3D12_BARRIER_SYNC_COPY.0
    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;
const LIST_SYNC_AFTER_ACCESS_COMPUTE: u32 = (D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
    | D3D12_BARRIER_ACCESS_COPY_DEST.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32;

/// Expands aggregate `D3D12_BARRIER_SYNC_*` flags (`ALL`, `ALL_SHADING`,
/// `NON_PIXEL_SHADING`, `DRAW`, `CLEAR_UNORDERED_ACCESS_VIEW`) into the
/// concrete shader-stage bits they cover (`VERTEX | PIXEL | COMPUTE | RAYTRACING`).
#[inline]
fn expand_uav_sync_bits(sync: u32) -> u32 {
    let mut out = sync & UAV_SYNC_ALL_STAGES;
    if sync
        & (D3D12_BARRIER_SYNC_ALL.0 as u32
            | D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32)
        != 0
    {
        out |= UAV_SYNC_ALL_STAGES;
    }
    if sync & (D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32) != 0 {
        out |= UAV_SYNC_VERTEX | UAV_SYNC_COMPUTE | UAV_SYNC_RAYTRACING;
    }
    if sync & (D3D12_BARRIER_SYNC_DRAW.0 as u32) != 0 {
        out |= UAV_SYNC_VERTEX | UAV_SYNC_PIXEL;
    }
    out
}

/// Packs `expand_uav_sync_bits(sync)` into a 4-bit producer nibble (`VS=1, PS=2, CS=4, RT=8`).
#[inline]
fn uav_producers_4(sync: u32) -> u32 {
    let concrete = expand_uav_sync_bits(sync);
    let mut p4 = 0u32;
    if concrete & UAV_SYNC_VERTEX != 0 {
        p4 |= UAV_PROD_VS;
    }
    if concrete & UAV_SYNC_PIXEL != 0 {
        p4 |= UAV_PROD_PS;
    }
    if concrete & UAV_SYNC_COMPUTE != 0 {
        p4 |= UAV_PROD_CS;
    }
    if concrete & UAV_SYNC_RAYTRACING != 0 {
        p4 |= UAV_PROD_RT;
    }
    p4
}

/// Unpacks a 4-bit producer nibble back into concrete `D3D12_BARRIER_SYNC_*` stage bits.
#[inline]
fn uav_producers_to_sync(p4: u32) -> u32 {
    let mut out = 0u32;
    if p4 & UAV_PROD_VS != 0 {
        out |= UAV_SYNC_VERTEX;
    }
    if p4 & UAV_PROD_PS != 0 {
        out |= UAV_SYNC_PIXEL;
    }
    if p4 & UAV_PROD_CS != 0 {
        out |= UAV_SYNC_COMPUTE;
    }
    if p4 & UAV_PROD_RT != 0 {
        out |= UAV_SYNC_RAYTRACING;
    }
    out
}

/// Folds all 10 4-bit consumer lanes of `matrix` into the 4-bit union of dirty producers.
#[inline]
fn fold_producers_4(matrix: u64) -> u32 {
    let lo = (matrix | (matrix >> 20)) & 0xF_FFFF;
    let folded = lo | (lo >> 4) | (lo >> 8) | (lo >> 12) | (lo >> 16);
    (folded & 0xF) as u32
}

/// Whether the sanitized global barrier `(sb, sa, ab, aa)` has nothing left to
/// wait for in `matrix` ([`HostList::uav_dirty_matrix`]): a pure-UAV one
/// (`ab == UNORDERED_ACCESS`) whose every `(producer, consumer)` pair is clean.
/// Barriers on other accesses (copies) are never left out.
#[inline]
fn global_left_out(matrix: u64, sb: u32, sa: u32, ab: u32, aa: u32) -> bool {
    ab == D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32
        && matrix & (u64::from(uav_producers_4(sb)) * uav_lanes_needed(sa, aa)) == 0
}

/// Conservative consumer-lane selector (bit 0 of each needed 4-bit lane set)
/// for deciding whether a pure-UAV global barrier `(sa, aa)` is already satisfied.
#[inline]
fn uav_lanes_needed(sa: u32, aa: u32) -> u64 {
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const SYNC_NON_SH_ACCESS: u32 = LIST_SYNC_AFTER_ACCESS & !(SRV | UAV);
    const SHADER_ONLY_SYNC: u32 = UAV_SYNC_ALL_STAGES
        | (D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32)
        | (D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32);
    const SYNC_EXTRA_STAGES: u32 = (D3D12_BARRIER_SYNC_INDEX_INPUT.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;
    const OTHER_ACCESS: u32 = (D3D12_BARRIER_ACCESS_RENDER_TARGET.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
        | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
        | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
        | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
        | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0
        | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0) as u32;

    if sa == 0 || aa == ACCESS_NO_ACCESS {
        // Never suppress a cache-flush-only / split barrier with `SYNC_NONE` or `NO_ACCESS`.
        return 1u64 << 36;
    }
    if sa & SYNC_ALL != 0 || aa == 0 {
        return UAV_LANES_BROADCAST_ALL;
    }
    let mut lanes = 0u64;
    if (aa & OTHER_ACCESS) != 0 || (sa & !(SHADER_ONLY_SYNC | SYNC_EXTRA_STAGES)) != 0 {
        lanes |= 1u64 << 36;
        if sa & (D3D12_BARRIER_SYNC_DRAW.0 as u32) != 0 {
            lanes |= 1u64 << 32;
        }
    }
    if (aa & SYNC_NON_SH_ACCESS) != 0 || (sa & SYNC_EXTRA_STAGES) != 0 {
        lanes |= 1u64 << 32;
    }
    let sa_p4 = uav_producers_4(sa);
    if (aa & SRV) != 0 {
        for i in 0..4u32 {
            if (sa_p4 & (1 << i)) != 0 {
                lanes |= 1u64 << (i * 4);
            }
        }
    }
    if (aa & UAV) != 0 {
        for i in 0..4u32 {
            if (sa_p4 & (1 << i)) != 0 {
                lanes |= 1u64 << (16 + i * 4);
            }
        }
    }
    if lanes == 0 {
        // Unknown access/stage bits: conservatively require `OTHER`.
        lanes = 1u64 << 36;
    }
    lanes
}

/// Strict consumer-lane selector (bit 0 of each synchronized 4-bit lane set)
/// for clearing [`HostList::uav_dirty_matrix`] when an Enhanced global barrier
/// covering `AccessBefore: UNORDERED_ACCESS` (or `COMMON`) executes.
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
fn uav_lanes_cleared(sa: u32, aa: u32) -> u64 {
    uav_lanes_cleared_for(sa, aa, false)
}

#[inline]
fn uav_lanes_cleared_for(sa: u32, aa: u32, is_compute: bool) -> u64 {
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;

    if sa == 0 || aa == ACCESS_NO_ACCESS {
        return 0;
    }
    if (sa & SYNC_ALL) != 0 && aa == 0 {
        return UAV_LANES_BROADCAST_ALL;
    }
    let mut lanes = 0u64;
    let sa_p4 = uav_producers_4(sa);
    if aa == 0 || (aa & SRV) != 0 {
        for i in 0..4u32 {
            if (sa_p4 & (1 << i)) != 0 {
                lanes |= 1u64 << (i * 4);
            }
        }
    }
    if aa == 0 || (aa & UAV) != 0 {
        for i in 0..4u32 {
            if (sa_p4 & (1 << i)) != 0 {
                lanes |= 1u64 << (16 + i * 4);
            }
        }
    }
    let (req_stages, req_access) = if is_compute {
        (LIST_SYNC_AFTER_STAGES_COMPUTE, LIST_SYNC_AFTER_ACCESS_COMPUTE)
    } else {
        (LIST_SYNC_AFTER_STAGES, LIST_SYNC_AFTER_ACCESS)
    };
    if ((sa & SYNC_ALL) != 0 || (sa & req_stages) == req_stages)
        && (aa == 0 || (aa & req_access) == req_access)
    {
        lanes |= 1u64 << 32;
    }
    lanes
}

/// Returns `true` iff every bit set in `access` is legal for the union of
/// pipeline stages in `sync` under D3D12 Enhanced Barriers validation rules.
#[inline]
fn sync_supports_access(sync: u32, access: u32) -> bool {
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    if sync == 0 {
        return access == ACCESS_NO_ACCESS;
    }
    if sync & SYNC_ALL != 0 || access == ACCESS_NO_ACCESS {
        return true;
    }
    // `D3D12_BARRIER_ACCESS_COMMON` (0) is only valid with `SYNC_ALL` or `SYNC_NONE`.
    if access == 0 {
        return false;
    }
    const DRAW: u32 = D3D12_BARRIER_SYNC_DRAW.0 as u32;
    const INDEX: u32 = D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32;
    const VS: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
    const PS: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
    const DS: u32 = D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32;
    const RT: u32 = D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32;
    const CS: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const RAY: u32 = D3D12_BARRIER_SYNC_RAYTRACING.0 as u32;
    const COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    const RESOLVE: u32 = D3D12_BARRIER_SYNC_RESOLVE.0 as u32;
    const INDIRECT: u32 = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
    const ALL_SH: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const NON_PS: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
    const CLEAR_UAV: u32 = D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32;
    const BUILD_AS: u32 = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    const COPY_AS: u32 = D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;

    let mut supported = 0u32;
    if sync & (DRAW | VS) != 0 {
        supported |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32
            | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32;
    }
    if sync & (DRAW | INDEX) != 0 {
        supported |= D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32;
    }
    if sync & (DRAW | RT) != 0 {
        supported |= D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
    }
    if sync & (DRAW | DS) != 0 {
        supported |= D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;
    }
    if sync & (DRAW | VS | PS | CS | RAY | ALL_SH | NON_PS) != 0 {
        supported |= D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    }
    if sync & CLEAR_UAV != 0 {
        supported |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    }
    if sync & (DRAW | INDIRECT) != 0 {
        supported |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    }
    if sync & COPY != 0 {
        supported |= D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32
            | D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
    }
    if sync & RESOLVE != 0 {
        supported |= D3D12_BARRIER_ACCESS_RESOLVE_DEST.0 as u32
            | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32;
    }
    if sync & (CS | RAY | ALL_SH | NON_PS | BUILD_AS | COPY_AS) != 0 {
        supported |= D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32;
    }
    if sync & (BUILD_AS | COPY_AS) != 0 {
        supported |= D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;
    }
    if sync & (DRAW | PS) != 0 {
        supported |= D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0 as u32;
    }
    (access & !supported) == 0
}

/// Sanitizes console/caller `(SyncBefore, SyncAfter, AccessBefore, AccessAfter)`
/// into a 100% legal PC D3D12 Enhanced Barrier tuple, widening incompatible
/// sync scopes to `D3D12_BARRIER_SYNC_ALL` rather than risking device removal
/// or debug-layer errors.
#[cfg_attr(not(test), allow(dead_code))]
fn sanitize_enhanced_pair(
    sb: u32,
    sa: u32,
    ab: u32,
    aa: u32,
    is_buffer: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_ACCESS,
) {
    sanitize_enhanced_pair_for(sb, sa, ab, aa, is_buffer, false)
}

/// Queue-type-aware Enhanced Barrier sanitizer: when `is_compute` is `true`,
/// maps graphics shading sync scopes (`DRAW`, `VERTEX_SHADING`, `PIXEL_SHADING`,
/// `ALL_SHADING`, `NON_PIXEL_SHADING`) to `COMPUTE_SHADING` and strips
/// graphics-only sync/access bits (`INDEX_INPUT`, `DEPTH_STENCIL`,
/// `RENDER_TARGET`, `RESOLVE`, `VERTEX_BUFFER`, `INDEX_BUFFER`, `STREAM_OUTPUT`,
/// `SHADING_RATE_SOURCE`, etc.) forbidden on `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
fn sanitize_enhanced_pair_for(
    mut sb: u32,
    mut sa: u32,
    mut ab: u32,
    mut aa: u32,
    is_buffer: bool,
    is_compute: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_ACCESS,
) {
    // All valid direct-queue D3D12_BARRIER_SYNC bits (0..=15 and 23..=24).
    const VALID_SYNC: u32 = 0x0180_FFFF;
    // Buffer-valid D3D12_BARRIER_ACCESS bits (excludes RT, DSV, RESOLVE, SHADING_RATE).
    const VALID_ACCESS_BUF: u32 = 0x0000_CF97;
    // Global-valid D3D12_BARRIER_ACCESS bits (0..=16).
    const VALID_ACCESS_GLOBAL: u32 = 0x0001_FFFF;
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const GRAPHICS_SHADING_SYNC: u32 = (D3D12_BARRIER_SYNC_DRAW.0
        | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
        | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
        | D3D12_BARRIER_SYNC_ALL_SHADING.0
        | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32;
    const COMPUTE_VALID_SYNC: u32 = (D3D12_BARRIER_SYNC_ALL.0
        | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
        | D3D12_BARRIER_SYNC_RAYTRACING.0
        | D3D12_BARRIER_SYNC_COPY.0
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
        | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;
    const COMPUTE_VALID_ACCESS: u32 = (D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32;

    let valid_acc = if is_compute {
        (if is_buffer { VALID_ACCESS_BUF } else { VALID_ACCESS_GLOBAL }) & COMPUTE_VALID_ACCESS
    } else if is_buffer {
        VALID_ACCESS_BUF
    } else {
        VALID_ACCESS_GLOBAL
    };
    let sanitize_sync = |mut s: u32| -> u32 {
        if s == 0 {
            return 0;
        }
        if s & !VALID_SYNC != 0 || s & SYNC_ALL != 0 {
            return SYNC_ALL;
        }
        if is_compute {
            if s & GRAPHICS_SHADING_SYNC != 0 {
                s |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
            }
            s &= COMPUTE_VALID_SYNC;
            if s == 0 {
                return SYNC_ALL;
            }
        }
        s
    };
    sb = sanitize_sync(sb);
    sa = sanitize_sync(sa);
    if ab & ACCESS_NO_ACCESS != 0 {
        ab = ACCESS_NO_ACCESS;
    } else if ab != 0 {
        ab &= valid_acc;
    }
    if aa & ACCESS_NO_ACCESS != 0 {
        aa = ACCESS_NO_ACCESS;
    } else if aa != 0 {
        aa &= valid_acc;
    }
    if sb == 0 {
        ab = ACCESS_NO_ACCESS;
    } else if !sync_supports_access(sb, ab) {
        sb = SYNC_ALL;
    }
    if sa == 0 {
        aa = ACCESS_NO_ACCESS;
    } else if !sync_supports_access(sa, aa) {
        sa = SYNC_ALL;
    }
    (
        D3D12_BARRIER_SYNC(sb as i32),
        D3D12_BARRIER_SYNC(sa as i32),
        D3D12_BARRIER_ACCESS(ab as i32),
        D3D12_BARRIER_ACCESS(aa as i32),
    )
}

/// Deferred barriers accumulated on a [`HostList`] until the next GPU command.
#[derive(Default)]
struct PendingBarriers {
    transitions: Vec<D3D12_RESOURCE_BARRIER>,
    /// Owned COM references keeping borrowed pointers inside `transitions`,
    /// `enhanced_buffers`, and `enhanced_textures` live through the batched barrier calls.
    kept: Vec<ID3D12Resource>,
    uav_global: bool,
    uav_resources: Vec<ID3D12Resource>,
    enhanced_globals: Vec<D3D12_GLOBAL_BARRIER>,
    enhanced_buffers: Vec<D3D12_BUFFER_BARRIER>,
    enhanced_textures: Vec<D3D12_TEXTURE_BARRIER>,
}

// SAFETY: D3D12 resources and barrier descriptors are free-threaded; accessed under Mutex.
unsafe impl Send for PendingBarriers {}

/// Cap on per-list exact GPU buffer write entries before falling back to
/// conservative `all_dirty_seq` invalidation.
const SHADOW_WRITE_LOG_CAP: usize = 256;

/// Bounded per-list log of GPU buffer writes `(seq, title_start, title_end)`
/// since list reset, keyed by title virtual address so writes through an
/// enclosing outer heap (e.g. a 174 MiB skinning/constants heap) properly
/// invalidate indirect clamp batches reading a placed sub-buffer at the same
/// title address.
#[derive(Default)]
struct ShadowWriteLog {
    /// `(write_seq, title_start, title_end, synced_seq)` for each recorded GPU
    /// buffer write since list reset. A write is visible to downstream indirect
    /// argument readers only once `synced_seq.max(global_synced_seq) >= write_seq`
    /// (synchronized by a matching barrier or immediate copy overwrite).
    ranges: Vec<(u64, u64, u64, u64)>,
    /// Sequence number of the last conservative "unknown/all buffers written" event
    /// (`stores_by_address`, `picked`, or `ranges` cap overflow).
    all_dirty_seq: u64,
    /// Sequence number of the last full GPU barrier synchronizing all prior
    /// buffer writes (`mark_shadow_sync` or full-range `note_shadow_barrier`).
    global_synced_seq: u64,
}

impl ShadowWriteLog {
    fn note_write(&mut self, seq: u64, title_start: u64, len: u64) {
        let title_end = title_start.saturating_add(len);
        // Only coalesce into the previous entry if it has not been synchronized
        // yet so an unsynced follow-up write never hides an already-synced one.
        if let Some(last) = self.ranges.last_mut()
            && last.1 == title_start
            && last.2 == title_end
            && last.3 < last.0
        {
            last.0 = seq;
            return;
        }
        if self.ranges.len() < SHADOW_WRITE_LOG_CAP {
            self.ranges.push((seq, title_start, title_end, 0));
        } else {
            self.all_dirty_seq = seq;
        }
    }

    /// Marks the most recent write (`cur_seq`) as immediately visible without an
    /// explicit barrier (e.g. a CPU/copy overwrite via `place_copy`).
    fn mark_last_immediate(&mut self, cur_seq: u64) {
        if cur_seq == 0 {
            return;
        }
        if let Some(last) = self.ranges.last_mut()
            && last.0 == cur_seq
        {
            last.3 = cur_seq;
        } else if self.all_dirty_seq == cur_seq {
            self.global_synced_seq = self.global_synced_seq.max(cur_seq);
        }
    }

    fn note_unknown(&mut self, seq: u64) {
        self.all_dirty_seq = seq;
    }

    fn note_barrier(&mut self, cur_seq: u64, title_from: u64, title_to: u64) {
        if cur_seq == 0 || title_from >= title_to {
            return;
        }
        if title_from == 0 && title_to == u64::MAX {
            self.global_synced_seq = self.global_synced_seq.max(cur_seq);
            return;
        }
        for entry in &mut self.ranges {
            if entry.1 < title_to && title_from < entry.2 {
                entry.3 = entry.3.max(cur_seq);
            }
        }
        // If an earlier unknown-address write (`stores_by_address` / overflow)
        // has not been globally synced yet, record that this targeted barrier
        // synchronized `[title_from, title_to)` up through `all_dirty_seq`.
        if self.all_dirty_seq > self.global_synced_seq {
            if self.ranges.len() < SHADOW_WRITE_LOG_CAP {
                self.ranges
                    .push((self.all_dirty_seq, title_from, title_to, cur_seq));
            } else {
                self.global_synced_seq = self.global_synced_seq.max(cur_seq);
            }
        }
    }

    fn range_written_since(&self, title_from: u64, title_to: u64, since_seq: u64) -> bool {
        if title_from >= title_to {
            return false;
        }
        if self.all_dirty_seq > since_seq && self.global_synced_seq >= self.all_dirty_seq {
            return true;
        }
        let monotonic = self.all_dirty_seq == 0;
        for &(write_seq, start, end, synced_seq) in self.ranges.iter().rev() {
            if write_seq <= since_seq {
                if monotonic {
                    break;
                }
                continue;
            }
            let synced = synced_seq.max(self.global_synced_seq);
            if synced >= write_seq && start < title_to && title_from < end {
                return true;
            }
        }
        false
    }
}

/// Tracks an active run of placed buffer copies (`host::place`) so consecutive
/// non-overlapping copies share one entry and one exit global barrier.
#[derive(Default)]
struct CopyPhase {
    active: bool,
    dst_ranges: Vec<(usize, u64, u64)>,
    src_ranges: Vec<(usize, u64, u64)>,
}

#[inline]
fn ranges_overlap(ranges: &[(usize, u64, u64)], ptr: usize, start: u64, end: u64) -> bool {
    ptr != 0 && start < end && ranges.iter().any(|&(p, s, e)| p == ptr && start < e && s < end)
}

fn uav_barrier(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed COM pointer consumed immediately by `ResourceBarrier`
                // while `resource` (or `PendingBarriers::uav_resources`) stays live.
                pResource: std::mem::ManuallyDrop::new(match resource {
                    Some(r) => Some(unsafe { std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(r) }),
                    None => None,
                }),
            }),
        },
    }
}

/// Number of independent indirect-clamp scratch buffers rotated round-robin
/// ([`HostList::batch_place`]) so opening batch `n` never transitions a buffer
/// currently read by in-flight `ExecuteIndirect` draws of batch `n - 1`.
/// Each buffer holds [`BATCH_RING_SLICES`] slices (2 × 128 KiB = 256 KiB;
/// 4 × 256 KiB = 1 MiB per 8-batch ring, matching the prior 1 × 1 MiB VRAM).
const BATCH_RING: u32 = 4;
/// Slices per indirect-clamp ring buffer (`BATCH_RING * BATCH_RING_SLICES == 8`).
const BATCH_RING_SLICES: u32 = 2;

/// Whether every clamp batch of a recording has a scratch buffer of its own
/// (`VICTORY_CLAMP_FRESH=0`: [`BATCH_RING_SLICES`] batches share one, as
/// before; on by default).
///
/// A buffer's second slice is written while the buffer is readable as
/// indirect arguments for the batch on its first, so that batch's pass
/// moved it back to unordered access first: a state change of its own
/// before the clamp (half of a list's batches from the fifth on), a wait
/// on the card even where the clamp's wait was left out. A buffer of its
/// own is in the common state when its batch opens and is promoted by the
/// clamp's dispatch, as a first slice is. The bytes are the same (one
/// slice a batch, `crate::indirect::batch::dst_bytes`, its tail slack at
/// the buffer's end as a second slice's is), in twice the buffers; the
/// records clamped, their places in the slice and the budget they charge
/// are untouched.
pub(crate) fn batch_fresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_FRESH").is_none_or(|v| v != "0"))
}

/// Slices per clamp scratch buffer in this process ([`batch_fresh`]).
#[inline]
fn batch_slices() -> u32 {
    if batch_fresh() { 1 } else { BATCH_RING_SLICES }
}

/// Maps 0-based batch index `n` in a recording to `(buffer_index, slice_in_buffer)`.
#[cfg(test)]
#[inline]
fn batch_ring_slot(n: u32) -> (usize, u32) {
    batch_ring_slot_in(n, BATCH_RING_SLICES)
}

/// As [`batch_ring_slot`], with `slices` slices per buffer.
#[inline]
fn batch_ring_slot_in(n: u32, slices: u32) -> (usize, u32) {
    let per_ring = BATCH_RING * slices;
    let group = (n / per_ring) as usize;
    let lane = (n % BATCH_RING) as usize;
    let slice_idx = (n / BATCH_RING) % slices;
    (group * (BATCH_RING as usize) + lane, slice_idx)
}

/// Number of distinct indirect-clamp ring buffers touched by `count` batches.
#[cfg(test)]
#[inline]
fn batch_ring_used(count: u32) -> usize {
    batch_ring_used_in(count, BATCH_RING_SLICES)
}

/// As [`batch_ring_used`], with `slices` slices per buffer.
#[inline]
fn batch_ring_used_in(count: u32, slices: u32) -> usize {
    let per_ring = BATCH_RING * slices;
    let full_groups = count / per_ring;
    let rem = count % per_ring;
    (full_groups * BATCH_RING + rem.min(BATCH_RING)) as usize
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// Its command allocator and when it was made ([`now_ms`]): with
    /// [`allocator_trim`] a reset now and then takes a new one, and the old
    /// one, which keeps the most memory its list ever recorded into it, goes.
    allocator: Mutex<(ID3D12CommandAllocator, u64)>,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Pre-cast base and extended interfaces cached at creation to avoid
    /// per-call COM `QueryInterface`.
    cmd_list: ID3D12CommandList,
    list2: Option<ID3D12GraphicsCommandList2>,
    list6: Option<ID3D12GraphicsCommandList6>,
    list7: Option<ID3D12GraphicsCommandList7>,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Lock-free mirror of `!states.is_empty()` so `prelude()`, `has_recorded_work()`,
    /// `untouched()`, and `reset()` skip locking `states` on lists with no texture transitions.
    has_states: std::sync::atomic::AtomicBool,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<ByCopy<TwinUse>>,
    /// Lock-free mirror of `!twins.is_empty()` so `prelude()`, `twins_written()`,
    /// `twins_to_depth()`, and `reset()` skip locking `twins` on lists without twins.
    has_twins: std::sync::atomic::AtomicBool,
    /// Twin uses recorded on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` list, handled
    /// via Direct-queue pre/post handoffs so compute lists never record depth
    /// copies or graphics plane passes (and `two_queues::probe` never forces Direct).
    compute_twins: Mutex<ByCopy<TwinUse>>,
    /// Lock-free mirror of `!compute_twins.is_empty()`.
    has_compute_twins: std::sync::atomic::AtomicBool,
    /// Lock-free fast-path for `twins_written()`: true only while a draw or
    /// dispatch being prepared has a twin UAV marked writing.
    has_writing_twin: std::sync::atomic::AtomicBool,
    /// Whether this command list was created as `D3D12_COMMAND_LIST_TYPE_COMPUTE`
    /// (`VICTORY_ASYNC_QUEUE=1`).
    compute: bool,
    /// The list that runs those transitions just before this one: taken
    /// from [`PRELUDES`] when a submission of the list first needs one, given
    /// back when the list is reset (every submission of it has run).
    /// With it, when its allocator was made ([`allocator_trim`]).
    prelude: Mutex<Option<(Prelude, u64)>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps:
    /// a buffer of its own, or with [`budget_pack`] a slot of a shared one.
    budget: OnceLock<Option<Budget>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Per-list growable pool of intermediate UAV buffers for `host::place`,
    /// indexed by slot cursor (reset to 0 in `HostList::reset()`).
    place_between: Mutex<(Vec<(ID3D12Resource, u64)>, usize)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// Incremented only when an actual in-list GPU barrier or copy is recorded
    /// (`note_gpu_barrier` / `twins_written`), not on prelude-only `Entry::Vacant`
    /// first-use transitions.
    gpu_epoch: std::sync::atomic::AtomicU64,
    /// Whether Enhanced Barriers (`list7.Barrier`) are supported and enabled on this list.
    enhanced_barriers: bool,
    /// 4×10 producer-stage × consumer-bucket dirty bitmatrix packed into one
    /// atomic word (`UAV_MATRIX_ALL_DIRTY` on creation and reset for cross-list
    /// safety). Tracks per-stage (`VS | PS | CS | RT`) unsynchronized UAV writes
    /// independently for each shader SRV/UAV consumer, `list::sync` consumers,
    /// and `OTHER` stages so stage-scoped Enhanced barriers clear only what they
    /// actually synchronize.
    uav_dirty_matrix: std::sync::atomic::AtomicU64,
    /// Monotonic count of GPU buffer writes recorded in this list since reset.
    shadow_write_seq: std::sync::atomic::AtomicU64,
    /// Bounded log of GPU-written buffer byte ranges since list reset.
    shadow_writes: Mutex<ShadowWriteLog>,
    /// Lock-free mirror of pending transitions/UAV/enhanced barriers in `pending_barriers`.
    has_pending_barriers: std::sync::atomic::AtomicBool,
    pending_barriers: Mutex<PendingBarriers>,
    /// Lock-free mirror of `copy_phase.active`.
    copy_phase_active: std::sync::atomic::AtomicBool,
    copy_phase: Mutex<CopyPhase>,
    /// The title calls that may record into the list ([`HostList::title_call`]).
    title_calls: std::sync::atomic::AtomicU64,
    /// Bitmask of `STEP_*` kinds present in `deferred.copies`, maintained on
    /// record and cleared on reset so submission passes skip irrelevant lists
    /// without locking `deferred`.
    step_kinds: std::sync::atomic::AtomicU16,
    /// The run of indirect executions the list's last one belongs to
    /// ([`crate::indirect::merge`]), and its execution if it is held back.
    indirect_run: Mutex<Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>>,
    /// Whether an execution is held back.
    holding: std::sync::atomic::AtomicBool,
    /// The upscaling (`crate::streamline`) recorded in the list, noted for
    /// the present after its submission; 0 for none.
    upscale: std::sync::atomic::AtomicU64,
    /// The copy of the colour without the interface (`crate::streamline`)
    /// recorded in the list, noted likewise; 0 for none.
    hudless: std::sync::atomic::AtomicU64,
    /// Left open and empty, as made or reset, for the title's next reset
    /// ([`HostList::leave_open`]): that reset finds nothing to undo. The
    /// list's title calls and epoch then, each plus one (0: not left open).
    left_open: [std::sync::atomic::AtomicU64; 2],
    /// Whether empty-list elision (`VICTORY_ELIDE_EMPTY`) applies to this list
    /// (`true` for title lists created via [`Host::new_list_typed`]; `false` for
    /// raw internal/test lists created via [`Host::new_list`] that record onto
    /// `self.list` directly).
    elidable: bool,
    /// Whether at least one GPU-visible command (draw, dispatch, copy, clear,
    /// resolve, barrier, query) has been recorded onto this list since reset.
    gpu_cmds: std::sync::atomic::AtomicBool,
    /// Whether at least one D3D12 command (including state-only setters) has
    /// been recorded onto `self.list` since reset.
    d3d_cmds: std::sync::atomic::AtomicBool,
    /// Whether [`HostList::close`] skipped `self.list.Close()` because nothing
    /// was recorded onto `self.list` (`VICTORY_ELIDE_EMPTY`), so the next
    /// [`HostList::reset`] skips `allocator.Reset()` and `self.list.Reset()`.
    /// Kept strictly separate from [`Self::left_open`].
    elided_open: std::sync::atomic::AtomicBool,
    /// Last host descriptor heap raw pointers `[view_raw, sampler_raw]` bound
    /// on `self.list` (`0` = none/unknown), cleared in [`HostList::reset`].
    bound_heaps: [std::sync::atomic::AtomicUsize; 2],
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator, a closed list, its pre-cast base command
/// list, its pre-cast `ID3D12GraphicsCommandList7` interface (avoids per-call
/// COM `QueryInterface` on submission and `CardWork::check`), and whether it
/// was created as `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
type Prelude = (
    ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
    ID3D12CommandList,
    Option<ID3D12GraphicsCommandList7>,
    bool,
);

/// Preludes no list holds, split by `[Direct = 0, Compute = 1]`. Each host
/// list kept its own from its first submission that needed one until the list
/// went: 1,140 alive in a 25-minute run (leak3), beside 1,526 lists, each pair
/// of an allocator and a list costing the driver about 2.9 MB of the PC's
/// memory at creation. A prelude is used only while its list's submission runs,
/// so a list takes one then and gives it back at its reset; the lists in the
/// air hold theirs. `VICTORY_PRELUDE_POOL=0`: each list keeps its own, as
/// before. (Each with when its allocator was made, for [`allocator_trim`].)
static PRELUDES: [Mutex<Vec<(Prelude, u64)>>; 2] = [const { Mutex::new(Vec::new()) }; 2];

impl Drop for HostList {
    fn drop(&mut self) {
        if self.prelude.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// The most preludes [`PRELUDES`] keeps.
const PRELUDES_KEPT: usize = 256;

fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0"))
}

/// Preludes alive (held by a list or kept), for the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the new host list each of the title's lists gets when it is
/// submitted is left open for the title's next reset ([`HostList::leave_open`];
/// `VICTORY_FRESH_OPEN=0`: closed at once and reset again, as before). What
/// runs on the card is the same: those lists are empty either way.
fn fresh_open() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRESH_OPEN").is_none_or(|v| v != "0"))
}

/// Since the last frame line: host lists left open ([`fresh_open`]), the
/// title's resets that found one so and did nothing to it, and those closed
/// after all (submitted again without a reset, or recorded into before it).
static FRESH_OPEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`FRESH_OPEN`], for the frame-rate line.
fn fresh_open_line(frames: f64) {
    let [open, kept, closed] = [0, 1, 2].map(|i| FRESH_OPEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if open + kept + closed > 0.0 {
        tracing::info!(
            "new host lists for the title's lists left open per frame (VICTORY_FRESH_OPEN=0: closed at once): {open:.1}, \
             {kept:.1} resets of the title found them so and had nothing to undo, {closed:.2} closed after all"
        );
    }
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

// Allocator trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 13 and 17.

/// Whether host command allocators are taken anew now and then
/// (`VICTORY_ALLOCATOR_TRIM=1`; off by default), and after how many
/// seconds. A D3D12 command allocator never gives back the memory of the
/// most its list ever recorded into it: a list that once took a loading
/// frame's commands keeps that for the run, and upstream 1,600 of them
/// (host lists and their preludes) held about 2.3 GB of private memory
/// beside the card's own. With the switch a list's reset (and a prelude's,
/// before it records again: the only moments its allocator holds nothing
/// that runs) takes a new allocator when the one it has is
/// `VICTORY_ALLOCATOR_TRIM_S` seconds old (30, 5 to 3600), and the old one
/// goes behind the submissions still running ([`retire`]). Idle pooled
/// lists not taken for that long go too (`crate::list`), and every ten
/// seconds the spare scratch chunks nobody took all that while
/// ([`Spare::trim`]). A title list executed again without a reset keeps
/// its allocator: only resets swap.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("VICTORY_ALLOCATOR_TRIM").is_some_and(|v| v == "1").then(|| {
            std::env::var("VICTORY_ALLOCATOR_TRIM_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(30u64)
                .clamp(5, 3600)
        })
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`allocator_trim`]: `allocator`, made at `made`, is replaced by a
/// new one if it is old enough, and the old one is retired. Whether it was
/// (the new one needs no reset). To be called only where the allocator's
/// last commands have run. Without the switch: nothing, false.
fn allocator_refresh(
    allocator: &mut ID3D12CommandAllocator,
    made: &mut u64,
    count: &std::sync::atomic::AtomicU64,
    compute: bool,
) -> bool {
    let Some(secs) = allocator_trim() else {
        return false;
    };
    let now = now_ms();
    if now.saturating_sub(*made) < secs * 1000 {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    let kind = if compute {
        D3D12_COMMAND_LIST_TYPE_COMPUTE
    } else {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    };
    // SAFETY: plain object creation.
    let fresh: windows::core::Result<ID3D12CommandAllocator> =
        unsafe { host.device.CreateCommandAllocator(kind) };
    match fresh {
        Ok(fresh) => {
            retire(std::mem::replace(allocator, fresh));
            *made = now;
            count.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            // No new one now: the old one serves on, and is asked again later.
            *made = now;
            false
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = ByCopy<(u32, u32, std::sync::Arc<crate::resource::HostTexture>)>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// Buckets on side `s` (0 = depth/stencil, 1 = colour twin) used while still unknown.
    needs: [u64; 2],
    /// Buckets on side `s` whose behind-state is known by this list.
    known: [u64; 2],
    /// For known buckets, whether side `s` is currently behind (`(behind[s] & !known[s]) == 0`).
    behind: [u64; 2],
    /// Buckets of `colour` twin being written by the current draw/dispatch (`twins_written`).
    writing: u64,
    /// For `twin.plane.is_some()`: buckets of `twin.plane` being written now,
    /// accumulated dirty buckets awaiting sync, and depth-plane unknown-state
    /// tracking (`plane_needs` / `plane_known`) for lazy `prelude()` sync.
    writing_plane: u64,
    plane_dirty: u64,
    plane_needs: u64,
    plane_known: u64,
}

/// Pure bitmask state of a [`TwinUse`], separated so [`apply_twin_use_bits`]
/// can be unit-tested directly without creating D3D12 resources.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct TwinUseBits {
    needs: [u64; 2],
    known: [u64; 2],
    behind: [u64; 2],
    writing: u64,
    writing_plane: u64,
    plane_dirty: u64,
    plane_needs: u64,
    plane_known: u64,
}

/// Applies one `twin_use_sub_ex` transition to `bits`, returning
/// `(copy_mask, set_writing, plane_same_list_dirty, changed)`.
#[allow(clippy::too_many_arguments)]
fn apply_twin_use_bits(
    bits: &mut TwinUseBits,
    colour: bool,
    write: bool,
    mask: u64,
    touches_colour: bool,
    touches_plane: bool,
    has_plane: bool,
    overwrite: bool,
) -> (u64, bool, bool, bool) {
    let was = *bits;
    let mut copy_mask = 0u64;
    let mut set_writing = false;
    let mut plane_same_list_dirty = false;

    if colour && touches_plane && write && mask != 0 {
        bits.writing_plane |= mask;
        set_writing = true;
    }
    if !colour && touches_plane && mask != 0 {
        if overwrite {
            // Full-subresource depth overwrite discards any pending `twin.plane`
            // writes without scheduling a pre-clear `record_plane_pass`.
            bits.plane_known |= mask;
            bits.plane_dirty &= !mask;
        } else {
            let unknown_plane = mask & !bits.plane_known;
            bits.plane_needs |= unknown_plane;
            bits.plane_known |= mask;
            if (bits.plane_dirty & mask) != 0 {
                plane_same_list_dirty = true;
            }
        }
    }
    if touches_colour && mask != 0 {
        if overwrite && !colour {
            // Depth-side full overwrite: skip pre-clear `twin -> depth` copy
            // (do NOT set `needs[0]`), mark depth up-to-date and colour behind.
            bits.known[0] |= mask;
            bits.behind[0] &= !mask;
            if !has_plane {
                bits.plane_dirty &= !mask;
            }
            bits.known[1] |= mask;
            bits.behind[1] |= mask;
        } else {
            let side = usize::from(colour);
            let unknown = mask & !bits.known[side];
            copy_mask = mask & bits.known[side] & bits.behind[side];
            bits.needs[side] |= unknown;
            bits.known[side] |= mask;
            bits.behind[side] &= !mask;
            match (write, colour) {
                // Shaders write the twin when the draw or dispatch runs: what
                // the same one reads of the depth texture is prepared before
                // (`twins_written`).
                (true, true) => {
                    bits.writing |= mask;
                    set_writing = true;
                }
                (true, false) => {
                    bits.known[1] |= mask;
                    bits.behind[1] |= mask;
                }
                (false, _) => {}
            }
        }
    }
    let changed = was != *bits || copy_mask != 0;
    (copy_mask, set_writing, plane_same_list_dirty, changed)
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
const PLANE_VIEWS: u32 = 4096;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Whether empty title command lists skip `Close()`/`Reset()` and
/// `ExecuteCommandLists` submission (`VICTORY_ELIDE_EMPTY=0` disables; ON by default).
fn elide_empty_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ELIDE_EMPTY").is_none_or(|v| v != "0"))
}

/// Records into `list` the pass that draws dirty buckets (`mask`) of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. When `host_list` is provided and an
/// active shared title view heap tail is available (`active_plane_pass_tail`),
/// allocates SRV slots from the tail (reserving the last 8 slots for
/// `compose.rs`) and skips `SetDescriptorHeaps` completely when recording onto
/// `host_list.list` with matching [`HostList::bound_heaps`] (zero WFI).
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    host_list: Option<&HostList>,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    mask: u64,
) {
    let dirty = mask & twin.all_mask;
    if dirty == 0 {
        return;
    }
    let Some(plane_copy) = &twin.plane else {
        return;
    };
    let plane = &plane_copy.texture;
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    let steps = twin.plane_steps;
    let format = twin.dsv_format;
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    let mips = u32::from(twin.mip_levels).max(1);
    let per_plane = (mips * u32::from(twin.array_size)).max(1);
    let shared_tail = host_list.and_then(|hl| {
        let tail = crate::descriptor::host::active_plane_pass_tail()?;
        (tail.cap > 8).then_some((hl, tail))
    });
    // Hoist loop-invariant descriptor heap, root signature, PSO, and topology
    // outside the dirty-subresource loop.
    // SAFETY: an open list; live pass/shared heap(s), root signature, and pipeline.
    let (base_cpu, base_gpu, step, ring_cap) = unsafe {
        if let Some((hl, tail)) = shared_tail {
            let ring_cap = tail.cap - 8;
            hl.keep(&tail.heap);
            if let Some(sh) = &tail.sampler_heap {
                hl.keep(sh);
            }
            let view_raw = tail.heap.as_raw() as usize;
            let sampler_raw = tail
                .sampler_heap
                .as_ref()
                .map_or(0, |h| h.as_raw() as usize);
            let target_heaps = [view_raw, sampler_raw];
            let on_main = list.as_raw() == hl.list.as_raw();
            if !(on_main && hl.bound_heaps() == target_heaps) {
                if let Some(sh) = tail.sampler_heap {
                    list.SetDescriptorHeaps(&[Some(tail.heap), Some(sh)]);
                } else {
                    list.SetDescriptorHeaps(&[Some(tail.heap)]);
                }
                if on_main {
                    hl.set_bound_heaps(target_heaps);
                }
            }
            (tail.cpu, tail.gpu, tail.step, ring_cap)
        } else {
            list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            if let Some(hl) = host_list
                && list.as_raw() == hl.list.as_raw()
            {
                hl.set_bound_heaps([pass.views.as_raw() as usize, 0]);
            }
            (pass.cpu, pass.gpu, pass.step, PLANE_VIEWS)
        }
    };
    // SAFETY: an open list; live root signature and pipeline.
    unsafe {
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    let mut last_dims = (0u32, 0u32);
    let mut m = dirty;
    while m != 0 {
        let b = m.trailing_zeros();
        m &= m - 1;
        let start = b * twin.bucket_stride;
        let end = (start + twin.bucket_stride).min(per_plane);
        for sub in start..end {
            let mip = sub % mips;
            let slice = sub / mips;
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % ring_cap;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let dims = ((twin.width >> mip).max(1) as u32, (twin.height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base_cpu + (slot * step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: base_gpu + u64::from(slot * step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process, shared tail
            // heaps are kept alive on `host_list`).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                if dims != last_dims {
                    last_dims = dims;
                    list.RSSetViewports(&[D3D12_VIEWPORT {
                        TopLeftX: 0.0,
                        TopLeftY: 0.0,
                        Width: dims.0 as f32,
                        Height: dims.1 as f32,
                        MinDepth: 0.0,
                        MaxDepth: 1.0,
                    }]);
                    list.RSSetScissorRects(&[RECT {
                        left: 0,
                        top: 0,
                        right: dims.0 as i32,
                        bottom: dims.1 as i32,
                    }]);
                }
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of dirty subresource buckets (`mask`) of a
/// depth texture into its colour twin (`colour`) or of the twin into the depth
/// texture, both already in their copy states: whole-resource `CopyResource`
/// fast path when every bucket is dirty, subresource `CopyTextureRegion`
/// otherwise; or, for the twin of a stencil plane, only the dirty subresources
/// through precomputed `twin.stencil_footprints` (zero `GetDesc` /
/// `GetCopyableFootprints`).
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
    mask: u64,
) {
    let dirty = mask & twin.all_mask;
    if dirty == 0 {
        return;
    }
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let per_plane = (u32::from(twin.mip_levels) * u32::from(twin.array_size)).max(1);
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let Some(through) = &twin.through else {
        if dirty == twin.all_mask {
            // SAFETY: an open list and two live textures.
            unsafe { list.CopyResource(to, from) };
            return;
        }
        let mut m = dirty;
        while m != 0 {
            let b = m.trailing_zeros();
            m &= m - 1;
            let start = b * twin.bucket_stride;
            let end = (start + twin.bucket_stride).min(per_plane);
            for sub in start..end {
                // SAFETY: an open list and two live compatible textures of identical dimensions.
                unsafe {
                    list.CopyTextureRegion(&subresource(to, sub), 0, 0, 0, &subresource(from, sub), None);
                }
            }
        }
        return;
    };
    // A stencil plane and its twin: only the dirty subresources go through
    // `twin.through` using precomputed `twin.stencil_footprints`.
    let rows = &twin.stencil_footprints;
    let count = (per_plane as usize).min(rows.len());
    if count == 0 {
        return;
    }
    let (first_from, first_to) = if colour { (per_plane, 0) } else { (0, per_plane) };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        let mut m = dirty;
        while m != 0 {
            let b = m.trailing_zeros();
            m &= m - 1;
            let start = (b * twin.bucket_stride) as usize;
            let end = ((b + 1) * twin.bucket_stride).min(count as u32) as usize;
            for (sub, row) in rows[start..end].iter().enumerate() {
                let index = first_from + (start + sub) as u32;
                list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
            }
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        let mut m = dirty;
        while m != 0 {
            let b = m.trailing_zeros();
            m &= m - 1;
            let start = (b * twin.bucket_stride) as usize;
            let end = ((b + 1) * twin.bucket_stride).min(count as u32) as usize;
            for (sub, row) in rows[start..end].iter().enumerate() {
                let index = first_to + (start + sub) as u32;
                list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
            }
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

// Indirect budgets packed: memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
// GPL-3.0), patch 23.

/// Whether host lists' indirect-work budgets in memory the CPU maps share
/// buffers (`VICTORY_BUDGET_PACK=1`; off by default). Those words are 256
/// bytes, and each list made a shared buffer of its own for them: a
/// committed buffer takes 64 KiB, and 602 of them held 37 MB in the first
/// area upstream. With the switch a list's mapped budget is a 256-byte slot
/// of a 64 KiB buffer of [`BUDGET_SLABS`], zeroed when taken, given back
/// behind the submissions running when its list goes ([`retire`]).
///
/// Only the mapped words are packed. Shaders reach them through their
/// address (a root view: no barrier names the buffer), and with the card's
/// copy ([`card_budget`], on by default) the list only copies its notes
/// into them at its end, with the buffer promoted from common as every
/// buffer is, never moved between states by a barrier of ours. The card's
/// copy is moved between states by the list's own barriers, so it stays a
/// buffer of its own: other lists sharing it would see those barriers.
fn budget_pack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUDGET_PACK").is_some_and(|v| v == "1"))
}

/// The bytes of one budget, and of one buffer of [`BUDGET_SLABS`].
const BUDGET_SLOT: u64 = 256;
const BUDGET_SLAB: u64 = 64 << 10;

/// The packed budgets' buffers (buffer, mapping), and the free slots
/// (buffer by its place, offset), taken from the end.
#[allow(clippy::type_complexity)]
static BUDGET_SLABS: Mutex<(Vec<(ID3D12Resource, usize)>, Vec<(usize, u64)>)> = Mutex::new((Vec::new(), Vec::new()));

/// A host list's indirect-work budget in memory the CPU maps: a buffer of
/// its own (as without [`budget_pack`]), or a slot of a shared one.
enum Budget {
    Own(ID3D12Resource, usize),
    Packed(BudgetSlot),
}

/// A slot of [`BUDGET_SLABS`]: its buffer (held, for the copy of the
/// card's notes into it), where in it, and the slot's mapped address. Given
/// back when dropped, behind the submissions running then.
struct BudgetSlot {
    buffer: ID3D12Resource,
    slab: usize,
    offset: u64,
    data: usize,
}

/// Gives a slot back when dropped ([`retire`] drops it once the
/// submissions running at its list's end have finished).
struct BudgetFree(usize, u64);

impl Drop for BudgetFree {
    fn drop(&mut self) {
        BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner()).1.push((self.0, self.1));
    }
}

impl Drop for BudgetSlot {
    fn drop(&mut self) {
        retire(BudgetFree(self.slab, self.offset));
    }
}

impl Budget {
    fn new() -> Option<Budget> {
        if !budget_pack() {
            let (b, d) = host()?.shared_buffer(BUDGET_SLOT)?;
            return Some(Budget::Own(b, d as usize));
        }
        let mut slabs = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.1.is_empty() {
            let (buffer, data) = host()?.shared_buffer(BUDGET_SLAB)?;
            name(&buffer, || "indirect budgets".into());
            let at = slabs.0.len();
            slabs.0.push((buffer, data as usize));
            // Taken from the end: the buffer's first slot first.
            slabs.1.extend((0..BUDGET_SLAB / BUDGET_SLOT).rev().map(|k| (at, k * BUDGET_SLOT)));
        }
        let (slab, offset) = slabs.1.pop()?;
        let (buffer, data) = &slabs.0[slab];
        let (buffer, data) = (buffer.clone(), data + offset as usize);
        drop(slabs);
        // A slot given back holds its last list's words: zeroed, as a new
        // buffer is.
        // SAFETY: the slot's 256 mapped bytes, ours alone now (its last
        // list's submissions have run).
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, BUDGET_SLOT as usize) };
        Some(Budget::Packed(BudgetSlot { buffer, slab, offset, data }))
    }

    /// The mapped address of the budget's first word.
    fn data(&self) -> usize {
        match self {
            Budget::Own(_, data) => *data,
            Budget::Packed(slot) => slot.data,
        }
    }

    /// The buffer that holds the budget, and where in it.
    fn place(&self) -> (&ID3D12Resource, u64) {
        match self {
            Budget::Own(buffer, _) => (buffer, 0),
            Budget::Packed(slot) => (&slot.buffer, slot.offset),
        }
    }
}

/// Whether diagnostics builds perform per-list PCIe readbacks of indirect-work
/// budget statistics (`card_budget_out` + `Step::Host` harvest). Off by default
/// on plain diagnostics runs to avoid ~100–150 raw `UAV -> COPY_SOURCE -> COMMON`
/// barriers and 16-byte PCIe copies per frame; enabled automatically under
/// `VICTORY_GPU_TIMING`, `VICTORY_D3D12_DRED`, or `VICTORY_BUDGET_STAT=1`.
#[cfg(feature = "diagnostics")]
fn budget_stat_on() -> bool {
    static EXPLICIT: OnceLock<bool> = OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        std::env::var_os("VICTORY_BUDGET_STAT").is_some_and(|v| v != "0")
    });
    explicit || timing() || dred_any()
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
    /// The fewest bytes kept since the last [`Spare::trim`]: kept all that
    /// while and never asked for (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0).
    low: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0, low: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        self.low = self.low.min(self.bytes);
        Some(self.kept.remove(at).0)
    }

    /// With [`allocator_trim`]: takes out the oldest things kept, up to the
    /// fewest bytes kept since the last trim (none of those was asked for in
    /// all that time), to be freed. The first trim knows no window yet and
    /// takes nothing.
    fn trim(&mut self) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        let mut left = self.low;
        while let Some(at) = self.kept.iter().position(|(_, s)| *s <= left) {
            let (thing, size) = self.kept.remove(at);
            left -= size;
            self.bytes -= size;
            out.push((thing, size));
        }
        self.low = self.bytes;
        out
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer_private(size)?;
    name(&buffer, || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
    })
}

/// Largest transient `HostList::upload` buffer eligible for size-bucketed pooling
/// (`4 MiB`; larger uploads allocate directly without hogging pool capacity).
const UPLOAD_POOL_MAX_BYTES: u64 = 4 << 20;
/// Cap on idle bytes kept per [`UPLOAD_POOL`] heap kind (`64 MiB` normal, `128 MiB` with `keep_freed`).
const UPLOAD_POOL_MOST: u64 = 64 << 20;
const UPLOAD_POOL_KEPT: u64 = 128 << 20;

/// Size-bucketed pool for transient [`HostList::upload`] buffers, split by
/// `[0 = upload heap (UPLOAD), 1 = shared write-back L0 heap (card_steps)]`.
/// Eliminates thousands of per-copy `CreateCommittedResource` / `MakeResident` /
/// `mapped()` kernel round-trips on texture & buffer staging uploads.
static UPLOAD_POOL: [Mutex<Spare<Chunk>>; 2] = [const { Mutex::new(Spare::new()) }; 2];

/// Rounds `size` up to the power-of-two pool bucket (`4 KiB ..= 4 MiB`), or
/// `None` if `size > UPLOAD_POOL_MAX_BYTES`.
#[inline]
fn upload_pool_bucket(size: u64) -> Option<u64> {
    if size > UPLOAD_POOL_MAX_BYTES {
        return None;
    }
    Some(size.max(4096).next_power_of_two())
}

/// Takes a pooled transient upload buffer of `bucket` bytes for [`HostList::upload`],
/// or creates a private buffer (skipping unnecessary `mapped()` copy-queue waits
/// because transient list-upload buffers are never placed in bindless descriptor heaps).
fn take_upload_buf(host: &Host, bucket: u64, shared: bool) -> Option<Chunk> {
    let slot = usize::from(shared);
    if scratch_pool()
        && let Some(chunk) = UPLOAD_POOL[slot]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(bucket)
    {
        return Some(chunk);
    }
    let (buffer, data) = if shared {
        host.shared_buffer_private(bucket)?
    } else {
        host.upload_buffer_private(bucket)?
    };
    name(&buffer, || format!("list upload pool {bucket:#x}"));
    Some(Chunk {
        buffer,
        data: data as usize,
    })
}

/// Returns transient [`HostList::upload`] buffers to [`UPLOAD_POOL`] after their
/// owning list resets or drops (all submissions referencing them have finished).
fn give_upload_bufs(bufs: Vec<(Chunk, u64, bool)>) {
    if bufs.is_empty() {
        return;
    }
    let limit = if keep_freed() && !crate::residency::limited_host_ram() {
        UPLOAD_POOL_KEPT
    } else {
        UPLOAD_POOL_MOST
    };
    let mut freed = Vec::new();
    for (chunk, size, shared) in bufs {
        let back = if scratch_pool() {
            UPLOAD_POOL[usize::from(shared)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give(chunk, size, limit)
        } else {
            Some(chunk)
        };
        if let Some(chunk) = back {
            freed.push(chunk);
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() {
                    SPARE_KEPT
                } else {
                    SPARE_MOST
                };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // With `VICTORY_ALLOCATOR_TRIM=1`, every ten seconds: the chunks kept all
    // that while and never taken go too (memory stack by skornuta,
    // skornuta/victory-memory-stack 57fb136, GPL-3.0). No list holds them.
    if allocator_trim().is_some() {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = now_ms();
        let last = LAST.load(Ordering::Relaxed);
        if now >= last + 10_000 && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            let trimmed = SPARE.lock().unwrap_or_else(|e| e.into_inner()).trim();
            for (chunk, size) in trimmed {
                ALIVE[3].fetch_sub(1, Ordering::Relaxed);
                ALIVE[4].fetch_sub(size, Ordering::Relaxed);
                ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                SPARE_TRIMMED.fetch_add(size, Ordering::Relaxed);
                freed.push(chunk);
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Bytes of spare scratch chunks freed by the trim ([`allocator_trim`])
/// since the start.
pub(crate) static SPARE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Drops spare scratch chunks and pooled upload buffers kept idle when host memory is pressured.
fn trim_spare_chunks() {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            Vec::new()
        } else {
            spare.bytes = 0;
            spare.low = 0;
            std::mem::take(&mut spare.kept)
        }
    };
    if !freed.is_empty() {
        let count = freed.len() as u64;
        let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
        ALIVE[1].fetch_sub(count, Ordering::Relaxed);
        ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
        ALIVE[3].fetch_sub(count, Ordering::Relaxed);
        ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
        drop(freed);
    }
    for pool in &UPLOAD_POOL {
        let extra: Vec<(Chunk, u64)> = {
            let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
            if spare.kept.is_empty() {
                continue;
            }
            spare.bytes = 0;
            spare.low = 0;
            std::mem::take(&mut spare.kept)
        };
        drop(extra);
    }
}

/// Per-half descriptor capacity of the batched card hash/compare heap:
/// `[0..8192)` raw SRVs for `nows[]`, `[8192..16384)` raw UAVs for `hashes[]`.
const CARD_BATCH_DESCS: u32 = 8192;
const _: () = assert!(CARD_BATCH_DESCS == 8192);
const _: () = assert!(CARD_BATCH_DESCS * 2 == crate::descriptor::host::CARD_BATCH_RESERVED_SLOTS);
/// Capacity of the batched card hash/compare work-item buffer (4 MiB = 262,144 × 16 bytes).
const CARD_BATCH_ITEMS: u32 = 262_144;
/// Byte size of one `uint4` work item in [`CardBatch::items`].
const CARD_BATCH_ITEM_BYTES: u64 = 16;

/// Whether `card_before` batches all `sync` hash pieces and all `check` compare
/// pieces into one SM 5.1 compute dispatch per pass (`VICTORY_CARD_BATCH=0` to
/// opt out to per-span [`card_pass`] dispatches).
fn card_batch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BATCH").is_none_or(|v| v != "0"))
}

/// Whether [`CardBatch`] places its SRV/UAV tables in the reserved tail of the
/// title's active shader-visible `CBV_SRV_UAV` descriptor heap (paired with the
/// title's active sampler heap) so `CardWork::sync`, title command lists, and
/// `CardWork::check` all bind the exact same `ID3D12DescriptorHeap` with zero
/// NVIDIA Ada WFI heap-switch flushes (`VICTORY_CARD_BATCH_SHARED_HEAP=0` opt-out).
fn card_batch_shared_heap_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_BATCH_SHARED_HEAP").is_none_or(|v| v != "0")
    })
}

/// Since the last frame-rate line: `[0]` `CardBatch` dispatches using the
/// shared title descriptor heap tail, `[1]` using the private fallback heap.
static CARD_BATCH_HEAP_DISPATCHES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// SM 5.1 batched 1-`Dispatch` resources for [`CardWork`]: packs all `sync`
/// hash pieces and all `check` compare pieces across arbitrary buffers into a
/// single `uint4` work-item stream and shader-visible SRV/UAV descriptor heap.
struct CardBatch {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// 4 MiB persistently-mapped upload buffer holding `CARD_BATCH_ITEMS` × `uint4`.
    items: (ID3D12Resource, usize, u64),
    /// Non-shader-visible CPU master `CBV_SRV_UAV` heap of `2 * CARD_BATCH_DESCS`
    /// descriptors, kept alive for [`Self::cpu_heap_start`] so legal
    /// `CopyDescriptorsSimple` bulk sync works when a new title view heap attaches.
    _cpu_heap: ID3D12DescriptorHeap,
    cpu_heap_start: usize,
    /// Fallback shader-visible `CBV_SRV_UAV` heap of `2 * CARD_BATCH_DESCS = 16,384`
    /// descriptors used when no title view heap with a reserved tail is active or
    /// `VICTORY_CARD_BATCH_SHARED_HEAP=0`.
    desc_heap: ID3D12DescriptorHeap,
    desc_cpu: usize,
    desc_gpu: u64,
    desc_step: u32,
    /// Active shared title-heap tail region (plus optional active sampler heap).
    shared_tail: Option<crate::descriptor::host::CardBatchTail>,
    /// Work items allocated by plans not yet finished (`work.out > 0`).
    items_taken: u32,
    /// High-water mark of persistent `(SRV, UAV)` descriptor pairs ever allocated.
    desc_taken: u32,
    /// Recycled persistent descriptor slots returned by retired carded shadows.
    free_descs: Vec<u32>,
}

impl CardBatch {
    #[inline]
    fn srv_table_gpu(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.desc_gpu }
    }

    #[inline]
    fn uav_table_gpu(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.desc_gpu + u64::from(CARD_BATCH_DESCS) * u64::from(self.desc_step),
        }
    }

    /// Synchronizes [`Self::shared_tail`] with the title's currently active
    /// primary shader-visible view (and sampler) descriptor heap. When switching
    /// to a new view heap, bulk-copies all live persistent `[0..desc_taken)`
    /// SRVs and UAVs from [`Self::cpu_heap`] into the tail in two calls.
    fn refresh_shared_tail(&mut self, device: &ID3D12Device) {
        use crate::descriptor::host::{ActiveCardTail, active_cbv_srv_uav_heap_tail};
        if !card_batch_shared_heap_on() {
            self.shared_tail = None;
            return;
        }
        let (cached_view, cached_sampler) = self
            .shared_tail
            .as_ref()
            .map_or((0, 0), |t| (t.heap_id, t.sampler_id));
        match active_cbv_srv_uav_heap_tail(cached_view, cached_sampler) {
            ActiveCardTail::Unchanged => {}
            ActiveCardTail::None => {
                self.shared_tail = None;
            }
            ActiveCardTail::Ready(tail) => {
                if tail.cap < CARD_BATCH_DESCS * 2 {
                    self.shared_tail = None;
                    return;
                }
                if tail.heap_id != cached_view {
                    if self.desc_taken > 0 {
                        let dst_srv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: tail.cpu };
                        let src_srv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu_heap_start };
                        let dst_uav = D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: tail.cpu + (CARD_BATCH_DESCS as usize) * (tail.step as usize),
                        };
                        let src_uav = D3D12_CPU_DESCRIPTOR_HANDLE {
                            ptr: self.cpu_heap_start
                                + (CARD_BATCH_DESCS as usize) * (self.desc_step as usize),
                        };
                        // SAFETY: `cpu_heap` is non-shader-visible (legal copy source),
                        // `tail` has `cap >= 2 * CARD_BATCH_DESCS`, and all slots in
                        // `0..desc_taken` were previously initialized.
                        unsafe {
                            device.CopyDescriptorsSimple(
                                self.desc_taken,
                                dst_srv,
                                src_srv,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                            device.CopyDescriptorsSimple(
                                self.desc_taken,
                                dst_uav,
                                src_uav,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    tracing::info!(
                        heap_id = tail.heap_id,
                        base_slot = tail.base_slot,
                        cap = tail.cap,
                        synced_descs = self.desc_taken,
                        has_sampler = tail.sampler_heap.is_some(),
                        "CardBatch attached to shared title descriptor heap tail (VICTORY_CARD_BATCH_SHARED_HEAP=1)"
                    );
                }
                self.shared_tail = Some(tail);
            }
        }
    }

    /// Clones of any shared title descriptor heaps currently active on this
    /// batch, held by [`CardPlan`] until `card_done` so in-flight GPU work
    /// keeps the heaps alive even if the title destroys its heap mid-flight.
    fn plan_heaps(&self) -> [Option<ID3D12DescriptorHeap>; 2] {
        match self.shared_tail.as_ref() {
            Some(tail) => [Some(tail.heap.clone()), tail.sampler_heap.clone()],
            None => [None, None],
        }
    }

    /// Reclaims descriptor slots freed by carded shadows retired past `bury_lag`.
    fn reclaim_free_descs(&mut self) {
        let freed = crate::shadow::take_free_card_descs();
        if !freed.is_empty() {
            self.free_descs.extend(freed);
        }
    }

    /// Number of persistent descriptor slots currently available (free list + bump headroom).
    #[inline]
    fn available_descs(&self) -> u32 {
        (CARD_BATCH_DESCS - self.desc_taken).saturating_add(self.free_descs.len() as u32)
    }

    /// Returns the persistent `(SRV, UAV)` descriptor index for `shadow`, allocating
    /// and writing its raw SRV (`now`) and raw UAV (`before`) once for the shadow's
    /// lifetime. Returns `None` only if all `CARD_BATCH_DESCS` live slots are occupied.
    fn ensure_desc(
        &mut self,
        device: &ID3D12Device,
        shadow: &crate::shadow::Shadow,
        now: &ID3D12Resource,
        card_size: u64,
        before: &ID3D12Resource,
    ) -> Option<u32> {
        let existing = shadow.card_batch_desc();
        if existing != u32::MAX {
            return Some(existing);
        }
        if self.free_descs.is_empty() {
            self.reclaim_free_descs();
        }
        let idx = if let Some(slot) = self.free_descs.pop() {
            slot
        } else if self.desc_taken < CARD_BATCH_DESCS {
            let slot = self.desc_taken;
            self.desc_taken += 1;
            slot
        } else {
            return None;
        };
        let srv_off = (idx as usize) * (self.desc_step as usize);
        let uav_off = ((CARD_BATCH_DESCS + idx) as usize) * (self.desc_step as usize);
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: (card_size / 4).max(1) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let hash_bytes = crate::shadow::card_hash_bytes(card_size);
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: (hash_bytes / 4).max(1) as u32,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: live device, live resources, and a freshly claimed slot unused by in-flight lists.
        unsafe {
            // Write master CPU heap, fallback shader-visible heap, and (when attached)
            // the shared title descriptor heap tail.
            device.CreateShaderResourceView(
                now,
                Some(&srv_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu_heap_start + srv_off },
            );
            device.CreateUnorderedAccessView(
                before,
                None::<&ID3D12Resource>,
                Some(&uav_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu_heap_start + uav_off },
            );
            device.CreateShaderResourceView(
                now,
                Some(&srv_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.desc_cpu + srv_off },
            );
            device.CreateUnorderedAccessView(
                before,
                None::<&ID3D12Resource>,
                Some(&uav_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.desc_cpu + uav_off },
            );
            if let Some(tail) = self.shared_tail.as_ref() {
                let tail_srv_off = (idx as usize) * (tail.step as usize);
                let tail_uav_off = ((CARD_BATCH_DESCS + idx) as usize) * (tail.step as usize);
                device.CreateShaderResourceView(
                    now,
                    Some(&srv_desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: tail.cpu + tail_srv_off },
                );
                device.CreateUnorderedAccessView(
                    before,
                    None::<&ID3D12Resource>,
                    Some(&uav_desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: tail.cpu + tail_uav_off },
                );
            }
        }
        shadow.set_card_batch_desc(idx);
        Some(idx)
    }

    /// Binds this batched compute pipeline and dispatches `count` work items
    /// starting at `base_item` in chunks of at most 65,535 thread groups.
    /// Returns the number of `Dispatch` calls emitted.
    ///
    /// # Safety
    /// Open command list; `differs_gpu` is in `UNORDERED_ACCESS`; all work items
    /// `[base_item..base_item + count)` and their referenced descriptors are valid.
    unsafe fn dispatch(
        &self,
        list: &ID3D12GraphicsCommandList,
        differs_gpu: &ID3D12Resource,
        base_item: u32,
        count: u32,
    ) -> u64 {
        const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
        // SAFETY: caller's guarantees.
        unsafe {
            let (srv_gpu, uav_gpu) = if let Some(tail) = self.shared_tail.as_ref() {
                if let Some(sampler) = tail.sampler_heap.as_ref() {
                    list.SetDescriptorHeaps(&[Some(tail.heap.clone()), Some(sampler.clone())]);
                } else {
                    list.SetDescriptorHeaps(&[Some(tail.heap.clone())]);
                }
                CARD_BATCH_HEAP_DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
                (
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: tail.gpu },
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: tail.gpu + u64::from(CARD_BATCH_DESCS) * u64::from(tail.step),
                    },
                )
            } else {
                list.SetDescriptorHeaps(&[Some(self.desc_heap.clone())]);
                CARD_BATCH_HEAP_DISPATCHES[1].fetch_add(1, Ordering::Relaxed);
                (self.srv_table_gpu(), self.uav_table_gpu())
            };
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootShaderResourceView(1, self.items.0.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, differs_gpu.GetGPUVirtualAddress());
            list.SetComputeRootDescriptorTable(3, srv_gpu);
            list.SetComputeRootDescriptorTable(4, uav_gpu);
            let mut done = 0u32;
            let mut dispatches = 0u64;
            while done < count {
                let n = (count - done).min(MOST);
                let base = base_item + done;
                list.SetComputeRoot32BitConstants(0, 1, (&raw const base).cast(), 0);
                list.Dispatch(n, 1, 1);
                done += n;
                dispatches += 1;
            }
            dispatches
        }
    }
}

/// Packs one 16-byte `WorkItem` (`uint4`) for [`CARD_BATCH_COMPARE`].
#[inline]
pub(crate) fn pack_card_batch_item(piece: u32, buf_idx: u32, skew: u32, size: u32, out_slot: u32, mode: u32) -> [u32; 4] {
    [piece, (buf_idx << 16) | (skew & 0xFFFF), size, (out_slot << 2) | (mode & 3)]
}

/// Coalesces sorted, deduplicated piece indices into contiguous `(first, count)` runs.
fn coalesce_piece_runs(pieces: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &p in pieces {
        match runs.last_mut() {
            Some((first, count)) if p == *first + *count => *count += 1,
            _ => runs.push((p, 1)),
        }
    }
    runs
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists, split by `[Direct = 0, Compute = 1]`:
    /// what changed on the copies' CPU side goes to their card side. Those not
    /// in use: a plan takes one and gives it back when its submission has run
    /// (`Host::card_done`), so that submissions sent ahead ([`late`]) each have
    /// their own.
    sync: [Vec<Prelude>; 2],
    /// After them, in the same submission, split by `[Direct = 0, Compute = 1]`:
    /// the compare of the declared ranges with their bytes from before.
    check: [Vec<Prelude>; 2],
    /// After it ran: the pieces that differ come down (Direct queue).
    fetch: Prelude,
    /// Private fence for synchronous [`Host::card_back`] fetches so they never
    /// advance `Host::submitted[0]` out of lockstep with `two_queues::Plan`.
    fetch_fence: ID3D12Fence,
    fetch_sent: u64,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// Per-engine `[Direct = 0, Compute = 1]` device-local `DEFAULT`-heap UAV
    /// compare result buffers (persistently in `UNORDERED_ACCESS` between
    /// passes), transitioned `UAV -> COPY_SOURCE -> UAV` around one
    /// `CopyBufferRegion` into `differs_cpu[eng]` at the end of `check`.
    differs_gpu: [ID3D12Resource; 2],
    /// Per-engine persistently-mapped `READBACK`-heap mirror of `differs_gpu`:
    /// `(buffer, cpu_ptr, bytes)`. With `results_mapped[eng]` the same
    /// buffer as `differs_gpu[eng]`, in PC memory, which the compare stores
    /// into itself.
    differs_cpu: [(ID3D12Resource, usize, u64); 2],
    /// Per engine: the compare stores its results straight into
    /// `differs_cpu` ([`card_results_mapped`]), and `check` ends with it (no
    /// barrier, no copy).
    results_mapped: [bool; 2],
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// Per-engine dwords of `differs` taken by plans whose results were not read yet.
    taken: [u32; 2],
    /// Per-engine plans made and not done with (`Host::card_done`).
    out: [u32; 2],
    /// Optional SM 5.1 batched 1-`Dispatch` pipeline & descriptor/item rings
    /// (`None` if `VICTORY_CARD_BATCH=0` or creation failed).
    batch: Option<CardBatch>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
// Loads at once (`card_compare_source`, `VICTORY_CARD_HASH_LOADS`).
#ifndef CARD_LOADS
#define CARD_LOADS 8
#endif
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
#if CARD_LOADS >= 16
    // `CARD_LOADS` loads at once: the same 16 bytes folded in the same
    // order as by the loops below (which take what is left), so the same
    // hash, with fewer waits for memory one after the other.
    [loop]
    for (; at + ((uint)CARD_LOADS - 1u) * 1024u < hi; at += (uint)CARD_LOADS * 1024u) {
        uint4 w[CARD_LOADS];
        [unroll]
        for (uint i = 0u; i < (uint)CARD_LOADS; i++) {
            w[i] = now.Load4(at + i * 1024u);
        }
        [unroll]
        for (uint j = 0u; j < (uint)CARD_LOADS; j++) {
            h = (h ^ w[j]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            h = h.yzwx ^ (h >> 15);
        }
    }
#endif
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    // 6-step parallel tree reduction (matching `host::torn::finish`), cutting
    // critical-path latency from 63 serial steps to 6.
    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (thread < stride) {
            uint4 a = parts[thread];
            uint4 b = parts[thread + stride];
            a = (a ^ b) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            parts[thread] = a.yzwx ^ (a >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0u) return;
    h = parts[0];
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// SM 5.1 batched version of [`CARD_COMPARE`]: executes every piece across
/// multiple buffers in ONE `Dispatch(chunk, 1, 1)` via an upload `items`
/// `uint4` array and bounded (`8192`) raw SRV (`nows[8192]`) / UAV
/// (`hashes[8192]`) descriptor tables. Produces bit-identical hashes and
/// `differs` words to [`CARD_COMPARE`].
pub(crate) const CARD_BATCH_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0), DescriptorTable(SRV(t0, space=1, numDescriptors=8192)), DescriptorTable(UAV(u0, space=2, numDescriptors=8192))"
// Loads at once (`card_compare_source`, `VICTORY_CARD_HASH_LOADS`).
#ifndef CARD_LOADS
#define CARD_LOADS 8
#endif
cbuffer Batch : register(b0) {
    uint base_item;
};
ByteAddressBuffer items : register(t0);
RWByteAddressBuffer differs : register(u0);
ByteAddressBuffer nows[8192] : register(t0, space1);
RWByteAddressBuffer hashes[8192] : register(u0, space2);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint4 w = items.Load4((base_item + id.x) * 16u);
    uint piece = w.x;
    uint buf_idx = w.y >> 16u;
    uint skew = w.y & 0xFFFFu;
    uint size = w.z;
    uint out_slot = w.w >> 2u;
    uint mode = w.w & 3u;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
#if CARD_LOADS >= 16
    // As in `CARD_COMPARE`: the same bytes in the same order, more at once.
    [loop]
    for (; at + ((uint)CARD_LOADS - 1u) * 1024u < hi; at += (uint)CARD_LOADS * 1024u) {
        uint4 w[CARD_LOADS];
        [unroll]
        for (uint i = 0u; i < (uint)CARD_LOADS; i++) {
            w[i] = nows[buf_idx].Load4(at + i * 1024u);
        }
        [unroll]
        for (uint j = 0u; j < (uint)CARD_LOADS; j++) {
            h = (h ^ w[j]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            h = h.yzwx ^ (h >> 15);
        }
    }
#endif
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = nows[buf_idx].Load4(at + 0u);
        uint4 v1 = nows[buf_idx].Load4(at + 1024u);
        uint4 v2 = nows[buf_idx].Load4(at + 2048u);
        uint4 v3 = nows[buf_idx].Load4(at + 3072u);
        uint4 v4 = nows[buf_idx].Load4(at + 4096u);
        uint4 v5 = nows[buf_idx].Load4(at + 5120u);
        uint4 v6 = nows[buf_idx].Load4(at + 6144u);
        uint4 v7 = nows[buf_idx].Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ nows[buf_idx].Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (thread < stride) {
            uint4 a = parts[thread];
            uint4 b = parts[thread + stride];
            a = (a ^ b) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            parts[thread] = a.yzwx ^ (a >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0u) return;
    h = parts[0];
    if (mode != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_slot * 4u, (folded << 1u) | (any(h != hashes[buf_idx].Load4(piece * 16u)) ? 1u : 0u));
        if (mode == 2u) hashes[buf_idx].Store4(piece * 16u, h);
    } else {
        hashes[buf_idx].Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// Coalesces consecutive [`crate::shadow::CardSpan`]s of one shadow (sorted by
/// ascending `from`, hence non-decreasing `first`) whose 64 KiB piece runs
/// overlap or are adjacent (`span.first <= merged.first + merged.pieces`).
fn coalesce_card_spans(spans: &[crate::shadow::CardSpan]) -> Vec<(crate::shadow::CardSpan, std::ops::Range<usize>)> {
    let mut out: Vec<(crate::shadow::CardSpan, std::ops::Range<usize>)> = Vec::with_capacity(spans.len());
    for (idx, &span) in spans.iter().enumerate() {
        match out.last_mut() {
            Some((merged, group)) if span.first <= merged.first + merged.pieces => {
                let end = (merged.first + merged.pieces).max(span.first + span.pieces);
                merged.pieces = end - merged.first;
                merged.to = merged.to.max(span.to);
                group.end = idx + 1;
            }
            _ => out.push((span, idx..idx + 1)),
        }
    }
    out
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the last frame-rate line, more of the same passes: `[0]` pieces
/// the compares hashed (each once, where the frame-rate line's "pieces
/// compared on the card" counts a piece once per declared range in it),
/// `[1]` the bytes they read, `[2]` the bytes the hash passes read, `[3]`
/// barrier calls of `card_before` in the lists ahead of the submissions'
/// (around the hash passes and giving the copies back; the sends' own,
/// `send::Own::record`, not counted), `[4]` barriers before compares (each
/// waits for all the submission's work), `[5]` barriers behind compares,
/// each with a copy of the results ([`card_results_mapped`]: none).
static CARD_WORK_COUNTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether the compare's results are stored straight into PC memory the
/// CPU has mapped (`VICTORY_CARD_RESULTS_MAPPED`, read once, here; on by
/// default, `0`: as before).
///
/// Before, the compare stored them in the card's memory, and its list ended
/// with a barrier (the compare's stores to be done: the queue drained once
/// more) and a copy of the plan's dwords into a readback buffer: per compare
/// pass (5 to 6 a frame) one more drain and one more command after it. Now
/// the compare's one dword per piece goes over the bus (a few hundred a
/// pass) and the list ends with the compare. The CPU reads them where it
/// read the copy, after the same fence: the end of the submission, which
/// waits for the compare's stores as it waited for the copy's (the copies
/// in PC memory that shaders write are read so). Each dword is stored by
/// the same pass with the same value, in the same ring of dwords as before:
/// what is flagged, and so fetched, is what was.
fn card_results_mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_RESULTS_MAPPED").is_none_or(|v| v != "0"))
}

/// The copy that ends a compare's list, of the plan's result dwords
/// `[from, to)` into the buffer the CPU maps, as `(offset, bytes)`: none if
/// the compare stores them there itself (`mapped`), or has stored none.
fn results_copy(mapped: bool, from: u32, to: u32) -> Option<(u64, u64)> {
    (!mapped && to > from).then(|| (u64::from(from) * 4, u64::from(to - from) * 4))
}

/// Loads each of a hash's 64 threads has on their way at once in the passes
/// over copies in the card's memory (`VICTORY_CARD_HASH_LOADS`: 8, 16 or
/// 32; read once, here; 16 by default, 8 as before).
///
/// A thread folds 64 loads of 16 bytes of a piece into its hash, one after
/// the other; 8 at once made 8 waits for memory one after the other per
/// piece. A pass has a group per piece, and few pieces (a compare some 110,
/// a hash pass some 35): about a group per SM, so the pass lasts those
/// waits. 16 at once make 4 of them; 32 make 2, at some 130 registers a
/// thread. A thread folds the same bytes in the same order as before (the
/// wide loop first, the 8-wide one and single loads the rest): the same
/// hash, bit for bit (`warp_card_compare_wide_loads_hash_as_before`), and
/// so the same flags and stored hashes.
fn card_hash_loads() -> u32 {
    static LOADS: OnceLock<u32> = OnceLock::new();
    *LOADS.get_or_init(|| parse_card_hash_loads(std::env::var("VICTORY_CARD_HASH_LOADS").ok().as_deref()))
}

fn parse_card_hash_loads(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        Some("8") => 8,
        Some("32") => 32,
        _ => 16,
    }
}

/// `source` ([`CARD_COMPARE`] or [`CARD_BATCH_COMPARE`]) with `loads` loads
/// at once ([`card_hash_loads`]; 8: the source as it is).
pub(crate) fn card_compare_source(source: &str, loads: u32) -> String {
    format!("#define CARD_LOADS {loads}\n{source}")
}

/// The bytes the hash of piece `piece` of `shadow` reads (`CARD_COMPARE`'s
/// `lo..hi`), for [`CARD_WORK_COUNTS`].
fn card_hashed_bytes(shadow: &crate::shadow::Shadow, piece: u32) -> u64 {
    let (lo, hi) = shadow.card_hashed(piece);
    hi.saturating_sub(lo) as u64
}

/// As [`card_hashed_bytes`] for the `pieces` pieces from `first` on, which
/// lie one after the other: from the first's start to the last's end (each
/// piece's ends widened to 16 bytes, so within 16 bytes a piece).
fn card_hashed_run_bytes(shadow: &crate::shadow::Shadow, first: u32, pieces: u32) -> u64 {
    if pieces == 0 {
        return 0;
    }
    let (lo, _) = shadow.card_hashed(first);
    let (_, hi) = shadow.card_hashed(first + pieces - 1);
    hi.saturating_sub(lo) as u64
}

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    /// With [`send`]: the memory its sends come from. (First: dropped first,
    /// so that bytes still being taken into it, `send::Memory::taken`, are
    /// waited for before the copies in `_synced` they come from may go.)
    sends: Option<send::Memory>,
    /// Host queue (`Direct` or `Compute`) this plan's `sync`/`check` lists and
    /// `differs_gpu`/`differs_cpu` slice belong to.
    engine: two_queues::Engine,
    /// Unique `Arc::as_ptr(&shadow) as usize` keys touched by this plan's
    /// `sync` uploads/hashes or `check` compares, for per-shadow cross-queue
    /// dependency tracking in `two_queues::place_real`.
    shadows: Vec<usize>,
    ranges: Vec<CardRange>,
    /// Brings card copies up to date, prepended ahead of the submission's lists
    /// in the same `ExecuteCommandLists` call.
    sync: Option<ID3D12CommandList>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// Shared title descriptor heaps bound by `CardBatch` during this plan,
    /// kept alive until `card_done` even if the title destroys its heap mid-flight.
    _desc_heaps: [Option<ID3D12DescriptorHeap>; 2],
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// Per-shadow refresh/write summary computed once on the recording thread when
/// a [`HostList`] closes, so `victory-submit`'s [`Batch::copy_spans`] avoids
/// scanning every `Step` of every list.
struct ListShadowSummary {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// Union `(from, to)` of all `Step::Refresh` ranges on `shadow` in this list
    /// (`from >= to` if this list only had `Step::GpuWrite`).
    all: (usize, usize),
    /// Union `(from, to)` of `Step::Refresh` ranges BEFORE this list's first
    /// `Step::GpuWrite` on `shadow` (`from >= to` if none).
    pre_write: (usize, usize),
    /// Whether this list contains any `Step::GpuWrite` on `shadow`.
    gpu_written: bool,
}

/// Pre-aggregated per-list summary built at [`HostList::close`].
#[derive(Default)]
struct ListCopySummary {
    shadows: Vec<ListShadowSummary>,
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Pre-aggregated summary for [`Batch::copy_spans`], built at [`HostList::close`].
    summary: ListCopySummary,
    summary_built: bool,
    uploads: Vec<ID3D12Resource>,
    /// Pooled transient upload buffers (`<= 4 MiB`, `(chunk, bucket_bytes, is_shared)`)
    /// returned to [`UPLOAD_POOL`] when the list resets or drops after GPU completion.
    pooled_uploads: Vec<(Chunk, u64, bool)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    plane_uploads: Vec<(Chunk, u64)>,
    /// Title textures whose upload the list's prelude records if the check at
    /// submission finds it due (`crate::texture::prelude_uploads`).
    prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// In-place [`Shadow`]s kept alive until the list is reset without emitting
    /// no-op `Step::Refresh` entries.
    kept_shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// Holds a pooled transient upload `chunk` (`bucket` bytes) until the list
    /// is reset, then returns it to [`UPLOAD_POOL`].
    fn hold_pooled_upload(&mut self, chunk: Chunk, bucket: u64, shared: bool) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(bucket, Ordering::Relaxed);
        self.upload_bytes += bucket;
        self.pooled_uploads.push((chunk, bucket, shared));
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        let pooled = std::mem::take(&mut self.pooled_uploads);
        let pooled_count = pooled.len() as u64;
        give_upload_bufs(pooled);
        give_chunks(std::mem::take(&mut self.plane_uploads));
        if !self.backs.is_empty()
            && let Some(host) = host_made()
        {
            for (buffer, ..) in self.backs.drain(..) {
                host.recycle_read_back_buffer(buffer);
            }
        }
        ALIVE[6].fetch_sub(self.uploads.len() as u64 + pooled_count, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_none_or(|v| v != "0"))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
#[cfg_attr(not(test), allow(dead_code))]
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// Multi-engine counterpart of [`landable`]: each flight carries its
/// `(engine, fence_value)`, and `completed` holds `[direct_completed, compute_completed]`.
/// Returns the prefix length ahead of the first incomplete flight so flights
/// and their trailing writes/signals always land strictly in submission order.
fn landable_multi(line: &[Option<(two_queues::Engine, u64)>], completed: [u64; 2]) -> usize {
    line.iter()
        .position(|f| f.is_some_and(|(eng, val)| val > completed[eng as usize]))
        .unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
#[cfg(test)]
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Whether a submission whose refreshes change a host copy with one side waits until the
/// flights in the air have landed (`VICTORY_ONE_SIDE_WAIT=1`; off by default; with the write
/// watch asked once per submission, `VICTORY_ASK_ONCE`, the default). (Brought over from the
/// glitch-hunt branch, a5f68ed, 30 Nov.)
///
/// A copy with one side is the memory the card reads: a window in card memory the CPU maps
/// (`VICTORY_WINDOWS_BAR_MB`), a title buffer under `VICTORY_CARD_BUFFERS_MIN_KB`, the views'
/// own copies. Its refresh is a CPU write when the submission is prepared (`Shadow::update`),
/// with no order against the flights ahead of it, which may still read the bytes it replaces; a
/// copy with two sides sends what changed up on the queue, behind them. With the line sync off
/// (`VICTORY_LINE_CARD_SYNC`) the next frame is prepared while the card still draws the one
/// before. Costs a wait for the card in front of every submission that changes such a copy
/// while flights are in the air.
///
/// `2`: only for the submissions in the air that asked for a range the refresh changes, and only
/// until the card has run them (`war_check` notes what each submission's refreshes ask for).
pub(super) fn one_side_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = match std::env::var("VICTORY_ONE_SIDE_WAIT").as_deref().map(str::trim) {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        if level > 0 {
            tracing::info!(level, "refreshes that change a host copy with one side wait for the flights in the air (VICTORY_ONE_SIDE_WAIT)");
        }
        level
    })
}

/// [`one_side_level`] 2: the latest submission in the air that reads what `spans` change in a
/// copy with one side (0: none).
fn one_side_readers(spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) -> u64 {
    spans
        .iter()
        .filter(|(shadow, from, to)| !shadow.in_place() && !shadow.carded() && !shadow.nothing_new(*from, *to - *from))
        .filter_map(|(shadow, from, to)| war_check::reader_in_air(shadow, *from, *to))
        .max()
        .unwrap_or(0)
}

/// Waits (at most 200 ms) until the card has finished submission `number`.
fn wait_finished(number: u64) {
    let began = std::time::Instant::now();
    let _waiting = crate::timeline::span("a refresh waits for a flight that reads its copy");
    while FINISHED.load(Ordering::Acquire) < number && began.elapsed() < std::time::Duration::from_millis(200) {
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
}

/// Whether refreshing `spans` (per copy, the span of a submission's refreshes, title addresses)
/// changes a copy with one side ([`one_side_wait`]).
fn one_side_changed(spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) -> bool {
    spans
        .iter()
        .any(|(shadow, from, to)| !shadow.in_place() && !shadow.carded() && !shadow.nothing_new(*from, *to - *from))
}

/// [`one_side_wait`]'s waits since the start, and their microseconds.
static ONE_SIDE_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts a wait of [`one_side_wait`] that took `took`, said at powers of two and every 1024th.
fn one_side_waited(took: std::time::Duration) {
    let us = took.as_micros() as u64;
    let n = ONE_SIDE_WAITS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let all = ONE_SIDE_WAITS[1].fetch_add(us, Ordering::Relaxed) + us;
    if n.is_power_of_two() || n.is_multiple_of(1024) {
        tracing::info!(
            waits = n,
            ms = all / 1000,
            "submissions waited for flights before a refresh changed a host copy with one side (VICTORY_ONE_SIDE_WAIT)"
        );
    }
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    /// Host queue (`Direct` or `Compute`) this submission ran on.
    engine: two_queues::Engine,
    /// Fence value signalled on `engine`'s fence behind this submission.
    fence: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// Host queue (`Direct` or `Compute`) this flight ran on.
    engine: two_queues::Engine,
    /// The value signalled on `engine`'s fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
}

/// One thing in the line of what waits for the card, in order.
// A flight is far larger than the other variants; boxing it would add an
// allocation per flight on the submission path, so it stays inline.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

/// Ranges of the [`Line`] (in order, joined) that the submitting thread
/// looks at for every submission ([`Host::card_steps`], [`late_blocked`],
/// what a submission's steps find in the air): a clone shares them instead
/// of copying them under the lock the landing thread takes too, and a
/// change copies them first only while such a clone is still held.
#[derive(Clone, Default)]
struct Shared(Option<std::sync::Arc<Vec<(usize, usize)>>>);

impl Shared {
    /// Nothing, until something is joined.
    const NONE: Shared = Shared(None);

    /// [`join_ranges`] with `more`.
    fn join(&mut self, more: impl IntoIterator<Item = (usize, usize)>) {
        match self.0.as_mut().and_then(std::sync::Arc::get_mut) {
            Some(ranges) => join_ranges(ranges, more),
            None => {
                let mut ranges = self.to_vec();
                join_ranges(&mut ranges, more);
                self.0 = Some(std::sync::Arc::new(ranges));
            }
        }
    }

    /// Empty (a clone that is still held keeps what it had).
    fn clear(&mut self) {
        match self.0.as_mut().and_then(std::sync::Arc::get_mut) {
            Some(ranges) => ranges.clear(),
            None => self.0 = None,
        }
    }
}

impl std::ops::Deref for Shared {
    type Target = [(usize, usize)];

    fn deref(&self) -> &[(usize, usize)] {
        self.0.as_deref().map_or(&[], Vec::as_slice)
    }
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Shared,
    /// Title-memory ranges read directly by in-flight `card_steps` lists via
    /// `in_place()` shadows (in order, joined), guarding against CPU WAR writes.
    in_place_reads: Shared,
    /// Host lists in the flights.
    lists: usize,
    /// The last values signalled on `[Direct, Compute]` host fences among flights.
    target: [u64; 2],
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of newly landed flights whose dynamic descriptor tables are
    /// released immediately on `victory-late-wait` ([`release_newly_landed`])
    /// off `victory-relay`, before moving into [`Self::landed`] behind `bury_lag`.
    newly_landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Shared::NONE,
    in_place_reads: Shared::NONE,
    lists: 0,
    target: [0, 0],
    settling: false,
    poke: false,
    newly_landed: Vec::new(),
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies, in_place_reads) = {
        let line = line();
        if line.written.is_empty() && line.in_place_reads.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copied_spans(&line, runs), line.in_place_reads.clone())
    };
    blocked_by(&written, runs, true)
        .or_else(|| card_steps::copied_read(&card_steps::Copies::new(copies), runs).then_some(WHY_READ))
        .or_else(|| card_steps::war_blocked(&in_place_reads, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"));
    on && len <= SMALL && (crate::watch::written_since_taken(src, len) || !crate::watch::landed_lately(src, len, 600))
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// Bitflags for [`HostList::step_kinds`], mirroring the `Step` variants in `Deferred::copies`
/// plus deferred writes, prelude uploads, and texture read-backs.
const STEP_COPY: u16 = 1 << 0;
const STEP_FILL: u16 = 1 << 1;
const STEP_REFRESH: u16 = 1 << 2;
const STEP_RUN: u16 = 1 << 3;
const STEP_HOST: u16 = 1 << 4;
const STEP_GPU_WRITE: u16 = 1 << 5;
const STEP_TEXTURE: u16 = 1 << 6;
const STEP_PLANE: u16 = 1 << 7;
const STEP_PLACED: u16 = 1 << 8;
const STEP_PRELUDE_UPLOAD: u16 = 1 << 9;
const STEP_WRITE: u16 = 1 << 10;
const STEP_TEX_BACK: u16 = 1 << 11;
/// `Deferred::backs` (read-backs into title memory): set with every one,
/// cleared with them (a reset replaces `Deferred` and the kinds together),
/// so what looks at the read-backs of the lists in the air
/// (`card_steps::writers`, under the line's lock) skips the lists without
/// any instead of locking each.
const STEP_READ_BACK: u16 = 1 << 12;
const STEP_ANY_COPY: u16 = STEP_COPY
    | STEP_FILL
    | STEP_REFRESH
    | STEP_RUN
    | STEP_HOST
    | STEP_GPU_WRITE
    | STEP_TEXTURE
    | STEP_PLANE
    | STEP_PLACED;

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    const BLOCKING: u16 = STEP_COPY | STEP_FILL | STEP_TEXTURE | STEP_PLANE | STEP_RUN | STEP_PLACED;
    // Destinations of copies at their place, if a step reads them.
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        if !list.has_steps(BLOCKING) {
            continue;
        }
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if read_blocked(written, src, len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a movie plane", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty() && place::read_by(runs, placed)).then_some(WHY_READ)
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    for list in runs {
        if !list.has_steps(STEP_REFRESH) {
            continue;
        }
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    shadow.writes_pending().then(|| {
                        spans.push((shadow.clone(), *address, *address + *len));
                        spans.len() - 1
                    })
                });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                }
            }
        }
    }
    stale_of(spans)
}

/// Watermark-keyed cache of watched shadow spans already refreshed and proven
/// clean against [`crate::watch::journal_watermark`]. When no watch page in the
/// process was modified since the last refresh (`journal_watermark()` unchanged),
/// [`stale_of`] skips re-scanning covered watched shadows in O(1).
struct StaleCache {
    watermark: u64,
    /// `Arc::as_ptr(shadow) -> (span_start, span_len, clean_from, clean_to)`.
    clean: ByCopy<(u64, u64, usize, usize)>,
}

static STALE_CACHE: OnceLock<Mutex<StaleCache>> = OnceLock::new();

fn stale_cache() -> std::sync::MutexGuard<'static, StaleCache> {
    STALE_CACHE
        .get_or_init(|| {
            Mutex::new(StaleCache {
                watermark: u64::MAX,
                clean: ByCopy::default(),
            })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Records that every watched `(shadow, from, to)` in `spans` finished its
/// submission refresh cleanly at `wm`, provided `journal_watermark()` has not
/// moved since `wm`.
fn note_refreshed_clean(spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)], wm: u64) {
    if spans.is_empty() || crate::watch::journal_watermark() != wm {
        return;
    }
    let mut cache = stale_cache();
    if cache.watermark != wm {
        cache.watermark = wm;
        cache.clean.clear();
    }
    for (shadow, from, to) in spans {
        if !shadow.is_watched_any() || *from >= *to {
            continue;
        }
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let (s_start, s_len) = shadow.span();
        match cache.clean.get_mut(&key) {
            Some(entry) if entry.0 == s_start && entry.1 == s_len => {
                if *from <= entry.3 && entry.2 <= *to {
                    entry.2 = entry.2.min(*from);
                    entry.3 = entry.3.max(*to);
                } else {
                    entry.2 = *from;
                    entry.3 = *to;
                }
            }
            _ => {
                cache.clean.insert(key, (s_start, s_len, *from, *to));
            }
        }
    }
}

/// Of `spans` (a copy shaders may be writing, and the span of what a
/// submission refreshes of it), those [`stale_under_flights`] answers.
fn stale_of(
    mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    if spans.is_empty() {
        return spans;
    }
    let wm = crate::watch::journal_watermark();
    {
        let mut cache = stale_cache();
        if cache.watermark != wm {
            cache.watermark = wm;
            cache.clean.clear();
        } else if !cache.clean.is_empty() {
            spans.retain(|(shadow, from, to)| {
                if !shadow.is_watched_any() {
                    return true;
                }
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let (s_start, s_len) = shadow.span();
                !cache
                    .clean
                    .get(&key)
                    .is_some_and(|e| e.0 == s_start && e.1 == s_len && e.2 <= *from && *to <= e.3)
            });
            if spans.is_empty() {
                return spans;
            }
        }
    }
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (parts, lists) = *MOST.get_or_init(|| (of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1), of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    (parts, lists)
}

/// Whether joined submission parts (`VICTORY_JOIN_PARTS > 1`) are coalesced
/// into a single `ExecuteCommandLists` call (`VICTORY_COALESCE_CUTS=0` to
/// disable; auto-disabled under `VICTORY_D3D12_DEBUG=1` so the debug layer's
/// strict legacy buffer-decay validation stays clean).
fn coalesce_cuts(host: &Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let debug = host.messages.is_some()
        || (cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG"));
    !debug && *ON.get_or_init(|| std::env::var_os("VICTORY_COALESCE_CUTS").is_none_or(|v| v != "0"))
}

/// Since the last frame line: joined-part cuts elided (disjoint buffers),
/// replaced by a pre-recorded joint barrier, or kept as separate submits
/// (pool exhausted or duplicate command list pointer).
static COALESCED_CUTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn coalesce_cuts_line(frames: f64) {
    let [elided, joint, kept] =
        [0, 1, 2].map(|i| COALESCED_CUTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if elided + joint + kept > 0.0 {
        tracing::info!(
            "joined-part cuts per frame (VICTORY_COALESCE_CUTS=0: separate submits): \
             {elided:.1} elided (disjoint buffers), {joint:.1} replaced with joint barrier, \
             {kept:.2} kept as separate submits"
        );
    }
}

/// Chunk size in bytes for 2-slot pipelined copy-queue relay fetches
/// (`VICTORY_RELAY_CHUNK_MB`, default `1` MiB; `0` disables chunking).
fn relay_chunk_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| parse_relay_chunk_bytes(std::env::var("VICTORY_RELAY_CHUNK_MB").ok().as_deref()))
}

fn parse_relay_chunk_bytes(setting: Option<&str>) -> u64 {
    let mb = setting
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(1);
    if mb == 0 { 0 } else { mb.clamp(1, 64) << 20 }
}

/// Merges the title-memory ranges written by `lists` (shader writes,
/// bottom-of-pipe writes, and read-backs) into sorted, coalesced `acc`.
pub(crate) fn written_ranges_of(lists: &[&HostList], acc: &mut Vec<(usize, usize)>) {
    let mut more: Vec<(usize, usize)> = Vec::new();
    for list in lists {
        let deferred = list.deferred();
        if list.has_steps(STEP_GPU_WRITE) {
            for step in &deferred.copies {
                if let Step::GpuWrite(_, address, len) = step {
                    more.push((*address, *address + *len));
                }
            }
        }
        more.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        more.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
    }
    if !more.is_empty() {
        join_ranges(acc, more);
    }
}

/// Like [`joinable`], using pre-accumulated sorted, coalesced `written` ranges
/// from earlier parts so joining `P` parts stays `O(P)` instead of `O(P²)`.
pub(crate) fn joinable_with_written(written: &[(usize, usize)], next: &[&HostList]) -> bool {
    if next.iter().any(|l| l.has_steps(STEP_COPY | STEP_RUN)) {
        return false;
    }
    blocked_by(written, next, false).is_none()
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
#[allow(dead_code)]
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    if next.iter().any(|l| l.has_steps(STEP_COPY | STEP_RUN)) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut joined = Vec::new();
    written_ranges_of(&ahead, &mut joined);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// The number of the flight in the air whose bottom-of-pipe write meets
/// `wait` ([`late_met_known`]), for `two_queues`: the part behind the wait
/// goes to the card behind that flight, on the one queue; on a queue of its
/// own it would have to wait for it. `None`: memory meets it now, the
/// flight is being landed (the card has run it), or no flight's write does.
pub(crate) fn late_met_by(wait: &crate::list::ValueWait) -> Option<u64> {
    if !late() || wait.met() {
        return None;
    }
    let (address, bytes) = wait.place();
    let line = line();
    let mut flight = None;
    for item in &line.line {
        match item {
            Late::Run(f) => flight = Some(f.number),
            Late::Write(at, crate::queue::Written::Value(v), n) if *at == address && *n >= bytes && wait.holds_for(*v) => {
                return flight;
            }
            _ => {}
        }
    }
    None
}

/// Tiles were mapped on `queue`: counted for `two_queues` if it is the
/// host's direct queue.
pub(crate) fn tiles_mapped_on(queue: &ID3D12CommandQueue) {
    if two_queues::on() && host().is_some_and(|h| h.queue.as_raw() == queue.as_raw()) {
        two_queues::tiles_mapped();
    }
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Whether a fence the title blocks on waits, with the relay, only until it has its value
/// (`VICTORY_FENCE_WAIT_OWN=1`; off by default: until everything in the air has landed).
fn fence_wait_own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FENCE_WAIT_OWN").is_some_and(|v| v == "1");
        if on {
            tracing::info!("a fence the title blocks on waits only for the flight that signals it (VICTORY_FENCE_WAIT_OWN=1)");
        }
        on
    })
}

/// [`settle_for_fence`]; with the relay and [`fence_wait_own`] only until `reached` says the
/// fence has its value. The relay sets fence signals in order, after the flights before them
/// have landed (their shaders' writes in title memory), and tells waiters after each landing:
/// flights sent after the signal are not waited for.
pub(crate) fn settle_for_fence_until(reached: impl Fn() -> bool) {
    if !late() {
        return;
    }
    if !(relay() && fence_wait_own()) {
        settle_now(WHY_FENCE);
        return;
    }
    relay_wait(WHY_FENCE, |line| reached() || (line.line.is_empty() && !line.settling));
}

/// Whether a list that finds no free dynamic descriptor slots gives back
/// the tables of lists that have run itself, before and after waiting for
/// what is in the air, instead of leaving them to the helper
/// ([`release_landed_tables`]; `VICTORY_RECLAIM_TABLES=0`: not).
pub(crate) fn reclaim_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_RECLAIM_TABLES").is_none_or(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    if on {
        return !reclaim_switched_off();
    }
    on
}

/// A test switch of diagnostics builds: while the file `VICTORY_RECLAIM_SWITCH`
/// names exists, [`reclaim_tables`] is off (looked at once a second; each
/// change logged), so both ways are measured in one run at one place.
#[cfg(feature = "diagnostics")]
fn reclaim_switched_off() -> bool {
    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LOOKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_RECLAIM_SWITCH").map(Into::into)) else {
        return false;
    };
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1000;
    let last = LOOKED.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 1000
        && LOOKED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let off = path.exists();
        if OFF.swap(off, Ordering::Relaxed) != off {
            tracing::info!(off, "reclaim switch: landed tables given back by the list that finds no slots: {}", if off { "OFF" } else { "ON" });
        }
    }
    OFF.load(Ordering::Relaxed)
}

/// Landings the relay has done ([`relay`]), for [`settle_some_for_tables`].
static LANDINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a list that finds no free dynamic descriptor slots waits for
/// the next landing at a time ([`settle_some_for_tables`]) instead of for
/// everything in the air (`VICTORY_TABLES_SETTLE_SOME=0`: everything). By
/// the trees beside the deck the recording threads waited for the card
/// 16-17 ms a frame in 1.3-1.5 such settles (steer-22; on the deck none).
pub(crate) fn tables_settle_some() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_TABLES_SETTLE_SOME").is_none_or(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    if on {
        return !settle_some_switched_off();
    }
    on && relay()
}

/// A test switch of diagnostics builds: while the file
/// `VICTORY_SETTLE_SOME_SWITCH` names exists, [`tables_settle_some`] is off
/// (looked at once a second; each change logged).
#[cfg(feature = "diagnostics")]
fn settle_some_switched_off() -> bool {
    use std::sync::atomic::AtomicBool;
    static PATH: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LOOKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static OFF: AtomicBool = AtomicBool::new(false);
    if !relay() {
        return true;
    }
    let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_SETTLE_SOME_SWITCH").map(Into::into)) else {
        return false;
    };
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1000;
    let last = LOOKED.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 1000 && LOOKED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let off = path.exists();
        if OFF.swap(off, Ordering::Relaxed) != off {
            tracing::info!(off, "settle-some switch: a list without dynamic slots waits for the next landing, not all: {}", if off { "OFF" } else { "ON" });
        }
    }
    OFF.load(Ordering::Relaxed)
}

/// For a recording thread that found no free dynamic descriptor slots
/// ([`tables_settle_some`], with the relay): waits until the relay has
/// landed flights once more, or nothing is in the air, instead of for
/// everything in the air; the submitting thread is not held meanwhile.
/// Whether anything is still in the air.
pub(crate) fn settle_some_for_tables() -> bool {
    if !late() {
        return false;
    }
    let seen = LANDINGS.load(Ordering::Acquire);
    relay_wait(WHY_FENCE, |line| (line.line.is_empty() && !line.settling) || LANDINGS.load(Ordering::Acquire) != seen);
    let line = line();
    !(line.line.is_empty() && !line.settling)
}

/// How many flights are in the air now (for [`settle_some_for_tables`]'s
/// callers: they wait for no more landings than that).
pub(crate) fn flights_in_air() -> usize {
    line().line.iter().filter(|item| matches!(item, Late::Run(_))).count()
}

/// Gives back now the dynamic descriptor slots of flights that landed and
/// wait for the helper to do it ([`release_newly_landed`]): whether there
/// were any. For a recording thread that found no free slots; it holds no
/// lock these take (the line's, the heaps', the pool's).
pub(crate) fn release_landed_tables() -> bool {
    release_newly_landed()
}

/// Releases dynamic descriptor tables on newly landed flights off
/// `victory-relay` immediately (without waiting for `bury_lag`) and moves
/// them into `line.landed` for delayed allocator/list recycling: whether
/// there were any.
fn release_newly_landed() -> bool {
    let mut batch = {
        let mut line = line();
        if line.newly_landed.is_empty() {
            return false;
        }
        std::mem::take(&mut line.newly_landed)
    };
    for (lists, _) in &mut batch {
        for detached in lists {
            detached.release_tables();
        }
    }
    line().landed.extend(batch);
    true
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    release_newly_landed();
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

#[cfg(test)]
#[test]
fn host_fence_completion_rejects_removed_device() {
    assert!(!fence_reached(u64::MAX, 1));
    assert!(!fence_reached(6, 7));
    assert!(fence_reached(7, 7));
    assert!(fence_reached(8, 7));
}

/// Whether a fence's completed value shows `target` run. `u64::MAX` is not
/// a value the card reaches: it is what `GetCompletedValue` answers when the
/// device is gone.
fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

/// Waits for `target` on `fence` and reports what went wrong instead of
/// carrying on: a failed wait used to fall through to the landing step with
/// nothing run, settling flights off an unsent fence value, and a lost
/// device (a completed value of `u64::MAX`) made every wait pass at once.
///
/// # Safety
///
/// `event` is the calling thread's own, never closed while it waits.
unsafe fn wait_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &str) {
    // SAFETY: the caller's fence and event, alive for the whole wait.
    if let Err(e) = unsafe { fence.SetEventOnCompletion(target, event) } {
        fail(format_args!(
            "{context}: SetEventOnCompletion({target}) failed: {e}"
        ));
    }
    let status = unsafe { WaitForSingleObject(event, INFINITE) };
    if status != WAIT_OBJECT_0 {
        fail(format_args!("{context}: fence wait failed: {status:?}"));
    }
    let completed = unsafe { fence.GetCompletedValue() };
    if !fence_reached(completed, target) {
        fail(format_args!(
            "{context}: fence {completed} did not reach {target}"
        ));
    }
}

/// Waits for `fence` to reach `target` with a user-mode fast path and a short
/// adaptive spin (up to 80 µs, checking `Instant::now()` every 32 iterations)
/// so short CopyQueue PCIe DMAs (~32 µs for 0.8 MB) avoid 150-250 µs OS
/// kernel-event interrupt latency. Detects device removal (`u64::MAX`).
///
/// # Safety
/// `event` belongs to the calling thread and stays valid through the wait.
unsafe fn wait_slot(fence: &ID3D12Fence, event: HANDLE, target: u64) -> windows::core::Result<()> {
    // SAFETY: caller's fence and event.
    unsafe {
        let completed = fence.GetCompletedValue();
        if completed == u64::MAX {
            fail(format_args!(
                "host GPU device removed during relay copy-queue wait (target {target})"
            ));
        }
        if completed >= target {
            return Ok(());
        }
        const SPIN_BUDGET: std::time::Duration = std::time::Duration::from_micros(80);
        let spin_start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            std::hint::spin_loop();
            let cur = fence.GetCompletedValue();
            if cur == u64::MAX {
                fail(format_args!(
                    "host GPU device removed during relay copy-queue wait (target {target})"
                ));
            }
            if cur >= target {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(32) && spin_start.elapsed() >= SPIN_BUDGET {
                break;
            }
        }
        fence.SetEventOnCompletion(target, event)?;
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(None);
        let status = WaitForSingleObject(event, INFINITE);
        if status != WAIT_OBJECT_0 {
            fail(format_args!(
                "relay copy-queue fence wait failed: {status:?} (target {target})"
            ));
        }
        let after = fence.GetCompletedValue();
        if !fence_reached(after, target) {
            fail(format_args!(
                "host GPU device removed during relay copy-queue wait (completed {after}, target {target})"
            ));
        }
    }
    Ok(())
}

/// Whether [`late_helper`] (`victory-late-wait`) is running and handling
/// deferred [`bury`] drops off `victory-relay`.
static LATE_HELPER_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke || !line.newly_landed.is_empty() {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: releasing landed tables");
            release_newly_landed();
            helping.next("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            // Drop retired COM objects / shadows off `victory-relay` so landing
            // wakes waiters and proceeds to the next flight immediately.
            let finished = FINISHED.load(Ordering::Acquire);
            if finished > 0 {
                helping.next("helper: burying retired objects");
                bury(finished);
            }
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(Some(target[0].max(target[1])));
        // SAFETY: our fences and event.
        unsafe {
            if target[0] > 0 {
                wait_host_fence(&host.fence, target[0], event, "late helper");
            }
            if target[1] > 0
                && let Some(cf) = host.compute_fence.as_ref()
            {
                wait_host_fence(cf, target[1], event, "late helper (compute)");
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        match std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            Ok(_) => LATE_HELPER_RUNNING.store(true, Ordering::Release),
            Err(e) => tracing::warn!(
                error = %e,
                "no thread to settle submissions sent ahead: they are settled by the calls that follow"
            ),
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// One ping-pong command-list + staging-buffer slot for [`RelayFetch`].
struct FetchSlot {
    list: Prelude,
    /// Staging buffer (`shared_buffer`, WB L0), mapped ptr, size in bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Fence value last signalled on this slot (0 = idle).
    fence_value: u64,
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): up to two ping-pong copy-queue slots (slot 0 serves direct-queue
/// and small single-shot fetches; slots [0, 1] pipeline large chunked copy-queue
/// landings), a fence and an event of its own (the host's are behind the
/// submission lock).
struct RelayFetch {
    slots: [Option<FetchSlot>; 2],
    /// With [`relay_copy`]: the card's copy queue, which `slots` are for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<(two_queues::Engine, u64)>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some((flight.engine, flight.fence)),
                        _ => None,
                    })
                    .collect();
                // SAFETY: plain fence queries.
                let completed = unsafe {
                    [
                        host.fence.GetCompletedValue(),
                        host.compute_fence.as_ref().map_or(u64::MAX, |f| f.GetCompletedValue()),
                    ]
                };
                let n = landable_multi(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or((two_queues::Engine::Direct, 0)));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err((eng, target)) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence for `eng` and this thread's event.
                unsafe { wait_host_fence(host.fence_of(eng), target, event, "relay") };
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            let pending_notes: Mutex<land::PendingNotes> = Mutex::new(land::PendingNotes::default());
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for &p in &order[jobs[j].clone()] {
                    let (i, at, n) = pieces[p];
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                }
                if !notes.is_empty() {
                    notes.drain_into(&mut pending_notes.lock().unwrap_or_else(|e| e.into_inner()));
                }
                land::spent(land::stat::BACK_ALL, working);
            });
            // SAFETY: `self.work` still holds every `Arc<Shadow>` referenced in `pending_notes`.
            unsafe { pending_notes.into_inner().unwrap_or_else(|e| e.into_inner()).flush() };
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if send::own() {
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out              of what shaders wrote; {:.2} copies into textures out of what shaders wrote; {:.1} out of title memory in place, read by the card \
             (VICTORY_PLACED_FROM_IN_PLACE {}); {:.1} into it, left to submission",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
            t[4],
            if place::from_in_place() { "on" } else { "off" },
            t[5],
        );
    }
    card_steps::log(frames);
    crate::port::log(frames);
    crate::picked::log(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

pub(crate) mod aside;
pub(crate) mod awake;
mod card_steps;
#[cfg(feature = "diagnostics")]
pub(crate) mod indirects;
mod font;
mod menu;
mod panel;
mod place;
mod send;
mod stale_fills;
mod war_check;
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod two_queues;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    for back in &list.deferred().texture_backs {
        crate::texback::land(back);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new Direct host list, open for recording (non-elidable, for internal
    /// host helpers and raw command-list callers).
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.new_list_inner(false, false)
    }

    /// A new title host list, open for recording; creates a
    /// `D3D12_COMMAND_LIST_TYPE_COMPUTE` list when `compute && two_queues::real()`
    /// and the host async compute queue is available, else `DIRECT`. Eligible
    /// for empty-list elision (`VICTORY_ELIDE_EMPTY`).
    pub(crate) fn new_list_typed(&self, compute: bool) -> windows::core::Result<HostList> {
        self.new_list_inner(compute, true)
    }

    fn new_list_inner(&self, compute: bool, elidable: bool) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list_typed(compute, elidable);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed Direct list for one-off internal callers (e.g. `upcheck`).
    fn make_prelude(&self) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        self.make_prelude_cached(false)
            .map(|(allocator, list, _, _, _)| (allocator, list))
    }

    /// An allocator, a closed list, its pre-cast base [`ID3D12CommandList`],
    /// its pre-cast `Option<ID3D12GraphicsCommandList7>`, and its `compute` flag
    /// for a prelude or card pass (avoids per-call `list.cast()` COM QI).
    fn make_prelude_cached(&self, compute: bool) -> Option<Prelude> {
        let compute = compute && two_queues::real() && self.has_compute();
        let kind = if compute {
            D3D12_COMMAND_LIST_TYPE_COMPUTE
        } else {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        };
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, kind, &allocator, None)?;
                list.Close()?;
                let cmd: ID3D12CommandList = list.cast()?;
                let list7: Option<ID3D12GraphicsCommandList7> = list.cast().ok();
                Ok((allocator, list, cmd, list7, compute))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => {
                PRELUDES_ALIVE.fetch_add(1, Ordering::Relaxed);
                Some(prelude)
            }
            Err(e) => {
                tracing::warn!(error = %e, compute, "no host list for a prelude");
                None
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn make_list(&self) -> windows::core::Result<HostList> {
        self.make_list_typed(false, false)
    }

    fn make_list_typed(&self, compute: bool, elidable: bool) -> windows::core::Result<HostList> {
        let compute = compute && two_queues::real() && self.has_compute();
        let kind = if compute {
            D3D12_COMMAND_LIST_TYPE_COMPUTE
        } else {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        };
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, kind, &allocator, None)?;
            let cmd_list: ID3D12CommandList = list.cast()?;
            let list2: Option<ID3D12GraphicsCommandList2> = list.cast().ok();
            let list6: Option<ID3D12GraphicsCommandList6> = list.cast().ok();
            let list7: Option<ID3D12GraphicsCommandList7> = list.cast().ok();
            let prelude = Mutex::new(None);
            if !lazy_prelude() {
                *prelude.lock().unwrap_or_else(|e| e.into_inner()) =
                    self.make_prelude_cached(compute).map(|p| (p, now_ms()));
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            let enhanced_barriers = self.enhanced_barriers && list7.is_some();
            Ok(HostList {
                allocator: Mutex::new((allocator, now_ms())),
                list,
                cmd_list,
                list2,
                list6,
                list7,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                has_states: std::sync::atomic::AtomicBool::new(false),
                twins: Mutex::default(),
                has_twins: std::sync::atomic::AtomicBool::new(false),
                compute_twins: Mutex::default(),
                has_compute_twins: std::sync::atomic::AtomicBool::new(false),
                has_writing_twin: std::sync::atomic::AtomicBool::new(false),
                compute,
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                place_between: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_list_epoch()),
                gpu_epoch: std::sync::atomic::AtomicU64::new(0),
                enhanced_barriers,
                uav_dirty_matrix: std::sync::atomic::AtomicU64::new(if compute {
                    UAV_MATRIX_COMPUTE_DIRTY
                } else {
                    UAV_MATRIX_ALL_DIRTY
                }),
                shadow_write_seq: std::sync::atomic::AtomicU64::new(0),
                shadow_writes: Mutex::default(),
                has_pending_barriers: std::sync::atomic::AtomicBool::new(false),
                pending_barriers: Mutex::default(),
                copy_phase_active: std::sync::atomic::AtomicBool::new(false),
                copy_phase: Mutex::default(),
                title_calls: std::sync::atomic::AtomicU64::new(0),
                step_kinds: std::sync::atomic::AtomicU16::new(0),
                indirect_run: Mutex::default(),
                holding: std::sync::atomic::AtomicBool::new(false),
                upscale: std::sync::atomic::AtomicU64::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                left_open: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
                elidable,
                gpu_cmds: std::sync::atomic::AtomicBool::new(false),
                d3d_cmds: std::sync::atomic::AtomicBool::new(false),
                elided_open: std::sync::atomic::AtomicBool::new(false),
                bound_heaps: [const { std::sync::atomic::AtomicUsize::new(0) }; 2],
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send. Reuses
    /// the host's primary `[Direct, Compute]` fences directly (zero extra fence
    /// creation or duplicate `Signal`s).
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                Some(CardClock {
                    direct_fence: self.fence.clone(),
                    compute_fence: self.compute_fence.clone(),
                    state: Mutex::new(([0, 0], None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to `engine`'s queue with primary fence value
    /// `fence_val`: updates [`CARD_TARGET`] and [`CardClock`] with ZERO extra
    /// `queue.Signal` calls, and closes any idle stretch of the card
    /// ([`CARD_CLOCK_US`]).
    fn card_sent(&self, engine: two_queues::Engine, fence_val: u64) {
        let slot = engine as usize;
        if fence_val > 0 {
            CARD_TARGET[slot].fetch_max(fence_val, Ordering::Release);
        }
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if fence_val > state.0[slot] {
            state.0[slot] = fence_val;
        }
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_batch(&self) -> windows::core::Result<CardBatch> {
        use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let source = card_compare_source(CARD_BATCH_COMPARE, card_hash_loads());
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: source and entry/target strings live through the call; out pointers are ours.
        let compiled = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card batch compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            let msg = errors
                .as_ref()
                .map(|b| {
                    // SAFETY: the error blob's own bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                    };
                    String::from_utf8_lossy(bytes).into_owned()
                })
                .unwrap_or_default();
            tracing::warn!(error = %e, fxc = %msg.trim(), "CARD_BATCH_COMPARE compile failed");
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        const ITEMS_BYTES: u64 = CARD_BATCH_ITEMS as u64 * CARD_BATCH_ITEM_BYTES;
        let (items_buf, items_ptr) = self.upload_buffer(ITEMS_BYTES).ok_or_else(windows::core::Error::empty)?;
        name(&items_buf, || "card batch compare work items".into());
        // SAFETY: the compiled bytecode and descriptor heap belong to our device.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            let cpu_heap: ID3D12DescriptorHeap = self.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: CARD_BATCH_DESCS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })?;
            let cpu_heap_start = cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let desc_heap: ID3D12DescriptorHeap = self.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: CARD_BATCH_DESCS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let desc_cpu = desc_heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let desc_gpu = desc_heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let desc_step = self.device.GetDescriptorHandleIncrementSize(kind);
            Ok(CardBatch {
                root,
                pso,
                items: (items_buf, items_ptr as usize, ITEMS_BYTES),
                _cpu_heap: cpu_heap,
                cpu_heap_start,
                desc_heap,
                desc_cpu,
                desc_gpu,
                desc_step,
                shared_tail: None,
                items_taken: 0,
                desc_taken: 0,
                free_descs: Vec::new(),
            })
        }
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let source = card_compare_source(CARD_COMPARE, card_hash_loads());
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = |compute: bool| self.make_prelude_cached(compute).ok_or_else(windows::core::Error::empty);
        // A megabyte of results per engine (`[Direct, Compute]`): 262,144 pieces,
        // 16 GB of declared ranges in one submission. Created in `COMMON` so
        // `Dispatch` implicitly promotes to `UNORDERED_ACCESS`, `check` emits
        // ONE narrow Enhanced buffer barrier (`CS/UAV -> COPY/COPY_SOURCE`)
        // before `CopyBufferRegion`, and the buffer implicitly decays back to
        // `COMMON` at the `ExecuteCommandLists` boundary. (Not with
        // `card_results_mapped`, below: no barrier, no copy.)
        const RESULTS: u64 = 1 << 20;
        // With `card_results_mapped`: one buffer in PC memory, mapped, that
        // the compare stores into and the CPU reads (`results_mapped`).
        let make_differs = |tag: &str| -> windows::core::Result<(ID3D12Resource, (ID3D12Resource, usize, u64), bool)> {
            if card_results_mapped() {
                if let Some((buffer, data)) = self.shared_buffer_private(RESULTS) {
                    name(&buffer, || format!("card compare results (mapped, {tag})"));
                    return Ok((buffer.clone(), (buffer, data as usize, RESULTS), true));
                }
                tracing::warn!(tag, "no mapped buffer for the card compare's results: they are copied back (VICTORY_CARD_RESULTS_MAPPED)");
            }
            let gpu = self
                .uav_buffer_in_state(RESULTS, D3D12_RESOURCE_STATE_COMMON)
                .ok_or_else(windows::core::Error::empty)?;
            name(&gpu, || format!("card compare results (gpu, {tag})"));
            let rb = self.read_back_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
            name(&rb, || format!("card compare results (readback, {tag})"));
            let mut rb_ptr = std::ptr::null_mut();
            // SAFETY: persistent CPU read mapping of our own readback buffer.
            unsafe { rb.Map(0, None, Some(&mut rb_ptr))? };
            Ok((gpu, (rb, rb_ptr as usize, RESULTS), false))
        };
        let (differs_gpu0, differs_cpu0, mapped0) = make_differs("direct")?;
        let (differs_gpu1, differs_cpu1, mapped1) = make_differs("compute")?;
        tracing::info!(
            mapped = mapped0 && mapped1,
            loads = card_hash_loads(),
            "card compare: results stored straight into mapped PC memory, no barrier and copy behind each compare \
             (VICTORY_CARD_RESULTS_MAPPED=0: copied back as before); loads at once per hash thread (VICTORY_CARD_HASH_LOADS)"
        );
        // SAFETY: plain fence creation on our device.
        let fetch_fence: ID3D12Fence = unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        let batch = if card_batch_on() {
            match self.make_card_batch() {
                Ok(b) => Some(b),
                Err(e) => {
                    tracing::warn!(error = %e, "batched card compare could not be made; falling back to per-span passes");
                    None
                }
            }
        } else {
            None
        };
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            Ok(CardWork {
                sync: [vec![list(false)?], Vec::new()],
                check: [vec![list(false)?], Vec::new()],
                fetch: list(false)?,
                fetch_fence,
                fetch_sent: 0,
                root,
                pso,
                differs_gpu: [differs_gpu0, differs_gpu1],
                differs_cpu: [differs_cpu0, differs_cpu1],
                results_mapped: [mapped0, mapped1],
                fetched: None,
                taken: [0, 0],
                out: [0, 0],
                batch,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
        engine: two_queues::Engine,
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        let eng = engine as usize;
        let compute = engine == two_queues::Engine::Compute;
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let mut declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // With the relay: assign a strictly increasing send number under the
        // submission lock, but hold `QUEUE_ORDER` only around `ExecuteCommandLists`
        // so `relay_card_back` is never stalled behind `card_dirty` or `send::take`.
        static NEXT_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let sent_as = if relay() { NEXT_SEND.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            if sent_as != 0 {
                let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                *order = (*order).max(sent_as);
            }
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // The bytes as they are now, whatever later submissions put there:
        // first, so that with `send::async_take` the kept threads copy them
        // while this thread plans and records below (waited for in
        // `Host::submit`, before a CPU side is written again). Nothing here
        // writes the ranges taken. (Declared after `dirty`: dropped before
        // the copies it reads from.)
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() && !dirty.is_empty() { send::take(self, &dirty) } else { None };
        taking.end();
        if let Some(batch) = work.batch.as_mut() {
            batch.refresh_shared_tail(&self.device);
        }
        // Allocate each written/looked shadow's `before` hash buffer lazily in
        // persistent `UNORDERED_ACCESS` (never transitioned to/from `COMMON`);
        // `card_make_before` initializes every piece bit in `hash_stale` to 1
        // instead of hashing the entire buffer upfront.
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            shadow.card_make_before(|size| {
                let before = self.uav_buffer_in_state(
                    crate::shadow::card_hash_bytes(size),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            });
        }
        // Mark dirty uploaded ranges stale instead of eagerly hashing pieces
        // that this submission will not write or compare.
        for (shadow, ranges) in &dirty {
            shadow.card_mark_hash_stale(ranges);
        }
        // Plan the compare passes first so `sync` hashes only stale pieces that
        // intersect THIS submission's declared/looked spans.
        let check_start = work.taken[eng];
        let mut at = check_start;
        let differs_bytes = work.differs_cpu[eng].2;
        let mut plan_ranges: Vec<CardRange> = Vec::new();
        let mut check_passes: Vec<(Arc<crate::shadow::Shadow>, crate::shadow::CardSpan, u32, u32)> = Vec::new();
        for (shadow, ranges) in &mut declared {
            // (In place: the copy is this function's own.)
            ranges.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for &(from, to) in ranges.iter() {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            let mut shadow_declared: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
            let mut shadow_spans: Vec<crate::shadow::CardSpan> = Vec::with_capacity(spans.len());
            for (from, to) in spans {
                if let Some(span) = shadow.card_span(from, to) {
                    shadow_declared.push((from, to));
                    shadow_spans.push(span);
                }
            }
            let mode = if flown { 2 } else { 1 };
            for (merged, group) in coalesce_card_spans(&shadow_spans) {
                let compared = twin && u64::from(at + merged.pieces) * 4 <= differs_bytes;
                let base_at = at;
                if compared {
                    at += merged.pieces;
                    check_passes.push((shadow.clone(), merged, base_at, mode));
                } else if twin {
                    // Rare `differs` overflow: `check` will not update `hashes` for
                    // this declared write, so mark its pieces stale for future compares.
                    shadow.card_mark_hash_stale(&[(merged.from as usize, merged.to as usize)]);
                }
                for idx in group {
                    let span = shadow_spans[idx];
                    let r_at = if compared { base_at + (span.first - merged.first) } else { 0 };
                    plan_ranges.push(CardRange {
                        shadow: shadow.clone(),
                        declared: shadow_declared[idx],
                        span,
                        at: r_at,
                        compared,
                        picked: false,
                    });
                }
            }
        }
        if !looked.is_empty() {
            let mut by_shadow: Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
            for r in &looked {
                let (shadow, from, len) = (&r.0, r.1, r.2);
                match by_shadow.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    Some((_, rs)) => rs.push((from, from + len)),
                    None => by_shadow.push((shadow.clone(), vec![(from, from + len)])),
                }
            }
            for (shadow, mut ranges) in by_shadow {
                let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
                if !twin {
                    continue;
                }
                ranges.sort_unstable();
                let mut shadow_declared = Vec::with_capacity(ranges.len());
                let mut shadow_spans = Vec::with_capacity(ranges.len());
                for (from, to) in ranges {
                    if let Some(span) = shadow.card_span(from, to) {
                        shadow_declared.push((from, to));
                        shadow_spans.push(span);
                    }
                }
                for (merged, group) in coalesce_card_spans(&shadow_spans) {
                    if u64::from(at + merged.pieces) * 4 > differs_bytes {
                        continue;
                    }
                    let base_at = at;
                    at += merged.pieces;
                    // (What is only looked at keeps its hashes: what changed
                    // there is the next declared range's to land.)
                    check_passes.push((shadow.clone(), merged, base_at, 1));
                    for idx in group {
                        let span = shadow_spans[idx];
                        plan_ranges.push(CardRange {
                            shadow: shadow.clone(),
                            declared: shadow_declared[idx],
                            span,
                            at: base_at + (span.first - merged.first),
                            compared: true,
                            picked: true,
                        });
                    }
                }
            }
        }
        work.taken[eng] = at;

        // Collect unique shadows in `check_passes` and atomically take only
        // their stale pieces intersecting this submission's compare spans.
        let mut check_spans_by_shadow: Vec<(Arc<crate::shadow::Shadow>, Vec<(u32, u32)>)> = Vec::new();
        let mut check_shadow_idx: ByCopy<usize> = ByCopy::default();
        for (shadow, span, ..) in &check_passes {
            let key = Arc::as_ptr(shadow) as usize;
            let idx = *check_shadow_idx.entry(key).or_insert_with(|| {
                check_spans_by_shadow.push((shadow.clone(), Vec::new()));
                check_spans_by_shadow.len() - 1
            });
            check_spans_by_shadow[idx].1.push((span.first, span.pieces));
        }
        let mut sync_hashes: Vec<(Arc<crate::shadow::Shadow>, Vec<u32>)> = Vec::new();
        let mut hashed_in_sync: ByCopy<()> = ByCopy::default();
        for (shadow, spans) in check_spans_by_shadow {
            let stale = shadow.card_take_stale_pieces(&spans);
            if !stale.is_empty() {
                hashed_in_sync.insert(Arc::as_ptr(&shadow) as usize, ());
                sync_hashes.push((shadow, stale));
            }
        }

        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut sync_cmd: Option<ID3D12CommandList> = None;
        let mut looks = None;
        if let Some(batch) = work.batch.as_mut() {
            batch.reclaim_free_descs();
        }
        let need_sync = !dirty.is_empty() || !sync_hashes.is_empty();
        if need_sync {
            let Some(sync) = work.sync[eng].pop().or_else(|| self.make_prelude_cached(compute)) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list, sync_cmd_list, _, _) = &sync;
            let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            let common = D3D12_RESOURCE_STATE_COMMON;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if !dirty.is_empty() && upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one merged barrier call, then every
                    // hash pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut pre_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                    let mut transitioned: Vec<*mut std::ffi::c_void> = Vec::new();
                    let mut states: Vec<Option<D3D12_RESOURCE_STATES>> = if let Some(own) = &own {
                        own.record(
                            self,
                            list,
                            &dirty,
                            |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            |shadow| hashed_in_sync.contains_key(&(std::ptr::from_ref(shadow) as usize)),
                        )
                    } else {
                        Vec::with_capacity(dirty.len())
                    };
                    for (shadow, ranges) in &dirty {
                        let Some((staging, _, _)) = shadow.card_sides() else {
                            if own.is_none() {
                                states.push(None);
                            }
                            continue;
                        };
                        if own.is_none() {
                            for &(a, b) in ranges.iter() {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if own.is_none() {
                            let mut state = (looks.as_ref().is_some_and(|l| l.hold(shadow)) || !ranges.is_empty())
                                .then_some(D3D12_RESOURCE_STATE_COPY_DEST);
                            if state.is_some() && hashed_in_sync.contains_key(&(Arc::as_ptr(shadow) as usize)) {
                                let raw = shadow.buffer.as_raw();
                                if !transitioned.contains(&raw) {
                                    transitioned.push(raw);
                                    pre_barriers.push(transition(
                                        &shadow.buffer,
                                        D3D12_RESOURCE_STATE_COPY_DEST,
                                        read,
                                    ));
                                }
                                state = Some(read);
                            }
                            states.push(state);
                        }
                    }
                    let mut non_dirty_hashed: Vec<&ID3D12Resource> = Vec::new();
                    if !sync_hashes.is_empty() {
                        let mut dirty_index: ByCopy<usize> = ByCopy::default();
                        for (idx, (shadow, _)) in dirty.iter().enumerate() {
                            dirty_index.insert(Arc::as_ptr(shadow) as usize, idx);
                        }
                        pre_barriers.reserve(sync_hashes.len() * 2);
                        for (shadow, _) in &sync_hashes {
                            let Some((_, Some(before), _)) = shadow.card_sides() else {
                                continue;
                            };
                            let key = Arc::as_ptr(shadow) as usize;
                            let raw = shadow.buffer.as_raw();
                            if let Some(&idx) = dirty_index.get(&key) {
                                match states[idx] {
                                    Some(was) if was == read => {}
                                    Some(was) => {
                                        if !transitioned.contains(&raw) {
                                            transitioned.push(raw);
                                            pre_barriers.push(transition(&shadow.buffer, was, read));
                                        }
                                        states[idx] = Some(read);
                                    }
                                    None => {
                                        if !transitioned.contains(&raw) {
                                            transitioned.push(raw);
                                            pre_barriers.push(transition(&shadow.buffer, common, read));
                                        }
                                        states[idx] = Some(read);
                                    }
                                }
                            } else {
                                // Non-dirty shadow with stale hashes: COMMON -> SRV -> COMMON.
                                if !transitioned.contains(&raw) {
                                    transitioned.push(raw);
                                    pre_barriers.push(transition(&shadow.buffer, common, read));
                                    non_dirty_hashed.push(&shadow.buffer);
                                }
                            }
                            // `before` stays persistently in `UNORDERED_ACCESS`; order against
                            // prior submissions' `check` UAV updates in the same barrier call.
                            pre_barriers.push(uav_barrier(Some(before)));
                        }
                        if !pre_barriers.is_empty() {
                            list.ResourceBarrier(&pre_barriers);
                            CARD_WORK_COUNTS[3].fetch_add(1, Ordering::Relaxed);
                        }
                        let hashed_bytes: u64 = sync_hashes
                            .iter()
                            .map(|(shadow, pieces)| pieces.iter().map(|&p| card_hashed_bytes(shadow, p)).sum::<u64>())
                            .sum();
                        CARD_WORK_COUNTS[2].fetch_add(hashed_bytes, Ordering::Relaxed);
                        let total_items: u32 = sync_hashes.iter().map(|(_, ps)| ps.len() as u32).sum();
                        let descs_needed = sync_hashes
                            .iter()
                            .filter(|(s, _)| s.card_batch_desc() == u32::MAX)
                            .count() as u32;
                        let batched = if let Some(batch) = work.batch.as_mut()
                            && batch.items_taken.saturating_add(total_items) <= CARD_BATCH_ITEMS
                            && descs_needed <= batch.available_descs()
                        {
                            let base_item = batch.items_taken;
                            let dst = (batch.items.1 as *mut [u32; 4]).add(base_item as usize);
                            let mut cursor = 0usize;
                            for (shadow, pieces) in &sync_hashes {
                                let Some((_, Some(before), card_size)) = shadow.card_sides() else {
                                    continue;
                                };
                                let Some(buf_idx) =
                                    batch.ensure_desc(&self.device, shadow, &shadow.buffer, card_size, before)
                                else {
                                    continue;
                                };
                                let skew = shadow.card_skew();
                                let size = shadow.card_hash_size() as u32;
                                for &piece in pieces {
                                    dst.add(cursor).write(pack_card_batch_item(piece, buf_idx, skew, size, 0, 0));
                                    cursor += 1;
                                }
                            }
                            let count = cursor as u32;
                            batch.items_taken += count;
                            if count > 0 {
                                let dispatches = batch.dispatch(list, &work.differs_gpu[eng], base_item, count);
                                CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
                                CARD_PASSES[1].fetch_add(u64::from(count), Ordering::Relaxed);
                            }
                            true
                        } else {
                            false
                        };
                        if !batched {
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs_gpu[eng].GetGPUVirtualAddress());
                            for (shadow, pieces) in &sync_hashes {
                                let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                                    continue;
                                };
                                let runs = coalesce_piece_runs(pieces);
                                if runs.is_empty() {
                                    continue;
                                }
                                let skew = shadow.card_skew();
                                list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                                list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                                CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                                CARD_PASSES[1].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                                for (first, count) in runs {
                                    let span = crate::shadow::CardSpan {
                                        from: 0,
                                        to: 0,
                                        first,
                                        pieces: count,
                                        skew,
                                    };
                                    card_pass(list, &span, size as u32, 0, 0);
                                }
                            }
                        }
                    }
                    // `sync` runs in the same `ExecuteCommandLists` call as the
                    // submission's lists and `check`, so return every touched shadow
                    // buffer explicitly back to `COMMON` before closing
                    // (`work.differs_gpu` and every `before` hash buffer remain
                    // persistently in `UNORDERED_ACCESS`).
                    let mut to_common =
                        Vec::with_capacity(dirty.len() + non_dirty_hashed.len());
                    for ((shadow, _), state) in dirty.iter().zip(states) {
                        if let Some(was) = state {
                            to_common.push(transition(&shadow.buffer, was, common));
                        }
                    }
                    for buf in non_dirty_hashed {
                        to_common.push(transition(buf, read, common));
                    }
                    if !to_common.is_empty() {
                        list.ResourceBarrier(&to_common);
                        CARD_WORK_COUNTS[3].fetch_add(1, Ordering::Relaxed);
                    }
                    list.Close()?;
                    Ok(sync_cmd_list.clone())
                })()
            };
            match recorded {
                Ok(cmd) => sync_cmd = Some(cmd),
                Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
            }
            used.push((false, sync));
        } else if sent_as != 0 {
            let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
            *order = (*order).max(sent_as);
        }
        // Keep every shadow touched by `sync` (both dirty copies and non-dirty
        // lazily hashed copies) alive until `card_done`, and collect unique
        // shadow keys touched by `sync` or `check` for `two_queues::place_real`.
        let mut card_shadows: Vec<usize> =
            Vec::with_capacity(dirty.len() + sync_hashes.len() + plan_ranges.len());
        let mut synced_keep: Vec<Arc<crate::shadow::Shadow>> = dirty
            .into_iter()
            .map(|(shadow, _)| {
                card_shadows.push(Arc::as_ptr(&shadow) as usize);
                shadow
            })
            .collect();
        for (shadow, _) in sync_hashes {
            card_shadows.push(Arc::as_ptr(&shadow) as usize);
            if !synced_keep.iter().any(|s| Arc::ptr_eq(s, &shadow)) {
                synced_keep.push(shadow);
            }
        }
        for r in &plan_ranges {
            card_shadows.push(Arc::as_ptr(&r.shadow) as usize);
        }
        card_shadows.sort_unstable();
        card_shadows.dedup();
        let mut plan = CardPlan {
            engine,
            shadows: card_shadows,
            ranges: plan_ranges,
            sync: sync_cmd,
            check: None,
            _synced: synced_keep,
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            _desc_heaps: work.batch.as_ref().map_or([None, None], CardBatch::plan_heaps),
        };
        if !check_passes.is_empty() {
            let Some(check) = work.check[eng].pop().or_else(|| self.make_prelude_cached(compute)) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list, check_cmd_list, check_list7, _) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // Collect unique compared shadows for descriptor budgeting.
                    let mut seen_uav: Vec<usize> = Vec::new();
                    let mut unique_shadows: Vec<&Arc<crate::shadow::Shadow>> = Vec::new();
                    for (shadow, ..) in &check_passes {
                        let key = Arc::as_ptr(shadow) as usize;
                        if !seen_uav.contains(&key) {
                            seen_uav.push(key);
                            unique_shadows.push(shadow);
                        }
                    }
                    // Synchronize ALL prior shader UAV writes (including overlapping placed
                    // `Shadow`s and raw-address `crate::memory` UAVs) and `place_copy`
                    // (`COPY_DEST`) writes before `CARD_BATCH_COMPARE` / `CARD_COMPARE`
                    // reads `nows[]` as compute SRVs and updates `hashes[]` as compute UAVs.
                    // Always uses the stage-scoped Enhanced global barrier (never per-shadow
                    // buffer barriers) so aliased writes can never poison `hashes[]`.
                    // Uses cached `check_list7` (zero COM QI per frame).
                    if self.enhanced_barriers_on()
                        && let Some(list7) = check_list7.as_ref()
                    {
                        let sync_before = if compute {
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY
                        } else {
                            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY
                        };
                        place::global_barrier(
                            self,
                            list,
                            Some(list7),
                            sync_before,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        );
                    } else {
                        let pre_barriers = [
                            D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                                        pResourceAfter: std::mem::ManuallyDrop::new(None),
                                    }),
                                },
                            },
                            D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(None),
                                    }),
                                },
                            },
                        ];
                        list.ResourceBarrier(&pre_barriers);
                    }
                    CARD_WORK_COUNTS[4].fetch_add(1, Ordering::Relaxed);
                    let check_items: u32 = check_passes.iter().map(|(_, s, ..)| s.pieces).sum();
                    let check_bytes: u64 = check_passes
                        .iter()
                        .map(|(shadow, span, ..)| card_hashed_run_bytes(shadow, span.first, span.pieces))
                        .sum();
                    CARD_WORK_COUNTS[0].fetch_add(u64::from(check_items), Ordering::Relaxed);
                    CARD_WORK_COUNTS[1].fetch_add(check_bytes, Ordering::Relaxed);
                    let new_descs = unique_shadows
                        .iter()
                        .filter(|s| s.card_batch_desc() == u32::MAX)
                        .count() as u32;
                    let batched = if let Some(batch) = work.batch.as_mut()
                        && batch.items_taken.saturating_add(check_items) <= CARD_BATCH_ITEMS
                        && new_descs <= batch.available_descs()
                    {
                        let base_item = batch.items_taken;
                        let dst = (batch.items.1 as *mut [u32; 4]).add(base_item as usize);
                        let mut cursor = 0usize;
                        for (shadow, span, base_at, mode) in &check_passes {
                            let (Some((_, Some(before), card_size)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                                continue;
                            };
                            let Some(buf_idx) =
                                batch.ensure_desc(&self.device, shadow, &shadow.buffer, card_size, before)
                            else {
                                continue;
                            };
                            let size_u32 = size as u32;
                            for p in 0..span.pieces {
                                dst.add(cursor).write(pack_card_batch_item(
                                    span.first + p,
                                    buf_idx,
                                    span.skew,
                                    size_u32,
                                    *base_at + p,
                                    *mode,
                                ));
                                cursor += 1;
                            }
                        }
                        let count = cursor as u32;
                        batch.items_taken += count;
                        if count > 0 {
                            let dispatches = batch.dispatch(list, &work.differs_gpu[eng], base_item, count);
                            CARD_PASSES[2].fetch_add(dispatches, Ordering::Relaxed);
                        }
                        true
                    } else {
                        false
                    };
                    if !batched {
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, work.differs_gpu[eng].GetGPUVirtualAddress());
                        let mut last_shadow = 0usize;
                        for (shadow, span, base_at, mode) in &check_passes {
                            let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                                continue;
                            };
                            let key = Arc::as_ptr(shadow) as usize;
                            if key != last_shadow {
                                last_shadow = key;
                                list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                                list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                            }
                            card_pass(list, span, size as u32, *base_at, *mode);
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    // Copy this submission's compare results from VRAM `differs_gpu[eng]`
                    // into persistently-mapped `READBACK` `differs_cpu[eng]`. Relies on
                    // D3D12 implicit `COMMON -> UAV` promotion before `Dispatch`, ONE
                    // narrow Enhanced `D3D12_BUFFER_BARRIER` (`COMPUTE_SHADING/UAV ->
                    // COPY/COPY_SOURCE`) before `CopyBufferRegion`, and implicit buffer
                    // decay back to `COMMON` at the `ExecuteCommandLists` boundary.
                    // With `results_mapped` the compare stored them there itself:
                    // the list ends here, and the submission's fence covers them.
                    if let Some((byte_off, byte_len)) = results_copy(work.results_mapped[eng], check_start, work.taken[eng]) {
                        CARD_WORK_COUNTS[5].fetch_add(1, Ordering::Relaxed);
                        if self.enhanced_barriers_on()
                            && let Some(list7) = check_list7.as_ref()
                        {
                            let bb = D3D12_BUFFER_BARRIER {
                                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                                // SAFETY: borrowed COM pointer kept live by `work.differs_gpu[eng]`
                                // through `Barrier`.
                                pResource: std::mem::ManuallyDrop::new(Some(std::mem::transmute_copy::<
                                    ID3D12Resource,
                                    ID3D12Resource,
                                >(&work.differs_gpu[eng]))),
                                Offset: 0,
                                Size: u64::MAX,
                            };
                            let group = D3D12_BARRIER_GROUP {
                                Type: D3D12_BARRIER_TYPE_BUFFER,
                                NumBarriers: 1,
                                Anonymous: D3D12_BARRIER_GROUP_0 {
                                    pBufferBarriers: &bb,
                                },
                            };
                            list7.Barrier(&[group]);
                        } else {
                            list.ResourceBarrier(&[transition(
                                &work.differs_gpu[eng],
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            )]);
                        }
                        list.CopyBufferRegion(
                            &work.differs_cpu[eng].0,
                            byte_off,
                            &work.differs_gpu[eng],
                            byte_off,
                            byte_len,
                        );
                    }
                    list.Close()?;
                    Ok(check_cmd_list.clone())
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out[eng] += 1;
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area or batched item/descriptor
    /// rings are running low for plans in the air. They start from the beginning
    /// only when no plan is out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| {
                u64::from(work.taken[0]) * 8 > work.differs_cpu[0].2
                    || u64::from(work.taken[1]) * 8 > work.differs_cpu[1].2
                    || work
                        .batch
                        .as_ref()
                        .is_some_and(|b| b.items_taken > (CARD_BATCH_ITEMS * 3) / 4)
            })
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        let eng = plan.engine as usize;
        for (check, list) in plan.lists {
            if check { work.check[eng].push(list) } else { work.sync[eng].push(list) }
        }
        work.out[eng] = work.out[eng].saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: each engine's `differs` ring resets when that engine
        // has no plans out, and `batch.items_taken` resets when neither engine
        // has a plan out. Persistent per-shadow descriptor slots
        // (`batch.desc_taken`) are reclaimed via `take_free_card_descs()` on bury.
        if !relay() || work.out[eng] == 0 {
            work.taken[eng] = 0;
        }
        if (!relay() || (work.out[0] == 0 && work.out[1] == 0))
            && let Some(batch) = work.batch.as_mut()
        {
            batch.items_taken = 0;
        }
    }

    /// The relay's own list(s), fence, and event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let make_copy_list = || -> windows::core::Result<Prelude> {
            // SAFETY: plain copy-queue allocator + command list creation.
            unsafe {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                let cmd: ID3D12CommandList = list.cast()?;
                Ok((allocator, list, cmd, None, false))
            }
        };
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, Prelude, ID3D12CommandQueue)> {
                let list0 = make_copy_list()?;
                let list1 = make_copy_list()?;
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                    ..Default::default()
                })?;
                Ok((list0, list1, queue))
            })()
        });
        let (slots, queue) = match copying {
            Some(Ok((list0, list1, queue))) => (
                [
                    Some(FetchSlot { list: list0, buffer: None, fence_value: 0 }),
                    Some(FetchSlot { list: list1, buffer: None, fence_value: 0 }),
                ],
                Some(queue),
            ),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (
                    [
                        Some(FetchSlot { list: self.make_prelude_cached(false)?, buffer: None, fence_value: 0 }),
                        None,
                    ],
                    None,
                )
            }
            None => (
                [
                    Some(FetchSlot { list: self.make_prelude_cached(false)?, buffer: None, fence_value: 0 }),
                    None,
                ],
                None,
            ),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                slots,
                queue,
                fence,
                event,
                sent: 0,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// Records and submits one chunk of copy-queue relay DMA onto `slot`,
    /// rebasing each piece's destination offset by `base_at`.
    #[allow(clippy::too_many_arguments)]
    fn submit_relay_chunk(
        &self,
        slot: &mut FetchSlot,
        queue: &ID3D12CommandQueue,
        fence: &ID3D12Fence,
        sent: &mut u64,
        copies: &[torn::Landed],
        base_at: u64,
        bytes: u64,
    ) -> windows::core::Result<()> {
        if slot.buffer.as_ref().is_none_or(|b| b.2 < bytes) {
            let size = bytes.max(1).next_multiple_of(4 << 20);
            slot.buffer = self.shared_buffer_private(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, _, _)) = slot.buffer.as_ref() else {
            fail(format_args!(
                "no memory to fetch chunk of what shaders wrote to the card's memory ({bytes} bytes, VICTORY_RELAY=1)"
            ));
        };
        let (allocator, list, cmd, _, _) = &slot.list;
        // SAFETY: `slot`'s previous fence completed before this call; live buffers and queue.
        unsafe {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            for (shadow, lo, hi, at) in copies {
                list.CopyBufferRegion(buffer, *at - base_at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
            }
            list.Close()?;
            queue.ExecuteCommandLists(&[Some(cmd.clone())]);
            *sent += 1;
            queue.Signal(fence, *sent)?;
            slot.fence_value = *sent;
        }
        Ok(())
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| {
                [
                    (work.differs_cpu[0].1, (work.differs_cpu[0].2 / 4) as usize),
                    (work.differs_cpu[1].1, (work.differs_cpu[1].2 / 4) as usize),
                ]
            })
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (
            fetch.as_mut(),
            plans
                .iter()
                .filter(|p| p.0.engine == two_queues::Engine::Direct)
                .map(|p| p.1)
                .min(),
        ) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|pair| {
            pair.map(|(ptr, dwords)| unsafe { std::slice::from_raw_parts(ptr as *const u32, dwords) })
        });
        if let Some(differs_by_eng) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let upcheck_on = upcheck::on();
            let mut seen = std::collections::HashSet::new();
            let mut fetched: Vec<(usize, u32)> = Vec::new();
            for &(plan, behind) in plans {
                let differs = differs_by_eng[plan.engine as usize];
                let is_direct = plan.engine == two_queues::Engine::Direct;
                plan.picked_found(differs);
                fetched.clear();
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                        let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), r.span.first + p), flagged));
                        if wanted {
                            fetched.push((copy, r.span.first + p));
                        }
                    }
                }
                fetched.sort_unstable();
                fetched.dedup();
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck_on {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    if !fetched.is_empty() {
                        for p in 0..r.span.pieces {
                            if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                                continue;
                            }
                            let (lo, hi) = r.shadow.card_piece(&r.span, p);
                            if lo < hi && !seen.contains(&(copy, lo, hi)) {
                                let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                                if is_direct && fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                    land::count(land::stat::HAD, 1);
                                    land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                    if land::skip_on() {
                                        continue;
                                    }
                                }
                                if upcheck_on {
                                    upcheck::fetched(r.shadow.id(), lo);
                                }
                                seen.insert((copy, lo, hi));
                                pieces.push((r.shadow.clone(), lo, hi, total));
                                total += (hi - lo) as u64;
                            }
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check_eng = plans.first().map_or(0, |p| p.0.engine as usize);
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| {
                torn::Check::new(
                    plans.iter().map(|p| p.0),
                    differs.map_or(&[][..], |d| d[check_eng]),
                    &mut pieces,
                )
            });
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        let copy_queue = f.queue.clone();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the Direct queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target[0],
        };
        let chunk_limit = relay_chunk_bytes();
        // 2-slot ping-pong chunked copy-queue DMA pipeline: overlaps PCIe DMA of
        // chunk k+1 with multi-threaded CPU merge of chunk k while keeping the
        // staging footprint small (~8 MiB total, L3-cache-friendly).
        struct ChunkPlan {
            jobs: std::ops::Range<usize>,
            copies: std::ops::Range<usize>,
            base_at: u64,
            bytes: u64,
        }
        let mut precomputed_jobs: Option<Vec<std::ops::Range<usize>>> = None;
        let mut chunked_done: Option<(u64, u64)> = None;
        if let Some(queue) = &copy_queue
            && land::on()
            && chunk_limit > 0
            && total >= 2 * chunk_limit
            && f.slots[0].is_some()
            && f.slots[1].is_some()
        {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let copy_src: &[torn::Landed] = check.as_ref().map_or(&pieces, |c| &c.copies);
            let mut chunks: Vec<ChunkPlan> = Vec::new();
            let mut plan_ok = true;
            let mut j = 0usize;
            let mut expected_c = 0usize;
            while j < jobs.len() {
                let j_start = j;
                let Some(first_c) = (match &check {
                    Some(chk) => chk.copy_range(jobs[j].clone()),
                    None => (!jobs[j].is_empty()).then(|| jobs[j].clone()),
                }) else {
                    plan_ok = false;
                    break;
                };
                if first_c.start != expected_c || first_c.end > copy_src.len() {
                    plan_ok = false;
                    break;
                }
                let c_start = first_c.start;
                let mut c_end = first_c.end;
                let base_at = copy_src[c_start].3;
                let mut end_at = copy_src[c_end - 1].3 + (copy_src[c_end - 1].2 - copy_src[c_end - 1].1) as u64;
                j += 1;
                while j < jobs.len() {
                    let Some(next_c) = (match &check {
                        Some(chk) => chk.copy_range(jobs[j].clone()),
                        None => (!jobs[j].is_empty()).then(|| jobs[j].clone()),
                    }) else {
                        plan_ok = false;
                        break;
                    };
                    if next_c.start != c_end || next_c.end > copy_src.len() {
                        plan_ok = false;
                        break;
                    }
                    let cand_end = copy_src[next_c.end - 1].3 + (copy_src[next_c.end - 1].2 - copy_src[next_c.end - 1].1) as u64;
                    if cand_end.saturating_sub(base_at) > chunk_limit {
                        break;
                    }
                    c_end = next_c.end;
                    end_at = cand_end;
                    j += 1;
                }
                if !plan_ok {
                    break;
                }
                if let Some(chk) = &check {
                    let p_start = jobs[j_start].start;
                    let p_end = jobs[j - 1].end;
                    for (i, (_, lo, hi, at)) in pieces.iter().enumerate().take(p_end).skip(p_start) {
                        let Some(ci) = chk.copy_of(i) else {
                            plan_ok = false;
                            break;
                        };
                        if !(c_start..c_end).contains(&ci) || *at < base_at || *at + (*hi - *lo) as u64 > end_at {
                            plan_ok = false;
                            break;
                        }
                    }
                    if !plan_ok {
                        break;
                    }
                }
                expected_c = c_end;
                chunks.push(ChunkPlan {
                    jobs: j_start..j,
                    copies: c_start..c_end,
                    base_at,
                    bytes: end_at - base_at,
                });
            }
            if expected_c != copy_src.len() {
                plan_ok = false;
            }
            if plan_ok && chunks.len() >= 2 {
                let fence = f.fence.clone();
                let event = f.event;
                let after = behind;
                let put = std::sync::atomic::AtomicU64::new(0);
                let pending_notes: Mutex<land::PendingNotes> = Mutex::new(land::PendingNotes::default());
                let mut dma_wait_us = 0u64;
                let _fetching = crate::timeline::span("landing: pipelined chunked fetch + merge");
                // 1. Prime pipeline: submit chunk 0 on slot 0 AND chunk 1 on slot 1 upfront
                //    so the GPU copy engine has zero PCIe bubble between chunk 0 and chunk 1.
                let t_sub = std::time::Instant::now();
                for (init_k, (c, slot_opt)) in chunks.iter().zip(&mut f.slots).enumerate() {
                    let slot = slot_opt.as_mut().expect("copy slot initialized");
                    if let Err(e) = self.submit_relay_chunk(
                        slot,
                        queue,
                        &fence,
                        &mut f.sent,
                        &copy_src[c.copies.clone()],
                        c.base_at,
                        c.bytes,
                    ) {
                        fail(format_args!(
                            "chunk {init_k} of what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)"
                        ));
                    }
                }
                dma_wait_us += t_sub.elapsed().as_micros() as u64;
                // 2. Overlap `meanwhile()` (PC-memory shadow scan) with chunk 0 & 1 DMA.
                meanwhile();
                // 3. Steady-state loop: wait chunk k -> merge chunk k (while chunk k+1 DMAs) ->
                //    kick chunk k+2 on freed slot k & 1.
                for k in 0..chunks.len() {
                    let s = k & 1;
                    let target = f.slots[s].as_ref().expect("copy slot initialized").fence_value;
                    let t_wait = std::time::Instant::now();
                    // SAFETY: `fence` and `event` belong exclusively to the relay worker thread.
                    if let Err(e) = unsafe { wait_slot(&fence, event, target) } {
                        fail(format_args!(
                            "chunk {k} wait for what shaders wrote to the card's memory failed ({e}, VICTORY_RELAY=1)"
                        ));
                    }
                    dma_wait_us += t_wait.elapsed().as_micros() as u64;
                    let slot_data = f.slots[s]
                        .as_ref()
                        .expect("copy slot initialized")
                        .buffer
                        .as_ref()
                        .expect("chunk buffer allocated")
                        .1;
                    let chunk = &chunks[k];
                    let chunk_jobs = &jobs[chunk.jobs.clone()];
                    let base_at = chunk.base_at;
                    let t_merge = std::time::Instant::now();
                    land::each(chunk_jobs.len(), &|local_j| {
                        let working = std::time::Instant::now();
                        let piece_range = chunk_jobs[local_j].clone();
                        if let Some(check) = &check {
                            for i in piece_range.clone() {
                                // SAFETY: chunk `k`'s DMA fence completed and slot `s` is not
                                // reused until `land::each` returns synchronously.
                                unsafe { check.look_rebased(i, slot_data, base_at) };
                            }
                        }
                        let mut notes = land::Notes::default();
                        for run in pieces[piece_range].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                            let addressed: Vec<(usize, usize, usize)> = run
                                .iter()
                                .map(|(_, lo, hi, at)| (*lo, *hi, slot_data + (*at - base_at) as usize))
                                .collect();
                            // SAFETY: chunk `k`'s staging buffer is live and immutable during merge.
                            put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                        }
                        if !notes.is_empty() {
                            // `drain_into` also releases `title_memory_reading_now` before returning.
                            notes.drain_into(&mut pending_notes.lock().unwrap_or_else(|e| e.into_inner()));
                        } else {
                            notes.release_reading();
                        }
                        land::spent(land::stat::CARD_ALL, working);
                    });
                    land::spent(land::stat::CARD, t_merge);
                    // Slot `s` is now 100% idle (GPU DMA waited AND CPU merge finished):
                    // immediately queue chunk k+2.
                    if k + 2 < chunks.len() {
                        let next = &chunks[k + 2];
                        let t_sub = std::time::Instant::now();
                        let slot = f.slots[s].as_mut().expect("copy slot initialized");
                        if let Err(e) = self.submit_relay_chunk(
                            slot,
                            queue,
                            &fence,
                            &mut f.sent,
                            &copy_src[next.copies.clone()],
                            next.base_at,
                            next.bytes,
                        ) {
                            fail(format_args!(
                                "chunk {} of what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)",
                                k + 2
                            ));
                        }
                        dma_wait_us += t_sub.elapsed().as_micros() as u64;
                    }
                }
                let t_flush = std::time::Instant::now();
                // SAFETY: `pieces` still holds every `Arc<Shadow>` referenced in `pending_notes`.
                unsafe { pending_notes.into_inner().unwrap_or_else(|e| e.into_inner()).flush() };
                land::spent(land::stat::CARD, t_flush);
                RELAY_STATS[3].fetch_add(dma_wait_us, Ordering::Relaxed);
                {
                    use crate::shadow::CARD_STATS;
                    CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                    CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                    CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                    CARD_STATS[6].fetch_add(dma_wait_us, Ordering::Relaxed);
                }
                land::count(land::stat::JOBS, jobs.len() as u64);
                chunked_done = Some((after, put.into_inner()));
            } else {
                precomputed_jobs = Some(jobs);
            }
        }
        let (after, written) = if let Some(done) = chunked_done {
            done
        } else {
            let slot0 = f.slots[0].as_mut().expect("relay fetch slot 0 initialized");
            let align = if copy_queue.is_some() { 4 << 20 } else { 16 << 20 };
            if slot0.buffer.as_ref().is_none_or(|b| b.2 < total) {
                let size = total.max(1).next_multiple_of(align);
                slot0.buffer = self.shared_buffer_private(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((buffer, data, _)) = slot0.buffer.clone() else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
            };
            f.sent += 1;
            slot0.fence_value = f.sent;
            let ((allocator, list, cmd, _, _), fence, event, sent) =
                (slot0.list.clone(), f.fence.clone(), f.event, f.sent);
            let waiting = std::time::Instant::now();
            // SAFETY: the list's last run was waited for by this thread; live
            // buffers (the copies are held by the plans); the fence and the
            // event are this thread's.
            let ran = unsafe {
                (|| -> windows::core::Result<u64> {
                    allocator.Reset()?;
                    list.Reset(&allocator, None)?;
                    for (shadow, lo, hi, at) in check.as_ref().map_or(&pieces, |c| &c.copies) {
                        list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                    }
                    list.Close()?;
                    let lists = [Some(cmd)];
                    let _fetching = crate::timeline::span("landing: fetching pieces");
                    if let Some(queue) = &copy_queue {
                        queue.ExecuteCommandLists(&lists);
                        queue.Signal(&fence, sent)?;
                        meanwhile();
                        wait_slot(&fence, event, sent)?;
                        return Ok(behind);
                    }
                    // In the order of the queue: the sends of title bytes so
                    // far are ahead of this fetch, every later one behind it.
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.queue.ExecuteCommandLists(&lists);
                    let after = *order;
                    drop(order);
                    self.card_sent(two_queues::Engine::Direct, 0);
                    self.queue.Signal(&fence, sent)?;
                    meanwhile();
                    wait_slot(&fence, event, sent)?;
                    Ok(after)
                })()
            };
            let after = match ran {
                Ok(after) => after,
                Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
            };
            let us = waiting.elapsed().as_micros() as u64;
            RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
            }
            let merging = std::time::Instant::now();
            let _merging = crate::timeline::span("landing: merging fetched pieces");
            let mut written = 0;
            if land::on() {
                let jobs = precomputed_jobs.unwrap_or_else(|| {
                    let titles: Vec<(usize, usize)> =
                        pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
                    land::jobs(&titles)
                });
                let put = std::sync::atomic::AtomicU64::new(0);
                // Collect beside-the-guards notes from all workers and flush once after
                // `land::each` (while `pieces` still holds every `Arc<Shadow>`) so
                // `JOURNAL.write()` is acquired once per landing instead of 100-300x/frame.
                let pending_notes: Mutex<land::PendingNotes> = Mutex::new(land::PendingNotes::default());
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    if let Some(check) = &check {
                        for i in jobs[j].clone() {
                            // SAFETY: as below.
                            unsafe { check.look(i, data) };
                        }
                    }
                    let mut notes = land::Notes::default();
                    for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                        let addressed: Vec<(usize, usize, usize)> =
                            run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                        // SAFETY: the mapping of the fetched bytes, `total` of
                        // them; the copy into it has run, and the next waits
                        // for this call.
                        put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                    }
                    if !notes.is_empty() {
                        notes.drain_into(&mut pending_notes.lock().unwrap_or_else(|e| e.into_inner()));
                    } else {
                        notes.release_reading();
                    }
                    land::spent(land::stat::CARD_ALL, working);
                });
                // SAFETY: `pieces` still holds every `Arc<Shadow>` referenced in `pending_notes`.
                unsafe { pending_notes.into_inner().unwrap_or_else(|e| e.into_inner()).flush() };
                land::count(land::stat::JOBS, jobs.len() as u64);
                written = put.into_inner();
            } else {
                let mut title = Vec::new();
                for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                    if let Some(check) = &check {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                    // SAFETY: the mapping of the fetched bytes, `total` of them;
                    // the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                    let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                    shadow.walls_merged(gpu.len(), merged);
                    written += merged as u64;
                }
            }
            land::spent(land::stat::CARD, merging);
            (after, written)
        };
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                let mut looked_beside = false;
                let mut look_once = || {
                    if !looked_beside {
                        looked_beside = true;
                        if crate::land::on() {
                            let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                            hand_back.look(crate::land::stat::SCAN_BESIDE);
                        }
                    }
                };
                let mixed_torn = torn::on()
                    && plans
                        .first()
                        .is_some_and(|first| plans.iter().any(|p| p.0.engine != first.0.engine));
                if mixed_torn {
                    for chunk in plans.chunk_by(|a, b| a.0.engine == b.0.engine) {
                        self.relay_card_back(chunk, fetch, &mut look_once);
                    }
                } else {
                    self.relay_card_back(&plans, fetch, &mut look_once);
                }
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let offload_tables = LATE_HELPER_RUNNING.load(Ordering::Acquire);
        let mut last = 0;
        let mut landed = Vec::new();
        let mut telling = std::time::Instant::now();
        for item in items {
            telling = match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    if let Some(own) = flight.own {
                        own.landed();
                    }
                    if !offload_tables {
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                    }
                    landed.push((flight.lists, flight.order));
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                in_place_reads,
                lists,
                settling,
                poke,
                newly_landed,
                landed: kept,
                in_hand,
                landing,
                ..
            } = &mut *line;
            if offload_tables {
                newly_landed.extend(landed);
            } else {
                kept.extend(landed);
            }
            LANDINGS.fetch_add(1, Ordering::Release);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            in_place_reads.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            let mut reads = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                    if let Some(own) = &flight.own {
                        ranges.extend(own.copied_ranges());
                        reads.extend_from_slice(own.in_place_reads());
                    }
                }
            }
            written.join(ranges);
            if !reads.is_empty() {
                in_place_reads.join(reads);
            }
            *settling = false;
            // The landed lists are reset, retired objects buried, and what queues
            // hold looked at, by the helper thread (`late_helper`).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        if last > 0 && !LATE_HELPER_RUNNING.load(Ordering::Acquire) {
            bury(last);
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// Uses `CardWork::fetch_fence` so synchronous fetches never advance
    /// `Host::submitted[0]` out of lockstep with `two_queues::Plan`. `seen`
    /// holds the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        let eng = plan.engine as usize;
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote into `differs_cpu[eng]` (itself, or by a copy).
        let differs = unsafe {
            std::slice::from_raw_parts(
                work.differs_cpu[eng].1 as *const u32,
                (work.differs_cpu[eng].2 / 4) as usize,
            )
        };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer_private(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list, cmd, _, _) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(cmd.clone())]);
                    self.card_sent(two_queues::Engine::Direct, 0);
                    work.fetch_sent += 1;
                    self.queue.Signal(&work.fetch_fence, work.fetch_sent)?;
                    work.fetch_fence.SetEventOnCompletion(work.fetch_sent, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false);
    }

    /// Runs a closed internal upload-only host list synchronously without
    /// draining title queues (`queue::before_sync`), so it is deadlock-safe
    /// when invoked from `VICTORY_THIN=1` worker threads. Settles in-flight
    /// GPU work and waits for the upload list's fence before returning.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        let _ = self.submit(&[list], &[], false);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let after = std::time::Instant::now();
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let most = {
            let mut line = line();
            let Line { line: items, written, in_place_reads, lists: flying, target, .. } = &mut *line;
            written.join(
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied())
                    .chain(sent.own.iter().flat_map(card_steps::Taken::copied_ranges)),
            );
            if let Some(own) = &sent.own
                && !own.in_place_reads().is_empty()
            {
                in_place_reads.join(own.in_place_reads().iter().copied());
            }
            *flying += order.len();
            target[sent.engine as usize] = sent.fence;
            items.push(Late::Run(Flight {
                number: sent.number,
                engine: sent.engine,
                fence: sent.fence,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // Leave normal list recycling to `late_helper` so `victory-submit`
        // starts the next submission immediately; only help synchronously if
        // landed lists back up past a high-water mark.
        let backlog = {
            let mut line = line();
            let lag = bury_lag() as usize;
            let len = line.landed.len() + line.newly_landed.len();
            if len > lag && len <= lag + 32 {
                line.poke = true;
                drop(line);
                LINE_MOVED.notify_one();
                false
            } else {
                len > lag + 32
            }
        };
        if backlog {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
        AFTER_SEND.fetch_add(after.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        // Fast path for trivial present copy lists: skip `begin_sync_heaps`,
        // `make_waiting`, `sweep`, `shadow::hot`, `watch::ask_once`, `Batch`,
        // and `card_before`, while still recording a lightweight `Flight` on
        // `LINE` so `FINISHED` and `ResizeBuffers`'s `settle_now` stay exact.
        #[cfg(feature = "diagnostics")]
        let diag_bypass = timing() || crate::timeline::on();
        #[cfg(not(feature = "diagnostics"))]
        let diag_bypass = false;
        let trivial = !diag_bypass
            && !two_queues::on()
            && !list.has_recorded_work()
            && list.upscale.load(Ordering::Relaxed) == 0
            && list.hudless.load(Ordering::Relaxed) == 0
            && {
                let d = list.deferred();
                d.writes.is_empty()
                    && d.backs.is_empty()
                    && d.texture_backs.is_empty()
                    && d.prelude_uploads.is_empty()
            };
        if trivial {
            let cmd = list.cmd_list.clone();
            let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let number = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
            submitted[0] += 1;
            let fence_val = submitted[0];
            // SAFETY: closed present copy list; the fence is ours under `self.submitted`.
            let signalled = unsafe {
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, fence_val)
            };
            awake::sent(&self.device);
            self.card_sent(two_queues::Engine::Direct, fence_val);
            if let Err(e) = signalled {
                fail(format_args!("a present copy sent ahead could not be followed by a signal ({e})"));
            }
            {
                let mut line = line();
                line.lists += 1;
                line.target[0] = fence_val;
                line.line.push(Late::Run(Flight {
                    number,
                    engine: two_queues::Engine::Direct,
                    fence: fence_val,
                    lists: Vec::new(),
                    order: Vec::new(),
                    card: None,
                    back: Vec::new(),
                    own: None,
                    texture_back_ranges: Vec::new(),
                }));
            }
            LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
            LINE_MOVED.notify_one();
            RELAY_MOVED.notify_one();
            drop(submitted);
            return number;
        }
        let Some((submitted, sent)) = self.submit(&[list], &[], true) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, in_place_reads, lists: flying, target, .. } = &mut *line;
            written.join(
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied())
                    .chain(sent.own.iter().flat_map(card_steps::Taken::copied_ranges)),
            );
            if let Some(own) = &sent.own
                && !own.in_place_reads().is_empty()
            {
                in_place_reads.join(own.in_place_reads().iter().copied());
            }
            *flying += 1;
            target[sent.engine as usize] = sent.fence;
            items.push(Late::Run(Flight {
                number,
                engine: sent.engine,
                fence: sent.fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut [u64; 2], why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.in_place_reads.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fences and event are ours, under the
                // submission lock; `submitted` holds the last values signalled
                // on `[Direct, Compute]`.
                unsafe {
                    working(false);
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(Some(submitted[0].max(submitted[1])));
                    if submitted[0] > 0 {
                        wait_host_fence(&self.fence, submitted[0], self.event, "settle (direct)");
                    }
                    if submitted[1] > 0
                        && let Some(cf) = self.compute_fence.as_ref()
                    {
                        wait_host_fence(cf, submitted[1], self.event, "settle (compute)");
                    }
                    let aux_val = self.aux_sent.load(Ordering::Relaxed);
                    if aux_val > 0
                        && let Some(af) = self.aux_fence.as_ref()
                    {
                        wait_host_fence(af, aux_val, self.event, "settle (aux)");
                    }
                    stood(waiting);
                    working(true);
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut [u64; 2],
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// Submits a tiny Direct-queue handoff list ahead of a Compute-queue
    /// submission when any referenced texture currently sits in a graphics-only
    /// state (`(real & !COMPUTE_STATES) != 0`) or when any compute run needs a
    /// depth/colour twin pre-sync (`compute_twins`).
    ///
    /// Keeps `submitted[0]` strictly in 1:1 lockstep with `two_queues::Plan`:
    /// - When `plan_handoff` is `true`, bumps `submitted[0] += 1`, signals
    ///   `&self.fence`, and raises `*wait_other = (*wait_other).max(submitted[0])`.
    /// - When `plan_handoff` is `false` (only `compute_twins` or
    ///   `prelude_uploads` needed Direct work), signals `self.aux_fence` and
    ///   sets `*aux_wait_compute = aux_val` instead of advancing `submitted[0]`.
    fn emit_direct_handoff(
        &self,
        runs: &[&HostList],
        compute_uploads: &[Vec<(crate::texture::PreludeUpload, bool)>],
        submitted: &mut [u64; 2],
        plan_handoff: bool,
        wait_other: &mut u64,
        aux_wait_compute: &mut u64,
    ) {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        const UNORDERED_ACCESS: u32 = 0x8;
        let host_state = |s: u32| D3D12_RESOURCE_STATES(s as i32);

        let mut twin_syncs: Vec<(
            std::sync::Arc<crate::resource::HostTexture>,
            std::sync::Arc<crate::resource::Twin>,
            bool,
            u64,
        )> = Vec::new();
        for list in runs {
            if !list.has_compute_twins.load(Ordering::Acquire) {
                continue;
            }
            let twins = list.compute_twins.lock().unwrap_or_else(|e| e.into_inner());
            for u in twins.values() {
                let mut real = [
                    u.twin.behind[0].load(Ordering::Relaxed),
                    u.twin.behind[1].load(Ordering::Relaxed),
                ];
                let to_depth = u.needs[0] & real[0];
                if to_depth != 0 {
                    twin_syncs.push((u.depth.clone(), u.twin.clone(), false, to_depth));
                    real[0] &= !to_depth;
                }
                let to_colour = u.needs[1] & real[1];
                if to_colour != 0 {
                    twin_syncs.push((u.depth.clone(), u.twin.clone(), true, to_colour));
                    real[1] &= !to_colour;
                }
                let left0 = (u.behind[0] & u.known[0]) | (real[0] & !u.known[0]);
                let left1 = (u.behind[1] & u.known[1]) | (real[1] & !u.known[1]);
                u.twin.behind[0].store(left0, Ordering::Relaxed);
                u.twin.behind[1].store(left1, Ordering::Relaxed);
            }
        }

        let mut desired: ByCopy<(u32, std::sync::Arc<crate::resource::HostTexture>)> = ByCopy::default();
        for (list, uploads) in runs.iter().zip(compute_uploads) {
            if list.has_states.load(Ordering::Acquire) {
                let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
                for (&key, (first, _, copy)) in states.iter() {
                    desired
                        .entry(key)
                        .or_insert_with(|| (*first & two_queues::COMPUTE_STATES, copy.clone()));
                }
            }
            for (upload, _) in uploads {
                let key = std::sync::Arc::as_ptr(&upload.copy) as usize;
                desired.entry(key).or_insert_with(|| (0, upload.copy.clone()));
            }
        }

        let mut to_copy: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut swap_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut post_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut copying: ByCopy<(u32, std::sync::Arc<crate::resource::HostTexture>)> = ByCopy::default();

        for (depth, twin, colour, _) in &twin_syncs {
            if *colour {
                continue;
            }
            for (tex, state) in [(&twin.colour, COPY_SOURCE), (depth, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(tex) as usize;
                if let std::collections::hash_map::Entry::Vacant(v) = copying.entry(key) {
                    let real = tex.state.load(Ordering::Relaxed);
                    v.insert((state, tex.clone()));
                    if real != state {
                        to_copy.push(transition(&tex.texture, host_state(real), host_state(state)));
                    }
                }
            }
        }
        for (depth, twin, colour, _) in &twin_syncs {
            if !*colour {
                continue;
            }
            for (tex, state) in [(depth, COPY_SOURCE), (&twin.colour, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(tex) as usize;
                match copying.entry(key) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let real = tex.state.load(Ordering::Relaxed);
                        v.insert((state, tex.clone()));
                        if real != state {
                            to_copy.push(transition(&tex.texture, host_state(real), host_state(state)));
                        }
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let cur = o.get().0;
                        if cur != state {
                            swap_barriers.push(transition(&tex.texture, host_state(cur), host_state(state)));
                            o.get_mut().0 = state;
                        }
                    }
                }
            }
        }
        for (key, (cur, tex)) in &copying {
            let target = desired.get(key).map_or_else(
                || {
                    let was = tex.state.load(Ordering::Relaxed);
                    if was & !two_queues::COMPUTE_STATES == 0 {
                        was
                    } else {
                        legal_for(tex.flags(), UNORDERED_ACCESS) & two_queues::COMPUTE_STATES
                    }
                },
                |(t, _)| *t,
            );
            if *cur != target {
                post_barriers.push(transition(&tex.texture, host_state(*cur), host_state(target)));
            }
            tex.state.store(target, Ordering::Relaxed);
        }
        for (key, (target, copy)) in &desired {
            if copying.contains_key(key) {
                continue;
            }
            let real = copy.state.load(Ordering::Relaxed);
            if real & !two_queues::COMPUTE_STATES != 0 {
                let target = legal_for(copy.flags(), *target) & two_queues::COMPUTE_STATES;
                if real != target {
                    post_barriers.push(transition(&copy.texture, host_state(real), host_state(target)));
                }
                copy.state.store(target, Ordering::Relaxed);
            }
        }

        let has_work = !twin_syncs.is_empty()
            || !to_copy.is_empty()
            || !swap_barriers.is_empty()
            || !post_barriers.is_empty();
        if !has_work && !plan_handoff {
            return;
        }
        let mut recorded_prelude: Option<Prelude> = None;
        if has_work {
            let Some(prelude) = self.take_handoff_prelude() else {
                fail(format_args!("no Direct handoff prelude for async compute transition"));
            };
            let (allocator, list, _, _, _) = &prelude;
            // SAFETY: handoff prelude is idle (prior fence reached) and all textures are live.
            let ok = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(&to_copy);
                    }
                    for (depth, twin, colour, mask) in &twin_syncs {
                        if !*colour {
                            record_twin_copy(list, &depth.texture, twin, false, *mask);
                        }
                    }
                    if !swap_barriers.is_empty() {
                        list.ResourceBarrier(&swap_barriers);
                    }
                    for (depth, twin, colour, mask) in &twin_syncs {
                        if *colour {
                            record_twin_copy(list, &depth.texture, twin, true, *mask);
                        }
                    }
                    if !post_barriers.is_empty() {
                        list.ResourceBarrier(&post_barriers);
                    }
                    list.Close()
                })()
            };
            if let Err(e) = ok {
                fail(format_args!("Direct handoff prelude for async compute did not record ({e})"));
            }
            recorded_prelude = Some(prelude);
        }
        // SAFETY: closed Direct command list (if any) and our Direct queue/fences.
        unsafe {
            if let Some(prelude) = recorded_prelude {
                if !twin_syncs.is_empty()
                    && submitted[1] > 0
                    && let Some(cf) = self.compute_fence.as_ref()
                {
                    let _ = self.queue.Wait(cf, submitted[1]);
                }
                self.queue.ExecuteCommandLists(&[Some(prelude.2.clone())]);
                if plan_handoff {
                    submitted[0] += 1;
                    let val = submitted[0];
                    if let Err(e) = self.queue.Signal(&self.fence, val) {
                        fail(format_args!("Direct handoff signal failed ({e})"));
                    }
                    CARD_TARGET[0].fetch_max(val, Ordering::Release);
                    *wait_other = (*wait_other).max(val);
                    self.return_handoff_prelude(prelude, false, val);
                } else {
                    let aux_val = self.aux_sent.fetch_add(1, Ordering::Relaxed) + 1;
                    let af = self.aux_fence.as_ref().unwrap_or(&self.fence);
                    if let Err(e) = self.queue.Signal(af, aux_val) {
                        fail(format_args!("Direct aux handoff signal failed ({e})"));
                    }
                    *aux_wait_compute = (*aux_wait_compute).max(aux_val);
                    self.return_handoff_prelude(prelude, true, aux_val);
                }
            } else if plan_handoff {
                // Keep `submitted[0]` strictly synchronized with `two_queues::Plan::sent[0]`.
                submitted[0] += 1;
                let val = submitted[0];
                if let Err(e) = self.queue.Signal(&self.fence, val) {
                    fail(format_args!("Direct handoff empty signal failed ({e})"));
                }
                CARD_TARGET[0].fetch_max(val, Ordering::Release);
                *wait_other = (*wait_other).max(val);
            }
        }
    }

    /// After a Compute submission signals `compute_fence` at `compute_val`,
    /// runs any deferred depth-twin writebacks (`behind[0]` copy + `plane_dirty`
    /// graphics pass + `SHADER_RESOURCE` settle) on the Direct queue so graphics
    /// passes and depth copies never execute on a `COMPUTE` command list.
    /// Returns the `aux_fence` value signalled (`0` if nothing was needed).
    fn emit_direct_twin_post(&self, runs: &[&HostList], compute_val: u64) -> u64 {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |s: u32| D3D12_RESOURCE_STATES(s as i32);

        let mut written = Vec::new();
        for list in runs {
            if !list.has_compute_twins.load(Ordering::Acquire) {
                continue;
            }
            let mut twins = list.compute_twins.lock().unwrap_or_else(|e| e.into_inner());
            for u in twins.values_mut().filter(|u| u.behind[0] != 0 || u.plane_dirty != 0) {
                let copy_mask = std::mem::take(&mut u.behind[0]);
                let plane_mask = std::mem::take(&mut u.plane_dirty);
                if copy_mask != 0 {
                    u.twin.behind[0].fetch_and(!copy_mask, Ordering::Relaxed);
                }
                if plane_mask != 0 {
                    u.twin.plane_dirty.fetch_and(!plane_mask, Ordering::Relaxed);
                }
                written.push((u.depth.clone(), u.twin.clone(), copy_mask, plane_mask));
            }
        }
        if written.is_empty() {
            return 0;
        }
        let Some(prelude) = self.take_handoff_prelude() else {
            fail(format_args!("no Direct prelude for async compute twin writeback"));
        };
        let (allocator, list, _, _, _) = &prelude;
        // SAFETY: prelude is idle; all textures and twin resources are live.
        let ok = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                let move_tex = |tex: &crate::resource::HostTexture, wanted: u32| {
                    let wanted = legal_for(tex.flags(), wanted);
                    let was = tex.state.swap(wanted, Ordering::Relaxed);
                    if was != wanted {
                        list.ResourceBarrier(&[transition(&tex.texture, host_state(was), host_state(wanted))]);
                    }
                };
                for (depth, twin, copy_mask, plane_mask) in &written {
                    if *copy_mask != 0 {
                        move_tex(&twin.colour, COPY_SOURCE);
                        move_tex(depth, COPY_DEST);
                        record_twin_copy(list, &depth.texture, twin, false, *copy_mask);
                        move_tex(&twin.colour, UNORDERED_ACCESS);
                    }
                    if *plane_mask != 0
                        && let Some(plane) = &twin.plane
                    {
                        move_tex(depth, DEPTH_WRITE);
                        move_tex(plane, PIXEL_SHADER_RESOURCE);
                        record_plane_pass(list, None, &depth.texture, twin, *plane_mask);
                        move_tex(plane, UNORDERED_ACCESS);
                    }
                    move_tex(depth, SHADER_RESOURCE);
                }
                list.Close()
            })()
        };
        if let Err(e) = ok {
            fail(format_args!("Direct twin post-pass for async compute did not record ({e})"));
        }
        let aux_val = self.aux_sent.fetch_add(1, Ordering::Relaxed) + 1;
        // SAFETY: Direct waits for Compute's `compute_val`, executes the closed list, and signals `aux_fence`.
        unsafe {
            if let Some(cf) = self.compute_fence.as_ref()
                && compute_val > 0
            {
                let _ = self.queue.Wait(cf, compute_val);
            }
            self.queue.ExecuteCommandLists(&[Some(prelude.2.clone())]);
            let af = self.aux_fence.as_ref().unwrap_or(&self.fence);
            if let Err(e) = self.queue.Signal(af, aux_val) {
                fail(format_args!("Direct twin post-pass signal failed ({e})"));
            }
        }
        self.return_handoff_prelude(prelude, true, aux_val);
        aux_val
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
    ) -> Option<(std::sync::MutexGuard<'a, [u64; 2]>, Sent)> {
        let called = std::time::Instant::now();
        // The title's writes of views left to the slots' locks
        // (`VICTORY_MIRROR_OWE=1`): made before these lists are prepared and
        // sent, as the title wrote them before it sent the lists. (Before the
        // submission lock: making a view may make its texture's host copy.)
        crate::descriptor::settle_owed();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            let id = run.take_upscale();
            if id != 0 {
                crate::streamline::submitted(id);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        let was_working = working(true);
        submitting(1, runs.len());
        // The round of the heaps' records asked for when the title submitted
        // these lists, if that is known (`crate::heap_marks`, 0: not).
        let heaps_mark = if late { crate::heap_marks::needed() } else { 0 };
        // Else with [`heap_sync_first`]: the heaps' records begun now, beside
        // the planning of steps done on the card and the look at flights.
        let first_heaps = (late && heaps_mark == 0 && heap_sync_first()).then(crate::descriptor::begin_sync_heaps);
        let ahead = Split::begin();
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        // Whether every list in this submission is a real `COMPUTE` command list
        // (`VICTORY_ASYNC_QUEUE=1`). Passed to `card_steps` and `card_before` so
        // helper lists match the submission's queue type.
        let all_compute = two_queues::real()
            && self.has_compute()
            && !runs.is_empty()
            && runs.iter().all(|l| l.is_compute());
        let actual_engine = if all_compute {
            two_queues::Engine::Compute
        } else {
            two_queues::Engine::Direct
        };
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let card_outcome = if late {
            self.card_steps(runs, all_compute)
        } else {
            card_steps::Outcome::Refused
        };
        let card_refused = matches!(card_outcome, card_steps::Outcome::Refused);
        let own = match card_outcome {
            card_steps::Outcome::Taken(taken) => Some(taken),
            card_steps::Outcome::Unblocked | card_steps::Outcome::Refused => None,
        };
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        let mut waited_for_flights = false;
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if card_refused
            && let Some(why) = late_blocked(runs)
        {
            waited_for_flights = true;
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read (or hold
                // an in-place read that a CPU copy would overwrite) have landed.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none()
                        && !card_steps::copied_read(&card_steps::Copies::new(card_steps::copied_spans(line, runs)), runs)
                        && !card_steps::war_blocked(&line.in_place_reads, runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted. (Begun first:
        // again after a wait for flights, whose landings wrote title memory,
        // as the round began here saw them; the first is not waited for.)
        // With a mark (`crate::heap_marks`): that round, unless the
        // submission waited for flights, whose landings came after it.
        let heaps_synced = match first_heaps {
            Some(first) if !waited_for_flights => {
                HEAP_SYNC_FIRST[0].fetch_add(1, Ordering::Relaxed);
                first
            }
            first => {
                if let Some(first) = first {
                    HEAP_SYNC_FIRST[1].fetch_add(1, Ordering::Relaxed);
                    std::mem::forget(first);
                }
                if heaps_mark != 0 && !waited_for_flights {
                    crate::descriptor::begin_sync_heaps_after(heaps_mark)
                } else {
                    crate::descriptor::begin_sync_heaps()
                }
            }
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        // The plan for two queues: the textures' states before the preludes
        // move them.
        let probe = two_queues::on().then(|| two_queues::probe(runs));
        stage.next("submit: the sweep");
        let behind = late && flying();
        // Every `sweep()` callee is safe while flights are in the air (idle
        // shadows, resources, and texture staging buffers all retire behind
        // `bury_lag`, and pooled heaps/chunks rest after GPU completion). Only
        // the opt-in `upcheck::at_rest` diagnostic needs a full GPU drain.
        static UPCHECK_RESTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if upcheck::on() {
            if !behind {
                upcheck::at_rest(self);
                UPCHECK_RESTED.store(now_ms(), Ordering::Relaxed);
            } else if late_free_present() && now_ms() > UPCHECK_RESTED.load(Ordering::Relaxed) + 1500 {
                self.settle(&mut submitted, WHY_SYNC);
                upcheck::at_rest(self);
                UPCHECK_RESTED.store(now_ms(), Ordering::Relaxed);
            }
        }
        sweep();
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        // The helpers awake from here to the end (`VICTORY_PASSES_HOT`,
        // `crate::shadow::passes_hot_us`): this submission's passes find
        // them so, the waking overlapping the asking below.
        let _hot = crate::shadow::hot();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        if war_check::tracking() {
            war_check::submission(this_submission);
            if !war_check::on() && this_submission.is_multiple_of(256) {
                war_check::prune();
            }
        }
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::reused();
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges
        // (fused with `refresh_front`'s per-part spans & due textures in one pass).
        if crate::watch::once() {
            batch.copy_spans(runs, &parts, refresh_front(), behind);
            let Batch { spans, ranges, .. } = &mut batch;
            ranges.clear();
            // Pass both write-watched and guarded-view spans so `ask_once` batches
            // `GetWriteWatch` AND hoists `MEM_MAPPED` view re-guarding in one pass.
            ranges.extend(spans.iter().filter(|s| s.0.is_watched_any()).map(|s| (s.1, s.2)));
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            crate::watch::ask_once(&batch.ranges);
            split.part(0);
            // `VICTORY_ONE_SIDE_WAIT=1`: behind flights, a refresh that changes a host copy
            // with one side waits until they have landed: the card reads that copy where the
            // refresh writes it ([`one_side_wait`]).
            match if behind { one_side_level() } else { 0 } {
                1 if one_side_changed(&batch.spans) => {
                    let settling = std::time::Instant::now();
                    self.settle(&mut submitted, WHY_STALE);
                    crate::watch::ask_once(&batch.ranges);
                    settled += settling.elapsed();
                    one_side_waited(settling.elapsed());
                }
                2 => {
                    let reader = one_side_readers(&batch.spans);
                    if reader > FINISHED.load(Ordering::Acquire) {
                        let waiting = std::time::Instant::now();
                        wait_finished(reader);
                        settled += waiting.elapsed();
                        one_side_waited(waiting.elapsed());
                    }
                }
                _ => {}
            }
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { batch.stale_under_flights() } else { Vec::new() };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &batch.ranges);
                settled += settling.elapsed();
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        split.part(1);
        let wm_before_flush = crate::watch::journal_watermark();
        // What flights in the air may write.
        let air = line().written.clone();
        stage.next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        stage.next("submit: the lists' steps");
        let mut compute_uploads: Vec<Vec<(crate::texture::PreludeUpload, bool)>> =
            if all_compute { Vec::with_capacity(runs.len()) } else { Vec::new() };
        let elide_empty = elide_empty_enabled();
        for list in runs {
            if list.has_steps(STEP_ANY_COPY) {
                list.run_deferred(&mut batch, &air, |i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            }
            // (None unless `VICTORY_PRELUDE_UPLOADS=1`.)
            let uploads = list.prelude_uploads(&mut batch);
            if all_compute {
                compute_uploads.push(uploads);
            } else {
                firsts.push(lists.len());
                if let Some(prelude) = list.prelude(&uploads) {
                    lists.push(Some(prelude));
                }
                if !elide_empty || !list.elidable || list.has_gpu_cmds() {
                    lists.push(Some(list.cmd_list.clone()));
                }
            }
        }
        stage.next("submit: the last refreshes");
        batch.flush_with_fills();
        if stale_fills::on() {
            stale_fills::prepared(this_submission);
        }
        note_refreshed_clean(&batch.spans, wm_before_flush);
        crate::watch::ask_once_end();
        split.part(2);
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = batch.take_declared();
        let mut card = self.card_before(&declared, &picked, flown, actual_engine);
        let placement = if let Some(probe) = probe {
            let finished = FINISHED.load(Ordering::Acquire);
            if two_queues::real() && self.has_compute() {
                let card_shadows: &[usize] = card.as_ref().map_or(&[], |c| c.shadows.as_slice());
                let steps_wait_other = own.as_ref().map_or(0, |o| o.wait_other(actual_engine));
                Some(two_queues::place_real(
                    probe,
                    this_submission,
                    card_shadows,
                    steps_wait_other,
                    runs.len(),
                    finished,
                ))
            } else {
                two_queues::place(probe, this_submission, card.is_some(), own.is_some(), runs.len(), finished);
                None
            }
        } else {
            None
        };
        let mut wait_other = placement.map_or(0, |p| p.wait_other);
        let mut aux_wait_compute = 0u64;
        if all_compute {
            let plan_handoff = placement.is_some_and(|p| p.handoff_needed);
            self.emit_direct_handoff(
                runs,
                &compute_uploads,
                &mut submitted,
                plan_handoff,
                &mut wait_other,
                &mut aux_wait_compute,
            );
            // Now every texture referenced by `runs` or `compute_uploads` is
            // guaranteed to be in a compute-legal state (`& !COMPUTE_STATES == 0`).
            for (list, uploads) in runs.iter().zip(&compute_uploads) {
                firsts.push(lists.len());
                if let Some(prelude) = list.prelude(uploads) {
                    lists.push(Some(prelude));
                }
                if !elide_empty || !list.elidable || list.has_gpu_cmds() {
                    lists.push(Some(list.cmd_list.clone()));
                }
            }
        } else if placement.is_some_and(|p| p.handoff_needed) {
            // Defensive lockstep guard: keep `submitted[0]` matching `Plan::sent[0]`.
            submitted[0] += 1;
            // SAFETY: our Direct queue and fence under `self.submitted`.
            let _ = unsafe { self.queue.Signal(&self.fence, submitted[0]) };
            CARD_TARGET[0].fetch_max(submitted[0], Ordering::Release);
        }
        // The bytes the sends take are all in (`send::async_take`: the kept
        // threads copied them while the lists were recorded): from here on
        // CPU sides are written again, and the lists go to the card.
        if let Some(sends) = card.as_mut().and_then(|c| c.sends.as_mut()) {
            sends.taken();
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        let card_sync_sent = card.as_ref().filter(|c| c.sync.is_some()).map_or(0, |c| c.sent_as);
        if let Some(sync) = card.as_ref().and_then(|c| c.sync.clone()) {
            lists.insert(0, Some(sync));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        split.part(4);
        stage.next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        let plan_engine = placement.map_or(actual_engine, |p| p.engine);
        let exec_queue = self.queue_of(actual_engine);
        let other_engine = match actual_engine {
            two_queues::Engine::Direct => two_queues::Engine::Compute,
            two_queues::Engine::Compute => two_queues::Engine::Direct,
        };
        // When it runs on the card, for the timeline (Direct-only helper lists).
        #[cfg(feature = "diagnostics")]
        let stamp = (!lists.is_empty() && actual_engine == two_queues::Engine::Direct)
            .then(stamps::take)
            .flatten();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            let empty_reuse = lists.is_empty() && !two_queues::real() && placement.is_none();
            let signal_val = if empty_reuse {
                submitted[plan_engine as usize]
            } else {
                submitted[plan_engine as usize] + 1
            };
            #[cfg(feature = "diagnostics")]
            if !lists.is_empty()
                && actual_engine == two_queues::Engine::Direct
                && let Some([front, behind]) = self.span_lists(signal_val)
            {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            if !empty_reuse {
                let mut valid_parts: Vec<usize> = parts.iter().copied().filter(|&n| n > 0 && n < runs.len()).collect();
                valid_parts.sort_unstable();
                valid_parts.dedup();
                // SAFETY: closed lists matching `exec_queue`'s type; fences are ours.
                let signalled = unsafe {
                    if plan_engine == actual_engine {
                        if wait_other > 0 {
                            let _ = exec_queue.Wait(self.fence_of(other_engine), wait_other);
                        }
                    } else {
                        let plan_val = submitted[plan_engine as usize];
                        if plan_val > 0 {
                            let _ = exec_queue.Wait(self.fence_of(plan_engine), plan_val);
                        }
                    }
                    if actual_engine == two_queues::Engine::Compute && aux_wait_compute > 0 {
                        let _ = exec_queue.Wait(self.aux_fence.as_ref().unwrap_or(&self.fence), aux_wait_compute);
                    }
                    if lists.is_empty() {
                        // Empty submission under `two_queues::real()`: skip
                        // `ExecuteCommandLists(&[])` while keeping `submitted`
                        // in 1:1 lockstep with `two_queues::Plan`.
                    } else if !valid_parts.is_empty()
                        && coalesce_cuts(self)
                        && let Some(joints) = self.joint_barriers_for(actual_engine)
                    {
                        let mut coalesced: Vec<Option<ID3D12CommandList>> =
                            Vec::with_capacity(lists.len() + valid_parts.len());
                        let mut hard_cuts: Vec<usize> = Vec::new();
                        let mut written_since_barrier: ByCopy<()> = ByCopy::default();
                        let mut seen_cmds: ByCopy<()> =
                            ByCopy::with_capacity_and_hasher(lists.len(), Default::default());
                        let any_picked = !picked.written.is_empty();
                        let mut joint_used = 0usize;
                        let collect_written = |part_runs: &[&HostList], out: &mut ByCopy<()>| {
                            for run in part_runs {
                                if !run.has_steps(STEP_GPU_WRITE | STEP_PLACED) {
                                    continue;
                                }
                                for step in &run.deferred().copies {
                                    let key = match step {
                                        Step::GpuWrite(shadow, ..) => std::sync::Arc::as_ptr(shadow) as usize,
                                        Step::Placed(p) => std::sync::Arc::as_ptr(&p.shadow) as usize,
                                        _ => continue,
                                    };
                                    out.insert(key, ());
                                }
                            }
                        };
                        let part_overlaps = |part_runs: &[&HostList], written: &ByCopy<()>| -> bool {
                            if written.is_empty() {
                                return false;
                            }
                            const TOUCHES: u16 = STEP_REFRESH | STEP_GPU_WRITE | STEP_PLACED;
                            for run in part_runs {
                                let d = run.deferred();
                                if !d.kept_shadows.is_empty() {
                                    let hit = if written.len() <= d.kept_shadows.len() {
                                        written.keys().any(|k| d.kept_shadows.contains_key(k))
                                    } else {
                                        d.kept_shadows.keys().any(|k| written.contains_key(k))
                                    };
                                    if hit {
                                        return true;
                                    }
                                }
                                if run.has_steps(TOUCHES) {
                                    for step in &d.copies {
                                        let key = match step {
                                            Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) => {
                                                std::sync::Arc::as_ptr(shadow) as usize
                                            }
                                            Step::Placed(p) => std::sync::Arc::as_ptr(&p.shadow) as usize,
                                            _ => continue,
                                        };
                                        if written.contains_key(&key) {
                                            return true;
                                        }
                                    }
                                }
                            }
                            false
                        };
                        // Part 0 (includes any prepended sync / timestamp / span list).
                        // Zero-clone move: `lists` is not used again after this `late` branch.
                        let first_cut = firsts[valid_parts[0]];
                        for cmd in &mut lists[..first_cut] {
                            if let Some(c) = cmd.as_ref() {
                                seen_cmds.insert(c.as_raw() as usize, ());
                            }
                            coalesced.push(cmd.take());
                        }
                        collect_written(&runs[..valid_parts[0]], &mut written_since_barrier);
                        // Subsequent parts: elide cut when buffer-disjoint, insert a pre-recorded
                        // joint barrier when overlapping, or keep a hard cut if a command list
                        // pointer repeats or the joint barrier pool is exhausted.
                        for (k, &p_start) in valid_parts.iter().enumerate() {
                            let p_end = valid_parts.get(k + 1).copied().unwrap_or(runs.len());
                            let list_start = firsts[p_start];
                            let list_end = valid_parts
                                .get(k + 1)
                                .and_then(|&n| firsts.get(n).copied())
                                .unwrap_or(lists.len());
                            let dup_cmd = lists[list_start..list_end]
                                .iter()
                                .flatten()
                                .any(|c| seen_cmds.contains_key(&(c.as_raw() as usize)));
                            let hazard = any_picked || part_overlaps(&runs[p_start..p_end], &written_since_barrier);
                            if dup_cmd {
                                hard_cuts.push(coalesced.len());
                                seen_cmds.clear();
                                written_since_barrier.clear();
                                COALESCED_CUTS[2].fetch_add(1, Ordering::Relaxed);
                            } else if !hazard {
                                COALESCED_CUTS[0].fetch_add(1, Ordering::Relaxed);
                            } else if joint_used < joints.len() {
                                coalesced.push(Some(joints[joint_used].clone()));
                                joint_used += 1;
                                written_since_barrier.clear();
                                COALESCED_CUTS[1].fetch_add(1, Ordering::Relaxed);
                            } else {
                                hard_cuts.push(coalesced.len());
                                seen_cmds.clear();
                                written_since_barrier.clear();
                                COALESCED_CUTS[2].fetch_add(1, Ordering::Relaxed);
                            }
                            for cmd in &mut lists[list_start..list_end] {
                                if let Some(c) = cmd.as_ref() {
                                    seen_cmds.insert(c.as_raw() as usize, ());
                                }
                                coalesced.push(cmd.take());
                            }
                            collect_written(&runs[p_start..p_end], &mut written_since_barrier);
                        }
                        let mut from = 0;
                        let mut sent_sync = false;
                        for to in hard_cuts.into_iter().chain([coalesced.len()]) {
                            if from < to {
                                if !sent_sync && card_sync_sent != 0 {
                                    let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                                    exec_queue.ExecuteCommandLists(&coalesced[from..to]);
                                    *order = (*order).max(card_sync_sent);
                                    sent_sync = true;
                                } else {
                                    exec_queue.ExecuteCommandLists(&coalesced[from..to]);
                                }
                                from = to;
                            }
                        }
                    } else {
                        let cuts: Vec<usize> = valid_parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
                        let mut from = 0;
                        let mut sent_sync = false;
                        for to in cuts.into_iter().chain([lists.len()]) {
                            if from < to {
                                if !sent_sync && card_sync_sent != 0 {
                                    let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                                    exec_queue.ExecuteCommandLists(&lists[from..to]);
                                    *order = (*order).max(card_sync_sent);
                                    sent_sync = true;
                                } else {
                                    exec_queue.ExecuteCommandLists(&lists[from..to]);
                                }
                                from = to;
                            }
                        }
                    }
                    submitted[plan_engine as usize] = signal_val;
                    if plan_engine == actual_engine {
                        exec_queue.Signal(self.fence_of(actual_engine), signal_val)
                    } else {
                        let aux_val = self.aux_sent.fetch_add(1, Ordering::Relaxed) + 1;
                        let af = self.aux_fence.as_ref().unwrap_or(&self.fence);
                        let pq = self.queue_of(plan_engine);
                        exec_queue
                            .Signal(af, aux_val)
                            .and_then(|()| pq.Wait(af, aux_val))
                            .and_then(|()| pq.Signal(self.fence_of(plan_engine), signal_val))
                    }
                };
                awake::sent(&self.device);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, signal_val, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
                self.card_sent(plan_engine, signal_val);
                if let Err(e) = signalled {
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                }
            }
            stage.next("submit: noting what is in the air");
            if all_compute && runs.iter().any(|l| l.has_compute_twins.load(Ordering::Acquire)) {
                let compute_val = if plan_engine == two_queues::Engine::Compute {
                    signal_val
                } else {
                    submitted[1]
                };
                let _ = self.emit_direct_twin_post(runs, compute_val);
            }
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            let mut writes = Vec::new();
            for list in runs {
                if !list.has_steps(STEP_WRITE | STEP_TEX_BACK) {
                    continue;
                }
                let d = list.deferred();
                texture_back_ranges.extend(d.texture_backs.iter().map(crate::texback::Back::range));
                writes.extend_from_slice(&d.writes);
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                engine: plan_engine,
                fence: signal_val,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let mut sync_sent_ahead = false;
        #[cfg(not(feature = "diagnostics"))]
        let sync_sent_ahead = false;
        if !lists.is_empty() || placement.is_some() {
            // SAFETY: cross-queue fence waits before synchronous execution.
            unsafe {
                if plan_engine == actual_engine {
                    if wait_other > 0 {
                        let _ = exec_queue.Wait(self.fence_of(other_engine), wait_other);
                    }
                } else {
                    let plan_val = submitted[plan_engine as usize];
                    if plan_val > 0 {
                        let _ = exec_queue.Wait(self.fence_of(plan_engine), plan_val);
                    }
                }
                if actual_engine == two_queues::Engine::Compute && aux_wait_compute > 0 {
                    let _ = exec_queue.Wait(self.aux_fence.as_ref().unwrap_or(&self.fence), aux_wait_compute);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            if let Some(&prefix_end) = firsts.first()
                && prefix_end > 0
            {
                // Run any prepended sync / timestamp prefix ahead of per-list timing groups.
                // SAFETY: closed lists; live queue.
                unsafe {
                    if card_sync_sent != 0 {
                        let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                        exec_queue.ExecuteCommandLists(&lists[..prefix_end]);
                        *order = (*order).max(card_sync_sent);
                    } else {
                        exec_queue.ExecuteCommandLists(&lists[..prefix_end]);
                    }
                }
                sync_sent_ahead = true;
            }
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        submitting(2, runs.len());
        let mut final_val = 0u64;
        let mut sync_executed = sync_sent_ahead;
        for (i, group) in groups.iter().enumerate() {
            let is_last = i + 1 == groups.len();
            if group.is_empty() {
                // Never pass an empty slice `&[]` to `ExecuteCommandLists`.
                if !is_last || (!sync_executed && placement.is_none()) {
                    continue;
                }
                if placement.is_some() || sync_sent_ahead {
                    // SAFETY: fences and event are ours.
                    unsafe {
                        submitted[plan_engine as usize] += 1;
                        let v = submitted[plan_engine as usize];
                        final_val = v;
                        let signalled = if plan_engine == actual_engine {
                            exec_queue.Signal(self.fence_of(actual_engine), v)
                        } else {
                            let aux_val = self.aux_sent.fetch_add(1, Ordering::Relaxed) + 1;
                            let af = self.aux_fence.as_ref().unwrap_or(&self.fence);
                            let pq = self.queue_of(plan_engine);
                            exec_queue
                                .Signal(af, aux_val)
                                .and_then(|()| pq.Wait(af, aux_val))
                                .and_then(|()| pq.Signal(self.fence_of(plan_engine), v))
                        };
                        if let Err(e) = signalled {
                            tracing::warn!(error = %e, "host submission signal failed");
                        }
                        self.card_sent(plan_engine, v);
                        let started = std::time::Instant::now();
                        match self.fence_of(plan_engine).SetEventOnCompletion(v, self.event) {
                            Ok(()) => {
                                working(false);
                                #[cfg(feature = "diagnostics")]
                                let _card = crate::timeline::card_wait(Some(v));
                                WaitForSingleObject(self.event, INFINITE);
                                stood(started);
                                working(true);
                            }
                            Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                        }
                    }
                }
                continue;
            }
            let started = std::time::Instant::now();
            // SAFETY: non-empty closed lists; the fences and event are ours.
            unsafe {
                if !sync_executed && card_sync_sent != 0 {
                    let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    exec_queue.ExecuteCommandLists(group);
                    *order = (*order).max(card_sync_sent);
                } else {
                    exec_queue.ExecuteCommandLists(group);
                }
                sync_executed = true;
                let (wait_fence, wait_val, clock_val) = if !is_last
                    && let Some(af) = self.aux_fence.as_ref()
                {
                    let v = self.aux_sent.fetch_add(1, Ordering::Relaxed) + 1;
                    let _ = exec_queue.Signal(af, v);
                    (af, v, 0)
                } else {
                    submitted[plan_engine as usize] += 1;
                    let v = submitted[plan_engine as usize];
                    if is_last {
                        final_val = v;
                    }
                    let signalled = if plan_engine == actual_engine {
                        exec_queue.Signal(self.fence_of(actual_engine), v)
                    } else {
                        let aux_val = self.aux_sent.fetch_add(1, Ordering::Relaxed) + 1;
                        let af = self.aux_fence.as_ref().unwrap_or(&self.fence);
                        let pq = self.queue_of(plan_engine);
                        exec_queue
                            .Signal(af, aux_val)
                            .and_then(|()| pq.Wait(af, aux_val))
                            .and_then(|()| pq.Signal(self.fence_of(plan_engine), v))
                    };
                    if let Err(e) = signalled {
                        tracing::warn!(error = %e, "host submission signal failed");
                    }
                    (self.fence_of(plan_engine), v, v)
                };
                self.card_sent(plan_engine, clock_val);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, wait_val, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
                match wait_fence.SetEventOnCompletion(wait_val, self.event) {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(wait_val));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { exec_queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { exec_queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        if all_compute && runs.iter().any(|l| l.has_compute_twins.load(Ordering::Acquire)) {
            let post_aux = self.emit_direct_twin_post(runs, final_val);
            if post_aux > 0 {
                // SAFETY: wait for synchronous Direct twin post-pass before returning.
                unsafe {
                    let af = self.aux_fence.as_ref().unwrap_or(&self.fence);
                    wait_host_fence(af, post_aux, self.event, "sync compute twin post");
                }
            }
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        batch.give_back();
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// Selects the pre-recorded immutable joint-barrier pool matching `engine`
    /// (`Direct` vs `Compute`).
    fn joint_barriers_for(&self, engine: two_queues::Engine) -> Option<&[ID3D12CommandList]> {
        match engine {
            two_queues::Engine::Direct => self.joint_barriers(),
            two_queues::Engine::Compute => self.compute_joint_barriers(),
        }
    }

    /// Pre-recorded immutable Direct joint-barrier command lists (`JOINT_POOL_LEN`
    /// distinct closed `ID3D12CommandList`s sharing one never-reset allocator)
    /// used when coalescing overlapping joined submission parts into one
    /// `ExecuteCommandLists` call. Stage-scoped to shader/IA/indirect/copy
    /// buffer hazards (avoiding ROP color/depth pipeline stalls).
    fn joint_barriers(&self) -> Option<&[ID3D12CommandList]> {
        self.joint_barriers
            .get_or_init(|| {
                // SAFETY: plain D3D12 allocator + command list creation and barrier recording.
                unsafe {
                    let allocator: ID3D12CommandAllocator = self
                        .device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                        .ok()?;
                    let mut lists = Vec::with_capacity(JOINT_POOL_LEN);
                    for i in 0..JOINT_POOL_LEN {
                        let list: ID3D12GraphicsCommandList = self
                            .device
                            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                            .ok()?;
                        name(&list, || format!("joined parts barrier {i}"));
                        let list7: Option<ID3D12GraphicsCommandList7> = list.cast().ok();
                        place::global_barrier(
                            self,
                            &list,
                            list7.as_ref(),
                            D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_ALL_SHADING
                                | D3D12_BARRIER_SYNC_VERTEX_SHADING
                                | D3D12_BARRIER_SYNC_INDEX_INPUT
                                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
                                | D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_VERTEX_BUFFER
                                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
                                | D3D12_BARRIER_ACCESS_INDEX_BUFFER
                                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        );
                        list.Close().ok()?;
                        let cmd: ID3D12CommandList = list.cast().ok()?;
                        lists.push(cmd);
                    }
                    Some((allocator, lists))
                }
            })
            .as_ref()
            .map(|(_, lists)| lists.as_slice())
    }

    /// Pre-recorded immutable Compute joint-barrier command lists for coalescing
    /// overlapping joined parts on the async compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
    fn compute_joint_barriers(&self) -> Option<&[ID3D12CommandList]> {
        self.compute_joint_barriers
            .get_or_init(|| {
                // SAFETY: plain D3D12 compute allocator + command list creation and barrier recording.
                unsafe {
                    let allocator: ID3D12CommandAllocator = self
                        .device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                        .ok()?;
                    let mut lists = Vec::with_capacity(JOINT_POOL_LEN);
                    for i in 0..JOINT_POOL_LEN {
                        let list: ID3D12GraphicsCommandList = self
                            .device
                            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
                            .ok()?;
                        name(&list, || format!("joined compute parts barrier {i}"));
                        let list7: Option<ID3D12GraphicsCommandList7> = list.cast().ok();
                        place::global_barrier(
                            self,
                            &list,
                            list7.as_ref(),
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING
                                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
                                | D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
                                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        );
                        list.Close().ok()?;
                        let cmd: ID3D12CommandList = list.cast().ok()?;
                        lists.push(cmd);
                    }
                    Some((allocator, lists))
                }
            })
            .as_ref()
            .map(|(_, lists)| lists.as_slice())
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        #[cfg(feature = "diagnostics")]
        if let (Some(r), Some(d)) = (resource, desc) {
            // SAFETY: a live resource.
            let own = unsafe { r.GetDesc() }.Format.0 as u32;
            crate::resource::note_cast("render target", own, d.Format.0 as u32);
        }
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.rtv_base + (slot * self.rtv_size) as usize,
        };
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
        }
        handle
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.dsv_base + (slot * self.dsv_size) as usize,
        };
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
        }
        handle
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        let _closing = crate::timeline::span("closing a host list");
        self.left_open[0].store(0, Ordering::Release);
        self.flush_indirect();
        self.flush_pending_barriers_only();
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        self.flush_pending_barriers_only();
        self.take_coming();
        self.finalize_deferred();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
            self.mark_gpu_cmd();
        }
        if self.elidable && elide_empty_enabled() && !self.d3d_cmds.load(Ordering::Acquire) {
            self.elided_open.store(true, Ordering::Release);
            return;
        }
        self.elided_open.store(false, Ordering::Release);
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        if found.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        let mut added_refresh = false;
        let mut to_splice = Vec::with_capacity(found.len());
        for (shadow, from, to) in found {
            if shadow.in_place() {
                let key = std::sync::Arc::as_ptr(&shadow) as usize;
                deferred.kept_shadows.entry(key).or_insert(shadow);
            } else if from < to {
                to_splice.push(Step::Refresh(shadow, from as usize, (to - from) as usize));
                added_refresh = true;
            }
        }
        if added_refresh {
            deferred.copies.splice(at..at, to_splice);
            self.note_step(STEP_REFRESH);
        }
    }

    /// Compacts duplicate/overlapping/adjacent `Step::Refresh` entries within each
    /// barrier-free segment and builds [`Deferred::summary`] once on the recording
    /// thread when the list closes, cutting `victory-submit`'s `copy_spans` and
    /// `run_deferred` walks without widening disjoint refresh gaps.
    fn finalize_deferred(&self) {
        let kinds = self.step_kinds.load(Ordering::Relaxed);
        if (kinds & (STEP_REFRESH | STEP_GPU_WRITE | STEP_TEXTURE)) == 0 {
            let mut deferred = self.deferred();
            deferred.summary.shadows.clear();
            deferred.summary.textures.clear();
            deferred.summary_built = true;
            return;
        }
        let mut deferred = self.deferred();
        let Deferred {
            copies,
            kept_shadows,
            summary,
            summary_built,
            ..
        } = &mut *deferred;
        summary.shadows.clear();
        summary.textures.clear();

        // Phase 1: Compact `Step::Refresh` within barrier-free segments (coalescing
        // only exact duplicates, overlapping, or adjacent ranges for the same
        // shadow, and hoisting any `in_place()` shadow into `kept_shadows`).
        if (kinds & STEP_REFRESH) != 0 && !copies.is_empty() {
            let old = std::mem::take(copies);
            copies.reserve(old.len());
            let mut open_refreshes: ByCopy<Vec<usize>> = ByCopy::default();
            for step in old {
                match step {
                    Step::Refresh(shadow, addr, len) => {
                        if shadow.in_place() {
                            let key = std::sync::Arc::as_ptr(&shadow) as usize;
                            kept_shadows.entry(key).or_insert(shadow);
                            continue;
                        }
                        if len == 0 {
                            continue;
                        }
                        let key = std::sync::Arc::as_ptr(&shadow) as usize;
                        let mut from = addr;
                        let mut to = addr.saturating_add(len);
                        let list = open_refreshes.entry(key).or_default();
                        let mut merged_into: Option<usize> = None;
                        let mut pos = 0usize;
                        while pos < list.len() {
                            let idx = list[pos];
                            if let Step::Refresh(_, e_addr, e_len) = copies[idx] {
                                let e_to = e_addr.saturating_add(e_len);
                                if from <= e_to && e_addr <= to {
                                    from = from.min(e_addr);
                                    to = to.max(e_to);
                                    if let Some(target) = merged_into {
                                        if let Step::Refresh(_, _, r_len) = &mut copies[idx] {
                                            *r_len = 0;
                                        }
                                        list.swap_remove(pos);
                                        if let Step::Refresh(_, t_addr, t_len) = &mut copies[target] {
                                            *t_addr = from;
                                            *t_len = to - from;
                                        }
                                        continue;
                                    } else {
                                        merged_into = Some(idx);
                                        if let Step::Refresh(_, t_addr, t_len) = &mut copies[idx] {
                                            *t_addr = from;
                                            *t_len = to - from;
                                        }
                                    }
                                }
                            }
                            pos += 1;
                        }
                        if merged_into.is_none() {
                            let idx = copies.len();
                            copies.push(Step::Refresh(shadow, from, to - from));
                            list.push(idx);
                        }
                    }
                    Step::GpuWrite(shadow, addr, len) => {
                        let key = std::sync::Arc::as_ptr(&shadow) as usize;
                        open_refreshes.remove(&key);
                        copies.push(Step::GpuWrite(shadow, addr, len));
                    }
                    step @ (Step::Copy(..) | Step::Placed(_) | Step::Run(_)) => {
                        open_refreshes.clear();
                        copies.push(step);
                    }
                    other => copies.push(other),
                }
            }
            copies.retain(|s| !matches!(s, Step::Refresh(_, _, 0)));
        }

        // Phase 2: Pre-aggregate per-list `ListCopySummary` for `Batch::copy_spans`.
        let mut by_shadow: ByCopy<usize> = ByCopy::default();
        let mut seen_tex: ByCopy<()> = ByCopy::default();
        for step in copies.iter() {
            match step {
                Step::Refresh(shadow, addr, len) => {
                    if shadow.in_place() || *len == 0 {
                        continue;
                    }
                    let (from, to) = (*addr, addr.saturating_add(*len));
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let idx = *by_shadow.entry(key).or_insert_with(|| {
                        let i = summary.shadows.len();
                        summary.shadows.push(ListShadowSummary {
                            shadow: shadow.clone(),
                            all: (from, to),
                            pre_write: (usize::MAX, 0),
                            gpu_written: false,
                        });
                        i
                    });
                    let entry = &mut summary.shadows[idx];
                    if entry.all.0 >= entry.all.1 {
                        entry.all = (from, to);
                    } else {
                        entry.all = (entry.all.0.min(from), entry.all.1.max(to));
                    }
                    if !entry.gpu_written {
                        entry.pre_write = (entry.pre_write.0.min(from), entry.pre_write.1.max(to));
                    }
                }
                Step::GpuWrite(shadow, ..) => {
                    if shadow.in_place() {
                        continue;
                    }
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let idx = *by_shadow.entry(key).or_insert_with(|| {
                        let i = summary.shadows.len();
                        summary.shadows.push(ListShadowSummary {
                            shadow: shadow.clone(),
                            all: (usize::MAX, 0),
                            pre_write: (usize::MAX, 0),
                            gpu_written: true,
                        });
                        i
                    });
                    summary.shadows[idx].gpu_written = true;
                }
                Step::Texture(staging) => {
                    let key = std::sync::Arc::as_ptr(staging) as usize;
                    if seen_tex.insert(key, ()).is_none() {
                        summary.textures.push(staging.clone());
                    }
                }
                _ => {}
            }
        }
        *summary_built = true;
    }

    /// A new host list for one of the title's lists (`crate::list::detach`),
    /// open and empty as it was made or reset: left so, for the title's next
    /// call on its list, a reset, which then has nothing to undo
    /// ([`fresh_open`]); or closed now, as before.
    ///
    /// Each of the title's lists got a new host list at every submission,
    /// closed at once on the submitting thread (an empty list's close, some
    /// 5 us in the driver, 200 a frame) and reset again by the title's reset
    /// (allocator and list) after the reset that made it ready for reuse.
    pub(crate) fn leave_open(&self) {
        if !fresh_open() {
            self.close();
            return;
        }
        // (The marks first: a reset that sees the list left open sees them.)
        self.left_open[1].store(self.epoch() + 1, Ordering::Relaxed);
        self.left_open[0].store(self.title_calls() + 1, Ordering::Release);
        FRESH_OPEN[0].fetch_add(1, Ordering::Relaxed);
    }

    /// A host list taken from one of the title's lists to run
    /// (`crate::list::detach`): closed first if it was left open
    /// ([`HostList::leave_open`]), as it is when the title submits its list
    /// again without a reset.
    pub(crate) fn close_if_left_open(&self) {
        if self.left_open[0].load(Ordering::Acquire) != 0 {
            FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
            self.close();
        }
    }

    /// Whether the list is as [`HostList::leave_open`] left it: nothing was
    /// recorded into it since, as far as its title calls and its epoch say.
    /// It is no longer marked so; one left open that something was recorded
    /// into is closed here, for the reset that follows.
    fn still_left_open(&self) -> bool {
        let calls = self.left_open[0].swap(0, Ordering::AcqRel);
        let epoch = self.left_open[1].swap(0, Ordering::Relaxed);
        if calls == 0 {
            return false;
        }
        if calls == self.title_calls() + 1 && epoch == self.epoch() + 1 {
            return true;
        }
        FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: our list, open; what went into it goes with the reset.
        let _ = unsafe { self.list.Close() };
        false
    }

    /// Whether this command list was created as `D3D12_COMMAND_LIST_TYPE_COMPUTE`
    /// (`VICTORY_ASYNC_QUEUE=1`).
    #[inline]
    pub(crate) fn is_compute(&self) -> bool {
        self.compute
    }

    /// Its prelude to [`PRELUDES`] (or gone, past [`PRELUDES_KEPT`]). Only
    /// after the list's last submission finished.
    pub(crate) fn give_prelude(&self) {
        if !prelude_pool() {
            return;
        }
        let Some(prelude) = self.prelude.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let slot = {
            let ((_, _, _, _, compute), _) = &prelude;
            usize::from(*compute)
        };
        let mut kept = PRELUDES[slot].lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        // Before the epoch moves on below.
        let left_open = self.still_left_open();
        let elided_open = self.elided_open.swap(false, Ordering::AcqRel);
        self.gpu_cmds.store(false, Ordering::Relaxed);
        self.d3d_cmds.store(false, Ordering::Relaxed);
        self.bound_heaps[0].store(0, Ordering::Relaxed);
        self.bound_heaps[1].store(0, Ordering::Relaxed);
        self.epoch.store(next_list_epoch(), Ordering::Relaxed);
        self.gpu_epoch.store(0, Ordering::Relaxed);
        // Conservative cross-list UAV hazard safety: assume prior lists may have written UAVs.
        self.uav_dirty_matrix.store(
            if self.compute {
                UAV_MATRIX_COMPUTE_DIRTY
            } else {
                UAV_MATRIX_ALL_DIRTY
            },
            Ordering::Relaxed,
        );
        if self.shadow_write_seq.swap(0, Ordering::Relaxed) != 0 {
            let mut log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
            log.ranges.clear();
            log.all_dirty_seq = 0;
            log.global_synced_seq = 0;
        }
        self.holding.store(false, Ordering::Relaxed);
        *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if self.has_pending_barriers.swap(false, Ordering::AcqRel) {
            let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
            p.transitions.clear();
            p.uav_global = false;
            p.uav_resources.clear();
            p.enhanced_globals.clear();
            p.enhanced_buffers.clear();
            p.enhanced_textures.clear();
            p.kept.clear();
        }
        if self.copy_phase_active.swap(false, Ordering::AcqRel) {
            let mut c = self.copy_phase.lock().unwrap_or_else(|e| e.into_inner());
            c.active = false;
            c.dst_ranges.clear();
            c.src_ranges.clear();
        }
        self.place_between.lock().unwrap_or_else(|e| e.into_inner()).1 = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        self.upscale.store(0, Ordering::Relaxed);
        self.hudless.store(0, Ordering::Relaxed);
        self.step_kinds.store(0, Ordering::Relaxed);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.deferred() = Deferred::default();
        if self.has_states.swap(false, Ordering::AcqRel) {
            self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.has_writing_twin.store(false, Ordering::Release);
        if self.has_twins.swap(false, Ordering::AcqRel) {
            self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_compute_twins.swap(false, Ordering::AcqRel) {
            self.compute_twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        // Nor runs its prelude: the next submission to need one takes it.
        self.give_prelude();
        // Open and empty since it was made or last reset: the allocator holds
        // nothing, the list nothing recorded (`HostList::leave_open` or
        // `VICTORY_ELIDE_EMPTY`).
        if left_open || elided_open {
            if left_open {
                FRESH_OPEN[1].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew
            // here, where it holds nothing that runs; memory stack by
            // skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0.)
            let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            let (allocator, made) = &mut *allocator;
            let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[0], self.compute);
            // SAFETY: the list is not executing; a fresh allocator is new
            // and empty.
            let reset = unsafe {
                (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| self.list.Reset(&*allocator, None))
            };
            if let Err(e) = reset {
                fail(format_args!("a host command list did not reset ({e})"));
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed. Increments a per-list local counter (unique upper-32-bit
    /// generation allocated per list creation/reset) so recording threads
    /// never bounce a shared global atomic cache line.
    pub(crate) fn changed_something(&self) {
        let prev = self.epoch.fetch_add(1, Ordering::Relaxed);
        if (prev & 0xFFFF_FFFF) == 0xFFFF_FFFE {
            self.epoch.store(next_list_epoch(), Ordering::Relaxed);
        }
    }

    /// Marks that at least one GPU-visible command (draw, dispatch, copy,
    /// clear, resolve, barrier, query) has been recorded onto this list.
    #[inline]
    pub(crate) fn mark_gpu_cmd(&self) {
        self.gpu_cmds.store(true, Ordering::Release);
        self.d3d_cmds.store(true, Ordering::Release);
    }

    /// Marks that at least one D3D12 command (including state-only setters)
    /// has been recorded onto `self.list`, so `close()`/`reset()` must close
    /// and reset it even if no GPU work was recorded.
    #[inline]
    pub(crate) fn mark_d3d_cmd(&self) {
        self.d3d_cmds.store(true, Ordering::Release);
    }

    /// Whether any GPU-visible command has been recorded onto this list since
    /// creation or its last [`HostList::reset`].
    #[inline]
    pub(crate) fn has_gpu_cmds(&self) -> bool {
        self.gpu_cmds.load(Ordering::Acquire)
    }

    /// Last host descriptor heap raw pointers `[view_raw, sampler_raw]` bound
    /// on `self.list` (`0` = none/unknown). Cleared in [`Self::reset`].
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn bound_heaps(&self) -> [usize; 2] {
        [
            self.bound_heaps[0].load(Ordering::Relaxed),
            self.bound_heaps[1].load(Ordering::Relaxed),
        ]
    }

    /// Records the last host descriptor heap raw pointers `[view_raw, sampler_raw]`
    /// bound on `self.list`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn set_bound_heaps(&self, h: [usize; 2]) {
        self.bound_heaps[0].store(h[0], Ordering::Relaxed);
        self.bound_heaps[1].store(h[1], Ordering::Relaxed);
    }

    #[inline]
    fn note_step(&self, bit: u16) {
        if self.step_kinds.load(Ordering::Relaxed) & bit == 0 {
            self.step_kinds.fetch_or(bit, Ordering::Release);
        }
        if (bit & STEP_PLACED) != 0 {
            // `place_copy` recorded a GPU `CopyBufferRegion` overwrite, which
            // is immediately visible without a separate UAV barrier.
            self.mark_gpu_cmd();
            let cur_seq = self.shadow_write_seq.load(Ordering::Acquire);
            if cur_seq != 0 {
                self.shadow_writes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .mark_last_immediate(cur_seq);
            }
        }
    }

    #[inline]
    fn has_steps(&self, mask: u16) -> bool {
        self.step_kinds.load(Ordering::Acquire) & mask != 0
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Cached extended command-list interfaces (avoiding per-call COM `QueryInterface`).
    #[inline]
    pub(crate) fn list2(&self) -> Option<&ID3D12GraphicsCommandList2> {
        self.list2.as_ref()
    }

    #[inline]
    pub(crate) fn list6(&self) -> Option<&ID3D12GraphicsCommandList6> {
        self.list6.as_ref()
    }

    #[inline]
    pub(crate) fn list7(&self) -> Option<&ID3D12GraphicsCommandList7> {
        // Every external caller (`card_steps`, `place`, `ambient`) queries
        // `list7()` immediately before emitting GPU barriers/copies onto `self.list`.
        self.mark_gpu_cmd();
        self.list7.as_ref()
    }

    /// Monotonic counter incremented only when an in-list GPU barrier or copy
    /// is recorded (never on prelude-only `Entry::Vacant` first-use transitions).
    #[inline]
    pub(crate) fn gpu_epoch(&self) -> u64 {
        self.gpu_epoch.load(Ordering::Relaxed)
    }

    /// Whether an indirect execution run is currently held back on this list.
    #[inline]
    pub(crate) fn is_holding(&self) -> bool {
        self.holding.load(Ordering::Relaxed)
    }

    /// Called immediately before recording any in-list GPU barrier or copy.
    /// Flushes any held indirect run FIRST so GPU ordering is preserved, then
    /// advances `gpu_epoch`.
    #[inline]
    pub(crate) fn note_gpu_barrier(&self) {
        self.flush_indirect();
        self.gpu_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// Marks that a shader/compute command on this list may have written a UAV
    /// (all shader stages — backwards-compatible wrapper around [`Self::mark_uav_dirty_stage`]).
    #[inline]
    pub(crate) fn mark_uav_dirty(&self) {
        self.mark_uav_dirty_stage(D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32);
    }

    /// Marks specific `D3D12_BARRIER_SYNC_*` shader stages as having unsynchronized
    /// UAV writes on this list across all downstream consumer buckets.
    #[inline]
    pub(crate) fn mark_uav_dirty_stage(&self, sync_bits: u32) {
        if sync_bits != 0 {
            let p4 = uav_producers_4(sync_bits);
            let mut producers = if p4 != 0 { p4 } else { UAV_PROD_ALL };
            if self.compute {
                producers &= UAV_PROD_CS | UAV_PROD_RT;
                if producers == 0 {
                    producers = UAV_PROD_CS;
                }
            }
            self.uav_dirty_matrix
                .fetch_or(u64::from(producers) * UAV_LANES_BROADCAST_ALL, Ordering::Relaxed);
        }
    }

    /// Bitmask of shader stages with unsynchronized UAV writes (`0` when clean;
    /// includes `D3D12_BARRIER_SYNC_ALL_SHADING` whenever any stage bit is set).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn uav_dirty_sync(&self) -> u32 {
        let matrix = self.uav_dirty_matrix.load(Ordering::Relaxed);
        if matrix != 0 {
            uav_producers_to_sync(fold_producers_4(matrix))
                | (D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32)
        } else {
            0
        }
    }

    /// Whether any UAV write may be unsynchronized for any downstream consumer.
    #[inline]
    pub(crate) fn uav_dirty(&self) -> bool {
        self.uav_dirty_matrix.load(Ordering::Relaxed) != 0
    }

    /// Clears only the exact `(producer_stage, consumer_lane)` entries of
    /// [`Self::uav_dirty_matrix`] actually synchronized by an Enhanced global
    /// barrier `(sb, sa, ab, aa)`.
    #[inline]
    fn clear_uav_dirty_for_global(&self, sb: u32, sa: u32, ab: u32, aa: u32) {
        let uav_bit = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        if ab == 0 || (ab & uav_bit) != 0 {
            let p4 = uav_producers_4(sb);
            let lanes = uav_lanes_cleared_for(sa, aa, self.compute);
            if p4 != 0 && lanes != 0 {
                let clear_mask = u64::from(p4) * lanes;
                self.uav_dirty_matrix.fetch_and(!clear_mask, Ordering::Relaxed);
                // Any global barrier synchronizing UAV writes for `EXECUTE_INDIRECT`
                // (lane 8 = `1 << 32`) or `COMPUTE_SHADING SRV` (lane 6 = `1 << 24`,
                // used by indirect clamp shaders) makes prior GPU buffer writes
                // visible to downstream indirect batches.
                if (lanes & ((1u64 << 32) | (1u64 << 24))) != 0 {
                    self.mark_shadow_sync();
                }
            }
        }
    }

    /// Whether Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`) are
    /// supported and enabled on this command list.
    #[inline]
    pub(crate) fn enhanced_barriers_on(&self) -> bool {
        self.enhanced_barriers
    }

    /// Records a GPU write to title virtual address `[title_start, title_start + len)`
    /// in this list's bounded [`ShadowWriteLog`], catching aliasing across
    /// enclosing outer heaps and placed sub-buffers.
    pub(crate) fn note_shadow_title_write(&self, title_start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let mut log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.shadow_write_seq.load(Ordering::Relaxed) + 1;
        log.note_write(seq, title_start, len);
        self.shadow_write_seq.store(seq, Ordering::Release);
    }

    /// Records a GPU write to `[offset, offset + len)` of `shadow_id` in this
    /// list's bounded [`ShadowWriteLog`], translating to title virtual address.
    #[allow(dead_code)]
    pub(crate) fn note_shadow_write(&self, shadow_id: usize, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        let mut log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.shadow_write_seq.load(Ordering::Relaxed) + 1;
        if let Some((title_from, title_to)) =
            crate::shadow::title_range_of(shadow_id, offset, offset.saturating_add(len))
        {
            log.note_write(seq, title_from, title_to.saturating_sub(title_from));
        } else {
            log.note_unknown(seq);
        }
        self.shadow_write_seq.store(seq, Ordering::Release);
    }

    /// Conservatively marks all buffers as potentially written on GPU (e.g.
    /// `stores_by_address` or computed-index heap UAV stores).
    pub(crate) fn note_unknown_buffer_write(&self) {
        let mut log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.shadow_write_seq.load(Ordering::Relaxed) + 1;
        log.note_unknown(seq);
        self.shadow_write_seq.store(seq, Ordering::Release);
    }

    /// Current monotonic GPU buffer-write sequence number on this list.
    #[inline]
    pub(crate) fn shadow_write_seq(&self) -> u64 {
        self.shadow_write_seq.load(Ordering::Acquire)
    }

    /// Returns `true` if any GPU buffer write recorded after `since_seq` could
    /// have modified `[from, to)` of `shadow_id` (compared by title virtual
    /// address so outer-heap writes properly invalidate placed sub-buffers).
    pub(crate) fn shadow_range_written_since(
        &self,
        shadow_id: usize,
        from: usize,
        to: usize,
        since_seq: u64,
    ) -> bool {
        if from >= to || self.shadow_write_seq.load(Ordering::Acquire) <= since_seq {
            return false;
        }
        let Some((title_from, title_to)) = crate::shadow::title_range_of(shadow_id, from, to) else {
            return true;
        };
        let log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
        log.range_written_since(title_from, title_to, since_seq)
    }

    /// Records a targeted GPU buffer barrier over title VA range
    /// `[title_from, title_to)` so prior unsynchronized writes overlapping that
    /// range become visible to [`Self::shadow_range_written_since`].
    pub(crate) fn note_shadow_barrier(&self, title_from: u64, title_to: u64) {
        let cur_seq = self.shadow_write_seq.load(Ordering::Acquire);
        if cur_seq == 0 {
            return;
        }
        let mut log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
        log.note_barrier(cur_seq, title_from, title_to);
    }

    fn mark_shadow_sync(&self) {
        let seq = self.shadow_write_seq.load(Ordering::Acquire);
        if seq != 0 {
            let mut log = self.shadow_writes.lock().unwrap_or_else(|e| e.into_inner());
            log.global_synced_seq = log.global_synced_seq.max(seq);
        }
    }

    fn flush_pending_locked(&self, p: &mut PendingBarriers) {
        let has_legacy = !p.transitions.is_empty() || p.uav_global || !p.uav_resources.is_empty();
        let has_enhanced = !p.enhanced_globals.is_empty()
            || !p.enhanced_buffers.is_empty()
            || !p.enhanced_textures.is_empty();
        if !has_legacy && !has_enhanced {
            self.has_pending_barriers.store(false, Ordering::Release);
            return;
        }
        if has_legacy {
            if p.uav_global {
                p.transitions.push(uav_barrier(None));
                #[cfg(feature = "diagnostics")]
                crate::copystat::bump(crate::copystat::C::UavBarriersEmitted);
            } else if !p.uav_resources.is_empty() {
                for res in &p.uav_resources {
                    p.transitions.push(uav_barrier(Some(res)));
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::UavBarriersEmitted,
                    p.uav_resources.len() as u64,
                );
            }
            // SAFETY: open command list; every borrowed resource pointer in
            // `p.transitions` is kept live by `p.kept` or `p.uav_resources`.
            unsafe { self.list.ResourceBarrier(&p.transitions) };
            self.mark_gpu_cmd();
            if p.uav_global {
                self.uav_dirty_matrix.store(0, Ordering::Relaxed);
                self.mark_shadow_sync();
            }
        }
        if has_enhanced
            && let Some(list7) = self.list7.as_ref()
        {
            let mut groups: [D3D12_BARRIER_GROUP; 3] = [D3D12_BARRIER_GROUP::default(); 3];
            let mut n = 0usize;
            if !p.enhanced_globals.is_empty() {
                groups[n] = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: p.enhanced_globals.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pGlobalBarriers: p.enhanced_globals.as_ptr(),
                    },
                };
                n += 1;
            }
            if !p.enhanced_buffers.is_empty() {
                groups[n] = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: p.enhanced_buffers.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: p.enhanced_buffers.as_ptr(),
                    },
                };
                n += 1;
            }
            if !p.enhanced_textures.is_empty() {
                groups[n] = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: p.enhanced_textures.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: p.enhanced_textures.as_ptr(),
                    },
                };
                n += 1;
            }
            // SAFETY: open command list; `p.enhanced_*` vectors live through
            // `Barrier`, and every borrowed `pResource` is owned by `p.kept`.
            unsafe { list7.Barrier(&groups[..n]) };
            self.mark_gpu_cmd();
            for gb in &p.enhanced_globals {
                self.clear_uav_dirty_for_global(
                    gb.SyncBefore.0 as u32,
                    gb.SyncAfter.0 as u32,
                    gb.AccessBefore.0 as u32,
                    gb.AccessAfter.0 as u32,
                );
            }
        }
        p.transitions.clear();
        p.uav_global = false;
        p.uav_resources.clear();
        p.enhanced_globals.clear();
        p.enhanced_buffers.clear();
        p.enhanced_textures.clear();
        p.kept.clear();
        self.has_pending_barriers.store(false, Ordering::Release);
    }

    fn queue_one_locked(&self, p: &mut PendingBarriers, barrier: &D3D12_RESOURCE_BARRIER) {
        match barrier.Type {
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: `Type == UAV` selects the `UAV` union member.
                let res = unsafe { (&*barrier.Anonymous.UAV).pResource.as_ref() };
                match res {
                    None => {
                        if self.uav_dirty() && !p.uav_global {
                            p.uav_global = true;
                            p.uav_resources.clear();
                            self.uav_dirty_matrix.store(0, Ordering::Relaxed);
                            self.has_pending_barriers.store(true, Ordering::Release);
                        } else {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                        }
                    }
                    Some(r) => {
                        if !p.uav_global {
                            let raw = r.as_raw();
                            if !p.uav_resources.iter().any(|existing| existing.as_raw() == raw) {
                                p.uav_resources.push(r.clone());
                                self.has_pending_barriers.store(true, Ordering::Release);
                            } else {
                                #[cfg(feature = "diagnostics")]
                                crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                            }
                        } else {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                        }
                    }
                }
            }
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                // SAFETY: `Type == TRANSITION` selects the `Transition` union member.
                let (before, after, subresource, res) = unsafe {
                    let t = &*barrier.Anonymous.Transition;
                    (t.StateBefore, t.StateAfter, t.Subresource, t.pResource.as_ref())
                };
                if before == after {
                    return;
                }
                let raw = res.map_or(std::ptr::null_mut(), |r| r.as_raw());
                // In D3D12, a whole-resource `Transition(res, UAV -> X)` strictly
                // subsumes a pending `UAV(res)` or Enhanced `TextureBarrier(res, UAV->UAV)`
                // barrier: drop the redundant UAV entry instead of splitting into
                // two full-pipe barrier flushes.
                if !raw.is_null()
                    && subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                    && before == D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                {
                    if !p.uav_resources.is_empty() {
                        let prev_len = p.uav_resources.len();
                        p.uav_resources.retain(|existing| existing.as_raw() != raw);
                        #[cfg(feature = "diagnostics")]
                        if p.uav_resources.len() < prev_len {
                            crate::copystat::add(
                                crate::copystat::C::UavBarriersSuppressed,
                                (prev_len - p.uav_resources.len()) as u64,
                            );
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        let _ = prev_len;
                    }
                    if !p.enhanced_textures.is_empty() {
                        let prev_len = p.enhanced_textures.len();
                        p.enhanced_textures.retain(|existing| {
                            !existing.pResource.as_ref().is_some_and(|r| r.as_raw() == raw)
                        });
                        #[cfg(feature = "diagnostics")]
                        if p.enhanced_textures.len() < prev_len {
                            crate::copystat::add(
                                crate::copystat::C::UavBarriersSuppressed,
                                (prev_len - p.enhanced_textures.len()) as u64,
                            );
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        let _ = prev_len;
                    }
                }
                if !raw.is_null()
                    && (p.transitions.iter().any(|existing| {
                        existing.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
                            // SAFETY: `Type == TRANSITION`.
                            && unsafe { (&*existing.Anonymous.Transition).pResource.as_ref() }
                                .is_some_and(|r| r.as_raw() == raw)
                    }) || p.uav_resources.iter().any(|existing| existing.as_raw() == raw)
                        || p.enhanced_buffers.iter().any(|existing| {
                            existing.pResource.as_ref().is_some_and(|r| r.as_raw() == raw)
                        })
                        || p.enhanced_textures.iter().any(|existing| {
                            existing.pResource.as_ref().is_some_and(|r| r.as_raw() == raw)
                        }))
                {
                    self.flush_pending_locked(p);
                }
                // SAFETY: `D3D12_RESOURCE_BARRIER` is a union of `ManuallyDrop` descriptors
                // with no drop glue; `res.clone()` in `p.kept` keeps the resource alive until flush.
                p.transitions.push(unsafe { std::ptr::read(barrier) });
                if let Some(r) = res {
                    p.kept.push(r.clone());
                }
                self.has_pending_barriers.store(true, Ordering::Release);
                if p.transitions.len() >= 32 {
                    self.flush_pending_locked(p);
                }
            }
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => {
                // SAFETY: `Type == ALIASING` selects the `Aliasing` union member.
                let (before, after) = unsafe {
                    let a = &*barrier.Anonymous.Aliasing;
                    (a.pResourceBefore.as_ref(), a.pResourceAfter.as_ref())
                };
                // SAFETY: plain union of `ManuallyDrop` descriptors; `p.kept` holds clones.
                p.transitions.push(unsafe { std::ptr::read(barrier) });
                if let Some(r) = before {
                    p.kept.push(r.clone());
                }
                if let Some(r) = after {
                    p.kept.push(r.clone());
                }
                self.has_pending_barriers.store(true, Ordering::Release);
                if p.transitions.len() >= 32 {
                    self.flush_pending_locked(p);
                }
            }
            _ => {
                self.flush_pending_locked(p);
                // SAFETY: open command list and caller's live barrier.
                unsafe { self.list.ResourceBarrier(std::slice::from_ref(barrier)) };
                self.mark_gpu_cmd();
            }
        }
    }

    /// Queues a single transition (or aliasing/UAV) barrier, flushing pending
    /// barriers first if a transition on the same `pResource` is already queued
    /// or when the pending batch reaches 32 entries.
    pub(crate) fn queue_transition(&self, barrier: D3D12_RESOURCE_BARRIER) {
        self.note_gpu_barrier();
        if !barrier_batch_on() {
            if barrier.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                // SAFETY: `Type == TRANSITION`.
                let same = unsafe {
                    let t = &*barrier.Anonymous.Transition;
                    t.StateBefore == t.StateAfter
                };
                if same {
                    return;
                }
            }
            // SAFETY: open command list and caller's live barrier.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
            self.mark_gpu_cmd();
            return;
        }
        let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        self.queue_one_locked(&mut p, &barrier);
    }

    /// Queues a slice of D3D12 resource barriers, coalescing `UAV(None)` into
    /// `pending_uav_global` and enforcing duplicate-`pResource` transition safety.
    pub(crate) fn queue_barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        self.note_gpu_barrier();
        if !barrier_batch_on() {
            // SAFETY: open command list and caller's live barriers.
            unsafe { self.list.ResourceBarrier(barriers) };
            self.mark_gpu_cmd();
            if barriers.iter().any(|b| {
                b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV
                    // SAFETY: `Type == UAV`.
                    && unsafe { (&*b.Anonymous.UAV).pResource.is_none() }
            }) {
                self.uav_dirty_matrix.store(0, Ordering::Relaxed);
                self.mark_shadow_sync();
            }
            return;
        }
        let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        for b in barriers {
            self.queue_one_locked(&mut p, b);
        }
    }

    /// Requests a global (`None`) or per-resource (`Some`) legacy UAV barrier.
    /// Suppresses global barriers cleanly (without bumping `gpu_epoch` or
    /// flushing held indirects) when `uav_dirty_matrix` is already `0`.
    pub(crate) fn request_uav_barrier(&self, resource: Option<&ID3D12Resource>) {
        if !barrier_batch_on() {
            self.note_gpu_barrier();
            // SAFETY: open command list; `resource` stays live through `ResourceBarrier`.
            unsafe { self.list.ResourceBarrier(&[uav_barrier(resource)]) };
            self.mark_gpu_cmd();
            #[cfg(feature = "diagnostics")]
            crate::copystat::bump(crate::copystat::C::UavBarriersEmitted);
            if resource.is_none() {
                self.uav_dirty_matrix.store(0, Ordering::Relaxed);
                self.mark_shadow_sync();
            }
            return;
        }
        match resource {
            None => {
                if !self.uav_dirty() {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                    return;
                }
                self.note_gpu_barrier();
                if !self.uav_dirty() {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                    return;
                }
                let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
                if p.uav_global {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                } else {
                    p.uav_global = true;
                    p.uav_resources.clear();
                    self.uav_dirty_matrix.store(0, Ordering::Relaxed);
                    self.has_pending_barriers.store(true, Ordering::Release);
                }
            }
            Some(r) => {
                self.note_gpu_barrier();
                let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
                if p.uav_global {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                } else {
                    let raw = r.as_raw();
                    if !p.uav_resources.iter().any(|existing| existing.as_raw() == raw) {
                        p.uav_resources.push(r.clone());
                        self.has_pending_barriers.store(true, Ordering::Release);
                    } else {
                        #[cfg(feature = "diagnostics")]
                        crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
                    }
                }
            }
        }
    }

    /// Stage-scoped global UAV barrier for console pipeline `list::sync` calls:
    /// when Enhanced Barriers are active, waits ONLY on the concrete shader
    /// producer stages that still have unsynchronized UAV writes for shader,
    /// IA, `ExecuteIndirect`, `Copy`, or RT-AS consumers (avoiding stalls on
    /// clean graphics/pixel stages and color/depth ROPs), and suppresses
    /// completely when already synchronized.
    pub(crate) fn request_sync_uav_barrier(&self) {
        if !self.enhanced_barriers_on() {
            self.request_uav_barrier(None);
            return;
        }
        let lane_mask = if self.compute {
            UAV_LANES_SYNC_COMPUTE_MASK
        } else {
            UAV_LANES_SYNC_MASK
        };
        let dirty = self.uav_dirty_matrix.load(Ordering::Relaxed) & lane_mask;
        if dirty == 0 {
            #[cfg(feature = "diagnostics")]
            crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
            return;
        }
        let sb = uav_producers_to_sync(fold_producers_4(dirty));
        let (sa, aa) = if self.compute {
            (LIST_SYNC_AFTER_STAGES_COMPUTE, LIST_SYNC_AFTER_ACCESS_COMPUTE)
        } else {
            (LIST_SYNC_AFTER_STAGES, LIST_SYNC_AFTER_ACCESS)
        };
        self.request_enhanced_global(
            sb,
            sa,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            aa,
        );
    }

    /// Requests a stage-scoped Enhanced `D3D12_GLOBAL_BARRIER` (falling back to
    /// [`Self::request_uav_barrier`]`(None)` when Enhanced Barriers are disabled).
    /// True if a barrier was recorded or queued (or one like it is pending),
    /// false if it was left out: all it would wait for was waited for.
    pub(crate) fn request_enhanced_global(
        &self,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    ) -> bool {
        if !self.enhanced_barriers_on() {
            let waits = !barrier_batch_on() || self.uav_dirty();
            self.request_uav_barrier(None);
            return waits;
        }
        let (sb, sa, ab, aa) =
            sanitize_enhanced_pair_for(sync_before, sync_after, access_before, access_after, false, self.compute);
        if sb == D3D12_BARRIER_SYNC_NONE && sa == D3D12_BARRIER_SYNC_NONE {
            return false;
        }
        // Pure-UAV global barrier when every `(producer, consumer)` pair covered
        // by `(sb, sa, aa)` is already clean in `uav_dirty_matrix`.
        let left_out = || {
            global_left_out(
                self.uav_dirty_matrix.load(Ordering::Relaxed),
                sb.0 as u32,
                sa.0 as u32,
                ab.0 as u32,
                aa.0 as u32,
            )
        };
        if left_out() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
            return false;
        }
        self.note_gpu_barrier();
        // Re-check after `note_gpu_barrier()` (`flush_indirect` may have flushed
        // or dirtied compute UAVs).
        if left_out() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::bump(crate::copystat::C::UavBarriersSuppressed);
            return false;
        }
        let gb = D3D12_GLOBAL_BARRIER {
            SyncBefore: sb,
            SyncAfter: sa,
            AccessBefore: ab,
            AccessAfter: aa,
        };
        if !barrier_batch_on() {
            self.flush_barriers_keep_copy_phase();
            if let Some(list7) = self.list7.as_ref() {
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pGlobalBarriers: &gb,
                    },
                };
                // SAFETY: open command list; `gb` lives through `Barrier`.
                unsafe { list7.Barrier(&[group]) };
                self.mark_gpu_cmd();
                self.clear_uav_dirty_for_global(
                    sb.0 as u32,
                    sa.0 as u32,
                    ab.0 as u32,
                    aa.0 as u32,
                );
            }
            return true;
        }
        let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        if !p.enhanced_globals.contains(&gb) {
            p.enhanced_globals.push(gb);
            // Clear the synchronized `(producer, consumer)` bits immediately so
            // back-to-back redundant barriers in the same batch are suppressed;
            // `before_gpu_work()` guarantees `p.enhanced_globals` flushes before
            // the next GPU command.
            self.clear_uav_dirty_for_global(sb.0 as u32, sa.0 as u32, ab.0 as u32, aa.0 as u32);
            self.has_pending_barriers.store(true, Ordering::Release);
            if p.enhanced_globals.len() + p.enhanced_buffers.len() + p.enhanced_textures.len() >= 32
            {
                self.flush_pending_locked(&mut p);
            }
        }
        true
    }

    /// Returns `true` iff host texture copy `copy_key` (`Arc::as_ptr(&copy) as usize`)
    /// is currently known in [`Self::states`] to be in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
    pub(crate) fn is_texture_in_uav_state(&self, copy_key: usize) -> bool {
        if !self.has_states.load(Ordering::Acquire) {
            return false;
        }
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states
            .get(&copy_key)
            .is_some_and(|&(_, cur, _)| cur == D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32)
    }

    /// Requests a stage-scoped Enhanced `D3D12_TEXTURE_BARRIER` (`UAV -> UAV`,
    /// `Layout: UNORDERED_ACCESS -> UNORDERED_ACCESS`, all subresources) so
    /// texture UAV barriers merge with Enhanced buffer/global barriers into ONE
    /// `list7.Barrier` call instead of splitting into `ResourceBarrier` + `Barrier`.
    ///
    /// Caller MUST ensure `resource` is currently in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`
    /// (verified via [`Self::is_texture_in_uav_state`]).
    pub(crate) fn request_enhanced_texture_uav(
        &self,
        resource: &ID3D12Resource,
        sync_before: u32,
        sync_after: u32,
    ) {
        if !self.enhanced_barriers_on() {
            self.request_uav_barrier(Some(resource));
            return;
        }
        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let (sb, sa, ab, aa) = sanitize_enhanced_pair_for(sync_before, sync_after, uav, uav, false, self.compute);
        if sb == D3D12_BARRIER_SYNC_NONE && sa == D3D12_BARRIER_SYNC_NONE {
            return;
        }
        self.note_gpu_barrier();
        const ALL_SUBS: D3D12_BARRIER_SUBRESOURCE_RANGE = D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: u32::MAX,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        };
        if !barrier_batch_on() {
            self.flush_barriers_keep_copy_phase();
            if let Some(list7) = self.list7.as_ref() {
                let tb = D3D12_TEXTURE_BARRIER {
                    SyncBefore: sb,
                    SyncAfter: sa,
                    AccessBefore: ab,
                    AccessAfter: aa,
                    LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    // SAFETY: borrowed COM pointer kept live by `resource` through `Barrier`.
                    pResource: std::mem::ManuallyDrop::new(Some(unsafe {
                        std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(resource)
                    })),
                    Subresources: ALL_SUBS,
                    Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                };
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: &tb,
                    },
                };
                // SAFETY: open command list; `tb` and `resource` live through `Barrier`.
                unsafe { list7.Barrier(&[group]) };
                self.mark_gpu_cmd();
            }
            return;
        }
        let raw = resource.as_raw();
        let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        let dup = p.enhanced_textures.iter().any(|existing| {
            existing.pResource.as_ref().is_some_and(|r| r.as_raw() == raw)
                && existing.SyncBefore == sb
                && existing.SyncAfter == sa
                && existing.AccessBefore == ab
                && existing.AccessAfter == aa
        });
        if !dup {
            p.enhanced_textures.push(D3D12_TEXTURE_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                // SAFETY: borrowed COM pointer kept live by `p.kept` until `flush_pending_locked`.
                pResource: std::mem::ManuallyDrop::new(Some(unsafe {
                    std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(resource)
                })),
                Subresources: ALL_SUBS,
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            });
            p.kept.push(resource.clone());
            self.has_pending_barriers.store(true, Ordering::Release);
            if p.enhanced_globals.len() + p.enhanced_buffers.len() + p.enhanced_textures.len() >= 32
            {
                self.flush_pending_locked(&mut p);
            }
        }
    }

    /// Requests a targeted Enhanced `D3D12_BUFFER_BARRIER` on `resource`
    /// (`Offset = 0, Size = u64::MAX`), falling back to
    /// [`Self::request_uav_barrier`]`(Some(resource))` when Enhanced Barriers are disabled.
    pub(crate) fn request_enhanced_buffer(
        &self,
        resource: &ID3D12Resource,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    ) {
        if !self.enhanced_barriers_on() {
            self.request_uav_barrier(Some(resource));
            return;
        }
        let (sb, sa, ab, aa) =
            sanitize_enhanced_pair_for(sync_before, sync_after, access_before, access_after, true, self.compute);
        if sb == D3D12_BARRIER_SYNC_NONE && sa == D3D12_BARRIER_SYNC_NONE {
            return;
        }
        self.note_gpu_barrier();
        if !barrier_batch_on() {
            self.flush_barriers_keep_copy_phase();
            if let Some(list7) = self.list7.as_ref() {
                let bb = D3D12_BUFFER_BARRIER {
                    SyncBefore: sb,
                    SyncAfter: sa,
                    AccessBefore: ab,
                    AccessAfter: aa,
                    // SAFETY: borrowed COM pointer kept live by `resource` through `Barrier`.
                    pResource: std::mem::ManuallyDrop::new(Some(unsafe {
                        std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(resource)
                    })),
                    Offset: 0,
                    Size: u64::MAX,
                };
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: &bb,
                    },
                };
                // SAFETY: open command list; `bb` and `resource` live through `Barrier`.
                unsafe { list7.Barrier(&[group]) };
                self.mark_gpu_cmd();
            }
            return;
        }
        let raw = resource.as_raw();
        let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        let dup = p.enhanced_buffers.iter().any(|existing| {
            existing.pResource.as_ref().is_some_and(|r| r.as_raw() == raw)
                && existing.SyncBefore == sb
                && existing.SyncAfter == sa
                && existing.AccessBefore == ab
                && existing.AccessAfter == aa
        });
        if !dup {
            p.enhanced_buffers.push(D3D12_BUFFER_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                // SAFETY: borrowed COM pointer kept live by `p.kept` until `flush_pending_locked`.
                pResource: std::mem::ManuallyDrop::new(Some(unsafe {
                    std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(resource)
                })),
                Offset: 0,
                Size: u64::MAX,
            });
            p.kept.push(resource.clone());
            self.has_pending_barriers.store(true, Ordering::Release);
            if p.enhanced_globals.len() + p.enhanced_buffers.len() + p.enhanced_textures.len() >= 32
            {
                self.flush_pending_locked(&mut p);
            }
        }
    }

    /// Flushes all pending transition and UAV barriers WITHOUT exiting an active
    /// placed-copy phase.
    #[inline]
    pub(crate) fn flush_barriers_keep_copy_phase(&self) {
        if !self.has_pending_barriers.load(Ordering::Acquire) {
            return;
        }
        let mut p = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        self.flush_pending_locked(&mut p);
    }

    /// Flushes any active placed-copy phase and pending barriers without
    /// marking `gpu_cmds` unless a barrier/copy-phase flush actually emits
    /// GPU commands. Used by [`HostList::close`] so empty lists remain elidable.
    #[inline]
    fn flush_pending_barriers_only(&self) {
        if self.copy_phase_active.load(Ordering::Acquire)
            && let Some(host) = host()
        {
            // SAFETY: only called while `self.list` is open.
            unsafe { place::flush_copy_phase(host, self) };
        }
        if self.has_pending_barriers.load(Ordering::Acquire) {
            self.flush_barriers_keep_copy_phase();
        }
    }

    /// Flushes any active placed-copy phase (`place::flush_copy_phase`) and all
    /// pending transition/UAV barriers in ONE `ResourceBarrier` call right
    /// before a caller records GPU work (draw, dispatch, indirect, copy, clear,
    /// resolve). Never calls `flush_indirect()` (zero recursion).
    #[inline]
    pub(crate) fn before_gpu_work(&self) {
        self.flush_pending_barriers_only();
        self.mark_gpu_cmd();
    }

    /// Enters or continues a placed-copy phase (`host::place`). Flushes pending
    /// non-copy barriers first, then returns `true` iff a pre-copy barrier must
    /// be emitted (not yet in a copy phase, or RAW/WAW/WAR overlap with prior
    /// copies in the current phase).
    pub(crate) fn enter_copy_phase(
        &self,
        src_ptr: usize,
        src_off: u64,
        dst_ptr: usize,
        dst_off: u64,
        len: u64,
    ) -> bool {
        self.note_gpu_barrier();
        self.flush_barriers_keep_copy_phase();
        let src_end = src_off.saturating_add(len);
        let dst_end = dst_off.saturating_add(len);
        let mut state = self.copy_phase.lock().unwrap_or_else(|e| e.into_inner());
        let need_barrier = !state.active
            || state.dst_ranges.len() >= 64
            || ranges_overlap(&state.dst_ranges, src_ptr, src_off, src_end)
            || ranges_overlap(&state.dst_ranges, dst_ptr, dst_off, dst_end)
            || ranges_overlap(&state.src_ranges, dst_ptr, dst_off, dst_end);
        if need_barrier {
            state.dst_ranges.clear();
            state.src_ranges.clear();
            state.active = true;
            self.copy_phase_active.store(true, Ordering::Release);
        }
        if dst_ptr != 0 && len > 0 {
            state.dst_ranges.push((dst_ptr, dst_off, dst_end));
        }
        if src_ptr != 0 && len > 0 {
            state.src_ranges.push((src_ptr, src_off, src_end));
        }
        need_barrier
    }

    /// Exits an active placed-copy phase, clearing tracked copy ranges and
    /// returning `true` iff a copy phase was active.
    pub(crate) fn exit_copy_phase_flag(&self) -> bool {
        if !self.copy_phase_active.load(Ordering::Acquire) {
            return false;
        }
        let mut state = self.copy_phase.lock().unwrap_or_else(|e| e.into_inner());
        if !state.active {
            self.copy_phase_active.store(false, Ordering::Release);
            return false;
        }
        state.active = false;
        state.dst_ranges.clear();
        state.src_ranges.clear();
        self.copy_phase_active.store(false, Ordering::Release);
        true
    }

    /// A growable per-list pooled intermediate UAV buffer for `host::place`,
    /// guaranteed to start in `COMMON` for this slot in the current recording
    /// and reused across resets without kernel `CreateCommittedResource` churn.
    pub(crate) fn place_between(&self, len: u64) -> Option<ID3D12Resource> {
        let needed = len.max(1).next_multiple_of(64 << 10);
        let mut pool = self.place_between.lock().unwrap_or_else(|e| e.into_inner());
        let idx = pool.1;
        if let Some((buf, cap)) = pool.0.get(idx)
            && *cap >= needed
        {
            let cloned = buf.clone();
            pool.1 = idx + 1;
            drop(pool);
            self.mark_gpu_cmd();
            return Some(cloned);
        }
        let prev = pool.0.get(idx).map_or(0, |(_, cap)| *cap);
        let alloc = prev.saturating_mul(2).max(needed).next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer_private(alloc)?;
        name(&buffer, || format!("bytes between copies {alloc:#x}"));
        if idx < pool.0.len() {
            // Previous recording finished before `reset()` rewound cursor to 0,
            // so the replaced slot buffer is idle and safe to drop.
            pool.0[idx] = (buffer.clone(), alloc);
        } else {
            pool.0.push((buffer.clone(), alloc));
        }
        pool.1 = idx + 1;
        drop(pool);
        self.mark_gpu_cmd();
        Some(buffer)
    }

    /// A title call that may record into the list (all but indirect
    /// executions and calls that only change what the next draw or dispatch
    /// binds, `crate::list`): the indirect execution held back, if one is,
    /// is recorded first ([`crate::indirect::merge`]).
    pub(crate) fn title_call(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
        self.mark_d3d_cmd();
        self.flush_indirect();
    }

    /// The title calls recorded into the list so far.
    pub(crate) fn title_calls(&self) -> u64 {
        self.title_calls.load(Ordering::Relaxed)
    }

    /// Records the indirect execution held back, if one is: before
    /// anything else is recorded into the list.
    pub(crate) fn flush_indirect(&self) {
        if self.holding.load(Ordering::Relaxed) {
            self.record_held(&mut self.indirect_run());
        }
    }

    /// As [`HostList::flush_indirect`], with the list's run in hand.
    pub(crate) fn record_held(
        &self,
        run: &mut Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>,
    ) {
        if let Some((run, held)) = run.as_mut()
            && let Some(held) = held.take()
        {
            self.holding.store(false, Ordering::Relaxed);
            self.before_gpu_work();
            held.record(&self.list, run);
            self.mark_gpu_cmd();
            if run.records > 1 && run.varying_roots {
                run.settled = false;
            }
        }
    }

    /// The list's run of indirect executions ([`crate::indirect::merge`]).
    pub(crate) fn indirect_run(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>> {
        self.indirect_run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's run holds its execution back from here on.
    pub(crate) fn hold_indirect(&self) {
        self.holding.store(true, Ordering::Relaxed);
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        self.has_states.load(Ordering::Acquire) || !self.deferred().copies.is_empty()
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let mut wanted = legal_for(copy.flags(), wanted);
        if self.compute {
            wanted &= two_queues::COMPUTE_STATES;
        }
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.has_states.store(true, Ordering::Release);
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// queues the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let mut wanted = legal_for(copy.flags(), wanted);
        if self.compute {
            wanted &= two_queues::COMPUTE_STATES;
        }
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let (before, changed) = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                self.has_states.store(true, Ordering::Release);
                (None, true)
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    (Some(before), true)
                } else {
                    (None, false)
                }
            }
        };
        drop(states);
        if changed {
            self.changed_something();
        }
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            self.queue_transition(barrier);
        }
    }

    /// A whole-resource use of title texture `resource` about to be recorded,
    /// forwarding to [`HostList::twin_use_sub`] with [`TwinSubresources::All`].
    #[allow(dead_code)]
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        self.twin_use_sub(resource, colour, write, crate::resource::TwinSubresources::All)
    }

    /// A subresource-granular use of title texture `resource` about to be
    /// recorded, if it is a depth texture with a colour twin (false if not):
    /// of the twin (`colour`: unordered access) or of the depth texture
    /// (depth target, clear, shader read, copy, resolve), writing it or only
    /// reading. Only the dirty subresource buckets intersecting `sub` are
    /// copied; depth-plane and stencil-plane UAV writes track independently.
    pub(crate) fn twin_use_sub(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
        sub: crate::resource::TwinSubresources,
    ) -> bool {
        self.twin_use_sub_ex(resource, colour, write, sub, false)
    }

    /// As [`HostList::twin_use_sub`], with `overwrite`: when `true` on the
    /// depth side (`!colour`, e.g. a full-subresource `ClearDepthStencilView`),
    /// skips any pre-clear `twin -> depth` copy (`needs[0]` / `plane_needs` are
    /// not set) and marks the overwritten buckets clean on depth and behind on
    /// the colour twin.
    pub(crate) fn twin_use_sub_ex(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
        sub: crate::resource::TwinSubresources,
        overwrite: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let (mask, planes) = twin.resolve_mask(sub);
        let touches_colour = if twin.through.is_some() {
            (planes & 2) != 0
        } else {
            true
        };
        let has_plane = twin.through.is_some() && twin.plane.is_some();
        let touches_plane = has_plane && (planes & 1) != 0;

        let (copy_mask, set_writing, plane_same_list_dirty, changed) = {
            let mut twins = if self.compute {
                self.compute_twins.lock().unwrap_or_else(|e| e.into_inner())
            } else {
                self.twins.lock().unwrap_or_else(|e| e.into_inner())
            };
            let u = twins
                .entry(std::sync::Arc::as_ptr(&twin) as usize)
                .or_insert_with(|| TwinUse {
                    depth: depth.clone(),
                    twin: twin.clone(),
                    needs: [0; 2],
                    known: [0; 2],
                    behind: [0; 2],
                    writing: 0,
                    writing_plane: 0,
                    plane_dirty: 0,
                    plane_needs: 0,
                    plane_known: 0,
                });
            if self.compute {
                self.has_compute_twins.store(true, Ordering::Release);
            } else {
                self.has_twins.store(true, Ordering::Release);
            }
            let mut bits = TwinUseBits {
                needs: u.needs,
                known: u.known,
                behind: u.behind,
                writing: u.writing,
                writing_plane: u.writing_plane,
                plane_dirty: u.plane_dirty,
                plane_needs: u.plane_needs,
                plane_known: u.plane_known,
            };
            let res = apply_twin_use_bits(
                &mut bits,
                colour,
                write,
                mask,
                touches_colour,
                touches_plane,
                has_plane,
                overwrite,
            );
            u.needs = bits.needs;
            u.known = bits.known;
            u.behind = bits.behind;
            u.writing = bits.writing;
            u.writing_plane = bits.writing_plane;
            u.plane_dirty = bits.plane_dirty;
            u.plane_needs = bits.plane_needs;
            u.plane_known = bits.plane_known;
            res
        };
        if plane_same_list_dirty {
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        if set_writing {
            self.has_writing_twin.store(true, Ordering::Release);
        }
        if changed {
            self.changed_something();
        }
        if copy_mask != 0 && !self.compute {
            self.twin_copy(&depth, &twin, colour, copy_mask);
        } else if colour && touches_colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour
            && touches_plane
            && let Some(plane) = &twin.plane
        {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws dirty buckets (`mask`) of the twin of the
    /// depth plane of `depth` into the plane, if `twin` has one, with the
    /// moves to the states the pass needs; the twin is left in the unordered
    /// access state. Only for a list that records nothing of the title's
    /// afterwards (`record_plane_pass`).
    #[allow(dead_code)]
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        mask: u64,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        if mask == 0 {
            return;
        }
        let Some(plane) = &twin.plane else { return };
        self.note_gpu_barrier();
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        self.before_gpu_work();
        record_plane_pass(&self.list, Some(self), &depth.texture, twin, mask);
        self.mark_gpu_cmd();
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of dirty buckets (`mask`) of a depth texture into its
    /// colour twin (`colour`) or of the twin into the depth texture, with the
    /// moves to the copy states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
        mask: u64,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if mask == 0 {
            return;
        }
        self.note_gpu_barrier();
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        self.before_gpu_work();
        record_twin_copy(&self.list, &depth.texture, twin, colour, mask);
        self.mark_gpu_cmd();
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: for depth textures that have ever been read via
    /// a shader SRV (`Twin::ever_shader_srv`, e.g. shadow maps picked by
    /// computed heap index), eagerly syncs dirty twin buckets back to depth
    /// with hoisted batched pre/post barriers. Twins with `ever_shader_srv ==
    /// false` skip eager close-time copies and leave `u.behind[0]` /
    /// `u.plane_dirty` for lazy [`HostList::prelude`] sync (or complete elision
    /// if the next list overwrites/clears the depth target).
    fn twins_to_depth(&self) {
        if self.compute || !self.has_twins.load(Ordering::Acquire) {
            return;
        }
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| {
                (u.behind[0] != 0 || u.plane_dirty != 0)
                    && (!self.elidable || u.twin.ever_shader_srv.load(Ordering::Acquire))
            })
            .map(|u| {
                let copy_mask = std::mem::take(&mut u.behind[0]);
                let plane_mask = std::mem::take(&mut u.plane_dirty);
                (u.depth.clone(), u.twin.clone(), copy_mask, plane_mask)
            })
            .collect();
        drop(twins);
        if written.is_empty() {
            return;
        }
        // Phase 1: Hoist all pre-copy transitions before ONE `before_gpu_work()`,
        // execute all `CopyTextureRegion`s back-to-back, then batch post-copy transitions.
        let any_copy = written.iter().any(|(_, _, copy_mask, _)| *copy_mask != 0);
        if any_copy {
            self.note_gpu_barrier();
            for (depth, twin, copy_mask, _) in &written {
                if *copy_mask != 0 {
                    self.settle(&twin.colour, COPY_SOURCE);
                    self.settle(depth, COPY_DEST);
                }
            }
            self.before_gpu_work();
            for (depth, twin, copy_mask, _) in &written {
                if *copy_mask != 0 {
                    record_twin_copy(&self.list, &depth.texture, twin, false, *copy_mask);
                    self.mark_gpu_cmd();
                }
            }
            for (depth, twin, copy_mask, plane_mask) in &written {
                if *copy_mask != 0 {
                    self.settle(&twin.colour, UNORDERED_ACCESS);
                    if *plane_mask == 0 || twin.plane.is_none() {
                        self.settle(depth, SHADER_RESOURCE);
                    }
                }
            }
        }
        // Phase 2: Hoist all plane-pass transitions before ONE `before_gpu_work()`,
        // execute all plane draws back-to-back, then batch post-plane transitions.
        let any_plane = written
            .iter()
            .any(|(_, twin, _, plane_mask)| *plane_mask != 0 && twin.plane.is_some());
        if any_plane {
            self.note_gpu_barrier();
            for (depth, twin, _, plane_mask) in &written {
                if *plane_mask != 0
                    && let Some(plane) = &twin.plane
                {
                    self.settle(depth, DEPTH_WRITE);
                    self.settle(plane, PIXEL_SHADER_RESOURCE);
                }
            }
            self.before_gpu_work();
            for (depth, twin, _, plane_mask) in &written {
                if *plane_mask != 0 && twin.plane.is_some() {
                    record_plane_pass(&self.list, Some(self), &depth.texture, twin, *plane_mask);
                    self.mark_gpu_cmd();
                }
            }
            for (depth, twin, _, plane_mask) in &written {
                if *plane_mask != 0
                    && let Some(plane) = &twin.plane
                {
                    self.settle(plane, UNORDERED_ACCESS);
                    self.settle(depth, SHADER_RESOURCE);
                }
            }
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.iter().any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        if wanted.is_empty() {
            return;
        }
        for target in &wanted {
            self.settle(&target.copy, COPY_SOURCE);
        }
        self.flush_pending_barriers_only();
        for target in wanted {
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.mark_gpu_cmd();
                self.deferred().texture_backs.push(back);
                self.note_step(STEP_TEX_BACK);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let has_any = if self.compute {
            self.has_compute_twins.load(Ordering::Acquire)
        } else {
            self.has_twins.load(Ordering::Acquire)
        };
        if !has_any || !self.has_writing_twin.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut twins = if self.compute {
            self.compute_twins.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            self.twins.lock().unwrap_or_else(|e| e.into_inner())
        };
        let mut wrote = false;
        for u in twins.values_mut().filter(|u| u.writing != 0 || u.writing_plane != 0) {
            if u.writing != 0 {
                let w = std::mem::take(&mut u.writing);
                u.known[0] |= w;
                u.behind[0] |= w;
                u.known[1] |= w;
                u.behind[1] &= !w;
                wrote = true;
            }
            if u.writing_plane != 0 {
                let wp = std::mem::take(&mut u.writing_plane);
                u.plane_known |= wp;
                u.plane_dirty |= wp;
                wrote = true;
            }
        }
        drop(twins);
        if wrote {
            self.changed_something();
            self.gpu_epoch.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. Title
    /// textures whose upload is decided at submission (`uploads`,
    /// `crate::texture::prelude_uploads`) are copied into their host copies
    /// here, right before the list runs (Belobug/VIctory-Belobug-AMD
    /// 5d6bd84).
    fn prelude(&self, uploads: &[(crate::texture::PreludeUpload, bool)]) -> Option<ID3D12CommandList> {
        #[derive(Default)]
        struct PreludeScratch {
            syncs: Vec<(
                std::sync::Arc<crate::resource::HostTexture>,
                std::sync::Arc<crate::resource::Twin>,
                bool,
                u64,
            )>,
            plane_syncs: Vec<(
                std::sync::Arc<crate::resource::HostTexture>,
                std::sync::Arc<crate::resource::Twin>,
                u64,
            )>,
            to_copy: Vec<D3D12_RESOURCE_BARRIER>,
            swap_barriers: Vec<D3D12_RESOURCE_BARRIER>,
            pre_plane: Vec<D3D12_RESOURCE_BARRIER>,
            pre_upload: Vec<D3D12_RESOURCE_BARRIER>,
            barriers: Vec<D3D12_RESOURCE_BARRIER>,
            aliasing: Vec<D3D12_RESOURCE_BARRIER>,
            copying: ByCopy<u32>,
            restore: Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>,
        }
        struct ClearScratch<'a>(&'a mut PreludeScratch);
        impl Drop for ClearScratch<'_> {
            fn drop(&mut self) {
                self.0.syncs.clear();
                self.0.plane_syncs.clear();
                self.0.to_copy.clear();
                self.0.swap_barriers.clear();
                self.0.pre_plane.clear();
                self.0.pre_upload.clear();
                self.0.barriers.clear();
                self.0.aliasing.clear();
                self.0.copying.clear();
                self.0.restore.clear();
            }
        }
        thread_local! {
            static PRELUDE_SCRATCH: std::cell::RefCell<PreludeScratch> =
                std::cell::RefCell::new(PreludeScratch::default());
        }
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let has_states = self.has_states.load(Ordering::Acquire);
        let has_twins = self.has_twins.load(Ordering::Acquire);
        if !has_states && !has_twins && uploads.is_empty() {
            return None;
        }
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        if states.is_empty() && !has_twins && uploads.is_empty() {
            return None;
        }
        PRELUDE_SCRATCH.with_borrow_mut(|scratch| {
            let guard = ClearScratch(scratch);
            let PreludeScratch {
                syncs,
                plane_syncs,
                to_copy,
                swap_barriers,
                pre_plane,
                pre_upload,
                barriers,
                aliasing,
                copying,
                restore,
            } = &mut *guard.0;
            // The copies (depth texture, twin, whether into the twin, dirty bucket mask);
            // the sides are then updated to how this list leaves them.
            if has_twins {
                let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
                for u in twins.values() {
                    let mut real = [
                        u.twin.behind[0].load(Ordering::Relaxed),
                        u.twin.behind[1].load(Ordering::Relaxed),
                    ];
                    let to_depth = u.needs[0] & real[0];
                    if to_depth != 0 {
                        syncs.push((u.depth.clone(), u.twin.clone(), false, to_depth));
                        real[0] &= !to_depth;
                    }
                    let to_colour = u.needs[1] & real[1];
                    if to_colour != 0 {
                        syncs.push((u.depth.clone(), u.twin.clone(), true, to_colour));
                        real[1] &= !to_colour;
                    }
                    let left0 = (u.behind[0] & u.known[0]) | (real[0] & !u.known[0]);
                    let left1 = (u.behind[1] & u.known[1]) | (real[1] & !u.known[1]);
                    debug_assert_eq!(left0 & left1, 0);
                    u.twin.behind[0].store(left0, Ordering::Relaxed);
                    u.twin.behind[1].store(left1, Ordering::Relaxed);
                    if u.twin.plane.is_some() {
                        let mut real_plane = u.twin.plane_dirty.load(Ordering::Relaxed);
                        let plane_to_depth = u.plane_needs & real_plane;
                        if plane_to_depth != 0 {
                            plane_syncs.push((u.depth.clone(), u.twin.clone(), plane_to_depth));
                            real_plane &= !plane_to_depth;
                        }
                        let left_plane =
                            (u.plane_dirty & u.plane_known) | (real_plane & !u.plane_known);
                        u.twin.plane_dirty.store(left_plane, Ordering::Relaxed);
                    }
                }
            }
            // Phase A (`!colour`, twin -> depth) and Phase B (`colour`, depth -> twin):
            // partition so a texture appearing in both directions receives an intermediate
            // swap barrier instead of conflicting COPY_SOURCE/COPY_DEST transitions in one batch.
            for (depth, twin, colour, _) in syncs.iter() {
                if *colour {
                    continue;
                }
                for (texture, state) in [(&twin.colour, COPY_SOURCE), (depth, COPY_DEST)] {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    let real = texture.state.load(Ordering::Relaxed);
                    if let std::collections::hash_map::Entry::Vacant(v) = copying.entry(key) {
                        v.insert(state);
                        if !states.contains_key(&key) {
                            restore.push((key, texture.clone()));
                        }
                        if real != state {
                            to_copy.push(transition(&texture.texture, host_state(real), host_state(state)));
                        }
                    }
                }
            }
            for (depth, twin, colour, _) in syncs.iter() {
                if !*colour {
                    continue;
                }
                for (texture, state) in [(depth, COPY_SOURCE), (&twin.colour, COPY_DEST)] {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    match copying.entry(key) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            let real = texture.state.load(Ordering::Relaxed);
                            v.insert(state);
                            if !states.contains_key(&key) {
                                restore.push((key, texture.clone()));
                            }
                            if real != state {
                                to_copy.push(transition(&texture.texture, host_state(real), host_state(state)));
                            }
                        }
                        std::collections::hash_map::Entry::Occupied(mut o) => {
                            let cur = *o.get();
                            if cur != state {
                                swap_barriers.push(transition(&texture.texture, host_state(cur), host_state(state)));
                                o.insert(state);
                            }
                        }
                    }
                }
            }
            // Phase C: lazy depth-plane twin syncs (`Twin::plane_dirty` deferred
            // from `twins_to_depth` when `!ever_shader_srv`).
            for (depth, twin, _) in plane_syncs.iter() {
                let Some(plane) = &twin.plane else {
                    continue;
                };
                for (texture, state) in [(depth, DEPTH_WRITE), (plane, PIXEL_SHADER_RESOURCE)] {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    match copying.entry(key) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            let real = texture.state.load(Ordering::Relaxed);
                            v.insert(state);
                            if !states.contains_key(&key) {
                                restore.push((key, texture.clone()));
                            }
                            if real != state {
                                pre_plane.push(transition(&texture.texture, host_state(real), host_state(state)));
                            }
                        }
                        std::collections::hash_map::Entry::Occupied(mut o) => {
                            let cur = *o.get();
                            if cur != state {
                                pre_plane.push(transition(&texture.texture, host_state(cur), host_state(state)));
                                o.insert(state);
                            }
                        }
                    }
                }
            }
            // The uploads decided at submission: each host copy to the copy
            // destination state, and from there to the state the list starts
            // with (back to its real state if the list does not use it).
            for (upload, first_upload) in uploads {
                let copy = &upload.copy;
                let key = std::sync::Arc::as_ptr(copy) as usize;
                // A texture cut from a block may lie where another did: what the
                // card holds of that one is done with before the first upload
                // into this one.
                if crate::pool::on() && *first_upload {
                    aliasing.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                                pResourceBefore: std::mem::ManuallyDrop::new(None),
                                // SAFETY: a borrowed pointer the barrier never releases.
                                pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                            }),
                        },
                    });
                }
                match copying.entry(key) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let real = copy.state.load(Ordering::Relaxed);
                        v.insert(COPY_DEST);
                        if !states.contains_key(&key) {
                            restore.push((key, copy.clone()));
                        }
                        if real != COPY_DEST {
                            to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                        }
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let cur = *o.get();
                        if cur != COPY_DEST {
                            pre_upload.push(transition(&copy.texture, host_state(cur), host_state(COPY_DEST)));
                            o.insert(COPY_DEST);
                        }
                    }
                }
            }
            // Restore textures touched by twin syncs/uploads that this list's own
            // `states` does not name back to their real state.
            for (key, tex) in restore.iter() {
                let real = tex.state.load(Ordering::Relaxed);
                let cur = copying[key];
                if cur != real {
                    barriers.push(transition(&tex.texture, host_state(cur), host_state(real)));
                }
            }
            let has_copying = !copying.is_empty();
            barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                let real = if has_copying {
                    copying.get(key).copied().unwrap_or(real)
                } else {
                    real
                };
                (real != *first)
                    .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
            }));
            if barriers.is_empty() && syncs.is_empty() && plane_syncs.is_empty() && uploads.is_empty() {
                return None;
            }
            let mut held = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
            if held.is_none() {
                let slot = usize::from(self.compute);
                let kept = if prelude_pool() {
                    PRELUDES[slot].lock().unwrap_or_else(|e| e.into_inner()).pop()
                } else {
                    None
                };
                *held = kept.or_else(|| host().and_then(|h| h.make_prelude_cached(self.compute)).map(|p| (p, now_ms())));
            }
            let Some(((allocator, list, cmd, _, _), made)) = held.as_mut() else {
                fail(format_args!("no host list for a state prelude"));
            };
            // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew here,
            // before the prelude records again; memory stack by skornuta,
            // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
            let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1], self.compute);
            let (allocator, list, cmd) = (&*allocator, &*list, cmd.clone());
            // SAFETY: the prelude is not executing (every submission is waited
            // for); the textures are live. A fresh allocator is new and empty.
            let recorded = unsafe {
                (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                    list.Reset(allocator, None)?;
                    if !aliasing.is_empty() {
                        list.ResourceBarrier(aliasing);
                    }
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(to_copy);
                    }
                    for (depth, twin, colour, mask) in syncs.iter() {
                        if !*colour {
                            record_twin_copy(list, &depth.texture, twin, false, *mask);
                        }
                    }
                    if !swap_barriers.is_empty() {
                        list.ResourceBarrier(swap_barriers);
                    }
                    for (depth, twin, colour, mask) in syncs.iter() {
                        if *colour {
                            record_twin_copy(list, &depth.texture, twin, true, *mask);
                        }
                    }
                    if !pre_plane.is_empty() {
                        list.ResourceBarrier(pre_plane);
                    }
                    for (depth, twin, plane_mask) in plane_syncs.iter() {
                        record_plane_pass(list, Some(self), &depth.texture, twin, *plane_mask);
                    }
                    if !pre_upload.is_empty() {
                        list.ResourceBarrier(pre_upload);
                    }
                    for (upload, _) in uploads {
                        upload.record(list);
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(barriers);
                    }
                    list.Close()
                })
            };
            if let Err(e) = recorded {
                fail(format_args!("a host state prelude did not record ({e})"));
            }
            Some(cmd)
        })
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.mark_gpu_cmd();
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.pooled_uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        (!self.has_states.load(Ordering::Acquire)
            || self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
            && (!self.has_twins.load(Ordering::Acquire)
                || self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
            && (!self.has_compute_twins.load(Ordering::Acquire)
                || self.compute_twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        self.note_step(STEP_COPY);
        deferred.title_written();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
        self.note_step(STEP_FILL);
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1))));
        self.note_step(STEP_FILL);
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
        self.note_step(STEP_FILL);
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
            self.note_step(STEP_REFRESH);
        }
    }

    /// Keeps an in-place [`crate::shadow::Shadow`] (its placed resource and
    /// opened heap) alive until this list is reset without adding a no-op
    /// `Step::Refresh`.
    pub(crate) fn keep_shadow(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let mut deferred = self.deferred();
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        deferred.kept_shadows.entry(key).or_insert_with(|| shadow.clone());
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.gpu_written.insert(key) || !declare_once() {
            deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
            self.note_step(STEP_GPU_WRITE);
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
        self.note_step(STEP_READ_BACK);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
        self.note_step(STEP_WRITE);
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset. Sizes up to 4 MiB are served from the power-of-two size-bucketed
    /// [`UPLOAD_POOL`] and returned on [`HostList::reset`]; private transient
    /// allocations skip unnecessary `mapped()` copy-queue waits.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let shared = card_steps::stage() > 1;
        if let Some(bucket) = upload_pool_bucket(size) {
            let chunk = take_upload_buf(host, bucket, shared)?;
            let buffer = chunk.buffer.clone();
            let data = chunk.data as *mut u8;
            self.deferred().hold_pooled_upload(chunk, bucket, shared);
            return Some((buffer, data));
        }
        let (buffer, data) = if shared {
            host.shared_buffer_private(size)?
        } else {
            host.upload_buffer_private(size)?
        };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        Some((unsafe { buffer.GetGPUVirtualAddress() } + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + at;
        Some((buffer, gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer_private(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, buffer) = (s.chunks[s.current].0.data, s.chunks[s.current].0.buffer.clone());
        let at = s.used;
        s.used += len;
        Some((buffer, at, (data + at as usize) as *mut u8))
    }

    /// Exposes [`Self::scratch_at`] for Wave 9B `DirectDispatchBatch`: allocates
    /// a 256-byte-aligned slice of upload scratch memory, returning
    /// `(upload_buffer, byte_offset, mapped_cpu_ptr)`.
    #[allow(dead_code)]
    pub(crate) fn scratch_buffer_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        self.scratch_at(len)
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        // (`VICTORY_BUDGET_PACK=1`: a slot of a shared buffer; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        let budget = self.budget.get_or_init(Budget::new).as_ref()?;
        let (buffer, offset) = budget.place();
        let data = budget.data();
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            // With a card-resident budget buffer, `zero_card_budget` resets word 0
            // on the GPU via WriteBufferImmediate; skip the per-list PCIe readback
            // and `Step::Host` closure unless diagnostics budget stats are requested.
            #[cfg(not(feature = "diagnostics"))]
            let host_reset = card.is_none();
            #[cfg(feature = "diagnostics")]
            let host_reset = card.is_none() || budget_stat_on();
            if host_reset {
                let at = data;
                // SAFETY: the list's own mapped words, written before it runs.
                // The words after the budget hold what the clamp noted about the
                // list's last run (mesh dispatches: the largest group count
                // asked for, the groups asked in all; the records refused, the
                // largest cost; with the card's copy, as
                // the list's end copied them here): taken, then zeroed.
                let notes = Box::new(move || unsafe {
                    let words = at as *mut u32;
                    let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                    MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                    MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                    let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                    BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                    BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                    for k in 0..5 {
                        words.add(k).write_volatile(0);
                    }
                });
                deferred.copies.push(Step::Host(notes, (0, 0)));
                self.note_step(STEP_HOST);
            }
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer; a packed budget lies `offset` into its own.
        Some(unsafe { card.map_or_else(|| buffer.GetGPUVirtualAddress() + offset, |card| card.GetGPUVirtualAddress()) })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list2.as_ref()?;
        let buffer = host()?.uav_buffer_private(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: relies on D3D12 implicit `COMMON -> COPY_DEST`
    /// buffer promotion for `WriteBufferImmediate`, then queues
    /// `COPY_DEST -> UNORDERED_ACCESS` so it batches with `before_gpu_work()`.
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Some(list2) = self.list2() else {
            return;
        };
        self.before_gpu_work();
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        #[cfg(feature = "diagnostics")]
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        #[cfg(not(feature = "diagnostics"))]
        let zeros = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at,
            Value: 0,
        }];
        // SAFETY: an open list; the buffer is the list's own, rests in `COMMON`
        // at the start of every recording, and implicitly promotes to `COPY_DEST`
        // for `WriteBufferImmediate`.
        unsafe {
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
        }
        self.mark_gpu_cmd();
        self.queue_transition(transition(
            card,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: returns it to `COMMON` (and when diagnostics budget stats
    /// are active copies its stats words to the mapped buffer for the next
    /// submission).
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let Some(Some(card)) = self.card_budget.get() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if budget_stat_on() {
            let Some(Some(budget)) = self.budget.get() else {
                return;
            };
            self.before_gpu_work();
            let (mapped, offset) = budget.place();
            // SAFETY: an open list; both buffers are the list's own. The
            // mapped one is promoted from common to the copy destination.
            unsafe {
                self.list.ResourceBarrier(&[transition(
                    card,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                self.list.CopyBufferRegion(mapped, offset + 4, card, 4, 16);
                self.list.ResourceBarrier(&[transition(
                    card,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            self.mark_gpu_cmd();
            return;
        }
        // Return our UAV budget buffer directly to COMMON (batched with
        // other end-of-list transitions before `list.Close()`).
        self.queue_transition(transition(
            card,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        ));
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer(alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// rotated round-robin across [`BATCH_RING`] independent scratch buffers
    /// (so batch `n` never transitions a buffer currently read by in-flight
    /// `ExecuteIndirect` draws of batch `n - 1`), the batch's place in it,
    /// its usable capacity (leaving [`crate::indirect::batch::DST_TAIL_SLACK`]
    /// bytes at the tail for strided 1-arg execution bounds validation), and
    /// the state the buffer is in. With [`batch_fresh`] every batch has a
    /// buffer of its own, in `COMMON`.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, u32, D3D12_RESOURCE_STATES)> {
        let slice = crate::indirect::batch::dst_bytes();
        let slices = batch_slices();
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, slice_idx) = batch_ring_slot_in(args.1, slices);
        if buffer == args.0.len() {
            let size = u64::from(slices) * u64::from(slice);
            let made = host()?.uav_buffer(size)?;
            name(&made, || format!("indirect batches {size:#x}"));
            args.0.push(made);
        }
        args.1 += 1;
        // Each ring buffer starts a recording in `COMMON` (`batches_common`),
        // then stays in `INDIRECT_ARGUMENT` on subsequent slices of that buffer.
        let state = if slice_idx == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        };
        Some((
            args.0[buffer].clone(),
            slice_idx * slice,
            slice - crate::indirect::batch::DST_TAIL_SLACK,
            state,
        ))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = batch_ring_used_in(std::mem::take(&mut args.1), batch_slices());
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        drop(args);
        if !barriers.is_empty() {
            self.queue_barriers(&barriers);
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        self.queue_transition(barrier);
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        self.mark_d3d_cmd();
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// The list recorded upscaling `id` (`crate::streamline`).
    pub(crate) fn mark_upscale(&self, id: u64) {
        self.mark_gpu_cmd();
        self.upscale.store(id, Ordering::Relaxed);
    }

    /// The upscaling the list recorded, taken (0 for none).
    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale.swap(0, Ordering::Relaxed)
    }

    /// The list recorded copy `id` of the colour without the interface
    /// (`crate::streamline`, frame generation).
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.mark_gpu_cmd();
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The copy the list recorded (0 for none).
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        self.note_step(STEP_RUN);
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
        self.note_step(STEP_HOST);
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
        self.note_step(STEP_HOST);
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
        self.note_step(STEP_TEXTURE);
    }

    /// [`HostList::defer_texture`] of a texture whose upload the list's
    /// prelude records if the check finds it due
    /// (`crate::texture::prelude_uploads`; [`HostList::prelude_uploads`]).
    pub(crate) fn defer_prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Texture(upload.staging()));
        self.note_step(STEP_TEXTURE | STEP_PRELUDE_UPLOAD);
        deferred.prelude_uploads.push(upload);
    }

    /// At submission, after the list's steps: the textures whose upload its
    /// prelude records, each with whether it is the first upload into its
    /// host copy. Their staging buffers are refreshed first (those the
    /// submission's steps left pending). Ported from
    /// Belobug/VIctory-Belobug-AMD 5d6bd84.
    fn prelude_uploads(&self, batch: &mut Batch) -> Vec<(crate::texture::PreludeUpload, bool)> {
        if !self.has_steps(STEP_PRELUDE_UPLOAD) {
            return Vec::new();
        }
        let waiting = self.deferred().prelude_uploads.clone();
        if waiting.is_empty() {
            return Vec::new();
        }
        batch.refresh_textures();
        waiting
            .into_iter()
            .filter_map(|upload| upload.finish_refresh().map(|first| (upload, first)))
            .collect()
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        self.note_step(STEP_PLANE);
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], taken: impl Fn(usize) -> bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.title_written_range(dst, len);
                    // Into a heap's records: the rounds asked for earlier
                    // did not see it (`crate::heap_marks`).
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(dst, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    crate::port::copied(dst, src, len);
                    if stale_fills::on() {
                        stale_fills::note(stale_fills::Kind::Copy, src, len);
                    }
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if stale_fills::on() {
                        stale_fills::note(stale_fills::Kind::Fill, src, len);
                    }
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::heap_marks::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    if free {
                        batch.title_written_range(p.dst, p.len);
                    } else {
                        batch.fill();
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    if shadow.in_place() {
                        continue;
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                        // (It may write anywhere, a heap's records too.)
                        if crate::heap_marks::on() {
                            crate::heap_marks::prep_wrote();
                        }
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: flush any pending
                    // refresh for this shadow first, then queue the write range to
                    // be coalesced per shadow before calling `shadow.writing(...)`.
                    batch.flush_one(shadow);
                    batch.add_gpu_write(shadow, *address, *len);
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due_staging(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
        }
    }
}

/// Unique per-list epoch base (`generation << 32 | 1`), allocated once per list
/// creation or reset so `HostList::changed_something` stays local.
fn next_list_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    (NEXT.fetch_add(1, Ordering::Relaxed) << 32) | 1
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records. In every build: some forty clock
/// reads a submission, for the frame line's split of the submitting thread
/// ([`submit_split_line`]).
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread
/// around its submissions ([`Host::send_late`]): after one is sent, its
/// flight noted in the line, what settled meanwhile and the landed lists
/// reset and given back.
static AFTER_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a submission sent ahead begins the round of the heaps' records
/// (`crate::descriptor::begin_sync_heaps`) as soon as it holds the
/// submission lock, before the steps done on the card are planned and
/// flights are looked at (`VICTORY_HEAP_SYNC_FIRST=1`; off by default: after
/// them, as before).
///
/// The submitting thread waited for those rounds at the end of its
/// preparing, 2.7-5.8 ms a frame in the release run 233354 ("ms waited for"
/// on the heaps' records line, 5% of its samples in profile-y-prof60), while
/// the planning ahead of the round's start took 2-4 ms a frame. What
/// changes: the round reads the heaps' pages earlier, by that planning's
/// time. A record the title writes for this submission after submitting it
/// (which the console's card could miss as well) is left to the next round;
/// a submission that waited for flights to land begins another round after
/// the wait, as the round began there saw what they landed.
fn heap_sync_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_FIRST").is_none_or(|v| v != "0"))
}

/// Since the last frame line, with [`heap_sync_first`]: submissions whose
/// round of the heaps' records was begun first, and those that began
/// another after a wait for flights.
static HEAP_SYNC_FIRST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts into [`SPLIT`].
struct Split(std::cell::Cell<std::time::Instant>);

impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the submitting thread's work, per frame, for the frame-rate
/// line, in every build: what its submissions spent where (the parts add up
/// to the first number; refreshes and copies are inside the lists' steps),
/// and its time after each sending.
fn submit_split_line(frames: f64) {
    let ms: [f64; 16] = std::array::from_fn(|i| SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
    let f: [f64; 4] = std::array::from_fn(|i| FLUSHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let after = AFTER_SEND.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let all: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ms[i]).sum();
    if all + after <= 0.0 {
        return;
    }
    tracing::info!(
        "preparing per frame, the submitting thread: {all:.1} ms in its submissions: {:.1} asking the write watch ({:.1} of them \
         finding what to ask), {:.1} putting the title's bytes under flights' writes, {:.1} in the lists' steps (refreshes {:.1} \
         in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on several threads, {:.1} one at a time in {:.0} \
         before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies \
         in the card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the \
         submission lock, {:.1} planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is \
         swept; at the end {:.1} waiting for the heaps' records; after the sending {after:.1} (the flight noted, landed lists \
         reset and given back)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
    );
    let [first, again] = [0, 1].map(|i| HEAP_SYNC_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if first + again > 0.0 {
        tracing::info!(
            "the heaps' records begun as a submission took the lock, per frame (VICTORY_HEAP_SYNC_FIRST=1): {first:.1}, and \
             {again:.1} begun again after a wait for flights"
        );
    }
}

/// More of the preparing, per frame, for the frame-rate line (diagnostics).
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    if e[0] > 0.0 {
        tracing::info!(
            "asked early by a thread of its own per frame: {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
            e[0],
            e[1] / 1e3
        );
    }
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Last `(key, index_in_refreshes)` touched by [`Batch::add`], invalidated
    /// whenever `refreshes` / `index` is mutated (`flush_one`, `flush`, `give_back`).
    last_add: (usize, usize),
    /// Last `(key, from, to)` hit in `ahead`, avoiding repeated hash lookups
    /// for consecutive refreshes on the same buffer.
    last_ahead: (usize, usize, usize),
    /// Staging buffers (by address) refreshed since the last overlapping title
    /// write (or due to be), mapped to their title-memory `[from, to)` span so
    /// [`Batch::title_written_range`] evicts only overlapping textures.
    textures: ByCopy<(usize, usize)>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// Per copy the submission refreshes, the span of all its refreshes, in
    /// the order the copies first come ([`Batch::copy_spans`]); where each
    /// copy (by address) is in it.
    spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    spans_at: ByCopy<usize>,
    /// Fused `refresh_front` scratch parallel to `spans`: per-copy `(from, to)`
    /// up to each part's first `GpuWrite`, and the part number that last wrote it.
    front_ranges: Vec<(usize, usize)>,
    front_given: Vec<u32>,
    /// Copies that saw a `GpuWrite` before their first `Refresh` in a part.
    front_written: ByCopy<u32>,
    /// Textures collected during the fused `copy_spans` walk when `refresh_front()` is on.
    front_due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// Whether `copy_spans` already populated `front_ranges` / `front_due`.
    front_built: bool,
    /// Dirty `(span_idx, from, to)` entries collected in Phase 1 of `refresh_front`.
    front_dirty: Vec<(usize, usize, usize)>,
    /// Room for the submission's one asking's ranges.
    ranges: Vec<(usize, usize)>,
    /// Deferred `Step::GpuWrite` ranges `(shadow, from, to)` coalesced per shadow
    /// before calling `Shadow::writing`.
    gpu_writes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Shadows with queued entries in `gpu_writes`.
    gpu_writes_set: ByCopy<()>,
    /// Coalesced declared shader writes actually passed to `Shadow::writing`
    /// during this submission (returned by `take_declared`, matching `copy_back_done` 1:1).
    declared: Vec<Declared>,
    declared_at: ByCopy<usize>,
    declared_seen: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
}

thread_local! {
    /// The last submission's [`Batch`] on this thread, emptied, with the
    /// room its tables and lists grew to: some 28 submissions a frame
    /// each made them anew, grown from nothing (hash tables rehashed as
    /// they grew, about 2% of the submitting thread in profile-y-prof60).
    static SPARE_BATCH: std::cell::Cell<Option<Batch>> = const { std::cell::Cell::new(None) };
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_FRONT").is_none_or(|v| v != "0"))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
#[cfg(test)]
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. The callers stop their walk there instead
    /// (`refresh_ahead`); the tests of [`written_spans`] use it.
    #[cfg_attr(not(test), allow(dead_code))]
    Title,
    Nothing,
    /// Another part of the submission begins.
    #[cfg_attr(not(test), allow(dead_code))]
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }

    #[test]
    fn card_spans_coalesce_overlapping_and_adjacent_pieces_only() {
        use crate::shadow::CardSpan;
        let span = |from: u32, to: u32, first: u32, pieces: u32| CardSpan { from, to, first, pieces, skew: 128 };
        let input = [
            span(0x100, 0x200, 0, 1),    // piece 0
            span(0x8000, 0x1_2000, 0, 2), // pieces 0..2 (overlaps piece 0)
            span(0x2_0000, 0x2_1000, 2, 1), // piece 2 (adjacent to piece 1)
            span(0x5_0000, 0x6_1000, 5, 2), // pieces 5..7 (gap at 3, 4)
            span(0x7_0000, 0x7_0400, 7, 1), // piece 7 (adjacent to piece 6)
        ];
        let merged = super::coalesce_card_spans(&input);
        assert_eq!(merged.len(), 2);
        assert_eq!((merged[0].0.first, merged[0].0.pieces, merged[0].0.skew), (0, 3, 128));
        assert_eq!(merged[0].1, 0..3);
        assert_eq!((merged[1].0.first, merged[1].0.pieces, merged[1].0.skew), (5, 3, 128));
        assert_eq!(merged[1].1, 3..5);
        // Verify each original range's offset inside the coalesced `differs` slot.
        let mut at = 10u32;
        let mut mapped = Vec::new();
        for (m, group) in &merged {
            let base = at;
            at += m.pieces;
            for idx in group.clone() {
                mapped.push(base + (input[idx].first - m.first));
            }
        }
        assert_eq!(mapped, [10, 10, 12, 13, 15]);
        assert_eq!(at, 16);
    }

    #[test]
    fn pack_card_batch_item_and_coalesce_piece_runs() {
        let w = super::pack_card_batch_item(42, 8191, 0xF120, 0x10_0000, 123_456, 2);
        assert_eq!(w[0], 42);
        assert_eq!(w[1] >> 16, 8191);
        assert_eq!(w[1] & 0xFFFF, 0xF120);
        assert_eq!(w[2], 0x10_0000);
        assert_eq!(w[3] >> 2, 123_456);
        assert_eq!(w[3] & 3, 2);

        assert_eq!(super::coalesce_piece_runs(&[]), []);
        assert_eq!(super::coalesce_piece_runs(&[5]), [(5, 1)]);
        assert_eq!(
            super::coalesce_piece_runs(&[0, 1, 2, 5, 6, 10, 11, 12, 13]),
            [(0, 3), (5, 2), (10, 4)]
        );
    }
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

impl Batch {
    /// This thread's last one, emptied ([`SPARE_BATCH`]), or a new one.
    fn reused() -> Batch {
        SPARE_BATCH.take().unwrap_or_default()
    }

    /// Emptied (the room kept) for the thread's next submission.
    fn give_back(mut self) {
        self.refreshes.clear();
        self.index.clear();
        self.last_add = (0, 0);
        self.last_ahead = (0, 0, 0);
        self.textures.clear();
        self.due.clear();
        self.placed.clear();
        self.fills.clear();
        self.ahead.clear();
        self.front = false;
        self.spans.clear();
        self.spans_at.clear();
        self.front_ranges.clear();
        self.front_given.clear();
        self.front_written.clear();
        self.front_due.clear();
        self.front_built = false;
        self.front_dirty.clear();
        self.ranges.clear();
        self.gpu_writes.clear();
        self.gpu_writes_set.clear();
        self.declared.clear();
        self.declared_at.clear();
        self.declared_seen.clear();
        SPARE_BATCH.set(Some(self));
    }

    /// Per copy that `runs` refresh, the span of all its refreshes, into
    /// [`Batch::spans`]: the submission's one asking asks about those
    /// ([`crate::watch::ask_once`]), and behind flights those of copies
    /// shaders may be writing are looked at ([`Batch::stale_under_flights`]).
    /// When `need_all` (`refresh_front()`) is true, fuses `front_spans` and
    /// `wide_textures()` collection into the same single walk over `runs`
    /// using reusable `Batch` scratch (zero duplicate list walks, zero heap
    /// hash-map allocations per submission).
    fn copy_spans(&mut self, runs: &[&HostList], parts: &[usize], need_all: bool, need_pending: bool) {
        self.spans.clear();
        self.spans_at.clear();
        self.front_ranges.clear();
        self.front_given.clear();
        self.front_written.clear();
        self.front_due.clear();
        self.front_built = need_all;
        let collect_tex = need_all && wide_textures();
        let step_mask = if need_all {
            if collect_tex {
                STEP_REFRESH | STEP_GPU_WRITE | STEP_TEXTURE
            } else {
                STEP_REFRESH | STEP_GPU_WRITE
            }
        } else {
            STEP_REFRESH
        };
        let mut part = 1u32;
        // (Most come several times on end.)
        let mut last = (0usize, 0usize);
        for (n, list) in runs.iter().enumerate() {
            if need_all && parts.contains(&n) {
                part += 1;
            }
            if !list.has_steps(step_mask) {
                continue;
            }
            let deferred = list.deferred();
            if deferred.summary_built {
                for entry in &deferred.summary.shadows {
                    let shadow = &entry.shadow;
                    let has_ref = entry.all.0 < entry.all.1;
                    if has_ref
                        && (need_all || shadow.is_watched_any() || (need_pending && shadow.writes_pending()))
                    {
                        let (from, to) = entry.all;
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), from, to));
                                    if need_all {
                                        let written_part = self.front_written.get(&key).copied().unwrap_or(0);
                                        self.front_ranges.push((usize::MAX, 0));
                                        self.front_given.push(written_part);
                                    }
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        let span = &mut self.spans[at];
                        (span.1, span.2) = (span.1.min(from), span.2.max(to));
                        if need_all && self.front_given[at] != part && entry.pre_write.0 < entry.pre_write.1 {
                            let fr = &mut self.front_ranges[at];
                            (fr.0, fr.1) = (fr.0.min(entry.pre_write.0), fr.1.max(entry.pre_write.1));
                        }
                        if need_all && entry.gpu_written {
                            self.front_given[at] = part;
                        }
                    } else if need_all && entry.gpu_written {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if let Some(&at) = self.spans_at.get(&key) {
                            self.front_given[at] = part;
                        } else {
                            self.front_written.insert(key, part);
                        }
                    }
                }
                if collect_tex {
                    for staging in &deferred.summary.textures {
                        if self.texture_due_staging(staging) {
                            self.front_due.push(staging.clone());
                        }
                    }
                }
                continue;
            }
            for step in &deferred.copies {
                match step {
                    Step::Refresh(shadow, address, len) => {
                        if shadow.in_place() {
                            continue;
                        }
                        if !need_all && !shadow.is_watched_any() && !(need_pending && shadow.writes_pending()) {
                            continue;
                        }
                        let (from, to) = (*address, *address + *len);
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), from, to));
                                    if need_all {
                                        let written_part = self.front_written.get(&key).copied().unwrap_or(0);
                                        self.front_ranges.push((usize::MAX, 0));
                                        self.front_given.push(written_part);
                                    }
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        let span = &mut self.spans[at];
                        (span.1, span.2) = (span.1.min(from), span.2.max(to));
                        if need_all && self.front_given[at] != part {
                            let fr = &mut self.front_ranges[at];
                            (fr.0, fr.1) = (fr.0.min(from), fr.1.max(to));
                        }
                    }
                    Step::GpuWrite(shadow, ..) if need_all => {
                        if shadow.in_place() {
                            continue;
                        }
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if let Some(&at) = self.spans_at.get(&key) {
                            self.front_given[at] = part;
                        } else {
                            self.front_written.insert(key, part);
                        }
                    }
                    Step::Texture(staging) if collect_tex => {
                        if self.texture_due_staging(staging) {
                            self.front_due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// [`stale_under_flights`] of the submission's refreshes, from
    /// [`Batch::copy_spans`]: the copies shaders may be writing now, in the
    /// order they first come, with the span of all their refreshes.
    fn stale_under_flights(&self) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
        stale_of(self.spans.iter().filter(|s| s.0.writes_pending()).cloned().collect())
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        if shadow.in_place() || len == 0 {
            return;
        }
        if war_check::tracking() {
            war_check::read(shadow, address, len);
        }
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.last_ahead.0 == key && key != 0 && self.last_ahead.1 <= address && end <= self.last_ahead.2 {
            return;
        }
        if !self.ahead.is_empty()
            && let Some(&(from, to)) = self.ahead.get(&key)
            && from <= address
            && end <= to
        {
            self.last_ahead = (key, from, to);
            return;
        }
        if self.last_add.0 == key && key != 0 {
            let r = &mut self.refreshes[self.last_add.1];
            (r.1, r.2) = (r.1.min(address), r.2.max(end));
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                self.last_add = (key, at);
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                let at = self.refreshes.len();
                self.index.insert(key, at);
                self.refreshes.push((shadow.clone(), address, end));
                self.last_add = (key, at);
            }
        }
    }

    /// Queues a `Step::GpuWrite` range to be coalesced per shadow before calling
    /// `Shadow::writing` (cutting redundant `pending`/`flights` lock churn).
    fn add_gpu_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let end = address + len;
        if let Some((last_s, last_from, last_to)) = self.gpu_writes.last_mut()
            && std::sync::Arc::as_ptr(last_s) as usize == key
            && address <= *last_to
            && *last_from <= end
        {
            *last_from = (*last_from).min(address);
            *last_to = (*last_to).max(end);
            return;
        }
        self.gpu_writes.push((shadow.clone(), address, end));
        self.gpu_writes_set.insert(key, ());
    }

    /// Sorts and coalesces queued `Step::GpuWrite` ranges per shadow, invokes
    /// `Shadow::writing` once per unique coalesced range, and records the exact
    /// same ranges in `self.declared` so `copy_back_done` matches `Shadow::writing` 1:1.
    fn flush_gpu_writes(&mut self) {
        if self.gpu_writes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let count = self.gpu_writes.len() as u64;
        #[cfg(feature = "diagnostics")]
        let snapshot = std::time::Instant::now();
        let mut emit = |shadow: std::sync::Arc<crate::shadow::Shadow>, from: usize, to: usize| {
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            if !self.declared_seen.insert((key, from, to)) {
                return;
            }
            shadow.writing(from, to - from);
            let idx = *self.declared_at.entry(key).or_insert_with(|| {
                let i = self.declared.len();
                self.declared.push((shadow, Vec::new()));
                i
            });
            self.declared[idx].1.push((from, to));
        };
        if self.gpu_writes.len() == 1 {
            let (shadow, from, to) = self.gpu_writes.pop().unwrap();
            emit(shadow, from, to);
        } else {
            self.gpu_writes
                .sort_unstable_by_key(|(s, from, to)| (std::sync::Arc::as_ptr(s) as usize, *from, *to));
            let mut cur: Option<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = None;
            for (shadow, from, to) in self.gpu_writes.drain(..) {
                match cur.as_mut() {
                    Some((cs, _, cto)) if std::sync::Arc::ptr_eq(cs, &shadow) && from <= *cto => {
                        *cto = (*cto).max(to);
                    }
                    _ => {
                        if let Some((cs, cfrom, cto)) = cur.replace((shadow, from, to)) {
                            emit(cs, cfrom, cto);
                        }
                    }
                }
            }
            if let Some((cs, cfrom, cto)) = cur {
                emit(cs, cfrom, cto);
            }
        }
        self.gpu_writes_set.clear();
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GpuWrites, count);
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
        }
    }

    /// Returns the coalesced shader-written ranges declared during this submission.
    fn take_declared(&mut self) -> Vec<Declared> {
        self.flush_gpu_writes();
        self.declared_at.clear();
        self.declared_seen.clear();
        std::mem::take(&mut self.declared)
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead.remove(&key);
            if self.last_ahead.0 == key {
                self.last_ahead = (0, 0, 0);
            }
        }
        let Some(at) = self.index.remove(&key) else {
            return;
        };
        if self.gpu_writes_set.contains_key(&key) {
            self.flush_gpu_writes();
        }
        self.last_add = (0, 0);
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        SPLIT[10].fetch_add(1, Ordering::Relaxed);
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        if war_check::on() {
            war_check::wrote(shadow, from, to, copied as usize);
        }
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, copied, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// records its title-memory span for range-scoped invalidation).
    fn texture_due_staging(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as usize;
        let (at, len) = staging.memory();
        self.textures.insert(key, (at, at.saturating_add(len))).is_none()
    }

    /// Generic test helper mirroring [`Batch::texture_due_staging`] with a
    /// full-address-space span.
    #[cfg(test)]
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures
            .insert(std::sync::Arc::as_ptr(staging) as *const () as usize, (0, usize::MAX))
            .is_none()
    }

    /// Before a step that may write arbitrary title memory (`Step::Run`):
    /// pending GPU writes, fills, textures, and refreshes are done first in
    /// one merged parallel pass, and all cached refreshes/textures are cleared.
    fn title_written(&mut self) {
        self.flush_with_fills();
        self.ahead.clear();
        self.last_ahead = (0, 0, 0);
        self.textures.clear();
    }

    /// Before a step that writes a known title-memory range `[dst, dst + len)`
    /// (`Step::Copy` or `free` `Step::Placed`): computes `[dst, dst + len)`
    /// plus any section-aliased views from [`crate::watch::elsewhere`], flushes
    /// ONLY pending fills/textures/refreshes overlapping those spans, and
    /// evicts ONLY overlapping entries from `self.ahead` and `self.textures`.
    fn title_written_range(&mut self, dst: usize, len: usize) {
        if len == 0 {
            return;
        }
        self.flush_gpu_writes();
        let end = dst.saturating_add(len);
        let aliases = crate::watch::elsewhere(dst, len);
        let mut written: Vec<(usize, usize)> = Vec::with_capacity(1 + aliases.len());
        written.push((dst, end));
        for (_, others) in aliases {
            for other in others {
                written.push((other, other.saturating_add(crate::watch::PAGE)));
            }
        }
        let overlaps = |a: usize, b: usize| a < b && written.iter().any(|&(wa, wb)| wa < b && a < wb);

        // 1. Flush overlapping upload fills (WAR hazard on title memory).
        if !self.fills.is_empty()
            && self
                .fills
                .iter()
                .any(|&(_, fsrc, flen)| overlaps(fsrc, fsrc.saturating_add(flen)))
        {
            let started = std::time::Instant::now();
            let mut keep_fills = Vec::with_capacity(self.fills.len());
            for &(fdst, fsrc, flen) in &self.fills {
                if overlaps(fsrc, fsrc.saturating_add(flen)) {
                    copy_mapped(fdst as *mut u8, fsrc as *const u8, flen, false);
                } else {
                    keep_fills.push((fdst, fsrc, flen));
                }
            }
            self.fills = keep_fills;
            let took = started.elapsed();
            PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
            SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
        }

        // 2. Flush overlapping pending textures (WAR hazard on title memory).
        if !self.due.is_empty()
            && self.due.iter().any(|st| {
                let (at, mlen) = st.memory();
                overlaps(at, at.saturating_add(mlen))
            })
        {
            let mut flush_tex = Vec::new();
            let mut keep_tex = Vec::with_capacity(self.due.len());
            for staging in self.due.drain(..) {
                let (at, mlen) = staging.memory();
                if overlaps(at, at.saturating_add(mlen)) {
                    flush_tex.push(staging);
                } else {
                    keep_tex.push(staging);
                }
            }
            self.due = keep_tex;
            if flush_tex.len() >= 2 && wide_textures() {
                let started = std::time::Instant::now();
                let before = PREPARING[2].load(Ordering::Relaxed);
                crate::shadow::wide_each_ref(flush_tex.len(), &|i| flush_tex[i].refresh());
                let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
                PREPARING[2].fetch_sub(
                    summed.saturating_sub(started.elapsed().as_micros() as u64),
                    Ordering::Relaxed,
                );
            } else {
                for staging in flush_tex {
                    staging.refresh();
                }
            }
        }

        // 3. Flush overlapping pending buffer refreshes (WAR hazard on title memory).
        if !self.refreshes.is_empty() && self.refreshes.iter().any(|(_, from, to)| overlaps(*from, *to)) {
            let started = std::time::Instant::now();
            let mut flush_refs = Vec::new();
            let mut keep_refs = Vec::with_capacity(self.refreshes.len());
            self.index.clear();
            self.last_add = (0, 0);
            for (shadow, from, to) in self.refreshes.drain(..) {
                if overlaps(from, to) {
                    flush_refs.push((shadow, from, to));
                } else {
                    let key = std::sync::Arc::as_ptr(&shadow) as usize;
                    let idx = keep_refs.len();
                    self.index.insert(key, idx);
                    keep_refs.push((shadow, from, to));
                }
            }
            self.refreshes = keep_refs;
            if crate::watch::light() && !flush_refs.is_empty() {
                crate::watch::with_journal(|j| {
                    flush_refs.retain(|(shadow, from, to)| !shadow.nothing_new_in(*from, *to - *from, j));
                });
            }
            if flush_refs.len() >= 4 && wide_refresh() {
                let before = PREPARING[0].load(Ordering::Relaxed);
                crate::shadow::wide_each_ref(flush_refs.len(), &|i| {
                    let (shadow, from, to) = &flush_refs[i];
                    Self::update(shadow, *from, *to);
                });
                let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
                PREPARING[0].fetch_sub(
                    summed.saturating_sub(started.elapsed().as_micros() as u64),
                    Ordering::Relaxed,
                );
            } else {
                for (shadow, from, to) in flush_refs {
                    Self::update(&shadow, from, to);
                }
            }
            SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 4. Evict ONLY overlapping entries from `self.ahead` and `self.textures`.
        if !self.ahead.is_empty() {
            self.ahead.retain(|_, &mut (from, to)| !overlaps(from, to));
            if self.last_ahead.0 != 0 && overlaps(self.last_ahead.1, self.last_ahead.2) {
                self.last_ahead = (0, 0, 0);
            }
        }
        if !self.textures.is_empty() {
            self.textures.retain(|_, &mut (from, to)| !overlaps(from, to));
        }
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    ///
    /// Uses a 2-phase pipeline:
    /// 1. Read-only `JOURNAL.read()` classification across `victory-wide` with
    ///    zero concurrent `Shadow::update` / `guard()` (`JOURNAL.write()`) writers.
    /// 2. Sort dirty spans descending by byte length (heaviest-first: `0x37c30000`
    ///    and multi-MiB buffers first, then textures, then remaining dirty buffers)
    ///    and dispatch in one flat `wide_each_ref` pass.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        if !self.front_built {
            self.copy_spans(runs, parts, true, false);
        }
        self.front = true;
        self.last_ahead = (0, 0, 0);
        let mut total_front = 0usize;
        for (i, &(from, to)) in self.front_ranges.iter().enumerate() {
            if from < to {
                let key = std::sync::Arc::as_ptr(&self.spans[i].0) as usize;
                self.ahead.insert(key, (from, to));
                total_front += 1;
            }
        }
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(total_front as u64, Ordering::Relaxed);
        if total_front == 0 && self.front_due.is_empty() {
            return;
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));

        // Phase 1: pure read-only `JOURNAL.read()` no-op filter (eliminates
        // `JOURNAL.write()` convoy stalling parallel no-op checks).
        const FEW: usize = 256;
        const FILTER_CHUNK: usize = 128;
        self.front_dirty.clear();
        if total_front > 0 {
            if total_front <= FEW {
                let mut noops = 0u64;
                crate::watch::with_journal(|j| {
                    for (i, &(from, to)) in self.front_ranges.iter().enumerate() {
                        if from < to {
                            if self.spans[i].0.nothing_new_in(from, to - from, j) {
                                noops += 1;
                            } else {
                                self.front_dirty.push((i, from, to));
                            }
                        }
                    }
                });
                if noops > 0 {
                    FLUSHES[2].fetch_add(noops, Ordering::Relaxed);
                }
            } else {
                let spans = &self.spans;
                let front_ranges = &self.front_ranges;
                let n_chunks = front_ranges.len().div_ceil(FILTER_CHUNK);
                let dirty_all: Mutex<Vec<(usize, usize, usize)>> =
                    Mutex::new(std::mem::take(&mut self.front_dirty));
                crate::shadow::wide_each_ref(n_chunks, &|c| {
                    let start = c * FILTER_CHUNK;
                    let end = (start + FILTER_CHUNK).min(front_ranges.len());
                    let mut local_dirty: Vec<(usize, usize, usize)> = Vec::new();
                    let mut noops = 0u64;
                    crate::watch::with_journal(|j| {
                        for (offset, &(from, to)) in front_ranges[start..end].iter().enumerate() {
                            if from < to {
                                let i = start + offset;
                                if spans[i].0.nothing_new_in(from, to - from, j) {
                                    noops += 1;
                                } else {
                                    local_dirty.push((i, from, to));
                                }
                            }
                        }
                    });
                    if noops > 0 {
                        FLUSHES[2].fetch_add(noops, Ordering::Relaxed);
                    }
                    if !local_dirty.is_empty() {
                        dirty_all
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(local_dirty);
                    }
                });
                self.front_dirty = dirty_all.into_inner().unwrap_or_else(|e| e.into_inner());
            }
        }

        // Phase 2: sort dirty spans descending by byte length so huge buffers
        // (e.g. 174 MiB `0x37c30000`) launch FIRST and never tail-straggle.
        self.front_dirty
            .sort_unstable_by_key(|&(_, from, to)| std::cmp::Reverse(to - from));
        let ahead = self.front_dirty.len() > 1 && !crate::watch::is_kept();
        if ahead {
            self.ranges.clear();
            self.ranges.extend(
                self.front_dirty
                    .iter()
                    .filter(|&&(i, _, _)| self.spans[i].0.asked_ahead())
                    .map(|&(_, from, to)| (from, to)),
            );
            crate::watch::ask_ahead(&self.ranges);
        }
        FLUSHES[3].fetch_add(self.front_dirty.len() as u64, Ordering::Relaxed);

        let big_n = self
            .front_dirty
            .partition_point(|&(_, from, to)| to - from >= (1 << 20));
        let due_n = self.front_due.len();
        let total = self.front_dirty.len() + due_n;
        if total == 1 {
            if due_n == 1 {
                self.front_due[0].refresh();
            } else {
                let (idx, from, to) = self.front_dirty[0];
                Self::update(&self.spans[idx].0, from, to);
            }
        } else if total > 1 {
            let spans = &self.spans;
            let dirty = &self.front_dirty;
            let due = &self.front_due;
            crate::shadow::wide_each_ref(total, &|i| {
                if i < big_n {
                    let (idx, from, to) = dirty[i];
                    Self::update(&spans[idx].0, from, to);
                } else if i < big_n + due_n {
                    due[i - big_n].refresh();
                } else {
                    let (idx, from, to) = dirty[i - due_n];
                    Self::update(&spans[idx].0, from, to);
                }
            });
        }
        self.front_due.clear();
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2]
            .map(|i| PREPARING[i].load(Ordering::Relaxed))
            .iter()
            .zip(before)
            .map(|(now, was)| now.saturating_sub(was))
            .collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        if !runs.iter().any(|l| l.has_steps(STEP_GPU_WRITE)) {
            return;
        }
        const RELEVANT: u16 = STEP_REFRESH | STEP_GPU_WRITE | STEP_COPY | STEP_RUN | STEP_PLACED;
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            if !list.has_steps(RELEVANT) {
                continue;
            }
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let mut due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        if due.is_empty() {
            return;
        }
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::watch::with_journal(|j| {
            due.retain(|(shadow, from, to)| !shadow.nothing_new_in(*from, *to - *from, j));
        });
        crate::shadow::wide_each_ref(due.len(), &|i| {
            let (shadow, from, to) = &due[i];
            Self::update(shadow, *from, *to);
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for &(dst, src, len) in &self.fills {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = &self.fills;
            crate::shadow::wide_each_ref(fills.len().div_ceil(PART), &|i| {
                let start = i * PART;
                let end = (start + PART).min(fills.len());
                for &(dst, src, len) in &fills[start..end] {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        self.fills.clear();
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = &self.due;
        crate::shadow::wide_each_ref(due.len(), &|i| due[i].refresh());
        self.due.clear();
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    /// Flushes pending textures, buffer refreshes, and upload fills together in
    /// one merged `wide_each_ref` pass (ordered heaviest-first: textures,
    /// refreshes, fills), eliminating 2/3 of per-submit worker barrier wakeups.
    fn flush_with_fills(&mut self) {
        self.flush_inner(true);
    }

    #[cfg(test)]
    fn flush(&mut self) {
        self.flush_inner(false);
    }

    fn flush_inner(&mut self, include_fills: bool) {
        const FEW_REFRESH: usize = 256;
        const FILTER_CHUNK: usize = 128;
        const FILL_PART: usize = 64;
        const FEW_FILLS: usize = 96;

        // Flush any coalesced `Step::GpuWrite` declarations BEFORE any pending
        // refreshes or title-memory writes, so `Shadow::update` and subsequent
        // CPU writes observe every shader-written range in exact order.
        self.flush_gpu_writes();
        self.index.clear();
        self.last_add = (0, 0);
        let has_fills = include_fills && !self.fills.is_empty();
        if self.due.is_empty() && self.refreshes.is_empty() && !has_fills {
            return;
        }
        let began = std::time::Instant::now();
        let had_refreshes = !self.refreshes.is_empty();
        let all_refreshes = self.refreshes.len();
        let light = crate::watch::light();

        // Phase 1: Pure read-only `JOURNAL.read()` no-op filter (mirrors
        // `refresh_front`) so `nothing_new_in` NEVER stalls behind concurrent
        // `Self::update` / `JOURNAL.write()` writers.
        if light && !self.refreshes.is_empty() {
            let started = std::time::Instant::now();
            if self.refreshes.len() <= FEW_REFRESH || !wide_refresh() {
                crate::watch::with_journal(|j| {
                    self.refreshes
                        .retain(|(shadow, from, to)| !shadow.nothing_new_in(*from, *to - *from, j));
                });
                FLUSHES[2].fetch_add((all_refreshes - self.refreshes.len()) as u64, Ordering::Relaxed);
            } else {
                let refreshes = &self.refreshes;
                let n_chunks = refreshes.len().div_ceil(FILTER_CHUNK);
                let dirty_all: Mutex<Vec<usize>> = Mutex::new(Vec::new());
                crate::shadow::wide_each_ref(n_chunks, &|c| {
                    let start = c * FILTER_CHUNK;
                    let end = (start + FILTER_CHUNK).min(refreshes.len());
                    let mut local_dirty: Vec<usize> = Vec::new();
                    let mut noops = 0u64;
                    crate::watch::with_journal(|j| {
                        for (offset, (shadow, from, to)) in refreshes[start..end].iter().enumerate() {
                            if shadow.nothing_new_in(*from, *to - *from, j) {
                                noops += 1;
                            } else {
                                local_dirty.push(start + offset);
                            }
                        }
                    });
                    if noops > 0 {
                        FLUSHES[2].fetch_add(noops, Ordering::Relaxed);
                    }
                    if !local_dirty.is_empty() {
                        dirty_all
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(local_dirty);
                    }
                });
                let mut dirty_idx = dirty_all.into_inner().unwrap_or_else(|e| e.into_inner());
                dirty_idx.sort_unstable();
                let mut cur = 0usize;
                let mut idx = 0usize;
                self.refreshes.retain(|_| {
                    let keep = cur < dirty_idx.len() && dirty_idx[cur] == idx;
                    if keep {
                        cur += 1;
                    }
                    idx += 1;
                    keep
                });
            }
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        if self.due.is_empty() && self.refreshes.is_empty() && !has_fills {
            if had_refreshes {
                SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                FLUSHES[0].fetch_add(1, Ordering::Relaxed);
                FLUSHES[1].fetch_add(all_refreshes as u64, Ordering::Relaxed);
            }
            return;
        }

        // Phase 2: Sort remaining dirty refreshes descending by byte length so
        // huge buffers launch first and never tail-straggle.
        if self.refreshes.len() > 1 {
            self.refreshes
                .sort_unstable_by_key(|(_, from, to)| std::cmp::Reverse(*to - *from));
        }

        // One write-watch asking for copies that lie close together, not one per copy.
        let ahead = self.refreshes.len() > 1 && !crate::watch::is_kept();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        let wide_tex = wide_textures() && !self.due.is_empty();
        let wide_ref = wide_refresh() && !self.refreshes.is_empty();
        let wide_fill = include_fills && wide_fills() && !self.fills.is_empty();

        let tex_items = if wide_tex { self.due.len() } else { 0 };
        let ref_items = if wide_ref { self.refreshes.len() } else { 0 };
        let big_n = if wide_ref {
            self.refreshes.partition_point(|(_, from, to)| *to - *from >= (1 << 20))
        } else {
            0
        };
        let fill_items = if wide_fill { self.fills.len().div_ceil(FILL_PART) } else { 0 };
        let total_wide = tex_items + ref_items + fill_items;

        let worth_wide = total_wide >= 2
            && (tex_items > 0
                || ref_items >= 2
                || (ref_items > 0 && fill_items > 0)
                || (wide_fill && self.fills.len() >= FEW_FILLS));

        let mut ran_wide_fills = false;
        if worth_wide {
            let _flush = crate::timeline::span("refreshes of copies");
            let started = std::time::Instant::now();
            let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
            if wide_ref {
                FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            }
            let due = &self.due;
            let refreshes = &self.refreshes;
            let fills = &self.fills;
            let ref_tex_end = ref_items + tex_items;
            crate::shadow::wide_each_ref(total_wide, &|i| {
                // Heaviest-first scheduling: >= 1 MiB dirty buffers, then textures,
                // then remaining dirty buffers, then upload fills.
                if i < big_n {
                    let (shadow, from, to) = &refreshes[i];
                    Self::update(shadow, *from, *to);
                } else if i < big_n + tex_items {
                    due[i - big_n].refresh();
                } else if i < ref_tex_end {
                    let (shadow, from, to) = &refreshes[i - tex_items];
                    Self::update(shadow, *from, *to);
                } else {
                    let f = i - ref_tex_end;
                    let start = f * FILL_PART;
                    let end = (start + FILL_PART).min(fills.len());
                    for &(dst, src, len) in &fills[start..end] {
                        copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    }
                }
            });
            if wide_tex {
                self.due.clear();
            }
            if wide_ref {
                self.refreshes.clear();
            }
            if wide_fill {
                self.fills.clear();
                ran_wide_fills = true;
            }
            // Wall-clock accounting instead of summed per-thread durations.
            let took = started.elapsed().as_micros() as u64;
            let summed_copy = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before[0]);
            let summed_tex = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before[1]);
            PREPARING[2].fetch_sub(summed_tex, Ordering::Relaxed);
            PREPARING[0].fetch_sub(summed_copy, Ordering::Relaxed);
            PREPARING[0].fetch_add(took, Ordering::Relaxed);
        }

        // Drain any remaining serial categories (below parallel threshold or toggle off).
        if !self.due.is_empty() {
            self.due.drain(..).for_each(|staging| staging.refresh());
        }
        if !self.refreshes.is_empty() {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if include_fills && !self.fills.is_empty() {
            let fill_started = std::time::Instant::now();
            for &(dst, src, len) in &self.fills {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
            self.fills.clear();
            let took = fill_started.elapsed();
            PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
            SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
        }

        if ahead {
            crate::watch::ask_ahead_done();
        }
        if had_refreshes {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all_refreshes as u64, Ordering::Relaxed);
        } else if ran_wide_fills {
            SPLIT[7].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _ = copy_mapped_all(dst, src, len, title_dst);
}

/// Copies `len` bytes like [`copy_mapped`], returning `true` when the fast bulk
/// kernel copy wrote every page without falling back to sparse/piecewise reads.
pub(crate) fn copy_mapped_all(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) -> bool {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return true;
        }
        2 => return true,
        _ => {}
    }
    if len == 0 {
        return true;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return false;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded, and it
        // must be a mapping of the host's.
        crate::watch::materialize(dst as usize, len);
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return true;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return false;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
    false
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // A view in the runtime's books alone (`VICTORY_SOFT_VIEWS`) is a
        // placeholder to the host, which would have it read as zeros: its
        // bytes come from the pages, and the host is asked only about what
        // lies before the next such view.
        let mut plain = remaining;
        if let Some(soft) = crate::watch::soft() {
            let (from_pages, n) = (soft.read)(at as usize, to, remaining);
            if from_pages && n != 0 {
                offset += n;
                continue;
            }
            if n != 0 {
                plain = n;
            }
        }
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(plain);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut runs = crate::inplace::shown_runs(start, len);
    if runs.is_empty() {
        runs.push((start, len));
    }
    for (at, n) in runs {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // read from their pages, and stay as they are: no view of the host's is
    // made for our reading. What lies between them is read as before.
    if let Some(soft) = crate::watch::soft() {
        let mut done = 0;
        while done < len {
            let (at, to) = (src.wrapping_add(done), dst.wrapping_add(done));
            let (mut from_pages, mut n) = (soft.read)(at as usize, to, len - done);
            if !from_pages && n != 0 && !read_plain(at, to, n) {
                // (Mapped so between the question and the read: once more.)
                (from_pages, n) = (soft.read)(at as usize, to, len - done);
                if !from_pages {
                    return false;
                }
            }
            if n == 0 {
                return false;
            }
            done += n;
        }
        return true;
    }
    // (The kernel's read does not fault into the handler that makes lazily
    // mapped title memory real.)
    crate::watch::materialize(src as usize, len);
    read_plain(src, dst, len)
}

/// [`read`] of memory the host has mapped, or has not.
fn read_plain(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::watch::materialize(dst as usize, len);
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need. Small buffers (`<= 64 KiB`) are pooled
    /// on [`Host`] and recycled after GPU fence completion.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let pooled = size <= READBACK_POOL_BYTES;
        if pooled
            && let Some(buffer) = self.readback_pool.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            return Some(buffer);
        }
        let alloc = if pooled { READBACK_POOL_BYTES } else { size.max(1) };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: alloc,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    /// Returns a completed 64 KiB read-back buffer to [`Host::readback_pool`].
    fn recycle_read_back_buffer(&self, buffer: ID3D12Resource) {
        // SAFETY: live read-back buffer whose submission has already completed.
        let width = unsafe { buffer.GetDesc() }.Width;
        if width != READBACK_POOL_BYTES {
            return;
        }
        let mut pool = self.readback_pool.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < READBACK_POOL_MAX {
            pool.push(buffer);
        }
    }

    /// Shared persistent 16 MiB zeroed upload buffer for texture zeroing
    /// (`texture::zeros` / `texture::card_writes`). If `bytes > 16 MiB`,
    /// allocates a fresh zeroed upload buffer of size `bytes`.
    pub(crate) fn zero_upload(&self, bytes: u64) -> Option<ID3D12Resource> {
        if bytes <= ZERO_UPLOAD_BYTES {
            return self
                .zero_upload
                .get_or_init(|| {
                    let (buffer, data) = self.upload_buffer(ZERO_UPLOAD_BYTES)?;
                    name(&buffer, || "shared zero upload 16 MiB".into());
                    // SAFETY: mapped upload buffer of `ZERO_UPLOAD_BYTES` bytes;
                    // written once here and read-only on GPU for the lifetime of `Host`.
                    unsafe {
                        std::ptr::write_bytes(data, 0, ZERO_UPLOAD_BYTES as usize);
                        buffer.Unmap(0, None);
                    }
                    Some(buffer)
                })
                .clone();
        }
        let (buffer, data) = self.upload_buffer(bytes)?;
        name(&buffer, || format!("zero upload {bytes:#x}"));
        // SAFETY: mapped upload buffer of `bytes` bytes; read-only on GPU after zeroing.
        unsafe {
            std::ptr::write_bytes(data, 0, bytes as usize);
            buffer.Unmap(0, None);
        }
        Some(buffer)
    }

    /// A buffer in the upload heap, mapped for writing.
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.make_upload_buffer(size, true)
    }

    /// Private transient upload-heap buffer that is never published into a live
    /// bindless descriptor heap (`HostList::upload`, `HostList::scratch`),
    /// avoiding extra `CreateNotResident` + `MakeResident` kernel round-trips.
    fn upload_buffer_private(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.make_upload_buffer(size, false)
    }

    fn make_upload_buffer(&self, size: u64, with_residency: bool) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let flags = if with_residency { not_resident() } else { D3D12_HEAP_FLAG_NONE };
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if with_residency {
                        resident(&self.device, b)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "an upload buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 3;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
    composer: Option<crate::compose::Composer>,
    /// The numbers panel (F3), in every build.
    panel: panel::Panel,
    /// What the card does for frame generation, for the first seconds.
    notice: panel::Notice,
    /// The F1 settings menu.
    menu: menu::Menu,
    /// The swap chain lets a frame be shown at once ([`tearing`]): its flags, kept for
    /// ResizeBuffers, which may not change them.
    tearing: bool,
    /// Whether the swap chain was created with
    /// `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` (non-FG swap chains
    /// only): kept for `ResizeBuffers`, which must preserve it verbatim.
    waitable: bool,
    /// Presents ask for that; disabled for the rest of the run only after
    /// repeated consecutive tearing present refusals (single transient errors
    /// fall back for that frame alone).
    presents_tearing: bool,
    /// Consecutive `Present(..., DXGI_PRESENT_ALLOW_TEARING)` failures.
    tearing_failures: u8,
    /// A refused present was logged.
    present_refused: bool,
}

/// Whether the swap chain lets a frame be shown as soon as it is presented, not at the screen's
/// next refresh (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`; `VICTORY_TEARING=0`: not). Without it a
/// window in front, which Windows then shows without its compositor ("independent flip"), had
/// each frame wait for a refresh with two buffers: frame times rounded up to whole refreshes,
/// about 2 fps fewer than the same window behind another (2026-11-28). On a G-SYNC or FreeSync
/// screen nothing tears; on others a frame may.
fn tearing(factory: &IDXGIFactory2) -> bool {
    if std::env::var("VICTORY_TEARING").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else { return false };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized answer for this feature.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            (&raw mut allowed).cast(),
            size_of_val(&allowed) as u32,
        )
    };
    asked.is_ok() && allowed.as_bool()
}

/// The swap chain's flags for [`tearing`] and non-FG waitable frame latency.
fn chain_flags(tearing: bool, waitable: bool) -> DXGI_SWAP_CHAIN_FLAG {
    let mut bits = 0i32;
    if tearing {
        bits |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
    }
    if waitable {
        bits |= DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
    }
    DXGI_SWAP_CHAIN_FLAG(bits)
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// The frame rate the meter last counted, in tenths of a frame a second (0: none yet): for the
/// line at the top of the picture (`menu.rs`).
pub(crate) static METER_FPS_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Logs how even the frames since the last line were: the median, the 95th
/// and 99th percentile and the longest interval between presents, and how
/// many took over 50 and over 100 ms (a frame rate of 30 with every frame
/// at 33 ms plays smoothly; one with frames of 20 and 80 ms stutters).
fn frame_times_line(intervals: &mut Vec<f32>) {
    if intervals.is_empty() {
        return;
    }
    intervals.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| intervals[((intervals.len() - 1) as f32 * q).round() as usize];
    let over = |ms: f32| intervals.iter().filter(|&&t| t > ms).count();
    tracing::info!(
        target: "victory_gpu::frame_times",
        "frame times: {} frames, median {:.1} ms, p95 {:.1}, p99 {:.1}, longest {:.1}; {} over 50 ms, {} over 100 ms",
        intervals.len(),
        at(0.5),
        at(0.95),
        at(0.99),
        intervals[intervals.len() - 1],
        over(50.0),
        over(100.0)
    );
    intervals.clear();
}

struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The last present counted, and the intervals between presents since
    /// the last frame-rate line, in ms: what the average hides (stutter).
    last: std::time::Instant,
    intervals: Vec<f32>,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            last: now,
            intervals: Vec::with_capacity(512),
            caption: None,
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame. Keeps the presenting thread fast by
    /// offloading 1s/5s stats formatting and logging onto a background thread.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let now = std::time::Instant::now();
        self.intervals.push((now - self.last).as_secs_f32() * 1000.0);
        self.last = now;
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        METER_FPS_TENTHS.store((fps * 10.0).round() as u32, Ordering::Relaxed);
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        let intervals = std::mem::replace(&mut self.intervals, Vec::with_capacity(512));
        let log_5s = self.logged.elapsed() >= std::time::Duration::from_secs(5);
        if log_5s {
            self.logged = std::time::Instant::now();
        }
        #[cfg(feature = "diagnostics")]
        let copy_stats_frames = if log_5s {
            std::mem::take(&mut self.copy_stats_frames)
        } else {
            0
        };
        struct MeterReport {
            intervals: Vec<f32>,
            frames: f64,
            fps: f64,
            ms: f64,
            draws: f64,
            log_5s: bool,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: u64,
        }
        static REPORT_QUEUE: (Mutex<Option<MeterReport>>, std::sync::Condvar) =
            (Mutex::new(None), std::sync::Condvar::new());
        static METER_THREAD: std::sync::Once = std::sync::Once::new();
        METER_THREAD.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-meter".into())
                .spawn(|| {
                    crate::cores::keep_on_slow_cores("victory-meter");
                    loop {
                        let report = {
                            let mut slot = REPORT_QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                            while slot.is_none() {
                                slot = REPORT_QUEUE.1.wait(slot).unwrap_or_else(|e| e.into_inner());
                            }
                            slot.take().unwrap()
                        };
                        let MeterReport {
                            mut intervals,
                            frames,
                            fps,
                            ms,
                            draws,
                            log_5s,
                            #[cfg(feature = "diagnostics")]
                            copy_stats_frames,
                        } = report;
                        frame_times_line(&mut intervals);
                        // Of a frame, ms preparing submissions and ms waiting for the GPU.
                        let [cpu, gpu] = [0, 1].map(|i| {
                            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
                        });
                        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
                            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
                            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
                        });
                        let [back_ms, back_mb] = [0, 1].map(|i| {
                            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
                        });
                        let dropped = crate::draw::take_dropped() as f64 / frames;
                        let indirect = crate::list::take_indirect() as f64 / frames;
                        let left_out = crate::pipeline::take_left_out() as f64 / frames;
                        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
                        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
                        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
                        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
                        tracing::info!(
                            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
                        );
                        crate::indirect::merge::line(frames);
                        crate::shadow::exact_line(frames);
                        crate::descriptor::sync_line(frames);
                        late_line(frames);
                        crate::queue::behind_line(frames);
                        crate::streamline::line(frames);
                        card_clock_line(frames, ms);
                        two_queues::line(frames);
                        #[cfg(feature = "diagnostics")]
                        spans::line(frames);
                        crate::shadow::back_line(frames);
                        submit_split_line(frames);
                        fresh_open_line(frames);
                        coalesce_cuts_line(frames);
                        crate::heap_marks::line(frames);
                        #[cfg(feature = "diagnostics")]
                        split_line(frames);
                        {
                            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                            let [shared_heap, priv_heap] = [0, 1].map(|i| CARD_BATCH_HEAP_DISPATCHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                            let wc_left = crate::shadow::WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
                            let [cmp_pieces, cmp_mb, hash_mb, sync_barriers, check_barriers, result_copies] =
                                [0, 1, 2, 3, 4, 5].map(|i| CARD_WORK_COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
                            let (cmp_mb, hash_mb) = (cmp_mb / 1e6, hash_mb / 1e6);
                            if passes + compares + wc_left > 0.0 {
                                tracing::info!(
                                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces \
                                     ({hash_mb:.1} MB read) after ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), \
                                     {compares:.0} compare passes over {cmp_pieces:.0} pieces ({cmp_mb:.1} MB read) \
                                     (shared_heap={shared_heap:.0}/f, private_heap={priv_heap:.0}/f, VICTORY_CARD_BATCH_SHARED_HEAP={}); \
                                     barriers of ours: {sync_barriers:.1} in the lists ahead of submissions (the sends' own not counted), \
                                     {check_barriers:.1} before compares (each drains the submission), {result_copies:.1} behind them with \
                                     a copy of the results (VICTORY_CARD_RESULTS_MAPPED={}: 0 when on); {} loads at once per hash thread \
                                     (VICTORY_CARD_HASH_LOADS); {wc_left:.1} MB declared written in write-combined memory left on the card \
                                     (VICTORY_WC_NO_BACK)",
                                    if rehash_runs() { "on" } else { "off" },
                                    if card_batch_shared_heap_on() { "1" } else { "0" },
                                    if card_results_mapped() { "1" } else { "0" },
                                    card_hash_loads()
                                );
                            }
                        }
                        {
                            let [own, asking, still, all] =
                                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
                            if all >= 1.0 {
                                tracing::info!(
                                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                                );
                            }
                            let [through, left, filled, short] =
                                [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                            if through + left + filled > 0.0 {
                                tracing::info!(
                                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                                     with less than was mapped (looked at again)"
                                );
                            }
                            let [read, waited] =
                                [0, 1].map(|i| crate::texture::EXACT_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                            if read + waited > 0.0 {
                                tracing::info!(
                                    "exact texture refreshes (uploads before a bake) that found title memory being remapped, per frame: \
                                     {read:.1} read whole through the kernel without waiting, {waited:.1} waited (a page was not there) \
                                     (VICTORY_EXACT_NO_WAIT=0: all wait)"
                                );
                            }
                        }
                        {
                            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                            if copies > 0.0 {
                                tracing::info!(
                                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                                    if join_copies() { "on" } else { "off" }
                                );
                            }
                        }
                        // Passes over the heap's buffer views for shaders that pick them by index.
                        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
                        let picked_ms =
                            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
                        // Copies between depth textures and their colour twins, each way.
                        let [twin_to_depth, twin_to_colour] =
                            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
                        // Depth planes drawn from their twins.
                        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
                        // Copies in the card's memory (`crate::shadow::cards`).
                        let card = crate::shadow::card_stats();
                        #[cfg(feature = "diagnostics")]
                        let slow = crate::watch::slow_asks();
                        // Over the same frames as the counts above.
                        #[cfg(feature = "diagnostics")]
                        let drops = crate::pipeline::take_drops();
                        if log_5s {
                            tracing::info!(
                                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
                            );
                            crate::tiles::status();
                            {
                                let [queued, due, away, partly, oldest, again] =
                                    [0, 1, 2, 3, 4, 5].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                                let [same, parts, tails] =
                                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                                tracing::info!(
                                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest not uploaded yet written \
                                     {oldest} frames ago), {away} waiting for their memory, {partly} uploaded in part, {again} uploaded whole and \
                                     waiting to be looked at again; since the start: {} slots found uploaded already by \
                                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                                     {} made slots found unmapped and made null",
                                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                                );
                                let [now, now_read, later, later_read, nulled, remade] = [0, 1, 2, 3, 4, 5]
                                    .map(|i| crate::descriptor::host::STALE_NULLS[i].load(Ordering::Relaxed));
                                tracing::info!(
                                    "stale slots since the start (VICTORY_STALE_AFTER): made null at once {now} ({now_read} of them read through a                                      table in that frame or the two before); left until the card finished {later} ({later_read} read so lately),                                      made null then {nulled}, remade meanwhile {remade}"
                                );
                                // What the queue's room test (`crate::resource::room`) weighs.
                                if let Some([budget, used, blocks, buffers, targets, line]) =
                                    crate::resource::room_terms(host().and_then(|h| h.video_memory()))
                                {
                                    let weighed = used.saturating_sub(blocks) + buffers + targets;
                                    tracing::info!(
                                        "the texture queue's room: {used} MB in use - {blocks} MB free in texture blocks + {buffers} MB kept for \
                                         card copies of title buffers + {targets} MB kept for render targets = {weighed} MB against a line of \
                                         {line} MB ({:.1} % of a budget of {budget} MB): {}",
                                        line as f64 * 100.0 / budget.max(1) as f64,
                                        if weighed < line { "room" } else { "no room, new textures wait" }
                                    );
                                }
                                let [looks, mapped, same, staged, all, made, views] =
                                    [0, 1, 2, 3, 4, 5, 6].map(|i| crate::draw::HEAP_TEXTURE_NANOS[i].swap(0, Ordering::Relaxed) / 1_000_000);
                                let rest = all.saturating_sub(looks + mapped + same + staged + made + views);
                                let parts = crate::draw::HEAP_TEXTURE_REST.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                                let waits = crate::descriptor::LOCK_WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                                let passes = crate::draw::HEAP_TEXTURE_PASSES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                                let slots = crate::draw::HEAP_TEXTURE_SLOTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                                if all > 0 {
                                    tracing::info!(
                                        "the pass over textures picked by index, in the last 5 seconds: {all} ms in all, of them {looks} ms looking \
                                         again at slots uploaded whole, {mapped} ms asking what of a texture's memory is mapped, {same} ms asking \
                                         whether a host copy holds what memory holds, {made} ms making host copies (creation and residency), \
                                         {views} ms making the slots' views, {staged} ms staging uploads, {} ms the rest; uploaded since the start: \
                                         {} textures, {} MB",
                                        all.saturating_sub(looks + mapped + same + staged + made + views),
                                        crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                                        crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20
                                    );
                                }
                                let served = crate::descriptor::host::SERVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                                if served[0] + served[3] > 0 {
                                    tracing::info!(
                                        "textures picked by index served for the first time in the last 5 seconds: {} at their first look, \
                                         {:.1} frames after they were due ({} at most: the pass's own lateness), {} after their memory was \
                                         found not there, {:.1} frames after their write ({} at most)",
                                        served[0],
                                        served[1] as f64 / served[0].max(1) as f64,
                                        served[2],
                                        served[3],
                                        served[4] as f64 / served[3].max(1) as f64,
                                        served[5]
                                    );
                                }
                                if all > 0 || parts[7] > 0 {
                                    let [queue, records, prints, ahead, shown, whole, checks, before] = parts;
                                    let [n_frame, n_early, n_bake, t_frame, t_early, t_bake, at_time, at_bytes] = passes;
                                    tracing::info!(
                                        "the pass over textures picked by index, its rest in the last 5 seconds: {queue} ms telling the queue \
                                         what came of each slot, {records} ms reading the slots' records, {prints} ms fingerprints after uploads \
                                         and looks that found the host copy the same, {ahead} ms handing first uploads to the copy queue ahead, \
                                         {shown} ms slots shown after their upload, flipped or made at once, {whole} ms asking whether a staged \
                                         texture's memory is all there, {checks} ms other checks, {} ms not told apart; waited for locks: the \
                                         queue's {} ms by the pass ({} ms by other threads), the views' {} ms by the pass ({} ms by other threads); \
                                         {before} ms before the passes' loops (not in the line above); passes: {n_frame} the frame's ({} ms), \
                                         {n_early} early ({} ms), {n_bake} before bakes ({} ms), {at_time} stopped at their time, {at_bytes} at their \
                                         bytes; slots taken {}: {} looked at again and unchanged, {} memory not there, {} no more of it there, \
                                         {} nothing to bring up to date, {} held back for room, {} the same as their host copy, {} uploaded \
                                         ahead, {} uploaded in the pass's list, {} read through tables",
                                        rest.saturating_sub(queue + records + prints + ahead + shown + whole + checks),
                                        waits[0],
                                        waits[1],
                                        waits[2],
                                        waits[3],
                                        t_frame / 1_000_000,
                                        t_early / 1_000_000,
                                        t_bake / 1_000_000,
                                        slots[0],
                                        slots[1],
                                        slots[2],
                                        slots[3],
                                        slots[4],
                                        slots[5],
                                        slots[6],
                                        slots[7],
                                        slots[8],
                                        slots[9],
                                    );
                                }
                                let shown = crate::draw::HEAP_TEXTURE_SHOWN.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                                let nothing = crate::draw::HEAP_TEXTURE_NOTHING.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                                let ahead_of = crate::draw::HEAP_TEXTURE_BEFORE.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                                if all > 0 || parts[7] > 0 {
                                    let [made_ns, after_ns, flipped_ns, made, after, flipped] = shown;
                                    let [due_by_memory, remade, due_list] = ahead_of;
                                    tracing::info!(
                                        "the pass over textures picked by index, its parts in the last 5 seconds: slots shown: {} ms made at \
                                         once ({made}), {} ms shown after their upload ({after}), {} ms flipped ({flipped}); nothing to bring \
                                         up to date: {} views of textures the host writes, {} without a texture, {} the host's own texture, {} of \
                                         them made at once; before the loops: {due_by_memory} ms making slots due, {remade} ms views made again \
                                         and slots flipped, {due_list} ms taking the slots due, {} ms the rest",
                                        made_ns / 1_000_000,
                                        after_ns / 1_000_000,
                                        flipped_ns / 1_000_000,
                                        nothing[0],
                                        nothing[1],
                                        nothing[2],
                                        nothing[3],
                                        parts[7].saturating_sub(due_by_memory + remade + due_list),
                                    );
                                }
                                if crate::descriptor::host::show_new_later() {
                                    tracing::info!(
                                        "slots of textures made while lists sent before them ran, shown once those had run \
                                         (VICTORY_SHOW_NEW_LATER=1), since the start: {}",
                                        crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
                                    );
                                }
                                // The queue's lock by place (`crate::descriptor::queue_site`).
                                let lock = crate::descriptor::QUEUE_LOCK.each_ref().map(|row| row.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
                                let [taken, waited, held, skipped] = lock;
                                if taken.iter().sum::<u64>() + skipped.iter().sum::<u64>() > 0 {
                                    let ms = |ns: u64| ns / 1_000_000;
                                    tracing::info!(
                                        "the texture queue's lock in the last 5 seconds: taken {} times ({} by the pass asking of or telling of a \
                                         slot, {} taking the slots due, {} making slots due, {} noting a slot's record, {} by table reads, {} for \
                                         stale views, {} else); waited for {} ms ({}, {}, {}, {}, {}, {}, {} ms by the same places); held {} ms \
                                         taking the slots due, {} ms making slots due, {} ms for stale views; not taken {} times, as nothing would \
                                         have changed ({} noting a slot's record, {} by table reads, {} for stale views); since the start, {} slots \
                                         taken out by a table read after the first of their frame (VICTORY_TABLED_REREAD=1), {} records of textures \
                                         the host writes left out of the queue (VICTORY_QUEUE_HOST_TEXTURES=0)",
                                        taken.iter().sum::<u64>(),
                                        taken[0],
                                        taken[1],
                                        taken[2],
                                        taken[3],
                                        taken[4],
                                        taken[5],
                                        taken[6],
                                        ms(waited.iter().sum::<u64>()),
                                        ms(waited[0]),
                                        ms(waited[1]),
                                        ms(waited[2]),
                                        ms(waited[3]),
                                        ms(waited[4]),
                                        ms(waited[5]),
                                        ms(waited[6]),
                                        ms(held[1]),
                                        ms(held[2]),
                                        ms(held[5]),
                                        skipped.iter().sum::<u64>(),
                                        skipped[3],
                                        skipped[4],
                                        skipped[5],
                                        crate::descriptor::host::TABLED_WRITES[2].load(Ordering::Relaxed),
                                        crate::descriptor::host::HOST_TEXTURES_LEFT_OUT.load(Ordering::Relaxed),
                                    );
                                }
                            }
                            if crate::resource::held_only() {
                                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                                tracing::info!(
                                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                                    bytes >> 20,
                                    whole >> 20,
                                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                                    crate::pool::texture_room() >> 20,
                                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                                        / 1e3
                                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                                );
                                if crate::resource::held_blur() {
                                    let [tails, tail_bytes, kept] = [0, 1, 2].map(|i| crate::resource::TAILS[i].load(Ordering::Relaxed));
                                    tracing::info!(
                                        "slots held back for room shown blurred (VICTORY_HELD_BLUR=0: shown nothing), since the start: {} slot                                          takings; {tails} host copies of textures' smallest levels made for them ({} MB on the card); {kept}                                          askings for more levels of those turned down while the card had no room",
                                        crate::draw::HEAP_TEXTURES_BLURRED.load(Ordering::Relaxed),
                                        tail_bytes >> 20
                                    );
                                }
                            }
                            {
                                let mode = crate::watch::page_writes();
                                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                                let [kept, dropped, slots, uploaded] =
                                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                                tracing::info!(
                                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                                    bytes >> 20,
                                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                                );
                            }
                            #[cfg(feature = "diagnostics")]
                            tracing::info!(
                                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                                slow[0] as f64 / frames,
                                slow[1] as f64 / 1e3 / frames,
                                slow[2] as f64 / 1e3
                            );
                            if crate::shadow::cards() {
                                let per_frame = |i: usize| card[i] as f64 / frames;
                                tracing::info!(
                                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                                    card[7],
                                    card[8] >> 20,
                                    card[9] >> 20,
                                    per_frame(0) / 1e6,
                                    per_frame(1),
                                    per_frame(2),
                                    per_frame(3),
                                    per_frame(4) / 1e6,
                                    per_frame(5),
                                    per_frame(6) / 1e3
                                );
                            }
                            let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
                            tracing::info!(
                                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                                 {indirect:.0} indirect ({left_out:.0} of all these left out on purpose: \
                                 ray-tracing passes without the structure builder); heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                                 raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}",
                                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                                refused = format!(
                                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass; dynamic tables not made since the start: {} ({} slots), made only after waiting for the card: {}",
                                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                                    crate::resource::PLANES[2].load(Ordering::Relaxed),
                                    crate::descriptor::host::TABLES_NOT_MADE[0].load(Ordering::Relaxed),
                                    crate::descriptor::host::TABLES_NOT_MADE[1].load(Ordering::Relaxed),
                                    crate::descriptor::host::TABLES_NOT_MADE[2].load(Ordering::Relaxed)
                                ),
                                making = crate::pipeline::making(),
                                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
                            );
                            if let Some(t) = crate::draw::take_table_stats() {
                                let f = |i: usize| t[i] as f64 / frames;
                                tracing::info!(
                                    "tables made afresh per frame (VICTORY_TABLE_STATS): {:.0} tables, {:.0} slots; {:.0} of them hold {:.0} constant buffers, whose spans take {:.0} slots ({:.0} from each table's start to its last)",
                                    f(0),
                                    f(1),
                                    f(3),
                                    f(2),
                                    f(4),
                                    f(5)
                                );
                                tracing::info!(
                                    "draws' tables with constant buffers per frame (VICTORY_TABLE_STATS): apart {:.0} (slots made apart {:.0}); whole: no word {:.0}, computed {:.0}, indexed {:.0}, long span {:.0}, past the title's slots the host has {:.0}, apart off {:.0}",
                                    f(6),
                                    f(7),
                                    f(8),
                                    f(9),
                                    f(10),
                                    f(11),
                                    f(12),
                                    f(13)
                                );
                            }
                            #[cfg(feature = "diagnostics")]
                            {
                                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                                tracing::info!(
                                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                                    put[0],
                                    put[1],
                                    put[2] / 1e6,
                                    put[3]
                                );
                                traffic::line(copy_stats_frames as f64);
                                crate::copystat::log(copy_stats_frames as f64);
                                for (why, n) in drops.iter().take(40) {
                                    tracing::info!(
                                        "dropped {:.1}/frame without a host pipeline: {why}",
                                        *n as f64 / frames
                                    );
                                }
                            }
                        }
                    }
                });
        });
        {
            let mut slot = REPORT_QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(MeterReport {
                intervals,
                frames,
                fps,
                ms,
                draws,
                log_5s,
                #[cfg(feature = "diagnostics")]
                copy_stats_frames,
            });
            REPORT_QUEUE.1.notify_one();
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        // With frame generation showing more frames than are rendered, both rates.
        let text = match crate::streamline::shown_per_frame() {
            1 => format!(" | {} {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame", crate::brand::LAYER_NAME),
            per => format!(" | {} {fps:.0} fps (frame gen {:.0} fps) {ms:.1} ms/frame {draws:.0} draws/frame", crate::brand::LAYER_NAME, fps * f64::from(per)),
        };
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    crate::cores::keep_on_slow_cores("victory-caption");
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their states.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let planes = overlay.and_then(|(over, over_state)| {
            // SAFETY: a live overlay resource.
            let over_desc = unsafe { over.GetDesc() };
            Some((
                over,
                D3D12_RESOURCE_STATES(over_state as i32),
                crate::compose::view(&desc)?,
                crate::compose::view(&over_desc)?,
            ))
        });
        let format = if planes.is_some() {
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            let Some(format) = swap_format(desc.Format) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            format
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    drop(presenter);
                    return self.present_planes(texture, state_u32, None, frame);
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, chain_flags(p.tearing, p.waitable))
            };
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                    }
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    drop(presenter);
                    return self.present_planes(texture, state_u32, None, frame);
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.keep(texture);
            let list = &copy.list;
            let composed = if let Some((over, over_state, base_fmt, over_fmt)) = planes {
                copy.keep(over);
                if let Some(composer) = p.composer.as_mut() {
                    #[cfg(feature = "diagnostics")]
                    let capture_wanted = crate::capture::wanted(frame);
                    #[cfg(not(feature = "diagnostics"))]
                    let capture_wanted = false;
                    let overlay_active = capture_wanted || p.panel.will_draw() || p.notice.will_draw() || p.menu.will_draw();
                    let mut pre_buf: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; 3] =
                        [const { std::mem::MaybeUninit::uninit() }; 3];
                    let mut pre_n = 0usize;
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre_buf[pre_n].write(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                        pre_n += 1;
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre_buf[pre_n].write(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                        pre_n += 1;
                    }
                    pre_buf[pre_n].write(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    pre_n += 1;
                    {
                        let pre = std::slice::from_raw_parts(pre_buf.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), pre_n);
                        list.ResourceBarrier(pre);
                        for slot in &mut pre_buf[..pre_n] {
                            slot.assume_init_drop();
                        }
                    }
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        [(texture, base_fmt), (over, over_fmt)],
                        &back,
                        (width, height),
                    ) {
                        copy.close();
                        drop(back);
                        drop(presenter);
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        return self.present_planes(texture, state_u32, None, frame);
                    }
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            base_format = base_fmt.0,
                            overlay_format = over_fmt.0,
                            "display output: compositing two planes (overlay active)"
                        );
                    }
                    let mut post_buf: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; 3] =
                        [const { std::mem::MaybeUninit::uninit() }; 3];
                    let mut post_n = 0usize;
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post_buf[post_n].write(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                        post_n += 1;
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post_buf[post_n].write(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                        post_n += 1;
                    }
                    let back_after = if overlay_active {
                        D3D12_RESOURCE_STATE_COPY_DEST
                    } else {
                        D3D12_RESOURCE_STATE_PRESENT
                    };
                    post_buf[post_n].write(transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, back_after));
                    post_n += 1;
                    {
                        let post = std::slice::from_raw_parts(post_buf.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), post_n);
                        list.ResourceBarrier(post);
                        for slot in &mut post_buf[..post_n] {
                            slot.assume_init_drop();
                        }
                    }
                    (true, overlay_active)
                } else {
                    (false, true)
                }
            } else {
                (false, true)
            };
            let (composed, back_needs_present_transition) = composed;
            if !composed {
                let mut pre_buf: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; 2] =
                    [const { std::mem::MaybeUninit::uninit() }; 2];
                let mut pre_n = 0usize;
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre_buf[pre_n].write(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                    pre_n += 1;
                }
                pre_buf[pre_n].write(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST));
                pre_n += 1;
                let pre = std::slice::from_raw_parts(pre_buf.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), pre_n);
                list.ResourceBarrier(pre);
                for slot in &mut pre_buf[..pre_n] {
                    slot.assume_init_drop();
                }
                list.CopyResource(&back, texture);
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if composed {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || composed {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                None
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            if back_needs_present_transition {
                p.panel.draw(self, copy, &back, (width, height), format);
                p.notice.draw(self, copy, &back, (width, height), format);
                p.menu.draw(self, copy, &back, (width, height), format);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            if composed {
                if back_needs_present_transition {
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_PRESENT,
                    )]);
                }
            } else {
                // Keep the reverse `COPY_SOURCE -> state` barrier on `texture`:
                // `present_planes` receives `(&ID3D12Resource, u32)` rather than
                // `&HostTexture`, so callers (`queue.rs`, `queue/behind.rs`,
                // `fsr::before_present`, `streamline::present_begins`) rely on
                // `texture` returning to `state` to avoid desyncing `HostTexture::state`.
                let mut post_buf: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; 2] =
                    [const { std::mem::MaybeUninit::uninit() }; 2];
                let mut post_n = 0usize;
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post_buf[post_n].write(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                    post_n += 1;
                }
                post_buf[post_n].write(transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
                post_n += 1;
                let post = std::slice::from_raw_parts(post_buf.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(), post_n);
                list.ResourceBarrier(post);
                for slot in &mut post_buf[..post_n] {
                    slot.assume_init_drop();
                }
            }
            copy.mark_gpu_cmd();
            // FSR 3 frame generation: this frame's prepare dispatch, last in
            // the list before the Present (its own descriptor heaps).
            crate::streamline::fsr::before_present(
                &self.device,
                &p.swap_chain,
                list,
                [width, height],
                format,
                (texture, state_u32),
                composed && overlay.is_some(),
            );
            copy.close();
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            let mut showing = crate::timeline::span("the host's Present");
            // Frame generation: the frame's markers, constants and tags.
            let presenting = crate::streamline::present_begins(
                frame,
                crate::streamline::Planes {
                    base: (texture, state_u32),
                    overlay: overlay.filter(|_| composed),
                    size: [width, height],
                },
            );
            let called = crate::streamline::present_called(&presenting);
            const TEARING_FAIL_LIMIT: u8 = 8;
            let shown = p.swap_chain.Present(0, if p.presents_tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) });
            if shown.is_ok() {
                p.tearing_failures = 0;
            } else if p.presents_tearing {
                p.tearing_failures = p.tearing_failures.saturating_add(1);
                if p.tearing_failures >= TEARING_FAIL_LIMIT {
                    // Repeated consecutive tearing presents failed (e.g. a white window on an RTX 5070
                    // at 1440p where ALLOW_TEARING was permanently refused): fall back for the rest of the run.
                    tracing::warn!(
                        code = %shown,
                        frame,
                        failures = p.tearing_failures,
                        "presents shown at once were refused {} times in a row; presenting at the next refresh for the rest of the run",
                        p.tearing_failures
                    );
                    p.presents_tearing = false;
                } else if p.tearing_failures == 1 {
                    tracing::warn!(
                        code = %shown,
                        frame,
                        "a present shown at once was refused (transient); falling back for this frame"
                    );
                }
                let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
            } else if !p.present_refused {
                p.present_refused = true;
                tracing::warn!(code = %shown, frame, "a present was refused (logged once)");
            }
            crate::streamline::present_returned(called);
            crate::streamline::present_ends(presenting);
            // Bump the monotonic present counter (never 0) for per-frame
            // caches such as `ambient::set` hash skip checks.
            let next = PRESENT_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if next == 0 {
                PRESENT_SEQ.fetch_add(1, Ordering::Relaxed);
            }
            showing.next("the frame meter");
            p.panel.frame(p.meter.line_due());
            p.menu.frame();
            p.meter.frame(p.hwnd);
            showing.end();
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Lets the swap chain and what presents with it go, once everything
    /// sent has run (`victory upscaler-check`: before Streamline is shut
    /// down; nothing presents afterwards).
    pub(crate) fn drop_presenter(&self) {
        settle_now(WHY_SYNC);
        *self.presenter.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let tearing = tearing(&factory);
            tracing::info!(tearing, "swap chain: frames shown as soon as presented (VICTORY_TEARING=0: at the next refresh)");
            // Never enable `FRAME_LATENCY_WAITABLE_OBJECT` on FG-proxied swap
            // chains (Streamline FG or FSR 3 FG); enable it strictly on native
            // non-FG swap chains so `SetMaximumFrameLatency(2)` caps queue depth.
            let desc_fg = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: chain_flags(tearing, false).0 as u32,
                ..Default::default()
            };
            let desc_direct = DXGI_SWAP_CHAIN_DESC1 {
                Flags: chain_flags(tearing, true).0 as u32,
                ..desc_fg
            };
            // FSR 3 frame generation (where DLSS Frame Generation does not
            // run): FidelityFX's frame interpolation swap chain.
            let fsr = crate::streamline::fsr::swap_chain(&factory, &self.queue, hwnd, &desc_fg);
            // With frame generation, through Streamline's factory proxy and
            // on its queue proxy: the swap chain is its proxy.
            let proxied = if fsr.is_some() { None } else { crate::streamline::swap_chain_factory(&factory) }.map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc_fg, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            let (swap_chain, waitable) = if let Some(swap_chain) = fsr {
                (swap_chain, false)
            } else {
                match proxied {
                    Some(Ok(swap_chain)) => {
                        crate::streamline::swap_chain_made(true, None);
                        // Frame generation must be off across a change between
                        // windowed and full screen (Streamline's guide, 12.0):
                        // the system's own Alt+Enter is not taken for this window.
                        if let Ok(parent) = swap_chain.GetParent::<IDXGIFactory1>() {
                            let _ = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
                        }
                        (swap_chain, false)
                    }
                    Some(Err(e)) => {
                        crate::streamline::swap_chain_made(false, Some(&e));
                        let swap_chain = factory
                            .CreateSwapChainForHwnd(&self.queue, hwnd, &desc_direct, None, None)?
                            .cast::<IDXGISwapChain3>()?;
                        let _ = swap_chain.SetMaximumFrameLatency(2);
                        let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
                        (swap_chain, true)
                    }
                    // (`VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame
                    // generation: Streamline's proxy of it, for its present hook.)
                    None => {
                        let swap_chain = factory
                            .CreateSwapChainForHwnd(&self.queue, hwnd, &desc_direct, None, None)?
                            .cast::<IDXGISwapChain3>()?;
                        let _ = swap_chain.SetMaximumFrameLatency(2);
                        let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
                        (crate::streamline::present_hooked(swap_chain), true)
                    }
                }
            };
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, waitable, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                composer: None,
                panel: panel::Panel::new(),
                notice: panel::Notice::new(),
                menu: menu::Menu::new(),
                tearing,
                waitable,
                presents_tearing: tearing,
                tearing_failures: 0,
                present_refused: false,
            })
        }
    }
}

/// The property our hook of the title's window procedure puts on the
/// windows the title makes (`TITLE_PROC` in `victory_hle::modules::lifecycle`).
const TITLE_HOOK: PCWSTR = w!("victory.wndproc");

/// A visible top-level window of this process, as [`title_window`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    hwnd: usize,
    /// Carries [`TITLE_HOOK`]: a window the title made.
    hooked: bool,
    /// Its client area is not empty.
    sized: bool,
}

/// Which of `candidates` (in z-order, topmost first) is the title's: the
/// one our hook marked, else the first with a client area. Pure, for testing.
fn pick_title_window(candidates: &[Candidate]) -> Option<usize> {
    candidates
        .iter()
        .find(|c| c.hooked)
        .or_else(|| candidates.iter().find(|c| c.sized))
        .map(|c| c.hwnd)
}

/// A visible top-level window of this process: the one the title made, if
/// it made one. Not simply the first visible one: started under a
/// pseudoconsole (from Windows Terminal, or by a process that has one), this
/// process also owns a visible `PseudoConsoleWindow` of 0x0 pixels. When
/// that one was above the title's window in z-order, the swap chain was made
/// for it, and the title's window stayed white with no frame ever shown.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                let mut area = RECT::default();
                let sized = GetClientRect(hwnd, &mut area).is_ok() && area.right > area.left && area.bottom > area.top;
                let hooked = !GetPropW(hwnd, TITLE_HOOK).0.is_null();
                (*(found.0 as *mut Vec<Candidate>)).push(Candidate { hwnd: hwnd.0 as usize, hooked, sized });
            }
        }
        true.into()
    }
    let mut found: Vec<Candidate> = Vec::new();
    // SAFETY: the callback only adds to `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let picked = pick_title_window(&found);
    if !found.iter().any(|c| c.hooked) {
        tracing::info!(
            windows = found.len(),
            "no window of the title's among ours: presenting to the first with a client area, if any"
        );
    }
    picked.map(|hwnd| HWND(hwnd as *mut _))
}

#[cfg(test)]
mod title_window_tests {
    use super::{Candidate, pick_title_window};

    fn window(hwnd: usize, hooked: bool, sized: bool) -> Candidate {
        Candidate { hwnd, hooked, sized }
    }

    /// A pseudoconsole's 0x0 window above the title's in z-order.
    #[test]
    fn the_titles_window_wins_over_a_pseudo_console_above_it() {
        let found = [window(1, false, false), window(2, true, true)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn the_titles_window_counts_even_while_its_client_area_is_empty() {
        let found = [window(1, false, true), window(2, true, false)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn without_one_of_the_titles_the_first_with_a_client_area() {
        let found = [window(1, false, false), window(2, false, true), window(3, false, true)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn a_pseudo_console_alone_is_no_window_to_present_to() {
        assert_eq!(pick_title_window(&[window(1, false, false)]), None);
        assert_eq!(pick_title_window(&[]), None);
    }
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        // (`VICTORY_VRAM_BUDGET_MB`: no more than that is taken as the budget)
        let budget = vram_budget_cap().map_or(own.Budget, |cap| own.Budget.min(cap));
        Some([budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::shared()
        {
            return Some(made);
        }
        self.shared_buffer_now(size)
    }

    /// [`Host::shared_buffer`], made now (with `mapped()` synchronization for
    /// buffers that may be published into live bindless descriptor heaps).
    pub(crate) fn shared_buffer_now(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.make_shared_buffer(size, true)
    }

    /// Private transient write-back L0 shared buffer (`HostList::upload`,
    /// relay readback staging) that is never published into a live bindless
    /// descriptor heap, skipping the global `ASIDE` mutex and COPY-queue
    /// `mapped()` wait because D3D12 guarantees newly committed resources are
    /// mapped before any subsequent `ExecuteCommandLists` runs.
    fn shared_buffer_private(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.make_shared_buffer(size, false)
    }

    fn make_shared_buffer(&self, size: u64, wait_mapped: bool) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let flags = if wait_mapped { not_resident() } else { D3D12_HEAP_FLAG_NONE };
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if wait_mapped {
                        resident(&self.device, b)?;
                        mapped(&self.device)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident(&self.device, b)?;
                    mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        self.make_uav_buffer(size, D3D12_RESOURCE_STATE_COMMON, true)
    }

    /// Private transient device-local UAV buffer (`place_between`,
    /// `card_budget`) never published into a live bindless descriptor heap,
    /// skipping the global `ASIDE` / COPY-queue `mapped()` stall.
    fn uav_buffer_private(&self, size: u64) -> Option<ID3D12Resource> {
        self.make_uav_buffer(size, D3D12_RESOURCE_STATE_COMMON, false)
    }

    /// A device-local unordered-access buffer created directly in `initial_state`
    /// so persistent UAV workspaces (like `CardWork::differs_gpu`) avoid a
    /// redundant initial `COMMON -> UNORDERED_ACCESS` transition every batch.
    fn uav_buffer_in_state(
        &self,
        size: u64,
        initial_state: D3D12_RESOURCE_STATES,
    ) -> Option<ID3D12Resource> {
        self.make_uav_buffer(size, initial_state, true)
    }

    fn make_uav_buffer(
        &self,
        size: u64,
        initial_state: D3D12_RESOURCE_STATES,
        wait_mapped: bool,
    ) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let flags = if wait_mapped { not_resident() } else { D3D12_HEAP_FLAG_NONE };
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                flags,
                &desc,
                initial_state,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = if wait_mapped {
            made.and_then(|()| buffer.as_ref().map_or(Ok(()), |b| resident(&self.device, b)))
                .and_then(|()| mapped(&self.device))
        } else {
            made
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Every translated shader indexes the descriptor heaps directly (Shader
/// Model 6.6). Windows 10's own Direct3D 12 refuses those root signature
/// flags ("Unsupported bit-flag set (root signature flags c00)"): no pipeline
/// could be made, and the title failed a few seconds later with nothing said
/// of why (RTX 2080 Ti and RTX 2070 reports, Windows 10, 2026-11-27). Said
/// plainly here, and the process ends.
fn require_direct_heaps(device: &ID3D12Device) {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    // SAFETY: the feature query writes the structure of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
    };
    let model_ok = asked.is_ok() && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let root_ok = root_with_direct_heaps(device);
    if model_ok && root_ok {
        return;
    }
    let text = format!(
        "Error: this PC's Direct3D 12 cannot run the translated shaders: they need Shader Model 6.6 with directly indexed descriptor heaps (highest shader model here {:#x}; such a root signature was {}). Windows 10's built-in Direct3D 12 does not have it, Windows 11 does; a current graphics driver is needed too.",
        model.HighestShaderModel.0,
        if root_ok { "made" } else { "refused" }
    );
    tracing::error!("{text}");
    println!("{text}");
    std::process::exit(3);
}

fn root_with_direct_heaps(device: &ID3D12Device) -> bool {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description lives through the calls; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).is_err() {
            return false;
        }
        let Some(blob) = blob else { return false };
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature::<ID3D12RootSignature>(0, bytes).is_ok()
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }

    /// A trim frees only what stayed kept through the whole window since the
    /// last one (memory stack by skornuta, skornuta/victory-memory-stack
    /// 57fb136, GPL-3.0).
    #[test]
    fn a_trim_frees_only_what_was_never_asked_for_since_the_last() {
        let mut spare: Spare<u32> = Spare::new();
        for (thing, size) in [(1, 4), (2, 4), (3, 4)] {
            assert_eq!(spare.give(thing, size, 100), None);
        }
        // The first trim knows no window yet: nothing goes.
        assert!(spare.trim().is_empty());
        assert_eq!(spare.bytes, 12);
        // One taken and given back: 8 bytes stayed kept all the while.
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.give(3, 4, 100), None);
        let gone = spare.trim();
        assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 8);
        assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![1, 2], "the oldest go");
        assert_eq!(spare.bytes, 4);
        assert_eq!(spare.take(4), Some(3));
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::Batch;
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
        VirtualAlloc,
    };

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Title memory for the tests (never given back: copies of it stay in
    /// the guards): write-watched, or a view of a section.
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations.
        let at = unsafe {
            if view {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                // As the runtime tells of it.
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
            }
        };
        assert_ne!(at, 0);
        at
    }

    /// Title memory of `blocks` pages in a placeholder, one view to a page,
    /// and every fourth page not there: as a title that streams has it.
    fn with_holes(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
            VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a placeholder and a section of our own.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(at, 0);
            let len = blocks * PAGE;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
            for block in (0..blocks).filter(|b| b % 4 != 3) {
                let to = at + block * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    (block * PAGE) as u64,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, to);
                crate::title_memory_remapped(to, PAGE);
            }
            at
        }
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Prepares as a submission does: one asking for all the ranges, the
    /// refreshes in several flushes, the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        // One at a time, as submissions are.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
        crate::watch::ask_once(&asked);
        let mut batch = Batch::default();
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush();
        }
        crate::watch::ask_once_end();
    }

    /// Whatever is written where, by the title or by us, and whichever
    /// copies (of both kinds of memory, over one another, none on a page
    /// line) are refreshed in which ranges: a refreshed range holds what
    /// title memory holds.
    #[test]
    fn refreshed_ranges_hold_title_memory() {
        // SAFETY (all blocks): title memory and copies of the test's own,
        // written by this thread and, in `Batch::flush`, by the threads that
        // refresh, which are done when it returns.
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        const LEN: usize = 24 * PAGE;
        let regions = [title(LEN, false), title(LEN, true)];
        let mut copies = Vec::new();
        for &region in &regions {
            for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
                let data = memory(to - from);
                copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
            }
        }
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for round in 0..600 {
            for _ in 0..random.below(4) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                let n = 1 + random.below(60);
                if random.below(3) == 0 {
                    // What shaders wrote.
                    let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                    let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                    Shadow::put(at, &was, &now);
                    assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                    continue;
                }
                for i in 0..n {
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            let mut ranges = Vec::new();
            for (shadow, _) in &copies {
                if random.below(3) == 0 {
                    continue;
                }
                let (start, len) = shadow.span();
                let (start, len) = (start as usize, len as usize);
                // Often the range of the time before, as a list's is.
                let from = if random.below(2) == 0 { 0 } else { random.below(len) };
                let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
                ranges.push((shadow.clone(), start + from, n));
            }
            if ranges.is_empty() {
                continue;
            }
            let flushes = 1 + random.below(3);
            submission(&ranges, flushes);
            for (shadow, at, n) in &ranges {
                let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
                let start = shadow.span().0 as usize;
                let same = unsafe {
                    std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
                };
                assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
            }
        }
    }

    /// A copy in the card's memory, with the card's side and the sends to it
    /// played by the test.
    struct Carded {
        shadow: Arc<Shadow>,
        data: usize,
        start: usize,
        len: usize,
        /// The last send, the last send every fetch to come is behind, and
        /// the card's bytes: the queue's order is the order it is locked in.
        card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
        /// Whether a flight that writes it has not landed.
        flying: std::sync::atomic::AtomicBool,
        /// The dword of each eight its shaders write.
        class: usize,
    }

    impl Carded {
        fn new(start: usize, len: usize, class: usize) -> Carded {
            let data = memory(len);
            Carded {
                shadow: Shadow::unbacked(start as u64, data, len as u64, true),
                data: data as usize,
                start,
                len,
                card: std::sync::Mutex::new((0, 0, vec![0; len])),
                flying: std::sync::atomic::AtomicBool::new(false),
                class,
            }
        }

        /// What changed on the CPU's side goes up.
        fn send(&self) {
            let mut card = self.card.lock().unwrap();
            card.0 += 1;
            let (number, merged) = (card.0, card.1);
            for (a, b) in self.shadow.send_up(number, merged) {
                // SAFETY: the copy's bytes; nothing writes those that are to
                // go up.
                unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
            }
        }
    }

    /// Everything at once: the title writes its memory on two threads, the
    /// submitting thread puts its bytes in under shader writes
    /// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
    /// the card's memory, one not), sends up what changed and declares what
    /// the next flight's shaders write, and what flights wrote is landed
    /// meanwhile (`crate::land`, beside the guards). When all of it stands
    /// still and the copies are refreshed once more, each of them, and the
    /// card's side of those that have one, hold what title memory holds, and
    /// title memory what was written last.
    ///
    /// Into the first copy shaders write besides through a view nobody
    /// declared, words the title does not write: nothing that goes up ever
    /// puts an older value over those.
    ///
    /// (It fails in the first rounds if `landed_beside` notes nothing, or
    /// only takes the block out of the guards' clean ones and leaves its bit,
    /// or if a fault leaves the bit; in some thousand rounds,
    /// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
    #[test]
    fn landings_title_writes_and_light_refreshes_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(crate::safecopy::on());
        const LEN: usize = 24 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        let region = title(LEN, true);
        let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
        let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
        let plain = {
            let (start, len) = (region + 700, LEN - 9000);
            let data = memory(len);
            (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
        };
        // What was last written so, by offset.
        let mut undeclared = std::collections::HashMap::new();
        let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
        let stop = AtomicBool::new(false);
        // Also when an assertion fails on one of the threads.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        // Held shared by who writes title memory, alone while it is looked at.
        let still = std::sync::RwLock::new(());
        let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
        std::thread::scope(|s| {
            for t in 0..2usize {
                let (stop, still) = (&stop, &still);
                s.spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        {
                            let _moving = still.read().unwrap();
                            for _ in 0..3 {
                                value += 1;
                                // Of each eight dwords, one a thread.
                                let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                                dword(at).store(value, Ordering::Relaxed);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                });
            }
            // Lands flights.
            {
                let (carded, stop) = (&carded, &stop);
                s.spawn(move || {
                    let _stop = Stop(stop);
                    while let Ok((which, ranges, value)) = flights.recv() {
                        let c = &carded[which];
                        // Fetched: the card's bytes, behind every send so far.
                        let (after, now) = {
                            let card = c.card.lock().unwrap();
                            (card.0, card.2.clone())
                        };
                        // By piece: 64 KiB of title memory.
                        let mut pieces = Vec::new();
                        for &(from, to) in &ranges {
                            let mut at = from;
                            while at < to {
                                let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                                pieces.push((at, next, now.as_ptr() as usize + at));
                                at = next;
                            }
                        }
                        let parts: Vec<_> = pieces.chunks(3).collect();
                        crate::land::each(parts.len(), &|i| {
                            let mut notes = crate::land::Notes::default();
                            // SAFETY: the bytes of `now`; each piece once.
                            unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                            notes.flush();
                        });
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                // (The next fetch may have brought more.)
                                assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                            }
                        }
                        let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                        c.shadow.copy_back_done(&done);
                        c.card.lock().unwrap().1 = after;
                        c.flying.store(false, Ordering::Release);
                    }
                });
            }
            let _stop = Stop(&stop);
            let mut random = Random(0xABCD_EF01_2345_6789);
            let check = |round: usize, random: &mut Random, quiet: bool| {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                    }
                }
                let mut ranges = Vec::new();
                for (shadow, start, len) in
                    carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
                {
                    // All of it, or a part; often the same part.
                    let (from, n) = match random.below(3) {
                        _ if quiet => (0, len),
                        0 => (0, len),
                        1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                        _ => {
                            let from = random.below(len / 4) * 4;
                            (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                        }
                    };
                    ranges.push((shadow.clone(), start + from, n));
                }
                submission(&ranges, 1 + random.below(3));
                carded.iter().for_each(Carded::send);
            };
            let mut value = 1u32;
            for round in 0..rounds {
                check(round, &mut random, false);
                if exact {
                    let c = &carded[0];
                    let mut card = c.card.lock().unwrap();
                    for _ in 0..40 {
                        value += 1;
                        let at = random.below(LEN / 32) * 32 + 4 * 6;
                        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        undeclared.insert(at, value);
                    }
                }
                // The flight of this submission: its shaders' writes.
                for (which, c) in carded.iter().enumerate() {
                    if c.flying.swap(true, Ordering::Acquire) {
                        continue;
                    }
                    value += 1;
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let first = random.below(6) * PAGE / 2;
                    for k in 0..2 {
                        let from = first + k * 9 * PAGE + 4 * random.below(9000);
                        let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                        if from < to {
                            ranges.push((from, to));
                        }
                    }
                    for &(from, to) in &ranges {
                        c.shadow.writing(c.start + from, to - from);
                    }
                    {
                        let mut card = c.card.lock().unwrap();
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                    fly.send((which, ranges, value)).unwrap();
                }
                if round % 20 != 19 {
                    continue;
                }
                // Still: no flight in the air, no title write.
                let _still = still.write().unwrap();
                while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                    assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                    std::thread::yield_now();
                }
                check(round, &mut random, true);
                // SAFETY: the test's own memory, written by nobody now.
                let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
                let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
                for c in &carded {
                    let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                    assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                    let card = c.card.lock().unwrap();
                    let mut side = card.2.clone();
                    if c.class == carded[0].class {
                        // (They may have been landed meanwhile, by a flight
                        // that declared their range, and may not.)
                        for (&at, &value) in &undeclared {
                            let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                            assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                            side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                        }
                    }
                    assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
                }
                assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
            }
            drop(fly);
        });
    }

    /// The title's bytes put in under shader writes, for a copy of 174 MB
    /// whose shader writes were declared as 40 ranges that overlap, with 12
    /// pages written since. Run with `--ignored --nocapture`, and with
    /// `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn bytes_under_overlapping_ranges() {
        const BIG: usize = 174 << 20;
        let big = title(BIG, true);
        // SAFETY (both): the test's own memory.
        unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
        let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        copy.update(big, BIG);
        copy.take_dirty();
        for i in 0..40 {
            copy.writing(big + i * 5920, BIG - i * 5920);
        }
        let mut best = f64::MAX;
        for round in 0..30 {
            for i in 0..12 {
                unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
            }
            let started = std::time::Instant::now();
            let mut runs = usize::MAX;
            assert!(!copy.merge_under_writes(big, BIG, &mut runs));
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
            copy.take_dirty();
        }
        println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
    }

    /// A range nothing wrote is known to be as it was, at its ends too, and
    /// is so no more once something wrote it.
    #[test]
    fn unchanged_ranges_are_known() {
        for view in [false, true] {
            let region = title(8 * PAGE, view);
            // (A page read for the first time counts as written.)
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
            let data = memory(8 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
            // Ends in the middle of pages.
            let (at, len) = (region + 500, 5 * PAGE);
            let look = |expected: bool, what: &str| {
                // The submission's one asking, which takes two ranges. (Again
                // if a submission of another test ended it.)
                let mut known = false;
                for _ in 0..100 {
                    crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                    known = copy.nothing_new(at, len);
                    if known || !expected {
                        break;
                    }
                }
                assert_eq!(known, expected, "view {view}: {what}");
                let copied = copy.update(at, len);
                crate::watch::ask_once_end();
                copied
            };
            assert_eq!(look(false, "never taken"), len);
            assert_eq!(look(true, "taken"), 0);
            assert_eq!(look(true, "taken"), 0);
            // SAFETY: the test's own memory.
            unsafe { ((region + 600) as *mut u8).write_volatile(1) };
            // (The kernel names the 4 KiB, the guards only the block.)
            assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
            assert_eq!(look(true, "taken again"), 0);
            // Outside the range, on its last page.
            // SAFETY: as above.
            unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
            assert_eq!(look(false, "written on its last page"), 500);
            // A longer range was never taken whole.
            assert!(!copy.nothing_new(region, 6 * PAGE));
        }
    }

    /// Of a copy in the card's memory only the dwords title memory changed go
    /// up, and none beside them, not even between two in 64 bytes; a page
    /// never taken goes up whole.
    #[test]
    fn only_what_differs_goes_up() {
        let region = title(4 * PAGE, true);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
        copy.update(region, 4 * PAGE);
        assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
        // What the relay does: shader writes into title memory, and into the
        // CPU's side.
        crate::watch::landing(region + PAGE + 640, 64);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
            std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
        }
        copy.update(region, 4 * PAGE);
        let again = copy.take_dirty();
        // SAFETY: as above.
        unsafe {
            ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
            ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
            ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
            // The value that was there.
            ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
        }
        copy.update(region, 4 * PAGE);
        let written = copy.take_dirty();
        if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
            assert_eq!(again, []);
            assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
        } else {
            assert_eq!(again, [(PAGE, 2 * PAGE)]);
            assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
        }
        // SAFETY: as above.
        assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
    }

    /// The refreshes of a frame as run record-1 had them: 30 submissions, the
    /// first with a copy for each of 4,400 ranges, the others with 60 and a
    /// big copy that 55 landed pieces and 9 title writes opened, while a
    /// thread lands what shaders wrote. Run with `--ignored --nocapture`,
    /// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn frame_of_refreshes() {
        let mut random = Random(0x9876_5432_1234_5671);
        const EACH: usize = 224 << 10;
        const BIG: usize = 174 << 20;
        let watched = title(3000 * EACH, false);
        // `VICTORY_BENCH_HOLES=0`: views without holes.
        let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
        let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
        let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
        let big = title(BIG, true);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
            for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
                std::ptr::write_bytes(at as *mut u8, 1, PAGE);
            }
            std::ptr::write_bytes(big as *mut u8, 1, BIG);
        }
        let mut small = Vec::new();
        for i in 0..4400 {
            let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
            let data = memory(EACH);
            // The range views read, not all of the copy.
            small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
        }
        let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
        // The same memory, as another copy: what is landed is landed through
        // it, and the refreshes are of the first.
        let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
        let (mut sum, mut landing) = (0.0, 0.0);
        const FRAMES: usize = 12;
        for frame in 0..FRAMES {
            let mut took = [0f64; 2];
            for i in 0..30 {
                // The title's writes, and the relay's beside the submission.
                for _ in 0..9 {
                    let at = views + random.below(1400 * EACH / 8) * 8;
                    if there(at) {
                        // SAFETY: the test's own memory.
                        unsafe { (at as *mut u64).write_volatile(frame as u64) };
                    }
                }
                for _ in 0..60 {
                    let at = watched + random.below(3000 * EACH / 8) * 8;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
                let first = random.below(BIG / PAGE - 60);
                let lands = lands.clone();
                let land = std::thread::spawn(move || {
                    let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                    let started = std::time::Instant::now();
                    for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                        let pieces: Vec<_> =
                            pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; nothing else lands here.
                        unsafe { lands.land_card(&pieces, 0, &mut notes) };
                        notes.flush();
                    }
                    started.elapsed().as_secs_f64() * 1e3
                });
                let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                    small.iter().cloned().chain([heap.clone()]).collect()
                } else {
                    (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
                };
                let started = std::time::Instant::now();
                submission(&ranges, 3);
                took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
                let put = land.join().unwrap();
                if frame >= 2 {
                    landing += put;
                }
                heap.0.take_dirty();
            }
            if frame >= 2 {
                sum += took[0] + took[1];
                for k in 0..2 {
                    best[k] = best[k].min(took[k]);
                    asking[k] += took[k];
                }
            }
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
             others {:.2} (best {:.2}); the landing thread's puts {:.2}",
            crate::watch::light(),
            sum / (FRAMES - 2) as f64,
            asking[0] / (FRAMES - 2) as f64,
            best[0],
            asking[1] / (FRAMES - 2) as f64,
            best[1],
            landing / (FRAMES - 2) as f64,
        );
        #[cfg(feature = "diagnostics")]
        println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
        let keeps = |memory| super::vram_idle_for(memory, true);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
        assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
        assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(keeps(None), 5_000);
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
        // Past it: the longest idle ones, enough to come down to 85 %.
        let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
        assert_eq!((ms, bytes), (5_000, 5 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
        // Around a line of 93 % instead: kept under 91 %, down to 88 %.
        use super::vram_keep_below;
        assert_eq!(vram_keep_below(100 * gib, 90 * gib, 93 * gib).0, 600_000);
        assert_eq!(vram_keep_below(100 * gib, 92 * gib, 93 * gib), (5_000, 4 * gib));
        assert_eq!(vram_keep_below(100 * gib, 99 * gib, 93 * gib), (1_500, 11 * gib));
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    #[test]
    fn relay_chunk_bytes_parses_and_clamps() {
        assert_eq!(super::parse_relay_chunk_bytes(None), 1 << 20);
        assert_eq!(super::parse_relay_chunk_bytes(Some("0")), 0);
        assert_eq!(super::parse_relay_chunk_bytes(Some("8")), 8 << 20);
        assert_eq!(super::parse_relay_chunk_bytes(Some("128")), 64 << 20);
        assert_eq!(super::parse_relay_chunk_bytes(Some("invalid")), 1 << 20);
    }

    #[test]
    fn copy_phase_ranges_overlap_checks_exact_buffer_and_span() {
        let ranges = [(0x1000usize, 100u64, 200u64), (0x2000, 0, 64)];
        // Different buffer or zero pointer or empty span -> no overlap.
        assert!(!super::ranges_overlap(&ranges, 0, 100, 200));
        assert!(!super::ranges_overlap(&ranges, 0x3000, 100, 200));
        assert!(!super::ranges_overlap(&ranges, 0x1000, 150, 150));
        // Touching endpoints do not overlap.
        assert!(!super::ranges_overlap(&ranges, 0x1000, 0, 100));
        assert!(!super::ranges_overlap(&ranges, 0x1000, 200, 300));
        // Interior / partial / superset overlap.
        assert!(super::ranges_overlap(&ranges, 0x1000, 150, 250));
        assert!(super::ranges_overlap(&ranges, 0x1000, 50, 101));
        assert!(super::ranges_overlap(&ranges, 0x2000, 63, 128));
    }

    #[test]
    fn card_batch_hlsl_compiles() {
        let bytes = super::compile(
            super::CARD_BATCH_COMPARE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("CARD_BATCH_COMPARE must compile cleanly under FXC cs_5_1");
        assert!(!bytes.is_empty());
        // And with every number of loads at once `VICTORY_CARD_HASH_LOADS` takes.
        for source in [super::CARD_COMPARE, super::CARD_BATCH_COMPARE] {
            let as_before = super::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
            for loads in [8, 16, 32] {
                let wide = super::card_compare_source(source, loads);
                let bytes = super::compile(&wide, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                    .unwrap_or_else(|e| panic!("{loads} loads at once must compile: {e}"));
                // 8: the shader as it was.
                assert_eq!(bytes == as_before, loads == 8, "{loads} loads at once");
            }
        }
    }

    /// The compare's list ends with a barrier and a copy of its results into
    /// the buffer the CPU reads only when the compare does not store them
    /// there itself (`VICTORY_CARD_RESULTS_MAPPED`), and the switches read
    /// what they say.
    #[test]
    fn card_compare_results_are_copied_only_when_not_mapped() {
        // Dwords 3..10 of the ring: bytes 12..40.
        assert_eq!(super::results_copy(false, 3, 10), Some((12, 28)));
        assert_eq!(super::results_copy(false, 0, 1), Some((0, 4)));
        // Nothing compared: nothing to copy.
        assert_eq!(super::results_copy(false, 5, 5), None);
        // Stored straight into mapped memory: never a copy.
        assert_eq!(super::results_copy(true, 3, 10), None);
        assert_eq!(super::results_copy(true, 0, 262_144), None);
        assert_eq!(super::parse_card_hash_loads(None), 16);
        assert_eq!(super::parse_card_hash_loads(Some("8")), 8);
        assert_eq!(super::parse_card_hash_loads(Some(" 32 ")), 32);
        assert_eq!(super::parse_card_hash_loads(Some("64")), 16);
        assert!(super::card_compare_source(super::CARD_COMPARE, 32).starts_with("#define CARD_LOADS 32\n"));
    }

    #[test]
    fn title_written_range_evicts_only_overlapping_entries() {
        let mut batch = Batch::default();
        // Populate `ahead` and `textures` with three disjoint title-memory ranges.
        batch.ahead.insert(1, (0x1000_0000, 0x1001_0000));
        batch.ahead.insert(2, (0x2000_0000, 0x2001_0000));
        batch.ahead.insert(3, (0x3000_0000, 0x3001_0000));
        batch.last_ahead = (2, 0x2000_0000, 0x2001_0000);
        batch.textures.insert(10, (0x1000_0000, 0x1001_0000));
        batch.textures.insert(20, (0x2000_4000, 0x2000_8000));
        batch.textures.insert(30, (0x3000_0000, 0x3001_0000));

        // Write strictly inside [0x2000_5000, 0x2000_5040): only key 2 & texture 20 overlap.
        batch.title_written_range(0x2000_5000, 0x40);
        assert!(batch.ahead.contains_key(&1));
        assert!(!batch.ahead.contains_key(&2));
        assert!(batch.ahead.contains_key(&3));
        assert_eq!(batch.last_ahead, (0, 0, 0));
        assert!(batch.textures.contains_key(&10));
        assert!(!batch.textures.contains_key(&20));
        assert!(batch.textures.contains_key(&30));

        // Zero-length write evicts nothing.
        batch.title_written_range(0x1000_0000, 0);
        assert!(batch.ahead.contains_key(&1));
        assert!(batch.textures.contains_key(&10));
    }

    #[test]
    fn batch_ring_slot_and_used_count() {
        // First 4 batches rotate across 4 distinct scratch buffers on slice 0 (`COMMON`).
        assert_eq!(super::batch_ring_slot(0), (0, 0));
        assert_eq!(super::batch_ring_slot(1), (1, 0));
        assert_eq!(super::batch_ring_slot(2), (2, 0));
        assert_eq!(super::batch_ring_slot(3), (3, 0));
        // Next 4 batches wrap around to slice 1 (`INDIRECT_ARGUMENT`) of buffers 0..4.
        assert_eq!(super::batch_ring_slot(4), (0, 1));
        assert_eq!(super::batch_ring_slot(5), (1, 1));
        assert_eq!(super::batch_ring_slot(6), (2, 1));
        assert_eq!(super::batch_ring_slot(7), (3, 1));
        // Batch 8 allocates a fresh ring group starting at buffer 4, slice 0 (`COMMON`).
        assert_eq!(super::batch_ring_slot(8), (4, 0));
        assert_eq!(super::batch_ring_slot(11), (7, 0));
        assert_eq!(super::batch_ring_slot(12), (4, 1));

        let expected_used = [0, 1, 2, 3, 4, 4, 4, 4, 4, 5, 6, 7, 8, 8, 8, 8, 8, 9];
        for (count, &want) in expected_used.iter().enumerate() {
            assert_eq!(super::batch_ring_used(count as u32), want, "count={count}");
        }
    }

    #[test]
    fn fresh_batches_each_have_a_common_buffer_of_their_own() {
        // `VICTORY_CLAMP_FRESH`: one slice a buffer, so every batch is on a
        // buffer no batch before it in the recording used (in `COMMON`).
        for n in 0..40u32 {
            assert_eq!(super::batch_ring_slot_in(n, 1), (n as usize, 0), "batch {n}");
            assert_eq!(super::batch_ring_used_in(n, 1), n as usize, "count {n}");
        }
        // Two slices a buffer is the ring of before.
        for n in 0..40u32 {
            assert_eq!(super::batch_ring_slot_in(n, 2), super::batch_ring_slot(n));
            assert_eq!(super::batch_ring_used_in(n, 2), super::batch_ring_used(n));
        }
    }

    #[test]
    fn clamp_wait_without_copies_is_left_out_after_a_title_sync() {
        use crate::indirect::{ClampPreSync, pre_sync_tuple};
        let cs = super::D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        let copy = super::D3D12_BARRIER_SYNC_COPY.0 as u32;
        let left_out = |matrix: u64, pre: ClampPreSync, compute: bool| {
            let (sb, sa, ab, aa) = pre_sync_tuple(pre);
            let (sb, sa, ab, aa) = super::sanitize_enhanced_pair_for(sb, sa, ab, aa, false, compute);
            super::global_left_out(matrix, sb.0 as u32, sa.0 as u32, ab.0 as u32, aa.0 as u32)
        };
        for compute in [false, true] {
            let (stages, access) = if compute {
                (super::LIST_SYNC_AFTER_STAGES_COMPUTE, super::LIST_SYNC_AFTER_ACCESS_COMPUTE)
            } else {
                (super::LIST_SYNC_AFTER_STAGES, super::LIST_SYNC_AFTER_ACCESS)
            };
            // The title's cull dispatch wrote, then the title waited for it
            // (`request_sync_uav_barrier`: `CS -> LIST_SYNC_AFTER_*`).
            let mut matrix = u64::from(super::UAV_PROD_CS) * super::UAV_LANES_BROADCAST_ALL;
            assert!(!left_out(matrix, ClampPreSync::Stages(cs), compute));
            matrix &= !(u64::from(super::UAV_PROD_CS) * super::uav_lanes_cleared_for(stages, access, compute));
            // The clamp's wait for that dispatch is left out...
            assert!(left_out(matrix, ClampPreSync::Stages(cs), compute), "compute {compute}");
            assert!(left_out(matrix, ClampPreSync::BudgetOnly, compute));
            // ...but not with `COPY` in it, nor the list's first (`All`).
            assert!(!left_out(matrix, ClampPreSync::Stages(cs | copy), compute));
            assert!(!left_out(matrix, ClampPreSync::All, compute));
            // An earlier clamp's budget write (`COMPUTE_SHADING`) is waited for.
            matrix |= u64::from(super::UAV_PROD_CS) * super::UAV_LANES_BROADCAST_ALL;
            assert!(!left_out(matrix, ClampPreSync::Stages(cs), compute));
            assert!(!left_out(matrix, ClampPreSync::BudgetOnly, compute));
        }
    }

    #[test]
    fn shadow_write_log_range_overlap() {
        let mut log = super::ShadowWriteLog::default();
        // Empty log never reports writes.
        assert!(!log.range_written_since(0x1_0000_0000, 0x1_0000_0040, 0));

        // Write title VA [0x1_0000_0400, 0x1_0000_0800) at seq 1 (e.g. via 174 MiB outer heap).
        let base = 0x1_0000_0000u64;
        log.note_write(1, base + 1024, 1024);
        // Unsynchronized GPU write is NOT yet visible before a barrier.
        assert!(!log.range_written_since(base + 1500, base + 1600, 0));

        // Consecutive unsynced duplicate updates seq in place without growing ranges.
        log.note_write(2, base + 1024, 1024);
        assert_eq!(log.ranges.len(), 1);
        assert!(!log.range_written_since(base + 1500, base + 1600, 0));

        // Synchronize overlapping title VA range with a targeted barrier at seq 2.
        log.note_barrier(2, base + 1024, base + 2048);
        // Non-overlapping title-VA ranges -> false.
        assert!(!log.range_written_since(base, base + 1024, 0));
        assert!(!log.range_written_since(base + 2048, base + 4096, 0));
        // Disjoint heap -> false.
        assert!(!log.range_written_since(0x2_0000_0000 + 1024, 0x2_0000_0000 + 2048, 0));
        // Overlapping title VA (including a placed sub-buffer at `base + 1500`) -> true when since_seq < 2.
        assert!(log.range_written_since(base + 1500, base + 1600, 0));
        assert!(log.range_written_since(base + 1500, base + 1600, 1));
        assert!(!log.range_written_since(base + 1500, base + 1600, 2));
        // Empty query range -> false.
        assert!(!log.range_written_since(base + 1500, base + 1500, 0));

        // Follow-up unsynced write to the same range does NOT clobber the already-synced entry.
        log.note_write(3, base + 1024, 1024);
        assert_eq!(log.ranges.len(), 2);
        assert!(log.range_written_since(base + 1500, base + 1600, 1));
        assert!(!log.range_written_since(base + 1500, base + 1600, 2));

        // Conservative unknown write invalidates after a global sync (`global_synced_seq`).
        log.note_unknown(4);
        assert!(!log.range_written_since(0x9_0000_0000, 0x9_0000_0010, 3));
        log.note_barrier(4, 0, u64::MAX);
        assert!(log.range_written_since(0x9_0000_0000, 0x9_0000_0010, 3));
        assert!(!log.range_written_since(0x9_0000_0000, 0x9_0000_0010, 4));

        // Cap overflow escalates to `all_dirty_seq` (visible once globally synced).
        let mut big = super::ShadowWriteLog::default();
        for i in 0..super::SHADOW_WRITE_LOG_CAP {
            big.note_write((i + 1) as u64, base + (i as u64) * 64, 64);
        }
        assert_eq!(big.all_dirty_seq, 0);
        let overflow_seq = (super::SHADOW_WRITE_LOG_CAP + 1) as u64;
        big.note_write(overflow_seq, base + 0x10_0000, 64);
        assert_eq!(big.all_dirty_seq, overflow_seq);
        assert!(!big.range_written_since(0xDEAD_0000, 0xDEAD_0010, overflow_seq - 1));
        big.global_synced_seq = overflow_seq;
        assert!(big.range_written_since(0xDEAD_0000, 0xDEAD_0010, overflow_seq - 1));
        assert!(!big.range_written_since(0xDEAD_0000, 0xDEAD_0010, overflow_seq));
    }

    #[test]
    fn enhanced_barrier_sanitization_and_stage_bits() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_VERTEX_SHADING,
        };

        // Valid scoped compute UAV -> compute SRV barrier is preserved verbatim.
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            true,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(sa, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_eq!(aa, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

        // Buffer barriers strip texture-only bits (e.g. RENDER_TARGET).
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_RENDER_TARGET.0) as u32,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            true,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(sa, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_eq!(aa, D3D12_BARRIER_ACCESS_COPY_DEST);

        // Mismatched sync+access (COMPUTE_SHADING + COPY_DEST) widens only that
        // side to SYNC_ALL, while a valid after-pair stays scoped.
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            true,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(sa, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!(aa, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

        // ACCESS_COMMON (0) with a scoped stage widens to SYNC_ALL (required by D3D12).
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            D3D12_BARRIER_SYNC_COPY.0 as u32,
            D3D12_BARRIER_ACCESS_COMMON.0 as u32,
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            true,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(sa, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_COMMON);
        assert_eq!(aa, D3D12_BARRIER_ACCESS_COPY_DEST);

        // SYNC_NONE forces ACCESS_NO_ACCESS.
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair(
            D3D12_BARRIER_SYNC_NONE.0 as u32,
            D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
            false,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_NONE);
        assert_eq!(sa, D3D12_BARRIER_SYNC_ALL_SHADING);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_NO_ACCESS);
        assert_eq!(aa, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

        // `expand_uav_sync_bits` maps aggregate bits to concrete stage bits.
        assert_eq!(
            super::expand_uav_sync_bits(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32
        );
        assert_eq!(
            super::expand_uav_sync_bits(D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32),
            super::UAV_SYNC_ALL_STAGES
        );
        assert_eq!(
            super::expand_uav_sync_bits(
                (D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_PIXEL_SHADING.0) as u32
            ),
            (D3D12_BARRIER_SYNC_VERTEX_SHADING.0 | D3D12_BARRIER_SYNC_PIXEL_SHADING.0) as u32
        );

        // Stage-scoped `list::sync` pair must stay scoped (never widen to SYNC_ALL).
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            super::LIST_SYNC_AFTER_STAGES,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            super::LIST_SYNC_AFTER_ACCESS,
            false,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(sa.0 as u32, super::LIST_SYNC_AFTER_STAGES);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_eq!(aa.0 as u32, super::LIST_SYNC_AFTER_ACCESS);
    }

    #[test]
    fn uav_dirty_matrix_tracks_per_stage_and_per_consumer_visibility_soundly() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_SYNC_RENDER_TARGET,
        };
        let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        let ps = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
        let all_sh = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;

        // Pure compute UAV write marks only CS across all 10 consumer lanes.
        let mut matrix = u64::from(super::uav_producers_4(cs)) * super::UAV_LANES_BROADCAST_ALL;
        assert_eq!(super::fold_producers_4(matrix), super::UAV_PROD_CS);

        // `CS -> CS (UAV -> UAV)` clears ONLY `(CS, CS_UAV)`:
        // - repeat `CS -> CS (UAV -> UAV)` is clean (suppressed)
        // - `CS -> CS (UAV -> SRV)` stays DIRTY (no L1 SRV cache hazard!)
        // - `CS -> PS (UAV -> SRV)` stays DIRTY
        // - `CS -> COPY (UAV -> COPY_SOURCE)` stays DIRTY
        let cleared_cs_uav = u64::from(super::uav_producers_4(cs)) * super::uav_lanes_cleared(cs, uav);
        matrix &= !cleared_cs_uav;
        assert_eq!(matrix & (u64::from(super::uav_producers_4(cs)) * super::uav_lanes_needed(cs, uav)), 0);
        assert_ne!(matrix & (u64::from(super::uav_producers_4(cs)) * super::uav_lanes_needed(cs, srv)), 0);
        assert_ne!(matrix & (u64::from(super::uav_producers_4(cs)) * super::uav_lanes_needed(ps, srv)), 0);
        assert_ne!(
            matrix
                & (u64::from(super::uav_producers_4(cs))
                    * super::uav_lanes_needed(
                        D3D12_BARRIER_SYNC_COPY.0 as u32,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
                    )),
            0
        );

        // `CS -> ALL_SHADING (UAV -> SRV|UAV)` clears all 8 shader lanes for CS,
        // while keeping `COPY`, `EXECUTE_INDIRECT`, and `RENDER_TARGET` dirty!
        let cleared_all_sh =
            u64::from(super::uav_producers_4(cs)) * super::uav_lanes_cleared(all_sh, srv | uav);
        matrix &= !cleared_all_sh;
        assert_eq!(
            matrix & (u64::from(super::uav_producers_4(cs)) * super::uav_lanes_needed(all_sh, srv | uav)),
            0
        );
        assert_ne!(
            matrix
                & (u64::from(super::uav_producers_4(cs))
                    * super::uav_lanes_needed(
                        D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32,
                        D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32,
                    )),
            0
        );
        assert_ne!(
            matrix
                & (u64::from(super::uav_producers_4(cs))
                    * super::uav_lanes_needed(
                        D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32,
                        D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
                    )),
            0
        );

        // `list::sync` (`CS -> LIST_SYNC_AFTER_STAGES`, `UAV -> LIST_SYNC_AFTER_ACCESS`)
        // clears all shader + copy + indirect + IA + RT-AS lanes for CS, suppressing
        // repeat `list::sync` and `CS -> COPY / INDIRECT`, while STILL preserving `RENDER_TARGET`.
        let cleared_sync = u64::from(super::uav_producers_4(cs))
            * super::uav_lanes_cleared(super::LIST_SYNC_AFTER_STAGES, super::LIST_SYNC_AFTER_ACCESS);
        matrix &= !cleared_sync;
        assert_eq!(matrix & super::UAV_LANES_SYNC_MASK, 0);
        assert_eq!(
            matrix
                & (u64::from(super::uav_producers_4(cs))
                    * super::uav_lanes_needed(
                        D3D12_BARRIER_SYNC_COPY.0 as u32,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
                    )),
            0
        );
        assert_ne!(
            matrix
                & (u64::from(super::uav_producers_4(cs))
                    * super::uav_lanes_needed(
                        D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32,
                        D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
                    )),
            0
        );

        // Full `SYNC_ALL + ACCESS_COMMON` clears every remaining lane (including `OTHER`).
        let cleared_all = u64::from(super::uav_producers_4(D3D12_BARRIER_SYNC_ALL.0 as u32))
            * super::uav_lanes_cleared(
                D3D12_BARRIER_SYNC_ALL.0 as u32,
                D3D12_BARRIER_ACCESS_COMMON.0 as u32,
            );
        matrix &= !cleared_all;
        assert_eq!(matrix, 0);
    }

    #[test]
    fn host_list_stage_scoped_sync_and_enhanced_texture_uav_execute_cleanly() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        let Some(h) = super::host() else {
            return;
        };
        let Ok(list) = h.make_list() else {
            return;
        };
        if !list.enhanced_barriers_on() {
            return;
        }
        // Clear initial conservative dirty mask, then mark ONLY compute UAV dirty.
        list.request_uav_barrier(None);
        list.flush_barriers_keep_copy_phase();
        assert!(!list.uav_dirty());

        list.mark_uav_dirty_stage(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32);
        assert_eq!(
            list.uav_dirty_sync(),
            (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_ALL_SHADING.0) as u32
        );
        let epoch_before = list.gpu_epoch();
        list.request_sync_uav_barrier();
        assert_eq!(list.gpu_epoch(), epoch_before + 1);
        {
            let p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(p.enhanced_globals.len(), 1);
            assert_eq!(p.enhanced_globals[0].SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
            assert_eq!(p.enhanced_globals[0].SyncAfter.0 as u32, super::LIST_SYNC_AFTER_STAGES);
            assert_eq!(p.enhanced_globals[0].AccessBefore, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
            assert_eq!(p.enhanced_globals[0].AccessAfter.0 as u32, super::LIST_SYNC_AFTER_ACCESS);
        }
        // Second immediate `request_sync_uav_barrier` is suppressed without bumping `gpu_epoch`.
        list.request_sync_uav_barrier();
        assert_eq!(list.gpu_epoch(), epoch_before + 1);

        // Create a real UAV texture + UAV buffer and verify combined Enhanced
        // Global + Buffer + Texture UAV barriers flush cleanly in one `Barrier` call,
        // and that `Transition(UAV -> SRV)` subsumes a pending `enhanced_textures` entry.
        let Some(buf) = h.uav_buffer(256) else {
            return;
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: plain committed 4x4 UAV texture on our live device.
        let made = unsafe {
            h.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 4,
                    Height: 4,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )
        };
        if made.is_err() {
            return;
        }
        let Some(tex) = tex else {
            return;
        };

        // Transition texture to UNORDERED_ACCESS first, flush, then batch Global+Buffer+Texture.
        list.queue_transition(super::transition(
            &tex,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        list.flush_barriers_keep_copy_phase();

        let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        let srv = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
        list.mark_uav_dirty_stage(cs);
        list.request_sync_uav_barrier();
        list.request_enhanced_buffer(&buf, cs, cs, uav, srv | uav);
        list.request_enhanced_texture_uav(&tex, cs, cs);
        {
            let p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(p.enhanced_globals.len(), 1);
            assert_eq!(p.enhanced_buffers.len(), 1);
            assert_eq!(p.enhanced_textures.len(), 1);
        }
        list.flush_barriers_keep_copy_phase();

        // Queuing `Transition(tex, UAV -> PSR)` must subsume a pending `enhanced_textures` entry.
        list.request_enhanced_texture_uav(&tex, cs, cs);
        list.queue_transition(super::transition(
            &tex,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        ));
        {
            let p = list.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                p.enhanced_textures.is_empty(),
                "Transition(UAV -> PSR) must drop subsumed Enhanced texture UAV barrier"
            );
        }
        list.flush_barriers_keep_copy_phase();
        list.queue_transition(super::transition(
            &tex,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        ));
        list.flush_barriers_keep_copy_phase();
        list.close();
        // Submit and wait on real D3D12/WARP queue to verify zero device removal / validation errors.
        let _ = h.submit(&[&list], &[], false);
        // SAFETY: live device query.
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn card_batch_shared_heap_tail_syncs_and_dispatches_cleanly() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        };

        let Some(h) = super::host() else {
            return;
        };
        let Ok(mut batch) = h.make_card_batch() else {
            return;
        };
        let Some(view_heap) = crate::descriptor::host::HostHeap::new(false, 16) else {
            return;
        };
        let Some(sampler_heap) = crate::descriptor::host::HostHeap::new(true, 16) else {
            return;
        };
        let Some(now) = h.uav_buffer(65_536) else {
            return;
        };
        let Some(before) = h.uav_buffer_in_state(64, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
            return;
        };
        let Some(differs) = h.uav_buffer_in_state(256, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
            return;
        };
        // Write descriptor 0 into `cpu_heap` + `desc_heap` first (pre-attachment),
        // then simulate attaching a fresh shared title-heap tail via `CopyDescriptorsSimple`.
        let srv_desc = windows::Win32::Graphics::Direct3D12::D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: windows::Win32::Graphics::Direct3D12::D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: windows::Win32::Graphics::Direct3D12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 65_536 / 4,
                    StructureByteStride: 0,
                    Flags: windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let uav_desc = windows::Win32::Graphics::Direct3D12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: windows::Win32::Graphics::Direct3D12::D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: windows::Win32::Graphics::Direct3D12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: 16,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        let tail_base = victory_shader::emit::view_heap_limit() - crate::descriptor::host::CARD_BATCH_RESERVED_SLOTS;
        // SAFETY: live device, heaps, and descriptors within bounds.
        let tail = unsafe {
            let step = h.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cpu0 = view_heap.heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu0 = view_heap.heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let tail_cpu = cpu0 + (tail_base as usize) * (step as usize);
            let tail_gpu = gpu0 + u64::from(tail_base) * u64::from(step);
            h.device.CreateShaderResourceView(
                &now,
                Some(&srv_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: batch.cpu_heap_start },
            );
            h.device.CreateUnorderedAccessView(
                &before,
                None::<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
                Some(&uav_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: batch.cpu_heap_start
                        + (super::CARD_BATCH_DESCS as usize) * (batch.desc_step as usize),
                },
            );
            batch.desc_taken = 1;
            // Bulk-copy from non-shader-visible `cpu_heap` into shader-visible title-heap tail.
            h.device.CopyDescriptorsSimple(
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: tail_cpu },
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: batch.cpu_heap_start },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            h.device.CopyDescriptorsSimple(
                1,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: tail_cpu + (super::CARD_BATCH_DESCS as usize) * (step as usize),
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: batch.cpu_heap_start
                        + (super::CARD_BATCH_DESCS as usize) * (batch.desc_step as usize),
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            crate::descriptor::host::CardBatchTail {
                heap_id: view_heap.id(),
                sampler_id: sampler_heap.id(),
                heap: view_heap.heap.clone(),
                sampler_heap: Some(sampler_heap.heap.clone()),
                base_slot: tail_base,
                cap: crate::descriptor::host::CARD_BATCH_RESERVED_SLOTS,
                cpu: tail_cpu,
                gpu: tail_gpu,
                step,
            }
        };
        batch.shared_tail = Some(tail);

        // Write 1 work item (hash mode=0, piece=0, buf_idx=0, skew=0, size=65536).
        // SAFETY: mapped work-item buffer has room for item 0.
        unsafe {
            (batch.items.1 as *mut [u32; 4]).write(super::pack_card_batch_item(0, 0, 0, 65_536, 0, 0));
        }
        let Ok(list) = h.make_list() else {
            return;
        };
        let dispatches = unsafe { batch.dispatch(&list.list, &differs, 0, 1) };
        assert_eq!(dispatches, 1);
        list.close();
        let _ = h.submit(&[&list], &[], false);
        // SAFETY: live device query.
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn compute_enhanced_barrier_sanitization_and_uav_lanes() {
        use windows::Win32::Graphics::Direct3D12::*;
        let (sb, sa, ab, aa) = super::sanitize_enhanced_pair_for(
            (D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0) as u32,
            (D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
                | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0) as u32,
            (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0) as u32,
            (D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0) as u32,
            true,
            true,
        );
        assert_eq!(sb, D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY);
        assert_eq!(sa, D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(ab, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!(aa, D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);

        // Graphics-only sync & access on compute safely widen to SYNC_ALL + COMMON.
        let (sb2, sa2, ab2, aa2) = super::sanitize_enhanced_pair_for(
            D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32,
            D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32,
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32,
            D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32,
            false,
            true,
        );
        assert_eq!(sb2, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(sa2, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(ab2, D3D12_BARRIER_ACCESS_COMMON);
        assert_eq!(aa2, D3D12_BARRIER_ACCESS_COMMON);

        // Compute list::sync barrier clears lane 8 (SYNC_CONSUMERS) and CS/RT SRV/UAV lanes.
        let lanes = super::uav_lanes_cleared_for(
            super::LIST_SYNC_AFTER_STAGES_COMPUTE,
            super::LIST_SYNC_AFTER_ACCESS_COMPUTE,
            true,
        );
        assert_ne!(lanes & (1u64 << 32), 0);
        assert_ne!(lanes & (1u64 << 8), 0);
        assert_ne!(lanes & (1u64 << 24), 0);
    }

    #[test]
    fn landable_multi_tracks_direct_and_compute_fences() {
        use super::two_queues::Engine::{Compute, Direct};
        let line = [
            Some((Direct, 5)),
            None,
            Some((Compute, 2)),
            None,
            Some((Direct, 6)),
            Some((Compute, 3)),
        ];
        assert_eq!(super::landable_multi(&line, [4, 10]), 0);
        assert_eq!(super::landable_multi(&line, [5, 1]), 2);
        assert_eq!(super::landable_multi(&line, [5, 2]), 4);
        assert_eq!(super::landable_multi(&line, [6, 2]), 5);
        assert_eq!(super::landable_multi(&line, [6, 3]), 6);
        assert_eq!(super::landable_multi(&line, [u64::MAX, u64::MAX]), 6);
    }

    #[test]
    fn upload_pool_bucket_sizes_and_cap() {
        assert_eq!(super::upload_pool_bucket(0), Some(4096));
        assert_eq!(super::upload_pool_bucket(1), Some(4096));
        assert_eq!(super::upload_pool_bucket(4096), Some(4096));
        assert_eq!(super::upload_pool_bucket(4097), Some(8192));
        assert_eq!(super::upload_pool_bucket(3 << 20), Some(4 << 20));
        assert_eq!(super::upload_pool_bucket(4 << 20), Some(4 << 20));
        assert_eq!(super::upload_pool_bucket((4 << 20) + 1), None);
    }

    #[test]
    fn narrowed_joint_barriers_direct_and_compute_close_cleanly() {
        let Some(h) = super::host() else {
            return;
        };
        let direct = h.joint_barriers();
        assert!(direct.is_some_and(|l| l.len() == super::JOINT_POOL_LEN));
        let compute = h.compute_joint_barriers();
        assert!(compute.is_some_and(|l| l.len() == super::JOINT_POOL_LEN));
        // SAFETY: plain device query.
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn empty_list_elision_flags_and_reset() {
        let Some(h) = super::host() else {
            return;
        };
        let Ok(list) = h.new_list_typed(false) else {
            return;
        };
        assert!(list.elidable);
        assert!(!list.has_gpu_cmds());
        assert!(!list.d3d_cmds.load(super::Ordering::Acquire));
        assert!(!list.elided_open.load(super::Ordering::Acquire));
        assert_eq!(list.bound_heaps(), [0, 0]);

        // Closing an untouched elidable list sets `elided_open` without closing
        // `self.list`, and submitting it synchronously is a safe no-op.
        list.close();
        if super::elide_empty_enabled() {
            assert!(list.elided_open.load(super::Ordering::Acquire));
            assert!(!list.has_gpu_cmds());
        }
        let _ = h.submit(&[&list], &[], false);

        // Reset clears `elided_open` cleanly without double-resetting an open list.
        list.reset();
        assert!(!list.elided_open.load(super::Ordering::Acquire));
        assert!(!list.has_gpu_cmds());
        assert!(!list.d3d_cmds.load(super::Ordering::Acquire));

        // State-only list (`mark_d3d_cmd`): `close()` must close D3D12 list
        // (`elided_open == false`), while `has_gpu_cmds()` remains false so
        // `submit()` still elides executing it on the GPU.
        list.mark_d3d_cmd();
        assert!(list.d3d_cmds.load(super::Ordering::Acquire));
        assert!(!list.has_gpu_cmds());
        list.close();
        assert!(!list.elided_open.load(super::Ordering::Acquire));
        let _ = h.submit(&[&list], &[], false);
        list.reset();
        assert!(!list.d3d_cmds.load(super::Ordering::Acquire));

        // `mark_gpu_cmd()` sets both flags and `set_bound_heaps` round-trips;
        // `reset()` clears all of them.
        list.mark_gpu_cmd();
        list.set_bound_heaps([0x1000, 0x2000]);
        assert!(list.has_gpu_cmds());
        assert!(list.d3d_cmds.load(super::Ordering::Acquire));
        assert_eq!(list.bound_heaps(), [0x1000, 0x2000]);
        list.close();
        assert!(!list.elided_open.load(super::Ordering::Acquire));
        list.reset();
        assert!(!list.has_gpu_cmds());
        assert!(!list.d3d_cmds.load(super::Ordering::Acquire));
        assert_eq!(list.bound_heaps(), [0, 0]);
        // SAFETY: plain device query.
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn shadow_write_log_barrier_gating() {
        let mut log = super::ShadowWriteLog::default();
        let a = 0x1_0000_0000u64;
        let b = 0x2_0000_0000u64;

        // 1. Unsynced GPU writes on A and B are ignored before barriers.
        log.note_write(1, a, 0x1000);
        log.note_write(2, b, 0x1000);
        assert!(!log.range_written_since(a, a + 0x100, 0));
        assert!(!log.range_written_since(b, b + 0x100, 0));

        // 2. Targeted barrier on A synchronizes A while keeping B unsynced.
        log.note_barrier(2, a, a + 0x1000);
        assert!(log.range_written_since(a + 0x80, a + 0x100, 0));
        assert!(!log.range_written_since(a + 0x80, a + 0x100, 1));
        assert!(!log.range_written_since(b, b + 0x100, 0));

        // 3. Immediate copy overwrite (`place_copy` / `STEP_PLACED`) is visible
        // immediately without any explicit barrier.
        let c = 0x3_0000_0000u64;
        log.note_write(3, c, 0x200);
        log.mark_last_immediate(3);
        assert!(log.range_written_since(c, c + 0x40, 2));
        assert!(!log.range_written_since(c, c + 0x40, 3));
        assert!(!log.range_written_since(b, b + 0x100, 0));

        // 4. Unknown write + targeted barrier synchronizes only the targeted range,
        // whereas global sync (`0..u64::MAX`) synchronizes everything.
        let d = 0x4_0000_0000u64;
        let e = 0x5_0000_0000u64;
        log.note_unknown(4);
        assert!(!log.range_written_since(d, d + 0x40, 3));
        log.note_barrier(4, d, d + 0x100);
        assert!(log.range_written_since(d, d + 0x40, 3));
        assert!(!log.range_written_since(e, e + 0x40, 3));
        log.note_barrier(4, 0, u64::MAX);
        assert!(log.range_written_since(e, e + 0x40, 3));
        assert!(log.range_written_since(b, b + 0x100, 0));
    }

    #[test]
    fn twin_use_sub_ex_overwrite_skips_pre_clear_copy() {
        let mask = 0b1010u64;

        // Non-overwrite depth write (`overwrite = false`) sets `needs[0]` for
        // unknown buckets so `prelude()` copies `twin -> depth` first.
        let mut normal = super::TwinUseBits::default();
        let (copy_mask, set_writing, _, changed) =
            super::apply_twin_use_bits(&mut normal, false, true, mask, true, false, false, false);
        assert_eq!(copy_mask, 0);
        assert!(!set_writing);
        assert!(changed);
        assert_eq!(normal.needs[0], mask);
        assert_eq!(normal.known[0], mask);
        assert_eq!(normal.behind[0], 0);
        assert_eq!(normal.known[1], mask);
        assert_eq!(normal.behind[1], mask);

        // Full-subresource depth overwrite (`overwrite = true`): must NOT set
        // `needs[0]`, clears `behind[0]` and `plane_dirty`, marks colour behind.
        let mut over = super::TwinUseBits {
            plane_dirty: mask,
            ..Default::default()
        };
        let (copy_mask, set_writing, _, changed) =
            super::apply_twin_use_bits(&mut over, false, true, mask, true, false, false, true);
        assert_eq!(copy_mask, 0);
        assert!(!set_writing);
        assert!(changed);
        assert_eq!(over.needs[0], 0);
        assert_eq!(over.known[0], mask);
        assert_eq!(over.behind[0], 0);
        assert_eq!(over.plane_dirty, 0);
        assert_eq!(over.known[1], mask);
        assert_eq!(over.behind[1], mask);

        // Same-list dirty twin followed by depth overwrite skips in-list `copy_mask`.
        let mut same_list = super::TwinUseBits {
            known: [mask, mask],
            behind: [mask, 0],
            plane_dirty: mask,
            plane_known: mask,
            ..Default::default()
        };
        let (copy_mask, _, _, _) =
            super::apply_twin_use_bits(&mut same_list, false, true, mask, true, true, true, true);
        assert_eq!(copy_mask, 0);
        assert_eq!(same_list.needs[0], 0);
        assert_eq!(same_list.plane_needs, 0);
        assert_eq!(same_list.behind[0], 0);
        assert_eq!(same_list.plane_dirty, 0);
        assert_eq!(same_list.behind[1], mask);

        // D24S8 stencil-only overwrite (`touches_colour = true, touches_plane = false`)
        // preserves unrelated dirty depth-plane bits while clearing stencil `behind[0]`.
        let mut d24s8 = super::TwinUseBits {
            known: [mask, mask],
            behind: [mask, 0],
            plane_dirty: mask,
            plane_known: mask,
            ..Default::default()
        };
        let (copy_mask, _, _, _) =
            super::apply_twin_use_bits(&mut d24s8, false, true, mask, true, false, true, true);
        assert_eq!(copy_mask, 0);
        assert_eq!(d24s8.needs[0], 0);
        assert_eq!(d24s8.behind[0], 0);
        assert_eq!(d24s8.behind[1], mask);
        assert_eq!(d24s8.plane_dirty, mask);
    }

    #[test]
    fn chain_flags_waitable_only_non_fg() {
        use windows::Win32::Graphics::Dxgi::{
            DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
            DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT,
        };
        assert_eq!(super::chain_flags(false, false), DXGI_SWAP_CHAIN_FLAG(0));
        assert_eq!(super::chain_flags(true, false), DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);
        assert_eq!(
            super::chain_flags(false, true),
            DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
        );
        assert_eq!(
            super::chain_flags(true, true),
            DXGI_SWAP_CHAIN_FLAG(
                DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0
                    | DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0
            )
        );
    }
}

