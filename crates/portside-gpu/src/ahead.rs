//! Buffers of 64 KiB made ahead of the title's need for them.
//!
//! Every title buffer gets a copy of the host's, rounded up to 64 KiB, and with
//! `PORTSIDE_CARD_BUFFERS` a second one in the card's memory. Making one pair takes about
//! 0.8 ms (two committed resources, each waited for until its memory is there), and the title
//! asks for thousands in the frame a scene starts in: the first frame with a 3D scene of a new
//! game made 3,450 of them and stood for 2.8 s of its 4 s over them alone (run full1,
//! 2026-11-27, RTX 4070 SUPER + Ryzen 7 7800X3D), and while a scene streams in about a
//! thousand a second are made by the threads a frame waits for.
//!
//! A background E-core thread of low priority makes them while the title shows its logos and
//! keeps some in store afterwards (`PORTSIDE_BUFFERS_AHEAD=<n>`: that many at first, at most
//! 1024 kept afterwards; default 4096; `0`: none, every buffer is made when it is asked for,
//! as before). Buffers are sub-allocated in chunks from `ID3D12Heap` blocks via
//! `CreatePlacedResource` (amortizing `MakeResident` + `host::mapped` across up to 64 buffers
//! per chunk, with each placed buffer retaining its backing heap via `SetPrivateDataInterface`
//! so callers receive plain `ID3D12Resource` handles with unchanged lifetimes). A buffer taken
//! from here is what [`crate::host::Host::shared_buffer`] or [`crate::host::Host::uav_buffer`]
//! would have made then: new, zeroed, its memory there.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use windows::Win32::Foundation::E_OUTOFMEMORY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, IUnknown, Interface};

/// The size of the buffers made ahead: what a title buffer of up to 64 KiB is rounded to.
pub(crate) const SIZE: u64 = 1 << 16;

const _: () = assert!(SIZE == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);

/// Kept in store once the first lot is made.
const KEPT: usize = 1024;

/// Buffers sub-allocated per `ID3D12Heap` chunk in the normal tier (64 × 64 KiB = 4 MiB).
const CHUNK_BUFFERS: usize = 64;
/// Maximum buffers per fallback committed batch (`MakeResident` + `mapped` amortized).
const COMMITTED_FALLBACK_BATCH: usize = 16;

/// Full card-store refill ceiling as a percentage of adapter VRAM budget.
const CARD_NORMAL_PCT: u128 = 92;
/// High-VRAM reserve ceiling as a percentage of adapter VRAM budget.
const CARD_RESERVE_PCT: u128 = 96;
/// Hard VRAM headroom floor (384 MiB) so WDDM never pages card buffers over PCIe.
const CARD_SAFETY_MARGIN: u64 = 384 << 20;
/// Maximum pre-warmed card buffers kept in the 92%–96% reserve band (16 × 64 KiB = 1 MiB).
const CARD_RESERVE_MAX: usize = 16;
/// Low-water mark in the 92%–96% reserve band (8 × 64 KiB = 512 KiB).
const CARD_RESERVE_LOW: usize = 8;

/// Private-data key tying each placed buffer's COM lifetime to its backing
/// [`ID3D12Heap`]. When the last placed buffer on a chunk is destroyed, D3D12
/// releases the private interface and frees the heap automatically.
const HEAP_KEEP_GUID: GUID = GUID::from_u128(0x9a41e8c3_7b2d_4f6a_8e53_1c90a4d7b218);

/// A buffer the CPU maps, and where.
struct Shared(ID3D12Resource, usize);

// SAFETY: D3D12 objects are free-threaded; the address is of the buffer's own mapping, which
// lives as long as it does.
unsafe impl Send for Shared {}

struct Card(ID3D12Resource);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Card {}

static SHARED: Mutex<Vec<Shared>> = Mutex::new(Vec::new());
static CARD: Mutex<Vec<Card>> = Mutex::new(Vec::new());
/// Whether the title's buffers get a side in the card's memory (seen by `crate::shadow`).
static CARD_WANTED: AtomicBool = AtomicBool::new(false);
/// Taken from the store: buffers the CPU maps, buffers on the card.
static TAKEN: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// Whether placed-buffer heaps are used (cleared automatically if a driver rejects them).
static PLACED_SHARED: AtomicBool = AtomicBool::new(true);
static PLACED_CARD: AtomicBool = AtomicBool::new(true);
/// Low-water wakeup signal so `portside-ahead` refills bursts immediately without polling spin.
static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

fn first() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("PORTSIDE_BUFFERS_AHEAD").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4096).min(16384)
    })
}

fn wake_filler() {
    let mut pending = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *pending = true;
    drop(pending);
    WAKE.1.notify_one();
}

/// Starts the thread that makes the buffers, once. Called when the first title buffer of any
/// size gets a copy in the card's memory ([`want_card`]), which is in a run's first second:
/// the store is full long before the first frame with a scene (started at the first buffer of
/// [`SIZE`], as until run v1q of 2026-11-27, it was 46 s into the run and 2 s before that
/// frame: 1,806 of its 3,674 buffers were still made when asked for).
///
/// Not at the first buffer of ours of any kind: the tools make such buffers too, and `portside
/// warm` starts a process for every 40 pipelines. With 4,096 buffers made in each of them it
/// compiled 18 pipelines a second in place of 350 (2026-11-27, 88,604 pipelines).
pub(crate) fn start() {
    if first() == 0 {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if std::thread::Builder::new().name("portside-ahead".into()).spawn(fill).is_err() {
            tracing::warn!("no thread for the buffers made ahead: each is made when it is asked for");
        }
    });
}

/// Says that the title's buffers get a side in the card's memory, so such buffers are made
/// ahead from now on.
pub(crate) fn want_card() {
    let was = CARD_WANTED.swap(true, Ordering::Relaxed);
    start();
    if !was {
        wake_filler();
    }
}

/// A buffer of [`SIZE`] the CPU maps, if one is in store.
pub(crate) fn shared() -> Option<(ID3D12Resource, *mut u8)> {
    if first() == 0 {
        return None;
    }
    let (made, left) = {
        let mut store = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let made = store.pop();
        (made, store.len())
    };
    let made = made?;
    if left == 0 || left.is_multiple_of(CHUNK_BUFFERS) {
        wake_filler();
    }
    TAKEN[0].fetch_add(1, Ordering::Relaxed);
    Some((made.0, made.1 as *mut u8))
}

/// A buffer of [`SIZE`] in the card's memory, if one is in store. Asking says that the
/// title's buffers get such a side, so they are made ahead from now on.
pub(crate) fn card() -> Option<ID3D12Resource> {
    if first() == 0 {
        return None;
    }
    if !CARD_WANTED.swap(true, Ordering::Relaxed) {
        wake_filler();
    }
    let (made, left) = {
        let mut store = CARD.lock().unwrap_or_else(|e| e.into_inner());
        let made = store.pop();
        (made, store.len())
    };
    let made = made?;
    if left == 0 || left == CARD_RESERVE_LOW || left.is_multiple_of(CHUNK_BUFFERS) {
        wake_filler();
    }
    TAKEN[1].fetch_add(1, Ordering::Relaxed);
    Some(made.0)
}

/// Byte ceiling at `pct`% of `budget`, never exceeding `budget - CARD_SAFETY_MARGIN`.
fn cap_bytes(budget: u64, pct: u128) -> u64 {
    let pct_cap = ((u128::from(budget) * pct) / 100) as u64;
    pct_cap.min(budget.saturating_sub(CARD_SAFETY_MARGIN))
}

/// Steady-state low-water mark for batch refills: once startup finishes, wait
/// until at least one chunk (or half of `want` when `want < 2 * CHUNK_BUFFERS`)
/// has been consumed before allocating another heap chunk.
fn refill_low_water(want: usize, settled: bool) -> usize {
    if !settled {
        want.saturating_sub(1)
    } else if want >= CHUNK_BUFFERS * 2 {
        want - CHUNK_BUFFERS
    } else {
        want / 2
    }
}

/// How many 64 KiB CPU-mapped shared buffers to allocate in the next chunk.
fn shared_batch(want: usize, have: usize, settled: bool) -> usize {
    if want == 0 || have >= want {
        return 0;
    }
    let low_water = refill_low_water(want, settled);
    if settled && have > low_water {
        return 0;
    }
    (want - have).min(CHUNK_BUFFERS)
}

/// How many 64 KiB device-local card buffers to allocate in the next chunk,
/// given the target `want`, current `have`, whether startup has settled, and
/// the adapter's `[budget, used, ..]` video memory query.
///
/// - Below `92%` of budget (and at least 384 MiB below budget): refills the full
///   `want` store in 4 MiB (64-buffer) chunks.
/// - Between `92%` and `96%` of budget (still strictly `<= budget - 384 MiB`):
///   maintains a compact `<= 16`-buffer (1 MiB) reserve refilled at `<= 8` so
///   high-VRAM gameplay (~94.9%) does not starve `ahead::card()` into synchronous
///   hot-thread `uav_buffer()` stalls.
/// - Above `96%` or within 384 MiB of budget: returns `0` so WDDM never pages.
fn card_batch(want: usize, have: usize, settled: bool, video_memory: Option<[u64; 4]>) -> usize {
    if want == 0 || have >= want {
        return 0;
    }
    let Some([budget, used, ..]) = video_memory else {
        let low_water = refill_low_water(want, settled);
        return if settled && have > low_water { 0 } else { (want - have).min(CHUNK_BUFFERS) };
    };
    let normal_cap = cap_bytes(budget, CARD_NORMAL_PCT);
    let normal_room = (normal_cap.saturating_sub(used) / SIZE) as usize;
    let normal_low = refill_low_water(want, settled);
    let normal_need = (want - have).min(CHUNK_BUFFERS);
    let min_normal_room = if settled { normal_need.min(CARD_RESERVE_LOW) } else { 1 };
    if normal_room >= min_normal_room {
        if settled && have > normal_low {
            return 0;
        }
        return normal_need.min(normal_room);
    }
    let reserve_target = want.min(CARD_RESERVE_MAX);
    if have >= reserve_target {
        return 0;
    }
    let reserve_low = if settled {
        (reserve_target / 2).min(CARD_RESERVE_LOW)
    } else {
        reserve_target.saturating_sub(1)
    };
    if settled && have > reserve_low {
        return 0;
    }
    let reserve_cap = cap_bytes(budget, CARD_RESERVE_PCT);
    let reserve_room = (reserve_cap.saturating_sub(used) / SIZE) as usize;
    (reserve_target - have).min(reserve_room)
}

fn shared_heap_props() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    }
}

fn card_heap_props() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
}

fn buffer_desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
        Width: SIZE,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

/// Allocates one `ID3D12Heap` of `count * SIZE` bytes, performs one
/// `MakeResident` + `host::mapped` sync, and places `count` non-overlapping
/// 64 KiB UAV buffers inside it. Each buffer retains the backing heap via
/// `SetPrivateDataInterface` so the heap lives until the last placed buffer is
/// destroyed.
fn make_placed_buffers(
    device: &ID3D12Device,
    heap_props: D3D12_HEAP_PROPERTIES,
    count: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] label: &'static str,
) -> windows::core::Result<Vec<ID3D12Resource>> {
    debug_assert!(count > 0);
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: count as u64 * SIZE,
        Properties: heap_props,
        Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: valid 64 KiB-aligned buffer-only heap description.
    unsafe { device.CreateHeap(&heap_desc, &mut heap)? };
    let heap = heap.ok_or_else(windows::core::Error::empty)?;
    crate::host::resident(device, &heap)?;
    crate::host::mapped(device)?;
    let heap_unknown: IUnknown = heap.cast()?;
    let desc = buffer_desc();
    let mut buffers = Vec::with_capacity(count);
    for i in 0..count {
        let mut made: Option<ID3D12Resource> = None;
        let offset = i as u64 * SIZE;
        // SAFETY: `offset` is 64 KiB-aligned, `[offset, offset + SIZE)` lies
        // strictly inside `heap` without overlapping any other buffer, and
        // `heap` outlives `buffers` on both error unwind and normal return.
        unsafe {
            device.CreatePlacedResource(&heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)?;
        }
        let buffer = made.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: live D3D12 resource and live `IUnknown` backing heap; D3D12
        // AddRefs `heap_unknown` and Releases it when `buffer` is destroyed.
        unsafe { buffer.SetPrivateDataInterface(&HEAP_KEEP_GUID, &heap_unknown)? };
        #[cfg(feature = "diagnostics")]
        crate::book::made(&buffer, || label.into());
        buffers.push(buffer);
    }
    Ok(buffers)
}

/// Fallback when placed heaps are unavailable: allocates up to
/// [`COMMITTED_FALLBACK_BATCH`] committed buffers and pays one batched
/// `MakeResident` + one `host::mapped` sync for the batch.
fn make_committed_buffers(
    device: &ID3D12Device,
    heap_props: D3D12_HEAP_PROPERTIES,
    count: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] label: &'static str,
) -> windows::core::Result<Vec<ID3D12Resource>> {
    let count = count.min(COMMITTED_FALLBACK_BATCH);
    let not_resident = crate::host::not_resident();
    let desc = buffer_desc();
    let mut buffers = Vec::with_capacity(count);
    let mut pageables: Vec<Option<ID3D12Pageable>> = Vec::with_capacity(count);
    for _ in 0..count {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UAV buffer creation.
        match unsafe {
            device.CreateCommittedResource(
                &heap_props,
                not_resident,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        } {
            Ok(()) => {
                if let Some(buffer) = made {
                    if not_resident != D3D12_HEAP_FLAG_NONE {
                        pageables.push(Some(buffer.cast()?));
                    }
                    buffers.push(buffer);
                }
            }
            Err(e) if buffers.is_empty() => return Err(e),
            Err(_) => break,
        }
    }
    if buffers.is_empty() {
        return Ok(buffers);
    }
    if !pageables.is_empty() {
        // SAFETY: live committed buffers belonging to `device`, created with
        // `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT`.
        unsafe { device.MakeResident(&pageables)? };
        crate::host::mapped(device)?;
    }
    #[cfg(feature = "diagnostics")]
    for buffer in &buffers {
        crate::book::made(buffer, || label.into());
    }
    Ok(buffers)
}

fn make_buffers(
    device: &ID3D12Device,
    heap_props: D3D12_HEAP_PROPERTIES,
    placed_flag: &AtomicBool,
    count: usize,
    kind: &'static str,
    label: &'static str,
) -> Vec<ID3D12Resource> {
    if count == 0 {
        return Vec::new();
    }
    if placed_flag.load(Ordering::Relaxed) {
        match make_placed_buffers(device, heap_props, count, label) {
            Ok(buffers) => return buffers,
            Err(e) => {
                crate::residency::allocation_error(&e);
                if e.code() == E_OUTOFMEMORY {
                    tracing::warn!(error = %e, count, kind, "ahead placed buffer heap out of memory");
                    return Vec::new();
                }
                placed_flag.store(false, Ordering::Relaxed);
                tracing::warn!(
                    error = %e,
                    count,
                    kind,
                    "ahead placed buffer heap rejected; falling back to batched committed buffers"
                );
            }
        }
    }
    match make_committed_buffers(device, heap_props, count, label) {
        Ok(buffers) => buffers,
        Err(e) => {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, count, kind, "no ahead buffers");
            Vec::new()
        }
    }
}

fn map_shared_buffers(raw: Vec<ID3D12Resource>) -> Vec<Shared> {
    let mut out = Vec::with_capacity(raw.len());
    for buffer in raw {
        let mut data = std::ptr::null_mut();
        // SAFETY: CPU-visible write-back L0 buffer persistently mapped for its lifetime.
        match unsafe { buffer.Map(0, None, Some(&mut data)) } {
            Ok(()) if !data.is_null() => out.push(Shared(buffer, data as usize)),
            Ok(()) => tracing::warn!("ahead shared buffer mapped to null"),
            Err(e) => {
                tracing::warn!(error = %e, "ahead shared buffer map failed");
                break;
            }
        }
    }
    out
}

fn make_shared_batch(device: &ID3D12Device, count: usize) -> Vec<Shared> {
    let was_placed = PLACED_SHARED.load(Ordering::Relaxed);
    let raw = make_buffers(device, shared_heap_props(), &PLACED_SHARED, count, "shared", "a shared buffer");
    if raw.is_empty() {
        return Vec::new();
    }
    let mapped = map_shared_buffers(raw);
    if mapped.is_empty() && was_placed && PLACED_SHARED.swap(false, Ordering::Relaxed) {
        tracing::warn!("ahead placed shared buffer map failed; falling back to batched committed buffers");
        if let Ok(fallback) = make_committed_buffers(device, shared_heap_props(), count, "a shared buffer") {
            return map_shared_buffers(fallback);
        }
    }
    mapped
}

fn make_card_batch(device: &ID3D12Device, count: usize) -> Vec<Card> {
    make_buffers(device, card_heap_props(), &PLACED_CARD, count, "card", "an unordered access buffer")
        .into_iter()
        .map(Card)
        .collect()
}

fn fill() {
    crate::cores::keep_on_slow_cores("portside-ahead");
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    }
    // (The first buffer may be asked for while the host is still being set up.)
    let mut waited = 0;
    let host = loop {
        if let Some(host) = crate::host::host() {
            break host;
        }
        waited += 1;
        if waited > 1200 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let began = std::time::Instant::now();
    let mut want = first();
    let mut said = false;
    loop {
        let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner()).len();
        let card = CARD.lock().unwrap_or_else(|e| e.into_inner()).len();
        let card_wanted = CARD_WANTED.load(Ordering::Relaxed);
        let n_shared = shared_batch(want, shared, said);
        let n_card = if card_wanted { card_batch(want, card, said, host.video_memory()) } else { 0 };
        if n_shared == 0 && n_card == 0 {
            if !said && shared >= want && card_wanted {
                said = true;
                tracing::info!(
                    "buffers of 64 KiB made ahead (PORTSIDE_BUFFERS_AHEAD={}): {} the CPU maps, {} on the card, in store {:.1} s after \
                     the first title buffer got its copy on the card; taken meanwhile {} and {}; from now on {} are kept",
                    first(),
                    shared,
                    card,
                    began.elapsed().as_secs_f64(),
                    TAKEN[0].load(Ordering::Relaxed),
                    TAKEN[1].load(Ordering::Relaxed),
                    first().min(KEPT)
                );
                want = first().min(KEPT);
            }
            let wait = std::time::Duration::from_millis(if said { 20 } else { 50 });
            let mut pending = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            if !*pending {
                let (guard, _) = WAKE.1.wait_timeout(pending, wait).unwrap_or_else(|e| e.into_inner());
                pending = guard;
            }
            *pending = false;
            continue;
        }
        let mut made_any = false;
        if n_shared > 0 {
            let batch = make_shared_batch(&host.device, n_shared);
            if !batch.is_empty() {
                made_any = true;
                SHARED.lock().unwrap_or_else(|e| e.into_inner()).extend(batch);
            }
        }
        if n_card > 0 {
            let batch = make_card_batch(&host.device, n_card);
            if !batch.is_empty() {
                made_any = true;
                CARD.lock().unwrap_or_else(|e| e.into_inner()).extend(batch);
            }
        }
        if !made_any {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn card_batch_refills_up_to_92_percent_with_chunk_hysteresis() {
        // RTX 4080 16 GiB typical WDDM budget: 14,927 MiB.
        let budget = 14_927 * MIB;
        let used_90_pct = 13_501 * MIB; // ~90.45% (below 92% normal ceiling)
        let mem = Some([budget, used_90_pct, 0, 0]);

        // Startup fills in 64-buffer (4 MiB) chunks up to `want`, including a tail remainder.
        assert_eq!(card_batch(4096, 0, false, mem), CHUNK_BUFFERS);
        assert_eq!(card_batch(4096, 4090, false, mem), 6);
        assert_eq!(card_batch(4096, 4096, false, mem), 0);

        // Steady state waits until a full 64-buffer chunk is consumed before refilling.
        assert_eq!(card_batch(1024, 1024, true, mem), 0);
        assert_eq!(card_batch(1024, 961, true, mem), 0);
        assert_eq!(card_batch(1024, 960, true, mem), CHUNK_BUFFERS);
        assert_eq!(card_batch(1024, 0, true, mem), CHUNK_BUFFERS);
    }

    #[test]
    fn card_batch_keeps_small_reserve_between_92_and_96_percent_and_respects_384_mib_floor() {
        // RTX 4080 16 GiB at 94.9% VRAM (14,165 / 14,927 MiB): previously starved at 70%.
        let budget_16g = 14_927 * MIB;
        let used_94_9_pct = 14_165 * MIB;
        let high = Some([budget_16g, used_94_9_pct, 0, 0]);

        assert_eq!(card_batch(1024, 20, true, high), 0);
        assert_eq!(card_batch(1024, CARD_RESERVE_MAX, true, high), 0);
        assert_eq!(card_batch(1024, CARD_RESERVE_LOW + 1, true, high), 0);
        assert_eq!(card_batch(1024, CARD_RESERVE_LOW, true, high), CARD_RESERVE_MAX - CARD_RESERVE_LOW);
        assert_eq!(card_batch(1024, 0, true, high), CARD_RESERVE_MAX);

        // Past 96% budget: stop refilling completely.
        let over_96_pct = Some([budget_16g, 14_350 * MIB, 0, 0]);
        assert_eq!(card_batch(1024, 0, true, over_96_pct), 0);
        assert_eq!(card_batch(1024, 0, false, over_96_pct), 0);

        // 8 GiB GPU (7,200 MiB budget): 96% = 6,912 MiB, clamped by `budget - 384 MiB` = 6,816 MiB.
        let budget_8g = 7_200 * MIB;
        assert_eq!(cap_bytes(budget_8g, CARD_RESERVE_PCT), budget_8g - CARD_SAFETY_MARGIN);
        // 1 MiB (16 buffers) below the 384 MiB floor -> allows exactly 16 buffers.
        assert_eq!(card_batch(1024, 0, true, Some([budget_8g, budget_8g - CARD_SAFETY_MARGIN - MIB, 0, 0])), 16);
        // 512 KiB (8 buffers) below the 384 MiB floor -> clamps to 8 buffers.
        assert_eq!(
            card_batch(1024, 0, true, Some([budget_8g, budget_8g - CARD_SAFETY_MARGIN - (512 << 10), 0, 0])),
            8
        );
        // At or past the 384 MiB floor -> refuses to allocate.
        assert_eq!(card_batch(1024, 0, true, Some([budget_8g, budget_8g - CARD_SAFETY_MARGIN, 0, 0])), 0);

        // Degenerate/tiny budgets and unknown video memory.
        assert_eq!(card_batch(1024, 0, true, Some([256 * MIB, 0, 0, 0])), 0);
        assert_eq!(card_batch(1024, 0, true, Some([0, 0, 0, 0])), 0);
        assert_eq!(card_batch(1024, 0, true, None), CHUNK_BUFFERS);
    }

    #[test]
    fn shared_batch_amortizes_steady_state_and_handles_small_wants() {
        assert_eq!(shared_batch(0, 0, false), 0);
        assert_eq!(shared_batch(100, 0, false), CHUNK_BUFFERS);
        assert_eq!(shared_batch(100, 64, false), 36);
        assert_eq!(shared_batch(100, 100, false), 0);

        assert_eq!(shared_batch(1024, 961, true), 0);
        assert_eq!(shared_batch(1024, 960, true), CHUNK_BUFFERS);

        // Small `want` (<= CHUNK_BUFFERS) refills at half so the store does not drain to 0 first.
        assert_eq!(shared_batch(64, 33, true), 0);
        assert_eq!(shared_batch(64, 32, true), 32);
        assert_eq!(shared_batch(1, 0, true), 1);
    }

    #[test]
    fn placed_and_fallback_ahead_buffers_are_valid_zeroed_and_independent() {
        let Some(host) = crate::host::host() else { return };
        let mut shared = make_shared_batch(&host.device, 4);
        assert_eq!(shared.len(), 4);
        let ptrs: Vec<usize> = shared.iter().map(|s| s.1).collect();
        for (i, s) in shared.iter().enumerate() {
            assert_eq!(crate::host::references(&s.0), 1, "private heap ref must not retain the buffer");
            assert_ne!(s.1, 0);
            for (j, &other) in ptrs.iter().enumerate() {
                if i != j {
                    assert_ne!(s.1, other, "placed shared buffers must map distinct addresses");
                }
            }
            // SAFETY: persistently mapped 64 KiB write-back buffer.
            let slice = unsafe { std::slice::from_raw_parts(s.1 as *const u8, SIZE as usize) };
            assert!(slice.iter().all(|&b| b == 0), "fresh ahead shared buffer must be zeroed");
        }
        // Drop the first three buffers; the fourth must keep its backing heap alive and writable.
        let last = shared.pop().unwrap();
        drop(shared);
        // SAFETY: `last` keeps its backing heap alive via `SetPrivateDataInterface`.
        unsafe {
            std::ptr::write_bytes(last.1 as *mut u8, 0xA5, SIZE as usize);
            let slice = std::slice::from_raw_parts(last.1 as *const u8, SIZE as usize);
            assert!(slice.iter().all(|&b| b == 0xA5));
        }
        drop(last);

        let card = make_card_batch(&host.device, 4);
        assert_eq!(card.len(), 4);
        for c in &card {
            assert_eq!(crate::host::references(&c.0), 1);
        }
        drop(card);

        let fallback = make_committed_buffers(&host.device, card_heap_props(), 2, "test fallback").unwrap();
        assert_eq!(fallback.len(), 2);
        for b in &fallback {
            assert_eq!(crate::host::references(b), 1);
        }
        drop(fallback);

        // SAFETY: plain device health check.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
