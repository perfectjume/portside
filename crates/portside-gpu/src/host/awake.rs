//! Keeps the card's clocks up between submissions (`PORTSIDE_CARD_AWAKE=1`,
//! auto-gated on GPU idle fences; `PORTSIDE_CARD_AWAKE=force` for unconditional
//! 2 ms pinging; `PORTSIDE_CARD_AWAKE=0` or unset: off by default). The card
//! stands idle between submissions while the CPU prepares the next list. The
//! driver takes that for a light load and lowers the clocks, and what comes
//! next starts slow: a captured frame whose lists take 30 ms sent in one go
//! takes 38-40 ms with waits of 1.2-2.4 ms between its submissions
//! (`portside replay --pace`).
//!
//! When host progress fences are attached ([`attach_fences`]) and not in
//! `force` mode, this thread sleeps on the busy fence's completion event (with
//! a bounded 5 ms timeout) and emits zero compute dispatches while the GPU is
//! already busy. Only once both Direct and Async Compute fences catch up to
//! their targets does it submit a 64-thread compute ping (~2 ms calibrated) to
//! prevent downclocking across the idle gap. Nothing is sent once no submission
//! has gone out for a quarter of a second (a title that stands still).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// Targeted at ~2 ms at full clocks (~500 sends/s): calibrated at runtime on
/// the host GPU so fast cards (RTX 4080/4090/5090) do not flood thousands of
/// tiny WDDM compute submissions per second.
const COUNT: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0)"
cbuffer Params : register(b0) { uint iters; };
RWByteAddressBuffer sum : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    [loop] for (uint i = 0; i < iters; i++) x = x * 1664525u + 1013904223u;
    sum.Store(id.x * 4u, x);
}
"#;

/// Quiet this long after the last submission.
const QUIET_MS: u64 = 250;

/// Bounded wait timeout (ms) when sleeping on a busy GPU progress fence.
const IDLE_WAIT_MS: u32 = 5;

/// Sleep cadence (ms) between keep-awake dispatches while the GPU stays idle.
const IDLE_SLEEP: Duration = Duration::from_millis(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BusyEngine {
    Direct,
    Compute,
}

struct AttachedFences {
    direct_fence: ID3D12Fence,
    direct_target: &'static AtomicU64,
    compute: Option<(ID3D12Fence, &'static AtomicU64)>,
}

// SAFETY: D3D12 fences (`ID3D12Fence`) are free-threaded per the D3D12 spec;
// `GetCompletedValue` and `SetEventOnCompletion` are safe to call concurrently
// from multiple threads, and the `AtomicU64` targets have `'static` lifetime.
unsafe impl Send for AttachedFences {}
// SAFETY: as above.
unsafe impl Sync for AttachedFences {}

static ATTACHED: OnceLock<AttachedFences> = OnceLock::new();

/// Returns `true` when `completed` is strictly behind `target` and the fence
/// does not report device removal (`u64::MAX`).
#[inline]
fn fence_behind(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed < target
}

impl AttachedFences {
    /// Returns the first busy engine's fence and target value (Direct first,
    /// then Async Compute), or `None` if both engines have caught up or the
    /// device was removed (`GetCompletedValue() == u64::MAX`).
    #[inline]
    fn busy_fence(&self) -> Option<(BusyEngine, &ID3D12Fence, u64)> {
        let direct_target = self.direct_target.load(Ordering::Acquire);
        if direct_target != 0 {
            // SAFETY: `ID3D12Fence::GetCompletedValue` is free-threaded on a live fence.
            let direct_done = unsafe { self.direct_fence.GetCompletedValue() };
            if direct_done == u64::MAX {
                return None;
            }
            if direct_done < direct_target {
                return Some((BusyEngine::Direct, &self.direct_fence, direct_target));
            }
        }
        if let Some((fence, target_atomic)) = &self.compute {
            let compute_target = target_atomic.load(Ordering::Acquire);
            if compute_target != 0 {
                // SAFETY: `ID3D12Fence::GetCompletedValue` is free-threaded on a live fence.
                let compute_done = unsafe { fence.GetCompletedValue() };
                if fence_behind(compute_done, compute_target) {
                    return Some((BusyEngine::Compute, fence, compute_target));
                }
            }
        }
        None
    }
}

/// Attaches the host GPU's Direct (and optional Async Compute) progress fences
/// and latest submitted target counters so [`gpu_busy`] and the keep-awake
/// thread can observe GPU activity lock-free.
#[allow(dead_code)]
pub(crate) fn attach_fences(
    direct_fence: ID3D12Fence,
    direct_target: &'static AtomicU64,
    compute: Option<(ID3D12Fence, &'static AtomicU64)>,
) {
    let _ = ATTACHED.set(AttachedFences {
        direct_fence,
        direct_target,
        compute,
    });
}

#[inline]
fn attached_is_busy(attached: Option<&AttachedFences>) -> bool {
    attached.is_some_and(|f| f.busy_fence().is_some())
}

/// Lock-free check whether the host GPU has uncompleted work in flight on
/// either the Direct or Async Compute queue.
///
/// Returns `false` if fences have not yet been attached or if a fence reports
/// `u64::MAX` (device removed).
#[allow(dead_code)]
#[inline]
pub(crate) fn gpu_busy() -> bool {
    attached_is_busy(ATTACHED.get())
}

fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// When a submission was last sent ([`now_ms`] plus one; 0: never).
static LAST: AtomicU64 = AtomicU64::new(0);

fn wanted() -> bool {
    let (last, now) = (LAST.load(Ordering::Relaxed), now_ms());
    last != 0 && now + 1 < last + QUIET_MS && (mode() != Mode::ByTurns || now / TURN_MS % 2 == 1)
}

/// With `PORTSIDE_CARD_AWAKE=turns`: this long on, this long off.
const TURN_MS: u64 = 20_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    /// Auto-gated on attached GPU progress fences (`PORTSIDE_CARD_AWAKE=1`).
    On,
    /// Unconditional ~2 ms keep-awake pinging (`PORTSIDE_CARD_AWAKE=force`).
    Force,
    /// On and off by turns, to compare the two in one run (the log says when).
    ByTurns,
}

fn parse_mode(value: Option<&str>) -> Mode {
    match value {
        Some("1") => Mode::On,
        Some(v) if v.eq_ignore_ascii_case("force") => Mode::Force,
        Some("turns") => Mode::ByTurns,
        // `0`, unset (off by default), or any unrecognized value.
        _ => Mode::Off,
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("PORTSIDE_CARD_AWAKE").ok().as_deref()))
}

/// Owned Win32 auto-reset event closed automatically on drop.
struct EventHandle(HANDLE);

impl EventHandle {
    fn new() -> windows::core::Result<Self> {
        // SAFETY: creates an unnamed, non-inheritable, auto-reset, initially
        // unsignaled Win32 event.
        unsafe { CreateEventW(None, false, false, None) }.map(Self)
    }

    #[inline]
    fn raw(&self) -> HANDLE {
        self.0
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created by `CreateEventW` and is owned
        // exclusively by this guard.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// A submission of the title's goes to `device`'s drawing queue.
pub(super) fn sent(device: &ID3D12Device) {
    if mode() == Mode::Off {
        return;
    }
    let now = now_ms();
    let before = LAST.swap(now + 1, Ordering::Relaxed);
    if mode() == Mode::ByTurns && before.saturating_sub(1) / TURN_MS != now / TURN_MS {
        tracing::info!(on = now / TURN_MS % 2 == 1, "the card is kept awake, by turns");
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // Runs as long as the process does.
        std::mem::forget(start(device, wanted));
    });
}

/// The thread that keeps the card busy; it ends when this is dropped.
pub(crate) struct Awake {
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Awake {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Keeps the card of `device` busy while `wanted`.
pub(crate) fn start(device: &ID3D12Device, wanted: impl Fn() -> bool + Send + 'static) -> Option<Awake> {
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (device, ended) = (device.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .name("portside-card-awake".into())
        .spawn(move || {
            if let Err(e) = run(&device, &wanted, &ended) {
                tracing::warn!(error = %e, "the card is not kept awake");
            }
        })
        .ok()?;
    Some(Awake {
        stop,
        thread: Some(thread),
    })
}

fn run(device: &ID3D12Device, wanted: &dyn Fn() -> bool, stop: &AtomicBool) -> windows::core::Result<()> {
    let code = super::compile(COUNT, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    // Auto-reset events created once outside the loop and closed on drop/exit
    // (declared before D3D12 objects so they drop last).
    let event = EventHandle::new()?;
    let idle_event = EventHandle::new()?;
    // SAFETY: plain object creation; the code lives through the calls, the
    // root signature is inside it. Two closed lists, sent in turn, whose
    // objects live until what was sent last has run.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            ..Default::default()
        })?;
        let mut sum: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut sum,
        )?;
        let sum = sum.ok_or_else(windows::core::Error::empty)?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        // Calibrate iteration count once so each submission takes ~2 ms (~500 submits/s)
        // on this specific GPU rather than flooding WDDM on high-clock Ada/Blackwell cards.
        let calibrated_iters: u32 = {
            let probe: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
            let base: u32 = 400_000;
            probe.SetComputeRootSignature(&root);
            probe.SetComputeRoot32BitConstant(0, base, 0);
            probe.SetComputeRootUnorderedAccessView(1, sum.GetGPUVirtualAddress());
            probe.Dispatch(1, 1, 1);
            probe.Close()?;
            let cmd = probe.cast::<ID3D12CommandList>()?;
            // Warm up once, then time 2 back-to-back dispatches.
            queue.ExecuteCommandLists(&[Some(cmd.clone())]);
            queue.Signal(&fence, 1)?;
            fence.SetEventOnCompletion(1, event.raw())?;
            WaitForSingleObject(event.raw(), 1000);
            let t0 = std::time::Instant::now();
            queue.ExecuteCommandLists(&[Some(cmd.clone())]);
            queue.ExecuteCommandLists(&[Some(cmd)]);
            queue.Signal(&fence, 2)?;
            fence.SetEventOnCompletion(2, event.raw())?;
            WaitForSingleObject(event.raw(), 1000);
            let us_per_run = (t0.elapsed().as_micros() as u64 / 2).max(100);
            // Target 2000 us per submission, clamped to [400k, 4M] iterations.
            let scaled = (u64::from(base) * 2000 / us_per_run).clamp(400_000, 4_000_000) as u32;
            allocator.Reset()?;
            scaled
        };
        let mut lists = Vec::new();
        for _ in 0..2 {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstant(0, calibrated_iters, 0);
            list.SetComputeRootUnorderedAccessView(1, sum.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close()?;
            lists.push(Some(list.cast::<ID3D12CommandList>()?));
        }
        let mut value = 2u64;
        let mut result = Ok(());
        let force = mode() == Mode::Force;
        // Tracks a pending `SetEventOnCompletion` on `idle_event` so a 5 ms
        // timeout on a long GPU pass does not stack duplicate waits on the
        // same `(engine, target)`.
        let mut armed_idle: Option<(BusyEngine, u64)> = None;
        while !stop.load(Ordering::Relaxed) && result.is_ok() {
            if !wanted() {
                armed_idle = None;
                std::thread::sleep(IDLE_SLEEP);
                continue;
            }
            let attached = if force { None } else { ATTACHED.get() };
            if let Some(fences) = attached {
                if let Some((engine, busy_fence, target)) = fences.busy_fence() {
                    let key = (engine, target);
                    if armed_idle != Some(key) {
                        // Drain any stale completion signal from an earlier
                        // armed target before registering the new one.
                        WaitForSingleObject(idle_event.raw(), 0);
                        result = busy_fence.SetEventOnCompletion(target, idle_event.raw());
                        if result.is_err() {
                            result = device.GetDeviceRemovedReason().and(result);
                            break;
                        }
                        armed_idle = Some(key);
                    }
                    if WaitForSingleObject(idle_event.raw(), IDLE_WAIT_MS) == WAIT_OBJECT_0 {
                        armed_idle = None;
                    }
                    continue;
                }
                armed_idle = None;
            }
            // Never more than two keep-awake dispatches in flight at once
            // (reuses `lists[0]` and `lists[1]` alternately).
            let done = fence.GetCompletedValue();
            if done == u64::MAX {
                result = device.GetDeviceRemovedReason();
                break;
            }
            if value >= 4 && done.saturating_add(2) <= value {
                result = fence.SetEventOnCompletion(value - 1, event.raw());
                if result.is_ok() {
                    WaitForSingleObject(event.raw(), 1000);
                    result = device.GetDeviceRemovedReason();
                }
                continue;
            }
            // Re-check GPU busy right before emitting so work submitted while
            // we waited on our own fence suppresses the keep-awake dispatch.
            if attached.is_some_and(|fences| fences.busy_fence().is_some()) {
                continue;
            }
            queue.ExecuteCommandLists(&lists[(value % 2) as usize..][..1]);
            value += 1;
            result = queue.Signal(&fence, value);
            if attached.is_some() && result.is_ok() && !stop.load(Ordering::Relaxed) {
                std::thread::sleep(IDLE_SLEEP);
            }
        }
        if result.is_ok() {
            let done = fence.GetCompletedValue();
            if done != u64::MAX
                && done < value
                && fence.SetEventOnCompletion(value, event.raw()).is_ok()
            {
                WaitForSingleObject(event.raw(), INFINITE);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parsing_handles_off_on_force_turns_and_unset() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("force")), Mode::Force);
        assert_eq!(parse_mode(Some("FORCE")), Mode::Force);
        assert_eq!(parse_mode(Some("turns")), Mode::ByTurns);
        assert_eq!(parse_mode(Some("unexpected")), Mode::Off);
    }

    #[test]
    fn gpu_busy_is_false_when_unattached_or_device_removed() {
        assert!(!attached_is_busy(None));
        if ATTACHED.get().is_none() {
            assert!(!gpu_busy());
        }
        assert!(!fence_behind(0, 0));
        assert!(!fence_behind(5, 5));
        assert!(!fence_behind(6, 5));
        assert!(fence_behind(4, 5));
        assert!(!fence_behind(u64::MAX, 5));
        assert!(!fence_behind(u64::MAX, u64::MAX));
    }

    #[test]
    fn attached_fences_prioritize_direct_then_compute_until_caught_up() {
        let Some(host) = crate::host::host() else {
            return;
        };
        static DIRECT_TARGET: AtomicU64 = AtomicU64::new(0);
        static COMPUTE_TARGET: AtomicU64 = AtomicU64::new(0);
        DIRECT_TARGET.store(0, Ordering::Release);
        COMPUTE_TARGET.store(0, Ordering::Release);
        // SAFETY: local D3D12 fences owned by this test.
        let (direct_fence, compute_fence): (ID3D12Fence, ID3D12Fence) = unsafe {
            (
                host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
                host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
            )
        };
        let attached = AttachedFences {
            direct_fence: direct_fence.clone(),
            direct_target: &DIRECT_TARGET,
            compute: Some((compute_fence.clone(), &COMPUTE_TARGET)),
        };
        assert!(!attached_is_busy(Some(&attached)));
        assert!(attached.busy_fence().is_none());

        // Both Direct and Compute behind -> Direct reported first.
        DIRECT_TARGET.store(1, Ordering::Release);
        COMPUTE_TARGET.store(2, Ordering::Release);
        assert!(attached_is_busy(Some(&attached)));
        let (engine, _, target) = attached.busy_fence().unwrap();
        assert_eq!((engine, target), (BusyEngine::Direct, 1));

        // Direct catches up -> Compute reported next.
        // SAFETY: advancing a test-owned fence on CPU.
        unsafe { direct_fence.Signal(1).unwrap() };
        assert!(attached_is_busy(Some(&attached)));
        let (engine, _, target) = attached.busy_fence().unwrap();
        assert_eq!((engine, target), (BusyEngine::Compute, 2));

        // Both caught up -> idle.
        // SAFETY: advancing a test-owned fence on CPU.
        unsafe { compute_fence.Signal(2).unwrap() };
        assert!(!attached_is_busy(Some(&attached)));
        assert!(attached.busy_fence().is_none());
    }

    /// Card memory the CPU maps holds what the CPU wrote, with the card kept
    /// awake meanwhile; the thread ends when it is let go.
    #[test]
    fn mapped_card_memory_is_written_by_the_cpu_and_read_by_the_card() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let awake = start(&host.device, || true);
        assert!(awake.is_some());
        let Some((buffer, data)) = host.mapped_card_buffer(4096, true) else {
            return;
        };
        let (seen, back) = host.shared_buffer(4096).unwrap();
        // SAFETY: mappings of 4096 bytes; a list, a queue and a fence of the
        // test's own, and nothing is read before the copy has run.
        let read = unsafe {
            for i in 0..4096 {
                data.add(i).write((i * 7 + i / 251) as u8);
            }
            let device = &host.device;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&seen, 0, &buffer, 0, 4096);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // No event: returns when the fence is there.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            std::slice::from_raw_parts(back, 4096).to_vec()
        };
        assert!(read.iter().enumerate().all(|(i, &b)| b == (i * 7 + i / 251) as u8));
        drop(awake);
    }
}
