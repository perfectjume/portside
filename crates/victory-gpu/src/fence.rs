//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Global lock-free count of active CPU fence waiters across all fences
/// (synchronous blocking null-event waits plus pending unsatisfied
/// `SetEventOnCompletion` event waiters).
static ACTIVE_WAITERS: AtomicUsize = AtomicUsize::new(0);

/// Returns `true` if any title CPU thread currently has an active fence wait.
#[inline]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn has_active_waiters() -> bool {
    ACTIVE_WAITERS.load(Ordering::Relaxed) > 0
}

/// Returns `true` if any title CPU thread is currently waiting on `fence`
/// (`0` safely returns `false`).
#[inline]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn fence_has_waiters(fence: usize) -> bool {
    if fence == 0 {
        return false;
    }
    self::fence(fence as This)
        .active_waiters
        .load(Ordering::Relaxed)
        > 0
}

/// RAII drop guard that tracks a synchronous blocking CPU fence wait in both
/// the per-fence counter and global [`ACTIVE_WAITERS`], guaranteeing balanced
/// decrements across normal returns, timeouts, and unwinds.
#[cfg_attr(not(windows), allow(dead_code))]
struct ActiveWaiterGuard<'a> {
    fence: &'a Fence,
}

impl<'a> ActiveWaiterGuard<'a> {
    #[cfg_attr(not(windows), allow(dead_code))]
    fn enter(fence: &'a Fence) -> Self {
        fence.active_waiters.fetch_add(1, Ordering::Release);
        ACTIVE_WAITERS.fetch_add(1, Ordering::Release);
        Self { fence }
    }
}

impl Drop for ActiveWaiterGuard<'_> {
    fn drop(&mut self) {
        self.fence.active_waiters.fetch_sub(1, Ordering::AcqRel);
        ACTIVE_WAITERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Runs `f` while holding an active CPU waiter RAII guard on `fence` (for
/// unit tests verifying submission coalescing never delays waited signals).
#[cfg(test)]
pub(crate) fn with_active_waiter_for_test<R>(fence: usize, f: impl FnOnce() -> R) -> R {
    let _guard = ActiveWaiterGuard::enter(self::fence(fence as This));
    f()
}

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    has_waiters: AtomicBool,
    /// Active CPU waiters on this fence (blocking null-event waits plus
    /// pending unsatisfied `SetEventOnCompletion` event waiters).
    active_waiters: AtomicUsize,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

impl Drop for Fence {
    fn drop(&mut self) {
        let leftover = self
            .waiters
            .get_mut()
            .map_or_else(|e| e.into_inner().len(), |w| w.len());
        if leftover > 0 {
            ACTIVE_WAITERS.fetch_sub(leftover, Ordering::AcqRel);
        }
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        has_waiters: AtomicBool::new(false),
        active_waiters: AtomicUsize::new(0),
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        drop(waiters);
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        // Who blocks (the first few times): return addresses, to find the title's code that waits
        // (with ray tracing on, ~36 ms a frame went to such waits, 1 Dec).
        #[cfg(windows)]
        {
            static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if TOLD.fetch_add(1, Ordering::Relaxed) < 12 {
                let mut frames = [std::ptr::null_mut::<c_void>(); 12];
                // SAFETY: fills at most `frames.len()` pointers.
                let n = unsafe {
                    windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
                        0,
                        frames.len() as u32,
                        frames.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                };
                let stack: Vec<String> = frames[..usize::from(n)].iter().map(|f| format!("{:#x}", *f as usize)).collect();
                tracing::info!(value, stack = %stack.join(" "), "a blocking fence wait (null event): who asks");
            }
        }
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        #[cfg(windows)]
        if crate::host::late() {
            let _waiter = ActiveWaiterGuard::enter(fence);
            drop(waiters);
            crate::queue::before_sync();
            crate::host::note_fence_settle("the title blocks on a fence");
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
            loop {
                let current = fence.value.load(Ordering::Acquire);
                if current >= value {
                    return S_OK;
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let ms = (deadline - now).as_millis().min(10) as u32;
                // SAFETY: wait on the atomic u64 until woken by WakeByAddressAll or timeout.
                unsafe {
                    windows_sys::Win32::System::Threading::WaitOnAddress(
                        (&raw const fence.value).cast(),
                        (&raw const current).cast(),
                        size_of::<u64>(),
                        ms.max(1),
                    );
                }
                crate::queue::release_held(false);
            }
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "blocking fence wait timed out");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize));
    fence.active_waiters.fetch_add(1, Ordering::Release);
    ACTIVE_WAITERS.fetch_add(1, Ordering::Release);
    fence.has_waiters.store(true, Ordering::SeqCst);
    // Re-check after publishing `has_waiters` (SeqCst pair with `set()`) so
    // an event can never miss a concurrent signal.
    if fence.value.load(Ordering::SeqCst) >= value {
        waiters.pop();
        fence.active_waiters.fetch_sub(1, Ordering::AcqRel);
        ACTIVE_WAITERS.fetch_sub(1, Ordering::AcqRel);
        fence.has_waiters.store(!waiters.is_empty(), Ordering::Release);
        drop(waiters);
        set_event(event as usize);
    }
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    fence.value.store(value, Ordering::SeqCst);
    if fence.has_waiters.load(Ordering::SeqCst) {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        let mut reached_events: Vec<usize> = Vec::new();
        waiters.retain(|&(wanted, event)| {
            let reached = wanted <= value;
            if reached {
                reached_events.push(event);
            }
            !reached
        });
        let removed = reached_events.len();
        if removed > 0 {
            fence.active_waiters.fetch_sub(removed, Ordering::AcqRel);
            ACTIVE_WAITERS.fetch_sub(removed, Ordering::AcqRel);
        }
        fence.has_waiters.store(!waiters.is_empty(), Ordering::Release);
        drop(waiters);
        for event in reached_events {
            set_event(event);
        }
    }
    #[cfg(windows)]
    // SAFETY: wake any guest thread polling/blocking via WaitOnAddress on the fence's GPU VA.
    unsafe {
        windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const fence.value).cast());
    }
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }

    #[test]
    fn active_waiter_raii_guard_and_events_track_waiters_cleanly() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let f_addr = f as usize;

        // Zero pointer defensively returns false.
        assert!(!fence_has_waiters(0));
        assert!(!fence_has_waiters(f_addr));

        // 1. Nested RAII guards increment both per-fence and global counters
        //    and decrement cleanly on normal drop.
        {
            let g1 = ActiveWaiterGuard::enter(fence(f));
            assert!(has_active_waiters());
            assert!(fence_has_waiters(f_addr));
            {
                let g2 = ActiveWaiterGuard::enter(fence(f));
                assert!(has_active_waiters());
                assert!(fence_has_waiters(f_addr));
                drop(g2);
            }
            assert!(has_active_waiters());
            assert!(fence_has_waiters(f_addr));
            drop(g1);
        }
        assert!(!fence_has_waiters(f_addr));

        // 2. Unwind safety: panicking inside a guarded scope still drops the
        //    RAII guard and balances both counters.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ActiveWaiterGuard::enter(fence(f));
            assert!(has_active_waiters());
            assert!(fence_has_waiters(f_addr));
            panic!("simulated unwind during blocking wait");
        }));
        assert!(unwound.is_err());
        assert!(!fence_has_waiters(f_addr));

        // 2b. Scoped test helper exercises the same RAII guard cleanly.
        with_active_waiter_for_test(f_addr, || {
            assert!(has_active_waiters());
            assert!(fence_has_waiters(f_addr));
        });
        assert!(!fence_has_waiters(f_addr));

        // 3. Registered SetEventOnCompletion waiters mark the fence active
        //    until satisfied by `set()`.
        #[cfg(windows)]
        let event = {
            // SAFETY: plain auto-reset event created for the duration of this test.
            let h = unsafe {
                windows_sys::Win32::System::Threading::CreateEventW(
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            assert!(!h.is_null());
            h
        };
        #[cfg(not(windows))]
        let event = 0x1000usize as *mut c_void;

        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        assert_eq!(wait(f, 5, event), S_OK);
        assert_eq!(wait(f, 8, event), S_OK);
        assert!(has_active_waiters());
        assert!(fence_has_waiters(f_addr));
        set(f, 5);
        assert!(fence_has_waiters(f_addr), "value 8 waiter still pending");
        assert!(has_active_waiters());
        set(f, 8);
        assert!(!fence_has_waiters(f_addr));

        // 4. Already-reached SetEventOnCompletion does not increment counters.
        assert_eq!(wait(f, 8, event), S_OK);
        assert!(!fence_has_waiters(f_addr));

        // 5. Releasing a fence with pending waiters cleans up ACTIVE_WAITERS
        //    in `Drop for Fence` (no leak). Push 3 waiters so even a concurrent
        //    sibling test adding 1 waiter cannot mask the net drop.
        assert_eq!(wait(f, 97, event), S_OK);
        assert_eq!(wait(f, 98, event), S_OK);
        assert_eq!(wait(f, 99, event), S_OK);
        assert!(fence_has_waiters(f_addr));
        let before_drop = ACTIVE_WAITERS.load(Ordering::Acquire);
        assert!(before_drop >= 3);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
        assert!(ACTIVE_WAITERS.load(Ordering::Acquire) < before_drop);

        #[cfg(windows)]
        // SAFETY: event handle created above.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(event);
        }
    }
}
