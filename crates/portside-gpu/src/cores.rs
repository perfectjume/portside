//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/portside-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets slower than the fastest class (e.g. E-cores on hybrid CPUs),
/// or empty on homogeneous processors.
fn slow_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    sets.iter().filter(|c| c.1 < best).map(|c| c.0).collect()
}

/// Every set in group 0 when the processor is hybrid (both fast and slow
/// classes exist), or empty on homogeneous processors.
fn all_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    if sets.iter().any(|c| c.1 < best) {
        sets.iter().map(|c| c.0).collect()
    } else {
        Vec::new()
    }
}

struct Topology {
    fast: Vec<u32>,
    slow: Vec<u32>,
    all: Vec<u32>,
    total: usize,
}

fn topology() -> &'static Topology {
    static TOPOLOGY: std::sync::OnceLock<Topology> = std::sync::OnceLock::new();
    TOPOLOGY.get_or_init(|| {
        let sets = cpu_sets();
        Topology {
            fast: fast_of(&sets),
            slow: slow_of(&sets),
            all: all_of(&sets),
            total: sets.len(),
        }
    })
}

/// Whether this processor has heterogeneous core classes (e.g. P-cores +
/// E-cores on Intel hybrid CPUs).
pub(crate) fn is_hybrid() -> bool {
    !topology().slow.is_empty()
}

/// `PORTSIDE_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("PORTSIDE_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// Asks the system to run the calling background/async thread on the slower
/// (efficiency) cores where the processor is hybrid (e.g. the 16 E-cores on
/// i9-13900K), keeping P-cores clear for `title-main` and synchronous render
/// helpers. No-op on homogeneous processors or when `PORTSIDE_FAST_CORES=0`.
pub(crate) fn keep_on_slow_cores(what: &'static str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let topo = topology();
    // Homogeneous processor (or nothing known): nothing to ask for.
    if topo.slow.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe {
        SetThreadSelectedCpuSets(GetCurrentThread(), topo.slow.as_ptr(), topo.slow.len() as u32)
    };
    static LOGGED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let first = {
        let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if seen.contains(&what) {
            false
        } else {
            seen.push(what);
            true
        }
    };
    if ok == 0 {
        tracing::warn!(
            what,
            error = %std::io::Error::last_os_error(),
            "the thread could not be kept on the slow cores"
        );
    } else if first {
        tracing::info!(
            what,
            slow = topo.slow.len(),
            of = topo.total,
            "the thread is kept on the slow cores (PORTSIDE_FAST_CORES=0: not)"
        );
    }
}

/// Asks the system to allow the calling thread on every core (both P-cores
/// and E-cores) on hybrid processors, overriding `portside-loader`'s
/// process-default P-core steering (`SetProcessDefaultCpuSets`). Passing an
/// empty slice to `SetThreadSelectedCpuSets` only clears the thread override
/// and falls back to the process default, so we explicitly supply all group-0
/// CPU set IDs. No-op on homogeneous processors or when `PORTSIDE_FAST_CORES=0`.
pub(crate) fn keep_on_all_cores(what: &'static str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let topo = topology();
    // Homogeneous processor (or nothing known): process default already spans all cores.
    if topo.all.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe {
        SetThreadSelectedCpuSets(GetCurrentThread(), topo.all.as_ptr(), topo.all.len() as u32)
    };
    static LOGGED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let first = {
        let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if seen.contains(&what) {
            false
        } else {
            seen.push(what);
            true
        }
    };
    if ok == 0 {
        tracing::warn!(
            what,
            error = %std::io::Error::last_os_error(),
            "the thread could not be allowed on all cores"
        );
    } else if first {
        tracing::info!(
            what,
            all = topo.all.len(),
            "the thread is allowed on all cores (PORTSIDE_FAST_CORES=0: default)"
        );
    }
}

/// Only synchronous stage 1 & 2 helpers (`from <= 2`) receive the
/// `PORTSIDE_HELPER_PRIORITY` boost; stage 3+ workers (`portside-list`,
/// `portside-views`) stay at `NORMAL (0)` so they do not preempt `title-main`
/// or `portside-submit`.
fn should_boost_priority(from: u32) -> bool {
    from <= 2
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`PORTSIDE_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("PORTSIDE_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if should_boost_priority(from)
        && let Some(priority) = helper_priority()
    {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (PORTSIDE_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    let topo = topology();
    // All alike (or nothing known): nothing to ask for.
    if topo.fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe {
        SetThreadSelectedCpuSets(GetCurrentThread(), topo.fast.as_ptr(), topo.fast.len() as u32)
    };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(
            what,
            fast = topo.fast.len(),
            of = topo.total,
            "the thread is kept on the fast cores (PORTSIDE_FAST_CORES=0: not)"
        );
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`PORTSIDE_HELPER_PRIORITY`, on unless `0`; `PORTSIDE_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `PORTSIDE_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("PORTSIDE_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn the_slow_cores_are_strictly_below_the_best_class() {
        // Simulated i9-13900K: 16 P-core HT threads (class 1) + 16 E-cores (class 0).
        let mut hybrid = Vec::new();
        for id in 256..272 {
            hybrid.push((id, 1u8));
        }
        for id in 272..288 {
            hybrid.push((id, 0u8));
        }
        let expected_fast: Vec<u32> = (256..272).collect();
        let expected_slow: Vec<u32> = (272..288).collect();
        assert_eq!(fast_of(&hybrid), expected_fast);
        assert_eq!(slow_of(&hybrid), expected_slow);

        // 3-tier hybrid topology (e.g. P=2, E=1, LP-E=0): everything below best.
        assert_eq!(slow_of(&[(1, 2), (2, 1), (3, 0)]), [2, 3]);

        // Homogeneous topologies return empty.
        assert!(slow_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(slow_of(&[(256, 1), (257, 1)]).is_empty());
        assert!(slow_of(&[]).is_empty());

        std::thread::spawn(|| keep_on_slow_cores("test")).join().unwrap();
    }

    #[test]
    fn all_cores_includes_fast_and_slow_on_hybrid_topologies() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadSelectedCpuSets};

        // Simulated i9-13900K: 16 P-core HT threads (class 1) + 16 E-cores (class 0).
        let mut hybrid = Vec::new();
        for id in 256..272 {
            hybrid.push((id, 1u8));
        }
        for id in 272..288 {
            hybrid.push((id, 0u8));
        }
        let expected_all: Vec<u32> = (256..288).collect();
        assert_eq!(all_of(&hybrid), expected_all);

        // 3-tier hybrid topology includes every class.
        assert_eq!(all_of(&[(1, 2), (2, 1), (3, 0)]), [1, 2, 3]);

        // Homogeneous and empty topologies return empty (no override needed).
        assert!(all_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(all_of(&[(256, 1), (257, 1)]).is_empty());
        assert!(all_of(&[]).is_empty());

        std::thread::spawn(|| {
            keep_on_all_cores("test");
            let topo = topology();
            if stage() != 0 && !topo.all.is_empty() {
                let mut selected = vec![0u32; topo.all.len()];
                let mut required = 0u32;
                // SAFETY: current thread handle and valid output buffer of `topo.all.len()` u32s.
                let ok = unsafe {
                    GetThreadSelectedCpuSets(
                        GetCurrentThread(),
                        selected.as_mut_ptr(),
                        selected.len() as u32,
                        &mut required,
                    )
                };
                assert_ne!(ok, 0);
                assert_eq!(required as usize, topo.all.len());
                selected.sort_unstable();
                let mut expected = topo.all.clone();
                expected.sort_unstable();
                assert_eq!(selected, expected);
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn priority_boost_is_limited_to_stage_one_and_two() {
        assert!(should_boost_priority(1));
        assert!(should_boost_priority(2));
        assert!(!should_boost_priority(3));
        assert!(!should_boost_priority(4));
    }
}
