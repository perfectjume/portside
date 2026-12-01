//! Diagnostics (`VICTORY_PORT_MAP=<from s>,<for s>,<file>`, builds with
//! `diagnostics`): which 64 KiB pages of the title's in-place graphics memory
//! (renderer port #1, [`crate::port`]) the card is told to read and to write,
//! per frame, over a window of the run; and which of them change between two
//! looks 0.2 s apart (written by the title's CPU or by the card). One CSV row
//! per page touched, then the wide ranges (16 MiB or more, counted apart so
//! that a view over the whole buffer does not blur the pages).
//!
//! What it is for: the card reads this memory over the bus, which costs it
//! about a fifth of its frame at Jason's house; the map says which buffers
//! that is, and whether the CPU writes them, before any of it moves to the
//! card's own memory.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const PAGE_SHIFT: u32 = 16;
/// The pages of the 32-bit graphics memory, all the port opens.
const PAGES: usize = 1 << (32 - PAGE_SHIFT);
/// Ranges this long or longer are counted apart.
const WIDE: u64 = 16 << 20;

struct Asked {
    from_ms: u64,
    until_ms: u64,
    file: std::path::PathBuf,
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let v = std::env::var("VICTORY_PORT_MAP").ok()?;
            let mut it = v.splitn(3, ',');
            let from: f64 = it.next()?.trim().parse().ok()?;
            let secs: f64 = it.next()?.trim().parse().ok()?;
            let file: std::path::PathBuf = it.next()?.trim().into();
            tracing::info!(from, secs, file = %file.display(), "port map: the card's reads and writes of in-place title memory are counted (VICTORY_PORT_MAP)");
            Some(Asked { from_ms: (from * 1000.0) as u64, until_ms: ((from + secs) * 1000.0) as u64, file })
        })
        .as_ref()
}

static READ_BYTES: [AtomicU64; PAGES] = [const { AtomicU64::new(0) }; PAGES];
static READS: [AtomicU64; PAGES] = [const { AtomicU64::new(0) }; PAGES];
static WRITE_BYTES: [AtomicU64; PAGES] = [const { AtomicU64::new(0) }; PAGES];
static WRITES: [AtomicU64; PAGES] = [const { AtomicU64::new(0) }; PAGES];
/// Wide ranges: (start, len) -> (reads, writes).
static WIDE_RANGES: Mutex<Option<HashMap<(u64, u64), (u64, u64)>>> = Mutex::new(None);
/// Pages whose bytes differed between the two looks (`None`: not looked yet).
static CHANGED: Mutex<Option<Vec<bool>>> = Mutex::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);
static DONE: AtomicBool = AtomicBool::new(false);
static FRAME0: AtomicU64 = AtomicU64::new(0);

/// Whether this moment is inside the counted window (starting and ending it).
fn window() -> bool {
    let Some(asked) = asked() else {
        return false;
    };
    let now = crate::host::now_ms();
    if now < asked.from_ms {
        return false;
    }
    if !STARTED.swap(true, Relaxed) {
        FRAME0.store(crate::frame::current(), Relaxed);
        let _ = std::thread::Builder::new().name("victory-port-map".into()).spawn(look_twice);
    }
    if now >= asked.until_ms {
        if !DONE.swap(true, Relaxed) {
            let frames = crate::frame::current().saturating_sub(FRAME0.load(Relaxed)).max(1);
            let _ = std::thread::Builder::new().name("victory-port-map".into()).spawn(move || write_out(frames));
        }
        return false;
    }
    true
}

/// The card is told to read `[address, address + len)` of in-place memory.
pub(crate) fn read(address: u64, len: u64) {
    if window() {
        add(address, len, false);
    }
}

/// The card is told it may write `[address, address + len)` of in-place memory.
pub(crate) fn write(address: u64, len: u64) {
    if window() {
        add(address, len, true);
    }
}

fn add(address: u64, len: u64, write: bool) {
    if len >= WIDE {
        let mut wide = WIDE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let entry = wide.get_or_insert_with(HashMap::new).entry((address, len)).or_insert((0, 0));
        if write {
            entry.1 += 1;
        } else {
            entry.0 += 1;
        }
        return;
    }
    let (bytes, count) = if write { (&WRITE_BYTES, &WRITES) } else { (&READ_BYTES, &READS) };
    let end = address.saturating_add(len.max(1)).min(1 << 32);
    let mut at = address;
    while at < end {
        let page = (at >> PAGE_SHIFT) as usize;
        let page_end = (((page as u64) + 1) << PAGE_SHIFT).min(end);
        bytes[page].fetch_add(page_end - at, Relaxed);
        count[page].fetch_add(1, Relaxed);
        at = page_end;
    }
}

/// A cheap fold of a page's bytes.
fn fold(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    for chunk in bytes.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap_or([0; 8]));
        h = (h ^ w).wrapping_mul(0x100_0000_01b3).rotate_left(27);
    }
    h
}

/// Every page of the opened regions, read twice 0.2 s apart (through
/// `ReadProcessMemory` on this process, which refuses a page it cannot read
/// instead of faulting): which changed.
fn look_twice() {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let regions = crate::port::regions_now();
    let mut buf = vec![0u8; 1 << PAGE_SHIFT];
    let mut look = || {
        let mut folds: HashMap<usize, u64> = HashMap::new();
        for &(start, end) in &regions {
            let mut at = start & !((1 << PAGE_SHIFT) - 1);
            while at < end {
                let mut got = 0usize;
                // SAFETY: reads into our own buffer of that size; the call
                // checks the source pages itself.
                let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as _, buf.as_mut_ptr().cast(), buf.len(), &mut got) };
                if ok != 0 && got == buf.len() {
                    folds.insert((at >> PAGE_SHIFT) as usize, fold(&buf));
                }
                at += 1 << PAGE_SHIFT;
            }
        }
        folds
    };
    let first = look();
    std::thread::sleep(std::time::Duration::from_millis(200));
    let second = look();
    let mut changed = vec![false; PAGES];
    for (page, f) in &first {
        if second.get(page).is_some_and(|g| g != f) {
            changed[*page] = true;
        }
    }
    tracing::info!(
        pages = first.len(),
        changed = changed.iter().filter(|c| **c).count(),
        "port map: pages of in-place memory looked at twice, 0.2 s apart"
    );
    *CHANGED.lock().unwrap_or_else(|e| e.into_inner()) = Some(changed);
}

fn write_out(frames: u64) {
    use std::io::Write;
    let Some(asked) = asked() else {
        return;
    };
    // The looks may still be running.
    for _ in 0..50 {
        if CHANGED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let changed = CHANGED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let regions = crate::port::regions_now();
    let Ok(file) = std::fs::File::create(&asked.file) else {
        tracing::warn!(file = %asked.file.display(), "port map: the file could not be made");
        return;
    };
    let mut out = std::io::BufWriter::new(file);
    let _ = writeln!(out, "# frames {frames}; regions {:?}", regions.iter().map(|(s, e)| format!("{s:#x}-{e:#x}")).collect::<Vec<_>>());
    let _ = writeln!(out, "page,read_bytes_per_frame,reads_per_frame,write_bytes_per_frame,writes_per_frame,changed");
    let (mut total_read, mut total_write) = (0u64, 0u64);
    for page in 0..PAGES {
        let (rb, rn, wb, wn) = (READ_BYTES[page].load(Relaxed), READS[page].load(Relaxed), WRITE_BYTES[page].load(Relaxed), WRITES[page].load(Relaxed));
        let c = changed.as_ref().map_or(-1, |c| i32::from(c[page]));
        if rb + wb == 0 && c != 1 {
            continue;
        }
        total_read += rb;
        total_write += wb;
        let _ = writeln!(
            out,
            "{:#x},{:.0},{:.2},{:.0},{:.2},{c}",
            (page as u64) << PAGE_SHIFT,
            rb as f64 / frames as f64,
            rn as f64 / frames as f64,
            wb as f64 / frames as f64,
            wn as f64 / frames as f64
        );
    }
    let wide = WIDE_RANGES.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
    let mut wide: Vec<_> = wide.into_iter().collect();
    wide.sort_by_key(|(_, (r, w))| std::cmp::Reverse(r + w));
    for ((start, len), (r, w)) in &wide {
        let _ = writeln!(out, "# wide {start:#x}+{len:#x}: reads {:.2}/frame, writes {:.2}/frame", *r as f64 / frames as f64, *w as f64 / frames as f64);
    }
    let _ = out.flush();
    tracing::info!(
        frames,
        read_mb_per_frame = total_read as f64 / frames as f64 / 1e6,
        write_mb_per_frame = total_write as f64 / frames as f64 / 1e6,
        wide = wide.len(),
        file = %asked.file.display(),
        "port map written (VICTORY_PORT_MAP)"
    );
}
