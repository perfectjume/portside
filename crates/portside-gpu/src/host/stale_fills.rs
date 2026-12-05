//! Diagnostics (`PORTSIDE_STALE_FILLS=1`; off by default): whether what our
//! CPU reads out of title memory in place ([`crate::port`]: the title's
//! graphics heap with its ring of constants) at a submission's steps is what
//! that memory holds when the card gets to the submission.
//!
//! On the console the card reads those bytes when it comes to them. Ours
//! reads them on the CPU when the submission is prepared (the fills of
//! constant buffers, ~28,000 a frame, and the title's buffer copies done
//! on the CPU), which with the line sync off (`PORTSIDE_LINE_CARD_SYNC`) is
//! while the card still draws the frame before. If the title (or a flight
//! in the air) writes them in between, the card draws with older bytes.
//!
//! What is done: each such read's source is hashed when the step is taken;
//! when the submission before it has landed (the card begins this one) the
//! source is hashed again. A different hash is a read that was too early.
//! Submissions that landed before they were looked at are counted apart
//! (nothing told). The looks cost CPU time (every byte hashed twice): the
//! check is not for timed runs.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("PORTSIDE_STALE_FILLS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("reads out of title memory in place are looked at again when the card gets to them (PORTSIDE_STALE_FILLS=1)");
        }
        on
    })
}

/// What a read was for.
#[derive(Clone, Copy)]
pub(super) enum Kind {
    Fill = 0,
    Copy = 1,
}

/// One read: its kind, its offset in the in-place region, length, and hash.
struct Read {
    kind: Kind,
    offset: usize,
    src: usize,
    len: usize,
    hash: u64,
}

struct Pending {
    submission: u64,
    /// Submissions the card had not finished when this one was prepared.
    behind: u64,
    reads: Vec<Read>,
}

thread_local! {
    static NOTED: std::cell::RefCell<Vec<Read>> = const { std::cell::RefCell::new(Vec::new()) };
}

static QUEUE: Mutex<VecDeque<Pending>> = Mutex::new(VecDeque::new());

/// Since the last log line: submissions looked at, landed before they were,
/// reads looked at (fills, copies), reads that differ (fills, copies), their
/// bytes, submissions with one, and those prepared behind the card.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// Where differing reads were (region offset, length) -> times, since the last log line.
static WHERE: Mutex<BTreeMap<(usize, usize), u64>> = Mutex::new(BTreeMap::new());

fn hash(src: usize, len: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ len as u64;
    let mut at = 0;
    while at + 8 <= len {
        // SAFETY: inside the in-place region (`crate::port::inside`), which stays mapped.
        let word = unsafe { std::ptr::read_volatile((src + at) as *const [u8; 8]) };
        h = (h.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(0x517c_c1b7_2722_0a95);
        at += 8;
    }
    while at < len {
        // SAFETY: as above.
        let byte = unsafe { std::ptr::read_volatile((src + at) as *const u8) };
        h = (h.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        at += 1;
    }
    h
}

/// A step of the submission being prepared reads `[src, src + len)` on the CPU.
pub(super) fn note(kind: Kind, src: usize, len: usize) {
    let Some(offset) = crate::port::inside(src, len) else {
        return;
    };
    let read = Read { kind, offset, src, len, hash: hash(src, len) };
    NOTED.with(|n| n.borrow_mut().push(read));
}

/// The steps of `submission` are done: what they read goes to the checker.
pub(super) fn prepared(submission: u64) {
    let reads = NOTED.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if reads.is_empty() {
        return;
    }
    let (_, finished) = super::submissions();
    let behind = submission.saturating_sub(1).saturating_sub(finished);
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back(Pending { submission, behind, reads });
    static CHECKER: OnceLock<()> = OnceLock::new();
    CHECKER.get_or_init(|| {
        let _ = std::thread::Builder::new().name("stale-fills".into()).spawn(checker);
    });
}

fn checker() {
    let mut logged = std::time::Instant::now();
    loop {
        let (_, finished) = super::submissions();
        let ready = {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            let mut ready = Vec::new();
            while queue.front().is_some_and(|p| p.submission <= finished + 1) {
                ready.extend(queue.pop_front());
            }
            ready
        };
        for pending in ready {
            look(pending);
        }
        if logged.elapsed() >= std::time::Duration::from_secs(2) {
            log(logged.elapsed().as_secs_f64());
            logged = std::time::Instant::now();
        }
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

fn look(pending: Pending) {
    let (_, finished) = super::submissions();
    if pending.submission <= finished {
        STATS[1].fetch_add(1, Relaxed);
        return;
    }
    let mut differ = Vec::new();
    for read in &pending.reads {
        if hash(read.src, read.len) != read.hash {
            differ.push((read.kind, read.offset, read.len));
        }
    }
    // (Landed while looked at: the title may have written for a later use.)
    let (_, finished) = super::submissions();
    if pending.submission <= finished {
        STATS[1].fetch_add(1, Relaxed);
        return;
    }
    STATS[0].fetch_add(1, Relaxed);
    if pending.behind > 0 {
        STATS[9].fetch_add(1, Relaxed);
    }
    for read in &pending.reads {
        STATS[2 + read.kind as usize].fetch_add(1, Relaxed);
        if read.src % 256 == 0 {
            STATS[10].fetch_add(1, Relaxed);
        }
    }
    if differ.is_empty() {
        return;
    }
    STATS[8].fetch_add(1, Relaxed);
    let mut places = WHERE.lock().unwrap_or_else(|e| e.into_inner());
    for (kind, offset, len) in differ {
        STATS[4 + kind as usize].fetch_add(1, Relaxed);
        STATS[6].fetch_add(len as u64, Relaxed);
        if offset % 256 == 0 {
            STATS[11].fetch_add(1, Relaxed);
        }
        *places.entry((offset, len)).or_default() += 1;
    }
    // (One extra counter: submissions with a differing read that were prepared behind.)
    if pending.behind > 0 {
        STATS[7].fetch_add(1, Relaxed);
    }
}

fn log(seconds: f64) {
    let s: Vec<u64> = STATS.iter().map(|s| s.swap(0, Relaxed)).collect();
    let places = std::mem::take(&mut *WHERE.lock().unwrap_or_else(|e| e.into_inner()));
    let mut top: Vec<_> = places.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let top: Vec<String> = top.iter().take(8).map(|((o, l), n)| format!("+{o:#x}/{l}x{n}")).collect();
    tracing::info!(
        "stale reads in place (PORTSIDE_STALE_FILLS) in {seconds:.1} s: {} submissions looked at ({} prepared behind the card), {} landed first; \
         {} fills and {} copies read ({} at 256-byte places); DIFFER when the card got there: {} fills, {} copies ({} bytes; {} at \
         256-byte places of the region) in {} submissions ({} of them prepared behind); where: {}",
        s[0],
        s[9],
        s[1],
        s[2],
        s[3],
        s[10],
        s[4],
        s[5],
        s[6],
        s[11],
        s[8],
        s[7],
        top.join(" ")
    );
}
