//! Diagnostics (`PORTSIDE_WAR_CHECK=1`; off by default): whether a
//! submission's refreshes write host copies with one side (in the PC's
//! memory, read by the card where the CPU writes them) in ranges that a
//! submission still in the air reads.
//!
//! A copy with two sides (`Shadow::carded`) takes what changed on the queue,
//! behind the flights; one in place is title memory. A copy with one side is
//! written by the CPU when the next submission is prepared, with no order
//! against the flights ahead of it. With the line sync off
//! (`PORTSIDE_LINE_CARD_SYNC`) the next frame's submissions are prepared
//! while the card still draws the frame before: a refresh then puts new
//! bytes under a draw of that frame (a write after its read).
//!
//! What is counted: the ranges every submission's refreshes ask for in
//! copies with one side (what its draws read, as far as refreshes know),
//! with its number; and every refresh that copied bytes into such a copy,
//! against the ranges asked for by submissions begun before it that the card
//! has not finished. Bindless reads that ask for no refresh are not seen.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::shadow::Shadow;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("PORTSIDE_WAR_CHECK").is_some_and(|v| v == "1");
        if on {
            tracing::info!("refreshes of copies with one side are looked at against what flights in the air read (PORTSIDE_WAR_CHECK=1)");
        }
        on
    })
}

/// Whether the reads are noted: for the check, or for `PORTSIDE_ONE_SIDE_WAIT=2` ([`reader_in_air`]).
pub(crate) fn tracking() -> bool {
    on() || super::one_side_level() == 2
}

/// The submission being prepared (the submission lock orders them).
static CURRENT: AtomicU64 = AtomicU64::new(0);

/// Per copy (its address as a key): ranges asked for, and by which submission.
static READS: Mutex<Option<HashMap<usize, (usize, usize, Vec<(usize, usize, u64)>)>>> = Mutex::new(None);

/// Since the last log line: refreshes that copied bytes into copies with one
/// side, of them under a flight's read, their overlapping bytes, the farthest
/// submission behind, read ranges noted.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Copies (title start, length) written under a flight's read -> times.
static WHERE: Mutex<Option<HashMap<(usize, usize), u64>>> = Mutex::new(None);

fn one_sided(shadow: &Shadow) -> bool {
    !shadow.carded() && !shadow.in_place()
}

pub(super) fn submission(n: u64) {
    CURRENT.store(n, Relaxed);
    if !on() {
        return;
    }
    static LOGGER: OnceLock<()> = OnceLock::new();
    LOGGER.get_or_init(|| {
        let _ = std::thread::Builder::new().name("war-check".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            log();
        });
    });
}

/// The submission being prepared asks for `[address, address + len)` of `shadow` to be brought up to date.
pub(super) fn read(shadow: &Shadow, address: usize, len: usize) {
    if !one_sided(shadow) || len == 0 {
        return;
    }
    let sub = CURRENT.load(Relaxed);
    let key = std::ptr::from_ref(shadow) as usize;
    let (start, span) = shadow.span();
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = reads.get_or_insert_with(HashMap::new).entry(key).or_insert_with(|| (start as usize, span as usize, Vec::new()));
    if entry.0 != start as usize {
        // (Another copy at the same address since.)
        *entry = (start as usize, span as usize, Vec::new());
    }
    if entry.2.last().is_some_and(|&(a, b, s)| s == sub && a <= address && address + len <= b) {
        return;
    }
    entry.2.push((address, address + len, sub));
    STATS[4].fetch_add(1, Relaxed);
}

/// The latest submission before the one being prepared, not finished by the card, that asked for
/// a range of `shadow` overlapping `[from, to)`.
pub(super) fn reader_in_air(shadow: &Shadow, from: usize, to: usize) -> Option<u64> {
    let sub = CURRENT.load(Relaxed);
    let (_, finished) = super::submissions();
    let key = std::ptr::from_ref(shadow) as usize;
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = reads.as_mut()?.get_mut(&key)?;
    entry.2.retain(|&(_, _, s)| s > finished);
    entry.2.iter().filter(|&&(a, b, s)| s < sub && a < to && from < b).map(|&(_, _, s)| s).max()
}

/// Ranges noted for submissions the card has finished are let go (when only tracking, at most
/// every 256 submissions).
pub(super) fn prune() {
    let (_, finished) = super::submissions();
    if let Some(reads) = READS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        reads.retain(|_, (_, _, v)| {
            v.retain(|&(_, _, s)| s > finished);
            !v.is_empty()
        });
    }
}

/// A refresh of the submission being prepared copied `copied` bytes into `[from, to)` of `shadow`.
pub(super) fn wrote(shadow: &Shadow, from: usize, to: usize, copied: usize) {
    if copied == 0 || !one_sided(shadow) {
        return;
    }
    STATS[0].fetch_add(1, Relaxed);
    let sub = CURRENT.load(Relaxed);
    let (_, finished) = super::submissions();
    let key = std::ptr::from_ref(shadow) as usize;
    let mut overlap = 0usize;
    let mut farthest = 0u64;
    {
        let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = reads.as_mut().and_then(|r| r.get_mut(&key)) else {
            return;
        };
        entry.2.retain(|&(_, _, s)| s > finished);
        for &(a, b, s) in &entry.2 {
            if s < sub && a < to && from < b {
                overlap += b.min(to) - a.max(from);
                farthest = farthest.max(sub - s);
            }
        }
    }
    if overlap == 0 {
        return;
    }
    STATS[1].fetch_add(1, Relaxed);
    STATS[2].fetch_add(overlap as u64, Relaxed);
    STATS[3].fetch_max(farthest, Relaxed);
    let (start, span) = shadow.span();
    *WHERE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry((start as usize, span as usize)).or_default() += 1;
}

fn log() {
    prune();
    let s: Vec<u64> = STATS.iter().map(|s| s.swap(0, Relaxed)).collect();
    let mut top: Vec<((usize, usize), u64)> =
        WHERE.lock().unwrap_or_else(|e| e.into_inner()).take().map(|w| w.into_iter().collect()).unwrap_or_default();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let top: Vec<String> = top.iter().take(8).map(|((a, l), n)| format!("{a:#x}+{l:#x}x{n}")).collect();
    tracing::info!(
        "refreshes of copies with one side (PORTSIDE_WAR_CHECK) in 2 s: {} copied bytes, {} of them UNDER A READ OF A FLIGHT IN THE AIR \
         ({} bytes overlapping, at most {} submissions behind); {} read ranges noted; where: {}",
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        top.join(" ")
    );
}
